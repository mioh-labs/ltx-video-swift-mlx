// Opt-in packed VAE convolution; each encoder/decoder owns its weight cache.
import Foundation
@preconcurrency import MLX

final class ROIPackedVAEConvolution: @unchecked Sendable {
    @TaskLocal static var current: ROIPackedVAEConvolution?
    static let fuseTaps = ProcessInfo.processInfo.environment["LTX_VAE_TAP_FUSION_GPU"] == "1"
    private static let sumTaps: @Sendable ([MLXArray]) -> [MLXArray] = MLX.compile { (a:[MLXArray]) in
        [(((a[0]+a[1])+a[2])+a[3])+a[4]]
    }
    static let implicitEncoderPadding = ProcessInfo.processInfo.environment["LTX_ENCODER_IMPLICIT_PADDING_GPU"] == "1"
    static let encoderChunkFrames = max(0,min(121,Int(ProcessInfo.processInfo.environment["LTX_ENCODER_CHUNK_GPU"] ?? "0") ?? 0))
    /// Convolutions whose in+out channels fall below this stay on the MLX route.
    static let winogradMinimumChannels = Int(ProcessInfo.processInfo.environment["LTX_VAE_WINOGRAD_MIN_CHANNELS"] ?? "") ?? 256
    static let fuseResidual = ProcessInfo.processInfo.environment["LTX_VAE_RESIDUAL_GPU"] == "1"
    private var residual: MLXArray?
    private static let biasResidual: @Sendable (MLXArray, MLXArray, MLXArray) -> MLXArray = MLX.compile {
        (x: MLXArray, bias: MLXArray, residual: MLXArray) in (x+bias)+residual
    }

    func withResidual(_ value: MLXArray, _ body: () -> MLXArray) -> MLXArray {
        let prior = residual
        residual = value
        defer { residual = prior }
        return body()
    }

    let backend: String
    let profile: Bool
    let causalMode: Bool
    var rows: [[String: Any]] = []
    private var tensorOps: AnyObject?
    private var winogradOps: AnyObject?
    var packedWeights: [ObjectIdentifier: [MLXArray]] = [:]

    init(backend: String, profile: Bool, causal: Bool = true) {
        self.backend = backend
        self.profile = profile
        self.causalMode = causal
    }

    func convolution(_ x: MLXArray, owner: Conv3dFull, causal: Bool,
                     reference: () -> MLXArray) -> MLXArray {
        let start = Date()
        let supported = causal == causalMode && owner.spatialPaddingMode == .zeros
            && owner.kernelSize == (3, 3, 3) && owner.stride == (1, 1, 1)
            && owner.padding == (0, 1, 1) && x.dtype == .bfloat16
            && owner.weight.dtype == .bfloat16 && x.dim(0) == 1
        let y: MLXArray
        if #available(macOS 27.0,*),supported,backend == "winograd",
           x.dim(1)%32==0,owner.outChannels%32==0,x.dim(1)+owner.outChannels>=Self.winogradMinimumChannels,
           x.dim(2)*x.dim(3)*x.dim(4)>=4096,
           let path=ProcessInfo.processInfo.environment["LTX_ENCODER_TENSOROPS_LIBRARY"],
           let native=ProcessInfo.processInfo.environment["LTX_ENCODER_NATIVE_LIBRARY"] {
            do {
                let op:ROIEncoderWinogradTensorOps
                if let cached=winogradOps as? ROIEncoderWinogradTensorOps { op=cached }
                else {
                    op=try ROIEncoderWinogradTensorOps(path:path,native:native)
                    winogradOps=op
                }
                y=finish(try op.call(x,owner:owner,causal:causal),owner:owner)
            } catch {
                // An optional acceleration library must never make the encoder unusable.
                // Fall back to the byte-compatible MLX implementation for this call.
                y=optimized(x,owner:owner,causal:causal)
            }
        } else if #available(macOS 27.0,*),supported,backend == "tensorops",causal,
           x.dim(1)%64==0,owner.outChannels%64==0,x.dim(1)+owner.outChannels>=256,
           let path=ProcessInfo.processInfo.environment["LTX_ENCODER_TENSOROPS_LIBRARY"] {
            let op:ROIEncoderTensorOps
            if let cached=tensorOps as? ROIEncoderTensorOps {op=cached}
            else {op=try! ROIEncoderTensorOps(path:path);tensorOps=op}
            y=finish(try! op.call(x,owner:owner),owner:owner)
        } else if supported && ["packed","native","direct","tensorops","winograd"].contains(backend) {
            y = optimized(x, owner: owner, causal: causal)
        } else {
            let result = reference()
            y = residual.map { result + $0 } ?? result
        }
        if profile {
            eval(y)
            rows.append(["input": x.shape, "output": y.shape,
                         "seconds": Date().timeIntervalSince(start)])
        }
        return y
    }

    private func optimized(_ x: MLXArray, owner: Conv3dFull, causal: Bool) -> MLXArray {
        let b = x.dim(0), t = x.dim(2), h = x.dim(3), w = x.dim(4), c = x.dim(1)
        let implicit = causal && ["packed","direct","tensorops","winograd"].contains(backend) && Self.implicitEncoderPadding
        var input: MLXArray
        if (causal && ROIVAEPaddingKernel.encoder) || (!causal && ROIVAEPaddingKernel.pruna) {
            input=ROIVAEPaddingKernel.apply(x,causal:causal,spatialPadding:!implicit)
        } else {
            // Pack to BTHWC once, instead of separately packing three temporal taps.
            input=x.transposed(0,2,3,4,1)
            if causal {
                input=MLX.concatenated([MLX.repeated(input[0...,0..<1,0...,0...,0...],count:2,axis:1),input],axis:1)
            } else {
                input=MLX.concatenated([input[0...,0..<1,0...,0...,0...],input,
                    input[0...,(t-1)..<t,0...,0...,0...]],axis:1)
            }
            if !implicit {input=MLX.padded(input,widths:[.init((0,0)),.init((0,0)),.init((1,1)),.init((1,1)),.init((0,0))])}
            input=input.contiguous()
        }
        let key = ObjectIdentifier(owner)
        let weights: [MLXArray]
        if let cached = packedWeights[key] {
            weights = cached
        } else {
            if backend == "native" {
                weights = [owner.weight.transposed(0, 2, 3, 4, 1).contiguous()]
            } else {
                weights = (0..<3).map {
                    let w=owner.weight[0...,0...,$0,0...,0...].transposed(0,2,3,1)
                    if backend == "direct" {
                        let reverse=MLXArray([Int32(2),1,0])
                        return take(take(w,reverse,axis:1),reverse,axis:2).contiguous()
                    }
                    return w.contiguous()
                }
            }
            for weight in weights { eval(weight) }
            packedWeights[key] = weights
        }
        var output: MLXArray
        if backend == "native" {
            // Bound temporary im2col memory and avoid the known M5 BF16 split-K shape.
            var framesPerChunk = 4
            while framesPerChunk > 1 && ROIAlignedVAEDecode.needsFloat32Matmul(
                rows: framesPerChunk*h*w, columns: owner.outChannels, inner: 27*c,
                affectedHardware: MLXNAXSplitKWorkaround.isAffectedHardware) {
                framesPerChunk /= 2
            }
            var pieces: [MLXArray] = []
            for first in Swift.stride(from: 0, to: t, by: framesPerChunk) {
                let count = min(framesPerChunk, t-first)
                let chunk = input[0..., first..<(first+count+2), 0..., 0..., 0...]
                let piece = MLX.conv3d(chunk, weights[0])
                eval(piece)
                pieces.append(piece)
            }
            output = MLX.concatenated(pieces, axis: 1).transposed(0, 4, 1, 2, 3)
        } else {
            let chunk = causal && Self.encoderChunkFrames > 0 ? Self.encoderChunkFrames : t
            var pieces: [MLXArray] = []
            for first in Swift.stride(from:0,to:t,by:chunk) {
                let count=min(chunk,t-first)
                var result: MLXArray? = nil
                var terms: [MLXArray] = []
                for tap in 0..<3 {
                    let plane=input[0...,(first+tap)..<(first+tap+count),0...,0...,0...]
                        .reshaped([b*count,h+(implicit ? 0:2),w+(implicit ? 0:2),c])
                    // Pre-flip + flip=true preserves the spatial operator while
                    // selecting the direct implicit-GEMM route instead of Winograd.
                    let term = backend == "direct"
                        ? MLX.convGeneral(plane,weights[tap],padding:implicit ? 1:0,flip:true)
                        : MLX.conv2d(plane,weights[tap],padding:implicit ? 1:0)
                    if Self.fuseTaps && chunk >= t { terms.append(term) }
                    else { result=result.map {$0+term} ?? term }
                }
                if Self.fuseTaps && chunk >= t {
                    let taps=terms.map {$0.reshaped([b,count,h,w,owner.outChannels]).transposed(0,4,1,2,3)}
                    let bias=owner.bias?.reshaped([1,-1,1,1,1]) ?? MLXArray.zeros([1],dtype:x.dtype)
                    let skip=residual ?? MLXArray.zeros([1],dtype:x.dtype)
                    return Self.sumTaps(taps+[bias,skip])[0]
                }
                let piece=result!.reshaped([b,count,h,w,owner.outChannels])
                if chunk < t {eval(piece)}
                pieces.append(piece)
            }
            output=(pieces.count == 1 ? pieces[0] : MLX.concatenated(pieces,axis:1)).transposed(0,4,1,2,3)
        }
        return finish(output,owner:owner)
    }

    private func finish(_ value:MLXArray,owner:Conv3dFull)->MLXArray {
        var output=value
        if let bias = owner.bias {
            let shapedBias = bias.reshaped([1, -1, 1, 1, 1])
            if let residual { return Self.biasResidual(output, shapedBias, residual) }
            output = output + shapedBias
        }
        return residual.map { output + $0 } ?? output
    }
}
