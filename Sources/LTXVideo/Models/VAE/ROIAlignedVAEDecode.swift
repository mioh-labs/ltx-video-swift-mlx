// ROI-only bf16 VAE parity path, validated against saved CUDA decode inputs.
import Foundation
@preconcurrency import MLX
import MLXNN

enum ROIAlignedVAEDecode {
    // Graph construction is synchronous. Task-local scope keeps the encoder and
    // other decoder instances on their existing paths, including concurrent tasks.
    @TaskLocal static var active = false

    static func isEnabled(environment: [String: String]) -> Bool {
        environment["LTX_ROI_VAE_PARITY"] != "0"
    }

    static func silu(_ x: MLXArray) -> MLXArray {
        active ? MLXNN.silu(x.asType(.float32)).asType(x.dtype) : MLXNN.silu(x)
    }

    /// Mirror the affected single-matrix NAX split-K dispatch. Its kernel
    /// reads bf16 inputs as float32 on M5-class GPUs (mlx#3797).
    static func needsFloat32Matmul(rows: Int, columns: Int, inner: Int,
                                  affectedHardware: Bool) -> Bool {
        affectedHardware && rows * columns >= 2048 * 2048
            && inner >= 10240 && inner >= 3 * max(rows, columns)
    }

    static func convolution(_ x: MLXArray, weight: MLXArray, bias: MLXArray?,
                            kernel: (Int,Int,Int), stride: (Int,Int,Int),
                            padding: (Int,Int,Int), mode: PaddingModeType,
                            causal: Bool) -> MLXArray? {
        guard active, !causal, mode == .zeros,
              kernel == (3,3,3), stride == (1,1,1), padding == (0,1,1),
              x.dtype == .bfloat16, weight.dtype == .bfloat16,
              let bias, bias.dtype == .bfloat16 else { return nil }
        let b=x.dim(0),c=x.dim(1),t=x.dim(2),h=x.dim(3),w=x.dim(4),o=weight.dim(0)
        // Match zero spatial padding and replicated noncausal temporal borders.
        var input=MLX.padded(x,widths: [.init((0,0)),.init((0,0)),.init((0,0)),.init((1,1)),.init((1,1))])
        input=MLX.concatenated([input[0...,0...,0..<1,0...,0...],input,
                              input[0...,0...,(t-1)..<t,0...,0...]],axis:2)
        if o >= 2048 {
            let native=MLX.conv3d(input.transposed(0,2,3,4,1),weight.transposed(0,2,3,4,1))
            return (native.transposed(0,4,1,2,3)+bias.reshaped([1,-1,1,1,1])).asType(weight.dtype)
        }
        let packed=weight.transposed(0,2,3,4,1).reshaped([o,27*c])
        var pieces: [MLXArray]=[]
        for first in Swift.stride(from:0,to:t,by:4) {
            let count=min(4,t-first)
            var patches: [MLXArray]=[]
            for dt in 0..<3 { for dy in 0..<3 { for dx in 0..<3 {
                patches.append(input[0...,0...,(first+dt)..<(first+dt+count),dy..<(dy+h),dx..<(dx+w)]
                    .transposed(0,2,3,4,1))
            } } }
            let matrix=MLX.concatenated(patches,axis:4).reshaped([b*count*h*w,27*c])
            let needsFloat32 = needsFloat32Matmul(
                rows: matrix.dim(0), columns: o, inner: 27*c,
                affectedHardware: MLXNAXSplitKWorkaround.isAffectedHardware)
            let product = needsFloat32
                ? MLX.matmul(matrix.asType(.float32), packed.T.asType(.float32)).asType(x.dtype)
                : MLX.matmul(matrix,packed.T)
            MLX.eval(product)
            let piece=product.reshaped([b,count,h,w,o])
            MLX.eval(piece)
            pieces.append(piece)
        }
        let output=MLX.concatenated(pieces,axis:1).transposed(0,4,1,2,3)
        return (output+bias.reshaped([1,-1,1,1,1])).asType(weight.dtype)
    }
}
