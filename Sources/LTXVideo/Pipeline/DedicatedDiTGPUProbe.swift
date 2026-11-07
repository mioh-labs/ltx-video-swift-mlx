import Foundation
@preconcurrency import MLX

// Opt-in, inference-only trials. Keep weight precision and attention unchanged.
enum DedicatedDiTGPUProbe {
    static let padAttention = ProcessInfo.processInfo.environment["LTX_DEDICATED_PAD_ATTENTION"] == "1"
    static let fuse = ProcessInfo.processInfo.environment["LTX_DEDICATED_FUSE_GPU"] == "1"
    static let packQKV = ProcessInfo.processInfo.environment["LTX_DEDICATED_QKV_GPU"] == "1"
    static func paddedAttention(_ q: MLXArray, _ k: MLXArray, _ v: MLXArray) -> MLXArray {
        precondition(q.dim(-1)==48 && k.dim(-1)==48 && v.dim(-1)==48)
        let widths: [IntOrPair] = [.init((0,0)),.init((0,0)),.init((0,0)),.init((0,16))]
        let result=MLXFast.scaledDotProductAttention(
            queries:MLX.padded(q,widths:widths),keys:MLX.padded(k,widths:widths),
            values:MLX.padded(v,widths:widths),scale:Float(1/Double(48).squareRoot()),mask:nil)
        return result[0...,0...,0...,0..<48]
    }
    static let rms: @Sendable (MLXArray) -> MLXArray = MLX.compile { (x: MLXArray) in
        x * rsqrt((x*x).mean(axis: -1, keepDims: true)+1e-6)
    }
    static let modulate: @Sendable (MLXArray,MLXArray,MLXArray) -> MLXArray = MLX.compile {
        (x: MLXArray, scale: MLXArray, shift: MLXArray) in
        (x * rsqrt((x*x).mean(axis: -1, keepDims: true)+1e-6)) * (1+scale)+shift
    }
    static let residual: @Sendable (MLXArray,MLXArray,MLXArray) -> MLXArray = MLX.compile {
        (x: MLXArray, value: MLXArray, scale: MLXArray) in x+value*scale
    }
}
