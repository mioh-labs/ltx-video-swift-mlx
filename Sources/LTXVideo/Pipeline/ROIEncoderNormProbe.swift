// Opt-in normalization experiments, preserving the packed convolution path.
import Foundation
@preconcurrency import MLX
import MLXNN

enum ROIEncoderNormProbe {
    static let mode = ProcessInfo.processInfo.environment["LTX_ENCODER_NORM_GPU"] ?? "reference"
    static let compiled: @Sendable (MLXArray) -> MLXArray = MLX.compile { (x: MLXArray) in
        MLXNN.silu(x / MLX.sqrt(MLX.mean(x*x, axis: 1, keepDims: true) + 1e-8))
    }
    private static let compiledLast: @Sendable (MLXArray) -> MLXArray = MLX.compile { (x: MLXArray) in
        MLXNN.silu(x / MLX.sqrt(MLX.mean(x*x, axis: -1, keepDims: true) + 1e-8))
    }
    static func apply(_ x: MLXArray) -> MLXArray {
        guard x.dtype == .bfloat16, !ROIAlignedVAEDecode.active else { return MLXNN.silu(vaePixelNorm(x)) }
        switch mode {
        case "compiled":
            return compiled(x)
        case "channels-last":
            let y = x.transposed(0,2,3,4,1).contiguous()
            return MLXNN.silu(y / MLX.sqrt(MLX.mean(y*y, axis: -1, keepDims: true)+1e-8)).transposed(0,4,1,2,3)
        case "compiled-last":
            return compiledLast(x.transposed(0,2,3,4,1).contiguous()).transposed(0,4,1,2,3)
        default:
            return MLXNN.silu(vaePixelNorm(x))
        }
    }
}
