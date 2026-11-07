import Testing
import MLX
import MLXNN
@testable import LTXVideo

struct ROIEncoderNormProbeTests {
    @Test func compiledNormActivationKeepsBF16Outputs() {
        let base = sin(MLXArray(0..<(128*9*8*8)).asType(.float32)*0.173).reshaped([1,128,9,8,8])
        for scale: Float in [0, 1, 200000] {
            let x = (base*scale).asType(.bfloat16)
            let expected = MLXNN.silu(vaePixelNorm(x))
            let actual = ROIEncoderNormProbe.compiled(x)
            eval(expected,actual)
            #expect(isFinite(actual).all().item(Bool.self))
            #expect(MLX.abs(actual-expected).max().item(Float.self) == 0)
        }
    }
}
