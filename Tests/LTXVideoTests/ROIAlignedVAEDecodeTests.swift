import Testing
import MLX
@testable import LTXVideo

struct ROIAlignedVAEDecodeTests {
    @Test func largeAlignedConvolutionKeepsConstantInterior() {
        // 1024px decode: four 32x32 latent planes, C=O=1024.
        // M=4096, N=1024, K=27648 reaches the M5 NAX split-K bug.
        let x = MLXArray.ones([1,1024,5,32,32], dtype: .bfloat16) * 0.125
        let w = MLXArray.ones([1024,1024,3,3,3], dtype: .bfloat16) / 1024
        let b = MLXArray.ones([1024], dtype: .bfloat16) * 0.0625
        let y = ROIAlignedVAEDecode.$active.withValue(true) {
            ROIAlignedVAEDecode.convolution(x, weight: w, bias: b,
                kernel: (3,3,3), stride: (1,1,1), padding: (0,1,1), mode: .zeros, causal: false)!
        }
        eval(y)
        #expect(isFinite(y).all().item(Bool.self))
        #expect(y[0,0,2,16,16].item(Float.self) == 3.4375)
        #expect(y[0,0,2,0,0].item(Float.self) == 1.5625)
    }
    @Test func float32GateMatchesAffectedShapes() {
        #expect(!ROIAlignedVAEDecode.needsFloat32Matmul(rows: 1024, columns: 1024, inner: 27648, affectedHardware: true))
        #expect(!ROIAlignedVAEDecode.needsFloat32Matmul(rows: 2304, columns: 1024, inner: 27648, affectedHardware: true))
        #expect(ROIAlignedVAEDecode.needsFloat32Matmul(rows: 4096, columns: 1024, inner: 27648, affectedHardware: true))
        #expect(!ROIAlignedVAEDecode.needsFloat32Matmul(rows: 4096, columns: 1024, inner: 27648, affectedHardware: false))
        #expect(!ROIAlignedVAEDecode.needsFloat32Matmul(rows: 16384, columns: 512, inner: 13824, affectedHardware: true))
    }
    @Test func optOutIsExplicit() {
        #expect(ROIAlignedVAEDecode.isEnabled(environment: [:]))
        #expect(!ROIAlignedVAEDecode.isEnabled(environment: ["LTX_ROI_VAE_PARITY":"0"]))
    }
    @Test func scopeRestoresAndDoesNotLeak() async {
        #expect(!ROIAlignedVAEDecode.active)
        ROIAlignedVAEDecode.$active.withValue(true) {
            #expect(ROIAlignedVAEDecode.active)
            ROIAlignedVAEDecode.$active.withValue(false) { #expect(!ROIAlignedVAEDecode.active) }
            #expect(ROIAlignedVAEDecode.active)
        }
        #expect(!ROIAlignedVAEDecode.active)
        let isolated = Task.detached { ROIAlignedVAEDecode.active }
        #expect(await isolated.value == false)
    }
}
