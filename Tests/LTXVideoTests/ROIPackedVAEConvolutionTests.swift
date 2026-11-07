import Testing
import MLX
import MLXNN
@testable import LTXVideo

struct ROIPackedVAEConvolutionTests {
    @Test func temporalBoundariesAndCachedWeightsMatchReference() {
        // Distinct first/last planes exercise causal and symmetric replication.
        // A second input reuses weights while changing every activation.
        for causal in [false, true] {
            let owner = Conv3dFull(inChannels: 8, outChannels: 8, padding: (0,1,1))
            let weight = MLXArray((0..<(8*8*27)).map { Float(($0 % 17)-8)/128 })
                .reshaped([8,8,3,3,3]).asType(.bfloat16)
            let bias = MLXArray((0..<8).map { Float($0-4)/32 }).asType(.bfloat16)
            owner.update(parameters: ModuleParameters.unflattened(["weight":weight,"bias":bias]))
            let op = ROIPackedVAEConvolution(backend: "packed", profile: false, causal: causal)
            for frames in [1, 9] {
                let shape = [1,8,frames,8,8]
                for offset in [0, 7] {
                    let x = MLXArray((0..<(8*frames*8*8)).map { Float((($0+offset) % 29)-14)/16 })
                        .reshaped(shape).asType(.bfloat16)
                    let expected = owner(x, causal: causal)
                    let actual = ROIPackedVAEConvolution.$current.withValue(op) { owner(x, causal: causal) }
                    eval(expected, actual)
                    #expect(isFinite(actual).all().item(Bool.self))
                    #expect(MLX.abs(actual-expected).max().item(Float.self) == 0)
                    let residual = x * 0.5
                    let combined = op.withResidual(residual) {
                        ROIPackedVAEConvolution.$current.withValue(op) { owner(x, causal: causal) }
                    }
                    let again = ROIPackedVAEConvolution.$current.withValue(op) { owner(x, causal: causal) }
                    eval(combined, again)
                    #expect(MLX.abs(combined-(expected+residual)).max().item(Float.self) == 0)
                    #expect(MLX.abs(again-expected).max().item(Float.self) == 0)
                }
            }
            #expect(op.packedWeights.count == 1)
            #expect(ROIPackedVAEConvolution.current == nil)
        }
    }
}
