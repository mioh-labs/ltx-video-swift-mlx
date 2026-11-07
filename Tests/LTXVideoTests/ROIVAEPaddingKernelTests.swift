import Testing
import MLX
@testable import LTXVideo

struct ROIVAEPaddingKernelTests {
    @Test func packedHaloMatchesReferenceBitsAcrossLayoutsAndEdges() {
        for channels in [3,48,128] { for frames in [1,9] {
            let raw=(MLXArray(0..<(channels*frames*7*9)).asType(.float32)*0.03125)
                .reshaped([1,channels,frames,7,9]).asType(.bfloat16)
            let native=raw.transposed(0,2,3,4,1).contiguous().transposed(0,4,1,2,3)
            for x in [raw,native] { for causal in [true,false] { for padding in [true,false] {
                var expected=x.transposed(0,2,3,4,1)
                if causal {
                    expected=concatenated([repeated(expected[0...,0..<1,0...,0...,0...],count:2,axis:1),expected],axis:1)
                } else {
                    expected=concatenated([expected[0...,0..<1,0...,0...,0...],expected,
                        expected[0...,(frames-1)..<frames,0...,0...,0...]],axis:1)
                }
                if padding {expected=padded(expected,widths:[.init((0,0)),.init((0,0)),.init((1,1)),.init((1,1)),.init((0,0))])}
                expected=expected.contiguous()
                let actual=ROIVAEPaddingKernel.apply(x,causal:causal,spatialPadding:padding)
                eval(expected,actual)
                let equal=expected.view(dtype:.uint16).asArray(UInt16.self)==actual.view(dtype:.uint16).asArray(UInt16.self)
                #expect(actual.shape==expected.shape)
                #expect(equal)
            }}}
        }}
    }

    @Test func winogradAlignmentPreservesCausalInputAndAddsOnlyZeroTailPadding() {
        let channels=32,frames=3,height=7,width=9
        let x=MLXArray(0..<(channels*frames*height*width)).asType(.bfloat16)
            .reshaped([1,channels,frames,height,width])
        var expected=x.transposed(0,2,3,4,1)
        expected=concatenated([
            repeated(expected[0...,0..<1,0...,0...,0...],count:2,axis:1),expected
        ],axis:1)
        expected=padded(expected,widths:[
            .init((0,0)),.init((0,0)),.init((1,6)),.init((1,4)),.init((0,0))
        ]).contiguous()
        let actual=ROIVAEPaddingKernel.apply(
            x,causal:true,spatialPadding:true,winogradAlignment:true)
        eval(expected,actual)
        #expect(actual.shape == [1,frames+2,14,14,channels])
        #expect(expected.view(dtype:.uint16).asArray(UInt16.self)
            == actual.view(dtype:.uint16).asArray(UInt16.self))
    }
}
