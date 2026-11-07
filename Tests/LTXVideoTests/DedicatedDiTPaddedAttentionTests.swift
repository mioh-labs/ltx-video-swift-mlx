import Foundation
import Testing
import MLX
@testable import LTXVideo

struct DedicatedDiTPaddedAttentionTests {
    // Independent Double reference. Inputs are the same generated Float32 values
    // used by both GPU routes, so input sine/cosine rounding is not conflated.
    private func reference(q:[Float],k:[Float],v:[Float],tokens:Int,scale:Double)->[Double] {
        var out=Array(repeating:0.0,count:q.count)
        for head in 0..<2 { for row in 0..<tokens {
            var scores=Array(repeating:0.0,count:tokens)
            for col in 0..<tokens {
                var dot=0.0
                for channel in 0..<48 {dot += Double(q[(head*tokens+row)*48+channel])*Double(k[(head*tokens+col)*48+channel])}
                scores[col]=dot*scale
            }
            let largest=scores.max()!
            let weights=scores.map {Foundation.exp($0-largest)};let total=weights.reduce(0,+)
            for channel in 0..<48 {
                var sum=0.0
                for col in 0..<tokens {sum += weights[col]*Double(v[(head*tokens+col)*48+channel])}
                out[(head*tokens+row)*48+channel]=sum/total
            }
        }}
        return out
    }

    @Test func zeroPaddingKeepsOriginalScaleAndChannels() {
        for tokens in [9,33] {
            let ids=MLXArray(0..<(2*tokens*48)).asType(.float32).reshaped([1,2,tokens,48])
            let q=sin(ids*0.073)*2, k=cos(ids*0.051)*1.8, v=sin(ids*0.017)
            let legacy=MLXFast.scaledDotProductAttention(queries:q,keys:k,values:v,
                scale:Float(1/Double(48).squareRoot()),mask:nil)
            let actual=DedicatedDiTGPUProbe.paddedAttention(q,k,v)
            eval(legacy,actual)
            let qa=q.asArray(Float.self),ka=k.asArray(Float.self),va=v.asArray(Float.self)
            let expected=reference(q:qa,k:ka,v:va,tokens:tokens,scale:1/Double(48).squareRoot())
            let wrongScale=reference(q:qa,k:ka,v:va,tokens:tokens,scale:1/Double(64).squareRoot())
            func error(_ values:[Float],_ target:[Double])->Double {
                zip(values,target).map {Swift.abs(Double($0.0)-$0.1)}.max()!
            }
            let values=actual.asArray(Float.self)
            let correctError=error(values,expected),wrongError=error(values,wrongScale)
            print("attention Double reference tokens=\(tokens) legacy_error=\(error(legacy.asArray(Float.self),expected)) padded_error=\(correctError) wrong_scale_error=\(wrongError)")
            #expect(actual.shape == [1,2,tokens,48])
            #expect(isFinite(actual).all().item(Bool.self))
            #expect(correctError < 0.001)
            #expect(correctError < wrongError*0.1)
        }
    }
}
