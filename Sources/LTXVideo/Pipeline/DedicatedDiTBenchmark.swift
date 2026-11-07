import Foundation
@preconcurrency import MLX
import MLXNN

public func benchmarkDedicatedDiT(weights:String, output:String, repeats:Int) throws {
    Memory.cacheLimit=1024*1024*1024
    let model=DedicatedDiT(layers:24,heads:32,headDim:48)
    let arrays=try loadArrays(url:URL(fileURLWithPath:weights)).mapValues {$0.asType(.float32)}
    try model.update(parameters:ModuleParameters.unflattened(arrays),verify:.all)
    let x=(sin(MLXArray(0..<(4096*128)).asType(.float32)*0.017)*0.5).reshaped([1,4096,128])
    let (c,s)=DedicatedDiT.rope(latentFrames:16,height:16,width:16,headDim:48,fps:30)
    eval(model.parameters());eval(x,c,s)
    var times:[Double]=[];var y=MLXArray.zeros([0])
    for i in 0..<(repeats+1) {
        let start=Date();y=model.restore(reference:x,cosine:c,sine:s);eval(y)
        let seconds=Date().timeIntervalSince(start);if i>0 {times.append(seconds)}
        print("dit run=\(i) seconds=\(seconds)");fflush(stdout)
    }
    let root=URL(fileURLWithPath:output);try FileManager.default.createDirectory(at:root,withIntermediateDirectories:true)
    try MLX.save(arrays:["latent":y],url:root.appendingPathComponent("latent.safetensors"))
    try JSONSerialization.data(withJSONObject:["seconds":times,"fused":DedicatedDiTGPUProbe.fuse,"packed_qkv":DedicatedDiTGPUProbe.packQKV,"padded_attention":DedicatedDiTGPUProbe.padAttention,"gpuPeakBytes":Memory.peakMemory],options:.prettyPrinted).write(to:root.appendingPathComponent("timing.json"))
}
