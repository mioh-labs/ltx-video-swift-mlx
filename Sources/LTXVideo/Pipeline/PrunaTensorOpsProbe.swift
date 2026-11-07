import Foundation
import Metal
@preconcurrency import MLX
import MLXNN

@available(macOS 27.0, *)
final class PrunaTensorOpsConvolution: @unchecked Sendable {
    @TaskLocal static var current: PrunaTensorOpsConvolution? = nil
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let gather: any MTLComputePipelineState
    let mm: any MTLComputePipelineState
    init(path: String) throws {
        device = MTLCreateSystemDefaultDevice()!
        queue = device.makeCommandQueue()!
        let lib = try device.makeLibrary(URL: URL(fileURLWithPath: path))
        gather = try device.makeComputePipelineState(function: lib.makeFunction(name: "gather_conv")!)
        mm = try device.makeComputePipelineState(function: lib.makeFunction(name: "bf16_conv_mm")!)
    }
    // Keep source weights alive with their packed representation: no pointer reuse aliasing.
    private var weightCache: [ObjectIdentifier: (MLXArray, MLXArray)] = [:]
    private var scratch: (Int, any MTLBuffer)?
    func call(_ x: MLXArray, weight: MLXArray, bias: MLXArray) throws -> MLXArray {
        precondition(x.dim(0) == 1 && x.dtype == .bfloat16)
        let c=x.dim(1),t=x.dim(2),h=x.dim(3),w=x.dim(4),o=weight.dim(0),k=27*c
        let input=x.contiguous(),bias=bias.contiguous()
        let key=ObjectIdentifier(weight)
        let packed: MLXArray
        if let hit=weightCache[key] { packed=hit.1 }
        else {
            packed=weight.transposed(0,2,3,4,1).contiguous();eval(packed)
            weightCache[key]=(weight,packed)
        }
        // One flat output: no chunk concatenation/layout-copy between chunks.
        let out=MLXArray.zeros([t*h*w,o],dtype:.uint16)
        eval(input,bias,out)
        guard let ib=input.asMTLBuffer(device:device,noCopy:true),let wb=packed.asMTLBuffer(device:device,noCopy:true),let bb=bias.asMTLBuffer(device:device,noCopy:true),let ob=out.asMTLBuffer(device:device,noCopy:true) else {fatalError("buffer bridge")}
        let bytes=4*h*w*k*2
        if scratch == nil || scratch!.0 < bytes { scratch=(bytes,device.makeBuffer(length:bytes,options:.storageModeShared)!) }
        let patch=scratch!.1
        // All chunks in one command buffer. Encoder boundaries track scratch reuse.
        let command=queue.makeCommandBuffer()!
        for first in stride(from:0,to:t,by:4) {
            let count=min(4,t-first),m=count*h*w
            let e=command.makeComputeCommandEncoder()!;e.setComputePipelineState(gather)
            e.setBuffer(ib,offset:0,index:0);e.setBuffer(patch,offset:0,index:1)
            var shape=SIMD4<UInt32>(UInt32(c),UInt32(t),UInt32(h),UInt32(w));var chunk=SIMD4<UInt32>(UInt32(first),UInt32(count),0,0)
            e.setBytes(&shape,length:16,index:2);e.setBytes(&chunk,length:16,index:3)
            e.dispatchThreads(MTLSize(width:m*k,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1));e.endEncoding()
            let f=command.makeComputeCommandEncoder()!;f.setComputePipelineState(mm)
            f.setBuffer(patch,offset:0,index:0);f.setBuffer(wb,offset:0,index:1);f.setBuffer(bb,offset:0,index:2);f.setBuffer(ob,offset:first*h*w*o*2,index:3)
            var dims=SIMD4<UInt32>(UInt32(m),UInt32(o),UInt32(k),0);f.setBytes(&dims,length:16,index:4)
            f.dispatchThreadgroups(MTLSize(width:(o+63)/64,height:(m+63)/64,depth:1),threadsPerThreadgroup:MTLSize(width:128,height:1,depth:1));f.endEncoding()
        }
        withExtendedLifetime((input,packed,bias,out,ib,wb,bb,ob,patch)){command.commit();command.waitUntilCompleted()}
        if let error=command.error { throw error }
        return out.view(dtype:.bfloat16).reshaped([1,t,h,w,o]).transposed(0,4,1,2,3)
    }

}

@available(macOS 27.0, *)
public func benchmarkPrunaTensorOps(directory: String) throws {
    let root=URL(fileURLWithPath:directory)
    let op=try PrunaTensorOpsConvolution(path:root.appendingPathComponent("pruna_conv.metallib").path)
    var rows:[[String:Any]]=[]
    for (c,o,h,w) in [(1024,1024,16,16),(128,128,64,64),(64,64,128,128)] {
        let t=4
        let x=(sin(MLXArray(0..<(c*t*h*w)).asType(.float32)*0.013)*0.5).reshaped([1,c,t,h,w]).asType(.bfloat16)
        let weights=(sin(MLXArray(0..<(o*c*27)).asType(.float32)*0.017)*Float(1.0/sqrt(Double(c*27)))).reshaped([o,c,3,3,3]).asType(.bfloat16)
        let bias=MLXArray.zeros([o],dtype:.bfloat16)
        let native=CausalConv3dFull(inChannels:c,outChannels:o,kernelSize:3,spatialPaddingMode:.zeros)
        try native.update(parameters:ModuleParameters.unflattened(["conv.weight":weights,"conv.bias":bias]),verify:.all)
        eval(x,weights,bias,native.parameters())
        var times:[String:[Double]]=[:];var refs:[String:MLXArray]=[:]
        for mode in ["native","tensorops"] {
            var samples:[Double]=[]
            for i in 0..<5 {
                let start=Date()
                let y:MLXArray
                if mode=="native" { y=native(x,causal:false) } else { y=try op.call(x,weight:weights,bias:bias) }
                eval(y);let elapsed=Date().timeIntervalSince(start)
                if i>1 {samples.append(elapsed)}
                refs[mode]=y
            }
            times[mode]=samples
        }
        let a=refs["native"]!.asType(.float32),b=refs["tensorops"]!.asType(.float32),d=b-a
        let row:[String:Any] = ["channels":c,"output_channels":o,"frames":t,"height":h,"width":w,"seconds":times,"relative_l2":sqrt(sum(d*d).item(Float.self)/sum(a*a).item(Float.self)),"max_abs":abs(d).max().item(Float.self),"finite":isFinite(b).all().item(Bool.self)]
        rows.append(row)
        let data=try JSONSerialization.data(withJSONObject:rows,options:[.prettyPrinted,.sortedKeys]);try data.write(to:root.appendingPathComponent("conv-report.json"))
        print(String(decoding:try JSONSerialization.data(withJSONObject:row,options:.sortedKeys),as:UTF8.self));fflush(stdout)
        Memory.clearCache()
    }
}
