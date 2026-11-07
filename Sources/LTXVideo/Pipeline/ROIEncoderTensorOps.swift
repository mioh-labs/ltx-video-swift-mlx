import Foundation
import Metal
@preconcurrency import MLX

@available(macOS 27.0, *)
final class ROIEncoderTensorOps {
    let device:any MTLDevice
    let queue:any MTLCommandQueue
    let gather:any MTLComputePipelineState
    let mm:any MTLComputePipelineState
    private var weights:[ObjectIdentifier:(MLXArray,MLXArray)]=[:]
    private var scratch:(Int,any MTLBuffer)?
    init(path:String) throws {
        device=MTLCreateSystemDefaultDevice()!;queue=device.makeCommandQueue()!
        let lib=try device.makeLibrary(URL:URL(fileURLWithPath:path))
        gather=try device.makeComputePipelineState(function:lib.makeFunction(name:"encoder_gather")!)
        mm=try device.makeComputePipelineState(function:lib.makeFunction(name:"encoder_mm")!)
    }
    func call(_ x:MLXArray,owner:Conv3dFull)throws->MLXArray {
        let c=x.dim(1),t=x.dim(2),h=x.dim(3),w=x.dim(4),o=owner.outChannels,k=9*c,rows=t*h*w
        let input=ROIVAEPaddingKernel.apply(x,causal:true,spatialPadding:true)
        let key=ObjectIdentifier(owner),packed:MLXArray
        if let cached=weights[key] {packed=cached.1}
        else {
            packed=owner.weight.transposed(2,0,3,4,1).contiguous().reshaped([3,o,k]);eval(packed)
            weights[key]=(owner.weight,packed)
        }
        let out=MLXArray.zeros([rows,o],dtype:.uint16);eval(input,out)
        guard let ib=input.asMTLBuffer(device:device,noCopy:true),let wb=packed.asMTLBuffer(device:device,noCopy:true),let ob=out.asMTLBuffer(device:device,noCopy:true) else {fatalError("encoder TensorOps buffer bridge")}
        let requested=max(256,min(65536,Int(ProcessInfo.processInfo.environment["LTX_ENCODER_TENSOROPS_ROWS"] ?? "8192") ?? 8192))
        let chunkRows=max(64,min(requested,32*1024*1024/(2*k))/64*64)
        let bytes=chunkRows*k*2
        if scratch == nil || scratch!.0<bytes {scratch=(bytes,device.makeBuffer(length:bytes,options:.storageModeShared)!)}
        let patch=scratch!.1,command=queue.makeCommandBuffer()!,e=command.makeComputeCommandEncoder()!
        for first in Swift.stride(from:0,to:rows,by:chunkRows) {
            let count=min(chunkRows,rows-first)
            for tap in 0..<3 {
                e.setComputePipelineState(gather);e.setBuffer(ib,offset:0,index:0);e.setBuffer(patch,offset:0,index:1)
                var shape=SIMD4<UInt32>(UInt32(c),UInt32(t),UInt32(h),UInt32(w)),chunk=SIMD4<UInt32>(UInt32(first),UInt32(count),UInt32(tap),0)
                e.setBytes(&shape,length:16,index:2);e.setBytes(&chunk,length:16,index:3)
                e.dispatchThreads(MTLSize(width:count*k,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
                e.memoryBarrier(scope:.buffers)
                e.setComputePipelineState(mm);e.setBuffer(patch,offset:0,index:0);e.setBuffer(wb,offset:tap*o*k*2,index:1);e.setBuffer(ob,offset:first*o*2,index:2)
                var dims=SIMD4<UInt32>(UInt32(count),UInt32(o),UInt32(k),UInt32(tap));e.setBytes(&dims,length:16,index:3)
                e.dispatchThreadgroups(MTLSize(width:(o+63)/64,height:(count+63)/64,depth:1),threadsPerThreadgroup:MTLSize(width:128,height:1,depth:1))
                e.memoryBarrier(scope:.buffers)
            }
        }
        e.endEncoding()
        withExtendedLifetime((input,packed,out,ib,wb,ob,patch)) {command.commit();command.waitUntilCompleted()}
        if let error=command.error {throw error}
        return out.view(dtype:.bfloat16).reshaped([1,t,h,w,o]).transposed(0,4,1,2,3)
    }
}
