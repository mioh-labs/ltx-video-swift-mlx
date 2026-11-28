import Foundation
import Metal
@preconcurrency import MLX

// Reuse this runtime's exact Winograd transforms; replace only batched GEMM.
@available(macOS 27.0, *)
final class ROIEncoderWinogradTensorOps {
    let device:any MTLDevice,queue:any MTLCommandQueue
    let wt:any MTLComputePipelineState,inp:any MTLComputePipelineState,outp:any MTLComputePipelineState
    let mm:any MTLComputePipelineState,add:any MTLComputePipelineState
    /// The output transform that adds a later temporal tap straight into the result (encoder_wino_out_acc), so the
    /// tap needs no temporary tensor of the full output size (508 MB for 121 frames, 128 channels at 128 px) and no
    /// separate add pass. Nil with an older library or LTX_ENCODER_WINO_FUSED_OUT=0: the term tensor and the add.
    let outAcc:(any MTLComputePipelineState)?
    private var sources:[ObjectIdentifier:(MLXArray,MLXArray)]=[:]
    private var filters:[ObjectIdentifier:[any MTLBuffer]]=[:]
    private var work:[String:(Int,any MTLBuffer)]=[:]
    init(path:String,native:String)throws {
        device=MTLCreateSystemDefaultDevice()!;queue=device.makeCommandQueue()!
        let lib=try device.makeLibrary(URL:URL(fileURLWithPath:native)),custom=try device.makeLibrary(URL:URL(fileURLWithPath:path))
        wt=try device.makeComputePipelineState(function:lib.makeFunction(name:"winograd_conv_2d_weight_transform_bfloat16_bc32")!)
        inp=try device.makeComputePipelineState(function:lib.makeFunction(name:"winograd_conv_2d_input_transform_bfloat16_bc32")!)
        outp=try device.makeComputePipelineState(function:lib.makeFunction(name:"winograd_conv_2d_output_transform_bfloat16_bo32")!)
        mm=try device.makeComputePipelineState(function:custom.makeFunction(name:"encoder_wino_mm")!)
        add=try device.makeComputePipelineState(function:custom.makeFunction(name:"encoder_wino_add")!)
        let gpu=device
        outAcc=ProcessInfo.processInfo.environment["LTX_ENCODER_WINO_FUSED_OUT"]=="0" ? nil
            : try custom.makeFunction(name:"encoder_wino_out_acc").map { try gpu.makeComputePipelineState(function:$0) }
    }
    private func buffer(_ key:String,_ bytes:Int)->any MTLBuffer {
        if let hit=work[key],hit.0>=bytes {return hit.1}
        let b=device.makeBuffer(length:bytes,options:.storageModeShared)!;work[key]=(bytes,b);return b
    }
    private func params(t:Int,c:Int,o:Int,h:Int,w:Int,hp:Int,wp:Int)->[UInt8] {
        var bytes=[UInt8](repeating:0,count:176)
        bytes.withUnsafeMutableBytes { raw in
            let ints=[t,c,o,hp,wp,3,3,h,w,1,1,0,0,1,1,1,1]
            for (i,v) in ints.enumerated(){raw.storeBytes(of:Int32(v),toByteOffset:i*4,as:Int32.self)}
            let strides=[hp*wp*c,wp*c,c,1,9*c,3*c,c,1,h*w*o,w*o,o,1]
            for (i,v) in strides.enumerated(){raw.storeBytes(of:Int64(v),toByteOffset:72+i*8,as:Int64.self)}
            raw.storeBytes(of:Int32(1),toByteOffset:168,as:Int32.self)
        }
        return bytes
    }
    func call(_ x:MLXArray,owner:Conv3dFull,causal:Bool=true)throws->MLXArray {
        let c=x.dim(1),t=x.dim(2),h=x.dim(3),w=x.dim(4),o=owner.outChannels
        let nh=(h+5)/6,nw=(w+5)/6,frameTiles=nh*nw,tiles=t*frameTiles
        let inputTiles=(t+2)*frameTiles,hp=nh*6+2,wp=nw*6+2,key=ObjectIdentifier(owner)
        let input=ROIVAEPaddingKernel.apply(x,causal:causal,spatialPadding:true,winogradAlignment:true)
        let packed:MLXArray
        if let hit=sources[key]{packed=hit.1}
        else {packed=owner.weight.transposed(2,0,3,4,1).contiguous();eval(packed);sources[key]=(owner.weight,packed)}
        let result=MLXArray.zeros([t,h,w,o],dtype:.uint16)
        let term:MLXArray?=outAcc==nil ? MLXArray.zeros([t,h,w,o],dtype:.uint16) : nil
        if let term {eval(input,result,term)} else {eval(input,result)}
        let ib=input.asMTLBuffer(device:device,noCopy:true)!,wb=packed.asMTLBuffer(device:device,noCopy:true)!
        let rb=result.asMTLBuffer(device:device,noCopy:true)!,tb=term.map {$0.asMTLBuffer(device:device,noCopy:true)!}
        let ix=buffer("input",64*inputTiles*c*2),ox=buffer("output",64*tiles*o*2)
        let fwBytes=64*c*o*2,cache=c<=256 && o<=256
        let fw:[any MTLBuffer];let newFilter:Bool
        if cache,let hit=filters[key]{fw=hit;newFilter=false}
        else if cache {fw=(0..<3).map {_ in device.makeBuffer(length:fwBytes,options:.storageModeShared)!};filters[key]=fw;newFilter=true}
        else {let b=buffer("filter",fwBytes);fw=[b,b,b];newFilter=true}
        let p=params(t:t,c:c,o:o,h:h,w:w,hp:hp,wp:wp)
        let inputP=params(t:t+2,c:c,o:o,h:h,w:w,hp:hp,wp:wp)
        let command=queue.makeCommandBuffer()!,e=command.makeComputeCommandEncoder()!
        // Adjacent temporal taps share almost every input plane. Transform the
        // complete T+2 halo (causal: first frame twice in front; otherwise both
        // end frames replicated) once, then select shifted tile rows in GEMM.
        e.setComputePipelineState(inp);e.setBuffer(ib,offset:0,index:0);e.setBuffer(ix,offset:0,index:1)
        inputP.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:2)}
        e.dispatchThreadgroups(MTLSize(width:nw,height:nh,depth:t+2),threadsPerThreadgroup:MTLSize(width:32,height:2,depth:2));e.memoryBarrier(scope:.buffers)
        for tap in 0..<3 {
            if newFilter {
                e.setComputePipelineState(wt);e.setBuffer(wb,offset:tap*o*c*9*2,index:0);e.setBuffer(fw[tap],offset:0,index:1)
                var cc=Int32(c),oo=Int32(o);e.setBytes(&cc,length:4,index:2);e.setBytes(&oo,length:4,index:3)
                e.dispatchThreadgroups(MTLSize(width:o/4,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:32,height:4,depth:1));e.memoryBarrier(scope:.buffers)
            }
            e.setComputePipelineState(mm);e.setBuffer(ix,offset:tap*frameTiles*c*2,index:0);e.setBuffer(fw[tap],offset:0,index:1);e.setBuffer(ox,offset:0,index:2)
            var dims=SIMD4<UInt32>(UInt32(tiles),UInt32(o),UInt32(c),UInt32(inputTiles));e.setBytes(&dims,length:16,index:3)
            e.dispatchThreadgroups(MTLSize(width:(o+63)/64,height:(tiles+63)/64,depth:64),threadsPerThreadgroup:MTLSize(width:128,height:1,depth:1));e.memoryBarrier(scope:.buffers)
            let fused=tap>0 ? outAcc : nil   // tap 0 stores; later taps add in place when the library has the kernel
            e.setComputePipelineState(fused ?? outp);e.setBuffer(ox,offset:0,index:0);e.setBuffer(tap==0 || fused != nil ? rb:tb!,offset:0,index:1)
            p.withUnsafeBytes{e.setBytes($0.baseAddress!,length:$0.count,index:2)}
            e.dispatchThreadgroups(MTLSize(width:nw,height:nh,depth:t),threadsPerThreadgroup:MTLSize(width:32,height:2,depth:2));e.memoryBarrier(scope:.buffers)
            if tap>0, fused==nil, let tb {
                e.setComputePipelineState(add);e.setBuffer(tb,offset:0,index:0);e.setBuffer(rb,offset:0,index:1)
                var count=UInt32(t*h*w*o);e.setBytes(&count,length:4,index:2)
                e.dispatchThreads(MTLSize(width:Int(count),height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1));e.memoryBarrier(scope:.buffers)
            }
        }
        e.endEncoding()
        withExtendedLifetime((input,packed,result,term,ib,wb,rb,tb,ix,ox,fw)){command.commit();command.waitUntilCompleted()}
        if let error=command.error{throw error}
        return result.view(dtype:.bfloat16).expandedDimensions(axis:0).transposed(0,4,1,2,3)
    }
}
