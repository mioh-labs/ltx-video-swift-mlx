import Foundation
@preconcurrency import MLX

// Bit-preserving layout/halo gather on the MLX stream. No external queue/wait.
enum ROIVAEPaddingKernel {
    static let encoder = ProcessInfo.processInfo.environment["LTX_ENCODER_PREPARE_GPU"] == "1"
    static let pruna = ProcessInfo.processInfo.environment["LTX_PRUNA_PREPARE_GPU"] == "1"
    private static let read = """
        V item=V(0);
        if (p < P && c < C) {
            uint xx=p%OW, yy=(p/OW)%OH, tt=p/(OW*OH);
            int py=int(yy)-(PAD ? 1:0), px=int(xx)-(PAD ? 1:0);
            int frame=CAUSAL ? max(int(tt)-2,0) : clamp(int(tt)-1,0,F-1);
            if (py>=0 && py<H && px>=0 && px<W) {
                long offset=long(c)*value_strides[1]+long(frame)*value_strides[2]
                    +long(py)*value_strides[3]+long(px)*value_strides[4];
                item=value[offset];
            }
        }
        """
    private static let kernel = MLXFast.metalKernel(
        name:"roi_vae_prepare",inputNames:["value"],outputNames:["out"],source:"""
        const uint lx=thread_position_in_threadgroup.x, ly=thread_position_in_threadgroup.y;
        const uint cb=threadgroup_position_in_grid.x*32, pb=threadgroup_position_in_grid.y*32;
        const uint OH=WINO ? ((H+5)/6)*6+2 : H+(PAD ? 2:0), OW=WINO ? ((W+5)/6)*6+2 : W+(PAD ? 2:0), P=(F+2)*OH*OW;
        threadgroup V tile[32*33];
        if (value_strides[1]==1) {
            for (uint i=0;i<4;++i) {
                uint c=cb+lx,p=pb+ly+8*i;
        """ + read + """
                if (p<P && c<C) out[p*C+c]=item;
            }
        } else {
            for (uint i=0;i<4;++i) {
                uint c=cb+ly+8*i,p=pb+lx;
        """ + read + """
                tile[(ly+8*i)*33+lx]=item;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i=0;i<4;++i) {
                uint c=cb+lx,p=pb+ly+8*i;
                if (p<P && c<C) out[p*C+c]=tile[lx*33+ly+8*i];
            }
        }
        """,ensureRowContiguous:false)

    static func apply(_ x:MLXArray,causal:Bool,spatialPadding:Bool,winogradAlignment:Bool=false)->MLXArray {
        precondition(x.dim(0)==1 && x.dtype == .bfloat16)
        let c=x.dim(1),f=x.dim(2),h=x.dim(3),w=x.dim(4)
        let oh=winogradAlignment ? ((h+5)/6)*6+2 : h+(spatialPadding ? 2:0),ow=winogradAlignment ? ((w+5)/6)*6+2 : w+(spatialPadding ? 2:0),p=(f+2)*oh*ow
        return kernel([x],template:[("V",x.dtype),("C",c),("F",f),("H",h),("W",w),("CAUSAL",causal),("PAD",spatialPadding),("WINO",winogradAlignment)],
                      grid:(((c+31)/32)*32,((p+31)/32)*8,1),threadGroup:(32,8,1),
                      outputShapes:[[1,f+2,oh,ow,c]],outputDTypes:[x.dtype])[0]
    }
}
