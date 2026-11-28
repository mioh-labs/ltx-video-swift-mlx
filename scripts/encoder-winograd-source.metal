// Kernels of the ROI pack's bin/encoder-winograd.metallib (LTX_ENCODER_TENSOROPS_LIBRARY), read by
// ROIEncoderWinogradTensorOps.swift and ROIEncoderTensorOps.swift. Build:
//   xcrun -sdk macosx metal -c encoder-winograd-source.metal -o encoder-winograd.air
//   xcrun -sdk macosx metallib encoder-winograd.air -o encoder-winograd.metallib
// Packs also carry this file as encoder-winograd-source.metal.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
// Prepared input: (T+2,H+2,W+2,C), causal time and zero spatial halo.
kernel void encoder_gather(device const bfloat* x [[buffer(0)]],device bfloat* patches [[buffer(1)]],constant uint4& shape [[buffer(2)]],constant uint4& chunk [[buffer(3)]],uint gid [[thread_position_in_grid]]) {
 uint C=shape.x,H=shape.z,W=shape.w,K=9*C;
 if(gid>=chunk.y*K)return;
 uint row=chunk.x+gid/K,k=gid%K,c=k%C,dy=(k/C)/3,dx=(k/C)%3;
 uint tt=row/(H*W)+chunk.z,yy=(row/W)%H+dy,xx=row%W+dx;
 patches[gid]=x[((tt*(H+2)+yy)*(W+2)+xx)*C+c];
}
kernel void encoder_mm(device bfloat* xp [[buffer(0)]],device bfloat* wp [[buffer(1)]],device bfloat* yp [[buffer(2)]],constant uint4& dims [[buffer(3)]],uint3 gid [[threadgroup_position_in_grid]]) {
 tensor<device bfloat,dextents<int,2>,tensor_inline> X(xp,dextents<int,2>(dims.z,dims.x),array<int,2>{1,int(dims.z)});
 tensor<device bfloat,dextents<int,2>,tensor_inline> W(wp,dextents<int,2>(dims.z,dims.y),array<int,2>{1,int(dims.z)});
 auto A=X.slice(0,gid.y*64);auto B=W.slice(0,gid.x*64);
 constexpr auto desc=matmul2d_descriptor(64,64,dynamic_length_v<int>,false,true,false);
 matmul2d<desc,execution_simdgroups<4>> op;
 auto acc=op.get_destination_cooperative_tensor<decltype(A),decltype(B),float>();op.run(A,B,acc);
 for(uint i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)) {
  auto ij=acc.get_multidimensional_index(i);uint n=gid.x*64+ij[0],m=gid.y*64+ij[1];
  if(n<dims.y && m<dims.x) {
   uint index=m*dims.y+n;bfloat term=bfloat(acc[i]);
   yp[index]=dims.w==0 ? term : bfloat(float(yp[index])+float(term));
  }
 }
}
// Batched Winograd domain GEMM: X[64,inputStride,K], take M rows from
// the caller-provided temporal offset; W[64,K,N].
kernel void encoder_wino_mm(device bfloat* xp [[buffer(0)]],device bfloat* wp [[buffer(1)]],device bfloat* yp [[buffer(2)]],constant uint4& dims [[buffer(3)]],uint3 gid [[threadgroup_position_in_grid]]) {
 uint batch=gid.z;
 tensor<device bfloat,dextents<int,2>,tensor_inline> X(xp+batch*dims.w*dims.z,dextents<int,2>(dims.z,dims.x),array<int,2>{1,int(dims.z)});
 tensor<device bfloat,dextents<int,2>,tensor_inline> W(wp+batch*dims.z*dims.y,dextents<int,2>(dims.y,dims.z),array<int,2>{1,int(dims.y)});
 auto A=X.slice(0,gid.y*64);auto B=W.slice(gid.x*64,0);
 constexpr auto desc=matmul2d_descriptor(64,64,dynamic_length_v<int>,false,false,false);
 matmul2d<desc,execution_simdgroups<4>> op;
 auto acc=op.get_destination_cooperative_tensor<decltype(A),decltype(B),float>();op.run(A,B,acc);
 for(uint i=0;i<acc.get_capacity();++i)if(acc.is_valid_element(i)) {
  auto ij=acc.get_multidimensional_index(i);uint n=gid.x*64+ij[0],m=gid.y*64+ij[1];
  if(n<dims.y && m<dims.x)yp[(batch*dims.x+m)*dims.y+n]=bfloat(acc[i]);
 }
}
kernel void encoder_wino_add(device const bfloat* term [[buffer(0)]],device bfloat* sum [[buffer(1)]],constant uint& count [[buffer(2)]],uint i [[thread_position_in_grid]]) {
 if(i<count)sum[i]=bfloat(float(sum[i])+float(term[i]));
}
// MLX's winograd_conv_2d_output_transform (bfloat16, BO 32, WM = WN = 2, F(6x6,3x3)), copied operation for
// operation, except that it adds into the result instead of storing: out = bfloat(float(out) + float(tile)), the
// same rounding and order as writing the tap to a separate tensor and running encoder_wino_add on it. A later
// temporal tap then needs no temporary tensor of the convolution's full output size.
struct EncoderWinoParams {
 int N; int C; int O; int iS[2]; int wS[2]; int oS[2]; int str[2]; int pad[2]; int kdil[2]; int idil[2];
 int64_t in_strides[4]; int64_t wt_strides[4]; int64_t out_strides[4]; int groups; bool flip;
};
constant constexpr const float encoder_wino_out_transform[8][8] = {
 {1.00f, 0.00f, 0.00f, 0.00f, 0.00f, 0.00f},
 {1.00f, 1.00f, 1.00f, 1.00f, 1.00f, 1.00f},
 {1.00f, -1.00f, 1.00f, -1.00f, 1.00f, -1.00f},
 {1.00f, 2.00f, 4.00f, 8.00f, 16.00f, 32.00f},
 {1.00f, -2.00f, 4.00f, -8.00f, 16.00f, -32.00f},
 {1.00f, 0.50f, 0.25f, 0.125f, 0.0625f, 0.03125f},
 {1.00f, -0.50f, 0.25f, -0.125f, 0.0625f, -0.03125f},
 {0.00f, 0.00f, 0.00f, 0.00f, 0.00f, 1.00f},
};
[[kernel, max_total_threads_per_threadgroup(128)]] void encoder_wino_out_acc(
 const device bfloat* out_in [[buffer(0)]], device bfloat* out_out [[buffer(1)]],
 const constant EncoderWinoParams& params [[buffer(2)]],
 uint3 tid [[threadgroup_position_in_grid]], uint3 tgp_per_grid [[threadgroups_per_grid]],
 uint simd_group_id [[simdgroup_index_in_threadgroup]], uint simd_lane_id [[thread_index_in_simdgroup]]) {
 constexpr int M = 6, WM = 2, WN = 2, BO = 32, N_SIMD_GROUPS = WM * WN;
 const short qid = simd_lane_id / 4;
 const short sm = (qid & 4) + (simd_lane_id / 2) % 4;
 const short sn = (qid & 2) * 2 + (simd_lane_id % 2) * 2;
 simdgroup_matrix<float, 8, 8> B;
 B.thread_elements()[0] = encoder_wino_out_transform[sm][sn];
 B.thread_elements()[1] = encoder_wino_out_transform[sm][sn + 1];
 simdgroup_matrix<float, 8, 8> Bt;
 Bt.thread_elements()[0] = encoder_wino_out_transform[sn][sm];
 Bt.thread_elements()[1] = encoder_wino_out_transform[sn + 1][sm];
 constexpr int TH = (M / WM);
 constexpr int TW = (M / WN);
 int kh = TH * (simd_group_id / WN);
 int kw = TW * (simd_group_id % WN);
 int bh = M * tid.y + kh;
 int bw = M * tid.x + kw;
 out_out += tid.z * params.out_strides[0] + bh * params.out_strides[1] + bw * params.out_strides[2];
 int jump_in[TH][TW];
 for (int h = 0; h < TH; h++) {
  for (int w = 0; w < TW; w++) {
   bool valid = ((bh + h) < params.oS[0]) && ((bw + w) < params.oS[1]);
   jump_in[h][w] = valid ? h * params.out_strides[1] + w * params.out_strides[2] : -1;
  }
 }
 size_t N_TILES = tgp_per_grid.x * tgp_per_grid.y * tgp_per_grid.z;
 size_t tile_id = tid.z * tgp_per_grid.x * tgp_per_grid.y + tid.y * tgp_per_grid.x + tid.x;
 size_t ohw_0 = sm * 8 + sn;
 size_t ohw_1 = sm * 8 + sn + 1;
 const device bfloat* out_in_0 = out_in + ohw_0 * N_TILES * params.O + tile_id * params.O;
 const device bfloat* out_in_1 = out_in + ohw_1 * N_TILES * params.O + tile_id * params.O;
 threadgroup bfloat Os[M][M][BO];
 for (int bo = 0; bo < params.O; bo += BO) {
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int c = simd_group_id; c < BO; c += N_SIMD_GROUPS) {
   simdgroup_matrix<float, 8, 8> O_mat;
   O_mat.thread_elements()[0] = out_in_0[c];
   O_mat.thread_elements()[1] = out_in_1[c];
   simdgroup_matrix<float, 8, 8> O_out = (Bt * (O_mat * B));
   if ((sm < M) && (sn < M)) Os[sm][sn][c] = static_cast<bfloat>(O_out.thread_elements()[0]);
   if ((sm < M) && ((sn + 1) < M)) Os[sm][sn + 1][c] = static_cast<bfloat>(O_out.thread_elements()[1]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int h = 0; h < TH; h++) {
   for (int w = 0; w < TW; w++) {
    if (jump_in[h][w] >= 0) {
     device bfloat* out_ptr = out_out + jump_in[h][w];
     for (int c = simd_lane_id; c < BO; c += 32) out_ptr[c] = bfloat(float(out_ptr[c]) + float(Os[kh + h][kw + w][c]));
    }
   }
  }
  out_out += BO;
  out_in_0 += BO;
  out_in_1 += BO;
 }
}
