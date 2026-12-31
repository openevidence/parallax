#include <type_traits>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cmath>
#if defined(__has_include)
#if __has_include(<cuda_bf16.h>)
#include <cuda_bf16.h>
#define PARALLAX_HAS_CUDA_BF16 1
#endif
#endif
#include <math_constants.h>
#include <cstdint>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

__constant__ float c_rvq_T[20 * 64]; // [aa * 64 + stage*16 + c]
__constant__ float c_b62_T[20 * 20]; // [q_aa * 20 + t_aa]
__constant__ float c_m3di[20 * 20];  // [q_3di * 20 + t_3di]
__device__ __constant__ float c_tconf_sqrt[8] = {
    1.0f, 0.0f, 0.40824829f, 0.57735027f, 0.70710678f, 0.81649658f, 0.91287093f, 1.0f
};
__constant__ float c_rvq_conf[8] = {
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
};

struct _CudaTokV2Ctx {
    const float* q_p3_lut256;       // (wave_res, 256) float32: exact logf(fmaxf(1e-6f, sum exp_prof * c256))
    const int8_t* q_z_i8;           // (L_q, 64) int8, 16-byte aligned rows
    const int8_t* d_cb_i8;          // (4, 256, 16) int8 (16 KB L1/SMEM-resident PQ codebook)
    const uint8_t* q_phi_u8;        // (L_q,) uint8
    const uint8_t* q_tok_bias_u8;   // (L_q,) uint8 (0.05 nat/step)
    const uint8_t* t_p3_vq;         // (L_t,) uint8
    const uint32_t* t_tok_pq4;      // (L_t,) uint32
    const uint8_t* t_tok_bias_u8;   // (L_t,) uint8 (0.05 nat/step)
    int64_t q_lut_base_qp;          // base residue offset for this query wave
    float phi_t_lut8[8];
    float w_tok;
    float kappa_over_denom;
    float psi_tok;
    int32_t enabled;
    const int8_t* q_dm_i8;
    const int8_t* q_dp_i8;
};

__device__ __forceinline__ int32_t _dp4a_s8(int32_t a, int32_t b, int32_t c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* pa = reinterpret_cast<const int8_t*>(&a);
    const int8_t* pb = reinterpret_cast<const int8_t*>(&b);
    return c + (int32_t)pa[0]*pb[0] + (int32_t)pa[1]*pb[1] + (int32_t)pa[2]*pb[2] + (int32_t)pa[3]*pb[3];
#endif
}

__device__ __forceinline__ int32_t _dp4a_i4(int4 a, int4 b, int32_t c) {
    c = _dp4a_s8(a.x, b.x, c);
    c = _dp4a_s8(a.y, b.y, c);
    c = _dp4a_s8(a.z, b.z, c);
    return _dp4a_s8(a.w, b.w, c);
}

__global__ void __launch_bounds__(256) tok_v2_precompute_wave_luts_kernel(
    int64_t base_qp,
    int32_t wave_res,
    const int8_t* __restrict__ q_3di_prof_flat,
    const float* __restrict__ d_c256_f32,
    const float* __restrict__ d_exp_prof_lut,
    float* __restrict__ out_p3_lut256
) {
    const int32_t local_r = (int32_t)blockIdx.x;
    if (local_r >= wave_res) return;
    const int64_t qp = base_qp + (int64_t)local_r;
    const int v = (int)threadIdx.x;

    __shared__ float sh_ep[20];
    if (v < 20) {
        sh_ep[v] = __ldg(&d_exp_prof_lut[(uint8_t)__ldg(&q_3di_prof_flat[qp * 20 + v])]);
    }
    __syncthreads();

    const float* __restrict__ cr = d_c256_f32 + (v * 20);
    float acc_p3 = 0.0f;
    #pragma unroll
    for (int a = 0; a < 20; ++a) {
        acc_p3 += sh_ep[a] * __ldg(&cr[a]);
    }
    out_p3_lut256[(int64_t)local_r * 256 + v] = logf(fmaxf(1e-6f, acc_p3));
}

template<int V>
__global__ void __launch_bounds__(256) profile_packets_kernel(
    int64_t base, int rows, const int8_t* __restrict__ packed,
    const float* __restrict__ centroid, const float* __restrict__ exponential,
    float* __restrict__ table
) {
    static_assert(V==4 || V==6 || V==8);
    __shared__ float query[V][20];
    const int v=threadIdx.x;
    const int64_t first=int64_t(blockIdx.x)*V;
    if(v<V*20){
        int64_t r=first+v/20;
        query[v/20][v%20]=r<rows ? __ldg(exponential+(uint8_t)packed[20*(base+r)+v%20]) : 0.f;
    }
    __syncthreads();
    float sums[V]={};
    #pragma unroll
    for(int a=0;a<20;++a){
        float y=__ldg(centroid+v*20+a);
        #pragma unroll
        for(int i=0;i<V;++i)sums[i]+=query[i][a]*y;
    }
    #pragma unroll
    for(int i=0;i<V;++i)sums[i]=logf(fmaxf(1e-6f,sums[i]));
    float *out=table+first*256;
    if constexpr(V==8){
        auto sector=reinterpret_cast<float4*>(out)+2*v;
        sector[0]=make_float4(sums[0],sums[1],sums[2],sums[3]);
        sector[1]=make_float4(sums[4],sums[5],sums[6],sums[7]);
    }else reinterpret_cast<float4*>(out)[v]=make_float4(sums[0],sums[1],sums[2],sums[3]);
    if constexpr(V==6)reinterpret_cast<float2*>(out+4*256)[v]=make_float2(sums[4],sums[5]);
}

// Constant offsets let all kernels consume this small launch argument
// directly rather than copying its dynamic array to each thread's stack.
__device__ __forceinline__ float token_phi(const _CudaTokV2Ctx& ctx,int b) {
    float x0=(b&1)?ctx.phi_t_lut8[1]:ctx.phi_t_lut8[0];
    float x1=(b&1)?ctx.phi_t_lut8[3]:ctx.phi_t_lut8[2];
    float x2=(b&1)?ctx.phi_t_lut8[5]:ctx.phi_t_lut8[4];
    float x3=(b&1)?ctx.phi_t_lut8[7]:ctx.phi_t_lut8[6];
    return (b&4) ? ((b&2) ? x3 : x2) : ((b&2) ? x1 : x0);
}

__device__ __forceinline__ float query_profile(const _CudaTokV2Ctx &ctx,
        int64_t qp,int v,const int8_t* __restrict__ profile) {
    if (ctx.enabled == 2) {
        // Same accumulation order and logf as tok_v2_precompute_wave_luts_kernel.
        const float* __restrict__ lut=ctx.q_p3_lut256;
        const float* __restrict__ center=lut+256+v*20;
        float acc=0.f;
        #pragma unroll
        for(int a=0;a<20;++a) {
            float x=__ldg(lut+(uint8_t)__ldg(profile+qp*20+a));
            acc+=x*__ldg(center+a);
        }
        return logf(fmaxf(1e-6f,acc));
    }
    return __ldg(&ctx.q_p3_lut256[(qp-ctx.q_lut_base_qp)*256+v]);
}

__device__ __forceinline__ float _eval_tok_v2_lut(
    const _CudaTokV2Ctx& ctx, int64_t qp, int64_t tp, int c_code, float b3_val, const int8_t* profile
) {
    const uint8_t v = __ldg(&ctx.t_p3_vq[tp]);
    const float s3_net = query_profile(ctx,qp,v,profile) - b3_val;

    const uint8_t p_u8 = __ldg(&ctx.q_phi_u8[qp]);
    const float w_eff = ctx.w_tok * ((float)p_u8 * (1.0f / 255.0f)) * token_phi(ctx,c_code);
    if (!(w_eff > 0.0f)) return s3_net;

    const uint32_t pk = __ldg(&ctx.t_tok_pq4[tp]);
    const int4* __restrict__ qr = reinterpret_cast<const int4*>(ctx.q_z_i8 + (qp * 64));
    const int4* __restrict__ cb4 = reinterpret_cast<const int4*>(ctx.d_cb_i8);
    int32_t d_i32 = _dp4a_i4(__ldg(qr + 0), __ldg(cb4 + (int)(pk & 255u)), 0);
    d_i32 = _dp4a_i4(__ldg(qr + 1), __ldg(cb4 + 256 + (int)((pk >> 8) & 255u)), d_i32);
    d_i32 = _dp4a_i4(__ldg(qr + 2), __ldg(cb4 + 512 + (int)((pk >> 16) & 255u)), d_i32);
    d_i32 = _dp4a_i4(__ldg(qr + 3), __ldg(cb4 + 768 + (int)((pk >> 24) & 255u)), d_i32);

    const float ell = (float)d_i32 * ctx.kappa_over_denom - ctx.psi_tok;
    const float b_tok = 0.025f * (float)((int)__ldg(&ctx.q_tok_bias_u8[qp]) + (int)__ldg(&ctx.t_tok_bias_u8[tp]));
    return (1.0f - w_eff) * s3_net + w_eff * (ell - b_tok);
}


__device__ __forceinline__ float _eval_sym_evo_device(
    const _CudaTokV2Ctx& ctx, int64_t qp, int qa, int ta, uint16_t rv, int conf_code
) {
    const float rg = c_rvq_conf[conf_code & 7];
    const int r0 = rv & 15, r1 = 16 + ((rv >> 4) & 15), r2 = 32 + ((rv >> 8) & 15), r3 = 48 + ((rv >> 12) & 15);
    const float dm_qa = rg * (c_rvq_T[qa * 64 + r0] + c_rvq_T[qa * 64 + r1] + c_rvq_T[qa * 64 + r2] + c_rvq_T[qa * 64 + r3]);
    const float base = c_b62_T[qa * 20 + ta] + dm_qa;
    if (ctx.q_dm_i8 == nullptr || ctx.q_dp_i8 == nullptr) {
        return base;
    }
    const int8_t* __restrict__ qdm = ctx.q_dm_i8 + qp * 20;
    const int8_t* __restrict__ qdp = ctx.q_dp_i8 + qp * 20;
    int32_t cov_i32 = 0;
    #pragma unroll
    for (int x = 0; x < 20; ++x) {
        const float dm_x = rg * (c_rvq_T[x * 64 + r0] + c_rvq_T[x * 64 + r1] + c_rvq_T[x * 64 + r2] + c_rvq_T[x * 64 + r3]);
        const int m_i8 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, dm_x * 32.0f)));
        cov_i32 += (int32_t)__ldg(qdp + x) * m_i8;
    }
    return (base + (float)__ldg(qdm + ta) * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
}

// =============================================================================
// Shared helpers: conflict-free uniform-aa warp-shuffle substitution score
// =============================================================================
template <bool NEED_JNT, bool HAS_PROF>
__device__ __forceinline__ void _warp_sub_score(
    int lane, int aa, bool active_j, bool ta_valid, bool ta_stop,
    int ta, int t3d, int r0, int r1, int r2, int r3, float t_bi,
    int64_t qp, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int8_t* __restrict__ q_3di_prof_flat,
    const float* __restrict__ sh_rvq, const float* __restrict__ sh_b62, const float* __restrict__ sh_m3di,
    bool has_tbias, float stop_pen, float neg_val,
    float& se, float& sj, int64_t tp_g = -1, const _CudaTokV2Ctx* tok_ctx = nullptr
) {
    se = neg_val; sj = neg_val;
    if (aa < 20) {
        float b_lane = (lane < 20) ? sh_b62[aa * 20 + lane] : 0.0f;
        float r01_lane = sh_rvq[aa * 64 + lane];
        float r23_lane = sh_rvq[aa * 64 + 32 + lane];
        float s_b62 = __shfl_sync(0xffffffffu, b_lane, ta);
        float s_r0 = __shfl_sync(0xffffffffu, r01_lane, r0);
        float s_r1 = __shfl_sync(0xffffffffu, r01_lane, 16 + r1);
        float s_r2 = __shfl_sync(0xffffffffu, r23_lane, r2);
        float s_r3 = __shfl_sync(0xffffffffu, r23_lane, 16 + r3);
        float s3_v = 0.0f, al = 0.0f;
        if constexpr (NEED_JNT) {
            float al_q = q_alpha_flat[qp];
            if (al_q > 0.0f) {
                int t3_st = t3d & 0x1F;
                al = fminf(1.0f, al_q * c_tconf_sqrt[(t3d >> 5) & 7]);
                if constexpr (HAS_PROF) {
                    float pv = (lane < 20) ? ((float)q_3di_prof_flat[qp * 20 + lane] * 0.0625f) : 0.0f;
                    s3_v = __shfl_sync(0xffffffffu, pv, t3_st);
                } else {
                    int q3_st = (int)(q_3di_flat[qp] & 0x1F);
                    float mv = (lane < 20 && q3_st < 20) ? sh_m3di[q3_st * 20 + lane] : 0.0f;
                    s3_v = __shfl_sync(0xffffffffu, mv, t3_st);
                }
            }
        }
        if (active_j) {
            if (ta_valid) {
                float s_evo = (tok_ctx != nullptr && tok_ctx->q_dm_i8 != nullptr && tok_ctx->q_dp_i8 != nullptr)
                    ? _eval_sym_evo_device(*tok_ctx, qp, aa, ta, (uint16_t)(r0 | (r1 << 4) | (r2 << 8) | (r3 << 12)), (t3d >> 5) & 7)
                    : (s_b62 + c_rvq_conf[(t3d >> 5) & 7] * (s_r0 + s_r1 + s_r2 + s_r3));
                se = s_evo;
                if constexpr (NEED_JNT) {
                    if (al > 0.0f) {
                        float bi = has_tbias ? (0.5f * (q_bias_flat[qp] + t_bi)) : q_bias_flat[qp];
                        float s_str = s3_v - bi;
                        if constexpr (HAS_PROF) {
                            if (tok_ctx != nullptr && tok_ctx->enabled && tp_g >= 0) {
                                s_str = _eval_tok_v2_lut(*tok_ctx, qp, tp_g, (t3d >> 5) & 7, bi, q_3di_prof_flat);
                            }
                        }
                        sj = (1.0f - al) * s_evo + al * s_str;
                    } else {
                        sj = s_evo;
                    }
                } else {
                    sj = s_evo;
                }
            } else {
                se = ta_stop ? stop_pen : -0.25f;
                sj = se;
            }
        }
    } else if (active_j) {
        se = (aa == 20 || ta_stop) ? stop_pen : -0.25f;
        sj = se;
    }
}

__device__ __forceinline__ float _warp_solve_E_f32(
    float M_lane, float E_0, int lane, float go, float ge, float lane_ge, float lp1_ge
) {
    float P = (lane == 0) ? fmaxf(E_0, M_lane - go + ge) : (M_lane - go + lp1_ge);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        float tmp = __shfl_up_sync(0xffffffffu, P, d);
        if (lane >= d) P = fmaxf(P, tmp);
    }
    float P_prev = __shfl_up_sync(0xffffffffu, P, 1);
    return (lane == 0) ? E_0 : (P_prev - lane_ge);
}

__device__ __forceinline__ float2 _f2_max(float2 a, float2 b) { return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y)); }
__device__ __forceinline__ float2 _f2_add(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 _f2_sub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 _f2_shfl_up(float2 v, int d) {
    return make_float2(__shfl_up_sync(0xffffffffu, v.x, d), __shfl_up_sync(0xffffffffu, v.y, d));
}
__device__ __forceinline__ float2 _f2_shfl_down(float2 v, int d) {
    return make_float2(__shfl_down_sync(0xffffffffu, v.x, d), __shfl_down_sync(0xffffffffu, v.y, d));
}

template <bool COMPUTE_JNT>
__device__ __forceinline__ float2 _warp_solve_E_f2(
    float2 M_lane, float2 E_0, int lane, float2 v_go, float2 v_ge, float2 v_lge, float2 v_lp1ge
) {
    float ex = _warp_solve_E_f32(M_lane.x, E_0.x, lane, v_go.x, v_ge.x, v_lge.x, v_lp1ge.x);
    float ey = COMPUTE_JNT ? _warp_solve_E_f32(M_lane.y, E_0.y, lane, v_go.y, v_ge.y, v_lge.y, v_lp1ge.y) : 0.0f;
    return make_float2(ex, ey);
}

// =============================================================================
// 1. DUAL-CHANNEL EXACT FLOAT32 DP SCORE: WARP-PER-PAIR (32 cols/strip) + CTA-1024 (1024 cols/strip)
//    Exact IEEE-754 float32 arithmetic matching CPU fsw3_dual_fp32_scalar_cpp (zero fp16 drift or overflow).
// =============================================================================

// Negative finite values are not candidates for a local-alignment maximum.
// Positive IEEE-754 float32 values are ordered by their integer bit patterns.
// The clamp applies after the three-way maximum: no downcast of any score.
__device__ __forceinline__ float local_max3(float d,float i,float e) {
#if __CUDA_ARCH__ >= 900 && __CUDACC_VER_MAJOR__ >= 12
    return __int_as_float(__vimax3_s32_relu(__float_as_int(d),__float_as_int(i),__float_as_int(e)));
#else
    return fmaxf(fmaxf(d,i),fmaxf(e,0.f));
#endif
}
// Two matrix products share one wavefront. Signed 8-bit inputs give a
// worst-case absolute sum <= 64*128^2 < 2^24; the integer MMA, integer
// accumulators and final conversion to float are all lossless. The
// covariance uses 20 bytes plus twelve exact zeros, never an inferred
// score or a truncation. All float additions retain their original order.
namespace packet {
__device__ __forceinline__ int4 gram_step(int4 previous,int4 a,int q0,int q1) {
#if __CUDA_ARCH__ >= 800
    int4 out;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
                 : "=r"(out.x),"=r"(out.y),"=r"(out.z),"=r"(out.w)
                 : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(q0),"r"(q1),
                   "r"(previous.x),"r"(previous.y),"r"(previous.z),"r"(previous.w));
    return out;
#else
    // The host rejects any binary compiled for an older instruction set.
    return previous;
#endif
}


constexpr int W=2, WideWarps=4;
// Eight 16-byte accesses form one shared-memory transaction. Tensor
// producers vary in (group parity, x), consumers in g=lane%8. Fold the
// two distinguishing sector bits into bits one and two of the bank so
// each transaction visits all eight banks, in both directions.
__device__ __forceinline__ int bank(int g,int sector,int tick){
    return g ^ (10 * (sector ^ ((tick >> 1) & 3)));
}
template<bool Trace,int Warps=W> struct Board {
    // The low four bits of a systolic tick select a row of this ring.
    // Entries contain two token and two covariance products per column.
    int4 gram[Warps][16][32];
    float2 column[Warps][16][32];
    float4 info[Warps][96],transfer[Warps][Trace?96:32];
    int dm[Warps][6][64];
    float sub[Warps][22][2][32];
    int tmp[Warps][2][5][32];
    float rvq[1280],b62[400];
};

// Each group of four lanes contributes a pair of 16-byte target fragments.
// The partly filled 32-byte fragment uses words 0..3 and word 4 only.
struct Query {
    int4 token;
    int cov0,cov1;
};

// A warp owns a matrix. Each lane owns two adjacent target positions and
// visits them at query row tick-lane. A warp only communicates at the two
// edges of a 64-column strip, so a frontier of two float2 per query row
// suffices for both reading frames and for arbitrarily long targets.
// A positive local path starts at a diagonal (all penalties are
// nonnegative). Carry seven integer counters, not an approximate span.
//   a = 16 query steps | 16 target steps
//   b = 12 diagonals | 12 identities | 8 low insertion bits
//   c = 4 high insertion bits | 12 frameshifts | 16 gap opens
// Overlapping words are safe because additions are guarded at the
// caller by the representable numbers of query and target steps.
struct Path {
    float h;
    unsigned a,b,c;

    __device__ Path up() const {
        return {__shfl_up_sync(~0u,h,1),__shfl_up_sync(~0u,a,1),
                __shfl_up_sync(~0u,b,1),__shfl_up_sync(~0u,c,1)};
    }
    __device__ Path down(int k) const {
        return {__shfl_down_sync(~0u,h,k),__shfl_down_sync(~0u,a,k),
                __shfl_down_sync(~0u,b,k),__shfl_down_sync(~0u,c,k)};
    }
    __device__ float4 pack() const {
        return make_float4(h,__uint_as_float(a),__uint_as_float(b),__uint_as_float(c));
    }
    __device__ static Path load(float4 v){
        return {v.x,__float_as_uint(v.y),__float_as_uint(v.z),__float_as_uint(v.w)};
    }
    __device__ void choose(int &where, Path y, int pos){
        const bool take=(y.h>h)||(y.h==h&&pos<where);
        if(take){*this=y;where=pos;}
    }
    __device__ void unpack(int* dst,int where,int step) const {
        const int ins=int((b>>24)|((c&15)<<8));
        const int id=int((b>>12)&4095), t=int(a>>16);
        const int qi=where>>16,tj=where&65535;
        dst[0]=h>0.f?qi+step-int(a&65535):0;
        dst[1]=h>0.f?qi:0;
        dst[2]=h>0.f?tj+1-t:0;
        dst[3]=h>0.f?tj:0;
        dst[4]=ins+t;
        dst[5]=id;
        dst[6]=int(b&4095)-id;
        dst[7]=int(c>>16);
        dst[8]=int((c>>4)&4095);
    }
};

template<int S,bool Wide> struct TraceClock {
    static constexpr int H=S==1?1:4;
    Path prev[2][H],vert[2][S],old[H],pred[H],last,ext,best;
    int where;
    float local;
    double carry;
    __device__ void shift(int lane,int u,float4* transfer,int n){
        const Path l=last.up(),e=ext.up();
        const float4* slot=transfer+(u&31);
        last=lane?l:(Wide&&u>=n?Path{}:Path::load(slot[0]));
        ext=lane?e:(Wide&&u>=n?Path{}:Path::load(slot[32]));
        if constexpr(Wide){
            const double f=__shfl_up_sync(~0u,carry,1);
            carry=lane?f:(u<n?__hiloint2double(__float_as_int(slot[64].x),__float_as_int(slot[64].y)):0.);
            const float sh=__shfl_up_sync(~0u,local,1);
            local=(lane&15)?sh:-1.e9f;
        }
        #pragma unroll
        for(int k=0;k<H;++k)pred[k]=old[k];
        #pragma unroll
        for(int k=H-1;k>0;--k)old[k]=old[k-1];
        old[0]=last;
    }
    __device__ void step(int c,int row,int j,float score,bool ident,float go,float ge,float fs,bool valid){
        Path diag=pred[S-1];
        int delta=S;
        if constexpr(S==3){
            if(pred[1].h-fs>diag.h){diag=pred[1];diag.h-=fs;delta=2;}
            if(pred[3].h-fs>diag.h){diag=pred[3];diag.h-=fs;delta=4;}
        }
        diag.h+=score;
        diag.a+=unsigned(delta)+(1u<<16);
        diag.b+=1u+(unsigned(ident)<<12);
        diag.c+=(delta!=S)?(1u<<4)+(1u<<16):0u;
        #pragma unroll
        for(int k=0;k<H;++k)pred[k]=prev[c][k];
        const Path before=prev[c][S-1],gap=vert[c][S-1];
        const bool keep_i=gap.h-ge>before.h-go;
        Path ins=keep_i?gap:before;
        ins.h=fmaxf(before.h-go,gap.h-ge);
        ins.a+=S;
        ins.b+=1u<<24;
        ins.c+=unsigned(ins.b<(1u<<24))+(unsigned(!keep_i)<<16);
        const bool keep_e=ext.h-ge>last.h-go;
        Path del=keep_e?ext:last;
        del.h=fmaxf(last.h-go,ext.h-ge);
        del.a+=1u<<16;
        del.c+=unsigned(!keep_e)<<16;
        if constexpr(Wide){
            // The checkpoint walk accumulates the warp offsets in double,
            // unlike its score-only counterpart. The direction bit still
            // compares the two immediate single-precision predecessors.
            const int r=j&31,w=(j>>5)&31;
            const float main=fmaxf(0.f,fmaxf(diag.h,ins.h));
            if(!r && !w && j)local=del.h;
            const float alone=local-float(r)*ge;
            const double step=32.*double(ge);
            del.h=w?fmaxf(alone,float((carry-double(w)*step)-double(r)*double(ge))):alone;
            if(r==31){
                const double right=fmax(double(fmaxf(main,alone))-double(go),double(alone)-double(ge));
                carry=fmax(w?carry:-1.e9,right+double(w+1)*step);
            }
            local=fmaxf(local,(main-go)+float(r+1)*ge);
        }
        const Path gap_best=ins.h>del.h?ins:del;
        last=gap_best.h>diag.h?gap_best:diag;
        last=last.h>0.f?last:Path{};
        ext=del;
        #pragma unroll
        for(int k=S-1;k>0;--k)vert[c][k]=vert[c][k-1];
        vert[c][0]=ins;
        #pragma unroll
        for(int k=H-1;k>0;--k)prev[c][k]=prev[c][k-1];
        prev[c][0]=last;
        if(valid && last.h>best.h){best=last;where=(row<<16)|j;}
    }
};


// Identify the support of the learned fields in an interval. No index or
// learned threshold participates: a phase can be represented by the direct
// amino-acid score iff every valid row has zero structural mixing and both
// signed-byte correction vectors are identically zero. Unrecognized letters
// already have zero charge in the dense kernel. A nonzero component is never
// discarded, even if all its dot products happen to cancel.
__global__ void packet_support(int n,const int* q,const int* off,const int* len,
        const int64_t* starts,const uint8_t* aa,const float* alpha,
        const int8_t* dm,const int8_t* dp,uint8_t* color){
    const int p=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(p>=n)return;
    const int lane=threadIdx.x&31;
    const int64_t base=starts[q[p]]+off[p];
    unsigned planes=0;
    for(int k=lane;k<len[p];k+=32){
        const int64_t at=base+k;
        unsigned code=0;
        #pragma unroll
        for(int b=0;b<5;++b){
            code|=__ldg(reinterpret_cast<const unsigned*>(dm)+5*at+b);
            code|=__ldg(reinterpret_cast<const unsigned*>(dp)+5*at+b);
        }
        if(aa[at]<20 && (code || alpha[at]>0.f))planes|=1u<<(k%3);
    }
    #pragma unroll
    for(int s=16;s;s/=2)planes|=__shfl_down_sync(~0u,planes,s);
    if(!lane)color[p]=__popc(planes)>1?4:__ffs(planes);
}

// Convert 24 consecutive profile rows to three packets of eight codons
// per letter. The dense consumer is finished with this bank. Each block
// owns a disjoint set of 32 letters, including any padded last packet.
__global__ void transpose_planes(float* table,int height){
    __shared__ float x[24][33];
    const int lane=threadIdx.x&31, side=threadIdx.x>>5;
    const int tag=(blockIdx.x%8)*32+lane;
    auto ptr=table+int64_t(blockIdx.x/8)*24*256+tag*8;
    #pragma unroll
    for(int r=0;r<3;r++)x[r*8+side][lane]=int64_t(blockIdx.x/8)*24+8*r+side<height?ptr[2048*r+side]:0.f;
    __syncthreads();
    #pragma unroll
    for(int r=0;r<3;r++)ptr[2048*r+side]=x[side*3+r][lane];
}

// A wave of consecutive strips belongs to a single matrix. A warp
// emits one frontier at lane 31 per tick. The next warp consumes its
// eight-row packet after a 32-lane flight plus one batch. At either
// side of a block barrier the read and write segments are separated
// by nine slots in the 32-entry ring, with no partial overlap.
struct PacketOutput {
    int job;
    Path best[WideWarps];
    int position[WideWarps];
    float2 score[WideWarps];
};
template<int S,bool Wide,bool Trace,int Planes=-1>
__global__ void __launch_bounds__(32*(Wide?WideWarps:W)) packet_dp(
    int P,const int *pq,const int *pt,const int *po,const int *pl,
    const int64_t *qo,const uint8_t *qa,const float *qal,const float *qbi,
    const int64_t *to,const uint8_t *ta,const uint8_t *t3,const uint16_t *trvq,const uint8_t *tbi,
    float2* boundary,int ldm,int *cursor,float go,float ge,float fs,float stop,
    float go_j,float ge_j,float fs_j,int rev,float *oe,float *oj,_CudaTokV2Ctx tok,int* paths,const uint8_t* support
){
#if __CUDA_ARCH__ >= 800
    constexpr int Pitch=Planes<0?1:3;
    constexpr bool Active=Planes!=0;
    static_assert(Pitch==1 || (S==3 && !Wide && !Trace));
    extern __shared__ int4 smem[];
    constexpr int Warps=Wide?WideWarps:W;
    auto& ring=*reinterpret_cast<Board<Trace||Pitch==3,Warps>*>(smem);
    __shared__ PacketOutput finish;
    constexpr int B=Warps*32,H=S==1?1:4;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int x=lane&3, group=lane>>2, lane_offset=lane&7,sector=lane>>3;
    const auto z=make_float2(0,0),g=make_float2(go,go_j),d=make_float2(ge,ge_j),f=make_float2(fs,fs_j);
    const int4 *lut=reinterpret_cast<const int4*>(tok.d_cb_i8);
    float2 *bnd=boundary+int64_t(Wide?blockIdx.x:blockIdx.x*W+warp)*ldm*(Trace?(Wide?6:4):2);
    for(int i=threadIdx.x;i<1280;i+=B)ring.rvq[i]=c_rvq_T[i];
    for(int i=threadIdx.x;i<400;i+=B)ring.b62[i]=c_b62_T[i];
    __syncthreads();
    while(true){
        int p;
        if constexpr(Wide){
            __syncthreads();
            if(!threadIdx.x)finish.job=atomicAdd(cursor,1);
            __syncthreads();
            p=finish.job;
        }else{
            const int id=!lane?atomicAdd(cursor,1):0;
            p=__shfl_sync(~0u,id,0);
        }
        if(p>=P)break;
        const int color=support?support[p]:4;
        if constexpr(Planes==0){if(color)continue;}
        else if constexpr(Planes==1){if(unsigned(color-1)>=3)continue;}
        else if(color!=4)continue;
        const int q=pq[p],t=pt[p];
        const int64_t start=qo[q]+po[p];
        int pad=0,segment=0;
        if constexpr(Planes==1){
            // Rotate the triplet so its single nontrivial observation is
            // first. Extend backwards at most one packet to align all eight
            // simultaneous matrix products. The negative packet, if any,
            // contains no observed query residue in this phase.
            const int first=(4-color)%3;
            const int part=int((start-tok.q_lut_base_qp+24-first)%24);
            pad=first+part-part%3;
            segment=part%3;
        }else if constexpr(Planes<0)pad=int((start-tok.q_lut_base_qp)&7);
        const int64_t qs=start-pad;
        const int n=pl[p]+pad,steps=(n+Pitch-1)/Pitch;
        const int64_t ts=to[t];
        const int m=int(to[t+1]-ts);
        float2 best=z;
        Path candidate{};int where=0;
        for(int base=0;pl[p]>=S && base<m;base+=64*(Wide?Warps:1)){
            const int t0=base+(Wide?64*warp:0);
            if constexpr(Wide)__syncthreads();
            float conf[2],tb[2],phi[2];int code[2],bt[2],letter[2];
            unsigned keys[2];
            #pragma unroll
            for(int c=0;c<2;++c){
                const int j=t0+2*lane+c;
                const int64_t k=ts+(rev?m-1-j:j);
                const int y=j<m?ta[k]:20,b=j<m?t3[k]:0,r=j<m?trvq[k]:0;
                conf[c]=y<20?c_tconf_sqrt[b>>5]:0.f;
                tb[c]=tbi && j<m?.02f*tbi[k]:0.f;
                phi[c]=token_phi(tok,b>>5);
                code[c]=j<m?tok.t_p3_vq[k]:0;
                bt[c]=j<m?tok.t_tok_bias_u8[k]:0;
                keys[c]=j<m?tok.t_tok_pq4[k]:0;
                letter[c]=min(21,y);
                const float shrink=c_rvq_conf[b>>5];
                #pragma unroll
                for(int h=0;h<5;++h){
                    uint32_t bits=0;
                    #pragma unroll
                    for(int a=0;a<4;++a){
                        const int aa=4*h+a;
                        const float* row=ring.rvq+64*aa;
                        const float val=shrink*(row[r&15]+row[16+((r>>4)&15)]+row[32+((r>>8)&15)]+row[48+(r>>12)]);
                        ring.sub[warp][aa][c][lane]=y<20?ring.b62[aa*20+y]+val:(y==20?stop:-.25f);
                        const int mb=__float2int_rn(fminf(127.f,fmaxf(-127.f,val*32.f)));
                        bits|=uint32_t(uint8_t(mb))<<(8*a);
                    }
                    ring.tmp[warp][c][h][lane]=y<20?int(bits):0;
                }
                ring.sub[warp][20][c][lane]=stop;
                ring.sub[warp][21][c][lane]=y==20?stop:-.25f;
            }
            __syncwarp();
            int4 A[4][3];
            #pragma unroll
            for(int s=0;s<4;++s){
                const int j=group+8*s;
                unsigned a=__shfl_sync(~0u,keys[0],j),b=__shfl_sync(~0u,keys[1],j);
                const int ix=x*256;
                const int4 ka=__ldg(lut+ix+((a>>(8*x))&255));
                const int4 kb=__ldg(lut+ix+((b>>(8*x))&255));
                A[s][0]=make_int4(ka.x,kb.x,ka.y,kb.y);
                A[s][1]=make_int4(ka.z,kb.z,ka.w,kb.w);
                A[s][2]=make_int4(ring.tmp[warp][0][x][j],ring.tmp[warp][1][x][j],
                                  x?0:ring.tmp[warp][0][4][j],x?0:ring.tmp[warp][1][4][j]);
            }
            TraceClock<S,Wide> tracer{};
            float4* path_edge=reinterpret_cast<float4*>(bnd);
            const auto times=[](float2 v,int k){return make_float2(v.x*float(k),v.y*float(k));};
            const int r0=(2*lane)&31,w=((t0+2*lane)>>5)&31;
            const auto wstep=times(d,32),wx=times(wstep,w),wn=times(wstep,w+1);
            const auto low=make_float2(-1.e9f,-1.e9f);
            float2 local=low;
            float2 prev[2][H]={},vert[2][S]={},old[H]={},prior_h[Pitch]={},prior_e[Pitch]={};
            // The consumer of fragment (s,x,b) reads its two scores at
            // tick u + group + 2*x + b, for query row u - 8*s + 2*x + b.
            Query delayed[4]={};
            auto transfer=[&](int u){
                const int i=Pitch*(u+group);
                const auto qr=qs+(i>=pad && i<n?i:pad);
                const int* dp=reinterpret_cast<const int*>(tok.q_dp_i8+20*qr);
                const bool valid=i>=pad && i<n && qa[qr]<20;
                return Query{__ldg(reinterpret_cast<const int4*>(tok.q_z_i8+64*qr)+x),
                             valid?__ldg(dp+x):0,(valid && x==0)?__ldg(dp+4):0};
            };
            float4 packet[2][2];
            auto load=[&](int u){
                if constexpr(Active){
                    const int i=u-8*sector;
                    const int64_t slot=qs-tok.q_lut_base_qp+Pitch*i;
                    const int64_t where=unsigned(i)<unsigned(steps) && slot>=0?
                        slot+(Planes==1?7*segment:0):0;
                    const float4* row=reinterpret_cast<const float4*>(tok.q_p3_lut256+where*256);
                    #pragma unroll
                    for(int p=0;p<2;++p){
                        packet[p][0]=__ldg(row+2*code[p]);
                        packet[p][1]=__ldg(row+2*code[p]+1);
                    }
                }
            };
            auto qnext=Active?transfer(0):Query{};load(0);
            if constexpr(Active){
                #pragma unroll
                for(int j=0;j<8;j++){
                    ring.column[warp][j][lane]={};
                    ring.gram[warp][j][lane]={};
                }
                #pragma unroll
                for(int h=0;h<6;++h)ring.dm[warp][h][32+lane]=0;
            }
            ring.info[warp][lane]=make_float4(__uint_as_float(0x141414u),0.f,0.f,0.f);
            constexpr int Batch=Active?8:4;
            constexpr int skew=32+Batch;
            const int last_warp=Wide?min(Warps-1,(m-1-base)/64):0;
            for(int time=0;time<steps+31+last_warp*skew;time+=Batch){
                const int origin=time-(Wide?warp*skew:0);
                if constexpr(Wide){
                    __syncthreads();
                    if(origin<0 || origin>=steps+31 || t0>=m)continue;
                }
                __syncwarp();
                if(!(origin&31)){
                    const int r=origin+lane;
                    const int i=Pitch*r;
                    unsigned letters=0;
                    #pragma unroll
                    for(int b=0;b<Pitch;++b){
                        if(!Wide || warp==0){
                        if constexpr(Trace){
                            #pragma unroll
                            for(int k=0;k<(Wide?3:2);++k)
                                ring.transfer[warp][lane+k*32]=(t0 && i<n)?path_edge[k*ldm+i]:float4{};
                        }else{
                            ring.transfer[warp][lane+b*32]=(t0 && i+b<n)?reinterpret_cast<float4*>(bnd)[i+b]:float4{};
                        }
                        }
                        unsigned a=(i+b>=pad && i+b<n)?min(21,int(qa[qs+i+b])):20;
                        letters|=a<<(8*b);
                    }
                    const int64_t qr=qs+(i<n && i>=pad?i:pad);
                    const auto data=Active?make_float4(__uint_as_float(letters+unsigned(tok.q_tok_bias_u8[qr])*(1u<<24)),
                        (letters&255)<20?fmaxf(0.f,qal[qr]):0.f,qbi[qr],tok.w_tok*(float(tok.q_phi_u8[qr])*(1.f/255.f))):
                        make_float4(__uint_as_float(letters),0,0,0);
                    ring.info[warp][32+(r&63)]=data;
                    if(origin&32)ring.info[warp][lane]=data;
                    if constexpr(Active){
                        const int* dm=reinterpret_cast<const int*>(tok.q_dm_i8+20*qr);
                        #pragma unroll
                        for(int h=0;h<5;++h)ring.dm[warp][h][r&63]=(letters&255)<20?__ldg(dm+h):0;
                        ring.dm[warp][5][r&63]=0;
                    }
                }
                if constexpr(Active) {
                    delayed[0]=qnext;qnext=transfer(origin+8);
                    #pragma unroll
                    for(int s=0;s<4;++s){
                        const auto v=delayed[s];
                        const auto left=gram_step({},A[s][0],v.token.x,v.token.y);
                        const auto tokdot=gram_step(left,A[s][1],v.token.z,v.token.w);
                        const auto cov=gram_step({},A[s][2],v.cov0,v.cov1);
                        const int w=group+2*x;
                        ring.gram[warp][(origin+w)&15][bank(group,s,w)]=make_int4(tokdot.x,tokdot.z,cov.x,cov.z);
                        ring.gram[warp][(origin+w+1)&15][bank(group,s,w+1)]=make_int4(tokdot.y,tokdot.w,cov.y,cov.w);
                    }
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        const auto extract=[&](float4 v){return (j&3)==0?v.x:(j&3)==1?v.y:(j&3)==2?v.z:v.w;};
                        const auto v=make_float2(extract(packet[0][j/4]),extract(packet[1][j/4]));
                        ring.column[warp][(origin+lane_offset+j)&15][lane]=v;
                    }
                    load(origin+8);
                    #pragma unroll
                    for(int d=3;d;d--)delayed[d]=delayed[d-1];
                }
                __syncwarp();
                #pragma unroll
                for(int cycle=0;cycle<Batch;++cycle){
                    const int u=origin+cycle;
                    const int tick=u-lane;
                    const float4 qi=ring.info[warp][32+(origin&63)-lane+cycle];
                    const auto p3=Active?ring.column[warp][(origin&8)+cycle][lane]:float2{};
                    const auto dot=Active?ring.gram[warp][(origin&8)+cycle][bank(lane_offset,sector,cycle)]:int4{};
                    #pragma unroll
                    for(int b=0;b<Pitch;++b){
                    const unsigned a=(__float_as_uint(qi.x)>>(8*b))&255u;
                    const int i=Pitch*tick+b;
                    float2 &last=prior_h[b],&ext=prior_e[b];
                    float2 pred[H],across;
                    if constexpr(Trace){
                        tracer.shift(lane,u,ring.transfer[warp],n);
                    }else{
                        const auto l=_f2_shfl_up(last,1),h=_f2_shfl_up(ext,1);
                        const float4 row=Wide && u>=n ? float4{} : ring.transfer[warp][b*32+(u&31)];
                        last=lane?l:make_float2(row.x,row.y);
                        ext=lane?h:make_float2(row.z,row.w);
                        if constexpr (Wide){
                            const auto s0=_f2_shfl_up(local,1);
                            local=r0?s0:(w?low:ext);
                            across=w?_f2_sub(ext,wx):low;
                        }
                        #pragma unroll
                        for(int k=0;k<H;++k)pred[k]=old[k];
                        #pragma unroll
                        for(int k=H-1;k>0;--k)old[k]=old[k-1];
                        old[0]=last;
                    }
                    float2 cell[2];
                    #pragma unroll
                    for(int c=0;c<2;++c){
                        float se=ring.sub[warp][a][c][lane],sj=se;
                        if(Active && !b){
                        const auto* word=ring.dm[warp][letter[c]>>2]+(tick&63);
                        const int dm=reinterpret_cast<const int8_t*>(word)[letter[c]&3];
                        const int cov=c?dot.w:dot.z;
                        se=(se+float(dm)*.03125f)+float(cov)*(1.f/4064.f);
                        const float bi=(tbi?.5f:1.f)*(qi.z+tb[c]);
                        const float alpha=fminf(1.f,qi.y*conf[c]);
                        const float net=(c?p3.y:p3.x)-bi;
                        const int value=c?dot.y:dot.x;
                        const float ell=float(value)*tok.kappa_over_denom-tok.psi_tok;
                        const float btk=.025f*float(int(__float_as_uint(qi.x)>>24)+bt[c]);
                        const float rel=fmaxf(0.f,qi.w*phi[c]);
                        const float mix=(1.f-rel)*net+rel*(ell-btk);
                        sj=(1.f-alpha)*se+alpha*mix;
                        }
                        if constexpr(Trace){
                            const int j=t0+2*lane+c;
                            tracer.step(c,i-pad,j,sj,a<20 && a==unsigned(letter[c]),go_j,ge_j,fs_j,
                                        i>=pad && i<n && j<m);
                        }else{
                            auto parent=pred[0];
                            if constexpr(S==3)parent=_f2_max(pred[2],_f2_sub(_f2_max(pred[1],pred[3]),f));
                            cell[c]=make_float2(parent.x+se,parent.y+sj);
                            #pragma unroll
                            for(int k=0;k<H;++k)pred[k]=prev[c][k];
                            const auto inc=vert[c][S-1];
                            if constexpr (Wide){
                                // Reproduce the original 1024-thread prefix scan for wide
                                // targets exactly, including both offsets and rounding.
                                // A warp first finishes *without* a carry from a prior
                                // warp. The warp-end local gap, not the global maximum,
                                // contributes to the independent second prefix.
                                const auto main=_f2_max(z,_f2_max(cell[c],inc));
                                const int r=r0+c;
                                const auto shift=times(d,r);
                                const auto active=_f2_sub(_f2_max(local,across),shift);
                                last=_f2_max(main,active);
                                if(r==31){
                                    const auto alone=_f2_sub(local,shift);
                                    const auto tail=_f2_max(_f2_sub(_f2_max(main,alone),g),_f2_sub(alone,d));
                                    const auto next=_f2_max(w?ext:low,_f2_add(tail,wn));
                                    ext=w==31?_f2_max(_f2_sub(last,g),_f2_sub(active,d)):next;
                                }
                                local=_f2_max(local,_f2_add(_f2_sub(main,g),times(d,r+1)));
                                cell[c]=t0+2*lane+c<m?last:z;
                            }else{
                                last=make_float2(local_max3(cell[c].x,inc.x,ext.x),local_max3(cell[c].y,inc.y,ext.y));
                                ext=_f2_max(_f2_sub(last,g),_f2_sub(ext,d));
                            }
                            const auto open=_f2_sub(last,g);
                            #pragma unroll
                            for(int k=S-1;k>0;--k)vert[c][k]=vert[c][k-1];
                            vert[c][0]=_f2_max(open,_f2_sub(inc,d));
                            #pragma unroll
                            for(int k=H-1;k>0;--k)prev[c][k]=prev[c][k-1];
                            prev[c][0]=last;
                        }
                    }
                    if constexpr(Trace){
                        if(lane==31 && t0+64<m && unsigned(i)<unsigned(n)){
                            float4* dst=Wide && warp+1<Warps?
                                ring.transfer[warp+1]+(i&31) : path_edge+i;
                            const int pitch=Wide && warp+1<Warps?32:ldm;
                            dst[0]=tracer.last.pack();
                            dst[pitch]=tracer.ext.pack();
                            if constexpr(Wide){
                                dst[2*pitch]=make_float4(__int_as_float(__double2hiint(tracer.carry)),
                                                        __int_as_float(__double2loint(tracer.carry)),0.f,0.f);
                            }
                        }
                    }else{
                        best.x=local_max3(best.x,cell[0].x,cell[1].x);
                        best.y=local_max3(best.y,cell[0].y,cell[1].y);
                        if(lane==31 && t0+64<m && unsigned(i)<unsigned(n)){
                            auto out=make_float4(last.x,last.y,ext.x,ext.y);
                            if(Wide && warp+1<Warps)ring.transfer[warp+1][i&31]=out;
                            else reinterpret_cast<float4*>(bnd)[i]=out;
                        }
                    }
                    }
                }
            }
            if constexpr(Trace) candidate.choose(where,tracer.best,tracer.where);
            __syncwarp();
        }
        if constexpr(Trace){
            #pragma unroll
            for(int k=16;k;k/=2)candidate.choose(where,candidate.down(k),__shfl_down_sync(~0u,where,k));
            if constexpr(Wide){
                if(!lane){finish.best[warp]=candidate;finish.position[warp]=where;}
                __syncthreads();
                if(!threadIdx.x){
                    for(int j=1;j<WideWarps;++j)candidate.choose(where,finish.best[j],finish.position[j]);
                    candidate.unpack(paths+int64_t(p)*9,where,S);
                }
            }else if(!lane)candidate.unpack(paths+int64_t(p)*9,where,S);
        }else{
            #pragma unroll
            for(int k=16;k;k/=2){
                best.x=fmaxf(best.x,__shfl_down_sync(~0u,best.x,k));
                best.y=fmaxf(best.y,__shfl_down_sync(~0u,best.y,k));
            }
            if constexpr(Wide){
                if(!lane)finish.score[warp]=best;
                __syncthreads();
                if(!threadIdx.x){
                    for(int j=1;j<WideWarps;++j)best=_f2_max(best,finish.score[j]);
                    oe[p]=best.x;oj[p]=best.y;
                }
            }else if(!lane){oe[p]=best.x;oj[p]=best.y;}
        }
        __syncwarp();
    }
#endif
}

// Report the concurrency and compiled ISA, not an assumed SM count.
extern "C" int parallax_cuda_packet_capacity(int step,int wide,int trace){
    auto fn=trace ? (step==1?(wide?packet_dp<1,true,true>:packet_dp<1,false,true>):
                             (wide?packet_dp<3,true,true>:packet_dp<3,false,true>)):
                    (step==1?(wide?packet_dp<1,true,false>:packet_dp<1,false,false>):
                             (wide?packet_dp<3,true,false>:packet_dp<3,false,false>));
    const size_t bytes=wide ? (trace?sizeof(Board<true,WideWarps>):sizeof(Board<false,WideWarps>)) :
                              (trace?sizeof(Board<true>):sizeof(Board<false>));
    cudaFuncAttributes props{};
    if(cudaFuncGetAttributes(&props,fn)!=cudaSuccess || props.binaryVersion<80 || props.ptxVersion<80){(void)cudaGetLastError();return 0;}
    if(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess){(void)cudaGetLastError();return 0;}
    int n=0;
    if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,fn,32*(wide?WideWarps:W),bytes)!=cudaSuccess){(void)cudaGetLastError();return 0;}
    if(step==3 && !trace && !wide){
        const size_t amount=sizeof(Board<true>);
        for(int k=0;k<2;++k){
            auto one=k?packet_dp<3,false,false,1>:packet_dp<3,false,false,0>;
            if(cudaFuncSetAttribute(one,cudaFuncAttributeMaxDynamicSharedMemorySize,amount)!=cudaSuccess){(void)cudaGetLastError();return 0;}
            int count=0;
            if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&count,one,32*W,amount)!=cudaSuccess || !count){(void)cudaGetLastError();return 0;}
        }
    }
    return (wide?WideWarps:W)*n;
}

extern "C" int parallax_cuda_packet_score(
    int P,const int *pq,const int *pt,const int *po,const int *pl,
    const int64_t *qo,const uint8_t *qa,const float *qal,const float *qbi,
    const int64_t *to,const uint8_t *ta,const uint8_t *t3,const uint16_t *trvq,const uint8_t *tbi,
    float2* boundary,int ldm,int workers,int *cursor,float go,float ge,float fs,float stop,
    float go_j,float ge_j,float fs_j,int rev,int step,int wide,float *oe,float *oj,cudaStream_t stream,const _CudaTokV2Ctx* ctx,int* paths,
    int height,uint8_t* support
){
    if(P<=0)return 0;
    const bool trace=paths!=nullptr;
    if((step!=1 && step!=3) || workers<W || workers%W || ldm<=0 || !ctx || ctx->enabled!=8 || !ctx->q_dm_i8 || !ctx->q_dp_i8)
        return int(cudaErrorInvalidValue);
    if(support){
        if(trace || wide || step!=3 || height<=0)return int(cudaErrorInvalidValue);
        packet_support<<<(P-1)/8+1,256,0,stream>>>(P,pq,po,pl,qo,qa,qal,ctx->q_dm_i8,ctx->q_dp_i8,support);
        auto a=cudaGetLastError();if(a!=cudaSuccess)return int(a);
    }
    auto e=cudaMemsetAsync(cursor,0,sizeof(int),stream);
    if(e!=cudaSuccess)return int(e);
    auto fn=trace ? (step==1?(wide?packet_dp<1,true,true>:packet_dp<1,false,true>):
                             (wide?packet_dp<3,true,true>:packet_dp<3,false,true>)):
                    (step==1?(wide?packet_dp<1,true,false>:packet_dp<1,false,false>):
                             (wide?packet_dp<3,true,false>:packet_dp<3,false,false>));
    const size_t bytes=wide ? (trace?sizeof(Board<true,WideWarps>):sizeof(Board<false,WideWarps>)) :
                              (trace?sizeof(Board<true>):sizeof(Board<false>));
    fn<<<(wide?workers:workers/W),32*(wide?WideWarps:W),bytes,stream>>>(P,pq,pt,po,pl,qo,qa,qal,qbi,to,ta,t3,trvq,tbi,boundary,ldm,cursor,
                                              go,ge,fs,stop,go_j,ge_j,fs_j,rev,oe,oj,*ctx,paths,support);
    e=cudaGetLastError();if(e!=cudaSuccess || !support)return int(e);
    transpose_planes<<<8*((height-1)/24+1),256,0,stream>>>(const_cast<float*>(ctx->q_p3_lut256),height);
    e=cudaGetLastError();if(e!=cudaSuccess)return int(e);
    for(int k=0;k<2;++k){
        auto one=k?packet_dp<3,false,false,1>:packet_dp<3,false,false,0>;
        e=cudaMemsetAsync(cursor,0,sizeof(int),stream);if(e!=cudaSuccess)return int(e);
        one<<<workers/W,32*W,sizeof(Board<true>),stream>>>(P,pq,pt,po,pl,qo,qa,qal,qbi,to,ta,t3,trvq,tbi,boundary,ldm,cursor,
                go,ge,fs,stop,go_j,ge_j,fs_j,rev,oe,oj,*ctx,paths,support);
        e=cudaGetLastError();if(e!=cudaSuccess)return int(e);
    }
    return 0;
}
}  // namespace packet

// Six adjacent query rows fit in one word. Each five-bit record stores
// the winning predecessor plus *outgoing* horizontal/vertical continuation
// bits. Following a gap thus consults the predecessor's word.
struct DirectionTape {
    uint8_t *arena;
    const int64_t *starts;
    int slots;
    int64_t bytes;
    int *out;
    // Uniform slots are used when writing the matched columns of a box.
    int64_t stride;
    const int *offset, *length;
    const int64_t *column;
    int *query, *target;
};
__device__ __forceinline__ bool trace_slot_fits(const int64_t*,int,int,int64_t,int64_t);

template<int S,int V,bool Columns>
__device__ __forceinline__ void finish_tape(const uint32_t *words,int lt,
        const uint8_t *query,const uint8_t *target,int32_t *out,int endpoint,int pad,int *oq,int *ot,int64_t cap,int qb,int tb) {
    int i=0,j=0,first_i=0,first_j=0,length=0,id=0,miss=0,opens=0,shifts=0;
    if(endpoint>=0){
        i=endpoint/lt; j=endpoint%lt;
        int x=i,y=j,gap=0;
        while(x>=0 && y>=0){
            const int group=(x+pad)/V, lane=group&31;
            const int64_t tick=int64_t(group>>5)*lt+(y+lane)%lt;
            const unsigned bits=words[32*tick+lane]>>(5*((x+pad)%V));
            const bool more=(gap==4 && (bits&8u)) || (gap==5 && (bits&16u));
            const int step=more ? gap : int(bits&7u);
            if(!step)break;
            first_i=x;first_j=y;++length;
            if(step<=3){
                if constexpr(Columns){
                    if(id<cap){oq[id]=qb+x;ot[id]=tb+y;++id;}
                }else if(query[x]==target[y] && query[x]<20)++id; else ++miss;
                if(step!=1){ ++shifts; ++opens; }
                x-=step==1?S:step==2?2:4; --y;gap=0;
            } else {
                if(!more)++opens;
                if(step==4)--y; else x-=S;
                gap=step;
            }
        }
    }
    if constexpr(Columns){
        const int count=id+miss;
        *out=count;
        for(int a=0,b=count-1;a<b;++a,--b){
            const int q=oq[a],t=ot[a];
            oq[a]=oq[b];ot[a]=ot[b];oq[b]=q;ot[b]=t;
        }
    } else {
        out[0]=first_i;out[1]=i;out[2]=first_j;out[3]=j;
        out[4]=length;out[5]=id;out[6]=miss;out[7]=opens;out[8]=shifts;
    }
}

template <bool COMPUTE_JNT, int QS_STEP, bool HAS_PROF, bool TOK_V2 = false, bool TRACE=false, bool Columns=false>
__global__ void __launch_bounds__(64) fsw3_systolic_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat,
    const uint8_t* __restrict__ q_3di_flat, const float* __restrict__ q_alpha_flat,
    const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat, const uint16_t* __restrict__ t_rvq_flat,
    const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ bnd_buf, int32_t max_lq_stride, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen,
    float go_j, float ge_j, float fs_j, int32_t reverse_target,
    const int8_t* __restrict__ q_3di_prof_flat,
    float* __restrict__ out_evo, float* __restrict__ out_jnt,
    _CudaTokV2Ctx tok_ctx, DirectionTape tape
) {
    constexpr int S=QS_STEP;
    constexpr int V = (TOK_V2 || TRACE) ? (S == 1 ? 4 : 6) : 9;
    constexpr int W = 2;
    constexpr int width=V*32;
    static_assert(V%S==0 && (S==1 || V>=4),"whole periods and a complete border");
    __shared__ float sh_evo[W][22][64];
    __shared__ unsigned profiles[W][(COMPUTE_JNT && HAS_PROF && !TOK_V2 && S != 1) ? V : 1][(COMPUTE_JNT && HAS_PROF && !TOK_V2 && S != 1) ? 5 : 1][32];
    __shared__ float2 state[W][64];
    __shared__ int type[W][64];
    // One defined packet for every position in the 64-slot ring. Missing
    // residues have zero confidence, so their operands never affect a score.
    constexpr int V_QDM = V;
    __shared__ int4 sh_dmt4[W][64];
    __shared__ int32_t sh_dmt5[W][64];
    __shared__ uint8_t sh_ta[W][64];
    __shared__ int8_t sh_qdm_s[W][V_QDM][32][20];
    const bool sym_evo = (tok_ctx.q_dm_i8 != nullptr) && (tok_ctx.q_dp_i8 != nullptr);
    __shared__ unsigned sh_tvq[W][TOK_V2 ? 64 : 1];
    __shared__ uint32_t sh_tpq4[W][TOK_V2 ? 64 : 1];
    __shared__ float sh_tphi[W][TOK_V2 ? 64 : 1];
    constexpr bool S3_SM_QDP = (TOK_V2 && S == 3);
    __shared__ int32_t sh_qdp_s3[W][S3_SM_QDP ? V : 1][S3_SM_QDP ? 32 : 1][S3_SM_QDP ? 5 : 1];
    __shared__ uint16_t sh_qa_qtb[W][S3_SM_QDP ? V : 1][S3_SM_QDP ? 32 : 1];
    __shared__ int4 sh_cb[TOK_V2 ? 1024 : 1];
    __shared__ float sh_rvq[S3_SM_QDP ? 1 : 1280], sh_b62[S3_SM_QDP ? 1 : 400], sh_m3di[(COMPUTE_JNT && !HAS_PROF) ? 21*21 : 1];
    if constexpr (!S3_SM_QDP) {
        for(int i=threadIdx.x;i<1280;i+=32*W)sh_rvq[i]=c_rvq_T[i];
        for(int i=threadIdx.x;i<400;i+=32*W)sh_b62[i]=c_b62_T[i];
    }
    if constexpr (COMPUTE_JNT && !HAS_PROF) {
        for(int i=threadIdx.x;i<441;i+=32*W){
            int r=i/21,c=i%21;
            sh_m3di[i]=(r<20 && c<20)?c_m3di[20*r+c]:0.f;
        }
    }
    if constexpr (TOK_V2) {
        const int4* __restrict__ src_cb = reinterpret_cast<const int4*>(tok_ctx.d_cb_i8);
        for(int i=threadIdx.x;i<1024;i+=32*W) sh_cb[i] = __ldg(src_cb + i);
    }
    __syncthreads();
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    const int worker=blockIdx.x*W+warp;
    float2* bounds=TRACE?nullptr:bnd_buf+(int64_t)worker*max_lq_stride*2;
    if constexpr(TRACE){if(worker>=P)return;}
    bool initial=TRACE;
    const float2 z=make_float2(0,0);
    const float2 g=make_float2(go,go_j),d=make_float2(ge,ge_j),f=make_float2(fs,fs_j);
    while(true){
        int p=0;
        if(lane==0){
            p=initial?worker:int(min(unsigned(P),unsigned(TRACE?gridDim.x*W:0)+unsigned(atomicAdd(cursor,1))));
        }
        initial=false;
        p=__shfl_sync(0xffffffffu,p,0);
        if(p>=P)break;
        const int qi=pair_q_idx[p],ti=pair_t_idx[p];
        const int qb=pair_q_off[p],tb=Columns?tape.offset[p]:0;
        const int Lq=pair_q_len[p];
        if constexpr(Columns){
            if(qi<0 || ti<0 || qb<0 || tb<0 || Lq<S || tape.length[p]<=0 ||
               tape.column[p+1]<=tape.column[p]){
                if(!lane)tape.out[p]=0;
                continue;
            }
        }
        const int64_t qs=q_offsets[qi]+qb,ts=t_offsets[ti]+tb;
        const int Lt=Columns?tape.length[p]:int(t_offsets[ti+1]-ts);
        if constexpr(Columns){
            if(qs+Lq>q_offsets[qi+1] || ts+Lt>t_offsets[ti+1]){
                if(!lane)tape.out[p]=0;
                continue;
            }
        }
        // A leading run of at most V-1 neutral rows makes query packets
        // agree with lane boundaries. No padded cell can start a local path.
        const int pad=TOK_V2 && tok_ctx.enabled==V ? int((qs-tok_ctx.q_lut_base_qp)%V) : 0;
        int where=INT_MAX;
        uint32_t* words=nullptr;
        if constexpr(TRACE){
            static_assert((S==3 || Columns) && V <= 6);
            if constexpr(!Columns){
                if(Lq<S || Lt<=0){
                    if(lane<9)tape.out[int64_t(p)*9+lane]=0;
                    continue;
                }
            }
            // Store a complete four-row affine frontier plus one word
            // per group of V cells. Marks are read after the warp joins.
            const int64_t span=int64_t(Lt)*(64+128*(1+(int64_t(Lq)+pad-1)/width));
            const bool fits=Columns ? span<=tape.stride :
                trace_slot_fits(tape.starts,worker,tape.slots,span,tape.bytes);
            if((!Columns && Lt>4096) || Lq>INT_MAX-width || Lt>INT_MAX-31 ||
                    (int64_t(Lq)+width)*Lt>INT_MAX || !fits){
                if(lane==0)tape.out[Columns?p:int64_t(p)*9+4]=-1;
                continue;
            }
            const int64_t base=Columns?int64_t(worker)*tape.stride:tape.starts[worker];
            bounds=reinterpret_cast<float2*>(tape.arena+base);
            words=reinterpret_cast<uint32_t*>(bounds+8*int64_t(Lt));
        }
        float2 best=z;
        // A warp strip covers V residues per lane. Distribute the full
        // number of 32-residue groups evenly: no strip pads except the
        // last, and no strip uses more registers than the full one.
        const int strips = 1 + (int64_t(Lq) + pad - 1) / width;
        const int groups = 1 + (Lq - 1) / 32;
        if (Lq>=S && Lt) for (int depth=0,i0=-pad; depth<strips; ++depth) {
            const int tile = (S==1 && COMPUTE_JNT && HAS_PROF && !TOK_V2)
                           ? groups/strips + (depth < groups%strips) : V;
            const auto stripe = [&](auto columns) {
            constexpr int V = decltype(columns)::value;
            [[maybe_unused]] int qa[S3_SM_QDP ? 1 : V];
            [[maybe_unused]] int4 qdp0[S3_SM_QDP ? 1 : V];
            [[maybe_unused]] int32_t qdp1[S3_SM_QDP ? 1 : V];
            const bool use_sym_s = sym_evo;
            [[maybe_unused]] int qstate[V];
            [[maybe_unused]] float alpha[V], bias[V];
            [[maybe_unused]] float q_wphi[TOK_V2 ? V : 1];
            [[maybe_unused]] int32_t q_tb[S3_SM_QDP ? 1 : V];
            [[maybe_unused]] int4 qz0[TOK_V2 ? V : 1], qz1[TOK_V2 ? V : 1], qz2[TOK_V2 ? V : 1], qz3[TOK_V2 ? V : 1];
            [[maybe_unused]] unsigned packed[(COMPUTE_JNT && HAS_PROF && !TOK_V2 && S == 1) ? V : 1][(COMPUTE_JNT && HAS_PROF && !TOK_V2 && S == 1) ? 5 : 1];
            #pragma unroll
            for (int c=0;c<V;++c){
                const int local=V*lane+c;
                const bool valid=i0+local>=0 && i0+local<Lq;
                const int64_t r=qs+(valid ? i0+local : 0);
                const int a=valid ? min(21,(int)q_aa_flat[r]) : 20;
                if constexpr (!S3_SM_QDP) { qa[c] = a; }
                if (use_sym_s && a < 20) {
                    const uint32_t* __restrict__ dm_p = reinterpret_cast<const uint32_t*>(tok_ctx.q_dm_i8 + r * 20);
                    uint32_t* sm_dm = reinterpret_cast<uint32_t*>(&sh_qdm_s[warp][c][lane][0]);
                    #pragma unroll
                    for (int kw = 0; kw < 5; ++kw) sm_dm[kw] = __ldg(dm_p + kw);
                    const int32_t* __restrict__ dp_p = reinterpret_cast<const int32_t*>(tok_ctx.q_dp_i8 + r * 20);
                    if constexpr (S3_SM_QDP) {
                        #pragma unroll
                        for (int kw = 0; kw < 5; ++kw) sh_qdp_s3[warp][c][lane][kw] = __ldg(dp_p + kw);
                    } else {
                        qdp0[c] = make_int4(__ldg(dp_p + 0), __ldg(dp_p + 1), __ldg(dp_p + 2), __ldg(dp_p + 3));
                        qdp1[c] = __ldg(dp_p + 4);
                    }
                } else {
                    if (use_sym_s) {
                        uint32_t* sm_dm = reinterpret_cast<uint32_t*>(&sh_qdm_s[warp][c][lane][0]);
                        #pragma unroll
                        for (int kw = 0; kw < 5; ++kw) sm_dm[kw] = 0u;
                    }
                    if constexpr (S3_SM_QDP) {
                        if (use_sym_s) {
                            #pragma unroll
                            for (int kw = 0; kw < 5; ++kw) sh_qdp_s3[warp][c][lane][kw] = 0;
                        }
                    } else {
                        qdp0[c] = make_int4(0, 0, 0, 0);
                        qdp1[c] = 0;
                    }
                }
                if constexpr(COMPUTE_JNT){
                    alpha[c]=a<20?fmaxf(0.f,q_alpha_flat[r]):0.f;bias[c]=q_bias_flat[r];
                    if constexpr(TOK_V2){
                        q_wphi[c]=tok_ctx.w_tok*((float)__ldg(&tok_ctx.q_phi_u8[r])*(1.f/255.f));
                        const int32_t qtb_v=(int32_t)__ldg(&tok_ctx.q_tok_bias_u8[r]);
                        if constexpr (S3_SM_QDP) { sh_qa_qtb[warp][c][lane] = (uint16_t)((unsigned)a | ((unsigned)qtb_v << 8)); }
                        else { q_tb[c] = qtb_v; }
                        const int4* __restrict__ qr = reinterpret_cast<const int4*>(tok_ctx.q_z_i8 + (r * 64));
                        qz0[c]=__ldg(qr+0); qz1[c]=__ldg(qr+1); qz2[c]=__ldg(qr+2); qz3[c]=__ldg(qr+3);
                    } else if constexpr(HAS_PROF){
                        auto* row=reinterpret_cast<const unsigned*>(q_3di_prof_flat+20*r);
                        #pragma unroll
                        for(int k=0;k<5;++k) {
                            if constexpr (S==1) packed[c][k]=row[k];
                            else profiles[warp][c][k][lane]=row[k];
                        }
                    } else qstate[c]=min(20,q_3di_flat[r]&31);
                }
            }
            #pragma unroll 4
            for(int a=0;a<22;++a)sh_evo[warp][a][32+lane]=0.f;
            sh_dmt4[warp][32+lane]=make_int4(0,0,0,0); sh_dmt5[warp][32+lane]=0; sh_ta[warp][32+lane]=20;
            state[warp][32+lane]=z;type[warp][32+lane]=0;
            if constexpr(TOK_V2) {
                sh_tvq[warp][32+lane]=sh_tpq4[warp][32+lane]=0;
                sh_tphi[warp][32+lane]=0.f;
            }
            __syncwarp();
            float2 h[V],e[V],carry[S],border[4],prev[4], edge[S==1?2:7];
            #pragma unroll
            for(int c=0;c<V;++c)h[c]=e[c]=z;
            #pragma unroll
            for(int c=0;c<4;++c)prev[c]=border[c]=z;
            #pragma unroll
            for(int c=0;c<S;++c)carry[c]=z;
            const bool first=i0<=0,last=V*32>=Lq-i0;
            const int end=Lt+min(31,(Lq-1-i0)/V);
            #pragma unroll 1
            for(int u=0;u<end;++u){
                if((u&31)==0){
                    __syncwarp();
                    const int v=u+lane;
                    // Prefetch 32 consecutive columns of the incoming
                    // stripe frontier. Lane zero consumes column u
                    // before lane 31 overwrites column u - 31.
                    #pragma unroll
                    for(int k=0;k<(S==1?2:7);++k)
                        edge[k]=(!first&&v<Lt)?bounds[(S==1?2:8)*v+k]:z;
                    const int64_t t=ts+(v<Lt?(reverse_target?Lt-1-v:v):0);
                    const int a=v<Lt?t_aa_flat[t]:20;
                    const int rv=t_rvq_flat[t],b=t_3di_flat[t];
                    int32_t dmt_pk[5]={0,0,0,0,0};
                    const float rg_v=(a<20)?c_rvq_conf[(b>>5)&7]:0.f;
                    const int r0_v=rv&15, r1_v=16+((rv>>4)&15), r2_v=32+((rv>>8)&15), r3_v=48+((rv>>12)&15);
                    #pragma unroll 4
                    for(int x=0;x<20;++x){
                        float se=0.f;
                        if(a<20){
                            const float* rvq_src = S3_SM_QDP ? c_rvq_T : sh_rvq;
                            const float* b62_src = S3_SM_QDP ? c_b62_T : sh_b62;
                            const float dm_tx=rg_v*(rvq_src[x*64+r0_v]+rvq_src[x*64+r1_v]+rvq_src[x*64+r2_v]+rvq_src[x*64+r3_v]);
                            se=b62_src[x*20+a]+dm_tx;
                            if(sym_evo){
                                const uint32_t mb=(uint8_t)(int8_t)__float2int_rn(fminf(127.f,fmaxf(-127.f,dm_tx*32.f)));
                                dmt_pk[x>>2]|=(int32_t)(mb<<((x&3)*8));
                            }
                        } else {
                            se=(a==20)?stop_pen:-.25f;
                        }
                        sh_evo[warp][x][v&63]=se;
                    }
                    sh_dmt4[warp][v&63]=make_int4(dmt_pk[0],dmt_pk[1],dmt_pk[2],dmt_pk[3]);
                    sh_dmt5[warp][v&63]=dmt_pk[4];
                    sh_ta[warp][v&63]=(uint8_t)(a<20?a:20);
                    sh_evo[warp][20][v&63]=stop_pen;
                    sh_evo[warp][21][v&63]=a==20?stop_pen:-.25f;
                    if constexpr(COMPUTE_JNT){
                        state[warp][v&63]=make_float2(a<20?c_tconf_sqrt[b>>5]:0.f,t_bias_flat?.02f*t_bias_flat[t]:0.f);
                        type[warp][v&63]=min(20,b&31);
                    }
                    if constexpr(TOK_V2){
                        sh_tvq[warp][v&63]=unsigned(__ldg(&tok_ctx.t_p3_vq[t]))+256u*__ldg(&tok_ctx.t_tok_bias_u8[t]);
                        sh_tpq4[warp][v&63]=__ldg(&tok_ctx.t_tok_pq4[t]);
                        sh_tphi[warp][v&63]=token_phi(tok_ctx,b>>5);
                    }
                    __syncwarp();
                }
                const int j=u-lane;
                const bool live=(unsigned)j<(unsigned)Lt;
                [[maybe_unused]] float2 tdata=z; [[maybe_unused]] int tc=0;
                if constexpr(COMPUTE_JNT){tdata=state[warp][j&63];tc=type[warp][j&63];}
                float2 diagonal[4];
                #pragma unroll
                for(int k=0;k<(S==1?1:4);++k){
                    diagonal[k]=prev[k];
                    prev[k]=_f2_shfl_up(border[k],1);
                    const auto source=edge[k];
                    const auto b=make_float2(__shfl_sync(0xffffffffu,source.x,u&31),
                                             __shfl_sync(0xffffffffu,source.y,u&31));
                    if(lane==0)prev[k]=b;
                }
                #pragma unroll
                for(int k=0;k<S;++k){
                    carry[k]=_f2_shfl_up(carry[k],1);
                    const auto source=edge[k+(S==1?1:4)];
                    const auto b=make_float2(__shfl_sync(0xffffffffu,source.x,u&31),
                                             __shfl_sync(0xffffffffu,source.y,u&31));
                    if(lane==0)carry[k]=b;
                }
                [[maybe_unused]] unsigned direction=0;
                [[maybe_unused]] int ttb_j=0;
                [[maybe_unused]] float tphi_j=0.f;
                [[maybe_unused]] int4 cb0, cb1, cb2, cb3;
                [[maybe_unused]] float p3[TOK_V2 ? V : 1];
                if constexpr(TOK_V2){
                    const unsigned tag=sh_tvq[warp][j&63];
                    const uint32_t keys=sh_tpq4[warp][j&63];
                    ttb_j=int(tag>>8);
                    tphi_j=sh_tphi[warp][j&63];
                    if(tok_ctx.enabled==V){
                        const int offset=i0+V*lane;
                        const int64_t base=qs-tok_ctx.q_lut_base_qp+(offset<Lq?offset:-pad);
                        const float *row=tok_ctx.q_p3_lut256+base*256;
                        const unsigned v=tag&255u;
                        const auto a=__ldg(reinterpret_cast<const float4*>(row)+v);
                        p3[0]=a.x;p3[1]=a.y;p3[2]=a.z;p3[3]=a.w;
                        if constexpr(V==6){
                            const auto b=__ldg(reinterpret_cast<const float2*>(row+4*256)+v);
                            p3[4]=b.x;p3[5]=b.y;
                        }
                    } else {
                        #pragma unroll
                        for(int c=0;c<V;c++){
                            const int loc_c = V * lane + c;
                            const int64_t r_c = qs + ((i0 + loc_c >= 0 && i0 + loc_c < Lq) ? (i0 + loc_c) : 0);
                            p3[c] = __ldg(tok_ctx.q_p3_lut256 + (r_c - tok_ctx.q_lut_base_qp) * 256 + (tag & 255u));
                        }
                    }
                    cb0=sh_cb[      (keys&255u)];
                    cb1=sh_cb[256 + ((keys>>8)&255u)];
                    cb2=sh_cb[512 + ((keys>>16)&255u)];
                    cb3=sh_cb[768 + (keys>>24)];
                }
                const unsigned ta_j=sh_ta[warp][j&63];
                const int4 mt0=sym_evo?sh_dmt4[warp][j&63]:make_int4(0,0,0,0);
                const int32_t mt1=sym_evo?sh_dmt5[warp][j&63]:0;
                #pragma unroll
                for(int c=0;c<V;++c){
                    const uint16_t pk_qt = S3_SM_QDP ? sh_qa_qtb[warp][c][lane] : (uint16_t)0;
                    const int qa_c = S3_SM_QDP ? (int)(pk_qt & 0xffu) : qa[c];
                    float se=sh_evo[warp][qa_c][j&63];
                    if(use_sym_s && qa_c<20 && ta_j<20u){
                        int32_t cov_i32;
                        if constexpr (S3_SM_QDP) {
                            const int32_t* sqp = &sh_qdp_s3[warp][c][lane][0];
                            cov_i32 = _dp4a_s8(sqp[0], mt0.x, _dp4a_s8(sqp[1], mt0.y, _dp4a_s8(sqp[2], mt0.z, _dp4a_s8(sqp[3], mt0.w, _dp4a_s8(sqp[4], mt1, 0)))));
                        } else {
                            cov_i32 = _dp4a_i4(qdp0[c], mt0, _dp4a_s8(qdp1[c], mt1, 0));
                        }
                        se=(se+(float)sh_qdm_s[warp][c][lane][ta_j]*0.03125f)+(float)cov_i32*(1.f/4064.f);
                    }
                    float sj=0.f;
                    if constexpr(COMPUTE_JNT){
                        float w=fminf(1.f,alpha[c]*tdata.x);
                        float bi=t_bias_flat?.5f*(bias[c]+tdata.y):bias[c];
                        float s_str=0.f;
                        if constexpr(TOK_V2){
                            // Four independent sums over disjoint signed-byte products.
                            // The full bound 64*128*128 fits in int32 and exact FP32.
                            int d0=_dp4a_i4(qz0[c],cb0,0);
                            int d1=_dp4a_i4(qz1[c],cb1,0);
                            int d2=_dp4a_i4(qz2[c],cb2,0);
                            int d3=_dp4a_i4(qz3[c],cb3,0);
                            float ell=float((d0+d1)+(d2+d3))*tok_ctx.kappa_over_denom-tok_ctx.psi_tok;
                            const int qtb_c = S3_SM_QDP ? (int)(pk_qt >> 8) : q_tb[c];
                            float btk=.025f*float(qtb_c+ttb_j);
                            float rel=q_wphi[c]*tphi_j;
                            float net=p3[c]-bi;
                            float mixed=rel>0.f?(1.f-rel)*net+rel*(ell-btk):net;
                            s_str=w>0.f?mixed:0.f;
                        } else if constexpr(HAS_PROF){
                            unsigned word;
                            if constexpr (S==1) {
                                const unsigned sel=tc&7;
                                const unsigned a=__byte_perm(packed[c][0],packed[c][1],sel);
                                const unsigned b=__byte_perm(packed[c][2],packed[c][3],sel);
                                const unsigned d=__byte_perm(packed[c][4],0,sel);
                                word=tc>=16 ? d : (tc>=8 ? b : a);
                            } else {
                                int k=min(19,tc);
                                word=profiles[warp][c][k>>2][lane]>>((k&3)*8);
                            }
                            s_str=(tc<20 ? float(int8_t(word))*.0625f : 0.f)-bi;
                        } else {
                            s_str=sh_m3di[21*qstate[c]+tc]-bi;
                        }
                        sj=(1.f-w)*se+w*s_str;
                    }
                    float2 parent=diagonal[0];
                    [[maybe_unused]] unsigned source=1;
                    if constexpr(TRACE && S==3){
                        parent=diagonal[2];
                        const float left=diagonal[1].y-f.y,right=diagonal[3].y-f.y;
                        if(left>parent.y){parent.y=left;source=2;}
                        if(right>parent.y){parent.y=right;source=3;}
                    } else if constexpr(S==3)parent=_f2_max(diagonal[2],_f2_sub(_f2_max(diagonal[1],diagonal[3]),f));
                    #pragma unroll
                    for(int k=3;k>0;--k)diagonal[k]=diagonal[k-1];
                    diagonal[0]=h[c];
                    const float2 dp=make_float2(TRACE?0.f:parent.x+se,parent.y+sj);
                    const auto inc=carry[c%S];
                    h[c]=make_float2(TRACE?0.f:local_max3(dp.x,inc.x,e[c].x),COMPUTE_JNT?local_max3(dp.y,inc.y,e[c].y):0.f);
                    const float2 open=_f2_sub(h[c],g);
                    if constexpr(TRACE){
                        unsigned code=dp.y>0.f?source:0u;
                        if(e[c].y>fmaxf(0.f,dp.y))code=4u;
                        if(inc.y>fmaxf(0.f,fmaxf(dp.y,e[c].y)))code=5u;
                        if(e[c].y-d.y>open.y)code|=8u;
                        if(inc.y-d.y>open.y)code|=16u;
                        direction|=code<<(5*c);
                        // A nonnegative gap cost cannot improve on its source
                        // or precede it on a row-major tie.
                        const int pos=(i0+V*lane+c)*Lt+j;
                        if(dp.y>best.y || (dp.y==best.y && pos<where)){where=pos;best.y=dp.y;}
                    }
                    e[c]=_f2_max(open,_f2_sub(e[c],d));
                    carry[c%S]=_f2_max(open,_f2_sub(inc,d));
                    if constexpr(!TRACE)best=_f2_max(best,dp);
                }
                if constexpr(TRACE){
                    if(live){
                        const int slot=u<Lt?u:u%Lt;
                        words[(int64_t(depth)*Lt+slot)*32+lane]=direction;
                    }
                }
                #pragma unroll
                for(int k=0;k<(S==1?1:4);++k)border[k]=h[V-1-k];
                if(!last && lane==31 && live){
                    #pragma unroll
                    for(int k=0;k<(S==1?1:4);++k)bounds[(S==1?2:8)*j+k]=border[k];
                    #pragma unroll
                    for(int k=0;k<S;++k)bounds[(S==1?2:8)*j+k+(S==1?1:4)]=carry[k];
                }
            }
            __syncwarp();
            };
            // Each full strip exports its last affine border unchanged;
            // the following strip resumes the same cellwise recurrence.
            if constexpr(S==1 && COMPUTE_JNT && HAS_PROF && !TOK_V2) {
                switch (tile) {
                    case 1: stripe(std::integral_constant<int,1>{}); break;
                    case 2: stripe(std::integral_constant<int,2>{}); break;
                    case 3: stripe(std::integral_constant<int,3>{}); break;
                    case 4: stripe(std::integral_constant<int,4>{}); break;
                    case 5: stripe(std::integral_constant<int,5>{}); break;
                    case 6: stripe(std::integral_constant<int,6>{}); break;
                    case 7: stripe(std::integral_constant<int,7>{}); break;
                    case 8: stripe(std::integral_constant<int,8>{}); break;
                    default: stripe(std::integral_constant<int,V>{});
                }
            } else stripe(std::integral_constant<int,V>{});
            if (depth+1 < strips) i0+=32*tile;
        }
        if constexpr(TRACE){
            #pragma unroll
            for(int distance=16;distance>0;distance>>=1){
                const float score=__shfl_down_sync(0xffffffffu,best.y,distance);
                const int pos=__shfl_down_sync(0xffffffffu,where,distance);
                if(score>best.y || (score==best.y && pos<where)){best.y=score;where=pos;}
            }
            if(!lane){
                const int64_t pos=Columns?tape.column[p]:0;
                finish_tape<S,V,Columns>(words,Lt,q_aa_flat+qs,t_aa_flat+ts,
                    tape.out+(Columns?p:int64_t(p)*9),best.y>0.f?where:-1,pad,
                    Columns?tape.query+pos:nullptr,Columns?tape.target+pos:nullptr,
                    Columns?tape.column[p+1]-pos:0,qb,tb);
            }
            __syncwarp();
        } else {
            #pragma unroll
            for(int distance=16;distance>0;distance>>=1)best=_f2_max(best,_f2_shfl_down(best,distance));
            if(lane==0){out_evo[p]=best.x;if constexpr(COMPUTE_JNT)out_jnt[p]=best.y;}
        }
    }
}


// Exact path summary for unit steps. A positive local path starts with a
// diagonal, so neither one-coordinate step count can exceed 4095 when both
// lengths are at most 4096. The diagonal count and identities can be 4096;
// gap-open runs are at most 8190 even when every extension reopens a gap.
// Low-to-high: query-only [12], target-only [12], diagonal [13], identities
// [13], gap opens [13]. Only diagonal increments cross the word boundary.
struct Walk { float h; unsigned a,b; };
static constexpr unsigned ADV_Q=1u, ADV_T=1u<<12, ADV_GO=1u<<18;
__device__ __forceinline__ Walk walk_match(Walk parent,float next,bool identity){
    const unsigned lo=parent.a+(1u<<24);
    return {parent.h+next,lo,parent.b+(unsigned)(lo<parent.a)+((unsigned)identity<<5)};
}
__device__ __forceinline__ Walk walk_up(Walk z){
    return {__shfl_up_sync(0xffffffffu,z.h,1),__shfl_up_sync(0xffffffffu,z.a,1),__shfl_up_sync(0xffffffffu,z.b,1)};
}
__device__ __forceinline__ Walk walk_gap(Walk h,Walk g,float open,float ge,unsigned inc){
    const float ext=g.h-ge;
    const bool more=ext>open;
    return {fmaxf(open,ext),(more?g.a:h.a)+inc,(more?g.b:h.b+ADV_GO)};
}
__device__ __forceinline__ Walk walk_max(Walk diag,Walk horizontal,Walk vertical){
    const Walk gap=vertical.h>horizontal.h?vertical:horizontal;
    const Walk h=gap.h>diag.h?gap:diag;
    return h.h>0.f?h:Walk{};
}
__device__ __forceinline__ void walk_choose(Walk &best,int &where,Walk x,int pos){
    const bool better=(x.h>best.h)||(x.h==best.h&&pos<where);
    best=better?x:best;where=better?pos:where;
}
template <bool COMPUTE_JNT, bool HAS_PROF, bool TOK_V2 = false, bool SCORE=false>
__global__ void __launch_bounds__(64) fsw3_walk_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat,
    const uint8_t* __restrict__ q_3di_flat, const float* __restrict__ q_alpha_flat,
    const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat, const uint16_t* __restrict__ t_rvq_flat,
    const uint8_t* __restrict__ t_bias_flat,
    Walk* __restrict__ bnd_buf, int32_t max_lq_stride, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen,
    const int8_t* __restrict__ q_3di_prof_flat,
    int32_t* __restrict__ out_tb,
    _CudaTokV2Ctx tok_ctx, float* oe, float* oj, float seq_go, float seq_ge
) {
    constexpr int V = TOK_V2 ? 4 : 6;
    constexpr int W = 2;
    constexpr int width=V*32;
    constexpr int S=1;
    static_assert(V%S==0 && (S==1 || V>=4),"whole periods and a complete border");
    __shared__ float sh_evo[W][22][64];
    __shared__ unsigned profiles[W][(COMPUTE_JNT && HAS_PROF && !TOK_V2) ? V : 1][(COMPUTE_JNT && HAS_PROF && !TOK_V2) ? 5 : 1][32];
    __shared__ float2 state[W][64];
    __shared__ int type[W][64];
    // One defined packet for every position in the 64-slot ring. Missing
    // residues have zero confidence, so their operands never affect a score.
    constexpr int V_QDM_W = V;
    __shared__ int4 sh_dmt4[W][64];
    __shared__ int32_t sh_dmt5[W][64];
    __shared__ int8_t sh_qdm_w[W][V_QDM_W][32][20];
    const bool sym_evo = (tok_ctx.q_dm_i8 != nullptr) && (tok_ctx.q_dp_i8 != nullptr);
    __shared__ unsigned sh_tvq[W][TOK_V2 ? 64 : 1];
    __shared__ uint32_t sh_tpq4[W][TOK_V2 ? 64 : 1];
    __shared__ float sh_tphi[W][TOK_V2 ? 64 : 1];
    __shared__ int4 sh_cb[TOK_V2 ? 1024 : 1];
    __shared__ float sh_rvq[1280],sh_b62[400],sh_m3di[21*21];
    for(int i=threadIdx.x;i<1280;i+=32*W)sh_rvq[i]=c_rvq_T[i];
    for(int i=threadIdx.x;i<400;i+=32*W)sh_b62[i]=c_b62_T[i];
    if constexpr (COMPUTE_JNT && !HAS_PROF) {
        for(int i=threadIdx.x;i<441;i+=32*W){
            int r=i/21,c=i%21;
            sh_m3di[i]=(r<20 && c<20)?c_m3di[20*r+c]:0.f;
        }
    }
    if constexpr (TOK_V2) {
        const int4* __restrict__ src_cb = reinterpret_cast<const int4*>(tok_ctx.d_cb_i8);
        for(int i=threadIdx.x;i<1024;i+=32*W) sh_cb[i] = __ldg(src_cb + i);
    }
    __syncthreads();
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    // A joint path can be retained while scoring both channels. The
    // two joint boundaries require 24 bytes, plus eight for the other
    // score and its vertical gap. Non-scoring walks keep the original size.
    static_assert(sizeof(Walk)==12);
    const int64_t worker=int64_t(blockIdx.x)*W+warp;
    Walk* bounds=reinterpret_cast<Walk*>(reinterpret_cast<uint8_t*>(bnd_buf)
                        +worker*max_lq_stride*(SCORE?32:24));
    auto* aux=reinterpret_cast<float2*>(bounds+2*int64_t(max_lq_stride));
    const float2 z=make_float2(0,0);
    __shared__ unsigned taa[W][64];
    while(true){
        int p=(lane==0)?atomicAdd(cursor,1):0;
        p=__shfl_sync(0xffffffffu,p,0);
        if(p>=P)break;
        const int64_t qs=q_offsets[pair_q_idx[p]]+pair_q_off[p],ts=t_offsets[pair_t_idx[p]];
        const int Lq=pair_q_len[p],Lt=(int)(t_offsets[pair_t_idx[p]+1]-ts);
        // A leading run of at most V-1 neutral rows makes query packets
        // agree with lane boundaries. No padded cell can start a local path.
        const int pad=TOK_V2 && tok_ctx.enabled==V ? int((qs-tok_ctx.q_lut_base_qp)%V) : 0;
        Walk best{};int where=-1;
        float seq_max=0.f;
        const bool known=Lq<=4096 && Lt<=4096;
        if((!SCORE && !known) || (Lt>max_lq_stride && Lq+int64_t(pad)>width)){
            if(!lane){
                if constexpr(SCORE){oe[p]=oj[p]=CUDART_NAN_F;out_tb[int64_t(p)*3]=-1;}
                else out_tb[int64_t(p)*9+4]=-1;
            }
            continue;
        }
        if(Lq>=S && Lt)for(int i0=-pad;i0<Lq;i0+=width){
            int qa[V];
            int4 qdp0[V];
            int32_t qdp1[V];
            const bool use_sym_w = sym_evo;
            [[maybe_unused]] int qstate[V];
            [[maybe_unused]] float alpha[V], bias[V];
            [[maybe_unused]] int32_t qr_loc[TOK_V2 ? V : 1];
            [[maybe_unused]] float q_wphi[TOK_V2 ? V : 1];
            [[maybe_unused]] int32_t q_tb[TOK_V2 ? V : 1];
            [[maybe_unused]] int4 qz0[TOK_V2 ? V : 1], qz1[TOK_V2 ? V : 1], qz2[TOK_V2 ? V : 1], qz3[TOK_V2 ? V : 1];
            #pragma unroll
            for (int c=0;c<V;++c){
                const int i=i0+V*lane+c;
                const int64_t r=qs+(i>=0&&i<Lq?i:0);
                const int a=i>=0&&i<Lq?min(21,(int)q_aa_flat[r]):20;
                qa[c]=a;
                if (use_sym_w && a < 20) {
                    const uint32_t* __restrict__ dm_p = reinterpret_cast<const uint32_t*>(tok_ctx.q_dm_i8 + r * 20);
                    uint32_t* sm_dm = reinterpret_cast<uint32_t*>(&sh_qdm_w[warp][c][lane][0]);
                    #pragma unroll
                    for (int kw = 0; kw < 5; ++kw) sm_dm[kw] = __ldg(dm_p + kw);
                    const int32_t* __restrict__ dp_p = reinterpret_cast<const int32_t*>(tok_ctx.q_dp_i8 + r * 20);
                    qdp0[c] = make_int4(__ldg(dp_p + 0), __ldg(dp_p + 1), __ldg(dp_p + 2), __ldg(dp_p + 3));
                    qdp1[c] = __ldg(dp_p + 4);
                } else {
                    if (use_sym_w) {
                        uint32_t* sm_dm = reinterpret_cast<uint32_t*>(&sh_qdm_w[warp][c][lane][0]);
                        #pragma unroll
                        for (int kw = 0; kw < 5; ++kw) sm_dm[kw] = 0u;
                    }
                    qdp0[c] = make_int4(0, 0, 0, 0);
                    qdp1[c] = 0;
                }
                if constexpr(COMPUTE_JNT){
                    alpha[c]=a<20?fmaxf(0.f,q_alpha_flat[r]):0.f;bias[c]=q_bias_flat[r];
                    if constexpr(TOK_V2){
                        qr_loc[c]=(int32_t)(r-tok_ctx.q_lut_base_qp);
                        q_wphi[c]=tok_ctx.w_tok*((float)__ldg(&tok_ctx.q_phi_u8[r])*(1.f/255.f));
                        q_tb[c]=(int32_t)__ldg(&tok_ctx.q_tok_bias_u8[r]);
                        const int4* __restrict__ qr = reinterpret_cast<const int4*>(tok_ctx.q_z_i8 + (r * 64));
                        qz0[c]=__ldg(qr+0); qz1[c]=__ldg(qr+1); qz2[c]=__ldg(qr+2); qz3[c]=__ldg(qr+3);
                    } else if constexpr(HAS_PROF){
                        auto* row=reinterpret_cast<const unsigned*>(q_3di_prof_flat+20*r);
                        #pragma unroll
                        for(int k=0;k<5;++k)profiles[warp][c][k][lane]=row[k];
                    } else qstate[c]=min(20,q_3di_flat[r]&31);
                }
            }
            #pragma unroll 4
            for(int a=0;a<22;++a)sh_evo[warp][a][32+lane]=0.f;
            sh_dmt4[warp][32+lane]=make_int4(0,0,0,0); sh_dmt5[warp][32+lane]=0;
            state[warp][32+lane]=z;type[warp][32+lane]=0;taa[warp][32+lane]=20;
            if constexpr(TOK_V2) {
                sh_tvq[warp][32+lane]=sh_tpq4[warp][32+lane]=0;
                sh_tphi[warp][32+lane]=0.f;
            }
            __syncwarp();
            Walk h[V],e[V],border{},carry{},prev{};
            float seq[V]={},egap[V]={},left=0.f,tail=0.f,up=0.f;
            #pragma unroll
            for(int c=0;c<V;++c)h[c]=e[c]=Walk{};
            const bool first=i0<=0,last=i0+width>=Lq;
            const int end=Lt+min(31,(Lq-1-i0)/V);
            #pragma unroll 1
            for(int u=0;u<end;++u){
                if((u&31)==0){
                    __syncwarp();
                    const int v=u+lane;
                    const int64_t t=ts+(v<Lt?(v):0);
                    const int a=v<Lt?t_aa_flat[t]:20;
                    const int rv=t_rvq_flat[t],b=t_3di_flat[t];
                    int32_t dmt_pk[5]={0,0,0,0,0};
                    const float rg_v=(a<20)?c_rvq_conf[(b>>5)&7]:0.f;
                    const int r0_v=rv&15, r1_v=16+((rv>>4)&15), r2_v=32+((rv>>8)&15), r3_v=48+((rv>>12)&15);
                    #pragma unroll 4
                    for(int x=0;x<20;++x){
                        float se=0.f;
                        if(a<20){
                            const float dm_tx=rg_v*(sh_rvq[x*64+r0_v]+sh_rvq[x*64+r1_v]+sh_rvq[x*64+r2_v]+sh_rvq[x*64+r3_v]);
                            se=sh_b62[x*20+a]+dm_tx;
                            if(sym_evo){
                                const uint32_t mb=(uint8_t)(int8_t)__float2int_rn(fminf(127.f,fmaxf(-127.f,dm_tx*32.f)));
                                dmt_pk[x>>2]|=(int32_t)(mb<<((x&3)*8));
                            }
                        } else {
                            se=(a==20)?stop_pen:-.25f;
                        }
                        sh_evo[warp][x][v&63]=se;
                    }
                    sh_dmt4[warp][v&63]=make_int4(dmt_pk[0],dmt_pk[1],dmt_pk[2],dmt_pk[3]);
                    sh_dmt5[warp][v&63]=dmt_pk[4];

                    taa[warp][v&63]=a; sh_evo[warp][20][v&63]=stop_pen;
                    sh_evo[warp][21][v&63]=a==20?stop_pen:-.25f;
                    if constexpr(COMPUTE_JNT){
                        state[warp][v&63]=make_float2(a<20?c_tconf_sqrt[b>>5]:0.f,t_bias_flat?.02f*t_bias_flat[t]:0.f);
                        type[warp][v&63]=min(20,b&31);
                    }
                    if constexpr(TOK_V2){
                        sh_tvq[warp][v&63]=unsigned(__ldg(&tok_ctx.t_p3_vq[t]))+256u*__ldg(&tok_ctx.t_tok_bias_u8[t]);
                        sh_tpq4[warp][v&63]=__ldg(&tok_ctx.t_tok_pq4[t]);
                        sh_tphi[warp][v&63]=token_phi(tok_ctx,b>>5);
                    }
                    __syncwarp();
                }
                const int j=u-lane;
                const bool live=(unsigned)j<(unsigned)Lt;
                [[maybe_unused]] float2 tdata=z; [[maybe_unused]] int tc=0;
                if constexpr(COMPUTE_JNT){tdata=state[warp][j&63];tc=type[warp][j&63];}
                Walk diagonal=prev;
                prev=walk_up(border);carry=walk_up(carry);
                if(!lane){
                    prev=(!first&&live)?bounds[2*j]:Walk{};
                    carry=(!first&&live)?bounds[2*j+1]:Walk{};
                }
                float prev_seq=left;
                if constexpr(SCORE){
                    left=__shfl_up_sync(0xffffffffu,tail,1);
                    up=__shfl_up_sync(0xffffffffu,up,1);
                    if(!lane){
                        const auto open=(!first&&live)?aux[j]:z;
                        left=open.x;up=open.y;
                    }
                }
                unsigned ta=taa[warp][j&63];
                [[maybe_unused]] int ttb_j=0;
                [[maybe_unused]] float tphi_j=0.f;
                [[maybe_unused]] int4 cb0, cb1, cb2, cb3;
                [[maybe_unused]] float p3[TOK_V2 ? V : 1];
                if constexpr(TOK_V2){
                    const unsigned tag=sh_tvq[warp][j&63];
                    const uint32_t keys=sh_tpq4[warp][j&63];
                    ttb_j=int(tag>>8);
                    tphi_j=sh_tphi[warp][j&63];
                    if(tok_ctx.enabled==V){
                        const int offset=i0+V*lane;
                        const int64_t base=qs-tok_ctx.q_lut_base_qp+(offset<Lq?offset:-pad);
                        const float *row=tok_ctx.q_p3_lut256+base*256;
                        const unsigned v=tag&255u;
                        const auto a=__ldg(reinterpret_cast<const float4*>(row)+v);
                        p3[0]=a.x;p3[1]=a.y;p3[2]=a.z;p3[3]=a.w;
                        if constexpr(V==6){
                            const auto b=__ldg(reinterpret_cast<const float2*>(row+4*256)+v);
                            p3[4]=b.x;p3[5]=b.y;
                        }
                    } else {
                        #pragma unroll
                        for(int c=0;c<V;c++)p3[c]=__ldg(tok_ctx.q_p3_lut256+int64_t(qr_loc[c])*256+(tag&255u));
                    }
                    cb0=sh_cb[      (keys&255u)];
                    cb1=sh_cb[256 + ((keys>>8)&255u)];
                    cb2=sh_cb[512 + ((keys>>16)&255u)];
                    cb3=sh_cb[768 + (keys>>24)];
                }
                const int4 mt0=sym_evo?sh_dmt4[warp][j&63]:make_int4(0,0,0,0);
                const int32_t mt1=sym_evo?sh_dmt5[warp][j&63]:0;
                #pragma unroll
                for(int c=0;c<V;++c){
                    float se=sh_evo[warp][qa[c]][j&63];
                    if(use_sym_w && qa[c]<20 && ta<20u){
                        const int32_t cov_i32=_dp4a_i4(qdp0[c],mt0,_dp4a_s8(qdp1[c],mt1,0));
                        se=(se+(float)sh_qdm_w[warp][c][lane][ta]*0.03125f)+(float)cov_i32*(1.f/4064.f);
                    }
                    float sj=0.f;
                    if constexpr(COMPUTE_JNT){
                        float w=fminf(1.f,alpha[c]*tdata.x);
                        float bi=t_bias_flat?.5f*(bias[c]+tdata.y):bias[c];
                        float s_str=0.f;
                        if constexpr(TOK_V2){
                            // Four independent sums over disjoint signed-byte products.
                            // The full bound 64*128*128 fits in int32 and exact FP32.
                            int d0=_dp4a_i4(qz0[c],cb0,0);
                            int d1=_dp4a_i4(qz1[c],cb1,0);
                            int d2=_dp4a_i4(qz2[c],cb2,0);
                            int d3=_dp4a_i4(qz3[c],cb3,0);
                            float ell=float((d0+d1)+(d2+d3))*tok_ctx.kappa_over_denom-tok_ctx.psi_tok;
                            float btk=.025f*float(q_tb[c]+ttb_j);
                            float rel=q_wphi[c]*tphi_j;
                            float net=p3[c]-bi;
                            float mixed=rel>0.f?(1.f-rel)*net+rel*(ell-btk):net;
                            s_str=w>0.f?mixed:0.f;
                        } else {
                            float s3;
                            if constexpr(HAS_PROF){
                                int k=min(19,tc);unsigned word=profiles[warp][c][k>>2][lane];
                                s3=tc<20?(float)(int8_t)(word>>((k&3)*8))*.0625f:0.f;
                            } else s3=sh_m3di[21*qstate[c]+tc];
                            s_str=s3-bi;
                        }
                        sj=(1.f-w)*se+w*s_str;
                    }
                    if constexpr(SCORE){
                        const float d=prev_seq+se;
                        prev_seq=seq[c];
                        seq_max=fmaxf(seq_max,d);
                        seq[c]=local_max3(d,up,egap[c]);
                        const float open=seq[c]-seq_go;
                        up=fmaxf(open,up-seq_ge);
                        egap[c]=fmaxf(open,egap[c]-seq_ge);
                    }
                    const Walk diag=walk_match(diagonal,COMPUTE_JNT?sj:se,ta<20&&ta==qa[c]);
                    // All gap penalties are nonnegative. No gap extension can
                    // improve the global maximum or precede its source in
                    // row-major order. Only diagonal ends need be considered.
                    const int pos=known?(i0+V*lane+c)*4096+j:0;
                    walk_choose(best,where,diag,pos);
                    diagonal=h[c];
                    h[c]=walk_max(diag,e[c],carry);
                    const float open=h[c].h-go;
                    e[c]=walk_gap(h[c],e[c],open,ge,ADV_T);
                    carry=walk_gap(h[c],carry,open,ge,ADV_Q);
                }
                border=h[V-1];
                if constexpr(SCORE)tail=seq[V-1];
                if(!last&&lane==31&&live){
                    bounds[2*j]=border;bounds[2*j+1]=carry;
                    if constexpr(SCORE)aux[j]=make_float2(tail,up);
                }
            }
            __syncwarp();
        }
        #pragma unroll
        for(int d=16;d>0;d>>=1){
            Walk x{__shfl_down_sync(0xffffffffu,best.h,d),__shfl_down_sync(0xffffffffu,best.a,d),__shfl_down_sync(0xffffffffu,best.b,d)};
            walk_choose(best,where,x,__shfl_down_sync(0xffffffffu,where,d));
            if constexpr(SCORE)seq_max=fmaxf(seq_max,__shfl_down_sync(0xffffffffu,seq_max,d));
        }
        if(!lane){
            if(best.h<=0.f)best=Walk{};
            if constexpr(SCORE){
                oe[p]=seq_max; oj[p]=best.h;
                int* rec=out_tb+int64_t(p)*3;
                // Bits are sufficient only within the same envelope as
                // a standalone compact walk; all other rows are replayed.
                rec[0]=known?(best.h>0.f?where:0):-1;
                rec[1]=int(best.a); rec[2]=int(best.b);
            }else{
            int32_t* out=out_tb+(int64_t)p*9;
            const int vertical=best.a&4095u,horizontal=(best.a>>12)&4095u;
            const int diags=(best.a>>24)+((best.b&31u)<<8);
            out[1]=best.h>0.f?where>>12:0;out[3]=best.h>0.f?where&4095u:0;
            out[0]=best.h>0.f?out[1]-vertical-diags+1:0;out[2]=best.h>0.f?out[3]-horizontal-diags+1:0;
            out[4]=diags+vertical+horizontal;out[5]=(best.b>>5)&8191u;
            out[6]=diags-out[5];out[7]=best.b>>18;out[8]=0;
            }
        }
    }
}
template <bool COMPUTE_JNT, int QS_STEP, bool HAS_PROF>
__global__ void __launch_bounds__(128) fsw3_dual_warp_f32_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat,
    const uint8_t* __restrict__ q_3di_flat, const float* __restrict__ q_alpha_flat,
    const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat, const uint16_t* __restrict__ t_rvq_flat,
    const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ bnd_buf, int32_t max_lq_stride, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen,
    float go_j, float ge_j, float fs_j, int32_t reverse_target,
    const int8_t* __restrict__ q_3di_prof_flat,
    float* __restrict__ out_evo, float* __restrict__ out_jnt,
    _CudaTokV2Ctx tok_ctx
) {
    // Shorter-diagonal V=2 W=4 warp DP with exact sequential E recurrence (no __fmaf_rn)
    // and exact zero-byte packed target confidence c_tconf_sqrt[(t_3di >> 5) & 7].
    constexpr int V = 2;
    constexpr int W = 4;
    constexpr int tile = 32 * V;
    __shared__ float sh_evo[W][V][20][32];
    __shared__ float sh_rvq[1280], sh_b62[400], sh_m3di[400];
    for (int a = threadIdx.x; a < 1280; a += W * 32) sh_rvq[a] = c_rvq_T[a];
    for (int a = threadIdx.x; a < 400; a += W * 32) {
        sh_b62[a] = c_b62_T[a];
        if constexpr (COMPUTE_JNT && !HAS_PROF) sh_m3di[a] = c_m3di[a];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool has_tbias = (t_bias_flat != nullptr);
    float2* bounds = bnd_buf + (int64_t)(blockIdx.x * W + warp) * max_lq_stride * 2;
    const float2 z = make_float2(0.0f, 0.0f), low = make_float2(-1e9f, -1e9f);
    const float2 g = make_float2(go, go_j), d = make_float2(ge, ge_j), f = make_float2(fs, fs_j);
    const float2 missing = make_float2(-CUDART_INF_F, -CUDART_INF_F);
    while (true) {
        int p = (lane == 0) ? atomicAdd(cursor, 1) : 0;
        p = __shfl_sync(0xffffffffu, p, 0);
        if (p >= P) break;
        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int Lq = pair_q_len[p], Lt = (int)(t_offsets[pair_t_idx[p] + 1] - ts);
        float2 best = z;
        if (Lq >= QS_STEP && Lt >= 1) {
            for (int j0 = 0; j0 < Lt; j0 += tile) {
                bool valid[V], stop[V], active[V];
                const bool sym_dw = (tok_ctx.q_dm_i8 != nullptr && tok_ctx.q_dp_i8 != nullptr);
                int t3d[V], ta_c[V], dmt_dw[V][5];
                float tbi[V], tconf[V];
                #pragma unroll
                for (int c = 0; c < V; ++c) {
                    const int j = j0 + lane * V + c;
                    active[c] = (j < Lt);
                    const int64_t it = ts + (reverse_target ? (Lt - 1 - j) : j);
                    const int ta = active[c] ? t_aa_flat[it] : 21;
                    const int rv = active[c] ? t_rvq_flat[it] : 0;
                    const uint8_t t3_raw = active[c] ? t_3di_flat[it] : 0;
                    ta_c[c] = ta;
                    t3d[c] = (int)(t3_raw & 31u);
                    tconf[c] = active[c] ? c_tconf_sqrt[(t3_raw >> 5) & 7] : 1.0f;
                    tbi[c] = (active[c] && has_tbias) ? ((float)t_bias_flat[it] * 0.02f) : 0.0f;
                    valid[c] = (ta < 20);
                    stop[c] = (ta == 20);
                    #pragma unroll
                    for (int g4 = 0; g4 < 5; ++g4) dmt_dw[c][g4] = 0;
                    const float rg_c = c_rvq_conf[(t3_raw >> 5) & 7];
                    const int r0_c = rv & 15, r1_c = 16 + ((rv >> 4) & 15), r2_c = 32 + ((rv >> 8) & 15), r3_c = 48 + ((rv >> 12) & 15);
                    if (sym_dw) {
                        if (active[c] && valid[c]) {
                            #pragma unroll
                            for (int a = 0; a < 20; ++a) {
                                const float dmx = rg_c * (sh_rvq[a * 64 + r0_c] + sh_rvq[a * 64 + r1_c] + sh_rvq[a * 64 + r2_c] + sh_rvq[a * 64 + r3_c]);
                                sh_evo[warp][c][a][lane] = sh_b62[a * 20 + ta] + dmx;
                                const uint32_t mb = (uint32_t)(uint8_t)(int8_t)__float2int_rn(fminf(127.0f, fmaxf(-127.0f, dmx * 32.0f)));
                                dmt_dw[c][a >> 2] |= (int)(mb << ((a & 3) * 8));
                            }
                        } else {
                            const float fv = (!active[c]) ? -1e9f : (stop[c] ? stop_pen : -0.25f);
                            #pragma unroll
                            for (int a = 0; a < 20; ++a) sh_evo[warp][c][a][lane] = fv;
                        }
                    } else {
                        #pragma unroll 4
                        for (int a = 0; a < 20; ++a) {
                            float se, sj;
                            _warp_sub_score<false, false>(
                                lane, a, active[c], valid[c], stop[c], ta, (int)t3_raw,
                                rv & 15, (rv >> 4) & 15, (rv >> 8) & 15, (rv >> 12) & 15, 0.0f, 0,
                                nullptr, nullptr, nullptr, nullptr, sh_rvq, sh_b62, sh_m3di, false, stop_pen, -1e9f, se, sj
                            );
                            sh_evo[warp][c][a][lane] = se;
                        }
                    }
                }
                __syncwarp();
                float2 h1[V], h2[V], h3[V], h4[V], i1[V], i2[V], i3[V];
                #pragma unroll
                for (int c = 0; c < V; ++c) {
                    h1[c] = missing; h2[c] = missing; h3[c] = missing; h4[c] = missing;
                    i1[c] = low; i2[c] = low; i3[c] = low;
                }
                float2 b1 = missing, b2 = missing, b3 = missing, b4 = missing;
                float2 carry_h = z, carry_e = low;
                const bool has_prev = (j0 > 0), has_next = (j0 + tile < Lt);
                const int end = Lq + min(31, (Lt - 1 - j0) / V);
                for (int u = 0; u < end; ++u) {
                    const int i = u - lane;
                    float2 left_h = _f2_shfl_up(carry_h, 1);
                    float2 left_e = _f2_shfl_up(carry_e, 1);
                    if ((unsigned)i >= (unsigned)Lq) continue;
                    if (lane == 0) {
                        left_h = has_prev ? bounds[2 * i] : z;
                        left_e = has_prev ? bounds[2 * i + 1] : low;
                    }
                    const int64_t qp = qs + i;
                    const int aa = q_aa_flat[qp];
                    float alpha = 0.0f, qbi = 0.0f;
                    int q3 = 0;
                    if constexpr (COMPUTE_JNT) {
                        alpha = q_alpha_flat[qp];
                        qbi = q_bias_flat[qp];
                        if constexpr (!HAS_PROF) q3 = (int)(q_3di_flat[qp] & 31u);
                    }
                    float2 prev1 = b1, prev2 = b2, prev3 = b3, prev4 = b4;
                    b4 = b3; b3 = b2; b2 = b1; b1 = left_h;
                    int qdp_dw[5] = {0, 0, 0, 0, 0};
                    const int8_t* qdm_dw = nullptr;
                    if (sym_dw && aa < 20) {
                        qdm_dw = tok_ctx.q_dm_i8 + qp * 20;
                        const int32_t* qw = reinterpret_cast<const int32_t*>(tok_ctx.q_dp_i8 + qp * 20);
                        #pragma unroll
                        for (int g4 = 0; g4 < 5; ++g4) qdp_dw[g4] = __ldg(qw + g4);
                    }
                    #pragma unroll
                    for (int c = 0; c < V; ++c) {
                        const int j = j0 + lane * V + c;
                        float se;
                        if (aa < 20) {
                            se = sh_evo[warp][c][aa][lane];
                            if (qdm_dw != nullptr && active[c] && valid[c]) {
                                const int32_t cov_i32 = _dp4a_s8(dmt_dw[c][0], qdp_dw[0], _dp4a_s8(dmt_dw[c][1], qdp_dw[1], _dp4a_s8(dmt_dw[c][2], qdp_dw[2], _dp4a_s8(dmt_dw[c][3], qdp_dw[3], _dp4a_s8(dmt_dw[c][4], qdp_dw[4], 0)))));
                                se = (se + (float)__ldg(qdm_dw + ta_c[c]) * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
                            }
                        } else {
                            se = (!active[c]) ? -1e9f : ((aa == 20 || stop[c]) ? stop_pen : -0.25f);
                        }
                        float sj = se;
                        if constexpr (COMPUTE_JNT) {
                            if (aa < 20 && valid[c] && alpha > 0.0f) {
                                const float al_eff = fminf(1.0f, alpha * tconf[c]);
                                float s3 = 0.0f;
                                if (t3d[c] < 20) {
                                    if constexpr (HAS_PROF) s3 = (float)q_3di_prof_flat[qp * 20 + t3d[c]] * 0.0625f;
                                    else if (q3 < 20) s3 = sh_m3di[q3 * 20 + t3d[c]];
                                }
                                const float bi = has_tbias ? (0.5f * (qbi + tbi[c])) : qbi;
                                float s_str = s3 - bi;
                                if constexpr (HAS_PROF) {
                                    if (tok_ctx.enabled && active[c]) {
                                        const int64_t tp_t = ts + (reverse_target ? (Lt - 1 - j) : j);
                                        s_str = _eval_tok_v2_lut(tok_ctx, qp, tp_t, t_3di_flat[tp_t] >> 5, bi, q_3di_prof_flat);
                                    }
                                }
                                sj = (1.0f - al_eff) * se + al_eff * s_str;
                            }
                        }
                        float2 pm, ic;
                        if constexpr (QS_STEP == 1) {
                            pm = _f2_max(z, prev1);
                            ic = _f2_max(_f2_sub(h1[c], g), _f2_sub(i1[c], d));
                        } else {
                            pm = _f2_max(_f2_max(z, prev3), _f2_sub(_f2_max(prev2, prev4), f));
                            ic = _f2_max(_f2_sub(h3[c], g), _f2_sub(i3[c], d));
                        }
                        if (i < QS_STEP) ic = low;
                        const float2 m = _f2_max(z, _f2_max(_f2_add(pm, make_float2(se, sj)), ic));
                        const float2 e = (j > 0) ? _f2_max(_f2_sub(left_h, g), _f2_sub(left_e, d)) : low;
                        const float2 h = active[c] ? _f2_max(m, e) : z;
                        left_h = h;
                        left_e = e;
                        best = _f2_max(best, h);
                        prev4 = h4[c]; prev3 = h3[c]; prev2 = h2[c]; prev1 = h1[c];
                        h4[c] = h3[c]; h3[c] = h2[c]; h2[c] = h1[c]; h1[c] = h;
                        i3[c] = i2[c]; i2[c] = i1[c]; i1[c] = ic;
                    }
                    carry_h = left_h;
                    carry_e = left_e;
                    if (has_next && lane == 31) { bounds[2 * i] = left_h; bounds[2 * i + 1] = left_e; }
                }
                __syncwarp();
            }
        }
        #pragma unroll
        for (int step = 16; step > 0; step >>= 1) best = _f2_max(best, _f2_shfl_down(best, step));
        if (lane == 0) {
            out_evo[p] = best.x;
            if constexpr (COMPUTE_JNT) out_jnt[p] = best.y;
        }
    }
}

template <bool COMPUTE_JNT, int QS_STEP, bool HAS_PROF>
__global__ void __launch_bounds__(1024) fsw3_dual_cta_f32_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat, const uint8_t* __restrict__ t_3di_flat,
    const uint16_t* __restrict__ t_rvq_flat, const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ bnd_buf, int32_t max_lq_stride, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen, float go_j, float ge_j, float fs_j, int32_t reverse_target,
    const int8_t* __restrict__ q_3di_prof_flat,
    float* __restrict__ out_evo, float* __restrict__ out_jnt,
    _CudaTokV2Ctx tok_ctx
) {
    __shared__ float sh_rvq[20 * 64], sh_b62[20 * 20], sh_m3di[20 * 20];
    __shared__ float2 sh_we[32], sh_wi[32], sh_wh[32];
    __shared__ float sh_be[32], sh_bj[32];
    __shared__ int32_t sh_p;

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 1280; i += 1024) sh_rvq[i] = c_rvq_T[i];
    if (tid < 400) {
        sh_b62[tid] = c_b62_T[tid];
        if constexpr (COMPUTE_JNT && !HAS_PROF) sh_m3di[tid] = c_m3di[tid];
    }
    __syncthreads();

    const bool has_tbias = (t_bias_flat != nullptr), rev = (reverse_target != 0);
    float2* my_bnd = bnd_buf + (int64_t)blockIdx.x * (int64_t)max_lq_stride * 2;
    const float2 v_zero = make_float2(0.0f, 0.0f), v_neg = make_float2(-1e9f, -1e9f);
    const float2 v_go = make_float2(go, go_j), v_ge = make_float2(ge, ge_j), v_fs = make_float2(fs, fs_j);
    const float2 v_lge = make_float2((float)lane * ge, (float)lane * ge_j);
    const float2 v_lp1ge = make_float2((float)(lane + 1) * ge, (float)(lane + 1) * ge_j);

    while (true) {
        if (tid == 0) sh_p = atomicAdd(cursor, 1);
        __syncthreads();
        const int32_t p = sh_p;
        if (p >= P) break;

        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int32_t Lt = (int32_t)(t_offsets[pair_t_idx[p] + 1] - ts);
        if (Lq < QS_STEP || Lt < 1) {
            if (tid == 0) { out_evo[p] = 0.0f; if constexpr (COMPUTE_JNT) out_jnt[p] = 0.0f; }
            __syncthreads();
            continue;
        }
        float2 v_best = v_zero;
        for (int32_t j0 = 0; j0 < Lt; j0 += 1024) {
            const int32_t j = j0 + tid;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0;
            float t_bi = 0.0f;
            int64_t tj_col = -1;
            if (active_j) {
                const int64_t tj = rev ? (ts + Lt - 1 - j) : (ts + j);
                tj_col = tj;
                ta = t_aa_flat[tj]; t3d = (int)t_3di_flat[tj];
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            float2 h1 = v_zero, h2 = v_zero, h3 = v_zero, h4 = v_zero;
            float2 i1 = v_neg, i2 = v_neg, i3 = v_neg;
            float2 bh1 = v_zero, bh2 = v_zero, bh3 = v_zero, bh4 = v_zero;
            const bool has_prev = (j0 > 0), has_next = (j0 + 1024 < Lt);

            for (int32_t i = 0; i < Lq; ++i) {
                const int64_t qp = qs + i;
                float se, sj;
                _warp_sub_score<COMPUTE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qp], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qp,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, -1e9f, se, sj, tj_col, &tok_ctx
                );
                float2 v_s = make_float2(se, sj);
                float2 in_h = v_zero, in_e = v_neg;
                if (tid == 0 && has_prev) { in_h = my_bnd[i * 2]; in_e = my_bnd[i * 2 + 1]; }
                float2 pm = v_zero, i_cur = v_neg;
                if constexpr (QS_STEP == 1) {
                    float2 h1_l = _f2_shfl_up(h1, 1);
                    if (lane == 0) h1_l = bh1;
                    if (i >= 1) { pm = _f2_max(pm, h1_l); i_cur = _f2_max(_f2_sub(h1, v_go), _f2_sub(i1, v_ge)); }
                } else {
                    float2 h3_l = _f2_shfl_up(h3, 1);
                    float2 h2_l = _f2_shfl_up(h2, 1);
                    float2 h4_l = _f2_shfl_up(h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3) pm = _f2_max(pm, h3_l);
                    if (i >= 2) pm = _f2_max(pm, _f2_sub(h2_l, v_fs));
                    if (i >= 4) pm = _f2_max(pm, _f2_sub(h4_l, v_fs));
                    if (i >= 3) i_cur = _f2_max(_f2_sub(h3, v_go), _f2_sub(i3, v_ge));
                }
                float2 M_loc = active_j ? _f2_max(v_zero, _f2_max(_f2_add(pm, v_s), i_cur)) : v_zero;
                float2 E0_loc = (wid == 0 && has_prev) ? _f2_max(_f2_sub(in_h, v_go), _f2_sub(in_e, v_ge)) : v_neg;
                float2 E_loc = _warp_solve_E_f2<COMPUTE_JNT>(M_loc, E0_loc, lane, v_go, v_ge, v_lge, v_lp1ge);
                if (lane == 31) {
                    float2 hl = _f2_max(M_loc, E_loc);
                    sh_we[wid] = make_float2(fmaxf(hl.x - go, E_loc.x - ge), fmaxf(hl.y - go_j, E_loc.y - ge_j));
                }
                __syncthreads();
                if (wid == 0) {
                    float w_ge = 32.0f * ge, w_ge_j = 32.0f * ge_j;
                    float2 c = (lane == 0) ? v_neg : sh_we[lane - 1];
                    float px = c.x + (float)lane * w_ge, py = c.y + (float)lane * w_ge_j;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        float tx = __shfl_up_sync(0xffffffffu, px, d);
                        float ty = __shfl_up_sync(0xffffffffu, py, d);
                        if (lane >= d) { px = fmaxf(px, tx); py = fmaxf(py, ty); }
                    }
                    sh_wi[lane] = make_float2(px - (float)lane * w_ge, py - (float)lane * w_ge_j);
                }
                __syncthreads();
                float2 E_cur = E_loc;
                if (wid > 0) {
                    float2 wv = sh_wi[wid];
                    float lg = (float)lane * ge, lg_j = (float)lane * ge_j;
                    E_cur = _f2_max(E_loc, make_float2(fmaxf(-1e9f, wv.x - lg), fmaxf(-1e9f, wv.y - lg_j)));
                }
                float2 h_cur = active_j ? _f2_max(M_loc, E_cur) : v_zero;
                v_best = _f2_max(v_best, h_cur);
                if (lane == 31) sh_wh[wid] = h_cur;
                __syncthreads();
                float2 next_bh = (wid == 0) ? in_h : sh_wh[wid - 1];
                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = next_bh; }
                if (has_next && tid == 1023) { my_bnd[i * 2] = h_cur; my_bnd[i * 2 + 1] = E_cur; }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) v_best = _f2_max(v_best, _f2_shfl_down(v_best, d));
        if (lane == 0) { sh_be[wid] = v_best.x; sh_bj[wid] = v_best.y; }
        __syncthreads();
        if (wid == 0) {
            float be = sh_be[lane], bj = sh_bj[lane];
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                be = fmaxf(be, __shfl_down_sync(0xffffffffu, be, d));
                bj = fmaxf(bj, __shfl_down_sync(0xffffffffu, bj, d));
            }
            if (lane == 0) { out_evo[p] = be; if constexpr (COMPUTE_JNT) out_jnt[p] = bj; }
        }
        __syncthreads();
    }
}

// =============================================================================
// 2. EXACT FP32 3-STATE GOTOH TRACEBACK: CHECKPOINTED WARP + CHECKPOINTED CTA-1024
// =============================================================================
struct _GpuHspRec {
    uint8_t* qa;
    uint8_t* ta;
    float* dv;
    const uint8_t* t_3di;
    const uint16_t* t_rvq;
    const float* sh_b62;
    const float* sh_rvq;
    const int8_t* q_dm_i8;
    const int8_t* q_dp_i8;
    float go, ge, fs, stop_pen;
    int32_t cap;
    int32_t count;
};

__device__ __constant__ double c_aa_bg_d[20] = {
    0.082557790212029011, 0.013809667007465849, 0.05463824808962154,  0.067247070559990796,
    0.038627039749064597, 0.070749521453165043, 0.02271590201942968,  0.059141397641435445,
    0.058040626509228609, 0.096567601235306638, 0.024116881259112287, 0.040628440791634211,
    0.047433205081428974, 0.039327528437583324, 0.055338736778140267, 0.066546581871472069,
    0.053637545705691576, 0.068648055387608861, 0.011007705734132898, 0.029220454476458359,
};

// The local-composition statistic is a separate amino-acid-only walk.
// In particular it does not trace the profile-profile nomination score.
// Keep the reference grid and each serial binary64 accumulation exactly.
namespace local_hsp {
constexpr double alpha = 17.969161926927114;
constexpr double gamma = 0.94586928298854656;
constexpr int grid_rows=44, frequencies=20, score_entries=frequencies*frequencies;
constexpr int stride=score_entries+frequencies;
__device__ __forceinline__ double factor(int g){ return .05 + double(g)*(1.75/43.); }
__device__ __forceinline__ double normalizer(int i){
    return -expm1(-double(i+1)/alpha) * (1./(1.-gamma));
}
__global__ void fill(double *grid,int m){
    const int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<grid_rows*frequencies){
        const int g=i/frequencies,a=i%frequencies;
        double *row=grid+g*stride;
        double bg=0.;
        #pragma unroll 1
        for(int b=0;b<frequencies;++b){
            double value=exp(factor(g)*double(c_b62_T[a*20+b]));
            row[20*a+b]=value;
            bg+=c_aa_bg_d[b]*value;
        }
        row[score_entries+a]=bg;
    }
    if(i<m)grid[grid_rows*stride+i]=normalizer(i);
}
} // namespace local_hsp

template<bool Table=false>
__device__ __noinline__ float _gpu_finalize_hsp_ema(const _GpuHspRec& rec, const double* grid=nullptr) {
    const int32_t M = rec.count;
    if (M <= 1) return 1.0f;
    const double ALPHA = local_hsp::alpha;
    const double GAMMA = local_hsp::gamma;
    const double LAM_REF = 0.91548740845250054;
    double cq[20], ct[20];
    for (int a = 0; a < 20; ++a) { cq[a] = 0.0; ct[a] = 0.0; }
    float* fwd_buf = rec.dv + rec.cap;
    double sf = 0.0;
    for (int32_t i = 0; i < M; ++i) {
        const double d = (double)rec.dv[M - 1 - i];
        sf = GAMMA * sf + d;
        fwd_buf[i] = (float)sf;
    }
    double sw = 0.0, sw2 = 0.0;
    double sb = 0.0, snb = 0.0;
    for (int32_t i = M - 1; i >= 0; --i) {
        const int32_t idx = M - 1 - i;
        const double d = (double)rec.dv[idx];
        sb = GAMMA * sb + d; snb = GAMMA * snb + 1.0;
        const double nf_i = Table ? grid[local_hsp::grid_rows*local_hsp::stride+i] : local_hsp::normalizer(i);
        const double sl = ((double)fwd_buf[i] + sb - d) / fmax(1.0, nf_i + snb - 1.0);
        const double w = (sl > 0.0) ? (sl * sl) : 0.0;
        const uint8_t qa = rec.qa[idx], ta = rec.ta[idx];
        if (w > 0.0 && qa < 20 && ta < 20) {
            fwd_buf[i] = (float)w;
            cq[qa] += w; ct[ta] += w;
            sw += w; sw2 += w * w;
        } else {
            fwd_buf[i] = 0.0f;
        }
    }
    const double den_off = sw * sw - sw2;
    if (sw <= 0.0 || sw2 <= 0.0 || den_off <= 1e-12) return 1.0f;
    const double n_eff = (sw * sw) / sw2;
    const double inv_sw = 1.0 / sw;
    const double denom2 = (n_eff + ALPHA) * (n_eff + ALPHA);
    const double c_off = (n_eff * n_eff) / denom2;
    const double c_cr  = (n_eff * ALPHA) / denom2;
    const double c_bg  = (ALPHA * ALPHA) / denom2;
    auto eval_m = [&](int g) -> double {
        const double lam = local_hsp::factor(g);
        const double *row = Table ? grid+g*local_hsp::stride : nullptr;
        double m_all = 0.0, m_qbg = 0.0, m_bgt = 0.0, m_bg = 0.0, m_diag = 0.0;
        for (int a = 0; a < 20; ++a) {
            double s_t = 0.0, s_b = 0.0;
            for (int b = 0; b < 20; ++b) {
                const double eab = Table ? row[a*20+b] : exp(lam * (double)rec.sh_b62[a * 20 + b]);
                s_t += ct[b] * eab;
                if constexpr (!Table) s_b += c_aa_bg_d[b] * eab;
            }
            if constexpr (Table) s_b = row[local_hsp::score_entries+a];
            m_all += cq[a] * s_t;
            m_qbg += (cq[a] * inv_sw) * s_b;
            m_bgt += c_aa_bg_d[a] * (s_t * inv_sw);
            m_bg  += c_aa_bg_d[a] * s_b;
        }
        for (int32_t i = 0; i < M; ++i) {
            const double w = (double)fwd_buf[i];
            if (w <= 0.0) continue;
            const int32_t idx = M - 1 - i;
            const int qa = (int)rec.qa[idx], ta = (int)rec.ta[idx];
            const double value = Table ? row[qa*20+ta] : exp(lam * (double)rec.sh_b62[qa * 20 + ta]);
            m_diag += (w * w) * value;
        }
        const double m_off = fmax(0.0, (m_all - m_diag) / den_off);
        return c_off * m_off + c_cr * (m_qbg + m_bgt) + c_bg * m_bg;
    };
    double lam_star = 1.80;
    if (eval_m(0) >= 1.0) {
        lam_star = 0.05;
    } else if (eval_m(43) >= 1.0) {
        int lo = 0, hi = 43;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if (eval_m(mid) >= 1.0) hi = mid; else lo = mid;
        }
        const double m_lo = eval_m(lo), m_hi = eval_m(hi);
        const double dm = m_hi - m_lo;
        const double l_lo = 0.05 + (double)lo * (1.75 / 43.0);
        const double l_hi = 0.05 + (double)hi * (1.75 / 43.0);
        lam_star = (dm > 1e-12) ? (l_lo + (1.0 - m_lo) / dm * (l_hi - l_lo)) : l_lo;
    }
    return (float)fmin(1.0, fmax(0.05, lam_star / LAM_REF));
}

template <int QS_STEP, bool FLAT_ROW, int Direct=0>
__device__ __forceinline__ int _walk_bt_block(
    const uint8_t* __restrict__ my_bt, int32_t max_lq_stride, int32_t blk_j0,
    const uint8_t* __restrict__ q_aa, const uint8_t* __restrict__ t_aa,
    int32_t& ci, int32_t& cj, int32_t& state,
    int32_t& q_start, int32_t& t_start,
    int32_t& alen, int32_t& n_id, int32_t& n_mm, int32_t& n_go, int32_t& n_fs, int checkpoint_width = 0,
    _GpuHspRec* hsp_rec = nullptr
) {
    while (ci >= 0 && cj >= blk_j0) {
        int32_t lj = cj - blk_j0;
        uint8_t packed;
        if constexpr (Direct) {
            constexpr int tile = 32 * Direct;
            const int lane = (lj % tile) / Direct;
            const int64_t tick = int64_t(lj / tile) * (max_lq_stride+31) + ci + lane;
            packed = my_bt[tile*tick + lj%tile];
        } else if constexpr (FLAT_ROW) {
            packed = my_bt[(int64_t)ci * 1024 + lj];
        } else {
            constexpr int V = 2;
            constexpr int tile = 32 * V;
            const int start = (lj / tile) * tile;
            const int width = min(tile, checkpoint_width - start);
            const int within = lj - start;
            const int row = (ci + within / V) % max_lq_stride;
            packed = my_bt[(int64_t)start * max_lq_stride + (int64_t)row * width + within];
        }
        if (state == 0) {
            uint8_t code = packed & 0x07;
            if (code == 0) return 1;
            if (code <= 3) {
                q_start = ci; t_start = cj; ++alen;
                const uint8_t qa_c = q_aa[ci], ta_c = t_aa[cj];
                if (qa_c == ta_c && qa_c < 20) ++n_id; else ++n_mm;
                if (hsp_rec && hsp_rec->count < hsp_rec->cap) {
                    float sub_c = (qa_c == 20 || ta_c == 20) ? hsp_rec->stop_pen : 0.0f;
                    if (qa_c < 20 && ta_c < 20) {
                        const uint16_t rv = hsp_rec->t_rvq[cj];
                        const float rg = c_rvq_conf[(hsp_rec->t_3di[cj] >> 5) & 7];
                        const int r0 = rv & 15, r1 = 16 + ((rv >> 4) & 15), r2 = 32 + ((rv >> 8) & 15), r3 = 48 + ((rv >> 12) & 15);
                        const float dm_qa = rg * (hsp_rec->sh_rvq[(int)qa_c * 64 + r0]
                                                + hsp_rec->sh_rvq[(int)qa_c * 64 + r1]
                                                + hsp_rec->sh_rvq[(int)qa_c * 64 + r2]
                                                + hsp_rec->sh_rvq[(int)qa_c * 64 + r3]);
                        if (hsp_rec->q_dm_i8 && hsp_rec->q_dp_i8) {
                            const int8_t* qdm_r = hsp_rec->q_dm_i8 + (int64_t)ci * 20;
                            const int8_t* qdp_r = hsp_rec->q_dp_i8 + (int64_t)ci * 20;
                            int32_t cov_i32 = 0;
                            for (int x = 0; x < 20; ++x) {
                                const float* rx = hsp_rec->sh_rvq + x * 64;
                                const float dmx = rg * (rx[r0] + rx[r1] + rx[r2] + rx[r3]);
                                cov_i32 += (int32_t)qdp_r[x] * (int32_t)__float2int_rn(fminf(127.0f, fmaxf(-127.0f, dmx * 32.0f)));
                            }
                            sub_c = ((hsp_rec->sh_b62[(int)qa_c * 20 + ta_c] + dm_qa) + (float)qdm_r[ta_c] * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
                        } else {
                            sub_c = hsp_rec->sh_b62[(int)qa_c * 20 + ta_c] + dm_qa;
                        }
                    }
                    if (code == 2 || code == 3) sub_c -= hsp_rec->fs;
                    const int32_t s_idx = hsp_rec->count++;
                    hsp_rec->qa[s_idx] = qa_c;
                    hsp_rec->ta[s_idx] = ta_c;
                    hsp_rec->dv[s_idx] = sub_c;
                }
                if (code == 2 || code == 3) { ++n_fs; ++n_go; }
                int32_t step_i = (code == 1) ? QS_STEP : ((code == 2) ? 2 : 4);
                if (ci < step_i || cj == 0) return 1;
                ci -= step_i; --cj;
            } else if (code == 4) { ++n_go; state = 4; }
            else { ++n_go; state = 5; }
        } else if (state == 4) {
            q_start = ci; t_start = cj; ++alen;
            bool keep_e = (packed & 0x08) != 0;
            if (hsp_rec && hsp_rec->count > 0) hsp_rec->dv[hsp_rec->count - 1] -= (keep_e ? hsp_rec->ge : hsp_rec->go);
            if (cj == 0) return 1;
            --cj; state = keep_e ? 4 : 0;
        } else {
            q_start = ci; t_start = cj; ++alen;
            bool keep_i = (packed & 0x10) != 0;
            if (hsp_rec && hsp_rec->count > 0) hsp_rec->dv[hsp_rec->count - 1] -= (keep_i ? hsp_rec->ge : hsp_rec->go);
            if (ci < QS_STEP) return 1;
            ci -= QS_STEP; state = keep_i ? 5 : 0;
        }
    }
    return (ci < 0 || cj < 0) ? 1 : 0;
}

namespace local_hsp {
constexpr int V=4, W=2, width=32*V;
struct Board {
    float rvq[1280],b62[400];
    float sub[W][22][V][32];
    float2 edge[W][32];
};

__device__ __forceinline__ _GpuHspRec record(uint8_t* bytes,int cap){
    _GpuHspRec r{};
    r.cap=cap;
    r.dv=reinterpret_cast<float*>(bytes);
    r.qa=bytes+8*cap;
    r.ta=r.qa+cap;
    return r;
}

// One byte per cell: predecessor, horizontal extend, vertical extend.
// The address follows the systolic clock so all 32 lanes write a single
// contiguous cache line, including the first and last partial diagonals.
template<int Step>
__global__ void __launch_bounds__(32*W) align(
    int n_pairs,const int4* pairs,const int64_t* offsets,const int64_t* qo,const uint8_t* qa,
    const int8_t* qdm,const int8_t* qdp,const int64_t* to,const uint8_t* ta,const uint8_t* t3,const uint16_t* rvq,
    float go,float ge,float fs,float stop,int workers,int64_t slot,uint8_t* arena,
    int* cursor,int* summary,uint8_t* records,int2* meta){
    __shared__ Board buf;
    constexpr int H=Step==1?1:4;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,worker=W*blockIdx.x+warp;
    for(int i=threadIdx.x;i<1280;i+=32*W)buf.rvq[i]=c_rvq_T[i];
    for(int i=threadIdx.x;i<400;i+=32*W)buf.b62[i]=c_b62_T[i];
    __syncthreads();
    if(worker>=workers)return;
    uint8_t* base=arena+worker*slot;
    auto edge=reinterpret_cast<float2*>(base);
    for(;;){
        int p=lane?0:atomicAdd(cursor,1);
        p=__shfl_sync(~0u,p,0);
        if(p>=n_pairs)break;
        const auto in=pairs[p];
        const int n=in.w;
        const int64_t qs=qo[in.x]+in.z,ts=to[in.y];
        const int m=int(to[in.y+1]-ts);
        const int cap=min(n,m);
        const int64_t span=int64_t(n+31)*width;
        int* row=summary+int64_t(p)*9;
        if(n<Step || m<=0){
            if(lane<9)row[lane]=0;
            if(!lane)meta[p]={0,0};
            continue;
        }
        const int strips=(m-1)/width;
        if(int64_t(n)*sizeof(float2)*strips+span>slot
           ||offsets[p+1]-offsets[p]<10LL*cap){
            if(!lane){row[4]=-1;meta[p]={0,0};}
            continue;
        }
        using Word=typename std::conditional<V==4,uint32_t,uint16_t>::type;
        auto tape=reinterpret_cast<Word*>(edge+n*strips);
        _GpuHspRec rec=record(records+offsets[p],cap);
        rec.t_3di=t3+ts;rec.t_rvq=rvq+ts;rec.sh_b62=buf.b62;rec.sh_rvq=buf.rvq;
        rec.go=go;rec.ge=ge;rec.fs=fs;rec.stop_pen=stop;
        rec.q_dm_i8=qdm?qdm+20*qs:nullptr;
        rec.q_dp_i8=qdp?qdp+20*qs:nullptr;
        int ri=0,rj=0,gap=0;
        int first=0,second=0,count=0,id=0,miss=0,opens=0,shifts=0;
        float best=0.f;
        int where=0;
        int start=0,high=n;
        bool replay=false;
        // Checkpoints store only the two affine-gap boundary values
        // needed by the next strip. Once the terminal maximum is known,
        // regenerate one strip at a time in reverse order, stopping at
        // the first reset. A single strip needs no replay.
        for(;;){
            const bool write=replay || !strips;
            const int id_tile=start/width;
            const int left=start+V*lane;
            // The forward path and the reverse local walk use the same
            // twenty symmetric profile terms. Each signed dot is exact:
            // the largest possible sum is 20*128*127, below 2^24.
            int packed[V][5];
            int symbol[V];
            #pragma unroll
            for(int c=0;c<V;++c){
                const int j=left+c;
                const int64_t k=ts+j;
                const int y=j<m?ta[k]:20;
                const int r=j<m?rvq[k]:0;
                const float sh=j<m?c_rvq_conf[t3[k]>>5]:0.f;
                symbol[c]=y;
                #pragma unroll
                for(int j=0;j<5;++j){
                    unsigned word=0;
                    #pragma unroll
                    for(int k=0;k<4;++k){
                    const int a=4*j+k;
                    const float* x=buf.rvq+64*a;
                    const float corr=sh*(x[r&15]+x[16+((r>>4)&15)]+x[32+((r>>8)&15)]+x[48+(r>>12)]);
                    buf.sub[warp][a][c][lane]=y<20?buf.b62[20*a+y]+corr:(y==20?stop:-.25f);
                    int quant=__float2int_rn(fminf(127.f,fmaxf(-127.f,corr*32.f)));
                    word|=unsigned(quant&255)<<(8*k);
                    }
                    packed[c][j]=y<20?int(word):0;
                }
                buf.sub[warp][20][c][lane]=stop;
                buf.sub[warp][21][c][lane]=y==20?stop:-.25f;
            }
            __syncwarp();
            float prev[V][H]={},vert[V][Step]={},old[H]={};
            float last=0.f,ext=0.f;
            for(int tick=0;tick<high+31;++tick){
                const int i=tick-lane;
                const bool valid=unsigned(i)<unsigned(high);
                const int a=valid?min(21,int(qa[qs+i])):20;
                if(!(tick&31)){
                    const int r=tick+lane;
                    buf.edge[warp][lane]=(start && r<high)?edge[(id_tile-1)*n+r]:make_float2(0.f,0.f);
                    __syncwarp();
                }
                const auto carry=buf.edge[warp][tick&31];
                const float l=__shfl_up_sync(~0u,last,1),f=__shfl_up_sync(~0u,ext,1);
                last=lane?l:carry.x;ext=lane?f:carry.y;
                float pred[H];
                #pragma unroll
                for(int k=0;k<H;++k)pred[k]=old[k];
                #pragma unroll
                for(int k=H-1;k>0;--k)old[k]=old[k-1];
                old[0]=last;
                const int64_t src=valid?qs+i:qs;
                const bool profile=qdm && qdp && a<20;
                const auto* mat=qdp?reinterpret_cast<const int*>(qdp)+5*src:nullptr;
                int coeff[5];
                #pragma unroll
                for(int k=0;k<5;++k)coeff[k]=profile?__ldg(mat+k):0;
                unsigned actions=0;
                #pragma unroll
                for(int c=0;c<V;++c){
                    int from=1;
                    float par=pred[Step-1];
                    if constexpr(Step==3){
                        if(pred[1]-fs>par){par=pred[1]-fs;from=2;}
                        if(pred[3]-fs>par){par=pred[3]-fs;from=3;}
                    }
                    int dot=0;
                    #pragma unroll
                    for(int k=0;k<5;++k)dot=_dp4a_s8(packed[c][k],coeff[k],dot);
                    const int dm=profile && symbol[c]<20?qdm[src*20+symbol[c]]:0;
                    const float sub=(buf.sub[warp][a][c][lane]+float(dm)*.03125f)+float(dot)*(1.f/4064.f);
                    const float diag=par+sub;
                    const float vo=prev[c][Step-1]-go,ve=vert[c][Step-1]-ge;
                    const float ho=last-go,he=ext-ge;
                    const float ins=fmaxf(vo,ve),del=fmaxf(ho,he);
                    const float main=fmaxf(0.f,diag);
                    const float now=fmaxf(main,del);
                    int code=diag>0.f?from:0;
                    if(del>main)code=4;
                    if(ins>now)code=5;
                    code|=int(he>ho)<<3;
                    code|=int(ve>vo)<<4;
                    actions|=unsigned(code)<<(8*c);
                    last=fmaxf(now,ins);ext=del;
                    #pragma unroll
                    for(int k=0;k<H;++k)pred[k]=prev[c][k];
                    #pragma unroll
                    for(int k=H-1;k>0;--k)prev[c][k]=prev[c][k-1];
                    prev[c][0]=last;
                    #pragma unroll
                    for(int k=Step-1;k>0;--k)vert[c][k]=vert[c][k-1];
                    vert[c][0]=ins;
                    const int pos=int(unsigned(i)*unsigned(m)+unsigned(left+c));
                    if(!replay && valid && left+c<m && (last>best || (last==best && pos<where))){best=last;where=pos;}
                }
                if(write)tape[int64_t(tick)*32+lane]=Word(actions);
                if(lane==31 && !write && valid && start+width<m)
                    edge[id_tile*n+i]=make_float2(last,ext);
            }
            __syncwarp();
            if(!replay){
                if(start+width<m){start+=width;continue;}
                #pragma unroll
                for(int k=16;k>0;k>>=1){
                    const float score=__shfl_down_sync(~0u,best,k);
                    const int at=__shfl_down_sync(~0u,where,k);
                    if(score>best || (score==best && at<where)){best=score;where=at;}
                }
                if(!lane){
                    ri=where/m;rj=where%m;
                    first=ri;second=rj;
                    row[1]=ri;row[3]=rj;
                }
                if(__shfl_sync(~0u,best,0)<=0.f)break;
            }
            if(write){
                int done=0;
                if(!lane)done=_walk_bt_block<Step,false,V>(
                    reinterpret_cast<const uint8_t*>(tape),n,start,qa+qs,ta+ts,
                    ri,rj,gap,first,second,count,id,miss,opens,shifts,0,&rec);
                if(__shfl_sync(~0u,done,0))break;
            }
            high=__shfl_sync(~0u,ri,0)+1;
            start=(__shfl_sync(~0u,rj,0)/width)*width;
            replay=true;
        }
        if(!lane){
            row[0]=first;row[2]=second;row[4]=count;row[5]=id;
            row[6]=miss;row[7]=opens;row[8]=shifts;
            meta[p]={rec.count,cap};
        }
        __syncwarp();
    }
}

__global__ void adjust(int n,const int64_t* offsets,uint8_t* records,const int2* meta,
                       const double* grid,float* weights){
    const int p=blockDim.x*blockIdx.x+threadIdx.x;
    if(p>=n)return;
    _GpuHspRec rec=record(records+offsets[p],meta[p].y);
    rec.count=meta[p].x;
    weights[p]=_gpu_finalize_hsp_ema<true>(rec,grid);
}

extern "C" int parallax_cuda_hsp_workers(int step){
    auto fn=step==1?align<1>:align<3>;
    int active=0;
    if(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,fn,W*32,0)!=cudaSuccess)return 0;
    return active*W;
}

extern "C" int parallax_cuda_local_hsp(
    int n,int step,const int4* pairs,const int64_t* offsets,const int64_t* qo,const uint8_t* qa,
    const int8_t* qdm,const int8_t* qdp,const int64_t* to,const uint8_t* ta,const uint8_t* t3,const uint16_t* rvq,
    float go,float ge,float fs,float stop,int workers,int64_t slot,uint8_t* arena,
    int* cursor,int* summary,uint8_t* records,int2* meta,float* weights,double* grid,int length,cudaStream_t s){
    if(n<=0)return 0;
    if(workers<=0 || (step!=1 && step!=3) || slot<=0 || slot%alignof(float2))return int(cudaErrorInvalidValue);
    auto rc=cudaMemsetAsync(cursor,0,sizeof(int),s);
    if(rc!=cudaSuccess)return int(rc);
    if(length>0){
        fill<<<(max(length,grid_rows*frequencies)+255)/256,256,0,s>>>(grid,length);
        if(auto e=cudaGetLastError())return int(e);
    }
    auto fn=step==1?align<1>:align<3>;
    fn<<<(workers+W-1)/W,32*W,0,s>>>(n,pairs,offsets,qo,qa,qdm,qdp,to,ta,t3,rvq,go,ge,fs,stop,
        workers,slot,arena,cursor,summary,records,meta);
    if(auto e=cudaGetLastError())return int(e);
    adjust<<<(n+127)/128,128,0,s>>>(n,offsets,records,meta,grid,weights);
    return int(cudaGetLastError());
}
} // namespace local_hsp

__device__ __forceinline__ bool trace_slot_fits(const int64_t* starts, int id, int n_slots,
                                                int64_t bytes, int64_t arena_bytes) {
    if (id < 0 || id >= n_slots) return false;
    const int64_t lo = starts[id], hi = starts[id + 1];
    return 0 <= lo && (lo % alignof(float2)) == 0 && lo <= hi && hi <= arena_bytes && bytes <= hi - lo;
}

template <bool USE_JNT, int QS_STEP, bool HAS_PROF, bool WANT_HSP = false>
__global__ void __launch_bounds__(128) fsw3_traceback_warp_ckpt_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat,
    const uint8_t* __restrict__ q_3di_flat, const float* __restrict__ q_alpha_flat,
    const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat, const uint16_t* __restrict__ t_rvq_flat,
    const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ bnd_buf, float2* __restrict__ ckpt_buf, uint8_t* __restrict__ bt_buf,
    int32_t legacy_stride, int32_t s_chk_strips, int32_t max_ckpts, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen, const int8_t* __restrict__ q_3di_prof_flat,
    int32_t* __restrict__ out_tb, uint8_t* __restrict__ arena,
    const int64_t* __restrict__ starts, int32_t n_slots, int64_t arena_bytes,
    _CudaTokV2Ctx tok_ctx, float* __restrict__ out_hsp_counts = nullptr
) {
    // Two-column diagonal tape traceback with exact sequential E recurrence (no __fmaf_rn),
    // exact zero-byte target confidence c_tconf_sqrt[(t_3di >> 5) & 7], and exact modulo row indexing.
    constexpr int V = 2;
    constexpr int W = 4;
    constexpr int tile = V * 32;
    __shared__ float sh_evo[W][V][20][32];
    __shared__ float sh_rvq[1280], sh_b62[400], sh_m3di[400];
    for (int a = threadIdx.x; a < 1280; a += W * 32) sh_rvq[a] = c_rvq_T[a];
    for (int a = threadIdx.x; a < 400; a += W * 32) {
        sh_b62[a] = c_b62_T[a];
        if constexpr (USE_JNT && !HAS_PROF) sh_m3di[a] = c_m3di[a];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_id = blockIdx.x * W + warp, s_chk = s_chk_strips * 32;
    const bool has_tbias = (t_bias_flat != nullptr);
    const float low = -1e9f;
    if (starts && warp_id >= P) return;
    const unsigned first_wave = starts ? gridDim.x * W : 0u;
    bool initial = starts != nullptr;
    while (true) {
        int p = 0;
        if (lane == 0) {
            p = initial ? warp_id : int(min(unsigned(P), first_wave + unsigned(atomicAdd(cursor, 1))));
        }
        initial = false;
        p = __shfl_sync(0xffffffffu, p, 0);
        if (p >= P) break;
        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int Lq = pair_q_len[p], Lt = (int)(t_offsets[pair_t_idx[p] + 1] - ts);
        if (Lq < QS_STEP || Lt < 1) { if (lane < 9) out_tb[(int64_t)p * 9 + lane] = 0; if (lane == 0 && out_hsp_counts) out_hsp_counts[p] = 1.0f; continue; }
        const int32_t max_lq_stride = starts ? Lq : legacy_stride;
        const int64_t checks = starts ? (Lt - 1) / s_chk : max_ckpts;
        if (starts) {
            const int64_t tape = min(s_chk, ((Lt - 1) / tile + 1) * tile);
            const int64_t bytes = int64_t(Lq) * (sizeof(float2) * (1 + checks) + tape);
            if (!trace_slot_fits(starts, warp_id, n_slots, bytes, arena_bytes)) {
                if (lane == 0) out_tb[int64_t(p) * 9 + 4] = -1;
                continue;
            }
        }
        float2* my_bnd = starts ? reinterpret_cast<float2*>(arena + starts[warp_id]) :
            bnd_buf + int64_t(warp_id) * max_lq_stride;
        float2* my_ckpt = starts ? my_bnd + max_lq_stride :
            ckpt_buf + int64_t(warp_id) * checks * max_lq_stride;
        uint8_t* my_bt = starts ? reinterpret_cast<uint8_t*>(my_ckpt + checks * max_lq_stride) :
            bt_buf + int64_t(warp_id) * s_chk * max_lq_stride;
        float best_h = 0.0f; int best_i = 0, best_j = 0;
        const bool single_pass = (Lt <= s_chk);
        const uint8_t* q_aa = q_aa_flat + qs;
        const uint8_t* t_aa = t_aa_flat + ts;
        int ci = Lq - 1, cj = Lt - 1, q_end = 0, t_end = 0, q_start = 0, t_start = 0;
        int alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
        _GpuHspRec hsp_rec{};
        if constexpr (WANT_HSP) { if (out_hsp_counts && arena) {
            const int32_t step_cap = max_lq_stride;
            const int64_t w_bytes = (((int64_t)step_cap * 10) + 15LL) & ~15LL;
            uint8_t* w_base = arena + (int64_t)warp_id * w_bytes;
            hsp_rec.dv = reinterpret_cast<float*>(w_base);
            hsp_rec.qa = w_base + (int64_t)step_cap * 8;
            hsp_rec.ta = hsp_rec.qa + step_cap;
            hsp_rec.t_3di = t_3di_flat + ts;
            hsp_rec.t_rvq = t_rvq_flat + ts;
            hsp_rec.sh_b62 = sh_b62;
            hsp_rec.sh_rvq = sh_rvq;
            hsp_rec.q_dm_i8 = (tok_ctx.q_dm_i8 && tok_ctx.q_dp_i8) ? (tok_ctx.q_dm_i8 + qs * 20) : nullptr;
            hsp_rec.q_dp_i8 = (tok_ctx.q_dm_i8 && tok_ctx.q_dp_i8) ? (tok_ctx.q_dp_i8 + qs * 20) : nullptr;
            hsp_rec.go = go; hsp_rec.ge = ge; hsp_rec.fs = fs; hsp_rec.stop_pen = stop_pen;
            hsp_rec.cap = step_cap; hsp_rec.count = 0;
        } }
        bool replay = false;
        int blk_j0 = 0;
        for (;;) {
            const int rows = ci + 1, end_j = cj + 1;
            const bool write = single_pass || replay;
            for (int j0 = blk_j0; j0 < end_j;) {
                const int width = min(tile, s_chk - (j0 % s_chk));
                const int je = min(j0 + width, end_j);
                const bool next = (je < end_j), ckpt = next && (!write) && ((je % s_chk) == 0);
                const float2* src = (j0 == blk_j0 && j0 > 0) ? (my_ckpt + (int64_t)(j0 / s_chk - 1) * max_lq_stride) : my_bnd;
                float2* dst = ckpt ? (my_ckpt + (int64_t)(je / s_chk - 1) * max_lq_stride) : nullptr;
                const int64_t tape_base = write ? ((int64_t)(j0 - blk_j0) * max_lq_stride) : 0;
                bool valid[V], stop[V], active[V];
                const bool sym_tb_w = (tok_ctx.q_dm_i8 != nullptr && tok_ctx.q_dp_i8 != nullptr);
                int t3d[V], ta_c[V], dmt_pk[V][5];
                float tbi[V], tconf[V];
                #pragma unroll
                for (int c = 0; c < V; ++c) {
                    const int j = j0 + lane * V + c;
                    active[c] = (j < je);
                    const int64_t it = ts + j;
                    const int ta = active[c] ? t_aa_flat[it] : 21;
                    const int rv = active[c] ? t_rvq_flat[it] : 0;
                    const uint8_t t3_raw = active[c] ? t_3di_flat[it] : 0;
                    ta_c[c] = ta;
                    t3d[c] = (int)(t3_raw & 31u);
                    tconf[c] = active[c] ? c_tconf_sqrt[(t3_raw >> 5) & 7] : 1.0f;
                    tbi[c] = (active[c] && has_tbias) ? ((float)t_bias_flat[it] * 0.02f) : 0.0f;
                    valid[c] = (ta < 20);
                    stop[c] = (ta == 20);
                    #pragma unroll
                    for (int g4 = 0; g4 < 5; ++g4) dmt_pk[c][g4] = 0;
                    const float rg_c = c_rvq_conf[(t3_raw >> 5) & 7];
                    const int r0_c = rv & 15, r1_c = 16 + ((rv >> 4) & 15), r2_c = 32 + ((rv >> 8) & 15), r3_c = 48 + ((rv >> 12) & 15);
                    if (sym_tb_w) {
                        if (active[c] && valid[c]) {
                            #pragma unroll
                            for (int a = 0; a < 20; ++a) {
                                const float dmx = rg_c * (sh_rvq[a * 64 + r0_c] + sh_rvq[a * 64 + r1_c] + sh_rvq[a * 64 + r2_c] + sh_rvq[a * 64 + r3_c]);
                                sh_evo[warp][c][a][lane] = sh_b62[a * 20 + ta] + dmx;
                                const uint32_t mb = (uint32_t)(uint8_t)(int8_t)__float2int_rn(fminf(127.0f, fmaxf(-127.0f, dmx * 32.0f)));
                                dmt_pk[c][a >> 2] |= (int)(mb << ((a & 3) * 8));
                            }
                        } else {
                            const float fv = (!active[c]) ? low : (stop[c] ? stop_pen : -0.25f);
                            #pragma unroll
                            for (int a = 0; a < 20; ++a) sh_evo[warp][c][a][lane] = fv;
                        }
                    } else {
                        #pragma unroll 4
                        for (int a = 0; a < 20; ++a) {
                            float se, sj;
                            _warp_sub_score<false, false>(
                                lane, a, active[c], valid[c], stop[c], ta, (int)t3_raw,
                                rv & 15, (rv >> 4) & 15, (rv >> 8) & 15, (rv >> 12) & 15, 0.0f, 0,
                                nullptr, nullptr, nullptr, nullptr, sh_rvq, sh_b62, sh_m3di, false, stop_pen, low, se, sj
                            );
                            sh_evo[warp][c][a][lane] = se;
                        }
                    }
                }
                __syncwarp();
                float h1[V], h2[V], h3[V], h4[V], i1[V], i2[V], i3[V];
                #pragma unroll
                for (int c = 0; c < V; ++c) { h1[c] = h2[c] = h3[c] = h4[c] = 0.0f; i1[c] = i2[c] = i3[c] = low; }
                float b1 = 0.0f, b2 = 0.0f, b3 = 0.0f, b4 = 0.0f, carry_h = 0.0f, carry_e = low;
                const int end_u = rows + (je - 1 - j0) / V;
                for (int u = 0; u < end_u; ++u) {
                    const int i = u - lane;
                    float left_h = __shfl_up_sync(0xffffffffu, carry_h, 1);
                    float left_e = __shfl_up_sync(0xffffffffu, carry_e, 1);
                    if ((unsigned)i >= (unsigned)rows) continue;
                    if (lane == 0) {
                        float2 st = (j0 > 0) ? src[i] : make_float2(0.0f, low);
                        left_h = st.x;
                        left_e = st.y;
                    }
                    const int aa = q_aa[i];
                    const int64_t qp = qs + i;
                    float alpha = 0.0f, qbi = 0.0f;
                    int q3 = 0;
                    if constexpr (USE_JNT) {
                        alpha = q_alpha_flat[qp];
                        qbi = q_bias_flat[qp];
                        if constexpr (!HAS_PROF) q3 = (int)(q_3di_flat[qp] & 31u);
                    }
                    float prev1 = b1, prev2 = b2, prev3 = b3, prev4 = b4;
                    b4 = b3; b3 = b2; b2 = b1; b1 = left_h;
                    const int row = u % max_lq_stride;
                    int qdp_ck[5] = {0, 0, 0, 0, 0};
                    const int8_t* qdm_ck = nullptr;
                    if (sym_tb_w && aa < 20) {
                        qdm_ck = tok_ctx.q_dm_i8 + qp * 20;
                        const int32_t* qw = reinterpret_cast<const int32_t*>(tok_ctx.q_dp_i8 + qp * 20);
                        #pragma unroll
                        for (int g4 = 0; g4 < 5; ++g4) qdp_ck[g4] = __ldg(qw + g4);
                    }
                    #pragma unroll
                    for (int c = 0; c < V; ++c) {
                        const int j = j0 + lane * V + c;
                        float se;
                        if (aa < 20) {
                            se = sh_evo[warp][c][aa][lane];
                            if (qdm_ck != nullptr && active[c] && valid[c]) {
                                const int32_t cov_i32 = _dp4a_s8(dmt_pk[c][0], qdp_ck[0], _dp4a_s8(dmt_pk[c][1], qdp_ck[1], _dp4a_s8(dmt_pk[c][2], qdp_ck[2], _dp4a_s8(dmt_pk[c][3], qdp_ck[3], _dp4a_s8(dmt_pk[c][4], qdp_ck[4], 0)))));
                                se = (se + (float)__ldg(qdm_ck + ta_c[c]) * 0.03125f) + (float)cov_i32 * (1.0f / 4064.0f);
                            }
                        } else {
                            se = (!active[c]) ? low : ((aa == 20 || stop[c]) ? stop_pen : -0.25f);
                        }
                        float s = se;
                        if constexpr (USE_JNT) {
                            if (aa < 20 && valid[c] && alpha > 0.0f) {
                                const float al_eff = fminf(1.0f, alpha * tconf[c]);
                                float s3 = 0.0f;
                                if (t3d[c] < 20) {
                                    if constexpr (HAS_PROF) s3 = (float)q_3di_prof_flat[qp * 20 + t3d[c]] * 0.0625f;
                                    else if (q3 < 20) s3 = sh_m3di[q3 * 20 + t3d[c]];
                                }
                                const float bi = has_tbias ? (0.5f * (qbi + tbi[c])) : qbi;
                                float s_str = s3 - bi;
                                if constexpr (HAS_PROF) {
                                    if (tok_ctx.enabled && active[c]) {
                                        const int64_t tp_t = ts + j;
                                        s_str = _eval_tok_v2_lut(tok_ctx, qp, tp_t, t_3di_flat[tp_t] >> 5, bi, q_3di_prof_flat);
                                    }
                                }
                                s = (1.0f - al_eff) * se + al_eff * s_str;
                            }
                        }
                        float prev = 0.0f, io = low, ie = low;
                        uint8_t m_src = 1;
                        if constexpr (QS_STEP == 1) {
                            if (i >= 1) { prev = prev1; io = h1[c] - go; ie = i1[c] - ge; }
                        } else {
                            if (i >= 3) { prev = prev3; io = h3[c] - go; ie = i3[c] - ge; }
                            if (i >= 2 && (prev2 - fs) > prev) { prev = prev2 - fs; m_src = 2; }
                            if (i >= 4 && (prev4 - fs) > prev) { prev = prev4 - fs; m_src = 3; }
                        }
                        const float m = prev + s, ic = fmaxf(io, ie);
                        const float local = fmaxf(0.0f, fmaxf(m, ic));
                        const float e = (j > 0) ? fmaxf(left_h - go, left_e - ge) : low;
                        const float h = active[c] ? fmaxf(local, e) : 0.0f;
                        if (write && active[c]) {
                            uint8_t code = (m > 0.0f) ? m_src : 0;
                            if (e > fmaxf(m, 0.0f)) code = 4;
                            if (ic > fmaxf(0.0f, fmaxf(m, e))) code = 5;
                            if ((left_e - ge) > (left_h - go)) code |= 0x08;
                            if (ie > io) code |= 0x10;
                            my_bt[tape_base + (int64_t)row * width + lane * V + c] = code;
                        }
                        if (!replay && (h > best_h || (h == best_h && h > 0.0f && (i < best_i || (i == best_i && j < best_j))))) {
                            best_h = h; best_i = i; best_j = j;
                        }
                        left_h = h; left_e = e;
                        prev4 = h4[c]; prev3 = h3[c]; prev2 = h2[c]; prev1 = h1[c];
                        h4[c] = h3[c]; h3[c] = h2[c]; h2[c] = h1[c]; h1[c] = h;
                        i3[c] = i2[c]; i2[c] = i1[c]; i1[c] = ic;
                    }
                    carry_h = left_h; carry_e = left_e;
                    if (next && (lane + 1) * V == width) {
                        float2 value = make_float2(left_h, left_e);
                        my_bnd[i] = value;
                        if (ckpt) dst[i] = value;
                    }
                }
                __syncwarp();
                j0 += width;
            }
            if (!replay) {
                #pragma unroll
                for (int d = 16; d > 0; d >>= 1) {
                    float oh = __shfl_down_sync(0xffffffffu, best_h, d);
                    int oi = __shfl_down_sync(0xffffffffu, best_i, d), oj = __shfl_down_sync(0xffffffffu, best_j, d);
                    if (oh > best_h || (oh == best_h && oh > 0.0f && (oi < best_i || (oi == best_i && oj < best_j)))) {
                        best_h = oh; best_i = oi; best_j = oj;
                    }
                }
                best_h = __shfl_sync(0xffffffffu, best_h, 0);
                ci = __shfl_sync(0xffffffffu, best_i, 0); cj = __shfl_sync(0xffffffffu, best_j, 0);
                q_start = q_end = ci; t_start = t_end = cj;
                if (best_h <= 0.0f) break;
            }
            if (write) {
                int done = 0;
                if (lane == 0) done = _walk_bt_block<QS_STEP, false>(my_bt, max_lq_stride, blk_j0, q_aa, t_aa, ci, cj, state, q_start, t_start, alen, n_id, n_mm, n_go, n_fs, s_chk, (WANT_HSP && out_hsp_counts && arena) ? &hsp_rec : nullptr);
                done = __shfl_sync(0xffffffffu, done, 0);
                if (done) break;
                ci = __shfl_sync(0xffffffffu, ci, 0); cj = __shfl_sync(0xffffffffu, cj, 0);
            }
            replay = true;
            blk_j0 = (cj / s_chk) * s_chk;
        }
        if (lane == 0) {
            int32_t* row = out_tb + (int64_t)p * 9;
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;
            if constexpr (WANT_HSP) { if (out_hsp_counts) {
                out_hsp_counts[p] = _gpu_finalize_hsp_ema(hsp_rec);
            } }
        }
        __syncwarp();
    }
}

template <bool USE_JNT, int QS_STEP, bool HAS_PROF, bool WANT_HSP = false>
__global__ void __launch_bounds__(1024) fsw3_traceback_cta_ckpt_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat, const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat, const uint8_t* __restrict__ t_3di_flat,
    const uint16_t* __restrict__ t_rvq_flat, const uint8_t* __restrict__ t_bias_flat,
    float2* __restrict__ ckpt_buf,  // (n_blocks, max_ckpts, max_lq_stride)
    uint8_t* __restrict__ bt_buf,   // (n_blocks, max_lq_stride, 1024)
    int32_t legacy_stride, int32_t max_ckpts, int32_t* __restrict__ cursor,
    float go, float ge, float fs, float stop_pen, const int8_t* __restrict__ q_3di_prof_flat,
    int32_t* __restrict__ out_tb, uint8_t* __restrict__ arena,
    const int64_t* __restrict__ starts, int32_t n_slots, int64_t arena_bytes,
    _CudaTokV2Ctx tok_ctx, float* __restrict__ out_hsp_counts = nullptr
) {
    __shared__ float sh_rvq[20 * 64], sh_b62[20 * 20], sh_m3di[20 * 20];
    __shared__ double sh_we[32], sh_wi[32];
    __shared__ float sh_wh[32], sh_wef[32], sh_bh[32];
    __shared__ int32_t sh_bi[32], sh_bj[32], sh_ctrl[4]; // [0]=p/done, [1]=ci, [2]=cj, [3]=0

    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    for (int i = tid; i < 1280; i += 1024) sh_rvq[i] = c_rvq_T[i];
    if (tid < 400) {
        sh_b62[tid] = c_b62_T[tid];
        if constexpr (USE_JNT && !HAS_PROF) sh_m3di[tid] = c_m3di[tid];
    }
    __syncthreads();

    const bool has_tbias = (t_bias_flat != nullptr);
    const float NEG_INF = -1e9f, lane_ge = (float)lane * ge, lp1_ge = (float)(lane + 1) * ge;

    if (starts && blockIdx.x >= P) return;
    const unsigned first_wave = starts ? gridDim.x : 0u;
    bool initial = starts != nullptr;
    while (true) {
        if (tid == 0) {
            sh_ctrl[0] = initial ? int(blockIdx.x) : int(min(unsigned(P), first_wave + unsigned(atomicAdd(cursor, 1))));
        }
        initial = false;
        __syncthreads();
        const int32_t p = sh_ctrl[0];
        if (p >= P) break;

        const int64_t qs = q_offsets[pair_q_idx[p]] + pair_q_off[p];
        const int32_t Lq = pair_q_len[p];
        const int64_t ts = t_offsets[pair_t_idx[p]];
        const int32_t Lt = (int32_t)(t_offsets[pair_t_idx[p] + 1] - ts);
        if (Lq < QS_STEP || Lt < 1) {
            if (tid < 9) out_tb[(int64_t)p * 9 + tid] = 0;
            __syncthreads(); continue;
        }

        const int32_t max_lq_stride = starts ? Lq : legacy_stride;
        const int64_t checks = starts ? (Lt - 1) / 1024 : max_ckpts;
        if (starts && !trace_slot_fits(starts, blockIdx.x, n_slots, int64_t(Lq) * (sizeof(float2) * checks + 1024), arena_bytes)) {
            if (tid == 0) out_tb[int64_t(p) * 9 + 4] = -1;
            __syncthreads();
            continue;
        }
        float2* my_ckpt = starts ? reinterpret_cast<float2*>(arena + starts[blockIdx.x]) :
            ckpt_buf + int64_t(blockIdx.x) * checks * max_lq_stride;
        uint8_t* my_bt = starts ? reinterpret_cast<uint8_t*>(my_ckpt + checks * max_lq_stride) :
            bt_buf + int64_t(blockIdx.x) * max_lq_stride * 1024;

        // Pass 1: 1024 cols/strip, store (H, E) checkpoint after every strip!
        float best_h = 0.0f; int32_t best_i = 0, best_j = 0;
        const int32_t n_strips = (Lt + 1023) >> 10;
        for (int32_t st = 0; st < n_strips; ++st) {
            const int32_t j0 = st << 10, j = j0 + tid;
            const bool active_j = (j < Lt);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0; float t_bi = 0.0f; int64_t tj_col = -1;
            if (active_j) {
                const int64_t tj = ts + j; tj_col = tj;
                ta = t_aa_flat[tj]; t3d = (int)t_3di_flat[tj];
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            float h1 = 0, h2 = 0, h3 = 0, h4 = 0, i1 = NEG_INF, i2 = NEG_INF, i3 = NEG_INF;
            float bh1 = 0, bh2 = 0, bh3 = 0, bh4 = 0;
            const bool has_prev = (st > 0), has_next = (st + 1 < n_strips);
            const float2* ck_in = has_prev ? (my_ckpt + (int64_t)(st - 1) * max_lq_stride) : nullptr;
            float2* ck_out = has_next ? (my_ckpt + (int64_t)st * max_lq_stride) : nullptr;

            for (int32_t i = 0; i < Lq; ++i) {
                float se, sj;
                _warp_sub_score<USE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qs + i], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qs + i,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, NEG_INF, se, sj, tj_col, &tok_ctx
                );
                float s_ij = USE_JNT ? sj : se;
                float in_h = 0.0f, in_e = NEG_INF;
                if (tid == 0 && has_prev) { float2 bp = ck_in[i]; in_h = bp.x; in_e = bp.y; }

                float prev_m = 0.0f, i_cur = NEG_INF;
                if constexpr (QS_STEP == 1) {
                    float h1_l = __shfl_up_sync(0xffffffffu, h1, 1); if (lane == 0) h1_l = bh1;
                    if (i >= 1) { prev_m = fmaxf(0.0f, h1_l); i_cur = fmaxf(h1 - go, i1 - ge); }
                } else {
                    float h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                    float h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                    float h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3) prev_m = fmaxf(prev_m, h3_l);
                    if (i >= 2) prev_m = fmaxf(prev_m, h2_l - fs);
                    if (i >= 4) prev_m = fmaxf(prev_m, h4_l - fs);
                    if (i >= 3) i_cur = fmaxf(h3 - go, i3 - ge);
                }
                float m_val = prev_m + s_ij;
                float M_loc = active_j ? fmaxf(0.0f, fmaxf(m_val, i_cur)) : 0.0f;
                float E0_loc = (wid == 0 && has_prev) ? fmaxf(in_h - go, in_e - ge) : NEG_INF;
                float E_loc = _warp_solve_E_f32(M_loc, E0_loc, lane, go, ge, lane_ge, lp1_ge);
                if (lane == 31) sh_we[wid] = fmax((double)fmaxf(M_loc, E_loc) - (double)go, (double)E_loc - (double)ge);
                __syncthreads();
                if (wid == 0) {
                    double w_ge = 32.0 * (double)ge;
                    double c = (lane == 0) ? -1e9 : sh_we[lane - 1];
                    double px = c + (double)lane * w_ge;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        double tx = __shfl_up_sync(0xffffffffu, px, d);
                        if (lane >= d) px = fmax(px, tx);
                    }
                    sh_wi[lane] = px - (double)lane * w_ge;
                }
                __syncthreads();
                float E_cur = (wid > 0) ? fmaxf(E_loc, (float)(sh_wi[wid] - (double)lane * (double)ge)) : E_loc;
                float h_cur = active_j ? fmaxf(M_loc, E_cur) : 0.0f;
                if (active_j && (h_cur > best_h || (h_cur == best_h && h_cur > 0.0f && (i < best_i || (i == best_i && j < best_j))))) {
                    best_h = h_cur; best_i = i; best_j = j;
                }
                if (lane == 31) sh_wh[wid] = h_cur;
                __syncthreads();
                float next_bh = (wid == 0) ? in_h : sh_wh[wid - 1];
                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = next_bh; }
                if (has_next && tid == 1023) ck_out[i] = make_float2(h_cur, E_cur);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float oh = __shfl_down_sync(0xffffffffu, best_h, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, best_i, d), oj = __shfl_down_sync(0xffffffffu, best_j, d);
            if (oh > best_h || (oh == best_h && oh > 0.0f && (oi < best_i || (oi == best_i && oj < best_j)))) {
                best_h = oh; best_i = oi; best_j = oj;
            }
        }
        if (lane == 0) { sh_bh[wid] = best_h; sh_bi[wid] = best_i; sh_bj[wid] = best_j; }
        __syncthreads();
        if (wid == 0) {
            float bh = sh_bh[lane]; int32_t bi = sh_bi[lane], bj = sh_bj[lane];
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                float oh = __shfl_down_sync(0xffffffffu, bh, d);
                int32_t oi = __shfl_down_sync(0xffffffffu, bi, d), oj = __shfl_down_sync(0xffffffffu, bj, d);
                if (oh > bh || (oh == bh && oh > 0.0f && (oi < bi || (oi == bi && oj < bj)))) { bh = oh; bi = oi; bj = oj; }
            }
            if (lane == 0) { sh_bh[0] = bh; sh_ctrl[1] = bi; sh_ctrl[2] = bj; sh_ctrl[0] = (bh <= 0.0f) ? 1 : 0; }
        }
        __syncthreads();
        if (sh_ctrl[0]) { if (tid < 9) out_tb[(int64_t)p * 9 + tid] = 0; __syncthreads(); continue; }

        int32_t ci = sh_ctrl[1], cj = sh_ctrl[2];
        int32_t q_end = ci, t_end = cj, q_start = ci, t_start = cj;
        int32_t alen = 0, n_id = 0, n_mm = 0, n_go = 0, n_fs = 0, state = 0;
        _GpuHspRec hsp_rec{};
        if constexpr (WANT_HSP) { if (out_hsp_counts && arena) {
            const int32_t step_cap = max_lq_stride;
            const int64_t w_bytes = (((int64_t)step_cap * 10) + 15LL) & ~15LL;
            uint8_t* w_base = arena + (int64_t)blockIdx.x * w_bytes;
            hsp_rec.dv = reinterpret_cast<float*>(w_base);
            hsp_rec.qa = w_base + (int64_t)step_cap * 8;
            hsp_rec.ta = hsp_rec.qa + step_cap;
            hsp_rec.t_3di = t_3di_flat + ts;
            hsp_rec.t_rvq = t_rvq_flat + ts;
            hsp_rec.sh_b62 = sh_b62;
            hsp_rec.sh_rvq = sh_rvq;
            hsp_rec.q_dm_i8 = (tok_ctx.q_dm_i8 && tok_ctx.q_dp_i8) ? (tok_ctx.q_dm_i8 + qs * 20) : nullptr;
            hsp_rec.q_dp_i8 = (tok_ctx.q_dm_i8 && tok_ctx.q_dp_i8) ? (tok_ctx.q_dp_i8 + qs * 20) : nullptr;
            hsp_rec.go = go; hsp_rec.ge = ge; hsp_rec.fs = fs; hsp_rec.stop_pen = stop_pen;
            hsp_rec.cap = step_cap; hsp_rec.count = 0;
        } }
        const uint8_t* q_aa = q_aa_flat + qs; const uint8_t* t_aa = t_aa_flat + ts;
        int32_t cur_st = cj >> 10;

        // Pass 2: replay only the 1024-col strips touched by the optimal alignment!
        while (!sh_ctrl[0]) {
            const int32_t blk_j0 = cur_st << 10, blk_je = min(Lt, cj + 1), n_rows = ci + 1;
            const int32_t j = blk_j0 + tid;
            const bool active_j = (j < blk_je);
            int ta = 21, t3d = 0, r0 = 0, r1 = 0, r2 = 0, r3 = 0; float t_bi = 0.0f; int64_t tj_col = -1;
            if (active_j) {
                const int64_t tj = ts + j; tj_col = tj;
                ta = t_aa_flat[tj]; t3d = (int)t_3di_flat[tj];
                uint16_t rc = t_rvq_flat[tj];
                r0 = rc & 15; r1 = (rc >> 4) & 15; r2 = (rc >> 8) & 15; r3 = (rc >> 12) & 15;
                if (has_tbias) t_bi = (float)t_bias_flat[tj] * 0.02f;
            }
            const bool ta_valid = (ta < 20), ta_stop = (ta == 20);
            float h1 = 0, h2 = 0, h3 = 0, h4 = 0, i1 = NEG_INF, i2 = NEG_INF, i3 = NEG_INF;
            float bh1 = 0, bh2 = 0, bh3 = 0, bh4 = 0;
            const bool has_prev = (cur_st > 0);
            const float2* ck_in = has_prev ? (my_ckpt + (int64_t)(cur_st - 1) * max_lq_stride) : nullptr;

            for (int32_t i = 0; i < n_rows; ++i) {
                float se, sj;
                _warp_sub_score<USE_JNT, HAS_PROF>(
                    lane, q_aa_flat[qs + i], active_j, ta_valid, ta_stop,
                    ta, t3d, r0, r1, r2, r3, t_bi, qs + i,
                    q_3di_flat, q_alpha_flat, q_bias_flat, q_3di_prof_flat,
                    sh_rvq, sh_b62, sh_m3di, has_tbias, stop_pen, NEG_INF, se, sj, tj_col, &tok_ctx
                );
                float s_ij = USE_JNT ? sj : se;
                float in_h = 0.0f, in_e = NEG_INF;
                if (tid == 0 && has_prev) { float2 bp = ck_in[i]; in_h = bp.x; in_e = bp.y; }
                float prev_m = 0.0f, i_cur = NEG_INF; uint8_t m_src = 1, i_ext = 0;
                if constexpr (QS_STEP == 1) {
                    float h1_l = __shfl_up_sync(0xffffffffu, h1, 1); if (lane == 0) h1_l = bh1;
                    if (i >= 1 && h1_l > prev_m) { prev_m = h1_l; m_src = 1; }
                    if (i >= 1) { float io = h1 - go, ie = i1 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                } else {
                    float h3_l = __shfl_up_sync(0xffffffffu, h3, 1);
                    float h2_l = __shfl_up_sync(0xffffffffu, h2, 1);
                    float h4_l = __shfl_up_sync(0xffffffffu, h4, 1);
                    if (lane == 0) { h3_l = bh3; h2_l = bh2; h4_l = bh4; }
                    if (i >= 3 && h3_l > prev_m) { prev_m = h3_l; m_src = 1; }
                    if (i >= 2 && (h2_l - fs) > prev_m) { prev_m = h2_l - fs; m_src = 2; }
                    if (i >= 4 && (h4_l - fs) > prev_m) { prev_m = h4_l - fs; m_src = 3; }
                    if (i >= 3) { float io = h3 - go, ie = i3 - ge; if (ie > io) { i_cur = ie; i_ext = 0x10; } else i_cur = io; }
                }
                float m_val = prev_m + s_ij;
                float M_loc = active_j ? fmaxf(0.0f, fmaxf(m_val, i_cur)) : 0.0f;
                float E0_loc = (wid == 0 && has_prev) ? fmaxf(in_h - go, in_e - ge) : NEG_INF;
                float E_loc = _warp_solve_E_f32(M_loc, E0_loc, lane, go, ge, lane_ge, lp1_ge);
                if (lane == 31) sh_we[wid] = fmax((double)fmaxf(M_loc, E_loc) - (double)go, (double)E_loc - (double)ge);
                __syncthreads();
                if (wid == 0) {
                    double w_ge = 32.0 * (double)ge;
                    double c = (lane == 0) ? -1e9 : sh_we[lane - 1];
                    double px = c + (double)lane * w_ge;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        double tx = __shfl_up_sync(0xffffffffu, px, d);
                        if (lane >= d) px = fmax(px, tx);
                    }
                    sh_wi[lane] = px - (double)lane * w_ge;
                }
                __syncthreads();
                float E_cur = (wid > 0) ? fmaxf(E_loc, (float)(sh_wi[wid] - (double)lane * (double)ge)) : E_loc;
                float h_cur = 0.0f; uint8_t code = 0;
                if (active_j) {
                    if (m_val > h_cur) { h_cur = m_val; code = m_src; }
                    if (E_cur > h_cur) { h_cur = E_cur; code = 4; }
                    if (i_cur > h_cur) { h_cur = i_cur; code = 5; }
                }
                if (lane == 31) { sh_wh[wid] = h_cur; sh_wef[wid] = E_cur; }
                __syncthreads();
                float H_l = __shfl_up_sync(0xffffffffu, h_cur, 1);
                float E_l = __shfl_up_sync(0xffffffffu, E_cur, 1);
                if (lane == 0) { H_l = (wid == 0) ? in_h : sh_wh[wid - 1]; E_l = (wid == 0) ? in_e : sh_wef[wid - 1]; }
                if (active_j) my_bt[(int64_t)i * 1024 + tid] = code | (((E_l - ge) > (H_l - go)) ? 0x08 : 0x00) | i_ext;
                h4 = h3; h3 = h2; h2 = h1; h1 = h_cur;
                i3 = i2; i2 = i1; i1 = i_cur;
                if (lane == 0) { bh4 = bh3; bh3 = bh2; bh2 = bh1; bh1 = H_l; }
            }
            __syncthreads();
            if (tid == 0) {
                sh_ctrl[0] = _walk_bt_block<QS_STEP, true>(my_bt, max_lq_stride, blk_j0, q_aa, t_aa, ci, cj, state, q_start, t_start, alen, n_id, n_mm, n_go, n_fs, 0, (WANT_HSP && out_hsp_counts && arena) ? &hsp_rec : nullptr);
                sh_ctrl[1] = ci; sh_ctrl[2] = cj;
            }
            __syncthreads();
            ci = sh_ctrl[1]; cj = sh_ctrl[2]; --cur_st;
        }
        if (tid == 0) {
            int32_t* row = out_tb + (int64_t)p * 9;
            row[0] = q_start; row[1] = q_end; row[2] = t_start; row[3] = t_end;
            row[4] = alen; row[5] = n_id; row[6] = n_mm; row[7] = n_go; row[8] = n_fs;
            if constexpr (WANT_HSP) { if (out_hsp_counts) {
                out_hsp_counts[p] = _gpu_finalize_hsp_ema(hsp_rec);
            } }
        }
        __syncthreads();
    }
}

// =============================================================================
// 3. MULTI-CTA L2-RESIDENT PACKED-TARGET DUAL-ALPHABET PREFILTER (EXACT PARITY)
// =============================================================================
struct SeedTask { int64_t ls; int32_t pos; uint16_t len; uint8_t tbl; uint8_t rank; };
struct TblPtrs {
    const int64_t* ind[6];
    const uint32_t* pt[6];
    const uint32_t* pp[6];
    const int32_t* l1[6];
    const int32_t* l2[6];
    int32_t m1[6];
    int32_t m2[6];
    const uint4* pages;
    int page_bits;
    bool ranked;
};

__device__ __forceinline__ void _gpu_ext_flank_syms(
    int tbl, int32_t pos, int32_t len, int32_t step,
    const uint8_t* __restrict__ aa, const uint8_t* __restrict__ s3d,
    const uint8_t* __restrict__ aa2m11,
    int32_t w_m11, int32_t w_3di, int32_t& e1, int32_t& e2
) {
    const int32_t p2 = pos - step;
    if (tbl < 4) {
        const int8_t OFF[4][8] = {{0,1,2,3,4,5,6,7},{0,1,3,4,5,6,7,8},{0,1,2,4,5,6,7,8},{0,1,3,5,6,7,8,9}};
        const int32_t p1 = pos + ((int32_t)OFF[tbl][w_m11 - 1] + 1) * step;
        e1 = (p1 < len && aa[p1] < 20) ? (int32_t)aa2m11[aa[p1]] : 11;
        e2 = (p2 >= 0 && aa[p2] < 20) ? (int32_t)aa2m11[aa[p2]] : 11;
    } else {
        const int8_t OFF3[2][6] = {{0,1,2,3,4,5},{0,1,3,4,5,6}};
        const int32_t p1 = pos + ((int32_t)OFF3[tbl - 4][w_3di - 1] + 1) * step;
        uint8_t s1 = (p1 < len && aa[p1] < 20) ? (uint8_t)(s3d[p1] & 0x1Fu) : 20u;
        uint8_t s2 = (p2 >= 0 && aa[p2] < 20) ? (uint8_t)(s3d[p2] & 0x1Fu) : 20u;
        e1 = (s1 < 20u) ? (int32_t)s1 : 20;
        e2 = (s2 < 20u) ? (int32_t)s2 : 20;
    }
}

__device__ __forceinline__ int32_t _gpu_resolve_ext_key(
    int32_t k0, int32_t e1, int32_t e2, int32_t n_base, int32_t alpha,
    const int32_t* __restrict__ l1_id, int32_t m1,
    const int32_t* __restrict__ l2_id, int32_t m2
) {
    if (k0 < 0 || l1_id == nullptr || m1 <= 0) return k0;
    const int32_t id1 = l1_id[k0];
    if (id1 < 0) return k0;
    const int32_t u = id1 * alpha + e1;
    if (l2_id != nullptr && m2 > 0) {
        const int32_t id2 = l2_id[u];
        if (id2 >= 0) return n_base + m1 * alpha + id2 * alpha + e2;
    }
    return n_base + u;
}

__device__ __forceinline__ uint32_t _f2u_pos(float f) { return (f <= 0.0f) ? 0u : __float_as_uint(f); }
__device__ __forceinline__ int _score_bucket_log256(float sc) {
    int b = (int)(log2f(1.0f + fmaxf(0.0f, sc)) * 20.0f);
    return (b < 0) ? 0 : ((b > 255) ? 255 : b);
}
__device__ __forceinline__ uint32_t _gpu_hash_seed_u64(uint64_t x, uint32_t n_keys) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x = x ^ (x >> 31);
    return ((n_keys & (n_keys - 1u)) == 0u) ? (uint32_t)(x & (uint64_t)(n_keys - 1u)) : (uint32_t)(x % (uint64_t)n_keys);
}
__device__ __forceinline__ int32_t _compute_seed_key(
    int tbl, int32_t pos, int32_t q_len, int32_t q_step,
    const uint8_t* __restrict__ q_aa, const uint8_t* __restrict__ q_3d,
    const uint8_t* __restrict__ sh_m11,
    int32_t w_m11, int32_t n_m11_keys, int32_t w_3di, int32_t n_3di_keys
) {
    if (tbl < 4) {
        const int8_t OFF[4][8] = {{0,1,2,3,4,5,6,7},{0,1,3,4,5,6,7,8},{0,1,2,4,5,6,7,8},{0,1,3,5,6,7,8,9}};
        if (pos + (int32_t)OFF[tbl][w_m11 - 1] * q_step >= q_len) return -1;
        uint64_t key = 0;
        for (int32_t c = 0; c < w_m11; ++c) {
            uint8_t a = q_aa[pos + (int32_t)OFF[tbl][c] * q_step];
            if (a >= 20) return -1;
            key = key * 11ULL + (uint64_t)sh_m11[a];
        }
        if (w_m11 == 6 && n_m11_keys == 1771561) return (int32_t)key;
        return (int32_t)_gpu_hash_seed_u64(key ^ ((uint64_t)tbl * 0x517cc1b727220a95ULL), (uint32_t)n_m11_keys);
    } else {
        const int8_t OFF3[2][6] = {{0,1,2,3,4,5},{0,1,3,4,5,6}};
        int t3 = tbl - 4;
        if (pos + (int32_t)OFF3[t3][w_3di - 1] * q_step >= q_len) return -1;
        uint64_t key = 0;
        for (int32_t c = 0; c < w_3di; ++c) {
            int32_t p = pos + (int32_t)OFF3[t3][c] * q_step;
            uint8_t s3_v = q_3d[p] & 0x1F;
            if (q_aa[p] >= 20 || s3_v >= 20) return -1;
            key = key * 20ULL + (uint64_t)s3_v;
        }
        if (w_3di == 5 && n_3di_keys == 3200000) return (int32_t)key;
        return (int32_t)_gpu_hash_seed_u64(key ^ ((uint64_t)tbl * 0x9e3779b97f4a7c15ULL), (uint32_t)n_3di_keys);
    }
}


// Compute the same per-key multiset as build_block_seed_csr_cpp, without materializing
// or copying six posting tables on the host. _compute_seed_key masks (s3d[p] & 0x1F)
// so high-3-bit target confidence (t_3di >> 5) never alters seed hashes.
__global__ void mark_query_words(
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* qs, const uint8_t* translate,
    int table, int wm, int nm, int w3, int n3, int step,
    const uint8_t* excluded, uint32_t* image,
    const int32_t* l1_id = nullptr, int32_t m1 = 0,
    const int32_t* l2_id = nullptr, int32_t m2 = 0
) {
    const int i = blockIdx.x;
    const int64_t start = qo[wq[i]] + wo[i];
    const int length = wl[i], n_base = table < 4 ? nm : n3;
    const int alpha = table < 4 ? 12 : 21;
    const int width = n_base + (m1 > 0 ? m1 * alpha : 0) + (m2 > 0 ? m2 * alpha : 0);
    for (int64_t p = threadIdx.x; p < length; p += blockDim.x) {
        int k = _compute_seed_key(table, int(p), length, step, qa + start, qs + start,
                                  translate, wm, nm, w3, n3);
        if (k >= 0 && l1_id != nullptr && m1 > 0 && l1_id[k] >= 0) {
            int32_t e1, e2;
            _gpu_ext_flank_syms(table, int(p), length, step, qa + start, qs + start, translate, wm, w3, e1, e2);
            k = _gpu_resolve_ext_key(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2);
        }
        if (unsigned(k) < unsigned(width) && !excluded[k]) {
            const uint32_t word = uint32_t(k) >> 5;
            const uint32_t bit = uint32_t(1) << (k & 31);
            const uint32_t prior = atomicOr(image+word, bit);
            if (!(prior & bit)) {
                const uint32_t words = (uint32_t(width)+31u) >> 5;
                atomicAdd(image+words+1+word, 1u);
            }
        }
    }
}

__device__ __forceinline__ int32_t _encode_3di_arr_key(
    int tbl, const uint8_t* st, int32_t w_3di, int32_t n_3di_keys
) {
    uint64_t key = 0;
    for (int32_t c = 0; c < w_3di; ++c) key = key * 20ULL + (uint64_t)st[c];
    if (w_3di == 5 && n_3di_keys == 3200000) return (int32_t)key;
    return (int32_t)_gpu_hash_seed_u64(key ^ ((uint64_t)tbl * 0x9e3779b97f4a7c15ULL), (uint32_t)n_3di_keys);
}

template <typename EmitFn>
__device__ __forceinline__ void _for_each_3di_nb_key(
    int tbl, int32_t pos, int32_t key0, int64_t qs, int32_t q_step,
    int32_t w_3di, int32_t n_3di,
    const int8_t* __restrict__ qprof_f, const float* __restrict__ qbi_f,
    int32_t max_nb_drop, float min_nb_info, EmitFn&& emit_fn
) {
    if (tbl < 4 || key0 < 0 || qprof_f == nullptr || max_nb_drop <= 0 || w_3di > 6) return;
    const int8_t OFF3[2][6] = {{0,1,2,3,4,5},{0,1,3,4,5,6}};
    const int t3 = tbl - 4;
    uint8_t b0[6], b1[6], b2[6];
    int16_t d1[6], d2[6];
    float modal_info = 0.0f;
    for (int c = 0; c < w_3di; ++c) {
        const int32_t p_c = pos + (int32_t)OFF3[t3][c] * q_step;
        const int8_t* pr = qprof_f + (qs + p_c) * 20;
        int s_top0 = -999, s_top1 = -999, s_top2 = -999;
        uint8_t a_top0 = 0, a_top1 = 0, a_top2 = 0;
        for (uint8_t a = 0; a < 20; ++a) {
            int sv = (int)__ldg(&pr[a]);
            if (sv > s_top0) { s_top2 = s_top1; a_top2 = a_top1; s_top1 = s_top0; a_top1 = a_top0; s_top0 = sv; a_top0 = a; }
            else if (sv > s_top1) { s_top2 = s_top1; a_top2 = a_top1; s_top1 = sv; a_top1 = a; }
            else if (sv > s_top2) { s_top2 = sv; a_top2 = a; }
        }
        b0[c] = a_top0; b1[c] = a_top1; b2[c] = a_top2;
        d1[c] = (int16_t)(s_top0 - s_top1);
        d2[c] = (int16_t)(s_top0 - s_top2);
        float bi_c = (qbi_f != nullptr) ? qbi_f[qs + p_c] : 0.0f;
        modal_info += float(s_top0) * 0.0625f - bi_c;
    }
    int32_t key_mod = _encode_3di_arr_key(tbl, b0, w_3di, n_3di);
    if (key_mod != key0 && modal_info >= min_nb_info) emit_fn(key_mod);

    constexpr int K_NB_CAP = 15;
    int32_t best_k[K_NB_CAP];
    int16_t best_d[K_NB_CAP];
    int n_nb = 0;
    const int max_eff_drop = min((int)max_nb_drop, (int)floorf((modal_info - min_nb_info) * 16.0f));
    if (max_eff_drop < 0) return;
    auto try_push_nb = [&](int32_t cand_k, int16_t drop) {
        if (cand_k == key0 || cand_k == key_mod || drop > max_eff_drop) return;
        if (n_nb < K_NB_CAP) {
            best_k[n_nb] = cand_k; best_d[n_nb] = drop; ++n_nb;
        } else {
            int worst_i = 0;
            for (int u = 1; u < K_NB_CAP; ++u) if (best_d[u] > best_d[worst_i]) worst_i = u;
            if (drop < best_d[worst_i]) { best_k[worst_i] = cand_k; best_d[worst_i] = drop; }
        }
    };
    uint8_t cur_s[6];
    for (int c = 0; c < w_3di; ++c) cur_s[c] = b0[c];
    for (int c1 = 0; c1 < w_3di; ++c1) {
        for (int r1 = 1; r1 <= 2; ++r1) {
            int16_t dr1 = (r1 == 1) ? d1[c1] : d2[c1];
            if (dr1 > max_eff_drop) continue;
            cur_s[c1] = (r1 == 1) ? b1[c1] : b2[c1];
            try_push_nb(_encode_3di_arr_key(tbl, cur_s, w_3di, n_3di), dr1);
            for (int c2 = c1 + 1; c2 < w_3di; ++c2) {
                for (int r2 = 1; r2 <= 2; ++r2) {
                    int16_t dr12 = dr1 + ((r2 == 1) ? d1[c2] : d2[c2]);
                    if (dr12 > max_eff_drop) continue;
                    cur_s[c2] = (r2 == 1) ? b1[c2] : b2[c2];
                    try_push_nb(_encode_3di_arr_key(tbl, cur_s, w_3di, n_3di), dr12);
                }
                cur_s[c2] = b0[c2];
            }
        }
        cur_s[c1] = b0[c1];
    }
    for (int u = 0; u < n_nb; ++u) emit_fn(best_k[u]);
}

__global__ void mark_query_words_prof(
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* qs_f, const uint8_t* translate,
    int table, int wm, int nm, int w3, int n3, int step,
    const uint8_t* excluded, uint32_t* image,
    const int8_t* __restrict__ qprof_f, const float* __restrict__ qbi_f,
    int32_t max_nb_drop, float min_nb_info, int32_t nb_only,
    const int32_t* l1_id = nullptr, int32_t m1 = 0,
    const int32_t* l2_id = nullptr, int32_t m2 = 0
) {
    if (nb_only && table < 4) return;
    const int i = blockIdx.x;
    const int64_t start = qo[wq[i]] + wo[i];
    const int length = wl[i], n_base = table < 4 ? nm : n3;
    const int alpha = table < 4 ? 12 : 21;
    const int width = n_base + (m1 > 0 ? m1 * alpha : 0) + (m2 > 0 ? m2 * alpha : 0);
    const uint32_t words = (uint32_t(width) + 31u) >> 5;
    for (int64_t p = threadIdx.x; p < length; p += blockDim.x) {
        auto mark_one = [&](int k) {
            if (k >= 0 && l1_id != nullptr && m1 > 0 && l1_id[k] >= 0) {
                int32_t e1, e2;
                _gpu_ext_flank_syms(table, int(p), length, step, qa + start, qs_f + start, translate, wm, w3, e1, e2);
                k = _gpu_resolve_ext_key(k, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2);
            }
            if (unsigned(k) < unsigned(width) && !excluded[k]) {
                const uint32_t word = uint32_t(k) >> 5;
                const uint32_t bit = uint32_t(1) << (k & 31);
                const uint32_t prior = atomicOr(image + word, bit);
                if (!(prior & bit)) atomicAdd(image + words + 1 + word, 1u);
            }
        };
        int key0 = _compute_seed_key(table, int(p), length, step, qa + start, qs_f + start,
                                     translate, wm, nm, w3, n3);
        if (!nb_only) mark_one(key0);
        if (table >= 4 && max_nb_drop > 0 && qprof_f != nullptr) {
            _for_each_3di_nb_key(table, int32_t(p), key0, start, step, w3, n3,
                                 qprof_f, qbi_f, max_nb_drop, min_nb_info, mark_one);
        }
    }
}

extern "C" int parallax_cuda_mark_query_ranks_ext(
    int windows, const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* qs, const uint8_t* translate,
    int table, int wm, int nm, int w3, int n3, int step,
    const uint8_t* excluded, uint32_t* image, cudaStream_t stream,
    const int32_t* l1_id, int32_t m1, const int32_t* l2_id, int32_t m2
) {
    if (!windows) return 0;
    if (windows < 0 || unsigned(table) >= 6 || !image || !excluded || (step != 1 && step != 3))
        return int(cudaErrorInvalidValue);
    mark_query_words<<<windows, 128, 0, stream>>>(
        wq, wo, wl, qo, qa, qs, translate, table, wm, nm, w3, n3, step, excluded, image, l1_id, m1, l2_id, m2);
    return int(cudaGetLastError());
}

extern "C" int parallax_cuda_mark_query_ranks(
    int windows, const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* qs, const uint8_t* translate,
    int table, int wm, int nm, int w3, int n3, int step,
    const uint8_t* excluded, uint32_t* image, cudaStream_t stream
) {
    return parallax_cuda_mark_query_ranks_ext(
        windows, wq, wo, wl, qo, qa, qs, translate, table, wm, nm, w3, n3, step, excluded, image, stream,
        nullptr, 0, nullptr, 0);
}

extern "C" int parallax_cuda_mark_query_ranks_prof_ext(
    int windows, const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* qs, const uint8_t* translate,
    int table, int wm, int nm, int w3, int n3, int step,
    const uint8_t* excluded, uint32_t* image, cudaStream_t stream,
    const int8_t* qprof, const float* qbi, int32_t max_nb_drop, float min_nb_info, int32_t nb_only,
    const int32_t* l1_id, int32_t m1, const int32_t* l2_id, int32_t m2
) {
    if (!windows) return 0;
    if (windows < 0 || unsigned(table) >= 6 || !image || !excluded || (step != 1 && step != 3))
        return int(cudaErrorInvalidValue);
    mark_query_words_prof<<<windows, 128, 0, stream>>>(
        wq, wo, wl, qo, qa, qs, translate, table, wm, nm, w3, n3, step, excluded, image,
        qprof, qbi, max_nb_drop, min_nb_info, nb_only, l1_id, m1, l2_id, m2);
    return int(cudaGetLastError());
}

extern "C" int parallax_cuda_mark_query_ranks_prof(
    int windows, const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* qs, const uint8_t* translate,
    int table, int wm, int nm, int w3, int n3, int step,
    const uint8_t* excluded, uint32_t* image, cudaStream_t stream,
    const int8_t* qprof, const float* qbi, int32_t max_nb_drop, float min_nb_info, int32_t nb_only
) {
    return parallax_cuda_mark_query_ranks_prof_ext(
        windows, wq, wo, wl, qo, qa, qs, translate, table, wm, nm, w3, n3, step, excluded, image, stream,
        qprof, qbi, max_nb_drop, min_nb_info, nb_only, nullptr, 0, nullptr, 0);
}

__device__ __forceinline__ int32_t visible_rank(const uint32_t* image, int width, int key) {
    const uint32_t i = uint32_t(key) >> 5, bit = uint32_t(1) << (key & 31);
    const uint32_t m = image[i];
    if (!(m & bit)) return -1;
    return int32_t(image[((uint32_t(width)+31u)>>5)+i] + __popc(m & (bit-1u)));
}

__device__ __forceinline__ uint64_t _gpu_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ bool _gpu_keep_over_df(uint64_t seq_h, int32_t pos, int32_t key, uint32_t thr_u32) {
    if (thr_u32 == 0xFFFFFFFFu) return true;
    if (thr_u32 == 0u) return false;
    uint64_t h = _gpu_splitmix64(
        seq_h ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t)(uint32_t)key * 0xBF58476D1CE4E5B9ULL)
    );
    return (uint32_t)(h >> 32) < thr_u32;
}

__global__ void target_digest64_kernel(
    int32_t n_targets, const int64_t* __restrict__ offsets,
    const uint8_t* __restrict__ aa, const uint8_t* __restrict__ s3d,
    uint64_t* __restrict__ digests
) {
    int32_t ti = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (ti >= n_targets) return;
    int64_t ts = offsets[ti];
    int32_t len = (int32_t)(offsets[ti + 1] - ts);
    uint64_t h = 0xCBF29CE484222325ULL ^ (uint64_t)(uint32_t)len;
    const uint8_t* a = aa + ts;
    const uint8_t* s = s3d + ts;
    for (int32_t p = 0; p < len; ++p) {
        uint64_t b = (uint64_t)a[p] | ((uint64_t)(s[p] & 0x1Fu) << 8);
        h ^= b;
        h *= 0x100000001B3ULL;
    }
    digests[ti] = _gpu_splitmix64(h);
}

__global__ void inv_df_thr_kernel(
    int32_t n_keys, const uint32_t* __restrict__ local_cnt,
    const int64_t* __restrict__ global_df, int64_t max_df,
    uint32_t* __restrict__ thr_out, int32_t* __restrict__ any_over_out
) {
    int32_t k = (int32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (k >= n_keys) return;
    int64_t c = (local_cnt != nullptr) ? (int64_t)local_cnt[k] : 0;
    int64_t ce = (global_df != nullptr && global_df[k] > c) ? global_df[k] : c;
    if (max_df <= 0 || ce <= max_df) {
        thr_out[k] = 0xFFFFFFFFu;
    } else {
        uint64_t r = ((uint64_t)max_df << 32) / (uint64_t)ce;
        thr_out[k] = (r >= 0xFFFFFFFFULL) ? 0xFFFFFFFFu : ((r == 0ULL) ? 1u : (uint32_t)r);
        if (any_over_out != nullptr) atomicOr(any_over_out, 1);
    }
}

extern "C" int parallax_cuda_target_digest64(
    int32_t n_targets, const int64_t* offsets, const uint8_t* aa, const uint8_t* s3d,
    uint64_t* digests, cudaStream_t stream
) {
    if (n_targets <= 0) return 0;
    target_digest64_kernel<<<(n_targets + 255) / 256, 256, 0, stream>>>(n_targets, offsets, aa, s3d, digests);
    return (int)cudaGetLastError();
}

extern "C" int parallax_cuda_inv_df_thr(
    int32_t n_keys, const uint32_t* local_cnt, const int64_t* global_df, int64_t max_df,
    uint32_t* thr_out, int32_t* any_over_out, cudaStream_t stream
) {
    if (n_keys <= 0) return 0;
    inv_df_thr_kernel<<<(n_keys + 255) / 256, 256, 0, stream>>>(n_keys, local_cnt, global_df, max_df, thr_out, any_over_out);
    return (int)cudaGetLastError();
}

__global__ void count_ext_seed_level_kernel(
    const int64_t* __restrict__ offsets, const uint8_t* __restrict__ aa,
    const uint8_t* __restrict__ s3d, const uint8_t* __restrict__ aa2m11,
    int32_t tbl, int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t stride,
    const int32_t* __restrict__ l1_id, int32_t m1,
    const int32_t* __restrict__ l2_id, int32_t m2, int32_t level,
    uint32_t* __restrict__ counts_out
) {
    const int32_t ti = blockIdx.x;
    const int64_t start = offsets[ti];
    const int32_t len = (int32_t)(offsets[ti + 1] - start);
    const int32_t n_base = (tbl < 4) ? n_m11 : n_3di;
    const int32_t alpha = (tbl < 4) ? 12 : 21;
    (void)m1; (void)m2;
    for (int64_t pos = (int64_t)threadIdx.x * stride; pos < len; pos += (int64_t)blockDim.x * stride) {
        int32_t k0 = _compute_seed_key(tbl, (int32_t)pos, len, 1, aa + start, s3d + start,
                                       aa2m11, w_m11, n_m11, w_3di, n_3di);
        if ((uint32_t)k0 >= (uint32_t)n_base) continue;
        int32_t id1 = l1_id[k0];
        if (id1 < 0) continue;
        int32_t e1, e2;
        _gpu_ext_flank_syms(tbl, (int32_t)pos, len, 1, aa + start, s3d + start, aa2m11, w_m11, w_3di, e1, e2);
        int32_t u = id1 * alpha + e1;
        if (level == 1) {
            atomicAdd(counts_out + u, 1u);
        } else if (l2_id != nullptr) {
            int32_t id2 = l2_id[u];
            if (id2 >= 0) atomicAdd(counts_out + id2 * alpha + e2, 1u);
        }
    }
}

extern "C" int parallax_cuda_count_ext_seed_level(
    int32_t n_targets, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* s3d, const uint8_t* aa2m11,
    int32_t table, int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t stride,
    const int32_t* l1_id, int32_t m1, const int32_t* l2_id, int32_t m2, int32_t level,
    uint32_t* counts_out, cudaStream_t stream
) {
    if (n_targets <= 0 || m1 <= 0 || !l1_id || !counts_out) return 0;
    if (stride <= 0 || (unsigned)table >= 6u) return (int)cudaErrorInvalidValue;
    count_ext_seed_level_kernel<<<n_targets, 128, 0, stream>>>(
        offsets, aa, s3d, aa2m11, table, w_m11, n_m11, w_3di, n_3di, stride,
        l1_id, m1, l2_id, m2, level, counts_out);
    return (int)cudaGetLastError();
}

template <int TABLE, bool FILL>
__global__ void build_seed_table_kernel(
    const int64_t* __restrict__ offsets, const uint8_t* __restrict__ aa,
    const uint8_t* __restrict__ s3d, const uint8_t* __restrict__ aa2m11,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t stride,
    uint32_t* __restrict__ cursor, const int64_t* __restrict__ ind,
    uint32_t* __restrict__ pt, uint4* __restrict__ pages, int page_bits,
    const uint32_t* __restrict__ image,
    const uint64_t* __restrict__ seq_hash, const uint32_t* __restrict__ key_thr,
    const int32_t* __restrict__ l1_id, int32_t m1,
    const int32_t* __restrict__ l2_id, int32_t m2
) {
    const int32_t ti = blockIdx.x;
    const int64_t start = offsets[ti];
    const int32_t len = (int32_t)(offsets[ti + 1] - start);
    const int32_t n_base = TABLE < 4 ? n_m11 : n_3di;
    const int32_t alpha = TABLE < 4 ? 12 : 21;
    const int32_t n_keys = n_base + (m1 > 0 ? m1 * alpha : 0) + (m2 > 0 ? m2 * alpha : 0);
    const uint32_t page0 = (uint32_t)ti + ((uint32_t)start >> page_bits);
    const uint64_t sh = (seq_hash != nullptr) ? seq_hash[ti] : 0ULL;
    if constexpr (TABLE == 0 && !FILL) {
        for (int64_t local = ((int64_t)threadIdx.x << page_bits); local < len;
             local += ((int64_t)blockDim.x << page_bits)) {
            pages[page0 + ((uint32_t)local >> page_bits)] =
                make_uint4(ti, (uint32_t)start, len, (uint32_t)local);
        }
    }
    for (int64_t pos = (int64_t)threadIdx.x * stride; pos < len; pos += (int64_t)blockDim.x * stride) {
        int32_t orig_key = _compute_seed_key(TABLE, (int32_t)pos, len, 1, aa + start, s3d + start,
                                               aa2m11, w_m11, n_m11, w_3di, n_3di);
        if ((uint32_t)orig_key >= (uint32_t)n_base) continue;
        if (l1_id != nullptr && m1 > 0 && l1_id[orig_key] >= 0) {
            int32_t e1, e2;
            _gpu_ext_flank_syms(TABLE, (int32_t)pos, len, 1, aa + start, s3d + start, aa2m11, w_m11, w_3di, e1, e2);
            orig_key = _gpu_resolve_ext_key(orig_key, e1, e2, n_base, alpha, l1_id, m1, l2_id, m2);
        }
        if ((uint32_t)orig_key >= (uint32_t)n_keys) continue;
        if (key_thr != nullptr) {
            uint32_t thr = key_thr[orig_key];
            if (thr != 0xFFFFFFFFu && !_gpu_keep_over_df(sh, (int32_t)pos, orig_key, thr)) continue;
        }
        int32_t key = orig_key;
        if (image) {
            key = visible_rank(image, n_keys, key);
            if (key < 0) continue;
        }
        if constexpr (FILL) {
            const int64_t first = ind[key];
            const int64_t end = ind[key + 1];
            if (end != first) {
                const int64_t i = first + atomicAdd(cursor + key, 1u);
                if (i < end) pt[i] = (page0 << page_bits) + (uint32_t)pos;
            }
        } else {
            atomicAdd(cursor + key, 1u);
        }
    }
}

extern "C" int parallax_cuda_build_seed_table_ext(
    int32_t n_targets, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* s3d, const uint8_t* aa2m11,
    int32_t table, int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t stride,
    uint32_t* cursor, const int64_t* ind, uint32_t* pt, uint4* pages, int32_t page_bits,
    const uint32_t* image, const uint64_t* seq_hash, const uint32_t* key_thr,
    const int32_t* l1_id, int32_t m1, const int32_t* l2_id, int32_t m2, cudaStream_t stream
) {
    if (n_targets == 0) return 0;
    if (stride <= 0 || n_targets < 0 || (ind && !pt) || !pages || page_bits < 0 || page_bits > 31) return (int)cudaErrorInvalidValue;
#define BUILD(T, FILL) build_seed_table_kernel<T, FILL><<<n_targets, 128, 0, stream>>>( \
    offsets, aa, s3d, aa2m11, w_m11, n_m11, w_3di, n_3di, stride, cursor, ind, pt, pages, page_bits, image, seq_hash, key_thr, l1_id, m1, l2_id, m2)
#define TABLE_CASE(T) case T: if (ind) { BUILD(T, true); } else { BUILD(T, false); } break
    switch (table) {
        TABLE_CASE(0); TABLE_CASE(1); TABLE_CASE(2); TABLE_CASE(3); TABLE_CASE(4); TABLE_CASE(5);
        default: return (int)cudaErrorInvalidValue;
    }
#undef TABLE_CASE
#undef BUILD
    return (int)cudaGetLastError();
}

extern "C" int parallax_cuda_build_seed_table_thinned(
    int32_t n_targets, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* s3d, const uint8_t* aa2m11,
    int32_t table, int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t stride,
    uint32_t* cursor, const int64_t* ind, uint32_t* pt, uint4* pages, int32_t page_bits,
    const uint32_t* image, const uint64_t* seq_hash, const uint32_t* key_thr, cudaStream_t stream
) {
    return parallax_cuda_build_seed_table_ext(
        n_targets, offsets, aa, s3d, aa2m11, table, w_m11, n_m11, w_3di, n_3di, stride,
        cursor, ind, pt, pages, page_bits, image, seq_hash, key_thr, nullptr, 0, nullptr, 0, stream);
}

extern "C" int parallax_cuda_build_seed_table_ranked(
    int32_t n_targets, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* s3d, const uint8_t* aa2m11,
    int32_t table, int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t stride,
    uint32_t* cursor, const int64_t* ind, uint32_t* pt, uint4* pages, int32_t page_bits, const uint32_t* image, cudaStream_t stream
) {
    return parallax_cuda_build_seed_table_thinned(
        n_targets, offsets, aa, s3d, aa2m11, table, w_m11, n_m11, w_3di, n_3di, stride,
        cursor, ind, pt, pages, page_bits, image, nullptr, nullptr, stream);
}

extern "C" int parallax_cuda_build_seed_table_paged(
    int32_t n_targets, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* s3d, const uint8_t* aa2m11,
    int32_t table, int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t stride,
    uint32_t* cursor, const int64_t* ind, uint32_t* pt, uint4* pages, int32_t page_bits, cudaStream_t stream
) {
    return parallax_cuda_build_seed_table_ranked(n_targets, offsets, aa, s3d, aa2m11,
        table, w_m11, n_m11, w_3di, n_3di, stride, cursor, ind, pt, pages, page_bits, nullptr, stream);
}

__global__ void pack_target_u32_kernel(
    int64_t N, const uint8_t* __restrict__ t_aa, const uint8_t* __restrict__ t_3di,
    const uint8_t* __restrict__ t_bias, uint32_t* __restrict__ out
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = (uint32_t)t_aa[i] | ((uint32_t)(t_3di[i] & 0x1F) << 8) | ((t_bias != nullptr ? (uint32_t)t_bias[i] : 0u) << 16);
    }
}


__global__ void pref_prep_tasks_kernel(
    int32_t w_base, int32_t s_win,
    const int32_t* __restrict__ wq, const int32_t* __restrict__ wo, const int32_t* __restrict__ wl,
    const int64_t* __restrict__ qo, const uint8_t* __restrict__ qa_f, const uint8_t* __restrict__ q3_f,
    const uint8_t* __restrict__ aa2m11, TblPtrs tp,
    int32_t max_df, int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_step,
    int32_t chunk_sz, int32_t max_tpw,
    SeedTask* __restrict__ tasks, int32_t* __restrict__ n_tasks, int32_t* __restrict__ cursors,
    int32_t* __restrict__ g_hist, int32_t* __restrict__ g_nfin, int32_t* __restrict__ d_overflow,
    const int8_t* __restrict__ qprof_f = nullptr, int32_t max_nb_drop = 0,
    const float* __restrict__ qbi_f = nullptr, float min_nb_info = 0.0f, int32_t nb_only = 0
) {
    int32_t sw = blockIdx.x;
    if (sw >= s_win) return;
    __shared__ uint8_t sh_m11[22];
    if (threadIdx.x < 22) sh_m11[threadIdx.x] = aa2m11[threadIdx.x];
    if (threadIdx.x == 0) { n_tasks[sw] = 0; cursors[sw * 2] = 0; cursors[sw * 2 + 1] = 0; g_nfin[sw] = 0; }
    g_hist[sw * 256 + threadIdx.x] = 0;
    __syncthreads();

    int32_t wi = w_base + sw;
    int64_t qs = qo[wq[wi]] + wo[wi];
    int32_t q_len = wl[wi];
    const uint8_t* qa = qa_f + qs; const uint8_t* q3 = q3_f + qs;
    SeedTask* mt = tasks + (int64_t)sw * max_tpw;

    for (int tbl = 0; tbl < 6; ++tbl) {
        if (tbl < 4 && !use_aa) continue;
        if (tbl >= 4 && !use_3di) continue;
        const int64_t* indp = tp.ind[tbl];
        const int32_t n_base_tbl = (tbl < 4) ? n_m11 : n_3di;
        const int32_t alpha_tbl = (tbl < 4) ? 12 : 21;
        const int32_t m1_tbl = tp.m1[tbl], m2_tbl = tp.m2[tbl];
        const int32_t n_keys_tbl = n_base_tbl + (m1_tbl > 0 ? m1_tbl * alpha_tbl : 0) + (m2_tbl > 0 ? m2_tbl * alpha_tbl : 0);
        if (nb_only && tbl < 4) continue;
        auto emit_one_key = [&](int32_t k_em, int32_t pos_em, uint8_t tbl_tag) {
            if ((uint32_t)k_em < (uint32_t)n_base_tbl) {
                if (tp.l1[tbl] != nullptr && m1_tbl > 0 && tp.l1[tbl][k_em] >= 0) {
                    int32_t e1, e2;
                    _gpu_ext_flank_syms(tbl, pos_em, q_len, q_step, qa, q3, sh_m11, w_m11, w_3di, e1, e2);
                    k_em = _gpu_resolve_ext_key(k_em, e1, e2, n_base_tbl, alpha_tbl, tp.l1[tbl], m1_tbl, tp.l2[tbl], m2_tbl);
                }
                if ((uint32_t)k_em >= (uint32_t)n_keys_tbl) return;
                if (tp.ranked) {
                    k_em = visible_rank(tp.pp[tbl], n_keys_tbl, k_em);
                    if (k_em < 0) return;
                }
                int64_t ls = indp[k_em], le = indp[k_em + 1], df = le - ls;
                if (df > 0) {
                    int32_t nc = (int32_t)((df + chunk_sz - 1) / chunk_sz);
                    int32_t base = atomicAdd(&n_tasks[sw], nc);
                    if (base + nc > max_tpw) {
                        atomicMax(d_overflow, base + nc);
                    } else {
                        for (int32_t c = 0; c < nc; ++c) {
                            int32_t off = c * chunk_sz;
                            const int len = (int)min((int64_t)chunk_sz, df - off);
                            const uint8_t bin = uint8_t(((off + len / 2) * 256ULL) / df);
                            mt[base + c] = {ls + off, pos_em, uint16_t(len), tbl_tag, bin};
                        }
                    }
                }
            }
        };
        for (int32_t pos = threadIdx.x; pos < q_len; pos += 256) {
            int32_t key0 = _compute_seed_key(tbl, pos, q_len, q_step, qa, q3, sh_m11, w_m11, n_m11, w_3di, n_3di);
            if (!nb_only) emit_one_key(key0, pos, uint8_t(tbl));
            if (tbl >= 4 && key0 >= 0 && qprof_f != nullptr && max_nb_drop > 0 && w_3di <= 6) {
                _for_each_3di_nb_key(tbl, pos, key0, qs, q_step, w_3di, n_3di,
                                     qprof_f, qbi_f, max_nb_drop, min_nb_info,
                                     [&](int32_t k_nb) { emit_one_key(k_nb, pos, uint8_t(tbl | 0x80)); });
            }
        }
    }
    __syncthreads();
    // A posting list is approximately in target order. Group tasks by the
    // high byte of their fractional position (not the list's length) to
    // visit nearby target pages together. This is only a permutation: both
    // passes consume every task, agree on replay offsets, and reduce with
    // the same integer max. Use only the unoccupied end of this window's
    // allocation; if a second copy won't fit, keep the original order.
    const int nt = n_tasks[sw];
    if (nt > 0 && nt <= max_tpw/2) {
        __shared__ int bins[256];
        bins[threadIdx.x]=0;
        __syncthreads();
        for (int k=threadIdx.x; k<nt; k+=blockDim.x) atomicAdd(bins+mt[k].rank,1);
        __syncthreads();
        if (!threadIdx.x) {
            int n=0;
            #pragma unroll 8
            for (int q=0;q<256;++q){ int z=bins[q]; bins[q]=n; n+=z; }
        }
        __syncthreads();
        for (int k=threadIdx.x; k<nt; k+=blockDim.x) {
            const SeedTask task=mt[k];
            mt[max_tpw-nt+atomicAdd(bins+task.rank,1)] = task;
        }
    }
}


// Pack query weights next to 21-wide table offsets, including the
// invalid-symbol sentinel. Vector loads are aligned only in the interior;
// packet scores are accumulated in the original order until the first drop.
// Seven records (5 amino-acid bits, 5 state bits, 8 bias bits each)
// fit in a naturally aligned vector. Keep the low 16 bits in consecutive
// halfwords and the two remaining bits in the eighth halfword. Values
// outside the 20-letter alphabets compare exactly as sentinel 20. This
// transient representation never reaches the on-disk index.
constexpr int PACK = 7;
struct alignas(16) Packet {
    unsigned words[4];
    __device__ __forceinline__ unsigned symbol(int k) const {
        const unsigned lo = (words[k / 2] >> (16 * (k & 1))) & 65535u;
        return lo | (((words[3] >> (16 + 2 * k)) & 3u) << 16);
    }
};
static_assert(sizeof(Packet) == sizeof(uint4));

__global__ void pack_target_packet_kernel(int64_t n, const uint8_t* aa, const uint8_t* state,
                                          const uint8_t* bias, Packet* packets) {
    int64_t row = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row * PACK >= n) return;
    Packet packet = {};
    #pragma unroll
    for (int k = 0; k < PACK; ++k) {
        const int64_t i = row * PACK + k;
        if (i < n) {
            const unsigned b = bias ? bias[i] : 0;
            const unsigned value = min(unsigned(aa[i]), 20u) | (min(state[i] & 31u, 20u) << 5) | (b << 10);
            packet.words[k / 2] |= (value & 65535u) << (16 * (k & 1));
            packet.words[3] |= (value >> 16) << (16 + 2 * k);
        }
    }
    packets[row] = packet;
}

extern "C" int parallax_cuda_pack_target_packets(int64_t n, const uint8_t* aa, const uint8_t* state,
                                                  const uint8_t* bias, Packet* out, cudaStream_t stream) {
    if (n <= 0) return 0;
    if (uint64_t(n) > 0xffffffffULL) return int(cudaErrorInvalidValue);
    const unsigned blocks = unsigned((n + 256 * PACK - 1) / (256 * PACK));
    pack_target_packet_kernel<<<blocks, 256, 0, stream>>>(n, aa, state, bias, out);
    return int(cudaGetLastError());
}

template<bool PACKETS>
__device__ __forceinline__ unsigned target_word(const uint32_t* data, int64_t i) {
    if constexpr (!PACKETS) return __ldg(data + i);
    const auto* packets = reinterpret_cast<const Packet*>(data);
    const unsigned v = packets[unsigned(i) / PACK].symbol(unsigned(i) % PACK);
    return (v & 31u) | (((v >> 5) & 31u) << 8) | ((v >> 10) << 16);
}

struct alignas(16) QRecord {unsigned row; float al, om, bh;};

// For a query stride of three the first and last aligned packets may
// extend six codons past either end. Padding the query in shared memory
// allows uniform loads; no padded element enters the score recurrence.
constexpr int HALO = 3 * (PACK - 1);
// Reverse seven 18-bit symbols. Halfwords carry the low bits, and the
// two-bit trailer requires a lane reversal, not a bitwise reversal.
__device__ __forceinline__ Packet reverse_packet(Packet a){
    const unsigned bits=__brev(a.words[3]);
    const unsigned top=((bits&0xaaaau)>>1)|((bits&0x5555u)<<1);
    return Packet{{__byte_perm(a.words[3],a.words[2],0x7610),
                   __byte_perm(a.words[2],a.words[1],0x7610),
                   __byte_perm(a.words[1],a.words[0],0x7610),
                   (a.words[0]&65535u)|(top<<14)}};
}
__device__ __forceinline__ float packet_extension(
    const float* __restrict__ b62, const float* __restrict__ m3di,
    const QRecord* __restrict__ rec, int q_len, int q_pos, int q_step,
    const uint32_t* data, int64_t ts, int t_len, int t_pos, bool has_tbias,
    const int8_t* __restrict__ qprof_w
) {
    const auto* packets = reinterpret_cast<const Packet*>(data);
    float emax[2],jmax[2],ae[2],aj[2]; int remain[2];
    const int lq = (q_step == 1 ? q_pos : q_pos / 3) + 1;
    const int rq = (q_step == 1 ? q_len - q_pos - 1 : (q_len - q_pos - 1) / 3);
    // Both directions used to decode this same target packet. Its query
    // and target symbols correspond one-to-one even at a sequence boundary:
    // The halo covers the other six positions. End checks apply to
    // the physical query and target, including at a partial packet.
    const unsigned at = unsigned(ts) + t_pos;
    const int block = at / PACK, split = at % PACK;
    // Fetch the two adjacent packets concurrently with the pivot. Never
    // walk outside the physical stream, even when the center is at a cap.
    const Packet pivot = packets[block];
    const Packet prefix=packets[block-int(min(t_pos+1,lq)>split+1)];
    const Packet suffix=packets[block+int(min(t_len-1-t_pos,rq)>PACK-1-split)];

    float u[PACK], v[PACK];
    #pragma unroll
    for (int m = 0; m < PACK; ++m) {
        const unsigned w = pivot.symbol(m);
        const unsigned a = w & 31u, t = (w >> 5) & 31u;
        const int q_idx_m = q_pos + q_step * (m - split);
        const QRecord q = rec[q_idx_m];
        const float bi = q.bh + (has_tbias ? float(w >> 10) * .01f : 0.f);
        u[m] = b62[(q.row & 65535u) + a];
        const float sp = qprof_w ? float(qprof_w[q_idx_m*20+int(t)])*.0625f : m3di[(q.row>>16)+t];
        v[m] = (a < 20 && t < 20) ? q.om * u[m] + q.al * (sp - bi) : u[m];
    }
    #pragma unroll
    for (int dir = 0; dir < 2; ++dir) {
        int left = dir ? min(rq, t_len - t_pos - 1) : min(lq, t_pos + 1);
        const int covered = dir ? PACK - 1 - split : split + 1;
        float e = 0.f, j = 0.f, be = 0.f, bj = 0.f;
        #pragma unroll
        for (int m = 0; m < PACK; ++m) {
            const int x = dir ? m : PACK - 1 - m;
            const int dist = dir ? x - split - 1 : split - x;
            if ((unsigned(dist)<unsigned(left))) {
                e += u[x]; j += v[x]; be = fmaxf(be, e); bj = fmaxf(bj, j);
                if ((be - e > 5.5f) & (bj - j > 5.5f)) left = 0;
            }
        }
        ae[dir]=e; aj[dir]=j; emax[dir]=be;jmax[dir]=bj; remain[dir]=left-covered;
    }
    // The two ordered extensions have independent stopping times. Schedule
    // the right suffix as soon as the left is done, rather than waiting
    // for the longest left suffix of the entire warp.
    const int second=q_pos+q_step*(PACK-split);
    int left=remain[0], p=block-1, qi=q_pos-q_step*(split+1);
    float e=ae[0], j=aj[0],be=emax[0],bj=jmax[0];
    Packet raw=prefix;
    bool right=false;
    while(true){
        if(left<=0){
            if(right || remain[1]<=0)break;
            right=true; emax[0]=be; jmax[0]=bj;
            e=ae[1];j=aj[1];be=emax[1];bj=jmax[1];
            left=remain[1];p=block+1;qi=second;raw=suffix;
        }
        const int sign=right?1:-1, stride=q_step*sign;
        const Packet next=packets[p+(left>PACK?sign:0)];
        const Packet packet=right?raw:reverse_packet(raw);
            float se[PACK], sj[PACK];
            #pragma unroll
            for (int m = 0; m < PACK; ++m) {
                const unsigned v = packet.symbol(m);
                const unsigned a = v & 31u, t = (v >> 5) & 31u;
                const int q_idx_s = qi + stride * m;
                const QRecord q = rec[q_idx_s];
                const float bi = q.bh + (has_tbias ? float(v >> 10) * .01f : 0.f);
                se[m] = b62[(q.row & 65535u) + a];
                const float sp = qprof_w ? float(qprof_w[q_idx_s*20+int(t)])*.0625f : m3di[(q.row>>16)+t];
                sj[m] = (a < 20 && t < 20) ? q.om * se[m] + q.al * (sp - bi) : se[m];
            }
            // Preserve the first simultaneous drop, independently on each
            // side. Invalid suffixes cannot update either reported maximum.
            unsigned dropped = 0;
            float peak_e=be,peak_j=bj;
            #pragma unroll
            for(int m=0;m<PACK;++m){
                e+=se[m]; j+=sj[m];
                const bool stop=(peak_e-e>5.5f)&(peak_j-j>5.5f);
                peak_e=fmaxf(peak_e,e);
                peak_j=fmaxf(peak_j,j);
                const bool live=(dropped==0)&(m<left);
                if(live){be=peak_e;bj=peak_j;}
                dropped|=stop;
            }
        left=dropped?0:left-PACK;
        qi+=stride*PACK;p+=sign;raw=next;
    }
    return fmaxf(be+(right?emax[0]:emax[1]),bj+(right?jmax[0]:jmax[1]));
}

template<bool PACKETS>
__device__ __forceinline__ float _gpu_ungapped_packed(
    const float* __restrict__ sh_b62, const float* __restrict__ sh_m3di,
    const uint8_t* __restrict__ qa_w, const uint8_t* __restrict__ q3_w,
    const float* __restrict__ qal_w, const float* __restrict__ qbi_w,
    int32_t q_len, int32_t q_pos, int32_t q_step,
    const uint32_t* __restrict__ tp32, int64_t ts, int32_t t_len, int32_t t_pos, bool has_tbias,
    const int8_t* __restrict__ qprof_w = nullptr
) {
    float ble = 0.0f, sce = 0.0f, blj = 0.0f, scj = 0.0f;
    int32_t qi = q_pos, tj = t_pos;
    while (qi >= 0 && tj >= 0) {
        uint32_t packet[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) { const int j = tj - k; packet[k] = (j >= 0) ? target_word<PACKETS>(tp32, ts + j) : 0u; }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (!(qi >= 0 && tj >= 0)) break;
            int qa = qa_w[qi]; uint32_t v = packet[k];
            int ta = v & 255, t3 = (v >> 8) & 31, tb = (v >> 16) & 255;
            float se, sj;
            if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
            else {
                se = sh_b62[qa * 20 + ta]; float al = qal_w[qi];
                if (al > 0.0f) {
                    float bv = has_tbias ? (0.5f * (qbi_w[qi] + (float)tb * 0.02f)) : qbi_w[qi];
                    int q3i = (int)(q3_w[qi] & 0x1F); if (t3 < 20 && q3i < 20) { float s3_v = (qprof_w != nullptr) ? (float(__ldg(&qprof_w[(int64_t)qi * 20 + t3])) * 0.0625f) : sh_m3di[q3i * 20 + t3]; sj = (1.0f - al) * se + al * (s3_v - bv); } else sj = se;
                } else sj = se;
            }
            sce += se; scj += sj;
            if (sce > ble) ble = sce;
            if (scj > blj) blj = scj;
            if ((ble - sce > 5.5f) && (blj - scj > 5.5f)) goto left_done;
            qi -= q_step; --tj;
        }
    }
    left_done:;
    float bre = 0.0f, brj = 0.0f; sce = 0.0f; scj = 0.0f;
    qi = q_pos + q_step; tj = t_pos + 1;
    while (qi < q_len && tj < t_len) {
        uint32_t packet[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) { const int j = tj + k; packet[k] = (j < t_len) ? target_word<PACKETS>(tp32, ts + j) : 0u; }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (!(qi < q_len && tj < t_len)) break;
            int qa = qa_w[qi]; uint32_t v = packet[k];
            int ta = v & 255, t3 = (v >> 8) & 31, tb = (v >> 16) & 255;
            float se, sj;
            if (qa >= 20 || ta >= 20) { se = -2.0f; sj = -2.0f; }
            else {
                se = sh_b62[qa * 20 + ta]; float al = qal_w[qi];
                if (al > 0.0f) {
                    float bv = has_tbias ? (0.5f * (qbi_w[qi] + (float)tb * 0.02f)) : qbi_w[qi];
                    int q3i = (int)(q3_w[qi] & 0x1F); if (t3 < 20 && q3i < 20) { float s3_v = (qprof_w != nullptr) ? (float(__ldg(&qprof_w[(int64_t)qi * 20 + t3])) * 0.0625f) : sh_m3di[q3i * 20 + t3]; sj = (1.0f - al) * se + al * (s3_v - bv); } else sj = se;
                } else sj = se;
            }
            sce += se; scj += sj;
            if (sce > bre) bre = sce;
            if (scj > brj) brj = scj;
            if ((bre - sce > 5.5f) && (brj - scj > 5.5f)) goto right_done;
            qi += q_step; ++tj;
        }
    }
    right_done:;
    return fmaxf(ble + bre, blj + brj);
}


namespace bound {
constexpr int Scale=64, Words=42, Width=8, Edge=(Width-1)*3;
constexpr unsigned Origin=0x80008000u,Flags=Origin;
static_assert(Width*24*Scale < (1<<14));
struct Upper {int amino[21],state[21];};
static_assert(sizeof(Upper)==Words*4);
// For screening only: remove the nonnegative target composition charge.
// The remaining joint contribution separates into one weighted amino
// term and one weighted state term, each rounded towards positive infinity.
__global__ void condense(const int64_t* starts,int n,const Packet* data,uint4* out){
    const auto size=starts[n];
    const int64_t width=(size+7)/8+4;
    for(int64_t index=blockIdx.x*blockDim.x+threadIdx.x;index<width;index+=int64_t(gridDim.x)*blockDim.x){
        uint4 v{};
        #pragma unroll
        for(int k=0;k<Width;k++){
            const int64_t at=(index-2)*8+k;
            unsigned x=0;
            if(uint64_t(at)<uint64_t(size)){
                x=data[at/PACK].symbol(at%PACK)&1023u;
                if((x&31)>=20)x=20*33;
            }
            if(k/2==0)v.x|=x<<(16*(k&1));
            if(k/2==1)v.y|=x<<(16*(k&1));
            if(k/2==2)v.z|=x<<(16*(k&1));
            if(k/2==3)v.w|=x<<(16*(k&1));
        }
        out[index]=v;
    }
}
__global__ void prepare(int first,int sw,int stride,int count,int charge,
        const int* wq,const int* off,const int* len,const int64_t* starts,
        const uint8_t* aa,const uint8_t* st,const float* al,const float* bi,
        const int8_t* pr,Upper* field,int* status){
    const int w=blockIdx.x,i=w+first,n=len[i];
    const auto qs=starts[wq[i]]+off[i];
    auto dst=field+w*count;
    for(int k=threadIdx.x;k<20*20;k+=blockDim.x){
        if(!(fabsf(c_b62_T[k])<=4.f))atomicExch(status+w*2+1,1);
    }
    // At most 1088 terms of magnitude below 24. The error in each
    // rounded addition plus eight elementary operations on operands
    // of magnitude below 32 is covered by this additive allowance.
    constexpr double u=0x1p-24;
    double r=(n+8.)*u;
    const double margin=32.*r/(1.-r);
    for(int p=threadIdx.x;p<n+2*Edge;p+=blockDim.x){
        const int j=p-Edge;
        Upper row={};
        if(unsigned(j)<unsigned(n)){
            const auto here=qs+j;
            const int x=aa[here],t=st[here]&31;
            const float weight=x<20 && t<20 && al[here]>0?al[here]:0.f;
            const float b=bi[here]*(charge?.5f:1.f);
            if(!(weight<=1.f && fabsf(b)<=8.f))atomicExch(status+2*w+1,1);
            #pragma unroll
            for(int h=0;h<21;h++){
                const float e=(x>=20 || h==20)?-2.f:c_b62_T[x*20+h];
                const int hi=__double2int_ru((double(e)+margin)*Scale);
                const int lo=__double2int_ru((double((1.f-weight)*e)+margin)*Scale);
                row.amino[h]=hi*65536+lo;
                const double value=h<20 ? double(pr[here*20+h])*.0625-double(b) : 4.;
                row.state[h]=__double2int_ru(double(weight)*value*Scale);
            }
        }
        dst[p]=row;
    }
}
// The pilot already evaluated exact scores in every warp-sized group
// of seed tasks. Since each occupied target holds an attained maximum,
// the bottom of the kth occupied score bin is a lower bound on the final
// kth distinct target, including collisions and ties. A sparse pilot can
// only make the bound looser.
__global__ void floor_scores(int n,int k,uint64_t* scores,int* cuts){
    __shared__ unsigned bins[256];
    int w=blockIdx.x;
    if(threadIdx.x<256)bins[threadIdx.x]=0;
    __syncthreads();
    for(int j=threadIdx.x;j<n;j+=blockDim.x){
        auto u=scores[int64_t(w)*n+j];
        if(u){
            unsigned v=__float2uint_rd(__uint_as_float(unsigned(u>>32)));
            atomicAdd(bins+min(v,255u),1u);
        }
    }
    __syncthreads();
    if(threadIdx.x==0){
        int need=k,floor=2;
        for(int j=255;j>2;--j){need-=int(bins[j]);if(need<=0){floor=j;break;}}
        cuts[2*w]=floor;
    }
}
__device__ unsigned highest(unsigned x,unsigned y,unsigned z){
#if __CUDA_ARCH__>=900 && __CUDACC_VER_MAJOR__>=12
    return __vimax3_u16x2(x,y,z);
#else
    return __vmaxu2(__vmaxu2(x,y),z);
#endif
}

// Return the eight consecutive lanes beginning at residue r of the pair.
__device__ __forceinline__ uint4 span_words(uint4 a,uint4 b,int r){
    const bool h=r&4,m=r&2;
    const unsigned v0=h?a.z:a.x,v1=h?a.w:a.y,v2=h?b.x:a.z;
    const unsigned v3=h?b.y:a.w,v4=h?b.z:b.x,v5=h?b.w:b.y;
    const unsigned u0=m?v1:v0,u1=m?v2:v1,u2=m?v3:v2,u3=m?v4:v3,u4=m?v5:v4;
    return make_uint4(__funnelshift_r(u0,u1,r*16),__funnelshift_r(u1,u2,r*16),
                      __funnelshift_r(u2,u3,r*16),__funnelshift_r(u3,u4,r*16));
}
template<bool Forward>
__device__ __forceinline__ unsigned stream_upper(const Upper* field,int step,int remaining,
        const uint4* text,int offset,uint4 pivot,uint4 raw,unsigned drop){
    constexpr int sign=Forward?1:-1;
    unsigned sum=Origin,peak=sum;
    while(remaining>0){
        const uint4 next=text[remaining>8?sign*2:0];
        const uint4 v=span_words(Forward?pivot:raw,Forward?raw:pivot,offset);
        unsigned score[Width];
        #pragma unroll
        for(int m=0;m<Width;m++){
            int k=Forward?m:7-m;
            const unsigned w=k<4?(k<2?v.x:v.y):(k<6?v.z:v.w);
            const auto& r=field[m*(step*sign)];
            const unsigned a=(w>>(16*(k&1)))&31u,t=(w>>(16*(k&1)+5))&31u;
            score[m]=unsigned(r.amino[a]+r.state[t]);
        }
        #pragma unroll
        for(int m=0;m<Width;m+=2){
            unsigned s=sum+score[m];sum=s+score[m+1];peak=highest(peak,s,sum);
        }
        if(!((peak-sum-drop)&Flags))break;
        remaining-=8;
        if(remaining>0 && ((sum^(sum<<1))&Flags)!=Flags)return ~0u;
        if(remaining>0){text+=sign;pivot=raw;raw=next;field+=step*sign*Width;}
    }
    return peak;
}
__device__ __forceinline__ bool unresolved(const Upper* field,int n,int qp,int step,
        const uint4* text,uint4 page,int pos,unsigned drop,unsigned limit){
    const auto end=int64_t(page.y)+pos+1;
    auto addr=text+(end>>3);
    const uint4 l=addr[-1],r=addr[1],mid=addr[0];
    const int lq=(step==1?qp:qp/3)+1;
    const int rq=(step==1?n-qp-1:(n-qp-1)/3);
    unsigned a=stream_upper<false>(field+qp,step,min(lq,pos+1),addr,end&7,mid,l,drop);
    unsigned b=stream_upper<true>(field+qp+step,step,min(rq,int(page.z-1-pos)),addr,end&7,mid,r,drop);
    return max((a&65535u)+(b&65535u)-65536u,(a>>16)+(b>>16)-65536u)>=limit;
}

__global__ void __launch_bounds__(512) screen(int first,int sw,int desired,
        const int* len,int step,const Upper* field,int count,const uint4* text,
        const int* cuts,TblPtrs tp,const SeedTask* tasks,const int* nt,int task_width,uint4* proof){
    const int window=blockIdx.x%sw,g=blockIdx.x/sw,n=nt[window];
    if(n<=0 || n>task_width)return;
    const int groups=min(desired,(n+15)/16);
    if(g>=groups)return;
    const int lower=int(int64_t(g)*n/groups),upper=int(int64_t(g+1)*n/groups);
    const auto mt=tasks+int64_t(window)*task_width+(n<=task_width/2?task_width-n:0);
    extern __shared__ int local[];
    const auto source=reinterpret_cast<const int*>(field+window*count);
    const int width=len[first+window];
    const int threshold=cuts[2*window];
    bool needed=cuts[2*window+1]==0 && threshold>2;
    if(needed){
        for(int k=threadIdx.x;k<Words*(width+2*Edge);k+=blockDim.x)local[k]=source[k];
    }
    __shared__ int next;
    if(threadIdx.x==0)next=lower;
    __syncthreads();
    // A final float subtraction or sum is smaller than one quantum
    // away from its real value. Do not reject equality.
    const unsigned drop=(unsigned(5.5*Scale)+1u)*65537u;
    const unsigned floor=threshold*Scale-1;
    const auto rec=reinterpret_cast<const Upper*>(local)+Edge;
    const int lane=threadIdx.x&31;
    while(true){
        int slot=!lane?atomicAdd(&next,1):0;
        slot=__shfl_sync(~0u,slot,0);
        if(slot>=upper)break;
        const SeedTask st=mt[slot];
        const auto ptr=tp.pt[st.tbl&127]+st.ls;
        uint4 row={};
        // Every 32nd task already contributed its exact scores.
        if(!(slot%32)){
            if(!lane)proof[int64_t(window)*task_width+slot]=row;
            continue;
        }
        for(int base=0;base<st.len;base+=32){
            const int offset=base+lane;
            bool keep=offset<st.len;
            if(keep && needed){
                const unsigned code=__ldcs(ptr+offset);
                auto page=__ldg(tp.pages+(code>>tp.page_bits));
                const int pos=page.w+(code&((1u<<tp.page_bits)-1u));
                keep=unresolved(rec,width,st.pos,step,text,page,pos,drop,floor);
            }
            const unsigned mask=__ballot_sync(~0u,keep);
            if(!base)row.x=mask;
            if(base==32)row.y=mask;
            if(base==64)row.z=mask;
            if(base==96)row.w=mask;
        }
        if(!lane)proof[int64_t(window)*task_width+slot]=row;
    }
}
}  // namespace bound
extern "C" int parallax_cuda_cert_span(int width){
    if(width<1 || width>1088)return 0;
    const int bytes=(int(sizeof(bound::Upper))*(width+2*bound::Edge)+15)&~15;
    cudaFuncAttributes attr{};
    if(cudaFuncGetAttributes(&attr,bound::screen)!=cudaSuccess || attr.binaryVersion<90)return 0;
    int dev=0,max_dynamic=0;
    if(cudaGetDevice(&dev)!=cudaSuccess || cudaDeviceGetAttribute(&max_dynamic,cudaDevAttrMaxSharedMemoryPerBlockOptin,dev)!=cudaSuccess
            || bytes+int(attr.sharedSizeBytes)>max_dynamic)return 0;
    if(cudaFuncSetAttribute(bound::screen,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess)return 0;
    return bytes;
}
template <int PASS, bool PACKETS>
__global__ void __launch_bounds__(256, 3) pref_pass_multi_kernel(
    int32_t w_base, int32_t s_win, int32_t g_ctas,
    const int32_t* __restrict__ wq, const int32_t* __restrict__ wo, const int32_t* __restrict__ wl,
    const int64_t* __restrict__ qo, const uint8_t* __restrict__ qa_f, const uint8_t* __restrict__ q3_f,
    const float* __restrict__ qal_f, const float* __restrict__ qbi_f,
    const int64_t* __restrict__ t_offsets, const uint32_t* __restrict__ tp32,
    TblPtrs tp, int32_t n_targets, int32_t q_step, int32_t has_tbias,
    const SeedTask* __restrict__ tasks, const int32_t* __restrict__ n_tasks,
    int32_t max_tpw, int32_t* __restrict__ cursors,
    uint64_t* __restrict__ scratch_b1, uint32_t* __restrict__ scratch_b2,
    float* __restrict__ replay, int32_t replay_tiles,
    const int8_t* __restrict__ qprof_f = nullptr,const uint4* proof=nullptr
) {
    int32_t sw = blockIdx.x % s_win;
    if (sw >= s_win) return;
    int32_t nt_w = n_tasks[sw];
    if (nt_w <= 0 || nt_w > max_tpw) return;

    // Task ranks are already grouped by position within the posting.
    // Visit the same ranges of adjacent windows together. Each range
    // has a separate cursor; both passes use the same physical slot for
    // score replay even when the claiming warps or block order differ.
    const int group = blockIdx.x / s_win;
    const int jobs=PASS==2?1+(nt_w-1)/32:PASS==3?1+(nt_w-1)/8:nt_w;
    const int chunks = min(g_ctas, 1 + (jobs - 1) / int(blockDim.x / warpSize));
    if (group >= chunks) return;
    const int first = int(int64_t(group) * jobs / chunks);
    const int stop = int(int64_t(group + 1) * jobs / chunks);
    __shared__ int next_in_group;
    if (!threadIdx.x) next_in_group = first;
    __shared__ float sh_b62[441], sh_m3di[441];
    __shared__ QRecord window[1088 + 2 * HALO];
    QRecord* rec = window + HALO;
    // Shared signed rows include both query overhangs. One extra
    // byte also covers sentinel column 20 in the final padded row.
    __shared__ int8_t bands[PACKETS?20*(1088+2*HALO)+1:1];
    int8_t* table=bands+(PACKETS?20*HALO:0);


    int32_t wi = w_base + sw;
    int64_t qs = qo[wq[wi]] + wo[wi];
    int32_t q_len = wl[wi];
    const bool q_in_smem = PACKETS && q_len <= 1088 && q_step <= 3;
    const bool htb_init = (has_tbias != 0);
    for (int i = threadIdx.x; i < 441; i += 256) {
        int row=i/21, col=i%21;
        if (!q_in_smem) { if (i<400){sh_b62[i]=c_b62_T[i];sh_m3di[i]=c_m3di[i];} continue; }
        bool ok=row<20 && col<20;
        sh_b62[i]=ok?c_b62_T[row*20+col]:-2.f;
        sh_m3di[i]=ok?c_m3di[row*20+col]:0.f;
    }
    if (q_in_smem && (PASS != 1 || nt_w > replay_tiles)) {
        if (qprof_f) {
            const unsigned count=unsigned(q_len)*20;
            for(int i=threadIdx.x;i<(q_len+2*HALO)*20+1;i+=blockDim.x){
                const int j=i-HALO*20;
                bands[i]=unsigned(j)<count?qprof_f[qs*20+j]:0;
            }
        }
        if (threadIdx.x < HALO) {
            rec[int(threadIdx.x) - HALO] = {0, 0, 1, 0};
            rec[q_len + threadIdx.x] = {0, 0, 1, 0};
        }
        for (int i=threadIdx.x; i<q_len; i+=256) {
            unsigned a=qa_f[qs+i],t=q3_f[qs+i]&31u;
            bool ok=(t<20)&(a<20)&(qal_f[qs+i]>0.f);
            float alpha=ok?qal_f[qs+i]:0.f, bias=qbi_f[qs+i];
            rec[i]={21u*min(20u,a)+((21u*min(20u,t))<<16),alpha,1.f-alpha,htb_init?.5f*bias:bias};
        }
    }
    __syncthreads();


    const uint8_t* qa = qa_f + qs;
    const uint8_t* q3 = q3_f + qs;
    const float* qal = qal_f + qs;
    const float* qbi = qbi_f + qs;
    const int8_t* qprof_w = (qprof_f != nullptr) ? (qprof_f + qs * 20) : nullptr;
    const SeedTask* mt = tasks + (int64_t)sw * max_tpw;
    if (nt_w <= max_tpw/2) mt += max_tpw-nt_w;
    (void)cursors;  // retained in the native calling convention
    uint64_t* s_b1 = scratch_b1 + (int64_t)sw * n_targets;
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    const int lane = threadIdx.x & 31;
    const bool htb = (has_tbias != 0);

    if constexpr(PASS==3){
        // Thirty-two masks describe eight complete posting packets.
        // Scan their cardinalities, then gather every unresolved occurrence
        // into a coalesced warp before running the literal score operation.
        __shared__ unsigned active[8][32];
        unsigned* list=active[threadIdx.x/32];
        const auto* mask=reinterpret_cast<const unsigned*>(proof+int64_t(sw)*max_tpw);
        while(true){
            int id=!lane?atomicAdd(&next_in_group,1):0;
            id=__shfl_sync(~0u,id,0);
            if(id>=stop)break;
            const int base=8*id,task=base+(lane>>2);
            unsigned set=task<nt_w?mask[int64_t(base)*4+lane]:0u;
            const int own=__popc(set);
            int last=own;
            #pragma unroll
            for(int k=1;k<32;k<<=1){
                int add=__shfl_up_sync(~0u,last,k);
                if(lane>=k)last+=add;
            }
            int rank=last-own;
            const int count=__shfl_sync(~0u,last,31);
            for(int start=0;start<count;start+=32){
                while(rank<last && rank<start+32){
                    list[rank-start]=lane*32+__ffs(set)-1;
                    set&=set-1;
                    ++rank;
                }
                __syncwarp();
                if(start+lane<count){
                    const unsigned x=list[lane];
                    const SeedTask st=mt[base+(x>>7)];
                    const unsigned code=tp.pt[st.tbl&127u][st.ls+(x&127)];
                    const uint4 page=tp.pages[code>>tp.page_bits];
                    const int pos=page.w+(code&((1u<<tp.page_bits)-1u));
                    const float score=packet_extension(sh_b62,sh_m3di,rec,q_len,st.pos,q_step,
                            tp32,page.y,page.z,pos,htb,table);
                    if(score>=2.f){
                        const int diag=st.pos-q_step*pos;
                        const auto key=(uint64_t(_f2u_pos(score))<<32)|uint32_t(diag+0x40000000);
                        if(key>s_b1[page.x])atomicMax((unsigned long long*)(s_b1+page.x),(unsigned long long)key);
                    }
                }
                __syncwarp();
            }
        }
        return;
    } else {
    while (true) {
        int32_t ti_idx = (lane == 0) ? atomicAdd(&next_in_group, 1) : 0;
        ti_idx = __shfl_sync(0xffffffffu, ti_idx, 0);
        if (ti_idx >= stop) break;
        if constexpr(PASS==2)ti_idx*=32;
        SeedTask st = mt[ti_idx];
        if constexpr (PASS == 1) { if (st.tbl & 0x80u) continue; }
        const uint8_t real_tbl = st.tbl & 0x7Fu;
        const bool cache = (replay != nullptr) && (ti_idx < replay_tiles) && (st.len <= 128);
        float* values = cache ? (replay + ((int64_t)sw * replay_tiles + ti_idx) * 128) : nullptr;
        const uint32_t* pt_arr = tp.pt[real_tbl] + st.ls;
        const uint32_t* pp_arr = tp.pages ? nullptr : tp.pp[real_tbl] + st.ls;
        int32_t pos = st.pos, ln = (int32_t)st.len;

        for (int32_t off = lane; off < ln; off += 32) {
            const uint32_t code = __ldcs(&pt_arr[off]);
            int32_t t_id, tpos;
            uint4 page;
            if (tp.pages) {
                page = __ldg(&tp.pages[code >> tp.page_bits]);
                t_id = (int32_t)page.x;
                tpos = (int32_t)(page.w + (code & ((1u << tp.page_bits) - 1u)));
            } else {
                t_id = (int32_t)code;
                tpos = (int32_t)__ldcs(&pp_arr[off]);
            }
            int32_t diag = (q_step == 1) ? (pos - tpos) : (pos - 3 * tpos);
            if constexpr (PASS != 1) {
                int64_t ts = tp.pages ? (int64_t)page.y : __ldg(&t_offsets[t_id]);
                int64_t te = tp.pages ? ts + (int64_t)page.z : __ldg(&t_offsets[t_id + 1]);
                float u = q_in_smem ? packet_extension(sh_b62, sh_m3di, rec, q_len, pos, q_step, tp32, ts, (int32_t)(te - ts), tpos, htb, qprof_w?table:nullptr) : _gpu_ungapped_packed<PACKETS>(sh_b62, sh_m3di, qa, q3, qal, qbi, q_len, pos, q_step, tp32, ts, (int32_t)(te - ts), tpos, htb, qprof_w);
                if (cache) values[off] = u;
                if (u >= 2.0f) {
                    uint64_t pack = ((uint64_t)_f2u_pos(u) << 32) | (uint64_t)(uint32_t)(diag + 0x40000000);
                    if (pack > s_b1[t_id]) atomicMax((unsigned long long*)&s_b1[t_id], (unsigned long long)pack);
                }
            } else {
                uint64_t b1p = s_b1[t_id];
                if (b1p == 0ULL || __uint_as_float((uint32_t)(b1p >> 32)) < 2.8f) continue;
                int32_t d1 = (int32_t)(b1p & 0xffffffffULL) - 0x40000000;
                int32_t dd = abs(diag - d1);
                if (q_step == 1) { if (dd <= 3 || dd > 60) continue; }
                else { if (dd == 0 || ((dd % 3) == 0 && dd <= 9) || dd > 180) continue; }
                int64_t ts = tp.pages ? (int64_t)page.y : __ldg(&t_offsets[t_id]);
                int64_t te = tp.pages ? ts + (int64_t)page.z : __ldg(&t_offsets[t_id + 1]);
                float u = cache ? values[off] : (q_in_smem ? packet_extension(sh_b62, sh_m3di, rec, q_len, pos, q_step, tp32, ts, (int32_t)(te - ts), tpos, htb, qprof_w?table:nullptr) : _gpu_ungapped_packed<PACKETS>(sh_b62, sh_m3di, qa, q3, qal, qbi, q_len, pos, q_step, tp32, ts, (int32_t)(te - ts), tpos, htb, qprof_w));
                if (u >= 2.0f) { uint32_t u_u = _f2u_pos(u); if (u_u > s_b2[t_id]) atomicMax(&s_b2[t_id], u_u); }
            }
        }
    }
    }
}

__global__ void pref_topk_hist_kernel(
    int32_t s_win, int32_t g_tk, int32_t n_targets, float min_u_score,
    uint64_t* __restrict__ scratch_b1, uint32_t* __restrict__ scratch_b2, int32_t* __restrict__ g_hist
) {
    int32_t sw = blockIdx.x / g_tk, lc = blockIdx.x % g_tk;
    if (sw >= s_win) return;
    __shared__ int32_t sh_h[256];
    sh_h[threadIdx.x] = 0;
    __syncthreads();
    uint64_t* s_b1 = scratch_b1 + (int64_t)sw * n_targets;
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    int32_t chunk = (n_targets + g_tk - 1) / g_tk;
    int32_t i0 = lc * chunk, i1 = min(n_targets, i0 + chunk);
    for (int32_t i = i0 + threadIdx.x; i < i1; i += 256) {
        uint64_t b1p = s_b1[i];
        if (b1p != 0ULL) {
            s_b1[i] = 0ULL;
            float b1 = __uint_as_float((uint32_t)(b1p >> 32));
            uint32_t b2u = s_b2[i];
            float b2 = __uint_as_float(b2u);
            float sc = b1 + 0.65f * (b2 * b2) / (b2 + 2.8f);
            if (sc >= min_u_score) {
                s_b2[i] = __float_as_uint(sc);
                atomicAdd(&sh_h[_score_bucket_log256(sc)], 1);
            } else if (b2u != 0u) {
                s_b2[i] = 0u;
            }
        }
    }
    __syncthreads();
    if (sh_h[threadIdx.x] > 0) atomicAdd(&g_hist[sw * 256 + threadIdx.x], sh_h[threadIdx.x]);
}

__global__ void pref_topk_collect_kernel(
    int32_t s_win, int32_t g_tk, int32_t n_targets, int32_t top_k_out, int32_t max_fin,
    uint32_t* __restrict__ scratch_b2, const int32_t* __restrict__ g_hist,
    int32_t* __restrict__ g_nfin, int32_t* __restrict__ g_fin_tid, float* __restrict__ g_fin_sc
) {
    int32_t sw = blockIdx.x / g_tk, lc = blockIdx.x % g_tk;
    if (sw >= s_win) return;
    __shared__ int32_t sh_cut;
    if (threadIdx.x == 0) {
        const int32_t* h = g_hist + sw * 256;
        int32_t cum = 0, cb = 0;
        for (int b = 255; b >= 0; --b) { cum += h[b]; cb = b; if (cum >= top_k_out) break; }
        sh_cut = cb;
    }
    __syncthreads();
    int32_t cut_b = sh_cut;
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    int32_t* ft = g_fin_tid + (int64_t)sw * max_fin;
    float* fs = g_fin_sc + (int64_t)sw * max_fin;
    int32_t chunk = (n_targets + g_tk - 1) / g_tk;
    int32_t i0 = lc * chunk, i1 = min(n_targets, i0 + chunk);
    for (int32_t i = i0 + threadIdx.x; i < i1; i += 256) {
        uint32_t sb = s_b2[i];
        if (sb != 0u) {
            float sc = __uint_as_float(sb);
            if (_score_bucket_log256(sc) >= cut_b) {
                int32_t p = atomicAdd(&g_nfin[sw], 1);
                if (p < max_fin) { ft[p] = i; fs[p] = sc; }
            } else {
                s_b2[i] = 0u;
            }
        }
    }
}


using TopKey = unsigned long long;

__device__ __forceinline__ TopKey top_compare(TopKey key, int stride, bool descending, TopKey* tmp) {
    int id = threadIdx.x;
    TopKey other;
    if (stride < 32) {
        other = __shfl_xor_sync(0xffffffffu, key, stride);
    } else {
        tmp[id] = key;
        __syncthreads();
        other = tmp[id ^ stride];
        __syncthreads();
    }
    const bool larger = ((id & stride) == 0) == descending;
    return larger ? (key > other ? key : other) : (key < other ? key : other);
}

__device__ __forceinline__ TopKey top_merge(TopKey key, int width, bool descending, TopKey* tmp) {
    for (int d = width / 2; d; d >>= 1) key = top_compare(key, d, descending, tmp);
    return key;
}

__device__ __forceinline__ TopKey top_sorted_tile(TopKey key, bool descending, TopKey* tmp) {
    for (int width = 2; width <= 512; width <<= 1) {
        const bool dir = ((threadIdx.x & width) == 0) == descending;
        key = top_merge(key, width, dir, tmp);
    }
    return key;
}

// One register per 512-key strip. Sort alternating strips in opposite
// directions. The long-distance half of each subsequent bitonic merge
// is lane-local; the short-distance half reuses the warp/CTA network.
template<int N> struct PrefixKeys {
    static_assert(N>0 && !(N&(N-1)));
    TopKey data[N];
    __device__ void merge(int span,bool descending,TopKey* workspace){
        #pragma unroll
        for(int s=N/2;s;s>>=1){
            if(s>=span)continue;
            #pragma unroll
            for(int i=0;i<N;++i){
                if(i&s)continue;
                const TopKey a=data[i],b=data[i|s];
                const bool larger=(!(i&span))==descending;
                data[i]=larger?max(a,b):min(a,b);
                data[i|s]=larger?min(a,b):max(a,b);
            }
        }
        #pragma unroll
        for(int i=0;i<N;++i)
            data[i]=top_merge(data[i],512,(!(i&span))==descending,workspace);
    }
    template<typename Getter>
    __device__ void take(int n,Getter value,TopKey* workspace){
        #pragma unroll
        for(int i=0;i<N;++i)data[i]=0;
        for(int base=0;base<n;base+=512*N){
            PrefixKeys block;
            #pragma unroll
            for(int i=0;i<N;++i){
                int at=base+512*i+int(threadIdx.x);
                TopKey key=at<n?value(at):0;
                block.data[i]=top_sorted_tile(key,(!(i&1))==(!base),workspace);
            }
            #pragma unroll
            for(int width=2;width<=N;width*=2)block.merge(width,!base,workspace);
            #pragma unroll
            for(int i=0;i<N;++i)data[i]=base?max(data[i],block.data[i]):block.data[i];
            if(base)merge(N,true,workspace);
        }
    }
    __device__ void store(int k,int *ids,float *values) const {
        #pragma unroll
        for(int i=0;i<N;++i){
            int j=512*i+int(threadIdx.x);
            if(j<k){ids[j]=int(~unsigned(data[i]));values[j]=__uint_as_float(data[i]>>32);}
        }
    }
};

template<typename Getter>
__device__ inline void ordered_keys(int count,int k,int* ids,float* values,Getter get,TopKey* tmp){
    // Four stripes give one 32-byte vector of key state per thread.
    if(k<=512){PrefixKeys<1> panel;panel.take(count,get,tmp);panel.store(k,ids,values);}
    else {PrefixKeys<4> panel;panel.take(count,get,tmp);panel.store(k,ids,values);}
}

__global__ void __launch_bounds__(512) pref_topk_finalize_kernel(
    int32_t w_base, int32_t s_win, int32_t n_targets, int32_t top_k_out, int32_t max_fin,
    uint32_t* __restrict__ scratch_b2, const int32_t* __restrict__ g_nfin,
    int32_t* __restrict__ g_fin_tid, float* __restrict__ g_fin_sc,
    int32_t* __restrict__ cand_t, float* __restrict__ cand_s
) {
    int32_t sw = blockIdx.x, tid = threadIdx.x;
    if (sw >= s_win) return;
    int32_t wi = w_base + sw;
    int32_t* out_t = cand_t + (int64_t)wi * top_k_out;
    float* out_s = cand_s + (int64_t)wi * top_k_out;
    for (int32_t k = tid; k < top_k_out; k += 512) { out_t[k] = -1; out_s[k] = 0.0f; }

    __shared__ float sh_bs[512];
    __shared__ int32_t sh_bt[512], sh_bi[512];
    uint32_t* s_b2 = scratch_b2 + (int64_t)sw * n_targets;
    int32_t nf = g_nfin[sw];
    int32_t* ft = g_fin_tid + (int64_t)sw * max_fin;
    float* fs = g_fin_sc + (int64_t)sw * max_fin;
    int32_t k_lim = min(top_k_out, n_targets);

    if (nf <= max_fin && k_lim <= 4*512) {
        __shared__ TopKey tmp[512];
        ordered_keys(nf,k_lim,out_t,out_s,[&](int i){
            const uint32_t t=uint32_t(ft[i]);
            s_b2[t]=0u;
            return (TopKey(__float_as_uint(fs[i]))<<32)|TopKey(~t);
        },tmp);
        return;
    }

    if (nf <= max_fin) {
        int32_t kl = min(k_lim, nf);
        for (int32_t k = 0; k < kl; ++k) {
            float mb = 0.0f; int32_t mt = 0x7fffffff, mi = -1;
            for (int32_t i = tid; i < nf; i += 512) {
                float sc = fs[i]; int32_t t_id = ft[i];
                if (sc > mb || (sc == mb && sc > 0.0f && t_id < mt)) { mb = sc; mt = t_id; mi = i; }
            }
            sh_bs[tid] = mb; sh_bt[tid] = mt; sh_bi[tid] = mi;
            __syncthreads();
            for (int s = 256; s > 0; s >>= 1) {
                if (tid < s) {
                    float os = sh_bs[tid + s]; int32_t ot = sh_bt[tid + s], oi = sh_bi[tid + s];
                    if (os > sh_bs[tid] || (os == sh_bs[tid] && os > 0.0f && ot < sh_bt[tid])) {
                        sh_bs[tid] = os; sh_bt[tid] = ot; sh_bi[tid] = oi;
                    }
                }
                __syncthreads();
            }
            if (sh_bs[0] <= 0.0f) break;
            if (tid == 0) { out_t[k] = sh_bt[0]; out_s[k] = sh_bs[0]; fs[sh_bi[0]] = 0.0f; }
            __syncthreads();
        }
        for (int32_t i = tid; i < nf; i += 512) s_b2[ft[i]] = 0u;
    } else {
        for (int32_t k = 0; k < k_lim; ++k) {
            float mb = 0.0f; int32_t mt = 0x7fffffff;
            for (int32_t i = tid; i < n_targets; i += 512) {
                uint32_t sb = s_b2[i];
                if (sb != 0u) {
                    float sc = __uint_as_float(sb);
                    if (sc > mb || (sc == mb && i < mt)) { mb = sc; mt = i; }
                }
            }
            sh_bs[tid] = mb; sh_bt[tid] = mt;
            __syncthreads();
            for (int s = 256; s > 0; s >>= 1) {
                if (tid < s) {
                    float os = sh_bs[tid + s]; int32_t ot = sh_bt[tid + s];
                    if (os > sh_bs[tid] || (os == sh_bs[tid] && os > 0.0f && ot < sh_bt[tid])) {
                        sh_bs[tid] = os; sh_bt[tid] = ot;
                    }
                }
                __syncthreads();
            }
            if (sh_bs[0] <= 0.0f) break;
            if (tid == 0) { out_t[k] = sh_bt[0]; out_s[k] = sh_bs[0]; s_b2[sh_bt[0]] = 0u; }
            __syncthreads();
        }
        for (int32_t i = tid; i < n_targets; i += 512) { if (s_b2[i] != 0u) s_b2[i] = 0u; }
    }
}

// =============================================================================
// 4. EXTERN "C" ABI v10
// =============================================================================
extern "C" {

int parallax_cuda_device_l2_sm(int32_t* out_l2_bytes, int32_t* out_sm_count) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    int l2 = 0, sm = 0;
    cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
    cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
    *out_l2_bytes = (int32_t)l2;
    *out_sm_count = (int32_t)sm;
    return 0;
}

int parallax_cuda_upload_tables(const float* rvq_T, const float* b62_T, const float* m3di) {
    cudaError_t err = cudaMemcpyToSymbol(c_rvq_T, rvq_T, 20 * 64 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpyToSymbol(c_b62_T, b62_T, 20 * 20 * sizeof(float));
    if (err != cudaSuccess) return (int)err;
    return (int)cudaMemcpyToSymbol(c_m3di, m3di, 20 * 20 * sizeof(float));
}

int parallax_cuda_set_rvq_conf_lut(const float* lut8) {
    float tmp[8];
    for (int i = 0; i < 8; ++i) {
        float v = lut8 ? lut8[i] : 1.0f;
        if (!(v >= 0.0f)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        tmp[i] = v;
    }
    return (int)cudaMemcpyToSymbol(c_rvq_conf, tmp, 8 * sizeof(float));
}

int parallax_cuda_pack_target_u32_stream(
    int64_t N, const uint8_t* t_aa, const uint8_t* t_3di, const uint8_t* t_bias, uint32_t* out, cudaStream_t stream
) {
    if (N <= 0) return 0;
    int64_t nb = (N + 255) / 256;
    pack_target_u32_kernel<<<(int)nb, 256, 0, stream>>>(N, t_aa, t_3di, t_bias, out);
    return (int)cudaGetLastError();
}

int parallax_cuda_pack_target_u32(
    int64_t N, const uint8_t* t_aa, const uint8_t* t_3di, const uint8_t* t_bias, uint32_t* out
) {
    return parallax_cuda_pack_target_u32_stream(N, t_aa, t_3di, t_bias, out, 0);
}

static inline _CudaTokV2Ctx _copy_tok_ctx(const _CudaTokV2Ctx* p) {
    _CudaTokV2Ctx h{};
    if (p != nullptr) h = *p;
    return h;
}

// This ABI accepts a direct profile table in place of precomputed rows.
int parallax_cuda_direct_profiles() { return 1; }

// Stable two-pass distribution of the work queue by query span. Each
// span occupies one contiguous part of the profile bank; retain the
// order in which its heaviest pending matrix first appears. This is a
// host operation on the host copies of the four input columns.
int parallax_cuda_query_groups(
    int64_t n, int64_t rows, int64_t capacity,
    const int32_t* q, const int32_t* off, const int32_t* length,
    const int64_t* source, int64_t* perm, int64_t* start,
    int64_t* spans, int64_t* waves
) {
    if(n<=0 || rows<=0 || capacity<=0 || rows>INT_MAX || n>INT_MAX ||
       !q || !off || !length || !source || !perm || !start || !spans || !waves)return -1;
    struct Row { int64_t first, last, count, wave; };
    try {
        std::vector<Row> row(rows);
        int64_t k=0, lo=INT64_MAX, hi=0;
        for(int64_t p=0;p<n;++p){
            const int i=q[p];
            if(i<0 || i>=rows || off[p]<0 || length[p]<0 || source[i]<0 ||
                    source[i+1]<source[i] || source[i+1]-source[i]<int64_t(off[p])+length[p])return -1;
            const int64_t a=source[i]+off[p], b=a+length[p];
            Row& x=row[i];
            if(!x.count++){
                spans[3*k++]=i;
                x.first=a; x.last=b;
            }else{
                if(a<x.first)x.first=a;
                if(b>x.last)x.last=b;
            }
            if(a<lo)lo=a;
            if(b>hi)hi=b;
        }
        if(hi-lo<=capacity){
            waves[0]=0; waves[1]=n; waves[2]=lo; waves[3]=(hi>lo?hi-lo:1);
            start[rows]=0;
            return 1;
        }
        int64_t end=0, w=-1, total=0;
        for(int64_t j=0;j<k;++j){
            const int64_t i=spans[3*j];
            Row& x=row[i];
            const int64_t width=x.last-x.first;
            // Very long sparsely visited strands use the existing
            // interval scheduler so disjoint windows never inflate a bank.
            if(width<=0 || width>capacity || width>INT64_MAX-total)return 0;
            if(!j || waves[4*w+3]+width>capacity){
                ++w;
                waves[4*w]=waves[4*w+1]=end;
                waves[4*w+2]=total; waves[4*w+3]=0;
            }
            end+=x.count; x.wave=w;
            waves[4*w+3]+=width;
            start[i]=total-(x.first-source[i]);
            spans[3*j]=x.first; spans[3*j+1]=total; spans[3*j+2]=width;
            total+=width;
        }
        // Count up within each disjoint bucket, preserving priority.
        for(int64_t p=0;p<n;++p)perm[waves[4*row[q[p]].wave+1]++]=p;
        start[rows]=k;
        return int(w+1);
    }catch(...){return 0;}
}

__global__ void expand_profile_rows(const int64_t* spans,int64_t* out){
    const int64_t* s=spans+int64_t(blockIdx.x)*3;
    for(int64_t i=threadIdx.x;i<s[2];i+=blockDim.x)out[s[1]+i]=s[0]+i;
}

int parallax_cuda_expand_profile_rows(int n,const int64_t* spans,int64_t* out,cudaStream_t stream){
    if(n<=0 || !spans || !out)return int(cudaErrorInvalidValue);
    expand_profile_rows<<<n,256,0,stream>>>(spans,out);
    return int(cudaGetLastError());
}


// One complete profile lookup per systolic lane. Four-float segments
// and the translated two-float tail each start at a naturally aligned address.
int parallax_cuda_profile_packets(
    int64_t base, int rows, const int8_t* query, const float* centroid,
    const float *exponential, float* table, cudaStream_t stream, int lanes
) {
    if(rows<=0)return 0;
    if(lanes!=4 && lanes!=6 && lanes!=8)return int(cudaErrorInvalidValue);
    const int grid=1+(rows-1)/lanes;
    if(lanes==4)profile_packets_kernel<4><<<grid,256,0,stream>>>(base,rows,query,centroid,exponential,table);
    else if(lanes==8)profile_packets_kernel<8><<<grid,256,0,stream>>>(base,rows,query,centroid,exponential,table);
    else if(lanes==6)profile_packets_kernel<6><<<grid,256,0,stream>>>(base,rows,query,centroid,exponential,table);
    else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

int parallax_cuda_precompute_tok_v2_wave(
    int64_t base_qp, int32_t wave_res,
    const int8_t* q_3di_prof_flat,
    const float* d_c256_f32, const float* d_exp_prof_lut,
    float* out_p3_lut256, cudaStream_t stream
) {
    if (wave_res <= 0) return 0;
    tok_v2_precompute_wave_luts_kernel<<<wave_res, 256, 0, stream>>>(
        base_qp, wave_res, q_3di_prof_flat, d_c256_f32, d_exp_prof_lut, out_p3_lut256
    );
    return (int)cudaGetLastError();
}

int parallax_cuda_score_witness(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, int32_t max_lq, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    float go_j, float ge_j, float fs_j,
    int32_t reverse_target, int32_t compute_jnt, int32_t q_stride,
    const int8_t* qprof, float* oe, float* oj, cudaStream_t stream,
    const _CudaTokV2Ctx* tok_ctx_host, int32_t* witness
) {
    if (P <= 0) return 0;
    if (tok_ctx_host && tok_ctx_host->enabled == 2) return int(cudaErrorInvalidValue);
    const auto err = cudaMemsetAsync(cursor, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return (int)err;
    if (use_cta) return (int)cudaErrorInvalidValue;
    const _CudaTokV2Ctx tok_ctx = _copy_tok_ctx(tok_ctx_host);
    if(!compute_jnt || reverse_target || q_stride!=1 || !qprof || !witness ||
       tok_ctx.enabled!=4 || go_j<ge_j || ge_j<0.f || go<ge || ge<0.f || stop_pen>0.f)
        return int(cudaErrorInvalidValue);
    fsw3_walk_kernel<true,true,true,true><<<n_blocks*4,64,0,stream>>>(
        P,pq,pt,po,pl,qo,qa,q3,qal,qbi,to,ta,t3,trvq,tbi,
        (Walk*)bnd_buf,max_lq,cursor,go_j,ge_j,fs_j,stop_pen,qprof,witness,tok_ctx,
        oe,oj,go,ge);
    return int(cudaGetLastError());
}

int parallax_cuda_fsw3_transposed(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, int32_t max_lq, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    float go_j, float ge_j, float fs_j,
    int32_t reverse_target, int32_t compute_jnt, int32_t q_stride,
    const int8_t* qprof, float* oe, float* oj, cudaStream_t stream,
    const _CudaTokV2Ctx* tok_ctx_host
) {
    if (P <= 0) return 0;
    if (tok_ctx_host && tok_ctx_host->enabled == 2) return int(cudaErrorInvalidValue);
    const auto err = cudaMemsetAsync(cursor, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return (int)err;
    if (use_cta) return (int)cudaErrorInvalidValue;
    const _CudaTokV2Ctx tok_ctx = _copy_tok_ctx(tok_ctx_host);
    const bool tok_on = (compute_jnt != 0 && qprof != nullptr && tok_ctx.enabled != 0);
    int key = ((compute_jnt != 0) ? 4 : 0) | ((q_stride == 1) ? 2 : 0) | ((qprof != nullptr) ? 1 : 0);
    {
        #define LD(CJ, QS, HP, TV) fsw3_systolic_kernel<CJ, QS, HP, TV><<<n_blocks * 4,64,0,stream>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)bnd_buf, max_lq, cursor, go, ge, fs, stop_pen, go_j, ge_j, fs_j, reverse_target, qprof, oe, oj, tok_ctx, DirectionTape{})
        if (tok_on) {
            if (q_stride == 1) { LD(true,1,true,true); }
            else { LD(true,3,true,true); }
        } else {
            switch (key) {
                case 0: LD(false,3,false,false); break; case 1: LD(false,3,true,false); break;
                case 2: LD(false,1,false,false); break; case 3: LD(false,1,true,false); break;
                case 4: LD(true,3,false,false);  break; case 5: LD(true,3,true,false);  break;
                case 6: LD(true,1,false,false);  break; default: LD(true,1,true,false); break;
            }
        }
        #undef LD
    }
    return (int)cudaGetLastError();
}

int parallax_cuda_fsw3_dual(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, int32_t max_lq, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    float go_j, float ge_j, float fs_j,
    int32_t reverse_target, int32_t compute_jnt, int32_t q_stride,
    const int8_t* qprof, float* oe, float* oj, cudaStream_t stream,
    const _CudaTokV2Ctx* tok_ctx_host
) {
    if (P <= 0) return 0;
    const auto err = cudaMemsetAsync(cursor, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return (int)err;
    const _CudaTokV2Ctx tok_ctx = _copy_tok_ctx(tok_ctx_host);
    int key = ((compute_jnt != 0) ? 4 : 0) | ((q_stride == 1) ? 2 : 0) | ((qprof != nullptr) ? 1 : 0);
    if (!use_cta) {
        #define LD(CJ, QS, HP) fsw3_dual_warp_f32_kernel<CJ, QS, HP><<<n_blocks * 2, 128, 0, stream>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)bnd_buf, max_lq, cursor, go, ge, fs, stop_pen, go_j, ge_j, fs_j, reverse_target, qprof, oe, oj, tok_ctx)
        switch (key) {
            case 0: LD(false,3,false); break; case 1: LD(false,3,true); break;
            case 2: LD(false,1,false); break; case 3: LD(false,1,true); break;
            case 4: LD(true,3,false);  break; case 5: LD(true,3,true);  break;
            case 6: LD(true,1,false);  break; default: LD(true,1,true); break;
        }
        #undef LD
    } else {
        #define LC(CJ, QS, HP) fsw3_dual_cta_f32_kernel<CJ, QS, HP><<<n_blocks, 1024, 0, stream>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)bnd_buf, max_lq, cursor, go, ge, fs, stop_pen, go_j, ge_j, fs_j, reverse_target, qprof, oe, oj, tok_ctx)
        switch (key) {
            case 0: LC(false,3,false); break; case 1: LC(false,3,true); break;
            case 2: LC(false,1,false); break; case 3: LC(false,1,true); break;
            case 4: LC(true,3,false);  break; case 5: LC(true,3,true);  break;
            case 6: LC(true,1,false);  break; default: LC(true,1,true); break;
        }
        #undef LC
    }
    return (int)cudaGetLastError();
}

// A zero checkpoint width with interval slots requests the direction tape.
int parallax_cuda_has_direction_tape() { return 1; }

int parallax_cuda_fsw3_traceback_intervals(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, void* ckpt_buf, uint8_t* bt_buf,
    int32_t max_lq, int32_t s_chk_strips, int32_t max_ckpts, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    int32_t use_jnt, int32_t q_stride, const int8_t* qprof, int32_t* out_tb,
    uint8_t* arena, const int64_t* starts, int32_t n_slots, int64_t arena_bytes, cudaStream_t stream,
    const _CudaTokV2Ctx* tok_ctx_host
) {
    if (P <= 0) return 0;
    if (starts) {
        if (n_slots < 0 || arena_bytes < 0 || (arena_bytes && (!arena || (reinterpret_cast<uintptr_t>(arena) % alignof(float2)) != 0))) {
            return int(cudaErrorInvalidValue);
        }
    }
    const auto err = cudaMemsetAsync(cursor, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return int(err);
    const _CudaTokV2Ctx tok_ctx = _copy_tok_ctx(tok_ctx_host);
    int key = ((use_jnt != 0) ? 4 : 0) | ((q_stride == 1) ? 2 : 0) | ((qprof != nullptr) ? 1 : 0);
    if(!use_cta && starts && s_chk_strips==0){
        if(q_stride!=3 || !use_jnt || !qprof || (tok_ctx.enabled!=1 && tok_ctx.enabled!=6) ||
                go<ge || ge<0.f || fs<0.f || stop_pen>0.f)return int(cudaErrorInvalidValue);
        const DirectionTape tape{arena,starts,n_slots,arena_bytes,out_tb};
        fsw3_systolic_kernel<true,3,true,true,true><<<n_blocks*4,64,0,stream>>>(
            P,pq,pt,po,pl,qo,qa,q3,qal,qbi,to,ta,t3,trvq,tbi,
            nullptr,0,cursor,go,ge,fs,stop_pen,go,ge,fs,0,qprof,nullptr,nullptr,tok_ctx,tape);
        return int(cudaGetLastError());
    }
    if (!use_cta) {
        #define LTW(UJ, QS, HP) fsw3_traceback_warp_ckpt_kernel<UJ, QS, HP><<<n_blocks * 2, 128, 0, stream>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)bnd_buf, (float2*)ckpt_buf, bt_buf, max_lq, s_chk_strips, max_ckpts, cursor, \
            go, ge, fs, stop_pen, qprof, out_tb, arena, starts, n_slots, arena_bytes, tok_ctx)
        switch (key) {
            case 0: LTW(false,3,false); break; case 1: LTW(false,3,true); break;
            case 2: LTW(false,1,false); break; case 3: LTW(false,1,true); break;
            case 4: LTW(true,3,false);  break; case 5: LTW(true,3,true);  break;
            case 6: LTW(true,1,false);  break; default: LTW(true,1,true); break;
        }
        #undef LTW
    } else {
        #define LTC(UJ, QS, HP) fsw3_traceback_cta_ckpt_kernel<UJ, QS, HP><<<n_blocks, 1024, 0, stream>>>( \
            P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi, \
            (float2*)ckpt_buf, bt_buf, max_lq, max_ckpts, cursor, go, ge, fs, stop_pen, qprof, out_tb, arena, starts, n_slots, arena_bytes, tok_ctx)
        switch (key) {
            case 0: LTC(false,3,false); break; case 1: LTC(false,3,true); break;
            case 2: LTC(false,1,false); break; case 3: LTC(false,1,true); break;
            case 4: LTC(true,3,false);  break; case 5: LTC(true,3,true);  break;
            case 6: LTC(true,1,false);  break; default: LTC(true,1,true); break;
        }
        #undef LTC
    }
    return (int)cudaGetLastError();
}

int parallax_cuda_fsw3_walk(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, void* ckpt_buf, uint8_t* bt_buf,
    int32_t max_lq, int32_t s_chk_strips, int32_t max_ckpts, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    int32_t use_jnt, int32_t q_stride, const int8_t* qprof, int32_t* out_tb, cudaStream_t stream,
    const _CudaTokV2Ctx* tok_ctx_host
) {
    if(P<=0)return 0;
    if(use_cta||q_stride!=1||go<ge||ge<0.f||stop_pen>0.f||(tok_ctx_host&&tok_ctx_host->enabled==2))return int(cudaErrorInvalidValue);
    auto err=cudaMemsetAsync(cursor,0,sizeof(int32_t),stream);if(err!=cudaSuccess)return int(err);
    const _CudaTokV2Ctx tok_ctx = _copy_tok_ctx(tok_ctx_host);
    const bool tok_on = (use_jnt != 0 && qprof != nullptr && tok_ctx.enabled != 0);
    const auto key=((use_jnt!=0)?2:0)+(qprof?1:0);
#define WALK(J,PR,TV) fsw3_walk_kernel<J,PR,TV><<<n_blocks*4,64,0,stream>>>( \
        P,pq,pt,po,pl,qo,qa,q3,qal,qbi,to,ta,t3,trvq,tbi,(Walk*)bnd_buf,max_lq,cursor,go,ge,fs,stop_pen,qprof,out_tb,tok_ctx,nullptr,nullptr,0.f,0.f)
    if (tok_on) { WALK(true,true,true); }
    else { switch(key){case 0:WALK(false,false,false);break;case 1:WALK(false,true,false);break;case 2:WALK(true,false,false);break;default:WALK(true,true,false);break;} }
#undef WALK
    return int(cudaGetLastError());
}

int parallax_cuda_fsw3_traceback_hsp_counts(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, void* ckpt_buf, uint8_t* bt_buf,
    int32_t max_lq, int32_t s_chk_strips, int32_t max_ckpts, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    int32_t use_jnt, int32_t q_stride, const int8_t* qprof, int32_t* out_tb,
    uint8_t* step_arena, float* out_hsp_counts,
    cudaStream_t stream, const _CudaTokV2Ctx* tok_ctx_host
) {
    if (P <= 0) return 0;
    const auto err = cudaMemsetAsync(cursor, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return int(err);
    const _CudaTokV2Ctx tok_ctx = _copy_tok_ctx(tok_ctx_host);
    int key = ((use_jnt != 0) ? 4 : 0) | ((q_stride == 1) ? 2 : 0) | ((qprof != nullptr) ? 1 : 0);
    if (!use_cta) {
        #define LTWH(UJ, QS, HP) fsw3_traceback_warp_ckpt_kernel<UJ, QS, HP, true><<<n_blocks * 2, 128, 0, stream>>>(             P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,             (float2*)bnd_buf, (float2*)ckpt_buf, bt_buf, max_lq, s_chk_strips, max_ckpts, cursor,             go, ge, fs, stop_pen, qprof, out_tb, step_arena, nullptr, 0, 0, tok_ctx, out_hsp_counts)
        switch (key) {
            case 0: LTWH(false,3,false); break; case 1: LTWH(false,3,true); break;
            case 2: LTWH(false,1,false); break; case 3: LTWH(false,1,true); break;
            case 4: LTWH(true,3,false);  break; case 5: LTWH(true,3,true);  break;
            case 6: LTWH(true,1,false);  break; default: LTWH(true,1,true); break;
        }
        #undef LTWH
    } else {
        #define LTCH(UJ, QS, HP) fsw3_traceback_cta_ckpt_kernel<UJ, QS, HP, true><<<n_blocks, 1024, 0, stream>>>(             P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,             (float2*)ckpt_buf, bt_buf, max_lq, max_ckpts, cursor, go, ge, fs, stop_pen, qprof, out_tb,             step_arena, nullptr, 0, 0, tok_ctx, out_hsp_counts)
        switch (key) {
            case 0: LTCH(false,3,false); break; case 1: LTCH(false,3,true); break;
            case 2: LTCH(false,1,false); break; case 3: LTCH(false,1,true); break;
            case 4: LTCH(true,3,false);  break; case 5: LTCH(true,3,true);  break;
            case 6: LTCH(true,1,false);  break; default: LTCH(true,1,true); break;
        }
        #undef LTCH
    }
    return (int)cudaGetLastError();
}

int parallax_cuda_fsw3_traceback(
    int32_t P, const int32_t* pq, const int32_t* pt, const int32_t* po, const int32_t* pl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint8_t* ta, const uint8_t* t3, const uint16_t* trvq, const uint8_t* tbi,
    void* bnd_buf, void* ckpt_buf, uint8_t* bt_buf,
    int32_t max_lq, int32_t s_chk_strips, int32_t max_ckpts, int32_t n_blocks, int32_t* cursor, int32_t use_cta,
    float go, float ge, float fs, float stop_pen,
    int32_t use_jnt, int32_t q_stride, const int8_t* qprof, int32_t* out_tb
) {
    return parallax_cuda_fsw3_traceback_intervals(
        P, pq, pt, po, pl, qo, qa, q3, qal, qbi, to, ta, t3, trvq, tbi,
        bnd_buf, ckpt_buf, bt_buf, max_lq, s_chk_strips, max_ckpts, n_blocks, cursor, use_cta,
        go, ge, fs, stop_pen, use_jnt, q_stride, qprof, out_tb, nullptr, nullptr, 0, 0, nullptr, nullptr);
}

int parallax_cuda_prefilter_prof_ext(
    int32_t W,
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint32_t* tp32, int32_t has_tbias, const uint8_t* aa2m11,
    const int64_t* m6_i,  const uint32_t* m6_t,  const uint32_t* m6_p,
    const int64_t* m6s_i, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_i, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_i, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_i,  const uint32_t* d5_t,  const uint32_t* d5_p,
    const int64_t* d5s_i, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, float min_u_score,
    int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_stride,
    int32_t s_win, int32_t g_ctas, int32_t g_tk, int32_t max_tpw, int32_t max_fin,
    void* tasks_buf, int32_t* n_tasks, int32_t* cursors,
    int32_t* g_hist, int32_t* g_nfin, int32_t* g_fin_tid, float* g_fin_sc, int32_t* d_overflow,
    uint64_t* s_b1, uint32_t* s_b2, int32_t* cand_t, float* cand_s,
    const uint4* pages, int32_t page_bits, cudaStream_t stream, float* replay, int32_t replay_tiles,
    const int8_t* qprof, int32_t max_nb_drop, float min_nb_info, int32_t nb_only,
    const int32_t* const* ext_l1, const int32_t* ext_m1,
    const int32_t* const* ext_l2, const int32_t* ext_m2
) {
    if (W <= 0 || n_targets <= 0 || top_k_out <= 0) return 0;
    const int32_t q_step = (q_stride == 1) ? 1 : 3;
    TblPtrs tp; tp.pages = pages; tp.page_bits = page_bits;
    const bool screening=(has_tbias&8) && nb_only && pages && replay && qprof;
    tp.ranked = pages && (has_tbias & 4);
    has_tbias &= 3;
    tp.ind[0]=m6_i;  tp.pt[0]=m6_t;  tp.pp[0]=m6_p;
    tp.ind[1]=m6s_i; tp.pt[1]=m6s_t; tp.pp[1]=m6s_p;
    tp.ind[2]=m6a_i; tp.pt[2]=m6a_t; tp.pp[2]=m6a_p;
    tp.ind[3]=m6b_i; tp.pt[3]=m6b_t; tp.pp[3]=m6b_p;
    tp.ind[4]=d5_i;  tp.pt[4]=d5_t;  tp.pp[4]=d5_p;
    tp.ind[5]=d5s_i; tp.pt[5]=d5s_t; tp.pp[5]=d5s_p;
    for (int t = 0; t < 6; ++t) {
        tp.l1[t] = (ext_l1 != nullptr) ? ext_l1[t] : nullptr;
        tp.m1[t] = (ext_m1 != nullptr) ? ext_m1[t] : 0;
        tp.l2[t] = (ext_l2 != nullptr) ? ext_l2[t] : nullptr;
        tp.m2[t] = (ext_m2 != nullptr) ? ext_m2[t] : 0;
    }

    cudaMemsetAsync(d_overflow, 0, sizeof(int32_t), stream);
    uint4* condensed=nullptr;
    if(screening){
        auto tail=reinterpret_cast<unsigned char*>(replay)+int64_t(s_win)*replay_tiles;
        condensed=reinterpret_cast<uint4*>(tail)+int64_t(s_win)*max_tpw;
        bound::condense<<<g_ctas,256,0,stream>>>(to,n_targets,reinterpret_cast<const Packet*>(tp32),condensed);
    }
    for (int32_t wb = 0; wb < W; wb += s_win) {
        int32_t sw = min(s_win, W - wb);
        pref_prep_tasks_kernel<<<sw, 256, 0, stream>>>(
            wb, sw, wq, wo, wl, qo, qa, q3, aa2m11, tp, max_df, use_aa, use_3di,
            w_m11, n_m11, w_3di, n_3di, q_step, 128, max_tpw,
            (SeedTask*)tasks_buf, n_tasks, cursors, g_hist, g_nfin, d_overflow, qprof, max_nb_drop, qbi, min_nb_info, nb_only
        );
        // A packed view is advertised only by the packet encoder.
        // Legacy callers pass 0 (plain) or 1 (plain with bias).
        if(screening){
            const int nbytes=replay_tiles;
            const int count=nbytes/int(sizeof(bound::Upper));
            auto field=reinterpret_cast<bound::Upper*>(replay);
            auto proof=reinterpret_cast<uint4*>(reinterpret_cast<uint8_t*>(replay)+int64_t(s_win)*nbytes);
            pref_pass_multi_kernel<2,true><<<sw*g_ctas,256,0,stream>>>(
                wb,sw,g_ctas,wq,wo,wl,qo,qa,q3,qal,qbi,to,tp32,tp,n_targets,q_step,has_tbias&1,
                (SeedTask*)tasks_buf,n_tasks,max_tpw,cursors,s_b1,s_b2,nullptr,0,qprof);
            bound::prepare<<<sw,256,0,stream>>>(wb,sw,q_step,count,has_tbias&1,wq,wo,wl,qo,qa,q3,qal,qbi,qprof,field,cursors);
            bound::floor_scores<<<sw,512,0,stream>>>(n_targets,top_k_out,s_b1,cursors);
            bound::screen<<<sw*g_ctas,512,nbytes,stream>>>(wb,sw,g_ctas,wl,q_step,field,count,
                condensed+2,cursors,tp,(SeedTask*)tasks_buf,n_tasks,max_tpw,proof);
            pref_pass_multi_kernel<3,true><<<sw*g_ctas,256,0,stream>>>(
                wb,sw,g_ctas,wq,wo,wl,qo,qa,q3,qal,qbi,to,tp32,tp,n_targets,q_step,has_tbias&1,
                (SeedTask*)tasks_buf,n_tasks,max_tpw,cursors,s_b1,s_b2,nullptr,0,qprof,proof);
        }else if (has_tbias & 2) {
            pref_pass_multi_kernel<0,true><<<sw * g_ctas, 256, 0, stream>>>(
                wb, sw, g_ctas, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, tp,
                n_targets, q_step, has_tbias & 1, (SeedTask*)tasks_buf, n_tasks, max_tpw, cursors, s_b1, s_b2, replay, replay_tiles, qprof
            );
            if(!nb_only)pref_pass_multi_kernel<1,true><<<sw * g_ctas, 256, 0, stream>>>(
                wb, sw, g_ctas, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, tp,
                n_targets, q_step, has_tbias & 1, (SeedTask*)tasks_buf, n_tasks, max_tpw, cursors, s_b1, s_b2, replay, replay_tiles, qprof
            );
        } else {
            pref_pass_multi_kernel<0,false><<<sw * g_ctas, 256, 0, stream>>>(
                wb, sw, g_ctas, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, tp,
                n_targets, q_step, has_tbias, (SeedTask*)tasks_buf, n_tasks, max_tpw, cursors, s_b1, s_b2, replay, replay_tiles, qprof
            );
            if(!nb_only)pref_pass_multi_kernel<1,false><<<sw * g_ctas, 256, 0, stream>>>(
                wb, sw, g_ctas, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, tp,
                n_targets, q_step, has_tbias, (SeedTask*)tasks_buf, n_tasks, max_tpw, cursors, s_b1, s_b2, replay, replay_tiles, qprof
            );
        }
        pref_topk_hist_kernel<<<sw * g_tk, 256, 0, stream>>>(sw, g_tk, n_targets, min_u_score, s_b1, s_b2, g_hist);
        pref_topk_collect_kernel<<<sw * g_tk, 256, 0, stream>>>(sw, g_tk, n_targets, top_k_out, max_fin, s_b2, g_hist, g_nfin, g_fin_tid, g_fin_sc);
        pref_topk_finalize_kernel<<<sw, 512, 0, stream>>>(wb, sw, n_targets, top_k_out, max_fin, s_b2, g_nfin, g_fin_tid, g_fin_sc, cand_t, cand_s);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;
    int32_t h_ovf = 0;
    err = cudaMemcpyAsync(&h_ovf, d_overflow, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return (int)err;
    err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return (int)err;
    return (h_ovf > 0) ? -h_ovf : 0;
}

int parallax_cuda_prefilter_prof(
    int32_t W,
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint32_t* tp32, int32_t has_tbias, const uint8_t* aa2m11,
    const int64_t* m6_i,  const uint32_t* m6_t,  const uint32_t* m6_p,
    const int64_t* m6s_i, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_i, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_i, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_i,  const uint32_t* d5_t,  const uint32_t* d5_p,
    const int64_t* d5s_i, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, float min_u_score,
    int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_stride,
    int32_t s_win, int32_t g_ctas, int32_t g_tk, int32_t max_tpw, int32_t max_fin,
    void* tasks_buf, int32_t* n_tasks, int32_t* cursors,
    int32_t* g_hist, int32_t* g_nfin, int32_t* g_fin_tid, float* g_fin_sc, int32_t* d_overflow,
    uint64_t* s_b1, uint32_t* s_b2, int32_t* cand_t, float* cand_s,
    const uint4* pages, int32_t page_bits, cudaStream_t stream, float* replay, int32_t replay_tiles,
    const int8_t* qprof, int32_t max_nb_drop, float min_nb_info, int32_t nb_only
) {
    return parallax_cuda_prefilter_prof_ext(
        W, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, has_tbias, aa2m11,
        m6_i, m6_t, m6_p, m6s_i, m6s_t, m6s_p, m6a_i, m6a_t, m6a_p, m6b_i, m6b_t, m6b_p,
        d5_i, d5_t, d5_p, d5s_i, d5s_t, d5s_p, n_targets, top_k_out, max_df, min_u_score,
        use_aa, use_3di, w_m11, n_m11, w_3di, n_3di, q_stride, s_win, g_ctas, g_tk, max_tpw, max_fin,
        tasks_buf, n_tasks, cursors, g_hist, g_nfin, g_fin_tid, g_fin_sc, d_overflow,
        s_b1, s_b2, cand_t, cand_s, pages, page_bits, stream, replay, replay_tiles,
        qprof, max_nb_drop, min_nb_info, nb_only, nullptr, nullptr, nullptr, nullptr);
}

int parallax_cuda_prefilter_cache(
    int32_t W,
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint32_t* tp32, int32_t has_tbias, const uint8_t* aa2m11,
    const int64_t* m6_i,  const uint32_t* m6_t,  const uint32_t* m6_p,
    const int64_t* m6s_i, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_i, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_i, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_i,  const uint32_t* d5_t,  const uint32_t* d5_p,
    const int64_t* d5s_i, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, float min_u_score,
    int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_stride,
    int32_t s_win, int32_t g_ctas, int32_t g_tk, int32_t max_tpw, int32_t max_fin,
    void* tasks_buf, int32_t* n_tasks, int32_t* cursors,
    int32_t* g_hist, int32_t* g_nfin, int32_t* g_fin_tid, float* g_fin_sc, int32_t* d_overflow,
    uint64_t* s_b1, uint32_t* s_b2, int32_t* cand_t, float* cand_s,
    const uint4* pages, int32_t page_bits, cudaStream_t stream, float* replay, int32_t replay_tiles
) {
    return parallax_cuda_prefilter_prof(
        W, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, has_tbias, aa2m11,
        m6_i, m6_t, m6_p, m6s_i, m6s_t, m6s_p, m6a_i, m6a_t, m6a_p, m6b_i, m6b_t, m6b_p,
        d5_i, d5_t, d5_p, d5s_i, d5s_t, d5s_p, n_targets, top_k_out, max_df, min_u_score,
        use_aa, use_3di, w_m11, n_m11, w_3di, n_3di, q_stride, s_win, g_ctas, g_tk, max_tpw, max_fin,
        tasks_buf, n_tasks, cursors, g_hist, g_nfin, g_fin_tid, g_fin_sc, d_overflow,
        s_b1, s_b2, cand_t, cand_s, pages, page_bits, stream, replay, replay_tiles, nullptr, 0, 0.0f, 0
    );
}

int parallax_cuda_prefilter_paged(
    int32_t W,
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint32_t* tp32, int32_t has_tbias, const uint8_t* aa2m11,
    const int64_t* m6_i,  const uint32_t* m6_t,  const uint32_t* m6_p,
    const int64_t* m6s_i, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_i, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_i, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_i,  const uint32_t* d5_t,  const uint32_t* d5_p,
    const int64_t* d5s_i, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, float min_u_score,
    int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_stride,
    int32_t s_win, int32_t g_ctas, int32_t g_tk, int32_t max_tpw, int32_t max_fin,
    void* tasks_buf, int32_t* n_tasks, int32_t* cursors,
    int32_t* g_hist, int32_t* g_nfin, int32_t* g_fin_tid, float* g_fin_sc, int32_t* d_overflow,
    uint64_t* s_b1, uint32_t* s_b2, int32_t* cand_t, float* cand_s,
    const uint4* pages, int32_t page_bits, cudaStream_t stream
) {
    return parallax_cuda_prefilter_cache(
        W, wq, wo, wl, qo, qa, q3, qal, qbi, to, tp32, has_tbias, aa2m11,
        m6_i, m6_t, m6_p, m6s_i, m6s_t, m6s_p, m6a_i, m6a_t, m6a_p, m6b_i, m6b_t, m6b_p,
        d5_i, d5_t, d5_p, d5s_i, d5s_t, d5s_p, n_targets, top_k_out, max_df, min_u_score,
        use_aa, use_3di, w_m11, n_m11, w_3di, n_3di, q_stride, s_win, g_ctas, g_tk, max_tpw, max_fin,
        tasks_buf, n_tasks, cursors, g_hist, g_nfin, g_fin_tid, g_fin_sc, d_overflow,
        s_b1, s_b2, cand_t, cand_s, pages, page_bits, stream, nullptr, 0
    );
}

int parallax_cuda_prefilter_unified(
    int32_t W,
    const int32_t* wq, const int32_t* wo, const int32_t* wl,
    const int64_t* qo, const uint8_t* qa, const uint8_t* q3, const float* qal, const float* qbi,
    const int64_t* to, const uint32_t* tp32, int32_t has_tbias, const uint8_t* aa2m11,
    const int64_t* m6_i,  const uint32_t* m6_t,  const uint32_t* m6_p,
    const int64_t* m6s_i, const uint32_t* m6s_t, const uint32_t* m6s_p,
    const int64_t* m6a_i, const uint32_t* m6a_t, const uint32_t* m6a_p,
    const int64_t* m6b_i, const uint32_t* m6b_t, const uint32_t* m6b_p,
    const int64_t* d5_i,  const uint32_t* d5_t,  const uint32_t* d5_p,
    const int64_t* d5s_i, const uint32_t* d5s_t, const uint32_t* d5s_p,
    int32_t n_targets, int32_t top_k_out, int32_t max_df, float min_u_score,
    int32_t use_aa, int32_t use_3di,
    int32_t w_m11, int32_t n_m11, int32_t w_3di, int32_t n_3di, int32_t q_stride,
    int32_t s_win, int32_t g_ctas, int32_t g_tk, int32_t max_tpw, int32_t max_fin,
    void* tasks_buf, int32_t* n_tasks, int32_t* cursors,
    int32_t* g_hist, int32_t* g_nfin, int32_t* g_fin_tid, float* g_fin_sc, int32_t* d_overflow,
    uint64_t* s_b1, uint32_t* s_b2, int32_t* cand_t, float* cand_s
) {
    return parallax_cuda_prefilter_paged(
        W, wq, wo, wl, qo, qa, q3, qal, qbi, to,
        tp32, has_tbias, aa2m11, m6_i, m6_t, m6_p, m6s_i, m6s_t, m6s_p, m6a_i,
        m6a_t, m6a_p, m6b_i, m6b_t, m6b_p, d5_i, d5_t, d5_p, d5s_i, d5s_t,
        d5s_p, n_targets, top_k_out, max_df, min_u_score, use_aa, use_3di, w_m11, n_m11, w_3di,
        n_3di, q_stride, s_win, g_ctas, g_tk, max_tpw, max_fin, tasks_buf, n_tasks, cursors,
        g_hist, g_nfin, g_fin_tid, g_fin_sc, d_overflow, s_b1, s_b2, cand_t, cand_s, nullptr, 0, 0);
}

int32_t parallax_native_abi_version() { return 27; }

} // extern "C"

// Reconstruct a missing target-bias column on the search device. The
// inclusive window, order of FP64 additions and final ties-to-even byte
// conversion are identical to host_arrays.cpp, including packed states.
__global__ void target_bias_kernel(const int64_t* offsets, const uint8_t* aa,
        const uint8_t* states, const float* mat, double mu, double alpha,
        int half_win, uint8_t* out) {
    const int64_t lo = offsets[blockIdx.x], end = offsets[blockIdx.x + 1];
    for (int64_t pos = lo + threadIdx.x; pos < end; pos += blockDim.x) {
        out[pos] = 0;
        unsigned x = states[pos] & 31u;
        if (end - lo < 6 || aa[pos] >= 20 || x >= 20) continue;
        double s = 0.;
        int used = 0;
        const int64_t start = pos - lo < half_win ? lo : pos - half_win;
        const int64_t stop = end - pos <= half_win ? end : pos + half_win + 1;
        for (int64_t j = start; j < stop; ++j) {
            unsigned y = states[j] & 31u;
            if (pos != j && aa[j] < 20 && y < 20) {
                s += double(mat[20*x + y]);
                ++used;
            }
        }
        if (used < 4) continue;
        const double excess = s / double(used) - mu;
        if (excess > 1e-12) {
            const double shrink = double(used) / (double(used) + alpha);
            out[pos] = uint8_t(__double2uint_rn(fmin(255., shrink * excess * 50.)));
        }
    }
}

// The source can be a read-only mmap. Complete all work that reads it on
// the caller's stream before the host discards the associated file pages.
extern "C" int parallax_cuda_readonly_to_device(void* dst, const void* src,
                                                size_t bytes, cudaStream_t stream) {
    if (!bytes) return 0;
    const cudaError_t rc = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
    if (rc != cudaSuccess) return int(rc);
    return int(cudaStreamSynchronize(stream));
}

extern "C" int parallax_cuda_target_bias(int n, const int64_t* offsets, const uint8_t* aa,
        const uint8_t* states, const float* mat, double mu, double alpha,
        int half_win, uint8_t* out, cudaStream_t stream) {
    if (n <= 0) return 0;
    target_bias_kernel<<<n, 256, 0, stream>>>(offsets, aa, states, mat, mu, alpha, half_win, out);
    return int(cudaGetLastError());
}

template <int GROUP, bool RANK=false>
__global__ void pq_lut_scores(int n_targets, int n_sub, const uint8_t* __restrict__ codes,
                              const float* __restrict__ lut, float* __restrict__ scores,
                              const float* bias=nullptr, const float* inv_norm=nullptr,
                              const int32_t* inv_rank=nullptr, uint64_t* keys=nullptr) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_targets) return;
    const int q = blockIdx.y;
    const float* base = lut + (int64_t)q * n_sub * 256;
    float sum = 0.0f;
    for (int j = 0; j < n_sub; j += GROUP) {
        float part[16];
        #pragma unroll
        for (int a = 0; a < 16; ++a) {
            const int k = j + a;
            if (a < GROUP && k < n_sub) {
                const unsigned code = __ldg(&codes[(int64_t)k * n_targets + t]);
                part[a] = __ldg(&base[k * 256 + code]);
            } else part[a] = 0.0f;
        }
        #pragma unroll
        for (int distance = 8; distance > 0; distance >>= 1) {
            #pragma unroll
            for (int i = 0; i < distance; ++i) part[i] = __fadd_rn(part[i], part[i + distance]);
        }
        sum = __fadd_rn(sum, part[0]);
    }
    const int64_t i = (int64_t)q * n_targets + t;
    if constexpr (RANK) {
        // The stock path subtracts and multiplies separately in FP32, then
        // rounds in FP64. Unsigned shift preserves negative keys modulo 2^64.
        sum = __fmul_rn(__fsub_rn(sum, bias[q]), inv_norm[t]);
        const int64_t quantized = __double2ll_rn(double(sum) * 1e6);
        keys[i] = (uint64_t(quantized) << 31) + uint32_t(inv_rank[t]);
    }
    scores[i] = sum;
}

extern "C" int parallax_cuda_pq_rank(int nq, int nt, int m, int group,
        const uint8_t* codes, const float* lut, const float* bias, const float* inv_norm,
        const int32_t* inv_rank, float* scores, uint64_t* keys, cudaStream_t stream) {
    if (nq <= 0 || nt <= 0) return 0;
    if (m <= 0 || nq > 65535) return int(cudaErrorInvalidValue);
    dim3 blocks((nt + 255) / 256, nq);
    if (group == 15) pq_lut_scores<15,true><<<blocks,256,0,stream>>>(
        nt, m, codes, lut, scores, bias, inv_norm, inv_rank, keys);
    else if (group == 16) pq_lut_scores<16,true><<<blocks,256,0,stream>>>(
        nt, m, codes, lut, scores, bias, inv_norm, inv_rank, keys);
    else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}


// The unique 31-bit inverse digest rank occupies the low bits of every
// key. Reducing the local top K therefore gives the same global top K,
// independent of the order in which blocks or posting lists are visited.
namespace pq_selection {
using Key = unsigned long long;
constexpr unsigned BYTE = 1u << 8, CAPACITY = 2*BYTE;
constexpr Key SIGN = Key(1) << 63;
// A unit cosine rounded to six places fits in 20 magnitude bits. Take
// its leading byte as a monotone partition; even an out-of-range value
// keeps its full signed 64-bit key for the final comparison.
constexpr int SHIFT = 31 + 20 - 8;

__global__ void choose(int n, int k, const Key* keys, const float* scores,
                       Key* out_keys, float* out_scores, int64_t* out_ids) {
    using Sort = cub::BlockRadixSort<Key, BYTE, 2, unsigned>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ unsigned hist[CAPACITY], size, ids[CAPACITY];
    __shared__ Key buf[CAPACITY], cutoff;
    const int lane = threadIdx.x;
    keys += int64_t(blockIdx.x)*n;
    scores += int64_t(blockIdx.x)*n;
    hist[lane] = hist[BYTE+lane] = 0;
    __syncthreads();
    for (int i=lane; i<n; i+=BYTE) {
        int bucket = int(int64_t(keys[i]) >> SHIFT) + int(BYTE);
        atomicAdd(&hist[min(int(CAPACITY)-1, max(0,bucket))], 1u);
    }
    __syncthreads();
    if (!lane) {
        int b = CAPACITY-1, need = k;
        while (b && need > int(hist[b])) need -= int(hist[b--]);
        cutoff = b ? ((Key(b-int(BYTE)) << SHIFT) ^ SIGN) : 0;
    }
    Key prefix = 0, mask = 0;
    unsigned need = k, count = 0;
    for (int shift=56; ; shift-=8) {
        // No thread can reset the size before the previous iteration's
        // last read. All break conditions are uniform across this block.
        __syncthreads();
        if (!lane) size = 0;
        __syncthreads();
        for (int i=lane; i<n; i+=BYTE) {
            const Key key = keys[i] ^ SIGN;
            if (key < cutoff) continue;
            const unsigned j = atomicAdd(&size, 1u);
            if (j < CAPACITY) { buf[j] = key; ids[j] = i; }
        }
        __syncthreads();
        count = size;
        if (count <= CAPACITY || shift < 0) break;
        // A large tie (or saturated bucket) is never truncated. Narrow
        // the exact kth key by one byte at a time. All keys are distinct.
        hist[lane] = 0;
        __syncthreads();
        for (int i=lane; i<n; i+=BYTE) {
            const Key key = keys[i] ^ SIGN;
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (!lane) {
            int b = BYTE-1;
            while (b && need > hist[b]) need -= hist[b--];
            cutoff = prefix | (Key(b) << shift);
        }
        __syncthreads();
        prefix = cutoff;
        mask |= Key(255) << shift;
    }
    Key kv[2]; unsigned pos[2];
    #pragma unroll
    for (int j=0; j<2; ++j) {
        int a = 2*lane+j;
        // Stable block sort: a legitimate minimum key precedes all padding.
        kv[j] = a < count ? buf[a] : 0;
        pos[j] = a < count ? ids[a] : 0;
    }
    Sort(tmp).SortDescendingBlockedToStriped(kv, pos);
    if (lane < k) {
        const int64_t dst = int64_t(blockIdx.x)*k+lane;
        out_keys[dst] = kv[0] ^ SIGN;
        out_scores[dst] = scores[pos[0]];
        out_ids[dst] = pos[0];
    }
}
} // namespace pq_selection

extern "C" int parallax_cuda_pq_choose(int rows, int n, int k,
        const pq_selection::Key* keys, const float* scores, pq_selection::Key* out_keys,
        float* out_scores, int64_t* out_ids, cudaStream_t stream) {
    if (k<=0 || k>int(pq_selection::BYTE) || n<k || rows<=0 || n>INT_MAX-int(pq_selection::BYTE))
        return int(cudaErrorInvalidValue);
    pq_selection::choose<<<rows,pq_selection::BYTE,0,stream>>>(n,k,keys,scores,out_keys,out_scores,out_ids);
    return int(cudaGetLastError());
}

extern "C" int parallax_cuda_pq_lut(int n_queries, int n_targets, int n_sub, int group,
        const uint8_t* codes, const float* lut, float* out, cudaStream_t stream) {
    if (n_queries <= 0 || n_targets <= 0) return 0;
    if (n_sub <= 0 || n_queries > 65535) return (int)cudaErrorInvalidValue;
    dim3 blocks((n_targets + 255) / 256, n_queries);
    if (group == 15) pq_lut_scores<15><<<blocks, 256, 0, stream>>>(n_targets, n_sub, codes, lut, out);
    else if (group == 16) pq_lut_scores<16><<<blocks, 256, 0, stream>>>(n_targets, n_sub, codes, lut, out);
    else return (int)cudaErrorInvalidValue;
    return (int)cudaGetLastError();
}


// =============================================================================
// 5. EXACT FP64 GPU LAYER-2 TWO-SIDED MGF (EVO G=44, JOINT G=44) + TAU_3DI
//    Uses already-device-resident q_gpu & t_gpu (0 host mmap reads!) with exact
//    exp(x+y) L2-table factorization and IEEE-754 float64 (--fmad=false) parity.
// =============================================================================
__device__ __forceinline__ double _gpu_quad_log_mgf_root(
    double x0, double y0, double x1, double y1, double x2, double y2
) {
    const double d01 = x0 - x1, d02 = x0 - x2, d12 = x1 - x2;
    const double denom = d01 * d02 * d12;
    const double lin = x0 + (-y0 / fmax(1e-15, y1 - y0)) * (x1 - x0);
    if (fabs(denom) < 1e-18) return lin;
    const double A = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom;
    const double B = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom;
    const double C = (x1 * x2 * (x1 - x2) * y0 + x2 * x0 * (x2 - x0) * y1 + x0 * x1 * (x0 - x1) * y2) / denom;
    if (fabs(A) < 1e-12) return lin;
    const double disc = B * B - 4.0 * A * C;
    if (disc < 0.0) return lin;
    const double sq = sqrt(disc);
    const double r1 = (-B + sq) / (2.0 * A);
    const double r2 = (-B - sq) / (2.0 * A);
    const double lo = fmin(x0, x1) - 1e-12, hi = fmax(x0, x1) + 1e-12;
    if (lo <= r1 && r1 <= hi) return r1;
    if (lo <= r2 && r2 <= hi) return r2;
    return lin;
}

__global__ void mgf_query_evo_cuda_kernel(
    int64_t UQ, const int32_t* __restrict__ uq_idx, const int32_t* __restrict__ uq_off,
    const int32_t* __restrict__ uq_len, const int64_t* __restrict__ q_offsets,
    const uint8_t* __restrict__ q_aa_flat, const double* __restrict__ aa_bg,
    int32_t is_protein, double* __restrict__ PI_Q, uint8_t* __restrict__ Q_OK
) {
    const int64_t uq = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (uq >= UQ) return;
    Q_OK[uq] = 0;
    const int64_t qs = q_offsets[uq_idx[uq]] + uq_off[uq];
    const int64_t Lq = uq_len[uq];
    if (Lq <= 0) return;
    double q_cnt[20];
    #pragma unroll
    for (int a = 0; a < 20; ++a) q_cnt[a] = 0.0;
    double n_q = 0.0;
    for (int64_t i = 0; i < Lq; ++i) {
        const int a = q_aa_flat[qs + i];
        if (a < 20) { q_cnt[a] += 1.0; n_q += 1.0; }
    }
    if (n_q <= 0.0) return;
    const double l_eff_q = is_protein ? n_q : (n_q / 3.0);
    const double sq = sqrt(fmax(1.0, l_eff_q));
    const double bq = sq / (l_eff_q + sq);
    const double ombq = 1.0 - bq;
    double* dst = PI_Q + uq * 20;
    #pragma unroll
    for (int a = 0; a < 20; ++a) dst[a] = ombq * (q_cnt[a] / n_q) + bq * aa_bg[a];
    Q_OK[uq] = 1;
}

// 1 block of 220 threads per unique target u; each thread owns a=tid%20 and 4 grid points g!
__global__ void __launch_bounds__(220) mgf_target_evo_cuda_kernel(
    int64_t UT, int32_t G, const int64_t* __restrict__ uniq_t,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat, const uint16_t* __restrict__ t_rvq_flat, int32_t has_rvq,
    const double* __restrict__ Eb, const double* __restrict__ Er0,
    const double* __restrict__ Er1, const double* __restrict__ Er2,
    const double* __restrict__ Er3, const double* __restrict__ bg_mgf,
    double exp25, double* __restrict__ E_T
) {
    const int64_t u = blockIdx.x;
    if (u >= UT) return;
    const int tid = threadIdx.x;
    const int a = tid % 20;
    const int g_blk = tid / 20;  // 0..10
    __shared__ uint8_t sh_ta[256];
    __shared__ uint8_t sh_t3[256];
    __shared__ uint16_t sh_rvq[256];

    const int64_t ti = uniq_t[u];
    const int64_t ts = t_offsets[ti], te = t_offsets[ti + 1];
    double acc[4] = {0.0, 0.0, 0.0, 0.0};
    double n_v = 0.0;

    for (int64_t j0 = ts; j0 < te; j0 += 256) {
        const int cnt = (int)min((int64_t)256, te - j0);
        for (int k = tid; k < cnt; k += blockDim.x) {
            sh_ta[k] = t_aa_flat[j0 + k];
            if (has_rvq) { sh_rvq[k] = t_rvq_flat[j0 + k]; sh_t3[k] = t_3di_flat ? t_3di_flat[j0 + k] : 0; }
        }
        __syncthreads();
        for (int k = 0; k < cnt; ++k) {
            const int ta = sh_ta[k];
            if (ta >= 20) continue;
            n_v += 1.0;
            if (has_rvq) {
                const uint16_t rc = sh_rvq[k];
                const size_t tc_off = (size_t)((sh_t3[k] >> 5) & 7u) * (size_t)G;
                const int r0 = rc & 15, r1 = (rc >> 4) & 15, r2 = (rc >> 8) & 15, r3 = (rc >> 12) & 15;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int g = g_blk + m * 11;
                    if (g < G) {
                        const size_t tg = tc_off + (size_t)g;
                        double prod = __ldg(&Eb[((size_t)g * 20 + ta) * 20 + a])
                                    * __ldg(&Er0[(tg * 16 + r0) * 20 + a])
                                    * __ldg(&Er1[(tg * 16 + r1) * 20 + a])
                                    * __ldg(&Er2[(tg * 16 + r2) * 20 + a])
                                    * __ldg(&Er3[(tg * 16 + r3) * 20 + a]);
                        if (prod > exp25) prod = exp25;
                        acc[m] += prod;
                    }
                }
            } else {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const int g = g_blk + m * 11;
                    if (g < G) acc[m] += __ldg(&Eb[((size_t)g * 20 + ta) * 20 + a]);
                }
            }
        }
        __syncthreads();
    }

    double* dst = E_T + (size_t)u * G * 20;
    if (n_v <= 0.0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int g = g_blk + m * 11;
            if (g < G) dst[(size_t)g * 20 + a] = bg_mgf[(size_t)g * 20 + a];
        }
    } else {
        const double st = sqrt(fmax(1.0, n_v));
        const double bt = st / (n_v + st);
        const double inv_n = (1.0 - bt) / n_v;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int g = g_blk + m * 11;
            if (g < G) dst[(size_t)g * 20 + a] = inv_n * acc[m] + bt * bg_mgf[(size_t)g * 20 + a];
        }
    }
}

__global__ void mgf_solve_evo_cuda_kernel(
    int64_t P, int32_t G, const int64_t* __restrict__ pair_q_inv,
    const int64_t* __restrict__ pair_t_inv, const double* __restrict__ PI_Q,
    const uint8_t* __restrict__ Q_OK, const double* __restrict__ E_T,
    const double* __restrict__ lam_grid, double lam_ref, double lam0,
    float* __restrict__ out, double guard
) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= P) return;
    const int64_t uq = pair_q_inv[k];
    if (!Q_OK[uq]) { out[k] = (float)lam0; return; }
    const double* piq = PI_Q + (size_t)uq * 20;
    const double* et = E_T + (size_t)pair_t_inv[k] * G * 20;
    double lam_star = lam_grid[G - 1];
    double prev_m = 0.0;
    for (int g = 0; g < G; ++g) {
        const double* etg = et + (size_t)g * 20;
        double s = 0.0;
        #pragma unroll 4
        for (int a = 0; a < 20; ++a) s += piq[a] * etg[a];
        if (guard > 0.0) {
            // A sparse stencil has the original first point, then a contiguous
            // bracket and an extra point for interpolation. Do not interpolate
            // over a gap or cross an unverified prefix. A negative result is a
            // request to replay this pair with the original full grid.
            if (g < 2 && !(s < 1.0 - guard)) { out[k] = -1.0f; return; }
            if (g == G - 1) { out[k] = -1.0f; return; }
        }
        if (g == 0) {
            if (s > 1.0) { lam_star = lam_grid[0] * 0.5; break; }
            prev_m = s;
        } else if (s > 1.0) {
            const double y0 = log(fmax(prev_m, 1e-15));
            const double y1 = log(fmax(s, 1e-15));
            if (g + 1 < G) {
                const double* et2 = et + (size_t)(g + 1) * 20;
                double s2 = 0.0;
                for (int a = 0; a < 20; ++a) s2 += piq[a] * et2[a];
                lam_star = _gpu_quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], log(fmax(s2, 1e-15)));
            } else if (g - 2 >= 0) {
                const double* etm = et + (size_t)(g - 2) * 20;
                double sm = 0.0;
                for (int a = 0; a < 20; ++a) sm += piq[a] * etm[a];
                lam_star = _gpu_quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], log(fmax(sm, 1e-15)));
            } else {
                lam_star = lam_grid[g - 1] + (-y0 / fmax(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1]);
            }
            break;
        } else {
            prev_m = s;
        }
    }
    out[k] = (float)(lam0 * fmin(1.0, fmax(0.05, lam_star / lam_ref)));
}

// 1 block of 320 threads per unique query window uq; handles ANY G (loops stride 16 in g)!
__global__ void __launch_bounds__(320) mgf_query_joint_cuda_kernel(
    int64_t UQ, int32_t G, const int32_t* __restrict__ uq_idx, const int32_t* __restrict__ uq_off,
    const int32_t* __restrict__ uq_len, const int64_t* __restrict__ q_offsets,
    const uint8_t* __restrict__ q_aa_flat, const uint8_t* __restrict__ q_3di_flat,
    const float* __restrict__ q_alpha_flat,
    const int8_t* __restrict__ q_prof_flat, int32_t has_prof, const float* __restrict__ q_bias_flat,
    int32_t has_tb, const double* __restrict__ Eqprof, const double* __restrict__ Em3,
    const double* __restrict__ aa_bg, const double* __restrict__ bg_3,
    const double* __restrict__ lam_grid, double al, int32_t is_protein,
    double exp25, double expm25,
    double* __restrict__ PI_Q, double* __restrict__ E_Q3, uint8_t* __restrict__ Q_OK,
    int64_t* __restrict__ q_starts_io, int32_t* __restrict__ q_lens_io
) {
    const int64_t uq = blockIdx.x;
    if (uq >= UQ) return;
    const int tid = threadIdx.x;
    const int g0 = tid / 20, c = tid % 20;
    const int64_t qs = q_offsets[uq_idx[uq]] + uq_off[uq];
    const int64_t Lq = uq_len[uq];
    if (Lq <= 0) { if (tid == 0) Q_OK[uq] = 0; return; }
    const double qb_mult = has_tb ? 0.5 : 1.0;
    [[maybe_unused]] const int64_t step_p = is_protein ? 1 : 3;

    // Phase-symmetric encoded-frame pooling: determine which reading frames {0,1,2} have neural 3Di predictions (sum q_alpha > 0).
    // When shadow-ORF pruning keeps 1 frame on a strand, reduces identically to that single active frame; when 2-3 frames are encoded
    // (intergenic contigs, short reads, frameshifts), pools all encoded frames symmetrically without biasing away from low-confidence frames!
    __shared__ int sh_ph_mask;
    __shared__ int sh_n_ph;
    if (tid == 0) {
        int mask = 1;
        int n_ph = 1;
        if (!is_protein) {
            mask = 0;
            if (q_alpha_flat != nullptr) {
                for (int ph = 0; ph < 3; ++ph) {
                    double s_al = 0.0;
                    for (int64_t pos = ph; pos < Lq; pos += 3) {
                        if (q_aa_flat[qs + pos] < 20) s_al += (double)q_alpha_flat[qs + pos];
                    }
                    if (s_al > 0.0) mask |= (1 << ph);
                }
            }
            if (mask == 0) mask = 7;
            n_ph = ((mask & 1) != 0) + ((mask & 2) != 0) + ((mask & 4) != 0);
        }
        sh_ph_mask = mask;
        sh_n_ph = n_ph;
        // Pack active phase mask into top 3 bits of q_lens_io (Lq <= 10^8 << 2^28) for tau_3di_seq_rho_cuda_kernel!
        if (q_starts_io != nullptr) q_starts_io[uq] = qs;
        if (q_lens_io != nullptr) q_lens_io[uq] = (int32_t)Lq | ((is_protein ? 0 : mask) << 28);
    }
    __syncthreads();
    const int ph_mask = sh_ph_mask;
    const double n_ph_d = (double)sh_n_ph;

    double eq3_acc[4] = {0.0, 0.0, 0.0, 0.0};
    double qa_cnt = 0.0;
    double n_q = 0.0;
    for (int64_t pos = 0; pos < Lq; ++pos) {
        if (!is_protein && ((ph_mask & (1 << (int)(pos % 3))) == 0)) continue;
        const int64_t p = qs + pos;
        const int qa_i = q_aa_flat[p];
        if (qa_i >= 20) continue;
        n_q += 1.0;
        if (g0 == 0 && qa_i == c) qa_cnt += 1.0;
        const double qb = qb_mult * (double)q_bias_flat[p];
        const int prof_idx = has_prof ? ((int)q_prof_flat[p * 20 + c] + 128) : 0;
        const int q3i = has_prof ? 0 : min(19, (int)(q_3di_flat[p] & 31u));
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int g = g0 + m * 16;
            if (g < G) {
                const double mult_qb = exp(-al * lam_grid[g] * qb);
                const double base_e = has_prof
                    ? __ldg(&Eqprof[(size_t)g * 256 + prof_idx])
                    : __ldg(&Em3[((size_t)g * 20 + q3i) * 20 + c]);
                double val = base_e * mult_qb;
                if (val > exp25) val = exp25;
                else if (val < expm25) val = expm25;
                eq3_acc[m] += val;
            }
        }
    }
    if (n_q <= 0.0) { if (tid == 0) Q_OK[uq] = 0; return; }
    const double l_eff_q = is_protein ? n_q : (n_q / n_ph_d);
    const double sq = sqrt(fmax(1.0, l_eff_q));
    const double bq = sq / (l_eff_q + sq);
    const double inv_n = (1.0 - bq) / n_q;
    if (g0 == 0) PI_Q[uq * 20 + c] = (1.0 - bq) * (qa_cnt / n_q) + bq * aa_bg[c];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int g = g0 + m * 16;
        if (g < G) E_Q3[(size_t)uq * G * 20 + (size_t)g * 20 + c] = inv_n * eq3_acc[m] + bq * bg_3[(size_t)g * 20 + c];
    }
    if (tid == 0) Q_OK[uq] = 1;
}

// 1 block of 320 threads per unique target u; handles ANY G (loops stride 16 in g)!
__global__ void __launch_bounds__(320) mgf_target_joint_cuda_kernel(
    int64_t UT, int32_t G, const int64_t* __restrict__ t_starts,
    const int32_t* __restrict__ t_lens, const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat, const uint16_t* __restrict__ t_rvq_flat, int32_t has_rvq,
    const uint8_t* __restrict__ t_bias_flat, int32_t has_tb,
    const double* __restrict__ Eb, const double* __restrict__ Er0,
    const double* __restrict__ Er1, const double* __restrict__ Er2,
    const double* __restrict__ Er3, const double* __restrict__ Etb,
    const double* __restrict__ bg_aa, const double* __restrict__ bg3,
    double exp25, double* __restrict__ E_Ta, double* __restrict__ P_T3
) {
    const int64_t u = blockIdx.x;
    if (u >= UT) return;
    const int tid = threadIdx.x;
    const int g0 = tid / 20, a = tid % 20;
    __shared__ uint8_t sh_ta[256], sh_t3[256], sh_tb[256];
    __shared__ uint16_t sh_rvq[256];

    const int64_t ts = t_starts[u];
    const int64_t te = ts + (int64_t)t_lens[u];
    double acc_a[4] = {0.0, 0.0, 0.0, 0.0};
    double acc_3[4] = {0.0, 0.0, 0.0, 0.0};
    double n_v = 0.0;

    for (int64_t j0 = ts; j0 < te; j0 += 256) {
        const int cnt = (int)min((int64_t)256, te - j0);
        for (int p = tid; p < cnt; p += blockDim.x) {
            sh_ta[p] = t_aa_flat[j0 + p];
            sh_t3[p] = t_3di_flat[j0 + p];
            if (has_rvq) sh_rvq[p] = t_rvq_flat[j0 + p];
            if (has_tb) sh_tb[p] = t_bias_flat[j0 + p];
        }
        __syncthreads();
        for (int k = 0; k < cnt; ++k) {
            const int ta = sh_ta[k];
            if (ta >= 20) continue;
            n_v += 1.0;
            const bool match3 = ((sh_t3[k] & 31u) == a);
            const int tbv = has_tb ? sh_tb[k] : 0;
            const uint16_t rc = has_rvq ? sh_rvq[k] : 0;
            const int r0 = rc & 15, r1 = (rc >> 4) & 15, r2 = (rc >> 8) & 15, r3 = (rc >> 12) & 15;
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int g = g0 + m * 16;
                if (g < G) {
                    if (match3) acc_3[m] += has_tb ? __ldg(&Etb[(size_t)g * 256 + tbv]) : 1.0;
                    if (has_rvq) {
                        const size_t tg = (size_t)((sh_t3[k] >> 5) & 7u) * (size_t)G + (size_t)g;
                        double prod = __ldg(&Eb[((size_t)g * 20 + ta) * 20 + a])
                                    * __ldg(&Er0[(tg * 16 + r0) * 20 + a])
                                    * __ldg(&Er1[(tg * 16 + r1) * 20 + a])
                                    * __ldg(&Er2[(tg * 16 + r2) * 20 + a])
                                    * __ldg(&Er3[(tg * 16 + r3) * 20 + a]);
                        if (prod > exp25) prod = exp25;
                        acc_a[m] += prod;
                    } else {
                        acc_a[m] += __ldg(&Eb[((size_t)g * 20 + ta) * 20 + a]);
                    }
                }
            }
        }
        __syncthreads();
    }
    const size_t base = (size_t)u * G * 20;
    if (n_v <= 0.0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int g = g0 + m * 16;
            if (g < G) { E_Ta[base + (size_t)g * 20 + a] = bg_aa[(size_t)g * 20 + a]; P_T3[base + (size_t)g * 20 + a] = bg3[a]; }
        }
    } else {
        const double st = sqrt(fmax(1.0, n_v));
        const double bt = st / (n_v + st);
        const double inv_n = (1.0 - bt) / n_v;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int g = g0 + m * 16;
            if (g < G) {
                E_Ta[base + (size_t)g * 20 + a] = inv_n * acc_a[m] + bt * bg_aa[(size_t)g * 20 + a];
                P_T3[base + (size_t)g * 20 + a] = inv_n * acc_3[m] + bt * bg3[a];
            }
        }
    }
}

__global__ void mgf_solve_joint_cuda_kernel(
    int64_t P, int32_t G, const int64_t* __restrict__ pair_q_inv,
    const int64_t* __restrict__ pair_t_inv, const double* __restrict__ PI_Q,
    const double* __restrict__ E_Q3, const uint8_t* __restrict__ Q_OK,
    const double* __restrict__ E_Ta, const double* __restrict__ P_T3,
    const double* __restrict__ lam_grid, double lam_ref,
    float* __restrict__ out_y3, double guard
) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= P) return;
    const int64_t uq = pair_q_inv[k];
    if (!Q_OK[uq]) { out_y3[k] = 1.0f; return; }
    const int64_t ut = pair_t_inv[k];
    const double* piq = PI_Q + (size_t)uq * 20;
    const double* eq3 = E_Q3 + (size_t)uq * G * 20;
    const double* eta = E_Ta + (size_t)ut * G * 20;
    const double* pt3 = P_T3 + (size_t)ut * G * 20;
    double lam_star = lam_grid[G - 1], prev_m = 0.0;
    for (int g = 0; g < G; ++g) {
        const size_t goff = (size_t)g * 20;
        double ma = 0.0, m3 = 0.0;
        for (int a = 0; a < 20; ++a) { ma += piq[a] * eta[goff + a]; m3 += eq3[goff + a] * pt3[goff + a]; }
        const double cur_m = ma * m3;
        if (guard > 0.0) {
            // A sparse stencil has the original first point, then a contiguous
            // bracket and an extra point for interpolation. Do not interpolate
            // over a gap or cross an unverified prefix. A negative result is a
            // request to replay this pair with the original full grid.
            if (g < 2 && !(cur_m < 1.0 - guard)) { out_y3[k] = -1.0f; return; }
            if (g == G - 1) break;
        }
        if (g == 0) {
            if (cur_m > 1.0) { lam_star = lam_grid[0] * 0.5; break; }
            prev_m = cur_m;
        } else if (cur_m > 1.0) {
            const double y0 = log(fmax(prev_m, 1e-15)), y1 = log(fmax(cur_m, 1e-15));
            if (g + 1 < G) {
                const size_t g2 = (size_t)(g + 1) * 20;
                double ma2 = 0.0, m32 = 0.0;
                for (int a = 0; a < 20; ++a) { ma2 += piq[a] * eta[g2 + a]; m32 += eq3[g2 + a] * pt3[g2 + a]; }
                lam_star = _gpu_quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g + 1], log(fmax(ma2 * m32, 1e-15)));
            } else if (g - 2 >= 0) {
                const size_t gm = (size_t)(g - 2) * 20;
                double ma2 = 0.0, m32 = 0.0;
                for (int a = 0; a < 20; ++a) { ma2 += piq[a] * eta[gm + a]; m32 += eq3[gm + a] * pt3[gm + a]; }
                lam_star = _gpu_quad_log_mgf_root(lam_grid[g - 1], y0, lam_grid[g], y1, lam_grid[g - 2], log(fmax(ma2 * m32, 1e-15)));
            } else {
                lam_star = lam_grid[g - 1] + (-y0 / fmax(1e-15, y1 - y0)) * (lam_grid[g] - lam_grid[g - 1]);
            }
            break;
        } else {
            prev_m = cur_m;
        }
    }
    out_y3[k] = (float)fmax(0.15, lam_star / lam_ref);
}

// Factored GPU Newey-West Bartlett tau_3di (1 thread per sequence -> 1 thread per pair)!
__global__ void tau_3di_seq_rho_cuda_kernel(
    int64_t N_seq, const int64_t* __restrict__ starts, const int32_t* __restrict__ lens,
    const uint8_t* __restrict__ s3_flat, int32_t step, int32_t kmax, double* __restrict__ out_rho
) {
    const int64_t u = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= N_seq) return;
    double* rho = out_rho + (size_t)u * kmax;
    for (int i = 0; i < kmax; ++i) rho[i] = 0.0;
    if (kmax <= 0) return;
    const int64_t st0 = starts[u];
    const uint32_t raw_l = (uint32_t)lens[u];
    const int ph_mask = (step > 1) ? (int)((raw_l >> 28) & 7u) : 1;
    const int64_t L0 = (int64_t)(raw_l & 0x0FFFFFFFu);
    const int eff_mask = (step > 1 && ph_mask == 0) ? 1 : ph_mask;
    const int max_ph = (step > 1) ? 3 : 1;
    int n_act_ph = 0;
    for (int ph = 0; ph < max_ph; ++ph) { if (eff_mask & (1 << ph)) n_act_ph++; }
    const double inv_act_ph = (n_act_ph > 0) ? (1.0 / (double)n_act_ph) : 1.0;
    for (int ph = 0; ph < max_ph; ++ph) {
        if ((eff_mask & (1 << ph)) == 0) continue;
        const int64_t L = L0 - ph;
        if (L <= 0) continue;
        const int64_t st = st0 + ph;
        const int64_t n_res = (step > 1) ? ((L + step - 1) / step) : L;
        if (n_res < 6) continue;
        double cnt[20];
        #pragma unroll
        for (int a = 0; a < 20; ++a) cnt[a] = 0.0;
        double n_v = 0.0;
        for (int64_t idx = 0; idx < n_res; ++idx) {
            const int v = s3_flat[st + idx * step] & 31u;
            if (v < 20) { cnt[v] += 1.0; n_v += 1.0; }
        }
        if (n_v < 6.0) continue;
        double p_rand = 0.0;
        for (int a = 0; a < 20; ++a) { const double pa = cnt[a] / n_v; p_rand += pa * pa; }
        const double denom = fmax(1e-6, 1.0 - p_rand);
        const int mk = (int)min((int64_t)kmax, n_res / 2);
        for (int lag = 1; lag <= mk; ++lag) {
            double m = 0.0, tot = 0.0;
            for (int64_t idx = 0; idx < n_res - lag; ++idx) {
                const int v1 = s3_flat[st + idx * step] & 31u;
                const int v2 = s3_flat[st + (idx + lag) * step] & 31u;
                if (v1 < 20 && v2 < 20) { tot += 1.0; if (v1 == v2) m += 1.0; }
            }
            if (tot >= 4.0) {
                const double r = (m / tot - p_rand) / denom;
                if (r > 0.0) rho[lag - 1] += r * inv_act_ph;
            }
        }
    }
}

__global__ void tau_3di_combine_cuda_kernel(
    int64_t P, int32_t kmax,
    const int64_t* __restrict__ pair_q_inv, const int64_t* __restrict__ pair_t_inv,
    const int32_t* __restrict__ q_nres, const int32_t* __restrict__ t_nres,
    const double* __restrict__ RQ, const double* __restrict__ RT,
    const float* __restrict__ y3, float* __restrict__ out_ratio
) {
    const int64_t k = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= P) return;
    const int64_t uq = pair_q_inv[k], ut = pair_t_inv[k];
    const int n_min = min(q_nres[uq], t_nres[ut]);
    double tau = 1.0;
    if (n_min >= 6) {
        const int kb = max(1, (int)(4.0 * pow((double)n_min / 100.0, 2.0 / 9.0)));
        const int mk = min(kb, kmax);
        const double* rq = RQ + (size_t)uq * kmax;
        const double* rt = RT + (size_t)ut * kmax;
        const double inv_kp1 = 1.0 / (double)(kb + 1);
        for (int lag = 0; lag < mk; ++lag) {
            const double w = 1.0 - (double)(lag + 1) * inv_kp1;
            tau += 2.0 * w * rq[lag] * rt[lag];
        }
    }
    const double yv = fmin(1.0, (double)y3[k]);
    out_ratio[k] = (float)(yv / sqrt(fmax(1.0, tau)));
}

// Check the same two moments as the host screen. The uploaded tables are
// calculated in host libm order, so all that moves is the accumulation loop.
__global__ void mgf_screen_kernel(
    int64_t P, int G, const int64_t* iq, const int64_t* it,
    const double* pi, const uint8_t* ok, const double* et,
    const double* limits, const double* need, double bound, uint8_t* retain
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const int64_t q = iq[i], t = it[i];
    bool keep = true;
    if (ok[q]) for (int g = 0; g < G; ++g) {
        if (need[i] > limits[g]) {
            double s = 0;
            #pragma unroll
            for (int a = 0; a < 20; ++a) s += pi[q*20+a] * et[(t*G+g)*20+a];
            if (s > bound) { keep = false; break; }
        }
    }
    retain[i] = keep;
}

extern "C" int parallax_cuda_evo_screen(
    int64_t P, int64_t UQ, int64_t UT, int G,
    const int64_t* iq, const int64_t* it,
    const int32_t* uq_idx, const int32_t* uq_off, const int32_t* uq_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat,
    const int64_t* uniq_t, const int64_t* t_offsets, const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat, int has_rvq,
    const double* Eb, const double* Er0, const double* Er1, const double* Er2, const double* Er3,
    const double* bg_mgf, const double* aa_bg, const double* limits, const double* need,
    double bound, int protein, double* pi, uint8_t* ok, double* et, uint8_t* retain, cudaStream_t stream
) {
    if (G != 2) return (int)cudaErrorInvalidValue;
    if (P <= 0 || UQ <= 0 || UT <= 0) return 0;
    mgf_query_evo_cuda_kernel<<<(UQ + 255) / 256, 256, 0, stream>>>(
        UQ, uq_idx, uq_off, uq_len, q_offsets, q_aa_flat, aa_bg, protein, pi, ok);
    mgf_target_evo_cuda_kernel<<<UT, 64, 0, stream>>>(
        UT, G, uniq_t, t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, has_rvq,
        Eb, Er0, Er1, Er2, Er3, bg_mgf, exp(25.), et);
    mgf_screen_kernel<<<(P + 255) / 256, 256, 0, stream>>>(
        P, G, iq, it, pi, ok, et, limits, need, bound, retain);
    return (int)cudaGetLastError();
}

extern "C" int parallax_cuda_evo_mgf_grid(
    int64_t P, int64_t UQ, int64_t UT, int32_t G,
    const int64_t* pair_q_inv, const int64_t* pair_t_inv,
    const int32_t* uq_idx, const int32_t* uq_off, const int32_t* uq_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat,
    const int64_t* uniq_t, const int64_t* t_offsets, const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat, int32_t has_rvq,
    const double* Eb, const double* Er0, const double* Er1, const double* Er2, const double* Er3,
    const double* bg_mgf, const double* aa_bg, const double* lam_grid,
    double lam_ref, double lam0, int32_t is_protein,
    double* PI_Q, uint8_t* Q_OK, double* E_T, float* out, cudaStream_t stream,
    double guard
) {
    if (P <= 0 || UQ <= 0 || UT <= 0 || G <= 0) return 0;
    const double exp25 = exp(25.0);
    mgf_query_evo_cuda_kernel<<<(unsigned)((UQ + 255) / 256), 256, 0, stream>>>(
        UQ, uq_idx, uq_off, uq_len, q_offsets, q_aa_flat, aa_bg, is_protein, PI_Q, Q_OK
    );
    mgf_target_evo_cuda_kernel<<<(unsigned)UT, (G < 11 ? 20*G : 220), 0, stream>>>(
        UT, G, uniq_t, t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, has_rvq,
        Eb, Er0, Er1, Er2, Er3, bg_mgf, exp25, E_T
    );
    mgf_solve_evo_cuda_kernel<<<(unsigned)((P + 255) / 256), 256, 0, stream>>>(
        P, G, pair_q_inv, pair_t_inv, PI_Q, Q_OK, E_T, lam_grid, lam_ref, lam0, out, guard
    );
    return (int)cudaGetLastError();
}

extern "C" int parallax_cuda_evo_mgf(
    int64_t P, int64_t UQ, int64_t UT, int32_t G,
    const int64_t* pair_q_inv, const int64_t* pair_t_inv,
    const int32_t* uq_idx, const int32_t* uq_off, const int32_t* uq_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat,
    const int64_t* uniq_t, const int64_t* t_offsets, const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat, int32_t has_rvq,
    const double* Eb, const double* Er0, const double* Er1, const double* Er2, const double* Er3,
    const double* bg_mgf, const double* aa_bg, const double* lam_grid,
    double lam_ref, double lam0, int32_t is_protein,
    double* PI_Q, uint8_t* Q_OK, double* E_T, float* out, cudaStream_t stream
) {
    return parallax_cuda_evo_mgf_grid(
        P, UQ, UT, G, pair_q_inv, pair_t_inv, uq_idx, uq_off, uq_len, q_offsets, q_aa_flat, uniq_t, t_offsets,
        t_aa_flat, t_3di_flat, t_rvq_flat, has_rvq, Eb, Er0, Er1, Er2, Er3, bg_mgf, aa_bg, lam_grid, lam_ref,
        lam0, is_protein, PI_Q, Q_OK, E_T, out, stream, 0.0
    );
}

extern "C" int parallax_cuda_joint_mgf_query(
    int64_t UQ, int32_t G,
    const int32_t* uq_idx, const int32_t* uq_off, const int32_t* uq_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat, const uint8_t* q_3di_flat,
    const float* q_alpha_flat,
    const int8_t* q_prof_flat, int32_t has_prof, const float* q_bias_flat, int32_t has_tb,
    const double* Eqprof, const double* Em3, const double* aa_bg, const double* bg_3,
    const double* lam_grid, double al, int32_t is_protein,
    double* PI_Q, double* E_Q3, uint8_t* Q_OK,
    int64_t* q_starts, int32_t* q_lens_3di, int32_t kmax, double* RQ,
    cudaStream_t stream
) {
    if (UQ <= 0 || G <= 0) return 0;
    mgf_query_joint_cuda_kernel<<<(unsigned)UQ, 320, 0, stream>>>(
        UQ, G, uq_idx, uq_off, uq_len, q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat,
        q_prof_flat, has_prof, q_bias_flat, has_tb, Eqprof, Em3, aa_bg, bg_3,
        lam_grid, al, is_protein, exp(25.0), exp(-25.0), PI_Q, E_Q3, Q_OK,
        q_starts, q_lens_3di
    );
    tau_3di_seq_rho_cuda_kernel<<<(unsigned)((UQ + 127) / 128), 128, 0, stream>>>(
        UQ, q_starts, q_lens_3di, q_3di_flat, is_protein ? 1 : 3, kmax, RQ
    );
    return (int)cudaGetLastError();
}

extern "C" int parallax_cuda_joint_mgf_tile_grid(
    int64_t P, int64_t UT, int32_t G, int32_t kmax,
    const int64_t* pair_q_inv, const int64_t* pair_t_inv,
    const double* PI_Q, const double* E_Q3, const uint8_t* Q_OK,
    const int32_t* q_nres, const double* RQ,
    const int64_t* uniq_t, const int64_t* t_offsets, const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat, int32_t has_rvq,
    const uint8_t* t_bias_flat, int32_t has_tb,
    const double* Eb, const double* Er0, const double* Er1, const double* Er2, const double* Er3,
    const double* Etb, const double* bg_aa, const double* bg3, const double* lam_grid,
    double lam_ref,
    double* E_Ta, double* P_T3, const int64_t* t_starts, const int32_t* t_lens,
    double* RT, float* tmp_y3, float* out_ratio, cudaStream_t stream,
    double guard
) {
    (void)uniq_t; (void)t_offsets;
    if (P <= 0 || UT <= 0 || G <= 0) return 0;
    mgf_target_joint_cuda_kernel<<<(unsigned)UT, (G < 16 ? 20*G : 320), 0, stream>>>(
        UT, G, t_starts, t_lens, t_aa_flat, t_3di_flat, t_rvq_flat, has_rvq,
        t_bias_flat, has_tb, Eb, Er0, Er1, Er2, Er3, Etb, bg_aa, bg3, exp(25.0), E_Ta, P_T3
    );
    mgf_solve_joint_cuda_kernel<<<(unsigned)((P + 255) / 256), 256, 0, stream>>>(
        P, G, pair_q_inv, pair_t_inv, PI_Q, E_Q3, Q_OK, E_Ta, P_T3, lam_grid, lam_ref, tmp_y3, guard
    );
    tau_3di_seq_rho_cuda_kernel<<<(unsigned)((UT + 127) / 128), 128, 0, stream>>>(
        UT, t_starts, t_lens, t_3di_flat, 1, kmax, RT
    );
    tau_3di_combine_cuda_kernel<<<(unsigned)((P + 255) / 256), 256, 0, stream>>>(
        P, kmax, pair_q_inv, pair_t_inv, q_nres, t_lens, RQ, RT, tmp_y3, out_ratio
    );
    return (int)cudaGetLastError();
}

extern "C" int parallax_cuda_joint_mgf_tile(
    int64_t P, int64_t UT, int32_t G, int32_t kmax,
    const int64_t* pair_q_inv, const int64_t* pair_t_inv,
    const double* PI_Q, const double* E_Q3, const uint8_t* Q_OK,
    const int32_t* q_nres, const double* RQ,
    const int64_t* uniq_t, const int64_t* t_offsets, const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat, int32_t has_rvq,
    const uint8_t* t_bias_flat, int32_t has_tb,
    const double* Eb, const double* Er0, const double* Er1, const double* Er2, const double* Er3,
    const double* Etb, const double* bg_aa, const double* bg3, const double* lam_grid,
    double lam_ref,
    double* E_Ta, double* P_T3, const int64_t* t_starts, const int32_t* t_lens,
    double* RT, float* tmp_y3, float* out_ratio, cudaStream_t stream
) {
    return parallax_cuda_joint_mgf_tile_grid(
        P, UT, G, kmax, pair_q_inv, pair_t_inv, PI_Q, E_Q3, Q_OK, q_nres, RQ, uniq_t, t_offsets, t_aa_flat,
        t_3di_flat, t_rvq_flat, has_rvq, t_bias_flat, has_tb, Eb, Er0, Er1, Er2, Er3, Etb, bg_aa, bg3, lam_grid,
        lam_ref, E_Ta, P_T3, t_starts, t_lens, RT, tmp_y3, out_ratio, stream, 0.0
    );
}


// Aligned 1024-coordinate bfloat16 RMS transform (sm_80+ bfloat16, one warp per row).
#if defined(PARALLAX_HAS_CUDA_BF16)
namespace {
using bf = __nv_bfloat16;
struct alignas(8) RmsPacket { bf a[4]; };

template<bool Ascending, int Width = 1024>
__global__ void rms1024(int rows, const RmsPacket* __restrict__ x,
                        const RmsPacket* __restrict__ gamma, RmsPacket* __restrict__ y,
                        float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= rows) return;
    constexpr int Steps = Width / (4 * 32);
    RmsPacket reg[Steps];
    const int64_t start = int64_t(row) * (Width / 4) + lane;
    float sums[4] = {};
    #pragma unroll
    for (int j = 0; j < Steps; ++j) {
        const RmsPacket v = x[start + j * 32];
        reg[j] = v;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float a = __bfloat162float(v.a[k]);
            sums[k] = __fadd_rn(sums[k], __fmul_rn(a, a));
        }
    }
    float s = sums[0];
    #pragma unroll
    for (int i = 1; i < 4; ++i) s = __fadd_rn(s, sums[i]);
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        const int d = Ascending ? step : 16 / step;
        s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, d));
    }
    s = __shfl_sync(0xffffffffu, s, 0);
    const float ms = __fmul_rn(s, 1.0f / Width);
    const float inv = rsqrtf(__fadd_rn(ms, eps));
    #pragma unroll
    for (int j = 0; j < Steps; ++j) {
        const RmsPacket w = gamma[lane + j * 32];
        const RmsPacket v = reg[j];
        RmsPacket norm;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const bf a = __float2bfloat16_rn(__fmul_rn(__bfloat162float(v.a[k]), inv));
            norm.a[k] = __float2bfloat16_rn(__fmul_rn(__bfloat162float(w.a[k]), __bfloat162float(a)));
        }
        y[start + j * 32] = norm;
    }
}
} // namespace
#endif

template<bool Ascending>
static int launch_rms(int rows, const void* px, const void* pg,
                      void* py, float eps, cudaStream_t stream) {
#if defined(PARALLAX_HAS_CUDA_BF16)
    if (rows < 16 || rows > (1 << 19) || !px || !pg || !py || px == py || pg == py ||
        !std::isfinite(eps) || eps <= 0.0f ||
        ((uintptr_t(px) | uintptr_t(pg) | uintptr_t(py)) & 7u)) {
        return int(cudaErrorInvalidValue);
    }
    constexpr int warps = 4;
    rms1024<Ascending><<<(rows + warps - 1) / warps, warps * 32, 0, stream>>>(
        rows, static_cast<const RmsPacket*>(px), static_cast<const RmsPacket*>(pg),
        static_cast<RmsPacket*>(py), eps);
    return int(cudaGetLastError());
#else
    (void)rows; (void)px; (void)pg; (void)py; (void)eps; (void)stream;
    return int(cudaErrorNotSupported);
#endif
}

extern "C" int parallax_cuda_rms1024(int rows, const void* px, const void* pg,
                                     void* py, float eps, cudaStream_t stream) {
    return launch_rms<false>(rows, px, pg, py, eps, stream);
}

extern "C" int parallax_cuda_rms1024_ascending(int rows, const void* px, const void* pg,
                                               void* py, float eps, cudaStream_t stream) {
    return launch_rms<true>(rows, px, pg, py, eps, stream);
}


// =============================================================================
// 11. GPU BOUNDING-BOX ALIGNED-COLUMN TRACEBACK (ITERATIVE 3DI PROFILES)
//     1 warp (32 lanes) per box, 4 warps/CTA, pooled HBM scratch (<= 256 MiB).
//     Exact FP32 Gotoh wavefront with scalar gap order and lane-0 walk.
//     Oversized boxes (Lq*(Lt+1) > bt_cap or Lt+1 > max_stride) set out_col_counts[k] = -1
//     for transparent CPU fallback via fsw3_trace_box_columns_batch_cpp.
// =============================================================================
template <int QS_STEP, bool HAS_PROF>
__global__ void __launch_bounds__(128) fsw3_trace_box_columns_cuda_kernel(
    int32_t P,
    const int32_t* __restrict__ pair_q_idx, const int32_t* __restrict__ pair_t_idx,
    const int32_t* __restrict__ pair_q_off, const int32_t* __restrict__ pair_q_len,
    const int32_t* __restrict__ pair_t_off, const int32_t* __restrict__ pair_t_len,
    const int64_t* __restrict__ q_offsets, const uint8_t* __restrict__ q_aa_flat,
    const uint8_t* __restrict__ q_3di_flat, const float* __restrict__ q_alpha_flat,
    const float* __restrict__ q_bias_flat,
    const int64_t* __restrict__ t_offsets, const uint8_t* __restrict__ t_aa_flat,
    const uint8_t* __restrict__ t_3di_flat, const uint16_t* __restrict__ t_rvq_flat,
    const uint8_t* __restrict__ t_bias_flat,
    float go, float ge, float fs, float stop_pen,
    const int8_t* __restrict__ q_3di_prof_flat,
    float* __restrict__ ring_pool, int32_t max_stride,
    uint8_t* __restrict__ bt_pool, int64_t bt_cap,
    int32_t* __restrict__ cursor,
    const int64_t* __restrict__ out_col_offsets,
    int32_t* __restrict__ out_col_counts,
    int32_t* __restrict__ out_q_pos,
    int32_t* __restrict__ out_t_pos,
    _CudaTokV2Ctx tok_ctx
) {
    __shared__ float sh_rvq[20 * 65], sh_b62[20 * 20], sh_m3di[20 * 20];
    for (int idx = threadIdx.x; idx < 20 * 64; idx += blockDim.x) sh_rvq[idx + idx / 64] = c_rvq_T[idx];
    for (int idx = threadIdx.x; idx < 400; idx += blockDim.x) {
        sh_b62[idx] = c_b62_T[idx];
        sh_m3di[idx] = c_m3di[idx];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int64_t w_id = (int64_t)blockIdx.x * 4 + wid;
    const bool has_tb = (t_bias_flat != nullptr);
    float* ring = ring_pool + w_id * (int64_t)16 * (int64_t)max_stride;
    uint8_t* bt = bt_pool + w_id * bt_cap;

    while (true) {
        int32_t k = (lane == 0) ? atomicAdd(cursor, 1) : 0;
        k = __shfl_sync(0xffffffffu, k, 0);
        if (k >= P) break;

        const int32_t qi = pair_q_idx[k], ti = pair_t_idx[k];
        const int32_t qb0 = pair_q_off[k], Lq = pair_q_len[k];
        const int32_t tb0 = pair_t_off[k], Lt = pair_t_len[k];
        const int64_t o0 = out_col_offsets[k];
        const int64_t cap = out_col_offsets[k + 1] - o0;
        if (qi < 0 || ti < 0 || qb0 < 0 || tb0 < 0 || Lq < QS_STEP || Lt < 1 || cap <= 0) {
            if (lane == 0) out_col_counts[k] = 0;
            continue;
        }
        const int64_t q_base = q_offsets[qi], q_lim = q_offsets[qi + 1];
        const int64_t t_base = t_offsets[ti], t_lim = t_offsets[ti + 1];
        if (q_base + (int64_t)qb0 + (int64_t)Lq > q_lim || t_base + (int64_t)tb0 + (int64_t)Lt > t_lim) {
            if (lane == 0) out_col_counts[k] = 0;
            continue;
        }
        const int64_t stride = (int64_t)Lt + 1;
        if (stride > (int64_t)max_stride || (int64_t)Lq * stride > bt_cap) {
            if (lane == 0) out_col_counts[k] = -1;
            continue;
        }

        const int64_t qs = q_base + qb0;
        const int64_t ts = t_base + tb0;

        // Advance one column per lane on a wavefront of 32 query rows. A
        // lane's left gap stays in a register. The row above it advances one
        // tick earlier; passing its last four scores to the next lane suffices
        // for both the protein step and the translated 2/3/4 recurrence.
        // Alternating border buffers prevent a later stripe from overwriting
        // any live read, even on independently scheduled lanes.
        constexpr int S = QS_STEP;
        constexpr int D = S == 1 ? 1 : 4;
        constexpr float neg = -1e9f;
        constexpr unsigned mask = 0xffffffffu;
        float my_best = 0.f;
        int32_t my_bi = 0, my_bj = 0;
        for (int row = 0; row < Lq; row += 32) {
            const int rows = min(32, Lq - row);
            const int i = row + lane;
            const int64_t qp = qs + (lane < rows ? i : 0);
            const int aa = q_aa_flat[qp];
            const float alpha = q_alpha_flat[qp], bias = q_bias_flat[qp];
            const bool sym_bx = (tok_ctx.q_dm_i8 != nullptr && tok_ctx.q_dp_i8 != nullptr);
            int qdp_bx[5] = {0, 0, 0, 0, 0};
            if (sym_bx && aa < 20) {
                const int32_t* qw = reinterpret_cast<const int32_t*>(tok_ctx.q_dp_i8 + qp * 20);
                #pragma unroll
                for (int g4 = 0; g4 < 5; ++g4) qdp_bx[g4] = __ldg(qw + g4);
            }
            const int q3 = q_3di_flat[qp] & 31;
            float h = 0.f, e = neg, ins = neg;
            float prev[D], gaps[S];
            #pragma unroll
            for (int a = 0; a < D; ++a) prev[a] = 0.f;
            #pragma unroll
            for (int a = 0; a < S; ++a) gaps[a] = neg;
            float* in = ring + ((row / 32) & 1) * (8 * stride);
            float* out = ring + (1 - ((row / 32) & 1)) * (8 * stride);
            for (int u = 0; u < Lt + rows - 1; ++u) {
                const int j = u - lane;
                const bool live = lane < rows && (unsigned)j < (unsigned)Lt;
                float up[D], ig[S];
                #pragma unroll
                for (int a = 0; a < D; ++a) {
                    up[a] = __shfl_up_sync(mask, a ? prev[a-1] : h, 1);
                    if (!lane) up[a] = (row && live) ? in[8*j+a] : 0.f;
                }
                #pragma unroll
                for (int a = 0; a < S; ++a) {
                    ig[a] = __shfl_up_sync(mask, a ? gaps[a-1] : ins, 1);
                    if (!lane) ig[a] = (row && live) ? in[8*j+4+a] : neg;
                }
                if (!live) continue;
                const int64_t tp = ts + j;
                const int ta = t_aa_flat[tp];
                float sub = (aa == 20 || ta == 20) ? stop_pen : -0.25f;
                if (aa < 20 && ta < 20) {
                    const uint16_t rv = t_rvq_flat[tp];
                    const int t3 = t_3di_flat[tp], conf = t3 >> 5, sym = t3 & 31;
                    const int r0_b = rv & 15, r1_b = 16 + ((rv >> 4) & 15), r2_b = 32 + ((rv >> 8) & 15), r3_b = 48 + (rv >> 12);
                    const float rg_b = c_rvq_conf[conf];
                    const float* code = sh_rvq + aa * 65;
                    const float dm_qa = rg_b * (code[r0_b] + code[r1_b] + code[r2_b] + code[r3_b]);
                    if (sym_bx) {
                        int32_t cov_b = 0;
                        #pragma unroll
                        for (int g4 = 0; g4 < 5; ++g4) {
                            uint32_t pk_m = 0;
                            #pragma unroll
                            for (int b4 = 0; b4 < 4; ++b4) {
                                const float* cx = sh_rvq + (g4 * 4 + b4) * 65;
                                const float dmx = rg_b * (cx[r0_b] + cx[r1_b] + cx[r2_b] + cx[r3_b]);
                                const uint32_t mb = (uint32_t)(uint8_t)(int8_t)__float2int_rn(fminf(127.0f, fmaxf(-127.0f, dmx * 32.0f)));
                                pk_m |= (mb << (b4 * 8));
                            }
                            cov_b = _dp4a_s8((int)pk_m, qdp_bx[g4], cov_b);
                        }
                        sub = ((sh_b62[aa * 20 + ta] + dm_qa) + (float)__ldg(tok_ctx.q_dm_i8 + qp * 20 + ta) * 0.03125f) + (float)cov_b * (1.0f / 4064.0f);
                    } else {
                        sub = sh_b62[aa * 20 + ta] + dm_qa;
                    }
                    const float w = fminf(1.f, alpha*c_tconf_sqrt[conf]);
                    if (w > 0.f) {
                        float structural = 0.f;
                        if constexpr (HAS_PROF) {
                            if (sym < 20) structural = q_3di_prof_flat[20*qp+sym] * .0625f;
                        } else if (sym < 20 && q3 < 20) structural = sh_m3di[q3*20+sym];
                        const float b = has_tb ? .5f * (bias + .02f*t_bias_flat[tp]) : bias;
                        float s_str = structural - b;
                        if constexpr (HAS_PROF) {
                            if (tok_ctx.enabled) {
                                s_str = _eval_tok_v2_lut(tok_ctx, qp, tp, conf, b, q_3di_prof_flat);
                            }
                        }
                        sub = (1.f-w)*sub + w*s_str;
                    }
                }
                // Preserve the scalar comparison order, including gap-open
                // ties. No closed-form floating point gap prefix is used.
                float parent = prev[S-1];
                uint8_t src = 1;
                if constexpr (S == 3) {
                    if (i >= 2 && prev[1]-fs > parent) { parent = prev[1]-fs; src = 2; }
                    if (i >= 4 && prev[3]-fs > parent) { parent = prev[3]-fs; src = 3; }
                }
                const float m = parent + sub;
                const float io = i >= S ? up[S-1] - go : neg;
                const float ie = i >= S ? ig[S-1] - ge : neg;
                const float eo = h-go, ee = e-ge;
                ins = ie > io ? ie : io;
                e = ee > eo ? ee : eo;
                h = 0.f;
                uint8_t cd = 0;
                if (m > h) { h = m; cd = src; }
                if (e > h) { h = e; cd = 4; }
                if (ins > h) { h = ins; cd = 5; }
                // Skew each row by its lane: fixed u has contiguous writes.
                // For any lane this is a cyclic permutation of the Lt cells.
                const int tile = u < Lt ? u : u % Lt;
                bt[(int64_t)row*Lt + tile*rows + lane] = cd | (ee > eo ? 8 : 0) | (ie > io ? 16 : 0);
                if (h > my_best) { my_best = h; my_bi = i; my_bj = j+1; }
                if (lane == 31 && row+32 < Lq) {
                    #pragma unroll
                    for (int a = 0; a < D; ++a) out[8*j+a] = a ? up[a-1] : h;
                    #pragma unroll
                    for (int a = 0; a < S; ++a) out[8*j+4+a] = a ? ig[a-1] : ins;
                }
                #pragma unroll
                for (int a = 0; a < D; ++a) prev[a] = up[a];
                #pragma unroll
                for (int a = 0; a < S; ++a) gaps[a] = ig[a];
            }
            __syncwarp();
        }
        // Exact deterministic warp-max reduction matching row-major strict '>' tie-breaking
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            float ob = __shfl_down_sync(0xffffffffu, my_best, d);
            int32_t oi = __shfl_down_sync(0xffffffffu, my_bi, d);
            int32_t oj = __shfl_down_sync(0xffffffffu, my_bj, d);
            if (ob > my_best || (ob == my_best && ob > 0.0f && (oi < my_bi || (oi == my_bi && oj < my_bj)))) {
                my_best = ob; my_bi = oi; my_bj = oj;
            }
        }

        if (lane == 0) {
            if (my_best <= 0.0f || my_bj == 0) {
                out_col_counts[k] = 0;
            } else {
                int32_t ci = my_bi, cj = my_bj, state = 0;
                int32_t n_col = 0;
                int32_t* oq = out_q_pos + o0;
                int32_t* ot = out_t_pos + o0;
                while (ci >= 0 && cj >= 1) {
                    const int first = ci & ~31, slot = ci & 31;
                    const int tile = (cj - 1 + slot) % Lt;
                    const uint8_t packed = bt[(int64_t)first*Lt + tile*min(32, Lq-first) + slot];
                    if (state == 0) {
                        const uint8_t code = packed & 0x07u;
                        if (code == 0u) break;
                        if (code <= 3u) {
                            if ((int64_t)n_col < cap) {
                                oq[n_col] = qb0 + ci;
                                ot[n_col] = tb0 + (cj - 1);
                                ++n_col;
                            }
                            const int32_t step_i = (code == 1u) ? QS_STEP : ((code == 2u) ? 2 : 4);
                            if (ci < step_i || cj == 1) break;
                            ci -= step_i; --cj;
                        } else if (code == 4u) {
                            state = 4;
                        } else {
                            state = 5;
                        }
                    } else if (state == 4) {
                        const bool keep_e = (packed & 0x08u) != 0;
                        if (cj <= 1) break;
                        --cj;
                        state = keep_e ? 4 : 0;
                    } else {
                        const bool keep_i = (packed & 0x10u) != 0;
                        if (ci < QS_STEP) break;
                        ci -= QS_STEP;
                        state = keep_i ? 5 : 0;
                    }
                }
                // Reverse in-place to ascending alignment order!
                for (int32_t a = 0, b = n_col - 1; a < b; ++a, --b) {
                    int32_t tq = oq[a]; oq[a] = oq[b]; oq[b] = tq;
                    int32_t tt = ot[a]; ot[a] = ot[b]; ot[b] = tt;
                }
                out_col_counts[k] = n_col;
            }
        }
        __syncwarp();
    }
}

extern "C" int parallax_cuda_has_column_tape(){ return 1; }

extern "C" int parallax_cuda_trace_box_columns(
    int32_t P,
    const int32_t* pair_q_idx, const int32_t* pair_t_idx,
    const int32_t* pair_q_off, const int32_t* pair_q_len,
    const int32_t* pair_t_off, const int32_t* pair_t_len,
    const int64_t* q_offsets, const uint8_t* q_aa_flat,
    const uint8_t* q_3di_flat, const float* q_alpha_flat, const float* q_bias_flat,
    const int64_t* t_offsets, const uint8_t* t_aa_flat,
    const uint8_t* t_3di_flat, const uint16_t* t_rvq_flat, const uint8_t* t_bias_flat,
    float go, float ge, float fs, float stop_pen, int32_t q_stride,
    const int8_t* q_3di_prof_flat,
    int32_t n_blocks, float* ring_pool, int32_t max_stride,
    uint8_t* bt_pool, int64_t bt_cap, int32_t* cursor,
    const int64_t* out_col_offsets, int32_t* out_col_counts,
    int32_t* out_q_pos, int32_t* out_t_pos,
    cudaStream_t stream, const _CudaTokV2Ctx* tok_ctx_host
) {
    if (P <= 0) return 0;
    const auto err0 = cudaMemsetAsync(cursor, 0, sizeof(int32_t), stream);
    if (err0 != cudaSuccess) return (int)err0;
    const _CudaTokV2Ctx tok_ctx = _copy_tok_ctx(tok_ctx_host);
    const bool has_prof = (q_3di_prof_flat != nullptr);
    if(has_prof && tok_ctx.enabled==(q_stride==1?4:6)){
        if(bt_cap<=0 || bt_cap%alignof(float2) || !bt_pool || go<ge || ge<=0 || fs<0 || stop_pen>0)
            return int(cudaErrorInvalidValue);
        const DirectionTape tape{bt_pool,nullptr,0,0,out_col_counts,bt_cap,
                                pair_t_off,pair_t_len,out_col_offsets,out_q_pos,out_t_pos};
        #define COLUMNS(S) fsw3_systolic_kernel<true,S,true,true,true,true><<<n_blocks*2,64,0,stream>>>( \
            P,pair_q_idx,pair_t_idx,pair_q_off,pair_q_len,q_offsets,q_aa_flat,q_3di_flat, \
            q_alpha_flat,q_bias_flat,t_offsets,t_aa_flat,t_3di_flat,t_rvq_flat,t_bias_flat, \
            nullptr,0,cursor,go,ge,fs,stop_pen,go,ge,fs,0,q_3di_prof_flat,nullptr,nullptr,tok_ctx,tape)
        if(q_stride==1){ COLUMNS(1); }else{ COLUMNS(3); }
        #undef COLUMNS
        return int(cudaGetLastError());
    }
    if (q_stride == 1) {
        if (has_prof) {
            fsw3_trace_box_columns_cuda_kernel<1, true><<<n_blocks, 128, 0, stream>>>(
                P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, pair_t_off, pair_t_len,
                q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
                t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
                go, ge, fs, stop_pen, q_3di_prof_flat,
                ring_pool, max_stride, bt_pool, bt_cap, cursor,
                out_col_offsets, out_col_counts, out_q_pos, out_t_pos, tok_ctx
            );
        } else {
            fsw3_trace_box_columns_cuda_kernel<1, false><<<n_blocks, 128, 0, stream>>>(
                P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, pair_t_off, pair_t_len,
                q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
                t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
                go, ge, fs, stop_pen, q_3di_prof_flat,
                ring_pool, max_stride, bt_pool, bt_cap, cursor,
                out_col_offsets, out_col_counts, out_q_pos, out_t_pos, tok_ctx
            );
        }
    } else {
        if (has_prof) {
            fsw3_trace_box_columns_cuda_kernel<3, true><<<n_blocks, 128, 0, stream>>>(
                P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, pair_t_off, pair_t_len,
                q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
                t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
                go, ge, fs, stop_pen, q_3di_prof_flat,
                ring_pool, max_stride, bt_pool, bt_cap, cursor,
                out_col_offsets, out_col_counts, out_q_pos, out_t_pos, tok_ctx
            );
        } else {
            fsw3_trace_box_columns_cuda_kernel<3, false><<<n_blocks, 128, 0, stream>>>(
                P, pair_q_idx, pair_t_idx, pair_q_off, pair_q_len, pair_t_off, pair_t_len,
                q_offsets, q_aa_flat, q_3di_flat, q_alpha_flat, q_bias_flat,
                t_offsets, t_aa_flat, t_3di_flat, t_rvq_flat, t_bias_flat,
                go, ge, fs, stop_pen, q_3di_prof_flat,
                ring_pool, max_stride, bt_pool, bt_cap, cursor,
                out_col_offsets, out_col_counts, out_q_pos, out_t_pos, tok_ctx
            );
        }
    }
    return (int)cudaGetLastError();
}

// The contiguous row reduction for float4-aligned embeddings is a warp over
// four accumulators per lane. Read rows by ID instead of materializing two
// copies of every embedding and their elementwise product.
namespace {
__device__ __forceinline__ float fold_dot(const float4* q, const float4* t, int n4) {
    float4 s = make_float4(0, 0, 0, 0);
    for (int i = threadIdx.x & 31; i < n4; i += 32) {
        const float4 a = q[i], b = t[i];
        s.x += a.x * b.x; s.y += a.y * b.y;
        s.z += a.z * b.z; s.w += a.w * b.w;
    }
    float x = s.x + s.y + s.z + s.w;
    #pragma unroll
    for (int i = 16; i; i /= 2) x += __shfl_down_sync(0xffffffffu, x, i);
    return fminf(1.f, fmaxf(-1.f, x));
}

__global__ void fold_pairs(int64_t count, int n4, int frames,
    const int32_t* qi, const int32_t* ti, const float4* q, const uint8_t* valid,
    const float4* t, const float4* sub, const uint8_t* sub_valid,
    const int64_t* q_off, const int64_t* p_off, float* dots, uint8_t* chosen
) {
    const int64_t p = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (p >= count) return;
    const float4* v = t + (int64_t)ti[p] * n4;
    const int64_t i = qi[p];
    for (int f = 0; f < frames; ++f) {
        const int64_t k = i * frames + f;
        const float x = valid[k] ? fold_dot(q + k * n4, v, n4) : -2.f;
        if (!(threadIdx.x & 31)) dots[p * (int64_t)frames + f] = x;
    }
    if (!(threadIdx.x & 31)) chosen[p] = 0;
    if (!sub) return;
    const int64_t sub_base = count * (int64_t)frames;
    for (int64_t j = q_off[i]; j < q_off[i+1]; ++j) {
        const float x = sub_valid[j] ? fold_dot(sub + j*n4, v, n4) : 0.f;
        if (!(threadIdx.x & 31)) dots[sub_base + p_off[p] + j - q_off[i]] = x;
    }
}

// The same continued fraction, in the same order, as _cf_betacf_scalar.
__device__ inline double fold_safe(double x) { return fabs(x) < 1e-30 ? 1e-30 : x; }
__device__ inline double fold_cf(double a, double b, double x) {
    const double ab = a + b, ap = a + 1., am = a - 1.;
    double c = 1., d = 1. / fold_safe(1. - ab*x/ap), h = d;
    #pragma unroll 1
    for (int m = 1; m < 80; ++m) {
        const double k = 2.*m;
        double v = m*(b-m)*x/((am+k)*(a+k));
        d = 1. / fold_safe(1. + v*d); c = fold_safe(1. + v/c); h *= d*c;
        v = -(a+m)*(ab+m)*x/((a+k)*(ap+k));
        d = 1. / fold_safe(1. + v*d); c = fold_safe(1. + v/c); h *= d*c;
    }
    return h;
}

// The CPU and GPU use the same operation order, with precise division
// and no FMA contraction. Keep the platform log/exp on the CPU.
__global__ void fold_fractions(int n,const double* input,double nu,double scale,double* cf){
    const int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const double z=input[i];
    if(z<=0.){cf[i]=0.;return;}
    const double a=.5*nu,b=.5,u=z/scale,v=u*u,x=nu/(nu+v);
    cf[i]=(x<(a+1.)/(a+b+2.))?fold_cf(a,b,x):fold_cf(b,a,fmax(1e-300,v/(nu+v)));
}

struct FoldLaw { double mu, sigma, nu, scale, beta, cal; };
__device__ inline double fold_nats(float cos, double ql, double tl, double cf, FoldLaw law) {
    const double z = ((double)cos - law.mu) / law.sigma;
    if (z <= 0.) return 0.;
    const double nu = law.nu, a = .5*nu, b = .5, u = z / law.scale, s = u*u;
    const double x = nu / (nu + s), y = fmax(1e-300, s/(nu+s));
    const double lx = -log1p(s / nu);
    double nats;
    if (x < (a+1.)/(a+b+2.)) {
        double l = a*lx + b*log(y) - law.beta + log(fmax(1e-300, fold_cf(a,b,x) / a));
        nats = fmax(0., -l);
    } else {
        double p = exp(b*log(y) + a*lx - law.beta) * (fold_cf(b,a,y) / b);
        nats = fmax(0., -log1p(-fmin(1.-1e-16, fmax(0.,p))));
    }
    const double rho = sqrt(fmin(ql, tl) / fmax(ql, tl));
    return (rho * fmin(1., fmax(0.,cf)/law.cal)) * nats;
}

__global__ void fold_calibrate(int64_t count, int frames, const int32_t* qi, const int32_t* ti,
    const int32_t* q_length, const int64_t* t_length, const double* conf,
    const int64_t* q_off, const int64_t* p_off, const double* length_sub, const double* conf_sub,
    const float* dots, const uint8_t* chosen, FoldLaw law, double* score
) {
    const int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= count) return;
    const int64_t i = qi[p];
    (void)chosen;
    const double ql = fmax(1., (double)q_length[p] / frames), tl = fmax(1., (double)t_length[ti[p]]);
    double v = 0.;
    for (int f = 0; f < frames; ++f) {
        const float df = dots[p * (int64_t)frames + f];
        if (df > -1.5f) {
            const double cf = conf ? conf[i * (int64_t)frames + f] : law.cal;
            v = fmax(v, fold_nats(df, ql, tl, cf, law));
        }
    }
    if (q_off && q_off[i] < q_off[i+1]) {
        const int64_t sub_base = count * (int64_t)frames;
        for (int64_t j = q_off[i]; j < q_off[i+1]; ++j) {
            const float sub = dots[sub_base + p_off[p] + j - q_off[i]];
            v = fmax(v, fold_nats(sub, fmax(1.,length_sub[j]), tl, conf_sub[j], law));
        }
        v = fmax(0., v - log(1. + (double)(q_off[i+1] - q_off[i])));
    }
    score[p] = v;
}
}

extern "C" int parallax_cuda_fold_cf(int n,const double* z,double nu,double scale,double* cf,cudaStream_t stream){
    if(n<=0)return int(cudaErrorInvalidValue);
    fold_fractions<<<(int64_t(n)+255)/256,256,0,stream>>>(n,z,nu,scale,cf);
    return int(cudaGetLastError());
}

extern "C" int parallax_cuda_fold_pairs(int64_t count, int width, int frames,
    const int32_t* qi, const int32_t* ti, const int32_t* q_length, const int64_t* t_length,
    const float4* q, const uint8_t* valid, const float4* t, const double* conf,
    const float4* sub, const uint8_t* sub_valid, const double* length_sub, const double* conf_sub,
    const int64_t* q_off, const int64_t* p_off,
    double mu, double sigma, double nu, double scale, double beta, double cal,
    float* dots, uint8_t* chosen, double* score, cudaStream_t stream
) {
    if (count <= 0 || width <= 0 || width % 128 || (frames != 1 && frames != 3))
        return (int)cudaErrorInvalidValue;
    fold_pairs<<<(count+7)/8,256,0,stream>>>(count,width/4,frames,qi,ti,q,valid,t,
        sub,sub_valid,q_off,p_off,dots,chosen);
    FoldLaw law{mu,sigma,nu,scale,beta,cal};
    fold_calibrate<<<(count+255)/256,256,0,stream>>>(count,frames,qi,ti,q_length,t_length,conf,
        q_off,p_off,length_sub,conf_sub,dots,chosen,law,score);
    return (int)cudaGetLastError();
}

// Copy each disjoint span directly from the completed box to its profile.
// Rows that didn't fit the box workspace (negative count) stay on the host.
__global__ void pack_profile_kernel(
    int n, const int* target, const int64_t* src, const int* counts, const int64_t* dst,
    const int* q, const int* t, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* state, const float* confidence,
    int* qp, uint8_t* ta, uint8_t* ts, float* tc, int* bad
) {
    const int i = blockIdx.x;
    if (i >= n || counts[i] <= 0) return;
    const int64_t begin = offsets[target[i]], end = offsets[target[i]+1];
    for (int k = threadIdx.x; k < counts[i]; k += blockDim.x) {
        const int64_t a = src[i]+k, b = dst[i]+k, pos = begin+t[a];
        if (pos < begin || pos >= end) { atomicExch(bad, 1); return; }
        const uint8_t v = state[pos];
        qp[b] = q[a]; ta[b] = aa[pos]; ts[b] = v & 31; tc[b] = confidence[v >> 5];
    }
}

extern "C" int parallax_cuda_pack_profile(
    int n, const int* target, const int64_t* src, const int* counts, const int64_t* dst,
    const int* q, const int* t, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* state, const float* confidence,
    int* qp, uint8_t* ta, uint8_t* ts, float* tc, int* bad, cudaStream_t stream
) {
    if (n <= 0) return 0;
    pack_profile_kernel<<<n, 128, 0, stream>>>(n, target, src, counts, dst, q, t,
        offsets, aa, state, confidence, qp, ta, ts, tc, bad);
    return (int)cudaGetLastError();
}

namespace parallax_rows {
using Word = uint64_t;
__device__ __constant__ Word iv[8] = {
    0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};
__device__ __constant__ uint8_t sigma[10][16] = {
    { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15},
    {14,10, 4, 8, 9,15,13, 6, 1,12, 0, 2,11, 7, 5, 3},
    {11, 8,12, 0, 5, 2,15,13,10,14, 3, 6, 7, 1, 9, 4},
    { 7, 9, 3, 1,13,12,11,14, 2, 6, 5,10, 4, 0,15, 8},
    { 9, 0, 5, 7, 2, 4,10,15,14, 1,11,12, 6, 8, 3,13},
    { 2,12, 6,10, 0,11, 8, 3, 4,13, 7, 5,15,14, 1, 9},
    {12, 5, 1,15,14,13, 4,10, 0, 7, 6, 3, 9, 2, 8,11},
    {13,11, 7,14,12, 1, 3, 9, 5, 0,15, 4, 8, 6, 2,10},
    { 6,15,14, 9,11, 3, 0, 8,12, 2,13, 7, 1, 4,10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5,15,11, 9,14, 3,12,13, 0},
};

__device__ __forceinline__ Word rotr(Word x, int count) {
    return (x >> count) | (x << (64 - count));
}

__device__ __forceinline__ void G(Word& a, Word& b, Word& c, Word& d, Word x, Word y) {
    a += b + x; d = rotr(d ^ a, 32); c += d; b = rotr(b ^ c, 24);
    a += b + y; d = rotr(d ^ a, 16); c += d; b = rotr(b ^ c, 63);
}

__device__ __forceinline__ Word mix(Word x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void identify(int n, const int64_t* offsets, const uint8_t* aa, Word* out) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Word start = offsets[i], len = offsets[i + 1] - start;
    Word h0 = 0xcbf29ce484222325ULL ^ mix(len);
    Word h1 = 0x84222325cbf29ce4ULL ^ mix(len * 0x9e3779b97f4a7c15ULL + 1ULL);
    Word h[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) h[j] = iv[j];
    h[0] ^= 0x01010008u;
    Word p = 0;
    do {
        Word x[16], a[16];
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            Word lane = 0;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (p < len) {
                    Word v = aa[start + p]; lane |= v << (8 * b);
                    h0 = (h0 ^ v) * 0x100000001b3ULL;
                    h1 = mix(h1 ^ (v + p * 0x517cc1b727220a95ULL));
                    ++p;
                }
            }
            x[j] = lane;
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) { a[j] = h[j]; a[j + 8] = iv[j]; }
        a[12] ^= p;
        if (p == len) a[14] = ~a[14];
        #pragma unroll 1
        for (int r = 0; r < 12; ++r) {
            const uint8_t* s = sigma[r % 10];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                G(a[j], a[j+4], a[j+8], a[j+12], x[s[2*j]], x[s[2*j+1]]);
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                G(a[j], a[4+(j+1)%4], a[8+(j+2)%4], a[12+(j+3)%4], x[s[8+2*j]], x[s[9+2*j]]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) h[j] ^= a[j] ^ a[j+8];
    } while (p < len);
    out[i] = h[0];
    out[i + n] = mix(h0 ^ len);
    out[i + 2LL*n] = mix(h1 ^ (len << 1));
}
} // namespace parallax_rows

extern "C" int parallax_cuda_row_keys(int n, const int64_t* offsets,
        const uint8_t* aa, uint64_t* keys, cudaStream_t stream) {
    if (n < 0) return (int)cudaErrorInvalidValue;
    if (!n) return 0;
    parallax_rows::identify<<<(n - 1) / 128 + 1, 128, 0, stream>>>(n, offsets, aa, keys);
    return (int)cudaGetLastError();
}

namespace posting_runs {

__global__ void mark(int n, const int64_t* off, const uint8_t* aa, const uint8_t* state,
                     const uint8_t* bias, uint8_t* flags) {
    const int row = int((int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / warpSize);
    const int lane = threadIdx.x % warpSize;
    if (row >= n) return;
    if (row == 0) { if (!lane) flags[0] = flags[n] = 1; return; }
    const int64_t p = off[row-1], q = off[row], length = off[row+1] - q;
    bool same = length == q - p;
    if (same) {
        for (int64_t j = lane; j < length; j += warpSize) {
            if (aa[p+j] != aa[q+j] || state[p+j] != state[q+j] ||
                    (bias && bias[p+j] != bias[q+j])) {
                same = false;
                break;
            }
        }
    }
    const int duplicate = __all_sync(0xffffffffU, same);
    if (!lane) flags[row] = !duplicate;
}

__global__ void copy(int runs, const int64_t* start, const int64_t* source,
                     const uint8_t* a, const uint8_t* b, const uint8_t* c,
                     const int64_t* dest, uint8_t* x, uint8_t* y, uint8_t* z) {
    const int row = int((int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / warpSize);
    if (row >= runs) return;
    const int64_t p = source[start[row]], q = dest[row];
    for (int64_t j = threadIdx.x % warpSize; j < dest[row+1] - q; j += warpSize) {
        x[q+j] = a[p+j]; y[q+j] = b[p+j];
        if (c) z[q+j] = c[p+j];
    }
}

__global__ void expand(int windows, int width, int k, const int64_t* start,
                       const int32_t* ids, const float* scores, int32_t* target, float* value) {
    const int row = int((int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / warpSize);
    if (row >= windows) return;
    const int lane = threadIdx.x % warpSize;
    const int64_t from = int64_t(row)*width, to = int64_t(row)*k;
    int prefix = 0;
    for (int64_t base=0; base<width && prefix<k; base+=warpSize) {
        const int64_t i = base + lane;
        const int id = i < width ? ids[from+i] : -1;
        const int n = id < 0 ? 0 : int(start[id+1]-start[id]);
        int offset = n;
        for (int d=1; d<warpSize; d*=2) {
            const int prev = __shfl_up_sync(0xffffffffU, offset, d);
            if (lane >= d) offset += prev;
        }
        const int last = prefix + offset;
        for (int pos=last-n; pos<min(k,last); ++pos) {
            target[to+pos] = int(start[id]) + (pos - (last - n));
            value[to+pos] = scores[from+i];
        }
        prefix = __shfl_sync(0xffffffffU, last, warpSize-1);
    }
}

constexpr int threads = 256;
int grid(int n) { return 1 + (n-1)/(threads/32); }
}  // namespace posting_runs

extern "C" int parallax_cuda_run_heads(int n, const int64_t* off, const uint8_t* a,
        const uint8_t* b, const uint8_t* c, uint8_t* flags, cudaStream_t stream) {
    if (n > 0) posting_runs::mark<<<posting_runs::grid(n),posting_runs::threads,0,stream>>>(n,off,a,b,c,flags);
    return int(cudaGetLastError());
}

extern "C" int parallax_cuda_run_copy(int n, const int64_t* runs, const int64_t* off,
        const uint8_t* a, const uint8_t* b, const uint8_t* c,
        const int64_t* dest, uint8_t* x, uint8_t* y, uint8_t* z, cudaStream_t stream) {
    if (n > 0) posting_runs::copy<<<posting_runs::grid(n),posting_runs::threads,0,stream>>>(n,runs,off,a,b,c,dest,x,y,z);
    return int(cudaGetLastError());
}

extern "C" int parallax_cuda_run_expand(int n, int width, int k, const int64_t* runs,
        const int32_t* ids, const float* scores, int32_t* target, float* value, cudaStream_t stream) {
    if (n > 0) posting_runs::expand<<<posting_runs::grid(n),posting_runs::threads,0,stream>>>(n,width,k,runs,ids,scores,target,value);
    return int(cudaGetLastError());
}




__global__ void pack_profile_dual_kernel(
    int n, const int* target, const int64_t* src, const int* counts, const int64_t* dst,
    const int* q, const int* t, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* state, const float* confidence,
    const uint8_t* t_vq, const int32_t* t_pq4,
    int* qp, uint8_t* ta, uint8_t* ts, float* tc,
    uint8_t* out_vq, int32_t* out_pq4, uint8_t* out_hts, int* bad
) {
    const int i = blockIdx.x;
    if (i >= n || counts[i] <= 0) return;
    const int64_t begin = offsets[target[i]], end = offsets[target[i] + 1];
    const bool has_tok = (t_vq != nullptr && t_pq4 != nullptr);
    for (int k = threadIdx.x; k < counts[i]; k += blockDim.x) {
        const int64_t a = src[i] + k, b = dst[i] + k, pos = begin + t[a];
        if (pos < begin || pos >= end) { atomicExch(bad, 1); return; }
        const uint8_t v = state[pos];
        qp[b] = q[a]; ta[b] = aa[pos]; ts[b] = v & 31; tc[b] = confidence[v >> 5];
        out_vq[b] = has_tok ? t_vq[pos] : (v & 31);
        out_pq4[b] = has_tok ? t_pq4[pos] : 0;
        out_hts[b] = has_tok ? 1u : 0u;
    }
}

extern "C" int parallax_cuda_pack_profile_dual(
    int n, const int* target, const int64_t* src, const int* counts, const int64_t* dst,
    const int* q, const int* t, const int64_t* offsets, const uint8_t* aa,
    const uint8_t* state, const float* confidence,
    const uint8_t* t_vq, const int32_t* t_pq4,
    int* qp, uint8_t* ta, uint8_t* ts, float* tc,
    uint8_t* out_vq, int32_t* out_pq4, uint8_t* out_hts, int* bad, cudaStream_t stream
) {
    if (n <= 0) return 0;
    pack_profile_dual_kernel<<<n, 128, 0, stream>>>(
        n, target, src, counts, dst, q, t, offsets, aa, state, confidence,
        t_vq, t_pq4, qp, ta, ts, tc, out_vq, out_pq4, out_hts, bad
    );
    return (int)cudaGetLastError();
}

// Read the centered target rows at the pair indices. All three frame
// scores, including invalid-query placeholders, feed the original law.
__global__ void fold_projections_1024(int n,int frames,const int* qi,const int* ti,
             const float4* q,const float4* t,float* out,int up){
    const int p=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
    if(p>=n)return;
    const int64_t k=int64_t(qi[p])*frames;
    const float4 *b=t+int64_t(ti[p])*256;
    for(int f=0;f<frames;++f){
        const float4* a=q+(k+f)*256;
        float4 s={};
        #pragma unroll
        for(int j=threadIdx.x&31;j<256;j+=32){
            const float4 x=a[j], y=b[j];
            s.x+=__fmul_rn(x.x,y.x);s.y+=__fmul_rn(x.y,y.y);
            s.z+=__fmul_rn(x.z,y.z);s.w+=__fmul_rn(x.w,y.w);
        }
        float v=s.x+s.y+s.z+s.w;
        #pragma unroll
        for(int j=1;j<32;j<<=1)v+=__shfl_down_sync(~0u,v,up?j:16/j);
        if(!(threadIdx.x&31))out[int64_t(p)*frames+f]=v<-1?-1:v>1?1:v;
    }
}
extern "C" int parallax_cuda_fold_read(int n,int frames,const int* qi,const int* ti,
             const float4* q,const float4* t,float* out,int up,cudaStream_t stream){
    if(n<=0 || (frames!=1 && frames!=3))return int(cudaErrorInvalidValue);
    fold_projections_1024<<<(int64_t(n)+7)/8,256,0,stream>>>(n,frames,qi,ti,q,t,out,up);
    return int(cudaGetLastError());
}
