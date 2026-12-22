// tp2_runtime.cu - CUDA Implementation of Shale v0.8 (TP=2) Phase 2A NVLink P2P Kernels
// Compiled by nvcc (-arch=sm_75, verified 0 spill / 0 stack frame).
// Place at: /root/polystrata/engine/src/poly/tp2_runtime.cu
#include "tp2_runtime.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace shale::tp2 {
namespace {

inline void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("shale::tp2 ") + what + ": " + cudaGetErrorString(e));
}

// ---------------- sm_75 System-Scope PTX Primitives ----------------
__device__ __forceinline__ void st_rel_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acq_sys_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_rel_sys_u64(uint64_t* p, uint64_t v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint64_t ld_acq_sys_u64(const uint64_t* p) {
    uint64_t v;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 ld_cv_v4_u32(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ float tp2_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

constexpr float kFp16SafeMax = 65504.0f;
constexpr float kMoeDetInvScale = 1.0f / 1048576.0f;
constexpr long long kSpinTimeoutCycles = 4500000000LL;

// ---------------- Decode LL 64-bit Self-Tagged Push Kernels ----------------
__global__ void __launch_bounds__(256)
k_tp2_dec_ll_ar_f32_wire16(float* __restrict__ x,
                           uint64_t* __restrict__ local_mbox,
                           uint64_t* __restrict__ peer_mbox,
                           const uint32_t* __restrict__ step_tag_ptr,
                           uint32_t call_id,
                           int n_pairs,
                           uint32_t* __restrict__ err_flag) {
    const uint32_t tag = (*step_tag_ptr) * 256u + call_id + 1u;
    const size_t set_off = (size_t)(tag & 1u) * (size_t)n_pairs;
    uint64_t* my_in = local_mbox + set_off;
    uint64_t* peer_in = peer_mbox + set_off;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float2* x2 = reinterpret_cast<float2*>(x);

    for (int e = tid; e < n_pairs; e += stride) {
        const float2 v = x2[e];
        if (!(fabsf(v.x) <= kFp16SafeMax && fabsf(v.y) <= kFp16SafeMax)) atomicOr(err_flag, 2u);
        const __half2 hv = __floats2half2_rn(v.x, v.y);
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(&hv);
        st_rel_sys_u64(peer_in + e, (uint64_t)bits | ((uint64_t)tag << 32));

        const long long t0 = clock64();
        uint64_t rw = 0;
        for (;;) {
            rw = ld_acq_sys_u64(my_in + e);
            if ((uint32_t)(rw >> 32) == tag) break;
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                return;
            }
        }
        const uint32_t pbits = (uint32_t)rw;
        const float2 a = __half22float2(hv);
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&pbits));
        x2[e] = make_float2(a.x + b.x, a.y + b.y);
    }
}

__global__ void __launch_bounds__(256)
k_tp2_dec_ll_ar_f32_wire32(float* __restrict__ x,
                           uint64_t* __restrict__ local_mbox,
                           uint64_t* __restrict__ peer_mbox,
                           const uint32_t* __restrict__ step_tag_ptr,
                           uint32_t call_id,
                           int n_elems,
                           uint32_t* __restrict__ err_flag) {
    const uint32_t tag = (*step_tag_ptr) * 256u + call_id + 1u;
    const size_t set_off = (size_t)(tag & 1u) * (size_t)n_elems;
    uint64_t* my_in = local_mbox + set_off;
    uint64_t* peer_in = peer_mbox + set_off;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int e = tid; e < n_elems; e += stride) {
        const float v = x[e];
        if (!isfinite(v)) atomicOr(err_flag, 2u);
        const uint32_t bits = __float_as_uint(v);
        st_rel_sys_u64(peer_in + e, (uint64_t)bits | ((uint64_t)tag << 32));

        const long long t0 = clock64();
        uint64_t rw = 0;
        for (;;) {
            rw = ld_acq_sys_u64(my_in + e);
            if ((uint32_t)(rw >> 32) == tag) break;
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                return;
            }
        }
        const float pv = __uint_as_float((uint32_t)rw);
        x[e] = v + pv;
    }
}

__global__ void __launch_bounds__(256)
k_tp2_dec_ll_ar_f16(const __half2* __restrict__ in_buf,
                    __half2* __restrict__ out_buf,
                    uint64_t* __restrict__ local_mbox,
                    uint64_t* __restrict__ peer_mbox,
                    const uint32_t* __restrict__ step_tag_ptr,
                    uint32_t call_id,
                    int n_pairs,
                    uint32_t* __restrict__ err_flag) {
    const uint32_t tag = (*step_tag_ptr) * 256u + call_id + 1u;
    const size_t set_off = (size_t)(tag & 1u) * (size_t)n_pairs;
    uint64_t* my_in = local_mbox + set_off;
    uint64_t* peer_in = peer_mbox + set_off;

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    for (int e = tid; e < n_pairs; e += stride) {
        const __half2 hv = in_buf[e];
        const uint32_t bits = *reinterpret_cast<const uint32_t*>(&hv);
        st_rel_sys_u64(peer_in + e, (uint64_t)bits | ((uint64_t)tag << 32));

        const long long t0 = clock64();
        uint64_t rw = 0;
        for (;;) {
            rw = ld_acq_sys_u64(my_in + e);
            if ((uint32_t)(rw >> 32) == tag) break;
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                return;
            }
        }
        const uint32_t pbits = (uint32_t)rw;
        const float2 a = __half22float2(hv);
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&pbits));
        out_buf[e] = __floats2half2_rn(a.x + b.x, a.y + b.y);
    }
}

// ---------------- Phase 2A: Fused Decode Persistent-MoE Combine + LL-Push AllReduce ----------------
template <bool WIRE32, bool DET_I32>
__global__ void __launch_bounds__(256)
k_tp2_dec_ll_ar_moe_pers(float* __restrict__ fo,
                         const float* __restrict__ sg,
                         const void* __restrict__ d_buf,
                         int n_embd,
                         int n_rows,
                         uint64_t* __restrict__ local_mbox,
                         uint64_t* __restrict__ peer_mbox,
                         const uint32_t* __restrict__ step_tag_ptr,
                         uint32_t call_id,
                         uint32_t* __restrict__ err_flag) {
    const uint32_t tag = (*step_tag_ptr) * 256u + call_id + 1u;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if constexpr (WIRE32) {
        const int n_elems = n_rows * n_embd;
        const size_t set_off = (size_t)(tag & 1u) * (size_t)n_elems;
        uint64_t* my_in = local_mbox + set_off;
        uint64_t* peer_in = peer_mbox + set_off;
        const int32_t* di = reinterpret_cast<const int32_t*>(d_buf);
        const float* df = reinterpret_cast<const float*>(d_buf);

        for (int e = tid; e < n_elems; e += stride) {
            const int t = e / n_embd;
            const float g = tp2_sigmoid(sg[t]);
            const float r = DET_I32 ? ((float)di[e] * kMoeDetInvScale) : df[e];
            const float v = fmaf(fo[e], g, r);
            if (!isfinite(v)) atomicOr(err_flag, 2u);
            st_rel_sys_u64(peer_in + e, (uint64_t)__float_as_uint(v) | ((uint64_t)tag << 32));

            const long long t0 = clock64();
            uint64_t rw = 0;
            for (;;) {
                rw = ld_acq_sys_u64(my_in + e);
                if ((uint32_t)(rw >> 32) == tag) break;
                if (clock64() - t0 > kSpinTimeoutCycles) {
                    atomicOr(err_flag, 1u);
                    return;
                }
            }
            fo[e] = v + __uint_as_float((uint32_t)rw);
        }
    } else {
        const int n_pairs = (n_rows * n_embd) >> 1;
        const int half_embd = n_embd >> 1;
        const size_t set_off = (size_t)(tag & 1u) * (size_t)n_pairs;
        uint64_t* my_in = local_mbox + set_off;
        uint64_t* peer_in = peer_mbox + set_off;
        float2* fo2 = reinterpret_cast<float2*>(fo);
        const int2* di2 = reinterpret_cast<const int2*>(d_buf);
        const float2* df2 = reinterpret_cast<const float2*>(d_buf);

        for (int e = tid; e < n_pairs; e += stride) {
            const int t = e / half_embd;
            const float g = tp2_sigmoid(sg[t]);
            const float2 f = fo2[e];
            float2 r;
            if constexpr (DET_I32) {
                const int2 iv = di2[e];
                r = make_float2((float)iv.x * kMoeDetInvScale, (float)iv.y * kMoeDetInvScale);
            } else {
                r = df2[e];
            }
            const float2 v = make_float2(fmaf(f.x, g, r.x), fmaf(f.y, g, r.y));
            if (!(fabsf(v.x) <= kFp16SafeMax && fabsf(v.y) <= kFp16SafeMax)) atomicOr(err_flag, 2u);
            const __half2 hv = __floats2half2_rn(v.x, v.y);
            const uint32_t bits = *reinterpret_cast<const uint32_t*>(&hv);
            st_rel_sys_u64(peer_in + e, (uint64_t)bits | ((uint64_t)tag << 32));

            const long long t0 = clock64();
            uint64_t rw = 0;
            for (;;) {
                rw = ld_acq_sys_u64(my_in + e);
                if ((uint32_t)(rw >> 32) == tag) break;
                if (clock64() - t0 > kSpinTimeoutCycles) {
                    atomicOr(err_flag, 1u);
                    return;
                }
            }
            const uint32_t pbits = (uint32_t)rw;
            const float2 a = __half22float2(hv);
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&pbits));
            fo2[e] = make_float2(a.x + b.x, a.y + b.y);
        }
    }
}

// ---------------- Phase 2A: Fused Decode Unfused-MoE Combine + LL-Push AllReduce ----------------
template <bool WIRE32>
__global__ void __launch_bounds__(256)
k_tp2_dec_ll_ar_moe_comb(float* __restrict__ fo,
                         const float* __restrict__ sg,
                         const float* __restrict__ d_buf,
                         const float* __restrict__ d_wts,
                         const float* __restrict__ d_scale,
                         const int32_t* __restrict__ d_ids,
                         int n_embd,
                         int n_used,
                         int n_rows,
                         uint64_t* __restrict__ local_mbox,
                         uint64_t* __restrict__ peer_mbox,
                         const uint32_t* __restrict__ step_tag_ptr,
                         uint32_t call_id,
                         uint32_t* __restrict__ err_flag) {
    const uint32_t tag = (*step_tag_ptr) * 256u + call_id + 1u;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    if constexpr (WIRE32) {
        const int n_elems = n_rows * n_embd;
        const size_t set_off = (size_t)(tag & 1u) * (size_t)n_elems;
        uint64_t* my_in = local_mbox + set_off;
        uint64_t* peer_in = peer_mbox + set_off;
        for (int e = tid; e < n_elems; e += stride) {
            const int t = e / n_embd;
            const int c = e - t * n_embd;
            float sum = fo[e] * tp2_sigmoid(sg[t]);
            const int base = t * n_used;
            for (int k = 0; k < n_used; ++k) {
                float w = d_wts[base + k];
                if (d_scale) w *= d_scale[d_ids[base + k]];
                sum = fmaf(w, d_buf[(size_t)(base + k) * n_embd + c], sum);
            }
            if (!isfinite(sum)) atomicOr(err_flag, 2u);
            st_rel_sys_u64(peer_in + e, (uint64_t)__float_as_uint(sum) | ((uint64_t)tag << 32));
            const long long t0 = clock64();
            uint64_t rw = 0;
            for (;;) {
                rw = ld_acq_sys_u64(my_in + e);
                if ((uint32_t)(rw >> 32) == tag) break;
                if (clock64() - t0 > kSpinTimeoutCycles) {
                    atomicOr(err_flag, 1u);
                    return;
                }
            }
            fo[e] = sum + __uint_as_float((uint32_t)rw);
        }
    } else {
        const int n_pairs = (n_rows * n_embd) >> 1;
        const int half_embd = n_embd >> 1;
        const size_t set_off = (size_t)(tag & 1u) * (size_t)n_pairs;
        uint64_t* my_in = local_mbox + set_off;
        uint64_t* peer_in = peer_mbox + set_off;
        float2* fo2 = reinterpret_cast<float2*>(fo);
        const float2* d2 = reinterpret_cast<const float2*>(d_buf);
        for (int e = tid; e < n_pairs; e += stride) {
            const int t = e / half_embd;
            const int c2 = e - t * half_embd;
            const float g = tp2_sigmoid(sg[t]);
            const float2 f = fo2[e];
            float2 sum = make_float2(f.x * g, f.y * g);
            const int base = t * n_used;
            for (int k = 0; k < n_used; ++k) {
                float w = d_wts[base + k];
                if (d_scale) w *= d_scale[d_ids[base + k]];
                const float2 dv = d2[(size_t)(base + k) * half_embd + c2];
                sum.x = fmaf(w, dv.x, sum.x);
                sum.y = fmaf(w, dv.y, sum.y);
            }
            if (!(fabsf(sum.x) <= kFp16SafeMax && fabsf(sum.y) <= kFp16SafeMax)) atomicOr(err_flag, 2u);
            const __half2 hv = __floats2half2_rn(sum.x, sum.y);
            const uint32_t bits = *reinterpret_cast<const uint32_t*>(&hv);
            st_rel_sys_u64(peer_in + e, (uint64_t)bits | ((uint64_t)tag << 32));
            const long long t0 = clock64();
            uint64_t rw = 0;
            for (;;) {
                rw = ld_acq_sys_u64(my_in + e);
                if ((uint32_t)(rw >> 32) == tag) break;
                if (clock64() - t0 > kSpinTimeoutCycles) {
                    atomicOr(err_flag, 1u);
                    return;
                }
            }
            const uint32_t pbits = (uint32_t)rw;
            const float2 a = __half22float2(hv);
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&pbits));
            fo2[e] = make_float2(a.x + b.x, a.y + b.y);
        }
    }
}

// ---------------- Prefill 1-Hop uint4 Push / Reduce / AG Kernels ----------------
__global__ void __launch_bounds__(256)
k_tp2_pf_push_u4(const uint4* __restrict__ src,
                 uint4* __restrict__ peer_recv_base,
                 uint32_t* __restrict__ peer_flag_base,
                 uint32_t* __restrict__ done_cnt,
                 size_t n_u4,
                 size_t slot_stride_u4,
                 uint32_t seq) {
    uint4* dst = peer_recv_base + (size_t)(seq & 1u) * slot_stride_u4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        dst[i] = src[i];
    }
    __threadfence_system();
    __syncthreads();
    __shared__ bool is_last;
    if (threadIdx.x == 0) is_last = (atomicAdd(done_cnt, 1u) == (uint32_t)gridDim.x - 1u);
    __syncthreads();
    if (is_last && threadIdx.x == 0) {
        *done_cnt = 0u;
        st_rel_sys_u32(peer_flag_base + (seq & 1u), seq);
    }
}

// Pack F32 -> FP16 on wire; SYM_ROUND=true also writes back FP16-rounded F32 to src so both GPUs are bit-identical!
// SHALE_V08_TP2_PHASE2B_P2
template <bool SYM_ROUND>
__global__ void __launch_bounds__(256)
k_tp2_pf_push_f32_pack16(float4* __restrict__ src_f32,
                         uint4* __restrict__ peer_recv_base,
                         uint32_t* __restrict__ peer_flag_base,
                         uint32_t* __restrict__ done_cnt,
                         size_t n_u4_f16,
                         size_t slot_stride_u4,
                         uint32_t seq,
                         uint32_t* __restrict__ err_flag,
                         uint4* __restrict__ out_f16_own = nullptr) {
    uint4* dst = peer_recv_base + (size_t)(seq & 1u) * slot_stride_u4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4_f16; i += stride) {
        const float4 a = src_f32[2 * i];
        const float4 b = src_f32[2 * i + 1];
        if (!(fabsf(a.x) <= kFp16SafeMax && fabsf(a.y) <= kFp16SafeMax &&
              fabsf(a.z) <= kFp16SafeMax && fabsf(a.w) <= kFp16SafeMax &&
              fabsf(b.x) <= kFp16SafeMax && fabsf(b.y) <= kFp16SafeMax &&
              fabsf(b.z) <= kFp16SafeMax && fabsf(b.w) <= kFp16SafeMax)) {
            atomicOr(err_flag, 2u);
        }
        uint4 packed;
        __half2* ph = reinterpret_cast<__half2*>(&packed);
        ph[0] = __floats2half2_rn(a.x, a.y);
        ph[1] = __floats2half2_rn(a.z, a.w);
        ph[2] = __floats2half2_rn(b.x, b.y);
        ph[3] = __floats2half2_rn(b.z, b.w);
        dst[i] = packed;
        if (out_f16_own) out_f16_own[i] = packed;
        if constexpr (SYM_ROUND) {
            const float2 r0 = __half22float2(ph[0]);
            const float2 r1 = __half22float2(ph[1]);
            const float2 r2 = __half22float2(ph[2]);
            const float2 r3 = __half22float2(ph[3]);
            src_f32[2 * i]     = make_float4(r0.x, r0.y, r1.x, r1.y);
            src_f32[2 * i + 1] = make_float4(r2.x, r2.y, r3.x, r3.y);
        }
    }
    __threadfence_system();
    __syncthreads();
    __shared__ bool is_last;
    if (threadIdx.x == 0) is_last = (atomicAdd(done_cnt, 1u) == (uint32_t)gridDim.x - 1u);
    __syncthreads();
    if (is_last && threadIdx.x == 0) {
        *done_cnt = 0u;
        st_rel_sys_u32(peer_flag_base + (seq & 1u), seq);
    }
}

__global__ void __launch_bounds__(256)
k_tp2_pf_reduce_f16(const uint4* __restrict__ local_src,
                    const uint4* __restrict__ local_recv_base,
                    uint4* __restrict__ out_dst,
                    const uint32_t* __restrict__ local_flag_base,
                    size_t n_u4,
                    size_t slot_stride_u4,
                    uint32_t seq,
                    uint32_t* __restrict__ err_flag) {
    __shared__ uint32_t s_err;
    if (threadIdx.x == 0) {
        uint32_t to = 0;
        const long long t0 = clock64();
        while ((int32_t)(ld_acq_sys_u32(local_flag_base + (seq & 1u)) - seq) < 0) {
            __nanosleep(64);
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                to = 1;
                break;
            }
        }
        s_err = to;
    }
    __syncthreads();
    if (s_err) return;

    const uint4* recv = local_recv_base + (size_t)(seq & 1u) * slot_stride_u4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        const uint4 a = local_src[i];
        const uint4 b = ld_cv_v4_u32(recv + i);
        uint4 c;
        const __half2* ah = reinterpret_cast<const __half2*>(&a);
        const __half2* bh = reinterpret_cast<const __half2*>(&b);
        __half2* ch = reinterpret_cast<__half2*>(&c);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 fa = __half22float2(ah[k]);
            const float2 fb = __half22float2(bh[k]);
            ch[k] = __floats2half2_rn(fa.x + fb.x, fa.y + fb.y);
        }
        out_dst[i] = c;
    }
}

__global__ void __launch_bounds__(256)
k_tp2_pf_reduce_f32_wire16(const float4* __restrict__ local_src_f32,
                           const uint4* __restrict__ local_recv_base,
                           float4* __restrict__ out_dst_f32,
                           const uint32_t* __restrict__ local_flag_base,
                           size_t n_u4_f16,
                           size_t slot_stride_u4,
                           uint32_t seq,
                           uint32_t* __restrict__ err_flag) {
    __shared__ uint32_t s_err;
    if (threadIdx.x == 0) {
        uint32_t to = 0;
        const long long t0 = clock64();
        while ((int32_t)(ld_acq_sys_u32(local_flag_base + (seq & 1u)) - seq) < 0) {
            __nanosleep(64);
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                to = 1;
                break;
            }
        }
        s_err = to;
    }
    __syncthreads();
    if (s_err) return;

    const uint4* recv = local_recv_base + (size_t)(seq & 1u) * slot_stride_u4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4_f16; i += stride) {
        const float4 a0 = local_src_f32[2 * i];
        const float4 a1 = local_src_f32[2 * i + 1];
        const uint4 rb = ld_cv_v4_u32(recv + i);
        const __half2* bh = reinterpret_cast<const __half2*>(&rb);
        const float2 f0 = __half22float2(__floats2half2_rn(a0.x, a0.y));
        const float2 f1 = __half22float2(__floats2half2_rn(a0.z, a0.w));
        const float2 f2 = __half22float2(__floats2half2_rn(a1.x, a1.y));
        const float2 f3 = __half22float2(__floats2half2_rn(a1.z, a1.w));
        const float2 p0 = __half22float2(bh[0]);
        const float2 p1 = __half22float2(bh[1]);
        const float2 p2 = __half22float2(bh[2]);
        const float2 p3 = __half22float2(bh[3]);
        out_dst_f32[2 * i]     = make_float4(f0.x + p0.x, f0.y + p0.y, f1.x + p1.x, f1.y + p1.y);
        out_dst_f32[2 * i + 1] = make_float4(f2.x + p2.x, f2.y + p2.y, f3.x + p3.x, f3.y + p3.y);
    }
}

__global__ void __launch_bounds__(256)
k_tp2_pf_reduce_f32_wire32(const float4* __restrict__ local_src_f32,
                           const uint4* __restrict__ local_recv_base,
                           float4* __restrict__ out_dst_f32,
                           const uint32_t* __restrict__ local_flag_base,
                           size_t n_f4,
                           size_t slot_stride_u4,
                           uint32_t seq,
                           uint32_t* __restrict__ err_flag) {
    __shared__ uint32_t s_err;
    if (threadIdx.x == 0) {
        uint32_t to = 0;
        const long long t0 = clock64();
        while ((int32_t)(ld_acq_sys_u32(local_flag_base + (seq & 1u)) - seq) < 0) {
            __nanosleep(64);
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                to = 1;
                break;
            }
        }
        s_err = to;
    }
    __syncthreads();
    if (s_err) return;

    const uint4* recv = local_recv_base + (size_t)(seq & 1u) * slot_stride_u4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_f4; i += stride) {
        const float4 a = local_src_f32[i];
        const uint4 rb = ld_cv_v4_u32(recv + i);
        const float4 b = *reinterpret_cast<const float4*>(&rb);
        out_dst_f32[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

__global__ void __launch_bounds__(256)
k_tp2_pf_wait_unpack16_f32(const uint4* __restrict__ local_recv_base,
                           float4* __restrict__ dst_peer_f32,
                           const uint32_t* __restrict__ local_flag_base,
                           size_t n_u4_f16,
                           size_t slot_stride_u4,
                           uint32_t seq,
                           uint32_t* __restrict__ err_flag,
                           uint4* __restrict__ out_f16_peer = nullptr) {
    __shared__ uint32_t s_err;
    if (threadIdx.x == 0) {
        uint32_t to = 0;
        const long long t0 = clock64();
        while ((int32_t)(ld_acq_sys_u32(local_flag_base + (seq & 1u)) - seq) < 0) {
            __nanosleep(64);
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                to = 1;
                break;
            }
        }
        s_err = to;
    }
    __syncthreads();
    if (s_err) return;

    const uint4* recv = local_recv_base + (size_t)(seq & 1u) * slot_stride_u4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4_f16; i += stride) {
        const uint4 rb = ld_cv_v4_u32(recv + i);
        if (out_f16_peer) out_f16_peer[i] = rb;
        const __half2* bh = reinterpret_cast<const __half2*>(&rb);
        const float2 p0 = __half22float2(bh[0]);
        const float2 p1 = __half22float2(bh[1]);
        const float2 p2 = __half22float2(bh[2]);
        const float2 p3 = __half22float2(bh[3]);
        dst_peer_f32[2 * i]     = make_float4(p0.x, p0.y, p1.x, p1.y);
        dst_peer_f32[2 * i + 1] = make_float4(p2.x, p2.y, p3.x, p3.y);
    }
}

__global__ void __launch_bounds__(256)
k_tp2_pf_wait_copy_u4(const uint4* __restrict__ local_recv_base,
                      uint4* __restrict__ dst_peer_u4,
                      const uint32_t* __restrict__ local_flag_base,
                      size_t n_u4,
                      size_t slot_stride_u4,
                      uint32_t seq,
                      uint32_t* __restrict__ err_flag) {
    __shared__ uint32_t s_err;
    if (threadIdx.x == 0) {
        uint32_t to = 0;
        const long long t0 = clock64();
        while ((int32_t)(ld_acq_sys_u32(local_flag_base + (seq & 1u)) - seq) < 0) {
            __nanosleep(64);
            if (clock64() - t0 > kSpinTimeoutCycles) {
                atomicOr(err_flag, 1u);
                to = 1;
                break;
            }
        }
        s_err = to;
    }
    __syncthreads();
    if (s_err) return;

    const uint4* recv = local_recv_base + (size_t)(seq & 1u) * slot_stride_u4;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        dst_peer_u4[i] = ld_cv_v4_u32(recv + i);
    }
}

// ---------------- Vocab-Parallel LM Head Argmax ----------------
__device__ __forceinline__ uint32_t float_to_ordered_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float ordered_u32_to_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

__global__ void __launch_bounds__(256)
k_tp2_vocab_argmax(const float* __restrict__ logits,
                   int vocab_local,
                   int vocab_offset,
                   unsigned long long* __restrict__ tmp_keys,
                   uint32_t* __restrict__ err_flag) {
    const int t = blockIdx.y;
    const int chunk = (vocab_local + gridDim.x - 1) / gridDim.x;
    const int i0 = blockIdx.x * chunk;
    const int i1 = min(vocab_local, i0 + chunk);
    const float* row = logits + (size_t)t * vocab_local;

    unsigned long long best = 0ULL;
    bool bad = false;
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        const float v = row[i];
        bad = bad || !isfinite(v);
        const uint32_t gidx = (uint32_t)(vocab_offset + i);
        const unsigned long long key = ((unsigned long long)float_to_ordered_u32(v) << 32) | (unsigned long long)(~gidx);
        if (key > best) best = key;
    }
    if (bad) atomicOr(err_flag, 16u);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long ok = __shfl_xor_sync(0xffffffffu, best, o);
        if (ok > best) best = ok;
    }
    if ((threadIdx.x & 31) == 0) atomicMax(&tmp_keys[t], best);
}

// SHALE_V08_TP2_PHASE2B_P1
__global__ void k_tp2_vocab_argmax_fin(unsigned long long* __restrict__ tmp_keys,
                                       int T,
                                       float* __restrict__ best_v,
                                       int* __restrict__ best_i) {
    const int t = threadIdx.x;
    if (t >= T) return;
    const unsigned long long k = tmp_keys[t];
    best_v[t] = ordered_u32_to_float((uint32_t)(k >> 32));
    best_i[t] = (int)(~(uint32_t)k);
    tmp_keys[t] = 0ULL;
}

// Writes strata::poly::Likeliest { int32_t token; float prob(raw_logit); } directly for Graph-safe TP=2 picks!
struct Tp2LikeliestOut { int32_t token; float logit; };
__global__ void k_tp2_vocab_argmax_likeliest_fin(unsigned long long* __restrict__ tmp_keys,
                                                 int T,
                                                 Tp2LikeliestOut* __restrict__ out) {
    const int t = threadIdx.x;
    if (t >= T) return;
    const unsigned long long k = tmp_keys[t];
    out[t].token = (int32_t)(~(uint32_t)k);
    out[t].logit = ordered_u32_to_float((uint32_t)(k >> 32));
    tmp_keys[t] = 0ULL;
}

} // namespace

// ============================================================================
// Tp2Runtime Methods
// ============================================================================
// SHALE_V08_TP2_PHASE2G_STEP3: 1-thread NVLink release signal (after Copy-Engine cudaMemcpyAsync) + local canonical FP16 pack
__global__ void __launch_bounds__(32)
k_tp2_pf_signal_only(uint32_t* __restrict__ peer_flag_base, uint32_t seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        st_rel_sys_u32(peer_flag_base + (seq & 1u), seq);
    }
}

__global__ void __launch_bounds__(256)
k_tp2_pf_pack_local_f16(float4* __restrict__ src_f32,
                        uint4* __restrict__ dst_f16,
                        size_t n_u4_f16,
                        uint32_t* __restrict__ err_flag) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t local_err = 0;
    for (size_t i = idx; i < n_u4_f16; i += stride) {
        const float4 a0 = src_f32[2 * i];
        const float4 a1 = src_f32[2 * i + 1];
        if (!isfinite(a0.x) || !isfinite(a0.y) || !isfinite(a0.z) || !isfinite(a0.w) ||
            !isfinite(a1.x) || !isfinite(a1.y) || !isfinite(a1.z) || !isfinite(a1.w) ||
            fabsf(a0.x) > 65000.f || fabsf(a0.y) > 65000.f || fabsf(a0.z) > 65000.f || fabsf(a0.w) > 65000.f ||
            fabsf(a1.x) > 65000.f || fabsf(a1.y) > 65000.f || fabsf(a1.z) > 65000.f || fabsf(a1.w) > 65000.f) {
            local_err |= 2u;
        }
        uint4 p;
        __half2* ph = reinterpret_cast<__half2*>(&p);
        ph[0] = __floats2half2_rn(a0.x, a0.y);
        ph[1] = __floats2half2_rn(a0.z, a0.w);
        ph[2] = __floats2half2_rn(a1.x, a1.y);
        ph[3] = __floats2half2_rn(a1.z, a1.w);
        dst_f16[i] = p;
        const float2 f0 = __half22float2(ph[0]);
        const float2 f1 = __half22float2(ph[1]);
        const float2 f2 = __half22float2(ph[2]);
        const float2 f3 = __half22float2(ph[3]);
        src_f32[2 * i]     = make_float4(f0.x, f0.y, f1.x, f1.y);
        src_f32[2 * i + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
    if (local_err) atomicOr(err_flag, local_err);
}

// SHALE_V08_TP2_PHASE2G_STEP4: FP32 -> FP16 pack-only (no FP32 writeback) for skip_ag_f32 hc_attn async AG (0 spill)
__global__ void __launch_bounds__(256)
k_tp2_pf_pack_only_f16(const float4* __restrict__ src_f32,
                       uint4* __restrict__ dst_f16,
                       size_t n_u4_f16,
                       uint32_t* __restrict__ err_flag) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t local_err = 0;
    for (size_t i = idx; i < n_u4_f16; i += stride) {
        const float4 a0 = src_f32[2 * i];
        const float4 a1 = src_f32[2 * i + 1];
        if (!isfinite(a0.x) || !isfinite(a0.y) || !isfinite(a0.z) || !isfinite(a0.w) ||
            !isfinite(a1.x) || !isfinite(a1.y) || !isfinite(a1.z) || !isfinite(a1.w) ||
            fabsf(a0.x) > 65000.f || fabsf(a0.y) > 65000.f || fabsf(a0.z) > 65000.f || fabsf(a0.w) > 65000.f ||
            fabsf(a1.x) > 65000.f || fabsf(a1.y) > 65000.f || fabsf(a1.z) > 65000.f || fabsf(a1.w) > 65000.f) {
            local_err |= 2u;
        }
        uint4 p;
        __half2* ph = reinterpret_cast<__half2*>(&p);
        ph[0] = __floats2half2_rn(a0.x, a0.y);
        ph[1] = __floats2half2_rn(a0.z, a0.w);
        ph[2] = __floats2half2_rn(a1.x, a1.y);
        ph[3] = __floats2half2_rn(a1.z, a1.w);
        dst_f16[i] = p;
    }
    if (local_err) atomicOr(err_flag, local_err);
}

void Tp2Runtime::init(int dev0, int dev1, int max_dec_tokens, int max_pf_tokens, int hidden,
                      int n_q_head, int n_kv_head, int n_gdn_k, int n_gdn_v,
                      int n_ff, int n_ff_shared, int n_vocab, bool gdn_v_interleaved) {
    if (initialized) return;
    devs[0] = dev0;
    devs[1] = dev1;
    if (const char* e = std::getenv("STRATA_TP2_AR_F32"); e && e[0] != '\0' && std::atoi(e) != 0)
        wire_f32_exact = true;

    int c01 = 0, c10 = 0;
    ck(cudaDeviceCanAccessPeer(&c01, dev0, dev1), "canAccessPeer 0->1");
    ck(cudaDeviceCanAccessPeer(&c10, dev1, dev0), "canAccessPeer 1->0");
    if (!c01 || !c10) throw std::runtime_error("shale::tp2: P2P not supported between GPUs");

    int saved_dev = 0;
    cudaGetDevice(&saved_dev);

    for (int i = 0; i < 2; ++i) {
        shard[i] = Qwen4Tp2Shard::make(i, n_q_head, n_kv_head, n_gdn_k, n_gdn_v,
                                       n_ff, n_ff_shared, n_vocab, gdn_v_interleaved);
        ck(cudaSetDevice(devs[i]), "setDevice");
        cudaError_t pe = cudaDeviceEnablePeerAccess(devs[1 - i], 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) ck(pe, "enablePeerAccess");
        if (pe == cudaErrorPeerAccessAlreadyEnabled) cudaGetLastError();

        r[i].dev = devs[i];
        r[i].max_dec_elems = max_dec_tokens * hidden;
        // Sized to cover half-row 4-stream r_ AG (2 * max_pf_tokens * hidden * sizeof(float) = 64 MiB/slot @ PB=4096)
        r[i].max_pf_u4 = (size_t)max_pf_tokens * (size_t)hidden * 2ull * sizeof(float) / sizeof(uint4);

        ck(cudaMalloc(&r[i].dec_mbox, 2ull * r[i].max_dec_elems * sizeof(uint64_t)), "dec_mbox");
        ck(cudaMemset(r[i].dec_mbox, 0, 2ull * r[i].max_dec_elems * sizeof(uint64_t)), "dec_mbox memset");
        ck(cudaMalloc(&r[i].step_tag, sizeof(uint32_t)), "step_tag");
        ck(cudaMemset(r[i].step_tag, 0, sizeof(uint32_t)), "step_tag memset");

        ck(cudaMalloc(&r[i].pf_recv, 2ull * r[i].max_pf_u4 * sizeof(uint4)), "pf_recv");
        ck(cudaMemset(r[i].pf_recv, 0, 2ull * r[i].max_pf_u4 * sizeof(uint4)), "pf_recv memset");
        ck(cudaMalloc(&r[i].pf_flag, 2ull * sizeof(uint32_t)), "pf_flag");
        ck(cudaMemset(r[i].pf_flag, 0, 2ull * sizeof(uint32_t)), "pf_flag memset");
        ck(cudaMalloc(&r[i].pf_done_cnt, sizeof(uint32_t)), "pf_done_cnt");
        ck(cudaMemset(r[i].pf_done_cnt, 0, sizeof(uint32_t)), "pf_done_cnt memset");

        ck(cudaMalloc(&r[i].argmax_keys, (size_t)max_dec_tokens * sizeof(unsigned long long)), "argmax_keys");
        ck(cudaMemset(r[i].argmax_keys, 0, (size_t)max_dec_tokens * sizeof(unsigned long long)), "argmax_keys memset");
        ck(cudaMalloc(&r[i].err, sizeof(uint32_t)), "err");
        ck(cudaMemset(r[i].err, 0, sizeof(uint32_t)), "err memset");
        // SHALE_V08_TP2_PHASE2H: high-priority comm stream lets 1-thread release signal preempt GEMM waves (<2 us)
        int lo_prio = 0, hi_prio = 0;
        (void) cudaDeviceGetStreamPriorityRange(&lo_prio, &hi_prio);
        ck(cudaStreamCreateWithPriority(&r[i].pf_comm_st, cudaStreamNonBlocking, hi_prio), "pf_comm_st");
        ck(cudaEventCreateWithFlags(&r[i].pf_ev_ready, cudaEventDisableTiming), "pf_ev_ready");
        ck(cudaEventCreateWithFlags(&r[i].pf_ev_done,  cudaEventDisableTiming), "pf_ev_done");
    }
    for (int i = 0; i < 2; ++i) {
        r[i].peer_dec_mbox = r[1 - i].dec_mbox;
        r[i].peer_pf_recv = r[1 - i].pf_recv;
        r[i].peer_pf_flag = r[1 - i].pf_flag;
    }
    ck(cudaHostAlloc(&h_tag_pinned, sizeof(uint32_t), cudaHostAllocPortable), "h_tag_pinned");
    *h_tag_pinned = 0;
    cudaSetDevice(saved_dev);
    initialized = true;
}

void Tp2Runtime::destroy() {
    if (!initialized) return;
    int saved_dev = 0;
    cudaGetDevice(&saved_dev);
    for (int i = 0; i < 2; ++i) {
        cudaSetDevice(r[i].dev);
        cudaFree(r[i].dec_mbox);
        cudaFree(r[i].step_tag);
        cudaFree(r[i].pf_recv);
        cudaFree(r[i].pf_flag);
        cudaFree(r[i].pf_done_cnt);
        cudaFree(r[i].argmax_keys);
        cudaFree(r[i].err);
        if (r[i].pf_comm_st)  { cudaStreamDestroy(r[i].pf_comm_st); r[i].pf_comm_st = nullptr; }
        if (r[i].pf_ev_ready) { cudaEventDestroy(r[i].pf_ev_ready); r[i].pf_ev_ready = nullptr; }
        if (r[i].pf_ev_done)  { cudaEventDestroy(r[i].pf_ev_done);  r[i].pf_ev_done = nullptr; }
        r[i] = RankCommBuf{};
    }
    if (h_tag_pinned) {
        cudaFreeHost(h_tag_pinned);
        h_tag_pinned = nullptr;
    }
    cudaSetDevice(saved_dev);
    initialized = false;
}

uint32_t Tp2Runtime::next_decode_step_tag() {
    const uint32_t t = ++dec_step_seq;
    *h_tag_pinned = t;
    return t;
}

void Tp2Runtime::upload_decode_step_tag(int rank, cudaStream_t st) const {
    ck(cudaMemcpyAsync(r[rank].step_tag, h_tag_pinned, sizeof(uint32_t), cudaMemcpyHostToDevice, st), "upload tag");
}

void Tp2Runtime::allreduce_decode_f32(int rank, float* x, int n_elems, uint32_t call_id, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    if (wire_f32_exact) {
        const int grid = std::min(32, std::max(1, (n_elems + 255) / 256));
        k_tp2_dec_ll_ar_f32_wire32<<<grid, 256, 0, st>>>(
            x, rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, n_elems, rb.err);
    } else {
        const int n_pairs = n_elems / 2;
        const int bdim = (n_pairs <= 2048) ? 64 : 256;
        const int grid = std::min(32, std::max(1, (n_pairs + bdim - 1) / bdim));
        k_tp2_dec_ll_ar_f32_wire16<<<grid, bdim, 0, st>>>(
            x, rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, n_pairs, rb.err);
    }
}

void Tp2Runtime::allreduce_decode_f16(int rank, void* x_half, int n_elems, uint32_t call_id, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const int n_pairs = n_elems / 2;
    const int grid = std::min(32, std::max(1, (n_pairs + 255) / 256));
    __half2* x2 = reinterpret_cast<__half2*>(x_half);
    k_tp2_dec_ll_ar_f16<<<grid, 256, 0, st>>>(
        x2, x2, rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, n_pairs, rb.err);
}

void Tp2Runtime::allreduce_decode_moe_persistent(int rank, float* fo, const float* sg, const void* d_buf,
                                                 int n_embd, int n_rows, bool det_int32,
                                                 uint32_t call_id, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const int n_elems = n_rows * n_embd;
    if (wire_f32_exact) {
        const int grid = std::min(32, std::max(1, (n_elems + 255) / 256));
        if (det_int32)
            k_tp2_dec_ll_ar_moe_pers<true, true><<<grid, 256, 0, st>>>(
                fo, sg, d_buf, n_embd, n_rows, rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, rb.err);
        else
            k_tp2_dec_ll_ar_moe_pers<true, false><<<grid, 256, 0, st>>>(
                fo, sg, d_buf, n_embd, n_rows, rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, rb.err);
    } else {
        const int n_pairs = n_elems / 2;
        const int bdim = (n_pairs <= 2048) ? 64 : 256;
        const int grid = std::min(32, std::max(1, (n_pairs + bdim - 1) / bdim));
        if (det_int32)
            k_tp2_dec_ll_ar_moe_pers<false, true><<<grid, bdim, 0, st>>>(
                fo, sg, d_buf, n_embd, n_rows, rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, rb.err);
        else
            k_tp2_dec_ll_ar_moe_pers<false, false><<<grid, bdim, 0, st>>>(
                fo, sg, d_buf, n_embd, n_rows, rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, rb.err);
    }
}

void Tp2Runtime::allreduce_decode_moe_combine(int rank, float* fo, const float* sg, const float* d_buf,
                                              const float* d_wts, const float* d_scale, const int32_t* d_ids,
                                              int n_embd, int n_used, int n_rows,
                                              uint32_t call_id, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const int n_elems = n_rows * n_embd;
    if (wire_f32_exact) {
        const int grid = std::min(32, std::max(1, (n_elems + 255) / 256));
        k_tp2_dec_ll_ar_moe_comb<true><<<grid, 256, 0, st>>>(
            fo, sg, d_buf, d_wts, d_scale, d_ids, n_embd, n_used, n_rows,
            rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, rb.err);
    } else {
        const int grid = std::min(32, std::max(1, ((n_elems / 2) + 255) / 256));
        k_tp2_dec_ll_ar_moe_comb<false><<<grid, 256, 0, st>>>(
            fo, sg, d_buf, d_wts, d_scale, d_ids, n_embd, n_used, n_rows,
            rb.dec_mbox, rb.peer_dec_mbox, rb.step_tag, call_id, rb.err);
    }
}

void Tp2Runtime::allreduce_prefill_f32(int rank, float* x, size_t n_elems, uint32_t seq, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    auto* recv = reinterpret_cast<uint4*>(rb.pf_recv);
    auto* peer_recv = reinterpret_cast<uint4*>(rb.peer_pf_recv);
    if (wire_f32_exact) {
        const size_t n_f4 = n_elems / 4;
        k_tp2_pf_push_u4<<<136, 256, 0, st>>>(
            reinterpret_cast<const uint4*>(x), peer_recv, rb.peer_pf_flag, rb.pf_done_cnt,
            n_f4, rb.max_pf_u4, seq);
        k_tp2_pf_reduce_f32_wire32<<<136, 256, 0, st>>>(
            reinterpret_cast<const float4*>(x), recv, reinterpret_cast<float4*>(x),
            rb.pf_flag, n_f4, rb.max_pf_u4, seq, rb.err);
    } else {
        const size_t n_u4_f16 = n_elems / 8;
        k_tp2_pf_push_f32_pack16<false><<<136, 256, 0, st>>>(
            reinterpret_cast<float4*>(x), peer_recv, rb.peer_pf_flag, rb.pf_done_cnt,
            n_u4_f16, rb.max_pf_u4, seq, rb.err);
        k_tp2_pf_reduce_f32_wire16<<<136, 256, 0, st>>>(
            reinterpret_cast<const float4*>(x), recv, reinterpret_cast<float4*>(x),
            rb.pf_flag, n_u4_f16, rb.max_pf_u4, seq, rb.err);
    }
}

void Tp2Runtime::allreduce_prefill_f16(int rank, void* x_half, size_t n_elems, uint32_t seq, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const size_t n_u4 = n_elems / 8;
    uint4* xu = reinterpret_cast<uint4*>(x_half);
    k_tp2_pf_push_u4<<<136, 256, 0, st>>>(
        xu, reinterpret_cast<uint4*>(rb.peer_pf_recv), rb.peer_pf_flag, rb.pf_done_cnt,
        n_u4, rb.max_pf_u4, seq);
    k_tp2_pf_reduce_f16<<<136, 256, 0, st>>>(
        xu, reinterpret_cast<const uint4*>(rb.pf_recv), xu, rb.pf_flag,
        n_u4, rb.max_pf_u4, seq, rb.err);
}

// SHALE_V08_TP2_PHASE2G_STEP1: race-free in-place RS + asymmetric split0 support
void Tp2Runtime::prefill_rs_half_f32(int rank, float* buf, int M_rows, int cols, uint32_t seq, cudaStream_t st,
                                     int split0) const {
    const RankCommBuf& rb = r[rank];
    const int m0 = (split0 > 0 && split0 < M_rows) ? split0 : (M_rows / 2);
    const int m1 = M_rows - m0;
    const size_t e0 = (size_t)m0 * (size_t)cols;
    const size_t e1 = (size_t)m1 * (size_t)cols;
    float* send_ptr = buf + (rank == 0 ? e0 : 0ull);
    float* own_ptr  = buf + (rank == 0 ? 0ull : e0);
    const size_t send_u4 = (rank == 0 ? e1 : e0) / 8;
    const size_t recv_u4 = (rank == 0 ? e0 : e1) / 8;
    k_tp2_pf_push_f32_pack16<false><<<136, 256, 0, st>>>(
        reinterpret_cast<float4*>(send_ptr), reinterpret_cast<uint4*>(rb.peer_pf_recv),
        rb.peer_pf_flag, rb.pf_done_cnt, send_u4, rb.max_pf_u4, seq, rb.err);
    k_tp2_pf_reduce_f32_wire16<<<136, 256, 0, st>>>(
        reinterpret_cast<const float4*>(own_ptr), reinterpret_cast<const uint4*>(rb.pf_recv),
        reinterpret_cast<float4*>(own_ptr), rb.pf_flag, recv_u4, rb.max_pf_u4, seq, rb.err);
}

void Tp2Runtime::prefill_rs_half_f16(int rank, void* buf_half, int M_rows, int cols, uint32_t seq, cudaStream_t st,
                                     int split0) const {
    const RankCommBuf& rb = r[rank];
    const int m0 = (split0 > 0 && split0 < M_rows) ? split0 : (M_rows / 2);
    const int m1 = M_rows - m0;
    const size_t u0 = (size_t)m0 * (size_t)cols * sizeof(__half) / sizeof(uint4);
    const size_t u1 = (size_t)m1 * (size_t)cols * sizeof(__half) / sizeof(uint4);
    uint4* base = reinterpret_cast<uint4*>(buf_half);
    const uint4* send_ptr = base + (rank == 0 ? u0 : 0ull);
    uint4* own_ptr        = base + (rank == 0 ? 0ull : u0);
    const size_t send_u4 = (rank == 0) ? u1 : u0;
    const size_t recv_u4 = (rank == 0) ? u0 : u1;
    k_tp2_pf_push_u4<<<136, 256, 0, st>>>(
        send_ptr, reinterpret_cast<uint4*>(rb.peer_pf_recv), rb.peer_pf_flag, rb.pf_done_cnt,
        send_u4, rb.max_pf_u4, seq);
    k_tp2_pf_reduce_f16<<<136, 256, 0, st>>>(
        own_ptr, reinterpret_cast<const uint4*>(rb.pf_recv), own_ptr, rb.pf_flag,
        recv_u4, rb.max_pf_u4, seq, rb.err);
}

void Tp2Runtime::prefill_ag_half_f32_sym16(int rank, float* buf, int M_rows, int cols, uint32_t seq, cudaStream_t st,
                                           void* out_f16, bool skip_f32_out, int split0) const {
    const RankCommBuf& rb = r[rank];
    const int m0 = (split0 > 0 && split0 < M_rows) ? split0 : (M_rows / 2);
    const int m1 = M_rows - m0;
    const size_t e0 = (size_t)m0 * (size_t)cols;
    const size_t e1 = (size_t)m1 * (size_t)cols;
    float* own_ptr  = buf + (rank == 0 ? 0ull : e0);
    float* peer_dst = buf + (rank == 0 ? e0 : 0ull);
    const size_t u0 = e0 / 8;
    const size_t u1 = e1 / 8;
    const size_t own_u4  = (rank == 0) ? u0 : u1;
    const size_t peer_u4 = (rank == 0) ? u1 : u0;
    uint4* f16_base = reinterpret_cast<uint4*>(out_f16);
    uint4* f16_own  = f16_base ? (f16_base + (rank == 0 ? 0ull : u0)) : nullptr;
    uint4* f16_peer = f16_base ? (f16_base + (rank == 0 ? u0 : 0ull)) : nullptr;
    if (skip_f32_out && f16_base != nullptr) {
        k_tp2_pf_push_f32_pack16<false><<<136, 256, 0, st>>>(
            reinterpret_cast<float4*>(own_ptr), reinterpret_cast<uint4*>(rb.peer_pf_recv),
            rb.peer_pf_flag, rb.pf_done_cnt, own_u4, rb.max_pf_u4, seq, rb.err, f16_own);
        k_tp2_pf_wait_copy_u4<<<136, 256, 0, st>>>(
            reinterpret_cast<const uint4*>(rb.pf_recv), f16_peer,
            rb.pf_flag, peer_u4, rb.max_pf_u4, seq, rb.err);
        return;
    }
    k_tp2_pf_push_f32_pack16<true><<<136, 256, 0, st>>>(
        reinterpret_cast<float4*>(own_ptr), reinterpret_cast<uint4*>(rb.peer_pf_recv),
        rb.peer_pf_flag, rb.pf_done_cnt, own_u4, rb.max_pf_u4, seq, rb.err, f16_own);
    k_tp2_pf_wait_unpack16_f32<<<136, 256, 0, st>>>(
        reinterpret_cast<const uint4*>(rb.pf_recv), reinterpret_cast<float4*>(peer_dst),
        rb.pf_flag, peer_u4, rb.max_pf_u4, seq, rb.err, f16_peer);
}

void Tp2Runtime::prefill_f16_push_async(int rank, const void* send_ptr_half, size_t n_u4, uint32_t seq,
                                        cudaStream_t compute_st, int mode) const {
    const RankCommBuf& rb = r[rank];
    cudaEventRecord(rb.pf_ev_ready, compute_st);
    cudaStreamWaitEvent(rb.pf_comm_st, rb.pf_ev_ready, 0);
    uint4* dst_slot = reinterpret_cast<uint4*>(rb.peer_pf_recv) + (size_t)(seq & 1u) * rb.max_pf_u4;
    if (mode == 2) {
        k_tp2_pf_push_u4<<<16, 256, 0, rb.pf_comm_st>>>(
            reinterpret_cast<const uint4*>(send_ptr_half), reinterpret_cast<uint4*>(rb.peer_pf_recv),
            rb.peer_pf_flag, rb.pf_done_cnt, n_u4, rb.max_pf_u4, seq);
    } else {
        cudaMemcpyAsync(dst_slot, send_ptr_half, n_u4 * sizeof(uint4), cudaMemcpyDeviceToDevice, rb.pf_comm_st);
        k_tp2_pf_signal_only<<<1, 32, 0, rb.pf_comm_st>>>(rb.peer_pf_flag, seq);
    }
    cudaEventRecord(rb.pf_ev_done, rb.pf_comm_st);
}

void Tp2Runtime::prefill_rs_half_f16_reduce_only(int rank, void* own_ptr_half, size_t n_u4, uint32_t seq,
                                                 cudaStream_t compute_st) const {
    const RankCommBuf& rb = r[rank];
    uint4* own_u4 = reinterpret_cast<uint4*>(own_ptr_half);
    k_tp2_pf_reduce_f16<<<136, 256, 0, compute_st>>>(
        own_u4, reinterpret_cast<const uint4*>(rb.pf_recv), own_u4, rb.pf_flag,
        n_u4, rb.max_pf_u4, seq, rb.err);
    cudaStreamWaitEvent(compute_st, rb.pf_ev_done, 0);
}

void Tp2Runtime::prefill_ag_pack_local_and_push_async(int rank, float* own_ptr_f32, void* own_ptr_f16, size_t n_u4,
                                                      uint32_t seq, cudaStream_t compute_st, int mode) const {
    const RankCommBuf& rb = r[rank];
    k_tp2_pf_pack_local_f16<<<136, 256, 0, compute_st>>>(
        reinterpret_cast<float4*>(own_ptr_f32), reinterpret_cast<uint4*>(own_ptr_f16), n_u4, rb.err);
    prefill_f16_push_async(rank, own_ptr_f16, n_u4, seq, compute_st, mode);
}

void Tp2Runtime::prefill_ag_wait_unpack_only(int rank, float* peer_dst_f32, void* peer_dst_f16, size_t n_u4,
                                             uint32_t seq, cudaStream_t compute_st) const {
    const RankCommBuf& rb = r[rank];
    k_tp2_pf_wait_unpack16_f32<<<136, 256, 0, compute_st>>>(
        reinterpret_cast<const uint4*>(rb.pf_recv), reinterpret_cast<float4*>(peer_dst_f32),
        rb.pf_flag, n_u4, rb.max_pf_u4, seq, rb.err, reinterpret_cast<uint4*>(peer_dst_f16));
    cudaStreamWaitEvent(compute_st, rb.pf_ev_done, 0);
}

void Tp2Runtime::prefill_ag_pack_only_and_push_async(int rank, const float* own_ptr_f32, void* own_ptr_f16, size_t n_u4,
                                                     uint32_t seq, cudaStream_t compute_st, int mode) const {
    const RankCommBuf& rb = r[rank];
    k_tp2_pf_pack_only_f16<<<136, 256, 0, compute_st>>>(
        reinterpret_cast<const float4*>(own_ptr_f32), reinterpret_cast<uint4*>(own_ptr_f16), n_u4, rb.err);
    prefill_f16_push_async(rank, own_ptr_f16, n_u4, seq, compute_st, mode);
}

void Tp2Runtime::prefill_ag_wait_copy_only(int rank, void* peer_dst_f16, size_t n_u4,
                                           uint32_t seq, cudaStream_t compute_st) const {
    const RankCommBuf& rb = r[rank];
    k_tp2_pf_wait_copy_u4<<<136, 256, 0, compute_st>>>(
        reinterpret_cast<const uint4*>(rb.pf_recv), reinterpret_cast<uint4*>(peer_dst_f16),
        rb.pf_flag, n_u4, rb.max_pf_u4, seq, rb.err);
    cudaStreamWaitEvent(compute_st, rb.pf_ev_done, 0);
}

void Tp2Runtime::prefill_ag_half_raw_f32(int rank, float* buf, int M_rows, int cols, uint32_t seq, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const int mid = M_rows / 2;
    const size_t half_u4 = (size_t)mid * (size_t)cols * sizeof(float) / sizeof(uint4);
    uint4* base = reinterpret_cast<uint4*>(buf);
    const uint4* own_src = base + (rank == 0 ? 0ull : half_u4);
    uint4* peer_dst      = base + (rank == 0 ? half_u4 : 0ull);
    k_tp2_pf_push_u4<<<136, 256, 0, st>>>(
        own_src, reinterpret_cast<uint4*>(rb.peer_pf_recv), rb.peer_pf_flag, rb.pf_done_cnt,
        half_u4, rb.max_pf_u4, seq);
    k_tp2_pf_wait_copy_u4<<<136, 256, 0, st>>>(
        reinterpret_cast<const uint4*>(rb.pf_recv), peer_dst, rb.pf_flag,
        half_u4, rb.max_pf_u4, seq, rb.err);
}

void Tp2Runtime::prefill_bcast_last_row_f32(int rank, float* buf, int M_rows, int cols, uint32_t seq, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const size_t row_u4 = (size_t)cols * sizeof(float) / sizeof(uint4);
    uint4* last_row = reinterpret_cast<uint4*>(buf + (size_t)(M_rows - 1) * (size_t)cols);
    const int grid = std::min(32, std::max(1, (int)((row_u4 + 255) / 256)));
    if (rank == 1) {
        k_tp2_pf_push_u4<<<grid, 256, 0, st>>>(
            last_row, reinterpret_cast<uint4*>(rb.peer_pf_recv), rb.peer_pf_flag, rb.pf_done_cnt,
            row_u4, rb.max_pf_u4, seq);
    } else {
        k_tp2_pf_wait_copy_u4<<<grid, 256, 0, st>>>(
            reinterpret_cast<const uint4*>(rb.pf_recv), last_row, rb.pf_flag,
            row_u4, rb.max_pf_u4, seq, rb.err);
    }
}

void Tp2Runtime::vocab_argmax(int rank, const float* logits, int T, float* best_v, int* best_i, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const Qwen4Tp2Shard& sh = shard[rank];
    k_tp2_vocab_argmax<<<dim3(32, T), 256, 0, st>>>(logits, sh.vocab_n, sh.vocab_lo, rb.argmax_keys, rb.err);
    k_tp2_vocab_argmax_fin<<<1, std::max(32, T), 0, st>>>(rb.argmax_keys, T, best_v, best_i);
}

void Tp2Runtime::vocab_argmax_likeliest(int rank, const float* logits, int T, void* out_likeliest, cudaStream_t st) const {
    const RankCommBuf& rb = r[rank];
    const Qwen4Tp2Shard& sh = shard[rank];
    k_tp2_vocab_argmax<<<dim3(32, T), 256, 0, st>>>(logits, sh.vocab_n, sh.vocab_lo, rb.argmax_keys, rb.err);
    k_tp2_vocab_argmax_likeliest_fin<<<1, std::max(32, T), 0, st>>>(
        rb.argmax_keys, T, reinterpret_cast<Tp2LikeliestOut*>(out_likeliest));
}

uint32_t Tp2Runtime::check_errors() const {
    uint32_t mask = 0;
    int saved_dev = 0;
    cudaGetDevice(&saved_dev);
    for (int i = 0; i < 2; ++i) {
        uint32_t e = 0;
        cudaSetDevice(r[i].dev);
        cudaMemcpy(&e, r[i].err, sizeof(uint32_t), cudaMemcpyDeviceToHost);
        if (e) cudaMemset(r[i].err, 0, sizeof(uint32_t));
        mask |= e;
    }
    cudaSetDevice(saved_dev);
    return mask;
}

} // namespace shale::tp2
