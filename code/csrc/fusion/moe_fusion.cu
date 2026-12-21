// Fused Non-GEMM MoE CUDA Kernels for Direct EXL3 Training on Blackwell (sm_120a)
// Eliminates ALL intermediate HBM round-trips around grouped EXL3 forward, dgrad, and wgrad GEMMs.
//
// Supports BOTH:
//   - 1D per-row scales      [T_cat]          (single-pass SMEM up to D=49152)
//   - 2D per-128-block scales [T_cat, D//128] (ZERO SMEM, 1-warp-per-128-block, max occupancy!)
// And BOTH quantization formats:
//   - quant_mode=0: INT8 (torch.int8, symmetric amax/127, ~41-42 dB SNR)
//   - quant_mode=1: FP8 E4M3FN (torch.float8_e4m3fn, amax/448, hardware cvt.rn.satfinite.e4m3x2.f32)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace exl3_fusion {

constexpr float R_SCALE_128 = 0.08838834764831845f;  // 1.0f / sqrt(128.0f)

// ============================================================================
// Packed 4-element IO & Uniform Scale Loader
// ============================================================================

template <typename T>
struct Packed4;

template <>
struct Packed4<__nv_bfloat16> {
    __device__ __forceinline__ static void load(const __nv_bfloat16* ptr, float& v0, float& v1, float& v2, float& v3) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        v0 = fa.x; v1 = fa.y; v2 = fb.x; v3 = fb.y;
    }
    __device__ __forceinline__ static void store(__nv_bfloat16* ptr, float v0, float v1, float v2, float v3) {
        __nv_bfloat162 a = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 b = __floats2bfloat162_rn(v2, v3);
        uint2 raw{*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b)};
        *reinterpret_cast<uint2*>(ptr) = raw;
    }
};

template <>
struct Packed4<__half> {
    __device__ __forceinline__ static void load(const __half* ptr, float& v0, float& v1, float& v2, float& v3) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v0 = fa.x; v1 = fa.y; v2 = fb.x; v3 = fb.y;
    }
    __device__ __forceinline__ static void store(__half* ptr, float v0, float v1, float v2, float v3) {
        __half2 a = __floats2half2_rn(v0, v1);
        __half2 b = __floats2half2_rn(v2, v3);
        uint2 raw{*reinterpret_cast<const uint32_t*>(&a), *reinterpret_cast<const uint32_t*>(&b)};
        *reinterpret_cast<uint2*>(ptr) = raw;
    }
};

template <>
struct Packed4<float> {
    __device__ __forceinline__ static void load(const float* ptr, float& v0, float& v1, float& v2, float& v3) {
        float4 raw = *reinterpret_cast<const float4*>(ptr);
        v0 = raw.x; v1 = raw.y; v2 = raw.z; v3 = raw.w;
    }
    __device__ __forceinline__ static void store(float* ptr, float v0, float v1, float v2, float v3) {
        *reinterpret_cast<float4*>(ptr) = make_float4(v0, v1, v2, v3);
    }
};

// scale_dtype_id: 0 = bf16, 1 = fp16, 2 = fp32 (CTA-uniform predicate -> zero divergence!)
__device__ __forceinline__ void load_scale4(const void* base, size_t elem_off, int scale_dtype_id,
                                            float& s0, float& s1, float& s2, float& s3) {
    if (scale_dtype_id == 0) {
        Packed4<__nv_bfloat16>::load(reinterpret_cast<const __nv_bfloat16*>(base) + elem_off, s0, s1, s2, s3);
    } else if (scale_dtype_id == 1) {
        Packed4<__half>::load(reinterpret_cast<const __half*>(base) + elem_off, s0, s1, s2, s3);
    } else {
        Packed4<float>::load(reinterpret_cast<const float*>(base) + elem_off, s0, s1, s2, s3);
    }
}

__device__ __forceinline__ float load_scale1(const void* base, size_t elem_off, int scale_dtype_id) {
    if (scale_dtype_id == 0) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(base)[elem_off]);
    if (scale_dtype_id == 1) return __half2float(reinterpret_cast<const __half*>(base)[elem_off]);
    return reinterpret_cast<const float*>(base)[elem_off];
}

template <typename T>
__device__ __forceinline__ float scalar_to_float(T x);
template <> __device__ __forceinline__ float scalar_to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }
template <> __device__ __forceinline__ float scalar_to_float<__half>(__half x) { return __half2float(x); }
template <> __device__ __forceinline__ float scalar_to_float<float>(float x) { return x; }

template <typename T>
__device__ __forceinline__ T float_to_scalar(float x);
template <> __device__ __forceinline__ __nv_bfloat16 float_to_scalar<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }
template <> __device__ __forceinline__ __half float_to_scalar<__half>(float x) { return __float2half_rn(x); }
template <> __device__ __forceinline__ float float_to_scalar<float>(float x) { return x; }

inline int scale_dtype_to_id(at::ScalarType st) {
    if (st == at::kBFloat16) return 0;
    if (st == at::kHalf) return 1;
    if (st == at::kFloat) return 2;
    TORCH_CHECK(false, "Unsupported scale dtype (expected bf16, fp16, or fp32)");
}

// ============================================================================
// Core Math: 128-pt Sylvester Hadamard, Reductions, INT8/FP8 Quant, SwiGLU
// ============================================================================

__device__ __forceinline__ void had128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1) {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xffffffffu, h0, i));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xffffffffu, h1, i));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xffffffffu, h2, i));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xffffffffu, h3, i));
    }
    v0 = h0 * R_SCALE_128;
    v1 = h1 * R_SCALE_128;
    v2 = h2 * R_SCALE_128;
    v3 = h3 * R_SCALE_128;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}

template <int QUANT_MODE>
__device__ __forceinline__ uint32_t quant4_pack(float v0, float v1, float v2, float v3, float inv_scale) {
    if constexpr (QUANT_MODE == 0) {
        int q0 = max(-127, min(127, __float2int_rn(v0 * inv_scale)));
        int q1 = max(-127, min(127, __float2int_rn(v1 * inv_scale)));
        int q2 = max(-127, min(127, __float2int_rn(v2 * inv_scale)));
        int q3 = max(-127, min(127, __float2int_rn(v3 * inv_scale)));
        uint32_t p01 = __byte_perm(static_cast<uint32_t>(q0), static_cast<uint32_t>(q1), 0x0040u);
        uint32_t p23 = __byte_perm(static_cast<uint32_t>(q2), static_cast<uint32_t>(q3), 0x0040u);
        return __byte_perm(p01, p23, 0x5410u);
    } else {
        __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(
            make_float2(v0 * inv_scale, v1 * inv_scale), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(
            make_float2(v2 * inv_scale, v3 * inv_scale), __NV_SATFINITE, __NV_E4M3);
        return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
    }
}

template <int QUANT_MODE>
__device__ __forceinline__ void compute_scale_and_inv(float amax, float& scale, float& inv_scale) {
    constexpr float MAX_Q = (QUANT_MODE == 0) ? 127.0f : 448.0f;
    if (amax > 1e-30f) {
        scale = amax / MAX_Q;
        inv_scale = MAX_Q / amax;
    } else {
        scale = 0.0f;
        inv_scale = 0.0f;
    }
}

// act_type: 0 = silu (SiLU(g)*u), 1 = situ_softcap (Inkling-2: cap_g*tanh(g/cap_g)*sigmoid(g) * cap_u*tanh(u/cap_u))
__device__ __forceinline__ float eval_gated_fwd(float g, float u, int act_type, float cap_g, float cap_u) {
    float sg = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
    if (act_type == 0) {
        return (g * sg) * u;
    } else {
        float tg = tanhf(g / cap_g);
        float tu = tanhf(u / cap_u);
        return (cap_g * tg * sg) * (cap_u * tu);
    }
}

__device__ __forceinline__ void eval_gated_bwd(
    float g, float u, float da,
    int act_type, float cap_g, float cap_u,
    float& dg, float& du, float& act
) {
    float sg = (g >= -80.0f) ? (1.0f / (1.0f + expf(-g))) : 0.0f;
    if (act_type == 0) {
        float silu_g = g * sg;
        float dsilu = (g >= -80.0f) ? (sg * (1.0f + g * (1.0f - sg))) : 0.0f;
        act = silu_g * u;
        dg = da * u * dsilu;
        du = da * silu_g;
    } else {
        float tg = tanhf(g / cap_g);
        float gs = cap_g * tg * sg;
        float tu = tanhf(u / cap_u);
        float uc = cap_u * tu;
        act = gs * uc;
        du = da * gs * (1.0f - tu * tu);
        dg = (g >= -80.0f) ? (da * uc * ((1.0f - tg * tg) * sg + gs * (1.0f - sg))) : 0.0f;
    }
}

// ============================================================================
// Kernel 0: routing_finalize (zero CPU-GPU sync)
// ============================================================================

__global__ void routing_finalize_kernel(
    const int32_t* __restrict__ row_expert_id,
    const int32_t* __restrict__ perm,
    const float* __restrict__ flat_probs,
    int32_t* __restrict__ src_tok,
    int32_t* __restrict__ inv_perm,
    float* __restrict__ sorted_probs,
    int32_t* __restrict__ counts,
    int T_cat,
    int top_k,
    int E
) {
    extern __shared__ int32_t s_counts[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) s_counts[e] = 0;
    __syncthreads();

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T_cat) {
        int p = perm[idx];
        int e = row_expert_id[idx];
        src_tok[idx] = p / top_k;
        inv_perm[p] = idx;
        sorted_probs[idx] = flat_probs[p];
        atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    for (int e = threadIdx.x; e < E; e += blockDim.x) {
        int c = s_counts[e];
        if (c > 0) atomicAdd(&counts[e], c);
    }
}

// ============================================================================
// Kernel 1a: fused_gather_had128_quant (1D per-row scale, single-pass SMEM)
// ============================================================================

template <typename ActT, typename SmemT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_gather_had128_quant_row_kernel(
    const ActT* __restrict__ X,
    const int32_t* __restrict__ src_tok,
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ suh,
    int scale_dtype_id,
    uint8_t* __restrict__ x_q,
    float* __restrict__ row_scales,
    ActT* __restrict__ x_gathered,
    ActT* __restrict__ x_rot,
    int H
) {
    extern __shared__ uint8_t smem_raw[];
    SmemT* s_row = reinterpret_cast<SmemT*>(smem_raw);
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks = H >> 7;

    const int tok = src_tok[s];
    const int e = row_expert_id[s];

    const ActT* x_in = X + static_cast<size_t>(tok) * H;
    const size_t sc_row_off = static_cast<size_t>(e) * H;
    ActT* xg_out = x_gathered ? (x_gathered + static_cast<size_t>(s) * H) : nullptr;
    ActT* xr_out = x_rot ? (x_rot + static_cast<size_t>(s) * H) : nullptr;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8) {
        const int off = ch * 128 + lane * 4;
        float v0, v1, v2, v3;
        Packed4<ActT>::load(x_in + off, v0, v1, v2, v3);
        if (xg_out) Packed4<ActT>::store(xg_out + off, v0, v1, v2, v3);

        float s0, s1, s2, s3;
        load_scale4(suh, sc_row_off + off, scale_dtype_id, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;

        had128_warp(v0, v1, v2, v3, lane);
        if (xr_out) Packed4<ActT>::store(xr_out + off, v0, v1, v2, v3);

        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        Packed4<SmemT>::store(s_row + off, v0, v1, v2, v3);
    }

    local_amax = warp_reduce_max(local_amax);
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (tid == 0) {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        float sc, inv_sc;
        compute_scale_and_inv<QUANT_MODE>(am, sc, inv_sc);
        row_scales[s] = sc;
        s_inv_scale = inv_sc;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    uint32_t* xq_row = reinterpret_cast<uint32_t*>(x_q + static_cast<size_t>(s) * H);
    const int vecs = H >> 2;
    for (int i = tid; i < vecs; i += 256) {
        float v0, v1, v2, v3;
        Packed4<SmemT>::load(s_row + i * 4, v0, v1, v2, v3);
        xq_row[i] = quant4_pack<QUANT_MODE>(v0, v1, v2, v3, inv_scale);
    }
}

// ============================================================================
// Kernel 1b: fused_gather_had128_quant (2D per-128-block scale, ZERO SMEM!)
//   1 warp = 1 128-element Hadamard block; 8 warps/CTA; 100% register resident!
// ============================================================================

template <typename ActT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_gather_had128_quant_blk_kernel(
    const ActT* __restrict__ X,
    const int32_t* __restrict__ src_tok,
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ suh,
    int scale_dtype_id,
    uint8_t* __restrict__ x_q,
    float* __restrict__ blk_scales,  // [T_cat, H/128]
    ActT* __restrict__ x_gathered,
    ActT* __restrict__ x_rot,
    int64_t T_cat,
    int H
) {
    const int blocks_per_row = H >> 7;
    const int64_t chunk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (chunk >= T_cat * blocks_per_row) return;

    const int lane = threadIdx.x & 31;
    const int64_t s = chunk / blocks_per_row;
    const int ch = static_cast<int>(chunk - s * blocks_per_row);
    const int off = ch * 128 + lane * 4;

    const int tok = src_tok[s];
    const int e = row_expert_id[s];

    float v0, v1, v2, v3;
    Packed4<ActT>::load(X + static_cast<size_t>(tok) * H + off, v0, v1, v2, v3);
    if (x_gathered) Packed4<ActT>::store(x_gathered + static_cast<size_t>(s) * H + off, v0, v1, v2, v3);

    float s0, s1, s2, s3;
    load_scale4(suh, static_cast<size_t>(e) * H + off, scale_dtype_id, s0, s1, s2, s3);
    v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;

    had128_warp(v0, v1, v2, v3, lane);
    if (x_rot) Packed4<ActT>::store(x_rot + static_cast<size_t>(s) * H + off, v0, v1, v2, v3);

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = warp_reduce_max(am);
    float sc, inv_sc;
    compute_scale_and_inv<QUANT_MODE>(am, sc, inv_sc);
    if (lane == 0) blk_scales[chunk] = sc;

    reinterpret_cast<uint32_t*>(x_q + static_cast<size_t>(s) * H + off)[0] =
        quant4_pack<QUANT_MODE>(v0, v1, v2, v3, inv_sc);
}

// ============================================================================
// Kernel 2a: fused_swiglu_had128_quant (1D per-row scale)
// ============================================================================

template <typename ActT, typename SmemT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_swiglu_had128_quant_row_kernel(
    const ActT* __restrict__ G_in,
    const ActT* __restrict__ U_sep,       // nullptr -> concatenated GU [T_cat, 2*I]; non-null -> separate G, U [T_cat, I]
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ suh_dn,
    int scale_dtype_id,
    uint8_t* __restrict__ act_q,
    float* __restrict__ act_scales,
    ActT* __restrict__ act_out,
    ActT* __restrict__ act_rot_out,
    int act_type,
    float cap_g,
    float cap_u,
    int I
) {
    extern __shared__ uint8_t smem_raw[];
    SmemT* s_row = reinterpret_cast<SmemT*>(smem_raw);
    __shared__ float s_amax[8];
    __shared__ float s_inv_scale;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks = I >> 7;
    const int e = row_expert_id[s];

    const ActT* g_row = U_sep ? (G_in + static_cast<size_t>(s) * I) : (G_in + static_cast<size_t>(s) * (2 * I));
    const ActT* u_row = U_sep ? (U_sep + static_cast<size_t>(s) * I) : (g_row + I);
    const size_t sc_row_off = static_cast<size_t>(e) * I;
    ActT* ao_ptr = act_out ? (act_out + static_cast<size_t>(s) * I) : nullptr;
    ActT* ar_ptr = act_rot_out ? (act_rot_out + static_cast<size_t>(s) * I) : nullptr;

    float local_amax = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8) {
        const int off = ch * 128 + lane * 4;
        float g0, g1, g2, g3, u0, u1, u2, u3;
        Packed4<ActT>::load(g_row + off, g0, g1, g2, g3);
        Packed4<ActT>::load(u_row + off, u0, u1, u2, u3);

        float a0 = eval_gated_fwd(g0, u0, act_type, cap_g, cap_u);
        float a1 = eval_gated_fwd(g1, u1, act_type, cap_g, cap_u);
        float a2 = eval_gated_fwd(g2, u2, act_type, cap_g, cap_u);
        float a3 = eval_gated_fwd(g3, u3, act_type, cap_g, cap_u);
        if (ao_ptr) Packed4<ActT>::store(ao_ptr + off, a0, a1, a2, a3);

        float s0, s1, s2, s3;
        load_scale4(suh_dn, sc_row_off + off, scale_dtype_id, s0, s1, s2, s3);
        a0 *= s0; a1 *= s1; a2 *= s2; a3 *= s3;

        had128_warp(a0, a1, a2, a3, lane);
        if (ar_ptr) Packed4<ActT>::store(ar_ptr + off, a0, a1, a2, a3);

        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
        Packed4<SmemT>::store(s_row + off, a0, a1, a2, a3);
    }

    local_amax = warp_reduce_max(local_amax);
    if (lane == 0) s_amax[warp] = local_amax;
    __syncthreads();

    if (tid == 0) {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        float sc, inv_sc;
        compute_scale_and_inv<QUANT_MODE>(am, sc, inv_sc);
        act_scales[s] = sc;
        s_inv_scale = inv_sc;
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    uint32_t* aq_row = reinterpret_cast<uint32_t*>(act_q + static_cast<size_t>(s) * I);
    const int vecs = I >> 2;
    for (int i = tid; i < vecs; i += 256) {
        float v0, v1, v2, v3;
        Packed4<SmemT>::load(s_row + i * 4, v0, v1, v2, v3);
        aq_row[i] = quant4_pack<QUANT_MODE>(v0, v1, v2, v3, inv_scale);
    }
}

// ============================================================================
// Kernel 2b: fused_swiglu_had128_quant (2D per-128-block scale, ZERO SMEM!)
// ============================================================================

template <typename ActT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_swiglu_had128_quant_blk_kernel(
    const ActT* __restrict__ G_in,
    const ActT* __restrict__ U_sep,
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ suh_dn,
    int scale_dtype_id,
    uint8_t* __restrict__ act_q,
    float* __restrict__ blk_scales,  // [T_cat, I/128]
    ActT* __restrict__ act_out,
    ActT* __restrict__ act_rot_out,
    int act_type,
    float cap_g,
    float cap_u,
    int64_t T_cat,
    int I
) {
    const int blocks_per_row = I >> 7;
    const int64_t chunk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (chunk >= T_cat * blocks_per_row) return;

    const int lane = threadIdx.x & 31;
    const int64_t s = chunk / blocks_per_row;
    const int ch = static_cast<int>(chunk - s * blocks_per_row);
    const int off = ch * 128 + lane * 4;
    const int e = row_expert_id[s];

    const ActT* g_row = U_sep ? (G_in + static_cast<size_t>(s) * I) : (G_in + static_cast<size_t>(s) * (2 * I));
    const ActT* u_row = U_sep ? (U_sep + static_cast<size_t>(s) * I) : (g_row + I);
    float g0, g1, g2, g3, u0, u1, u2, u3;
    Packed4<ActT>::load(g_row + off, g0, g1, g2, g3);
    Packed4<ActT>::load(u_row + off, u0, u1, u2, u3);

    float a0 = eval_gated_fwd(g0, u0, act_type, cap_g, cap_u);
    float a1 = eval_gated_fwd(g1, u1, act_type, cap_g, cap_u);
    float a2 = eval_gated_fwd(g2, u2, act_type, cap_g, cap_u);
    float a3 = eval_gated_fwd(g3, u3, act_type, cap_g, cap_u);
    if (act_out) Packed4<ActT>::store(act_out + static_cast<size_t>(s) * I + off, a0, a1, a2, a3);

    float s0, s1, s2, s3;
    load_scale4(suh_dn, static_cast<size_t>(e) * I + off, scale_dtype_id, s0, s1, s2, s3);
    a0 *= s0; a1 *= s1; a2 *= s2; a3 *= s3;

    had128_warp(a0, a1, a2, a3, lane);
    if (act_rot_out) Packed4<ActT>::store(act_rot_out + static_cast<size_t>(s) * I + off, a0, a1, a2, a3);

    float am = fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
    am = warp_reduce_max(am);
    float sc, inv_sc;
    compute_scale_and_inv<QUANT_MODE>(am, sc, inv_sc);
    if (lane == 0) blk_scales[chunk] = sc;

    reinterpret_cast<uint32_t*>(act_q + static_cast<size_t>(s) * I + off)[0] =
        quant4_pack<QUANT_MODE>(a0, a1, a2, a3, inv_sc);
}

// ============================================================================
// Kernel 3a: fused_swiglu_bwd_had128_quant (1D per-row scale)
// ============================================================================

template <typename ActT, typename SmemT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_swiglu_bwd_had128_quant_row_kernel(
    const ActT* __restrict__ d_act,
    const ActT* __restrict__ G_in,
    const ActT* __restrict__ U_sep,
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ svh_g,
    const void* __restrict__ svh_u_sep,
    const void* __restrict__ suh_dn,
    int scale_dtype_id,
    uint8_t* __restrict__ dG_q,
    uint8_t* __restrict__ dU_q_sep,       // nullptr -> concat [T_cat, 2*I] in dG_q; non-null -> separate [T_cat, I]
    float* __restrict__ dG_scales,
    float* __restrict__ dU_scales_sep,
    ActT* __restrict__ dG_out,
    ActT* __restrict__ dU_out_sep,
    ActT* __restrict__ dG_rot_out,
    ActT* __restrict__ dU_rot_out_sep,
    ActT* __restrict__ act_recomp_out,
    int recomp_act_mode,
    int act_type,
    float cap_g,
    float cap_u,
    int I
) {
    extern __shared__ uint8_t smem_raw[];
    SmemT* s_row = reinterpret_cast<SmemT*>(smem_raw);
    __shared__ float s_amax_g[8];
    __shared__ float s_amax_u[8];
    __shared__ float s_inv_g;
    __shared__ float s_inv_u;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks_I = I >> 7;
    const int e = row_expert_id[s];
    const bool is_sep_out = (dU_q_sep != nullptr);

    const ActT* da_row = d_act + static_cast<size_t>(s) * I;
    const ActT* g_row = U_sep ? (G_in + static_cast<size_t>(s) * I) : (G_in + static_cast<size_t>(s) * (2 * I));
    const ActT* u_row = U_sep ? (U_sep + static_cast<size_t>(s) * I) : (g_row + I);

    const void* svh_u_base = svh_u_sep ? svh_u_sep : svh_g;
    const size_t svh_g_off = svh_u_sep ? (static_cast<size_t>(e) * I) : (static_cast<size_t>(e) * (2 * I));
    const size_t svh_u_off = svh_u_sep ? (static_cast<size_t>(e) * I) : (svh_g_off + I);
    const size_t suh_d_off = static_cast<size_t>(e) * I;

    ActT* dg_out = dG_out ? (dU_out_sep ? (dG_out + static_cast<size_t>(s) * I) : (dG_out + static_cast<size_t>(s) * (2 * I))) : nullptr;
    ActT* du_out = dG_out ? (dU_out_sep ? (dU_out_sep + static_cast<size_t>(s) * I) : (dg_out + I)) : nullptr;
    ActT* dgr_out = dG_rot_out ? (dU_rot_out_sep ? (dG_rot_out + static_cast<size_t>(s) * I) : (dG_rot_out + static_cast<size_t>(s) * (2 * I))) : nullptr;
    ActT* dur_out = dG_rot_out ? (dU_rot_out_sep ? (dU_rot_out_sep + static_cast<size_t>(s) * I) : (dgr_out + I)) : nullptr;
    ActT* ar_out = act_recomp_out ? (act_recomp_out + static_cast<size_t>(s) * I) : nullptr;

    float local_amax_g = 0.0f;
    float local_amax_u = 0.0f;
    for (int ch = warp; ch < blocks_I; ch += 8) {
        const int off = ch * 128 + lane * 4;
        float da0, da1, da2, da3, g0, g1, g2, g3, u0, u1, u2, u3;
        Packed4<ActT>::load(da_row + off, da0, da1, da2, da3);
        Packed4<ActT>::load(g_row + off, g0, g1, g2, g3);
        Packed4<ActT>::load(u_row + off, u0, u1, u2, u3);

        float dg0, dg1, dg2, dg3, du0, du1, du2, du3, a0, a1, a2, a3;
        eval_gated_bwd(g0, u0, da0, act_type, cap_g, cap_u, dg0, du0, a0);
        eval_gated_bwd(g1, u1, da1, act_type, cap_g, cap_u, dg1, du1, a1);
        eval_gated_bwd(g2, u2, da2, act_type, cap_g, cap_u, dg2, du2, a2);
        eval_gated_bwd(g3, u3, da3, act_type, cap_g, cap_u, dg3, du3, a3);

        if (recomp_act_mode == 1) {
            Packed4<ActT>::store(ar_out + off, a0, a1, a2, a3);
        } else if (recomp_act_mode == 2) {
            float sd0, sd1, sd2, sd3;
            load_scale4(suh_dn, suh_d_off + off, scale_dtype_id, sd0, sd1, sd2, sd3);
            a0 *= sd0; a1 *= sd1; a2 *= sd2; a3 *= sd3;
            had128_warp(a0, a1, a2, a3, lane);
            Packed4<ActT>::store(ar_out + off, a0, a1, a2, a3);
        }

        if (dg_out) {
            Packed4<ActT>::store(dg_out + off, dg0, dg1, dg2, dg3);
            Packed4<ActT>::store(du_out + off, du0, du1, du2, du3);
        }

        float sg0, sg1, sg2, sg3, su0, su1, su2, su3;
        load_scale4(svh_g, svh_g_off + off, scale_dtype_id, sg0, sg1, sg2, sg3);
        load_scale4(svh_u_base, svh_u_off + off, scale_dtype_id, su0, su1, su2, su3);
        dg0 *= sg0; dg1 *= sg1; dg2 *= sg2; dg3 *= sg3;
        du0 *= su0; du1 *= su1; du2 *= su2; du3 *= su3;
        had128_warp(dg0, dg1, dg2, dg3, lane);
        had128_warp(du0, du1, du2, du3, lane);

        if (dgr_out) {
            Packed4<ActT>::store(dgr_out + off, dg0, dg1, dg2, dg3);
            Packed4<ActT>::store(dur_out + off, du0, du1, du2, du3);
        }

        local_amax_g = fmaxf(local_amax_g, fmaxf(fmaxf(fabsf(dg0), fabsf(dg1)), fmaxf(fabsf(dg2), fabsf(dg3))));
        local_amax_u = fmaxf(local_amax_u, fmaxf(fmaxf(fabsf(du0), fabsf(du1)), fmaxf(fabsf(du2), fabsf(du3))));

        Packed4<SmemT>::store(s_row + off, dg0, dg1, dg2, dg3);
        Packed4<SmemT>::store(s_row + I + off, du0, du1, du2, du3);
    }

    local_amax_g = warp_reduce_max(local_amax_g);
    local_amax_u = warp_reduce_max(local_amax_u);
    if (lane == 0) { s_amax_g[warp] = local_amax_g; s_amax_u[warp] = local_amax_u; }
    __syncthreads();

    if (tid == 0) {
        float am_g = s_amax_g[0], am_u = s_amax_u[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) { am_g = fmaxf(am_g, s_amax_g[w]); am_u = fmaxf(am_u, s_amax_u[w]); }
        if (is_sep_out) {
            float sc_g, inv_g, sc_u, inv_u;
            compute_scale_and_inv<QUANT_MODE>(am_g, sc_g, inv_g);
            compute_scale_and_inv<QUANT_MODE>(am_u, sc_u, inv_u);
            dG_scales[s] = sc_g;
            dU_scales_sep[s] = sc_u;
            s_inv_g = inv_g;
            s_inv_u = inv_u;
        } else {
            float am = fmaxf(am_g, am_u);
            float sc, inv_sc;
            compute_scale_and_inv<QUANT_MODE>(am, sc, inv_sc);
            dG_scales[s] = sc;
            s_inv_g = inv_sc;
            s_inv_u = inv_sc;
        }
    }
    __syncthreads();

    const float inv_g = s_inv_g;
    const float inv_u = s_inv_u;
    const int vecs_I = I >> 2;
    if (is_sep_out) {
        uint32_t* qg_row = reinterpret_cast<uint32_t*>(dG_q + static_cast<size_t>(s) * I);
        uint32_t* qu_row = reinterpret_cast<uint32_t*>(dU_q_sep + static_cast<size_t>(s) * I);
        for (int i = tid; i < vecs_I; i += 256) {
            float g0, g1, g2, g3, u0, u1, u2, u3;
            Packed4<SmemT>::load(s_row + i * 4, g0, g1, g2, g3);
            Packed4<SmemT>::load(s_row + I + i * 4, u0, u1, u2, u3);
            qg_row[i] = quant4_pack<QUANT_MODE>(g0, g1, g2, g3, inv_g);
            qu_row[i] = quant4_pack<QUANT_MODE>(u0, u1, u2, u3, inv_u);
        }
    } else {
        uint32_t* q_row = reinterpret_cast<uint32_t*>(dG_q + static_cast<size_t>(s) * (2 * I));
        const int vecs = (2 * I) >> 2;
        for (int i = tid; i < vecs; i += 256) {
            float v0, v1, v2, v3;
            Packed4<SmemT>::load(s_row + i * 4, v0, v1, v2, v3);
            q_row[i] = quant4_pack<QUANT_MODE>(v0, v1, v2, v3, inv_g);
        }
    }
}

template <typename ActT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_swiglu_bwd_had128_quant_blk_kernel(
    const ActT* __restrict__ d_act,
    const ActT* __restrict__ G_in,
    const ActT* __restrict__ U_sep,
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ svh_g,
    const void* __restrict__ svh_u_sep,
    const void* __restrict__ suh_dn,
    int scale_dtype_id,
    uint8_t* __restrict__ dG_q,
    uint8_t* __restrict__ dU_q_sep,
    float* __restrict__ dG_blk_scales,
    float* __restrict__ dU_blk_scales_sep,
    ActT* __restrict__ dG_out,
    ActT* __restrict__ dU_out_sep,
    ActT* __restrict__ dG_rot_out,
    ActT* __restrict__ dU_rot_out_sep,
    ActT* __restrict__ act_recomp_out,
    uint8_t* __restrict__ act_recomp_q,
    float* __restrict__ act_recomp_scales,
    int recomp_act_mode,
    int act_type,
    float cap_g,
    float cap_u,
    int64_t T_cat,
    int I
) {
    const int blocks_I = I >> 7;
    const int64_t chunk = static_cast<int64_t>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (chunk >= T_cat * blocks_I) return;

    const int lane = threadIdx.x & 31;
    const int64_t s = chunk / blocks_I;
    const int ch = static_cast<int>(chunk - s * blocks_I);
    const int off = ch * 128 + lane * 4;
    const int e = row_expert_id[s];
    const bool is_sep_out = (dU_q_sep != nullptr);

    const ActT* g_row = U_sep ? (G_in + static_cast<size_t>(s) * I) : (G_in + static_cast<size_t>(s) * (2 * I));
    const ActT* u_row = U_sep ? (U_sep + static_cast<size_t>(s) * I) : (g_row + I);
    float da0, da1, da2, da3, g0, g1, g2, g3, u0, u1, u2, u3;
    Packed4<ActT>::load(d_act + static_cast<size_t>(s) * I + off, da0, da1, da2, da3);
    Packed4<ActT>::load(g_row + off, g0, g1, g2, g3);
    Packed4<ActT>::load(u_row + off, u0, u1, u2, u3);

    float dg0, dg1, dg2, dg3, du0, du1, du2, du3, a0, a1, a2, a3;
    eval_gated_bwd(g0, u0, da0, act_type, cap_g, cap_u, dg0, du0, a0);
    eval_gated_bwd(g1, u1, da1, act_type, cap_g, cap_u, dg1, du1, a1);
    eval_gated_bwd(g2, u2, da2, act_type, cap_g, cap_u, dg2, du2, a2);
    eval_gated_bwd(g3, u3, da3, act_type, cap_g, cap_u, dg3, du3, a3);

    if (recomp_act_mode == 1) {
        Packed4<ActT>::store(act_recomp_out + static_cast<size_t>(s) * I + off, a0, a1, a2, a3);
    } else if (recomp_act_mode == 2 || recomp_act_mode == 3) {
        float sd0, sd1, sd2, sd3;
        load_scale4(suh_dn, static_cast<size_t>(e) * I + off, scale_dtype_id, sd0, sd1, sd2, sd3);
        a0 *= sd0; a1 *= sd1; a2 *= sd2; a3 *= sd3;
        had128_warp(a0, a1, a2, a3, lane);
        if (recomp_act_mode == 2) {
            Packed4<ActT>::store(act_recomp_out + static_cast<size_t>(s) * I + off, a0, a1, a2, a3);
        } else {
            float am_a = warp_reduce_max(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
            float sc_a, inv_a;
            compute_scale_and_inv<QUANT_MODE>(am_a, sc_a, inv_a);
            if (lane == 0) act_recomp_scales[chunk] = sc_a;
            reinterpret_cast<uint32_t*>(act_recomp_q + static_cast<size_t>(s) * I + off)[0] =
                quant4_pack<QUANT_MODE>(a0, a1, a2, a3, inv_a);
        }
    }

    if (dG_out) {
        if (dU_out_sep) {
            Packed4<ActT>::store(dG_out + static_cast<size_t>(s) * I + off, dg0, dg1, dg2, dg3);
            Packed4<ActT>::store(dU_out_sep + static_cast<size_t>(s) * I + off, du0, du1, du2, du3);
        } else {
            ActT* dst = dG_out + static_cast<size_t>(s) * (2 * I);
            Packed4<ActT>::store(dst + off, dg0, dg1, dg2, dg3);
            Packed4<ActT>::store(dst + I + off, du0, du1, du2, du3);
        }
    }

    const void* svh_u_base = svh_u_sep ? svh_u_sep : svh_g;
    const size_t svh_g_off = svh_u_sep ? (static_cast<size_t>(e) * I) : (static_cast<size_t>(e) * (2 * I));
    const size_t svh_u_off = svh_u_sep ? (static_cast<size_t>(e) * I) : (svh_g_off + I);
    float sg0, sg1, sg2, sg3, su0, su1, su2, su3;
    load_scale4(svh_g, svh_g_off + off, scale_dtype_id, sg0, sg1, sg2, sg3);
    load_scale4(svh_u_base, svh_u_off + off, scale_dtype_id, su0, su1, su2, su3);
    dg0 *= sg0; dg1 *= sg1; dg2 *= sg2; dg3 *= sg3;
    du0 *= su0; du1 *= su1; du2 *= su2; du3 *= su3;
    had128_warp(dg0, dg1, dg2, dg3, lane);
    had128_warp(du0, du1, du2, du3, lane);

    if (dG_rot_out) {
        if (dU_rot_out_sep) {
            Packed4<ActT>::store(dG_rot_out + static_cast<size_t>(s) * I + off, dg0, dg1, dg2, dg3);
            Packed4<ActT>::store(dU_rot_out_sep + static_cast<size_t>(s) * I + off, du0, du1, du2, du3);
        } else {
            ActT* dst = dG_rot_out + static_cast<size_t>(s) * (2 * I);
            Packed4<ActT>::store(dst + off, dg0, dg1, dg2, dg3);
            Packed4<ActT>::store(dst + I + off, du0, du1, du2, du3);
        }
    }

    float am_g = warp_reduce_max(fmaxf(fmaxf(fabsf(dg0), fabsf(dg1)), fmaxf(fabsf(dg2), fabsf(dg3))));
    float sc_g, inv_g;
    compute_scale_and_inv<QUANT_MODE>(am_g, sc_g, inv_g);
    float am_u = warp_reduce_max(fmaxf(fmaxf(fabsf(du0), fabsf(du1)), fmaxf(fabsf(du2), fabsf(du3))));
    float sc_u, inv_u;
    compute_scale_and_inv<QUANT_MODE>(am_u, sc_u, inv_u);

    if (is_sep_out) {
        if (lane == 0) {
            dG_blk_scales[chunk] = sc_g;
            dU_blk_scales_sep[chunk] = sc_u;
        }
        reinterpret_cast<uint32_t*>(dG_q + static_cast<size_t>(s) * I + off)[0] =
            quant4_pack<QUANT_MODE>(dg0, dg1, dg2, dg3, inv_g);
        reinterpret_cast<uint32_t*>(dU_q_sep + static_cast<size_t>(s) * I + off)[0] =
            quant4_pack<QUANT_MODE>(du0, du1, du2, du3, inv_u);
    } else {
        if (lane == 0) {
            dG_blk_scales[s * (2 * blocks_I) + ch] = sc_g;
            dG_blk_scales[s * (2 * blocks_I) + blocks_I + ch] = sc_u;
        }
        uint8_t* q_row = dG_q + static_cast<size_t>(s) * (2 * I);
        reinterpret_cast<uint32_t*>(q_row + off)[0] = quant4_pack<QUANT_MODE>(dg0, dg1, dg2, dg3, inv_g);
        reinterpret_cast<uint32_t*>(q_row + I + off)[0] = quant4_pack<QUANT_MODE>(du0, du1, du2, du3, inv_u);
    }
}

// ============================================================================
// Kernel 4a: fused_weighted_scatter_fwd & fused_gather_bwd_reduce (zero atomics!)
// ============================================================================

template <typename ActT, bool WEIGHTED>
__global__ __launch_bounds__(256)
void fused_token_reduce_vec4_kernel(
    const ActT* __restrict__ Y_exp,
    const int32_t* __restrict__ inv_perm,
    const float* __restrict__ weights,
    ActT* __restrict__ Y_out,
    int H,
    int top_k
) {
    __shared__ int32_t s_slots[64];
    __shared__ float s_w[64];

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    if (tid < top_k) {
        s_slots[tid] = inv_perm[tok * top_k + tid];
        if constexpr (WEIGHTED) s_w[tid] = weights[tok * top_k + tid];
    }
    __syncthreads();

    const int col = (blockIdx.y * 256 + tid) * 4;
    if (col >= H) return;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int c = 0; c < top_k; ++c) {
        float v0, v1, v2, v3;
        Packed4<ActT>::load(Y_exp + static_cast<size_t>(s_slots[c]) * H + col, v0, v1, v2, v3);
        if constexpr (WEIGHTED) {
            float w = s_w[c];
            a0 = fmaf(w, v0, a0); a1 = fmaf(w, v1, a1);
            a2 = fmaf(w, v2, a2); a3 = fmaf(w, v3, a3);
        } else {
            a0 += v0; a1 += v1; a2 += v2; a3 += v3;
        }
    }
    Packed4<ActT>::store(Y_out + static_cast<size_t>(tok) * H + col, a0, a1, a2, a3);
}

// ============================================================================
// Kernel 4b: fused_scatter_bwd_had128_quant (1D per-row AND 2D per-128-block!)
// ============================================================================

template <typename ActT, typename SmemT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_scatter_bwd_had128_quant_row_kernel(
    const ActT* __restrict__ dY_out,
    const ActT* __restrict__ Y_exp,
    const int32_t* __restrict__ src_tok,
    const int32_t* __restrict__ perm,
    const float* __restrict__ sorted_probs,
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ svh_dn,
    int scale_dtype_id,
    uint8_t* __restrict__ dY_q,
    float* __restrict__ dY_scales,
    float* __restrict__ d_topk_weights_flat,
    ActT* __restrict__ dY_exp_out,
    ActT* __restrict__ dY_rot_out,
    int H
) {
    extern __shared__ uint8_t smem_raw[];
    SmemT* s_row = reinterpret_cast<SmemT*>(smem_raw);
    __shared__ float s_amax[8];
    __shared__ float s_dot[8];
    __shared__ float s_inv_scale;

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks = H >> 7;

    const int tok = src_tok[s];
    const int e = row_expert_id[s];
    const float prob = sorted_probs[s];

    const ActT* dy_in = dY_out + static_cast<size_t>(tok) * H;
    const ActT* ye_in = (d_topk_weights_flat && Y_exp) ? (Y_exp + static_cast<size_t>(s) * H) : nullptr;
    const size_t sc_row_off = static_cast<size_t>(e) * H;
    ActT* dye_out = dY_exp_out ? (dY_exp_out + static_cast<size_t>(s) * H) : nullptr;
    ActT* dyr_out = dY_rot_out ? (dY_rot_out + static_cast<size_t>(s) * H) : nullptr;

    float local_amax = 0.0f;
    float local_dot = 0.0f;

    for (int ch = warp; ch < blocks; ch += 8) {
        const int off = ch * 128 + lane * 4;
        float dy0, dy1, dy2, dy3;
        Packed4<ActT>::load(dy_in + off, dy0, dy1, dy2, dy3);

        if (ye_in) {
            float y0, y1, y2, y3;
            Packed4<ActT>::load(ye_in + off, y0, y1, y2, y3);
            local_dot = fmaf(dy0, y0, fmaf(dy1, y1, fmaf(dy2, y2, fmaf(dy3, y3, local_dot))));
        }

        float v0 = dy0 * prob, v1 = dy1 * prob, v2 = dy2 * prob, v3 = dy3 * prob;
        if (dye_out) Packed4<ActT>::store(dye_out + off, v0, v1, v2, v3);

        float s0, s1, s2, s3;
        load_scale4(svh_dn, sc_row_off + off, scale_dtype_id, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;

        had128_warp(v0, v1, v2, v3, lane);
        if (dyr_out) Packed4<ActT>::store(dyr_out + off, v0, v1, v2, v3);

        local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        Packed4<SmemT>::store(s_row + off, v0, v1, v2, v3);
    }

    local_amax = warp_reduce_max(local_amax);
    if (lane == 0) s_amax[warp] = local_amax;
    if (ye_in) {
        local_dot = warp_reduce_sum(local_dot);
        if (lane == 0) s_dot[warp] = local_dot;
    }
    __syncthreads();

    if (tid == 0) {
        float am = s_amax[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        float sc, inv_sc;
        compute_scale_and_inv<QUANT_MODE>(am, sc, inv_sc);
        dY_scales[s] = sc;
        s_inv_scale = inv_sc;

        if (ye_in) {
            float dt = s_dot[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) dt += s_dot[w];
            d_topk_weights_flat[perm[s]] = dt;
        }
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    uint32_t* q_row = reinterpret_cast<uint32_t*>(dY_q + static_cast<size_t>(s) * H);
    const int vecs = H >> 2;
    for (int i = tid; i < vecs; i += 256) {
        float v0, v1, v2, v3;
        Packed4<SmemT>::load(s_row + i * 4, v0, v1, v2, v3);
        q_row[i] = quant4_pack<QUANT_MODE>(v0, v1, v2, v3, inv_scale);
    }
}

template <typename ActT, int QUANT_MODE>
__global__ __launch_bounds__(256)
void fused_scatter_bwd_had128_quant_blk_kernel(
    const ActT* __restrict__ dY_out,
    const ActT* __restrict__ Y_exp,
    const int32_t* __restrict__ src_tok,
    const int32_t* __restrict__ perm,
    const float* __restrict__ sorted_probs,
    const int32_t* __restrict__ row_expert_id,
    const void* __restrict__ svh_dn,
    int scale_dtype_id,
    uint8_t* __restrict__ dY_q,
    float* __restrict__ dY_blk_scales,   // [T_cat, H/128]
    float* __restrict__ d_topk_weights_flat,
    ActT* __restrict__ dY_exp_out,
    ActT* __restrict__ dY_rot_out,
    int H
) {
    // ZERO dynamic SMEM! Only 32 bytes static SMEM for d_prob reduction across 8 warps.
    __shared__ float s_dot[8];

    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int blocks = H >> 7;

    const int tok = src_tok[s];
    const int e = row_expert_id[s];
    const float prob = sorted_probs[s];

    const ActT* dy_in = dY_out + static_cast<size_t>(tok) * H;
    const ActT* ye_in = (d_topk_weights_flat && Y_exp) ? (Y_exp + static_cast<size_t>(s) * H) : nullptr;
    const size_t sc_row_off = static_cast<size_t>(e) * H;
    ActT* dye_out = dY_exp_out ? (dY_exp_out + static_cast<size_t>(s) * H) : nullptr;
    ActT* dyr_out = dY_rot_out ? (dY_rot_out + static_cast<size_t>(s) * H) : nullptr;
    uint8_t* q_row = dY_q + static_cast<size_t>(s) * H;
    float* bs_row = dY_blk_scales + static_cast<size_t>(s) * blocks;

    float local_dot = 0.0f;
    for (int ch = warp; ch < blocks; ch += 8) {
        const int off = ch * 128 + lane * 4;
        float dy0, dy1, dy2, dy3;
        Packed4<ActT>::load(dy_in + off, dy0, dy1, dy2, dy3);

        if (ye_in) {
            float y0, y1, y2, y3;
            Packed4<ActT>::load(ye_in + off, y0, y1, y2, y3);
            local_dot = fmaf(dy0, y0, fmaf(dy1, y1, fmaf(dy2, y2, fmaf(dy3, y3, local_dot))));
        }

        float v0 = dy0 * prob, v1 = dy1 * prob, v2 = dy2 * prob, v3 = dy3 * prob;
        if (dye_out) Packed4<ActT>::store(dye_out + off, v0, v1, v2, v3);

        float s0, s1, s2, s3;
        load_scale4(svh_dn, sc_row_off + off, scale_dtype_id, s0, s1, s2, s3);
        v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;

        had128_warp(v0, v1, v2, v3, lane);
        if (dyr_out) Packed4<ActT>::store(dyr_out + off, v0, v1, v2, v3);

        float am = warp_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float sc, inv_sc;
        compute_scale_and_inv<QUANT_MODE>(am, sc, inv_sc);
        if (lane == 0) bs_row[ch] = sc;
        reinterpret_cast<uint32_t*>(q_row + off)[0] = quant4_pack<QUANT_MODE>(v0, v1, v2, v3, inv_sc);
    }

    if (ye_in) {
        local_dot = warp_reduce_sum(local_dot);
        if (lane == 0) s_dot[warp] = local_dot;
        __syncthreads();
        if (tid == 0) {
            float dt = s_dot[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) dt += s_dot[w];
            d_topk_weights_flat[perm[s]] = dt;
        }
    }
}

// ============================================================================
// Kernel 5: fused_expert_scale_fwd & fused_expert_scale_bwd (zero atomics!)
// ============================================================================

template <typename ActT>
__global__ __launch_bounds__(256)
void fused_expert_scale_fwd_kernel(
    const ActT* __restrict__ x,
    const void* __restrict__ scale,
    int scale_dtype_id,
    const int32_t* __restrict__ row_eid,
    ActT* __restrict__ out,
    int D
) {
    const int s = blockIdx.x;
    const int col = (blockIdx.y * 256 + threadIdx.x) * 4;
    if (col >= D) return;
    const int e = row_eid[s];
    float v0, v1, v2, v3, s0, s1, s2, s3;
    Packed4<ActT>::load(x + static_cast<size_t>(s) * D + col, v0, v1, v2, v3);
    load_scale4(scale, static_cast<size_t>(e) * D + col, scale_dtype_id, s0, s1, s2, s3);
    Packed4<ActT>::store(out + static_cast<size_t>(s) * D + col, v0 * s0, v1 * s1, v2 * s2, v3 * s3);
}

template <typename ActT>
__global__ __launch_bounds__(256)
void fused_expert_scale_bwd_kernel(
    const ActT* __restrict__ dy,
    const ActT* __restrict__ x,
    const void* __restrict__ scale,
    int scale_dtype_id,
    const int32_t* __restrict__ offsets,
    const int32_t* __restrict__ src_tok,
    float* __restrict__ d_scale,
    ActT* __restrict__ dx_out,
    int D
) {
    const int e = blockIdx.x;
    const int col = blockIdx.y * 256 + threadIdx.x;
    if (col >= D) return;

    const int start = (e == 0) ? 0 : offsets[e - 1];
    const int end = offsets[e];
    const float sc = dx_out ? load_scale1(scale, static_cast<size_t>(e) * D + col, scale_dtype_id) : 0.0f;

    float acc = 0.0f;
    for (int r = start; r < end; ++r) {
        float g = scalar_to_float(dy[static_cast<size_t>(r) * D + col]);
        int xr = src_tok ? src_tok[r] : r;
        float xv = scalar_to_float(x[static_cast<size_t>(xr) * D + col]);
        acc = fmaf(g, xv, acc);
        if (dx_out) dx_out[static_cast<size_t>(r) * D + col] = float_to_scalar<ActT>(g * sc);
    }
    d_scale[static_cast<size_t>(e) * D + col] = acc;
}

// ============================================================================
// Kernel 6: had128_rows (batched 128-pt Sylvester Hadamard along last dim)
// ============================================================================

template <typename T>
__global__ __launch_bounds__(256)
void had128_rows_kernel(
    const T* __restrict__ in,
    T* __restrict__ out,
    const void* __restrict__ pre_scale,
    const void* __restrict__ post_scale,
    int pre_dtype_id,
    int post_dtype_id,
    bool inv_pre,
    bool inv_post,
    int64_t total_rows,
    int D,
    int rows_per_group
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blocks_per_row = D >> 7;
    const int64_t chunk_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp;
    if (chunk_idx >= total_rows * blocks_per_row) return;

    const int64_t row = chunk_idx / blocks_per_row;
    const int ch = static_cast<int>(chunk_idx - row * blocks_per_row);
    const int g = static_cast<int>(row / rows_per_group);
    const size_t data_off = static_cast<size_t>(row) * D + ch * 128 + lane * 4;
    const size_t sc_off = static_cast<size_t>(g) * D + ch * 128 + lane * 4;

    float v0, v1, v2, v3;
    Packed4<T>::load(in + data_off, v0, v1, v2, v3);

    if (pre_scale) {
        float s0, s1, s2, s3;
        load_scale4(pre_scale, sc_off, pre_dtype_id, s0, s1, s2, s3);
        if (inv_pre) {
            v0 = (fabsf(s0) > 1e-12f) ? (v0 / s0) : 0.0f;
            v1 = (fabsf(s1) > 1e-12f) ? (v1 / s1) : 0.0f;
            v2 = (fabsf(s2) > 1e-12f) ? (v2 / s2) : 0.0f;
            v3 = (fabsf(s3) > 1e-12f) ? (v3 / s3) : 0.0f;
        } else {
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        }
    }

    had128_warp(v0, v1, v2, v3, lane);

    if (post_scale) {
        float s0, s1, s2, s3;
        load_scale4(post_scale, sc_off, post_dtype_id, s0, s1, s2, s3);
        if (inv_post) {
            v0 = (fabsf(s0) > 1e-12f) ? (v0 / s0) : 0.0f;
            v1 = (fabsf(s1) > 1e-12f) ? (v1 / s1) : 0.0f;
            v2 = (fabsf(s2) > 1e-12f) ? (v2 / s2) : 0.0f;
            v3 = (fabsf(s3) > 1e-12f) ? (v3 / s3) : 0.0f;
        } else {
            v0 *= s0; v1 *= s1; v2 *= s2; v3 *= s3;
        }
    }

    Packed4<T>::store(out + data_off, v0, v1, v2, v3);
}

// ============================================================================
// C++ Launch Wrappers
// ============================================================================

inline size_t configure_smem(const void* fn, int D, bool use_bf16_smem) {
    size_t smem = static_cast<size_t>(D) * (use_bf16_smem ? sizeof(__nv_bfloat16) : sizeof(float));
    TORCH_CHECK(smem <= 98304, "SMEM size ", smem, " exceeds 96 KB opt-in cap");
    if (smem > 49152) {
        cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
        TORCH_CHECK(err == cudaSuccess, "cudaFuncSetAttribute failed: ", cudaGetErrorString(err));
    }
    return smem;
}

#define DISPATCH_ACT_Q(ACT_DTYPE, QMODE, NAME, ...) \
    do { \
        if ((ACT_DTYPE) == at::kBFloat16) { \
            using ActT = __nv_bfloat16; \
            if ((QMODE) == 0) { constexpr int QM = 0; __VA_ARGS__ } \
            else              { constexpr int QM = 1; __VA_ARGS__ } \
        } else if ((ACT_DTYPE) == at::kHalf) { \
            using ActT = __half; \
            if ((QMODE) == 0) { constexpr int QM = 0; __VA_ARGS__ } \
            else              { constexpr int QM = 1; __VA_ARGS__ } \
        } else { \
            TORCH_CHECK(false, NAME, ": expected bf16 or fp16 activation"); \
        } \
    } while (0)

std::vector<at::Tensor> routing_finalize(
    const at::Tensor& row_expert_id,
    const at::Tensor& perm,
    const at::Tensor& flat_probs,
    int64_t E,
    int64_t top_k
) {
    const at::cuda::OptionalCUDAGuard guard(row_expert_id.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(row_expert_id.is_contiguous() && row_expert_id.scalar_type() == at::kInt);
    TORCH_CHECK(perm.is_contiguous() && perm.scalar_type() == at::kInt);
    TORCH_CHECK(flat_probs.is_contiguous() && flat_probs.scalar_type() == at::kFloat);

    const int64_t T_cat = row_expert_id.numel();
    auto opts_i32 = row_expert_id.options().dtype(at::kInt);
    auto opts_f32 = row_expert_id.options().dtype(at::kFloat);

    auto src_tok = at::empty({T_cat}, opts_i32);
    auto inv_perm = at::empty({T_cat}, opts_i32);
    auto sorted_probs = at::empty({T_cat}, opts_f32);
    auto counts = at::zeros({E}, opts_i32);

    if (T_cat > 0) {
        const int blocks = static_cast<int>((T_cat + 255) / 256);
        const size_t smem = static_cast<size_t>(E) * sizeof(int32_t);
        routing_finalize_kernel<<<blocks, 256, smem, stream>>>(
            row_expert_id.data_ptr<int32_t>(), perm.data_ptr<int32_t>(), flat_probs.data_ptr<float>(),
            src_tok.data_ptr<int32_t>(), inv_perm.data_ptr<int32_t>(), sorted_probs.data_ptr<float>(),
            counts.data_ptr<int32_t>(), static_cast<int>(T_cat), static_cast<int>(top_k), static_cast<int>(E));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    auto offsets = counts.cumsum(0, at::kInt);
    return {src_tok, inv_perm, sorted_probs, counts, offsets};
}

std::vector<at::Tensor> fused_gather_had128_quant(
    const at::Tensor& X,
    const at::Tensor& src_tok,
    const at::Tensor& row_expert_id,
    const at::Tensor& suh,
    int64_t quant_mode,
    bool block_scale,
    bool save_x_gathered,
    bool save_x_rot
) {
    const at::cuda::OptionalCUDAGuard guard(X.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(X.dim() == 2 && X.is_contiguous() && suh.dim() == 2 && suh.is_contiguous());
    const int64_t T_cat = src_tok.numel();
    const int64_t H = X.size(1);
    TORCH_CHECK(H % 128 == 0 && suh.size(1) == H && (quant_mode == 0 || quant_mode == 1));
    const int sc_id = scale_dtype_to_id(suh.scalar_type());

    auto q_dtype = (quant_mode == 0) ? at::kChar : at::kFloat8_e4m3fn;
    auto x_q = at::empty({T_cat, H}, X.options().dtype(q_dtype));
    auto scales = block_scale
        ? at::empty({T_cat, H / 128}, X.options().dtype(at::kFloat))
        : at::empty({T_cat}, X.options().dtype(at::kFloat));
    auto x_gathered = save_x_gathered ? at::empty({T_cat, H}, X.options()) : at::empty({0}, X.options());
    auto x_rot = save_x_rot ? at::empty({T_cat, H}, X.options()) : at::empty({0}, X.options());
    if (T_cat == 0) return {x_q, scales, x_gathered, x_rot};

    DISPATCH_ACT_Q(X.scalar_type(), quant_mode, "fused_gather_had128_quant", {
        ActT* xg_ptr = save_x_gathered ? reinterpret_cast<ActT*>(x_gathered.data_ptr()) : nullptr;
        ActT* xr_ptr = save_x_rot ? reinterpret_cast<ActT*>(x_rot.data_ptr()) : nullptr;
        if (block_scale) {
            int64_t total_chunks = T_cat * (H / 128);
            int grid = static_cast<int>((total_chunks + 7) / 8);
            fused_gather_had128_quant_blk_kernel<ActT, QM><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const ActT*>(X.data_ptr()),
                src_tok.data_ptr<int32_t>(), row_expert_id.data_ptr<int32_t>(),
                suh.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(x_q.data_ptr()), scales.data_ptr<float>(),
                xg_ptr, xr_ptr, T_cat, static_cast<int>(H));
        } else if (H <= 24576) {
            auto fn = fused_gather_had128_quant_row_kernel<ActT, float, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(H), false);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(X.data_ptr()),
                src_tok.data_ptr<int32_t>(), row_expert_id.data_ptr<int32_t>(),
                suh.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(x_q.data_ptr()), scales.data_ptr<float>(),
                xg_ptr, xr_ptr, static_cast<int>(H));
        } else {
            auto fn = fused_gather_had128_quant_row_kernel<ActT, __nv_bfloat16, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(H), true);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(X.data_ptr()),
                src_tok.data_ptr<int32_t>(), row_expert_id.data_ptr<int32_t>(),
                suh.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(x_q.data_ptr()), scales.data_ptr<float>(),
                xg_ptr, xr_ptr, static_cast<int>(H));
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {x_q, scales, x_gathered, x_rot};
}

std::vector<at::Tensor> fused_swiglu_had128_quant(
    const at::Tensor& G_or_GU,
    const c10::optional<at::Tensor>& U_sep_opt,
    const at::Tensor& row_expert_id,
    const at::Tensor& suh_dn,
    int64_t quant_mode,
    bool block_scale,
    bool save_act,
    bool save_act_rot,
    int64_t act_type,
    double cap_g,
    double cap_u
) {
    const at::cuda::OptionalCUDAGuard guard(G_or_GU.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(G_or_GU.dim() == 2 && G_or_GU.is_contiguous() && suh_dn.dim() == 2 && suh_dn.is_contiguous());
    const bool has_sep = U_sep_opt.has_value();
    const int64_t T_cat = G_or_GU.size(0);
    const int64_t I = has_sep ? G_or_GU.size(1) : (G_or_GU.size(1) / 2);
    if (has_sep) {
        TORCH_CHECK(U_sep_opt->dim() == 2 && U_sep_opt->is_contiguous() && U_sep_opt->sizes() == G_or_GU.sizes() && U_sep_opt->scalar_type() == G_or_GU.scalar_type());
    } else {
        TORCH_CHECK(G_or_GU.size(1) == 2 * I);
    }
    TORCH_CHECK(I % 128 == 0 && suh_dn.size(1) == I);
    const int sc_id = scale_dtype_to_id(suh_dn.scalar_type());

    auto q_dtype = (quant_mode == 0) ? at::kChar : at::kFloat8_e4m3fn;
    auto act_q = at::empty({T_cat, I}, G_or_GU.options().dtype(q_dtype));
    auto scales = block_scale
        ? at::empty({T_cat, I / 128}, G_or_GU.options().dtype(at::kFloat))
        : at::empty({T_cat}, G_or_GU.options().dtype(at::kFloat));
    auto act_out = save_act ? at::empty({T_cat, I}, G_or_GU.options()) : at::empty({0}, G_or_GU.options());
    auto act_rot_out = save_act_rot ? at::empty({T_cat, I}, G_or_GU.options()) : at::empty({0}, G_or_GU.options());
    if (T_cat == 0) return {act_q, scales, act_out, act_rot_out};

    const void* u_ptr = has_sep ? U_sep_opt->data_ptr() : nullptr;

    DISPATCH_ACT_Q(G_or_GU.scalar_type(), quant_mode, "fused_swiglu_had128_quant", {
        ActT* ao_ptr = save_act ? reinterpret_cast<ActT*>(act_out.data_ptr()) : nullptr;
        ActT* ar_ptr = save_act_rot ? reinterpret_cast<ActT*>(act_rot_out.data_ptr()) : nullptr;
        if (block_scale) {
            int64_t total_chunks = T_cat * (I / 128);
            int grid = static_cast<int>((total_chunks + 7) / 8);
            fused_swiglu_had128_quant_blk_kernel<ActT, QM><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const ActT*>(G_or_GU.data_ptr()),
                reinterpret_cast<const ActT*>(u_ptr),
                row_expert_id.data_ptr<int32_t>(),
                suh_dn.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(act_q.data_ptr()), scales.data_ptr<float>(),
                ao_ptr, ar_ptr, static_cast<int>(act_type), static_cast<float>(cap_g), static_cast<float>(cap_u),
                T_cat, static_cast<int>(I));
        } else if (I <= 24576) {
            auto fn = fused_swiglu_had128_quant_row_kernel<ActT, float, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(I), false);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(G_or_GU.data_ptr()),
                reinterpret_cast<const ActT*>(u_ptr),
                row_expert_id.data_ptr<int32_t>(),
                suh_dn.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(act_q.data_ptr()), scales.data_ptr<float>(),
                ao_ptr, ar_ptr, static_cast<int>(act_type), static_cast<float>(cap_g), static_cast<float>(cap_u),
                static_cast<int>(I));
        } else {
            auto fn = fused_swiglu_had128_quant_row_kernel<ActT, __nv_bfloat16, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(I), true);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(G_or_GU.data_ptr()),
                reinterpret_cast<const ActT*>(u_ptr),
                row_expert_id.data_ptr<int32_t>(),
                suh_dn.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(act_q.data_ptr()), scales.data_ptr<float>(),
                ao_ptr, ar_ptr, static_cast<int>(act_type), static_cast<float>(cap_g), static_cast<float>(cap_u),
                static_cast<int>(I));
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {act_q, scales, act_out, act_rot_out};
}

std::vector<at::Tensor> fused_swiglu_bwd_had128_quant(
    const at::Tensor& d_act,
    const at::Tensor& G_or_GU,
    const c10::optional<at::Tensor>& U_sep_opt,
    const at::Tensor& row_expert_id,
    const at::Tensor& svh_g_or_gu,
    const c10::optional<at::Tensor>& svh_u_sep_opt,
    const c10::optional<at::Tensor>& suh_dn_opt,
    int64_t quant_mode,
    bool block_scale,
    bool separate_outputs,
    bool save_dGU,
    bool save_dGU_rot,
    int64_t recomp_act_mode,
    int64_t act_type,
    double cap_g,
    double cap_u
) {
    const at::cuda::OptionalCUDAGuard guard(d_act.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(d_act.dim() == 2 && d_act.is_contiguous() && G_or_GU.dim() == 2 && G_or_GU.is_contiguous());
    TORCH_CHECK(d_act.scalar_type() == G_or_GU.scalar_type() && svh_g_or_gu.dim() == 2 && svh_g_or_gu.is_contiguous());
    const bool has_u_sep = U_sep_opt.has_value();
    const bool has_svh_sep = svh_u_sep_opt.has_value();
    const int64_t T_cat = d_act.size(0);
    const int64_t I = d_act.size(1);
    TORCH_CHECK(I % 128 == 0 && G_or_GU.size(0) == T_cat);
    if (has_u_sep) {
        TORCH_CHECK(G_or_GU.size(1) == I && U_sep_opt->is_contiguous() && U_sep_opt->sizes() == G_or_GU.sizes());
    } else {
        TORCH_CHECK(G_or_GU.size(1) == 2 * I);
    }
    if (has_svh_sep) {
        TORCH_CHECK(svh_g_or_gu.size(1) == I && svh_u_sep_opt->is_contiguous() && svh_u_sep_opt->size(1) == I && svh_u_sep_opt->scalar_type() == svh_g_or_gu.scalar_type());
    } else {
        TORCH_CHECK(svh_g_or_gu.size(1) == 2 * I);
    }
    if (recomp_act_mode >= 2) {
        TORCH_CHECK(suh_dn_opt.has_value() && suh_dn_opt->is_contiguous() && suh_dn_opt->scalar_type() == svh_g_or_gu.scalar_type());
    }
    if (recomp_act_mode == 3) {
        TORCH_CHECK(block_scale, "recomp_act_mode=3 requires block_scale=true");
    }
    const int sc_id = scale_dtype_to_id(svh_g_or_gu.scalar_type());

    auto q_dtype = (quant_mode == 0) ? at::kChar : at::kFloat8_e4m3fn;
    auto dG_q = at::empty({T_cat, separate_outputs ? I : 2 * I}, d_act.options().dtype(q_dtype));
    auto dU_q = separate_outputs ? at::empty({T_cat, I}, d_act.options().dtype(q_dtype)) : at::empty({0}, d_act.options().dtype(q_dtype));
    auto dG_scales = block_scale
        ? at::empty({T_cat, (separate_outputs ? I : 2 * I) / 128}, d_act.options().dtype(at::kFloat))
        : at::empty({T_cat}, d_act.options().dtype(at::kFloat));
    auto dU_scales = separate_outputs
        ? (block_scale ? at::empty({T_cat, I / 128}, d_act.options().dtype(at::kFloat)) : at::empty({T_cat}, d_act.options().dtype(at::kFloat)))
        : at::empty({0}, d_act.options().dtype(at::kFloat));
    auto dG_out = save_dGU ? at::empty({T_cat, separate_outputs ? I : 2 * I}, d_act.options()) : at::empty({0}, d_act.options());
    auto dU_out = (save_dGU && separate_outputs) ? at::empty({T_cat, I}, d_act.options()) : at::empty({0}, d_act.options());
    auto dG_rot = save_dGU_rot ? at::empty({T_cat, separate_outputs ? I : 2 * I}, d_act.options()) : at::empty({0}, d_act.options());
    auto dU_rot = (save_dGU_rot && separate_outputs) ? at::empty({T_cat, I}, d_act.options()) : at::empty({0}, d_act.options());
    auto act_recomp = (recomp_act_mode == 1 || recomp_act_mode == 2) ? at::empty({T_cat, I}, d_act.options()) : at::empty({0}, d_act.options());
    auto act_recomp_q = (recomp_act_mode == 3) ? at::empty({T_cat, I}, d_act.options().dtype(q_dtype)) : at::empty({0}, d_act.options().dtype(q_dtype));
    auto act_recomp_sc = (recomp_act_mode == 3) ? at::empty({T_cat, I / 128}, d_act.options().dtype(at::kFloat)) : at::empty({0}, d_act.options().dtype(at::kFloat));

    if (T_cat == 0) {
        return {dG_q, dG_scales, dU_q, dU_scales, dG_out, dU_out, dG_rot, dU_rot, act_recomp, act_recomp_q, act_recomp_sc};
    }

    const void* u_ptr = has_u_sep ? U_sep_opt->data_ptr() : nullptr;
    const void* svh_u_ptr = has_svh_sep ? svh_u_sep_opt->data_ptr() : nullptr;
    const void* suh_dn_ptr = (recomp_act_mode >= 2) ? suh_dn_opt->data_ptr() : nullptr;

    DISPATCH_ACT_Q(d_act.scalar_type(), quant_mode, "fused_swiglu_bwd_had128_quant", {
        ActT* dg_ptr = save_dGU ? reinterpret_cast<ActT*>(dG_out.data_ptr()) : nullptr;
        ActT* du_ptr = (save_dGU && separate_outputs) ? reinterpret_cast<ActT*>(dU_out.data_ptr()) : nullptr;
        ActT* dgr_ptr = save_dGU_rot ? reinterpret_cast<ActT*>(dG_rot.data_ptr()) : nullptr;
        ActT* dur_ptr = (save_dGU_rot && separate_outputs) ? reinterpret_cast<ActT*>(dU_rot.data_ptr()) : nullptr;
        ActT* ar_ptr = (recomp_act_mode == 1 || recomp_act_mode == 2) ? reinterpret_cast<ActT*>(act_recomp.data_ptr()) : nullptr;
        uint8_t* duq_ptr = separate_outputs ? reinterpret_cast<uint8_t*>(dU_q.data_ptr()) : nullptr;
        float* dusc_ptr = separate_outputs ? dU_scales.data_ptr<float>() : nullptr;

        if (block_scale) {
            int64_t total_chunks = T_cat * (I / 128);
            int grid = static_cast<int>((total_chunks + 7) / 8);
            fused_swiglu_bwd_had128_quant_blk_kernel<ActT, QM><<<grid, 256, 0, stream>>>(
                reinterpret_cast<const ActT*>(d_act.data_ptr()),
                reinterpret_cast<const ActT*>(G_or_GU.data_ptr()),
                reinterpret_cast<const ActT*>(u_ptr),
                row_expert_id.data_ptr<int32_t>(),
                svh_g_or_gu.data_ptr(), svh_u_ptr, suh_dn_ptr, sc_id,
                reinterpret_cast<uint8_t*>(dG_q.data_ptr()), duq_ptr,
                dG_scales.data_ptr<float>(), dusc_ptr,
                dg_ptr, du_ptr, dgr_ptr, dur_ptr, ar_ptr,
                (recomp_act_mode == 3) ? reinterpret_cast<uint8_t*>(act_recomp_q.data_ptr()) : nullptr,
                (recomp_act_mode == 3) ? act_recomp_sc.data_ptr<float>() : nullptr,
                static_cast<int>(recomp_act_mode), static_cast<int>(act_type),
                static_cast<float>(cap_g), static_cast<float>(cap_u), T_cat, static_cast<int>(I));
        } else if (2 * I <= 24576) {
            auto fn = fused_swiglu_bwd_had128_quant_row_kernel<ActT, float, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(2 * I), false);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(d_act.data_ptr()),
                reinterpret_cast<const ActT*>(G_or_GU.data_ptr()),
                reinterpret_cast<const ActT*>(u_ptr),
                row_expert_id.data_ptr<int32_t>(),
                svh_g_or_gu.data_ptr(), svh_u_ptr, suh_dn_ptr, sc_id,
                reinterpret_cast<uint8_t*>(dG_q.data_ptr()), duq_ptr,
                dG_scales.data_ptr<float>(), dusc_ptr,
                dg_ptr, du_ptr, dgr_ptr, dur_ptr, ar_ptr,
                static_cast<int>(recomp_act_mode), static_cast<int>(act_type),
                static_cast<float>(cap_g), static_cast<float>(cap_u), static_cast<int>(I));
        } else {
            auto fn = fused_swiglu_bwd_had128_quant_row_kernel<ActT, __nv_bfloat16, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(2 * I), true);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(d_act.data_ptr()),
                reinterpret_cast<const ActT*>(G_or_GU.data_ptr()),
                reinterpret_cast<const ActT*>(u_ptr),
                row_expert_id.data_ptr<int32_t>(),
                svh_g_or_gu.data_ptr(), svh_u_ptr, suh_dn_ptr, sc_id,
                reinterpret_cast<uint8_t*>(dG_q.data_ptr()), duq_ptr,
                dG_scales.data_ptr<float>(), dusc_ptr,
                dg_ptr, du_ptr, dgr_ptr, dur_ptr, ar_ptr,
                static_cast<int>(recomp_act_mode), static_cast<int>(act_type),
                static_cast<float>(cap_g), static_cast<float>(cap_u), static_cast<int>(I));
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dG_q, dG_scales, dU_q, dU_scales, dG_out, dU_out, dG_rot, dU_rot, act_recomp, act_recomp_q, act_recomp_sc};
}

at::Tensor fused_weighted_scatter_fwd(
    const at::Tensor& Y_exp,
    const at::Tensor& inv_perm,
    const at::Tensor& topk_weights
) {
    const at::cuda::OptionalCUDAGuard guard(Y_exp.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(Y_exp.dim() == 2 && Y_exp.is_contiguous() && inv_perm.dim() == 2 && inv_perm.is_contiguous());
    auto w_f32 = topk_weights.scalar_type() == at::kFloat ? topk_weights.contiguous() : topk_weights.to(at::kFloat).contiguous();
    const int64_t T = inv_perm.size(0), top_k = inv_perm.size(1), H = Y_exp.size(1);
    TORCH_CHECK(H % 4 == 0 && top_k <= 64);

    auto Y_out = at::empty({T, H}, Y_exp.options());
    if (T == 0 || H == 0) return Y_out;

    dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((H + 1023) / 1024));
    if (Y_exp.scalar_type() == at::kBFloat16) {
        fused_token_reduce_vec4_kernel<__nv_bfloat16, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Y_exp.data_ptr()), inv_perm.data_ptr<int32_t>(),
            w_f32.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(Y_out.data_ptr()),
            static_cast<int>(H), static_cast<int>(top_k));
    } else if (Y_exp.scalar_type() == at::kHalf) {
        fused_token_reduce_vec4_kernel<__half, true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(Y_exp.data_ptr()), inv_perm.data_ptr<int32_t>(),
            w_f32.data_ptr<float>(), reinterpret_cast<__half*>(Y_out.data_ptr()),
            static_cast<int>(H), static_cast<int>(top_k));
    } else if (Y_exp.scalar_type() == at::kFloat) {
        fused_token_reduce_vec4_kernel<float, true><<<grid, 256, 0, stream>>>(
            Y_exp.data_ptr<float>(), inv_perm.data_ptr<int32_t>(),
            w_f32.data_ptr<float>(), Y_out.data_ptr<float>(),
            static_cast<int>(H), static_cast<int>(top_k));
    } else {
        TORCH_CHECK(false, "fused_weighted_scatter_fwd: unsupported dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return Y_out;
}

at::Tensor fused_gather_bwd_reduce(
    const at::Tensor& dX_exp,
    const at::Tensor& inv_perm
) {
    const at::cuda::OptionalCUDAGuard guard(dX_exp.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(dX_exp.dim() == 2 && dX_exp.is_contiguous() && inv_perm.dim() == 2 && inv_perm.is_contiguous());
    const int64_t T = inv_perm.size(0), top_k = inv_perm.size(1), H = dX_exp.size(1);
    TORCH_CHECK(H % 4 == 0 && top_k <= 64);

    auto dX = at::empty({T, H}, dX_exp.options());
    if (T == 0 || H == 0) return dX;

    dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>((H + 1023) / 1024));
    if (dX_exp.scalar_type() == at::kBFloat16) {
        fused_token_reduce_vec4_kernel<__nv_bfloat16, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dX_exp.data_ptr()), inv_perm.data_ptr<int32_t>(),
            nullptr, reinterpret_cast<__nv_bfloat16*>(dX.data_ptr()),
            static_cast<int>(H), static_cast<int>(top_k));
    } else if (dX_exp.scalar_type() == at::kHalf) {
        fused_token_reduce_vec4_kernel<__half, false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(dX_exp.data_ptr()), inv_perm.data_ptr<int32_t>(),
            nullptr, reinterpret_cast<__half*>(dX.data_ptr()),
            static_cast<int>(H), static_cast<int>(top_k));
    } else if (dX_exp.scalar_type() == at::kFloat) {
        fused_token_reduce_vec4_kernel<float, false><<<grid, 256, 0, stream>>>(
            dX_exp.data_ptr<float>(), inv_perm.data_ptr<int32_t>(),
            nullptr, dX.data_ptr<float>(),
            static_cast<int>(H), static_cast<int>(top_k));
    } else {
        TORCH_CHECK(false, "fused_gather_bwd_reduce: unsupported dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dX;
}

std::vector<at::Tensor> fused_scatter_bwd_had128_quant(
    const at::Tensor& dY_out,
    const c10::optional<at::Tensor>& Y_exp_opt,
    const at::Tensor& src_tok,
    const at::Tensor& perm,
    const at::Tensor& sorted_probs,
    const at::Tensor& row_expert_id,
    const at::Tensor& svh_dn,
    int64_t quant_mode,
    bool block_scale,
    bool compute_d_probs,
    bool save_dY_exp,
    bool save_dY_rot
) {
    const at::cuda::OptionalCUDAGuard guard(dY_out.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(dY_out.dim() == 2 && dY_out.is_contiguous() && svh_dn.dim() == 2 && svh_dn.is_contiguous());
    const int64_t T_cat = src_tok.numel(), H = dY_out.size(1);
    TORCH_CHECK(H % 128 == 0 && svh_dn.size(1) == H);
    if (compute_d_probs) {
        TORCH_CHECK(Y_exp_opt.has_value() && Y_exp_opt->is_contiguous() && Y_exp_opt->scalar_type() == dY_out.scalar_type());
    }
    const int sc_id = scale_dtype_to_id(svh_dn.scalar_type());

    auto q_dtype = (quant_mode == 0) ? at::kChar : at::kFloat8_e4m3fn;
    auto dY_q = at::empty({T_cat, H}, dY_out.options().dtype(q_dtype));
    auto dY_scales = block_scale
        ? at::empty({T_cat, H / 128}, dY_out.options().dtype(at::kFloat))
        : at::empty({T_cat}, dY_out.options().dtype(at::kFloat));
    auto d_probs = compute_d_probs ? at::empty({T_cat}, dY_out.options().dtype(at::kFloat)) : at::empty({0}, dY_out.options().dtype(at::kFloat));
    auto dY_exp = save_dY_exp ? at::empty({T_cat, H}, dY_out.options()) : at::empty({0}, dY_out.options());
    auto dY_rot = save_dY_rot ? at::empty({T_cat, H}, dY_out.options()) : at::empty({0}, dY_out.options());
    if (T_cat == 0) return {dY_q, dY_scales, d_probs, dY_exp, dY_rot};

    const void* ye_ptr = compute_d_probs ? Y_exp_opt->data_ptr() : nullptr;

    DISPATCH_ACT_Q(dY_out.scalar_type(), quant_mode, "fused_scatter_bwd_had128_quant", {
        float* dp_ptr = compute_d_probs ? d_probs.data_ptr<float>() : nullptr;
        ActT* dye_ptr = save_dY_exp ? reinterpret_cast<ActT*>(dY_exp.data_ptr()) : nullptr;
        ActT* dyr_ptr = save_dY_rot ? reinterpret_cast<ActT*>(dY_rot.data_ptr()) : nullptr;
        if (block_scale) {
            fused_scatter_bwd_had128_quant_blk_kernel<ActT, QM><<<static_cast<int>(T_cat), 256, 0, stream>>>(
                reinterpret_cast<const ActT*>(dY_out.data_ptr()),
                reinterpret_cast<const ActT*>(ye_ptr),
                src_tok.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),
                sorted_probs.data_ptr<float>(), row_expert_id.data_ptr<int32_t>(),
                svh_dn.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(dY_q.data_ptr()), dY_scales.data_ptr<float>(),
                dp_ptr, dye_ptr, dyr_ptr, static_cast<int>(H));
        } else if (H <= 24576) {
            auto fn = fused_scatter_bwd_had128_quant_row_kernel<ActT, float, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(H), false);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(dY_out.data_ptr()),
                reinterpret_cast<const ActT*>(ye_ptr),
                src_tok.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),
                sorted_probs.data_ptr<float>(), row_expert_id.data_ptr<int32_t>(),
                svh_dn.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(dY_q.data_ptr()), dY_scales.data_ptr<float>(),
                dp_ptr, dye_ptr, dyr_ptr, static_cast<int>(H));
        } else {
            auto fn = fused_scatter_bwd_had128_quant_row_kernel<ActT, __nv_bfloat16, QM>;
            size_t smem = configure_smem((const void*)fn, static_cast<int>(H), true);
            fn<<<static_cast<int>(T_cat), 256, smem, stream>>>(
                reinterpret_cast<const ActT*>(dY_out.data_ptr()),
                reinterpret_cast<const ActT*>(ye_ptr),
                src_tok.data_ptr<int32_t>(), perm.data_ptr<int32_t>(),
                sorted_probs.data_ptr<float>(), row_expert_id.data_ptr<int32_t>(),
                svh_dn.data_ptr(), sc_id,
                reinterpret_cast<uint8_t*>(dY_q.data_ptr()), dY_scales.data_ptr<float>(),
                dp_ptr, dye_ptr, dyr_ptr, static_cast<int>(H));
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dY_q, dY_scales, d_probs, dY_exp, dY_rot};
}

at::Tensor fused_expert_scale_fwd(
    const at::Tensor& x,
    const at::Tensor& scale,
    const at::Tensor& row_expert_id,
    bool inplace
) {
    const at::cuda::OptionalCUDAGuard guard(x.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(x.dim() == 2 && x.is_contiguous() && scale.dim() == 2 && scale.is_contiguous());
    const int64_t T_cat = x.size(0), D = x.size(1);
    TORCH_CHECK(D % 4 == 0 && scale.size(1) == D);
    const int sc_id = scale_dtype_to_id(scale.scalar_type());

    auto out = inplace ? x : at::empty_like(x);
    if (T_cat == 0 || D == 0) return out;
    dim3 grid(static_cast<unsigned>(T_cat), static_cast<unsigned>((D + 1023) / 1024));
    if (x.scalar_type() == at::kBFloat16) {
        fused_expert_scale_fwd_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), scale.data_ptr(), sc_id,
            row_expert_id.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), static_cast<int>(D));
    } else if (x.scalar_type() == at::kHalf) {
        fused_expert_scale_fwd_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(x.data_ptr()), scale.data_ptr(), sc_id,
            row_expert_id.data_ptr<int32_t>(), reinterpret_cast<__half*>(out.data_ptr()), static_cast<int>(D));
    } else {
        TORCH_CHECK(false, "fused_expert_scale_fwd: expected bf16 or fp16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<at::Tensor> fused_expert_scale_bwd(
    const at::Tensor& dy,
    const at::Tensor& x,
    const at::Tensor& scale,
    const at::Tensor& offsets,
    const c10::optional<at::Tensor>& src_tok_opt,
    bool write_scaled_dx,
    bool inplace_dx
) {
    const at::cuda::OptionalCUDAGuard guard(dy.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(dy.dim() == 2 && dy.is_contiguous() && x.dim() == 2 && x.is_contiguous() && x.scalar_type() == dy.scalar_type());
    TORCH_CHECK(scale.dim() == 2 && scale.is_contiguous() && offsets.dim() == 1 && offsets.is_contiguous());
    const int64_t E = scale.size(0), D = scale.size(1), T_cat = dy.size(0);
    const int sc_id = scale_dtype_to_id(scale.scalar_type());

    auto d_scale = at::empty({E, D}, dy.options().dtype(at::kFloat));
    at::Tensor dx_out = write_scaled_dx ? (inplace_dx ? dy : at::empty({T_cat, D}, dy.options())) : at::empty({0}, dy.options());
    if (E == 0 || D == 0) return {d_scale, dx_out};

    const int32_t* st_ptr = src_tok_opt.has_value() ? src_tok_opt->data_ptr<int32_t>() : nullptr;
    dim3 grid(static_cast<unsigned>(E), static_cast<unsigned>((D + 255) / 256));
    if (dy.scalar_type() == at::kBFloat16) {
        fused_expert_scale_bwd_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dy.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            scale.data_ptr(), sc_id, offsets.data_ptr<int32_t>(), st_ptr,
            d_scale.data_ptr<float>(),
            write_scaled_dx ? reinterpret_cast<__nv_bfloat16*>(dx_out.data_ptr()) : nullptr,
            static_cast<int>(D));
    } else if (dy.scalar_type() == at::kHalf) {
        fused_expert_scale_bwd_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(dy.data_ptr()),
            reinterpret_cast<const __half*>(x.data_ptr()),
            scale.data_ptr(), sc_id, offsets.data_ptr<int32_t>(), st_ptr,
            d_scale.data_ptr<float>(),
            write_scaled_dx ? reinterpret_cast<__half*>(dx_out.data_ptr()) : nullptr,
            static_cast<int>(D));
    } else {
        TORCH_CHECK(false, "fused_expert_scale_bwd: expected bf16 or fp16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {d_scale, dx_out};
}

at::Tensor had128_rows(
    const at::Tensor& input,
    const c10::optional<at::Tensor>& pre_scale_opt,
    const c10::optional<at::Tensor>& post_scale_opt,
    int64_t rows_per_group,
    bool inv_pre,
    bool inv_post
) {
    const at::cuda::OptionalCUDAGuard guard(input.device());
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(input.is_contiguous() && input.dim() >= 2);
    const int64_t D = input.size(-1);
    const int64_t total_rows = input.numel() / D;
    TORCH_CHECK(D % 128 == 0, "had128_rows: last dim must be divisible by 128");

    auto out = at::empty_like(input);
    if (total_rows == 0) return out;

    const void* pre_ptr = pre_scale_opt.has_value() ? pre_scale_opt->data_ptr() : nullptr;
    const void* post_ptr = post_scale_opt.has_value() ? post_scale_opt->data_ptr() : nullptr;
    int pre_id = pre_scale_opt.has_value() ? scale_dtype_to_id(pre_scale_opt->scalar_type()) : 0;
    int post_id = post_scale_opt.has_value() ? scale_dtype_to_id(post_scale_opt->scalar_type()) : 0;
    int grid = static_cast<int>((total_rows * (D / 128) + 7) / 8);

    if (input.scalar_type() == at::kBFloat16) {
        had128_rows_kernel<__nv_bfloat16><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(input.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            pre_ptr, post_ptr, pre_id, post_id, inv_pre, inv_post,
            total_rows, static_cast<int>(D), static_cast<int>(rows_per_group));
    } else if (input.scalar_type() == at::kHalf) {
        had128_rows_kernel<__half><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __half*>(input.data_ptr()),
            reinterpret_cast<__half*>(out.data_ptr()),
            pre_ptr, post_ptr, pre_id, post_id, inv_pre, inv_post,
            total_rows, static_cast<int>(D), static_cast<int>(rows_per_group));
    } else if (input.scalar_type() == at::kFloat) {
        had128_rows_kernel<float><<<grid, 256, 0, stream>>>(
            input.data_ptr<float>(), out.data_ptr<float>(),
            pre_ptr, post_ptr, pre_id, post_id, inv_pre, inv_post,
            total_rows, static_cast<int>(D), static_cast<int>(rows_per_group));
    } else {
        TORCH_CHECK(false, "had128_rows: unsupported dtype");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Forward declarations from grouped_lora.cu
at::Tensor grouped_lora_in_mm(const at::Tensor& X, const at::Tensor& W, const at::Tensor& offsets, bool trans_w, double alpha);
at::Tensor grouped_lora_out_mm(const at::Tensor& H, const at::Tensor& W, const at::Tensor& offsets, bool trans_w, double alpha, const c10::optional<at::Tensor>& out_add_opt);
at::Tensor grouped_lora_wgrad_mm(const at::Tensor& A, const at::Tensor& B, const at::Tensor& offsets, bool trans_out, double alpha);

}  // namespace exl3_fusion

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("routing_finalize", &exl3_fusion::routing_finalize, "MoE routing finalize");
    m.def("fused_gather_had128_quant", &exl3_fusion::fused_gather_had128_quant, "Fused gather + suh + H128 + quant (1D or 2D block scales)");
    m.def("fused_swiglu_had128_quant", &exl3_fusion::fused_swiglu_had128_quant, "Fused SwiGLU + suh_dn + H128 + quant (1D or 2D block scales)");
    m.def("fused_swiglu_bwd_had128_quant", &exl3_fusion::fused_swiglu_bwd_had128_quant, "Fused SwiGLU bwd + svh_gu + H128 + quant (1D or 2D block scales)");
    m.def("fused_weighted_scatter_fwd", &exl3_fusion::fused_weighted_scatter_fwd, "Fused deterministic weighted scatter forward");
    m.def("fused_gather_bwd_reduce", &exl3_fusion::fused_gather_bwd_reduce, "Fused deterministic gather backward reduce");
    m.def("fused_scatter_bwd_had128_quant", &exl3_fusion::fused_scatter_bwd_had128_quant, "Fused scatter bwd + d_prob + svh_dn + H128 + quant");
    m.def("fused_expert_scale_bwd", &exl3_fusion::fused_expert_scale_bwd, "Fused per-expert diagonal scale backward");
    m.def("fused_expert_scale_fwd", &exl3_fusion::fused_expert_scale_fwd, "Fused per-expert diagonal scale forward");
    m.def("had128_rows", &exl3_fusion::had128_rows, "Batched 128-pt Sylvester Hadamard along last dim");
    m.def("grouped_lora_in_mm", &exl3_fusion::grouped_lora_in_mm, "Fast BF16 TC grouped LoRA input projection");
    m.def("grouped_lora_out_mm", &exl3_fusion::grouped_lora_out_mm, "Fast BF16 TC grouped LoRA output projection + optional fused add");
    m.def("grouped_lora_wgrad_mm", &exl3_fusion::grouped_lora_wgrad_mm, "Fast BF16 TC grouped LoRA weight gradient");
}
