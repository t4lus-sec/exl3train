#include "beam_viterbi.cuh"

namespace trellis_train {

// Fast Stochastic-Rounding Compressed Residual Update (eliminates INT4/INT8 residual underflow!)
template <int R_MODE, typename GradT>
__global__ __launch_bounds__(256)
void ef_update_residual_sr_kernel(
    GradT* __restrict__ g_r_dense,
    int8_t* __restrict__ g_r_int8,
    uint8_t* __restrict__ g_r_int4,
    half* __restrict__ g_r_scale,
    int8_t* __restrict__ g_m_int8,
    half* __restrict__ g_m_scale,
    const float* __restrict__ g_v_row,
    const float* __restrict__ g_v_col,
    const float* __restrict__ g_v_mean,
    const GradT* __restrict__ g_grad,
    const int32_t* __restrict__ g_counts,
    uint8_t* __restrict__ g_dirty_mask,
    float* __restrict__ g_tile_mse,
    float* __restrict__ g_tile_delta_sq,
    int total_tiles,
    int tk,
    int tn,
    int opt_mode,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float tau_sq,
    float max_step_abs,
    uint32_t rng_seed
) {
    const int tile_idx = blockIdx.x;
    if (tile_idx >= total_tiles) return;
    const int i = threadIdx.x;

    const int tiles_per_e = tk * tn;
    const int e_idx = tile_idx / tiles_per_e;
    if (g_counts != nullptr && g_counts[e_idx] == 0) {
        if (g_dirty_mask != nullptr && i == 0) g_dirty_mask[tile_idx] = 0;
        return;
    }

    const int rem_t = tile_idx - e_idx * tiles_per_e;
    const int ti = rem_t / tn;
    const int tj = rem_t - ti * tn;
    const int K_dim = tk * 16;
    const int N_dim = tn * 16;
    const int rm = tc_perm_rowmajor(i);
    const int r = rm >> 4, c = rm & 15;
    const int row = ti * 16 + r;
    const int col = tj * 16 + c;
    const size_t dense_off = ((size_t)e_idx * K_dim + row) * N_dim + col;

    float g = to_f32(g_grad[dense_off]);
    float r_old = 0.0f;
    if constexpr (R_MODE == 1) {
        r_old = to_f32(g_r_dense[dense_off]);
    } else if constexpr (R_MODE == 2) {
        float sc = __half2float(g_r_scale[tile_idx]);
        r_old = (float)g_r_int8[(size_t)tile_idx * 256 + i] * sc;
    } else if constexpr (R_MODE == 3) {
        float sc = __half2float(g_r_scale[tile_idx]);
        uint8_t pb = g_r_int4[(size_t)tile_idx * 128 + (i >> 1)];
        int nib = (i & 1) ? ((pb >> 4) & 0xF) : (pb & 0xF);
        r_old = (float)(nib - 8) * sc;
    }

    float delta = 0.0f;
    float m_new = 0.0f;
    bool write_m = false;

    if (opt_mode == 0) {
        delta = -lr * g;
    } else if (opt_mode == 1) {
        float sgn = (g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f);
        delta = -lr * sgn;
    } else if (opt_mode == 2) {
        float m_sc = __half2float(g_m_scale[tile_idx]);
        float m_old = (float)g_m_int8[(size_t)tile_idx * 256 + i] * m_sc;
        float upd = beta1 * m_old + (1.0f - beta1) * g;
        float sgn = (upd > 0.0f) ? 1.0f : ((upd < 0.0f) ? -1.0f : 0.0f);
        delta = -lr * sgn;
        m_new = beta2 * m_old + (1.0f - beta2) * g;
        write_m = true;
    } else if (opt_mode == 3) {
        float vr = g_v_row[(size_t)e_idx * K_dim + row];
        float vc = g_v_col[(size_t)e_idx * N_dim + col];
        float vm = fmaxf(g_v_mean[e_idx], 1e-30f);
        float v_est = fmaxf((vr * vc) / vm, 0.0f);
        delta = -lr * g / (sqrtf(v_est) + eps);
    } else if (opt_mode == 4) {
        float m_sc = __half2float(g_m_scale[tile_idx]);
        float m_old = (float)g_m_int8[(size_t)tile_idx * 256 + i] * m_sc;
        m_new = beta1 * m_old + (1.0f - beta1) * g;
        write_m = true;
        if (g_v_row != nullptr && g_v_col != nullptr && g_v_mean != nullptr) {
            float vr = g_v_row[(size_t)e_idx * K_dim + row];
            float vc = g_v_col[(size_t)e_idx * N_dim + col];
            float vm = fmaxf(g_v_mean[e_idx], 1e-30f);
            float v_est = fmaxf((vr * vc) / vm, 0.0f);
            delta = -lr * m_new / (sqrtf(v_est) + eps);
        } else {
            delta = -lr * m_new;
        }
    }

    if (max_step_abs > 0.0f) {
        delta = fminf(fmaxf(delta, -max_step_abs), max_step_abs);
    }
    float r_new = r_old + delta;

    __shared__ float s_mse[8];
    __shared__ float s_dmse[8];
    __shared__ float s_ramax[8];
    __shared__ float s_mamax[8];
    __shared__ float s_r_tmp[256];

    float sq = r_new * r_new;
    float dsq = delta * delta;
    float ra = fabsf(r_new);
    float ma = write_m ? fabsf(m_new) : 0.0f;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off, 32);
        dsq += __shfl_xor_sync(0xFFFFFFFFu, dsq, off, 32);
        ra = fmaxf(ra, __shfl_xor_sync(0xFFFFFFFFu, ra, off, 32));
        ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, off, 32));
    }
    if ((i & 31) == 0) {
        s_mse[i >> 5] = sq;
        s_dmse[i >> 5] = dsq;
        s_ramax[i >> 5] = ra;
        s_mamax[i >> 5] = ma;
    }
    if constexpr (R_MODE == 3) s_r_tmp[i] = r_new;
    __syncthreads();

    float tot_mse = 0.0f, tot_dmse = 0.0f, tile_ramax = 0.0f, tile_mamax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_mse += s_mse[w];
        tot_dmse += s_dmse[w];
        tile_ramax = fmaxf(tile_ramax, s_ramax[w]);
        tile_mamax = fmaxf(tile_mamax, s_mamax[w]);
    }

    if constexpr (R_MODE == 1) {
        g_r_dense[dense_off] = from_f32<GradT>(r_new);
    } else if constexpr (R_MODE == 2) {
        float new_sc = fmaxf(tile_ramax / 127.0f, 1e-7f);
        if (i == 0) g_r_scale[tile_idx] = __float2half_rn(new_sc);
        float u = rand_uniform01(rng_seed, (uint32_t)tile_idx, (uint32_t)i);
        float scaled = fminf(fmaxf(r_new / new_sc, -127.0f), 127.0f);
        int q = (int)floorf(scaled + u);
        q = min(max(q, -127), 127);
        g_r_int8[(size_t)tile_idx * 256 + i] = (int8_t)q;
    } else if constexpr (R_MODE == 3) {
        float new_sc = fmaxf(tile_ramax / 7.0f, 1e-7f);
        if (i == 0) g_r_scale[tile_idx] = __float2half_rn(new_sc);
        if (i < 128) {
            float inv_sc = 1.0f / new_sc;
            float u0 = rand_uniform01(rng_seed, (uint32_t)tile_idx, (uint32_t)(2 * i));
            float u1 = rand_uniform01(rng_seed, (uint32_t)tile_idx, (uint32_t)(2 * i + 1));
            float s0 = fminf(fmaxf(s_r_tmp[2 * i] * inv_sc, -7.0f), 7.0f);
            float s1 = fminf(fmaxf(s_r_tmp[2 * i + 1] * inv_sc, -7.0f), 7.0f);
            int q0 = min(max((int)floorf(s0 + u0), -7), 7) + 8;
            int q1 = min(max((int)floorf(s1 + u1), -7), 7) + 8;
            g_r_int4[(size_t)tile_idx * 128 + i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }

    if (write_m) {
        float m_sc = fmaxf(tile_mamax / 127.0f, 1e-7f);
        if (i == 0) g_m_scale[tile_idx] = __float2half_rn(m_sc);
        float um = rand_uniform01(rng_seed ^ 0xA5A5A5A5u, (uint32_t)tile_idx, (uint32_t)i);
        float sm = fminf(fmaxf(m_new / m_sc, -127.0f), 127.0f);
        int qm = min(max((int)floorf(sm + um), -127), 127);
        g_m_int8[(size_t)tile_idx * 256 + i] = (int8_t)qm;
    }

    if (i == 0) {
        if (g_tile_mse != nullptr) g_tile_mse[tile_idx] = tot_mse;
        float check_sq = tot_mse;
        if (g_tile_delta_sq != nullptr) {
            float acc = g_tile_delta_sq[tile_idx] + tot_dmse;
            g_tile_delta_sq[tile_idx] = acc;
            check_sq = acc;
        }
        if (g_dirty_mask != nullptr) g_dirty_mask[tile_idx] = (check_sq > tau_sq) ? 1u : 0u;
    }
}

void launch_ef_update_residual(
    int r_mode,          // 1=dense, 2=int8, 3=int4
    int grad_scalar_code,// 0=bf16, 1=fp16, 2=fp32
    void* r_dense,
    int8_t* r_int8,
    uint8_t* r_int4,
    half* r_scale,
    int8_t* m_int8,
    half* m_scale,
    const float* v_row,
    const float* v_col,
    const float* v_mean,
    const void* grad,
    const int32_t* counts,
    uint8_t* dirty_mask,
    float* tile_mse,
    float* tile_delta_sq,
    int total_tiles,
    int tk,
    int tn,
    int opt_mode,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float tau_sq,
    float max_step_abs,
    uint32_t rng_seed,
    cudaStream_t stream
) {
    if (total_tiles <= 0) return;

    auto dispatch = [&](auto tag_r, auto tag_g) {
        constexpr int RM = decltype(tag_r)::value;
        using GT = typename decltype(tag_g)::type;
        ef_update_residual_sr_kernel<RM, GT><<<total_tiles, 256, 0, stream>>>(
            reinterpret_cast<GT*>(r_dense),
            r_int8, r_int4, r_scale,
            m_int8, m_scale,
            v_row, v_col, v_mean,
            reinterpret_cast<const GT*>(grad),
            counts, dirty_mask, tile_mse, tile_delta_sq,
            total_tiles, tk, tn,
            opt_mode, lr, beta1, beta2, eps, tau_sq, max_step_abs, rng_seed
        );
    };

    struct BF16Tag { using type = __nv_bfloat16; };
    struct FP16Tag { using type = half; };
    struct FP32Tag { using type = float; };

    if (r_mode == 1) {
        if (grad_scalar_code == 0)      dispatch(std::integral_constant<int, 1>{}, BF16Tag{});
        else if (grad_scalar_code == 1) dispatch(std::integral_constant<int, 1>{}, FP16Tag{});
        else                            dispatch(std::integral_constant<int, 1>{}, FP32Tag{});
    } else if (r_mode == 2) {
        if (grad_scalar_code == 0)      dispatch(std::integral_constant<int, 2>{}, BF16Tag{});
        else if (grad_scalar_code == 1) dispatch(std::integral_constant<int, 2>{}, FP16Tag{});
        else                            dispatch(std::integral_constant<int, 2>{}, FP32Tag{});
    } else {
        if (grad_scalar_code == 0)      dispatch(std::integral_constant<int, 3>{}, BF16Tag{});
        else if (grad_scalar_code == 1) dispatch(std::integral_constant<int, 3>{}, FP16Tag{});
        else                            dispatch(std::integral_constant<int, 3>{}, FP32Tag{});
    }
}

// Helper: unpack INT8 / INT4 tile-compressed residual to dense [E, K, N] float32 (for diagnostics/in-flight check)
template <int R_MODE>
__global__ __launch_bounds__(256)
void unpack_compressed_residual_kernel(
    float* __restrict__ g_out,
    const int8_t* __restrict__ g_r_int8,
    const uint8_t* __restrict__ g_r_int4,
    const half* __restrict__ g_r_scale,
    int total_tiles,
    int tk,
    int tn
) {
    int tile_idx = blockIdx.x;
    if (tile_idx >= total_tiles) return;
    int i = threadIdx.x;
    int tiles_per_e = tk * tn;
    int e_idx = tile_idx / tiles_per_e;
    int rem = tile_idx - e_idx * tiles_per_e;
    int ti = rem / tn;
    int tj = rem - ti * tn;
    int K_dim = tk * 16;
    int N_dim = tn * 16;
    int rm = tc_perm_rowmajor(i);
    int r = rm >> 4, c = rm & 15;
    size_t off = ((size_t)e_idx * K_dim + (size_t)ti * 16 + r) * N_dim + (size_t)tj * 16 + c;
    float sc = __half2float(g_r_scale[tile_idx]);
    float val = 0.0f;
    if constexpr (R_MODE == 2) {
        val = (float)g_r_int8[(size_t)tile_idx * 256 + i] * sc;
    } else {
        uint8_t pb = g_r_int4[(size_t)tile_idx * 128 + (i >> 1)];
        int nib = (i & 1) ? ((pb >> 4) & 0xF) : (pb & 0xF);
        val = (float)(nib - 8) * sc;
    }
    g_out[off] = val;
}

void launch_unpack_compressed_residual(
    int r_mode, float* out, const int8_t* r_int8, const uint8_t* r_int4, const half* r_scale,
    int total_tiles, int tk, int tn, cudaStream_t stream
) {
    if (total_tiles <= 0) return;
    if (r_mode == 2) {
        unpack_compressed_residual_kernel<2><<<total_tiles, 256, 0, stream>>>(
            out, r_int8, r_int4, r_scale, total_tiles, tk, tn);
    } else {
        unpack_compressed_residual_kernel<3><<<total_tiles, 256, 0, stream>>>(
            out, r_int8, r_int4, r_scale, total_tiles, tk, tn);
    }
}

// Helper: pack dense [E, K, N] float32/bf16 residual into INT8 / INT4 tile-compressed residual
template <int R_MODE, typename ScalarT>
__global__ __launch_bounds__(256)
void pack_compressed_residual_kernel(
    const ScalarT* __restrict__ g_in,
    int8_t* __restrict__ g_r_int8,
    uint8_t* __restrict__ g_r_int4,
    half* __restrict__ g_r_scale,
    int total_tiles,
    int tk,
    int tn
) {
    int tile_idx = blockIdx.x;
    if (tile_idx >= total_tiles) return;
    int i = threadIdx.x;
    int tiles_per_e = tk * tn;
    int e_idx = tile_idx / tiles_per_e;
    int rem = tile_idx - e_idx * tiles_per_e;
    int ti = rem / tn;
    int tj = rem - ti * tn;
    int K_dim = tk * 16;
    int N_dim = tn * 16;
    int rm = tc_perm_rowmajor(i);
    int r = rm >> 4, c = rm & 15;
    size_t off = ((size_t)e_idx * K_dim + (size_t)ti * 16 + r) * N_dim + (size_t)tj * 16 + c;
    float v = to_f32(g_in[off]);

    __shared__ float s_amax[8];
    __shared__ float s_tmp[256];
    float a = fabsf(v);
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        a = fmaxf(a, __shfl_xor_sync(0xFFFFFFFFu, a, step, 32));
    }
    if ((i & 31) == 0) s_amax[i >> 5] = a;
    if constexpr (R_MODE == 3) s_tmp[i] = v;
    __syncthreads();
    float amax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) amax = fmaxf(amax, s_amax[w]);

    constexpr float QMAX = (R_MODE == 2) ? 127.0f : 7.0f;
    float sc = fmaxf(amax / QMAX, 1e-7f);
    if (i == 0) g_r_scale[tile_idx] = __float2half_rn(sc);
    if constexpr (R_MODE == 2) {
        int q = __float2int_rn(fminf(fmaxf(v / sc, -127.0f), 127.0f));
        g_r_int8[(size_t)tile_idx * 256 + i] = (int8_t)q;
    } else if (i < 128) {
        float inv_sc = 1.0f / sc;
        int q0 = __float2int_rn(fminf(fmaxf(s_tmp[2 * i] * inv_sc, -7.0f), 7.0f)) + 8;
        int q1 = __float2int_rn(fminf(fmaxf(s_tmp[2 * i + 1] * inv_sc, -7.0f), 7.0f)) + 8;
        g_r_int4[(size_t)tile_idx * 128 + i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
}

void launch_pack_compressed_residual(
    int r_mode, int scalar_code, const void* in, int8_t* r_int8, uint8_t* r_int4, half* r_scale,
    int total_tiles, int tk, int tn, cudaStream_t stream
) {
    if (total_tiles <= 0) return;
    if (r_mode == 2) {
        if (scalar_code == 0)
            pack_compressed_residual_kernel<2, __nv_bfloat16><<<total_tiles, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(in), r_int8, r_int4, r_scale, total_tiles, tk, tn);
        else if (scalar_code == 1)
            pack_compressed_residual_kernel<2, half><<<total_tiles, 256, 0, stream>>>(
                reinterpret_cast<const half*>(in), r_int8, r_int4, r_scale, total_tiles, tk, tn);
        else
            pack_compressed_residual_kernel<2, float><<<total_tiles, 256, 0, stream>>>(
                reinterpret_cast<const float*>(in), r_int8, r_int4, r_scale, total_tiles, tk, tn);
    } else {
        if (scalar_code == 0)
            pack_compressed_residual_kernel<3, __nv_bfloat16><<<total_tiles, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(in), r_int8, r_int4, r_scale, total_tiles, tk, tn);
        else if (scalar_code == 1)
            pack_compressed_residual_kernel<3, half><<<total_tiles, 256, 0, stream>>>(
                reinterpret_cast<const half*>(in), r_int8, r_int4, r_scale, total_tiles, tk, tn);
        else
            pack_compressed_residual_kernel<3, float><<<total_tiles, 256, 0, stream>>>(
                reinterpret_cast<const float*>(in), r_int8, r_int4, r_scale, total_tiles, tk, tn);
    }
}

} // namespace trellis_train
