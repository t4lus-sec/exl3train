#pragma once

#include "beam_viterbi.cuh"
#include <cstdio>

namespace trellis_train {

template <int K_CODE, int B, int LA, int MODE, typename ScalarT>
static void dispatch_one(const LaunchParams& p) {
    if (p.num_launch_tiles <= 0) return;

    using Spec = RateSpec<K_CODE>;
    constexpr int BRIDGE_START = Spec::FIRST_FORCED - LA;

    if constexpr (B <= 32) {
        // 1 WARP (32 threads) per block -> 7 to 11 blocks/SM on Blackwell sm_120!
        constexpr int TILES_PER_BLOCK = 32 / B;
        constexpr bool PACKED_1B = (B <= 16) || (B == 32 && (K_CODE <= 2 || K_CODE >= 5));
        constexpr size_t BP_PARENT_BYTES = (size_t)BRIDGE_START * B;
        constexpr size_t BP_BITS_BYTES = PACKED_1B ? 0 : (size_t)BRIDGE_START * (B / 2);
        constexpr size_t PER_TILE_RAW = 256 * sizeof(half) + 32 * sizeof(uint32_t) + 256 + BP_PARENT_BYTES + BP_BITS_BYTES;
        constexpr size_t PER_TILE_BYTES = (PER_TILE_RAW + 15) & ~size_t(15);
        constexpr size_t SMEM_BYTES = (size_t)TILES_PER_BLOCK * PER_TILE_BYTES;

        int grid = (p.num_launch_tiles + TILES_PER_BLOCK - 1) / TILES_PER_BLOCK;
        auto kernel = beam_viterbi_subwarp_kernel<K_CODE, B, LA, MODE, ScalarT>;
        if constexpr (SMEM_BYTES > 48 * 1024) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
        }
        kernel<<<grid, 32, SMEM_BYTES, p.stream>>>(
            p.trellis,
            reinterpret_cast<ScalarT*>(p.dense),
            p.r_int8,
            p.r_int4,
            p.r_scale,
            reinterpret_cast<ScalarT*>(p.out_q),
            p.dirty_mask,
            p.dirty_ids,
            p.stats,
            p.tile_delta_sq,
            p.total_tiles,
            p.num_launch_tiles,
            p.tk,
            p.tn,
            p.seeded,
            p.monotonic,
            p.tau_sq,
            p.dither_std,
            p.temperature,
            p.overrelax_target_rms,
            p.overrelax_max_lam,
            p.rng_seed
        );
    } else {
        // Compact SMEM: B=64 -> ~25 KB (4 blocks/SM), B=128 -> ~49.5 KB (2 blocks/SM on 101 KB Blackwell!)
        constexpr size_t SMEM_BYTES =
            256 * sizeof(half) +
            B * sizeof(uint32_t) +
            B * sizeof(uint16_t) +
            32 * sizeof(uint32_t) +
            2 * sizeof(uint32_t) +
            16 * sizeof(int) +
            256 +
            (size_t)BRIDGE_START * B +
            (size_t)BRIDGE_START * (B / 2);

        int grid = p.num_launch_tiles;
        auto kernel = beam_viterbi_block_kernel<K_CODE, B, LA, MODE, ScalarT>;
        if constexpr (SMEM_BYTES > 48 * 1024) {
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
        }
        kernel<<<grid, B, SMEM_BYTES, p.stream>>>(
            p.trellis,
            reinterpret_cast<ScalarT*>(p.dense),
            p.r_int8,
            p.r_int4,
            p.r_scale,
            reinterpret_cast<ScalarT*>(p.out_q),
            p.dirty_mask,
            p.dirty_ids,
            p.stats,
            p.tile_delta_sq,
            p.total_tiles,
            p.num_launch_tiles,
            p.tk,
            p.tn,
            p.seeded,
            p.monotonic,
            p.tau_sq,
            p.dither_std,
            p.temperature,
            p.overrelax_target_rms,
            p.overrelax_max_lam,
            p.rng_seed
        );
    }
}

template <int K_CODE, int B, int LA, int MODE>
static void dispatch_scalar(const LaunchParams& p) {
    if (p.scalar_code == 0)      dispatch_one<K_CODE, B, LA, MODE, __nv_bfloat16>(p);
    else if (p.scalar_code == 1) dispatch_one<K_CODE, B, LA, MODE, half>(p);
    else                         dispatch_one<K_CODE, B, LA, MODE, float>(p);
}

template <int K_CODE, int B, int LA>
static void dispatch_mode(const LaunchParams& p) {
    if (p.mode == 0)      dispatch_scalar<K_CODE, B, LA, 0>(p);
    else if (p.mode == 1) dispatch_scalar<K_CODE, B, LA, 1>(p);
    else if (p.mode == 2) dispatch_one<K_CODE, B, LA, 2, __nv_bfloat16>(p);
    else                  dispatch_one<K_CODE, B, LA, 3, __nv_bfloat16>(p);
}

template <int K_CODE, int B>
static void dispatch_la(const LaunchParams& p) {
    if (p.lookahead <= 1) dispatch_mode<K_CODE, B, 1>(p);
    else                  dispatch_mode<K_CODE, B, 2>(p);
}

template <int K_CODE>
void launch_beam_viterbi_k(const LaunchParams& p) {
    switch (p.beam_width) {
        case 8:   dispatch_la<K_CODE, 8>(p); break;
        case 16:  dispatch_la<K_CODE, 16>(p); break;
        case 32:  dispatch_la<K_CODE, 32>(p); break;
        case 64:  dispatch_la<K_CODE, 64>(p); break;
        case 128: dispatch_la<K_CODE, 128>(p); break;
        default:  dispatch_la<K_CODE, 32>(p); break;
    }
}

template <int K_CODE>
void launch_trellis_bcd_k(
    uint16_t* trellis, const void* target, int scalar_code,
    int total_tiles, int tk, int tn, int sweeps, cudaStream_t stream
) {
    if (total_tiles <= 0) return;
    int grid = (total_tiles + 3) / 4;
    if (scalar_code == 0) {
        trellis_bcd_kernel<K_CODE, __nv_bfloat16><<<grid, 128, 0, stream>>>(
            trellis, reinterpret_cast<const __nv_bfloat16*>(target), total_tiles, tk, tn, sweeps);
    } else if (scalar_code == 1) {
        trellis_bcd_kernel<K_CODE, half><<<grid, 128, 0, stream>>>(
            trellis, reinterpret_cast<const half*>(target), total_tiles, tk, tn, sweeps);
    } else {
        trellis_bcd_kernel<K_CODE, float><<<grid, 128, 0, stream>>>(
            trellis, reinterpret_cast<const float*>(target), total_tiles, tk, tn, sweeps);
    }
}

} // namespace trellis_train
