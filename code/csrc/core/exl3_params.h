#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace exl3_core {

struct GroupedExl3Params
{
    const uint8_t*  A;                // [T_cat, K_red] int8 or fp8_e4m3
    const float*    row_scales;       // [T_cat] or [T_cat, K_red / 128]
    const uint16_t* trellis;          // [E_tier, K_orig/16, N_orig/16, tile_u16]
    const void*     post_scale;       // [E_scale, N_out] bf16 / fp16 or nullptr (svh for fwd, suh for dgrad)
    const int32_t*  offsets;          // [E_total] exclusive-end cumsum
    const int32_t*  tier_expert_ids;  // optional [E_tier] global expert ids for mixed-K dispatch (nullptr => 0..E_tier-1)
    void*           Y;                // [T_cat, N_out] bf16 / fp16 / fp32
    int             E_tier;           // number of experts in this trellis bank (== E_total when uniform-K)
    int             T_cat;
    int             K_orig;           // weight K dim (multiple of 128)
    int             N_orig;           // weight N dim (multiple of 128)
    int             out_dtype;        // 0 = bf16, 1 = fp16, 2 = fp32
    int             scale_dtype;      // 0 = none, 1 = bf16, 2 = fp16
    bool            apply_out_had;
    bool            post_scale_is_global; // true: index post_scale by global expert_id; false: by tier index ti
};

template <int BITS, bool HALF>
void launch_exl3_grouped_bitrate(
    const GroupedExl3Params& p,
    bool transposed,
    bool is_fp8,
    int bm,
    bool block_scale,
    cudaStream_t stream);

struct GroupedWgradParams
{
    const uint8_t* X;            // [T_cat, K] int8 or fp8_e4m3
    const float*   x_scales;     // [T_cat] or [T_cat, K/128]
    const uint8_t* dY;           // [T_cat, N] int8 or fp8_e4m3
    const float*   dy_scales;    // [T_cat] or [T_cat, N/128]
    const int32_t* offsets;      // [E] exclusive-end cumsum
    void*          out;          // [E_chunk, K, N] bf16 / fp16 / fp32
    float*         tile_norms;   // optional [E_chunk, K/16, N/16] fp32
    float          alpha;
    int            E;
    int            expert_start;
    int            expert_end;
    int            T_cat;
    int            K;
    int            N;
    int            out_dtype;    // 0 = bf16, 1 = fp16, 2 = fp32
};

void launch_exl3_grouped_wgrad(
    const GroupedWgradParams& p,
    bool is_fp8,
    bool block_x,
    bool block_y,
    bool accumulate,
    bool return_norms,
    cudaStream_t stream);

}  // namespace exl3_core
