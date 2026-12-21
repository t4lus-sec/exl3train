#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace trellis_train {

struct LaunchParams {
    uint16_t* trellis;
    void* dense;             // BF16 / FP16 / FP32
    int8_t* r_int8;
    uint8_t* r_int4;
    half* r_scale;
    void* out_q;
    const uint8_t* dirty_mask;
    const int32_t* dirty_ids;
    int32_t* stats;
    float* tile_delta_sq;    // optional [E, tk, tn] fp32 reset to 0 on commit/clear
    int total_tiles;
    int num_launch_tiles;
    int tk;
    int tn;
    int scalar_code;         // 0=bf16, 1=fp16, 2=fp32
    int mode;                // 0=direct, 1=ef_dense, 2=ef_int8, 3=ef_int4
    int beam_width;          // 8, 16, 32, 64, 128
    int lookahead;           // 1 or 2
    bool seeded;
    bool monotonic;
    float tau_sq;
    float dither_std;
    float temperature;
    float overrelax_target_rms; // > 0 enables Over-Relaxed Sparse Unbiased Trellis Commit (ORSC)
    float overrelax_max_lam;    // max amplification factor (e.g. 20.0 for EF-ORSC, 256.0 for 0-RAM)
    uint32_t rng_seed;
    cudaStream_t stream;
};

template <int K_CODE>
void launch_beam_viterbi_k(const LaunchParams& p);

template <int K_CODE>
void launch_trellis_bcd_k(
    uint16_t* trellis, const void* target, int scalar_code,
    int total_tiles, int tk, int tn, int sweeps, cudaStream_t stream);

} // namespace trellis_train
