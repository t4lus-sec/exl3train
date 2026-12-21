#pragma once

#include "exl3_grouped_kernel.cuh"
#include <mutex>

namespace exl3_core {

template <typename KernelFn>
static inline void ensure_max_smem_carveout(KernelFn fn)
{
    // Call once per kernel function per process (very cheap via static bool)
    static std::once_flag flag;
    std::call_once(flag, [&]() {
        cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
    });
}

template <int BITS, bool HALF, bool TRANSPOSED, bool IS_FP8, int BM, bool BLOCK_SCALE>
static inline void launch_one(const GroupedExl3Params& p, cudaStream_t stream)
{
    auto fn = exl3_grouped_gemm_kernel<BITS, HALF, TRANSPOSED, IS_FP8, BM, BLOCK_SCALE>;
    ensure_max_smem_carveout(fn);
    const int N_out = TRANSPOSED ? p.K_orig : p.N_orig;
    const int grid_n = N_out / 128;
    const int max_m_tiles = (p.T_cat / BM) + p.E_tier;
    const int total_blocks = max_m_tiles * grid_n;
    if (total_blocks <= 0) return;
    fn<<<dim3(total_blocks), dim3(256), 0, stream>>>(p);
}

template <int BITS, bool HALF, bool TRANSPOSED, bool IS_FP8, bool BLOCK_SCALE>
static inline void dispatch_bm(const GroupedExl3Params& p, int bm, cudaStream_t stream)
{
    switch (bm)
    {
        case 16:  launch_one<BITS, HALF, TRANSPOSED, IS_FP8, 16,  BLOCK_SCALE>(p, stream); break;
        case 32:  launch_one<BITS, HALF, TRANSPOSED, IS_FP8, 32,  BLOCK_SCALE>(p, stream); break;
        case 64:  launch_one<BITS, HALF, TRANSPOSED, IS_FP8, 64,  BLOCK_SCALE>(p, stream); break;
        case 128: launch_one<BITS, HALF, TRANSPOSED, IS_FP8, 128, BLOCK_SCALE>(p, stream); break;
        default:  launch_one<BITS, HALF, TRANSPOSED, IS_FP8, 64,  BLOCK_SCALE>(p, stream); break;
    }
}

template <int BITS, bool HALF>
void launch_exl3_grouped_bitrate(
    const GroupedExl3Params& p,
    bool transposed,
    bool is_fp8,
    int bm,
    bool block_scale,
    cudaStream_t stream)
{
    if (!transposed)
    {
        if (!is_fp8)
        {
            if (!block_scale) dispatch_bm<BITS, HALF, false, false, false>(p, bm, stream);
            else              dispatch_bm<BITS, HALF, false, false, true >(p, bm, stream);
        }
        else
        {
            if (!block_scale) dispatch_bm<BITS, HALF, false, true,  false>(p, bm, stream);
            else              dispatch_bm<BITS, HALF, false, true,  true >(p, bm, stream);
        }
    }
    else
    {
        if (!is_fp8)
        {
            if (!block_scale) dispatch_bm<BITS, HALF, true,  false, false>(p, bm, stream);
            else              dispatch_bm<BITS, HALF, true,  false, true >(p, bm, stream);
        }
        else
        {
            if (!block_scale) dispatch_bm<BITS, HALF, true,  true,  false>(p, bm, stream);
            else              dispatch_bm<BITS, HALF, true,  true,  true >(p, bm, stream);
        }
    }
}

}  // namespace exl3_core
