#pragma once

#include "exl3_decode.cuh"
#include "exl3_params.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <type_traits>

namespace exl3_core {

__device__ __forceinline__ uint32_t smem_u32(const void* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16_pred(uint32_t smem_addr, const void* gmem, bool pred)
{
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem), "r"(src_size));
}

__device__ __forceinline__ void cp_async16(uint32_t smem_addr, const void* gmem)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem));
}

__device__ __forceinline__ void cp_async_commit()
{
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait()
{
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t smem_addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_addr));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(float* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Kernel parameters defined in exl3_params.h

// Unified Zero-Materialization Grouped MoE EXL3 Forward & Transposed Backward (dgrad) Kernel.
//
// Design:
//   - 8 warps (256 threads), WARPS_M = 1, WARPS_N = 8 -> BN = 128, WN = 16 (NT = 2).
//   - ZERO redundant weight decoding across warps: each warp owns 1 unique 16-col strip of output!
//   - BK = 64 reduction step (two m16n8k32 sub-steps per stage), 3-4 cp.async pipeline stages in <= 48 KB SMEM.
//   - Zero CPU-GPU sync: inline parallel prefix scan of offsets[] in SMEM + L2-swizzled GROUP_M=8 rasterization.
//   - Fused 128-pt output Hadamard + post-scale (svh for fwd, suh for dgrad) directly to BF16/FP16/FP32.
//   - Supports BOTH 1D per-row scales (BLOCK_SCALE=false) and 2D per-128-block scales (BLOCK_SCALE=true).
template <int BITS, bool HALF, bool TRANSPOSED, bool IS_FP8, int BM, bool BLOCK_SCALE>
__global__ void __launch_bounds__(256, (BM == 128 && BLOCK_SCALE) ? 1 : 2)
exl3_grouped_gemm_kernel(const GroupedExl3Params p)
{
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int THREADS = 256;
    constexpr int MT = BM / 16;
    constexpr int NT = 2;  // 8 warps * 16 cols = 128 cols (BN)
    constexpr int TILE_U16   = 16 * BITS + (HALF ? 8 : 0);
    constexpr int TILE_BYTES = 2 * TILE_U16;
    constexpr int TILE_INT4  = TILE_BYTES / 16;

    // Stage sizes (both 16-byte aligned)
    constexpr int A_STAGE = BM * BK;
    constexpr int B_STAGE = 32 * TILE_BYTES;  // 4*8 tiles (fwd) or 8*4 tiles (dgrad)
    constexpr int STAGE_STRIDE = A_STAGE + B_STAGE;
    constexpr int STAGES = (STAGE_STRIDE * 4 <= 49152) ? 4 : 3;

    // Epilogue staging: stride 132 elements (16B aligned, bank-conflict-free int4/float4 reads)
    constexpr int EP_STRIDE = 132;
    constexpr int EP_ROWS   = (BM <= 32) ? BM : ((STAGES * STAGE_STRIDE <= 24576) ? 32 : 64);
    constexpr int EP_PASSES = BM / EP_ROWS;
    constexpr int EP_BYTES  = EP_ROWS * EP_STRIDE * 4;
    constexpr int SCAN_MIN_BYTES = 4608;  // up to 1024 experts + warp scratch in SMEM
    constexpr int RAW_SMEM  = (STAGES * STAGE_STRIDE > EP_BYTES) ? (STAGES * STAGE_STRIDE) : EP_BYTES;
    constexpr int SMEM_BYTES = (RAW_SMEM > SCAN_MIN_BYTES) ? RAW_SMEM : SCAN_MIN_BYTES;

    static_assert(SMEM_BYTES <= 49152, "SMEM exceeds 48 KB for 2 CTAs/SM");
    static_assert(BM == 16 || BM == 32 || BM == 64 || BM == 128, "Unsupported BM");
    static_assert(TILE_BYTES % 16 == 0, "EXL3 tile bytes must be 16B aligned");

    __shared__ __align__(16) uint8_t smem[SMEM_BYTES];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int K_red = TRANSPOSED ? p.N_orig : p.K_orig;
    const int N_out = TRANSPOSED ? p.K_orig : p.N_orig;
    const int grid_n = N_out / BN;

    // -------------------------------------------------------------------------
    // 1. Zero-sync device-side tile scheduling via parallel prefix sum in SMEM
    //    Supports BOTH uniform-K (tier_expert_ids == nullptr) AND mixed-K tiers
    //    (tier_expert_ids[ti] maps tier index ti -> global expert_id in offsets[])!
    // -------------------------------------------------------------------------
    int32_t* s_tile_end = reinterpret_cast<int32_t*>(smem);
    int32_t* s_warp_sum = s_tile_end + ((p.E_tier + 31) & ~31);

    int running_total = 0;
    for (int base_e = 0; base_e < p.E_tier; base_e += THREADS)
    {
        int ti = base_e + tid;
        int mt = 0;
        if (ti < p.E_tier)
        {
            int orig_e  = (p.tier_expert_ids != nullptr) ? __ldg(p.tier_expert_ids + ti) : ti;
            int end_e   = __ldg(p.offsets + orig_e);
            int start_e = (orig_e == 0) ? 0 : __ldg(p.offsets + orig_e - 1);
            int m_e = end_e - start_e;
            if (m_e > 0) mt = (m_e + BM - 1) / BM;
        }
        // Warp-level inclusive scan
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1)
        {
            int v = __shfl_up_sync(0xffffffffu, mt, off);
            if (lane >= off) mt += v;
        }
        if (lane == 31) s_warp_sum[warp] = mt;
        __syncthreads();

        if (warp == 0)
        {
            int ws = (lane < 8) ? s_warp_sum[lane] : 0;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1)
            {
                int v = __shfl_up_sync(0xffffffffu, ws, off);
                if (lane >= off) ws += v;
            }
            if (lane < 8) s_warp_sum[lane] = ws;
        }
        __syncthreads();

        int warp_prefix = (warp == 0) ? 0 : s_warp_sum[warp - 1];
        if (ti < p.E_tier) s_tile_end[ti] = running_total + warp_prefix + mt;
        running_total += s_warp_sum[7];
        __syncthreads();
    }

    const int total_m_tiles = running_total;
    const int total_active_ctas = total_m_tiles * grid_n;
    const int bid = blockIdx.x;
    if (bid >= total_active_ctas) return;

    // L2-friendly GROUP_M=8 swizzled tile rasterization:
    // adjacent CTAs share expert weights along N across up to 8 M-tiles
    constexpr int GROUP_M = 8;
    const int group_size = GROUP_M * grid_n;
    const int group      = bid / group_size;
    const int first_m    = group * GROUP_M;
    const int gm_eff     = min(GROUP_M, total_m_tiles - first_m);
    const int in_group   = bid - group * group_size;
    const int global_m_tile = first_m + (in_group % gm_eff);
    const int n_tile        = in_group / gm_eff;

    // Binary search tier index ti such that s_tile_end[ti] > global_m_tile
    int lo = 0, hi = p.E_tier - 1;
    while (lo < hi)
    {
        int mid = (lo + hi) >> 1;
        if (s_tile_end[mid] <= global_m_tile) lo = mid + 1;
        else hi = mid;
    }
    const int tier_idx     = lo;
    const int expert_id    = (p.tier_expert_ids != nullptr) ? __ldg(p.tier_expert_ids + tier_idx) : tier_idx;
    const int tile_start_e = (tier_idx == 0) ? 0 : s_tile_end[tier_idx - 1];
    const int local_m_tile = global_m_tile - tile_start_e;
    const int expert_row_start = (expert_id == 0) ? 0 : __ldg(p.offsets + expert_id - 1);
    const int expert_row_end   = __ldg(p.offsets + expert_id);
    const int row_base = expert_row_start + local_m_tile * BM;
    const int m_valid  = min(BM, expert_row_end - row_base);

    // Ensure all threads finish reading s_tile_end before reusing smem for GEMM stages
    __syncthreads();

    // -------------------------------------------------------------------------
    // 2. Precompute pointers, XOR-swizzled SMEM addresses, and decode metadata
    // -------------------------------------------------------------------------
    const uint32_t smem_base = smem_u32(smem);

    // A global->SMEM setup: BM rows x 64 bytes = BM * 4 int4 chunks
    constexpr int A_CHUNKS = BM * 4;
    constexpr int A_ITERS  = (A_CHUNKS + THREADS - 1) / THREADS;
    const uint8_t* gA_ptr[A_ITERS];
    uint32_t       sA_wr[A_ITERS];
    bool           predA[A_ITERS];
    #pragma unroll
    for (int u = 0; u < A_ITERS; ++u)
    {
        int idx = u * THREADS + tid;
        int r  = idx >> 2;
        int ch = idx & 3;
        int sw = ch ^ ((r >> 1) & 3);
        bool valid_chunk = (idx < A_CHUNKS);
        predA[u] = valid_chunk && (r < m_valid);
        int grow = predA[u] ? (row_base + r) : 0;
        gA_ptr[u] = p.A + static_cast<size_t>(grow) * K_red + ch * 16;
        sA_wr[u]  = smem_base + (valid_chunk ? (r * BK + sw * 16) : 0);
    }

    // A SMEM->reg ldmatrix addresses (XOR-swizzled, bank-conflict-free)
    const int lrow   = lane & 15;
    const int lchunk = lane >> 4;
    uint32_t sA_rd[MT][2];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
    {
        int ra = i * 16 + lrow;
        int sw = (ra >> 1) & 3;
        sA_rd[i][0] = smem_base + ra * BK + (lchunk ^ sw) * 16;
        sA_rd[i][1] = smem_base + ra * BK + ((2 + lchunk) ^ sw) * 16;
    }

    // B (EXL3 trellis) global->SMEM setup: 32 tiles * TILE_INT4 chunks
    const int blocks_k_orig = p.K_orig >> 4;
    const int blocks_n_orig = p.N_orig >> 4;
    const size_t expert_trellis_stride_i4 =
        static_cast<size_t>(blocks_k_orig) * blocks_n_orig * TILE_INT4;
    const int4* gB_expert =
        reinterpret_cast<const int4*>(p.trellis) + static_cast<size_t>(tier_idx) * expert_trellis_stride_i4;
    const size_t gB_row_stride_i4 = static_cast<size_t>(blocks_n_orig) * TILE_INT4;

    constexpr int B_CHUNKS = 32 * TILE_INT4;
    constexpr int B_ITERS  = (B_CHUNKS + THREADS - 1) / THREADS;
    const int4* gB_ptr[B_ITERS];
    uint32_t    sB_wr[B_ITERS];
    bool        validB[B_ITERS];
    size_t      gB_step_i4;

    if constexpr (!TRANSPOSED)
    {
        // Forward: 4 kb_local rows x 8 contiguous nb tiles (nb_base = n_tile * 8)
        constexpr int ROW_I4 = 8 * TILE_INT4;
        const size_t nb_base_i4 = static_cast<size_t>(n_tile * 8) * TILE_INT4;
        #pragma unroll
        for (int u = 0; u < B_ITERS; ++u)
        {
            int idx = u * THREADS + tid;
            validB[u] = (idx < B_CHUNKS);
            int kb_loc = idx / ROW_I4;
            int off_i4 = idx - kb_loc * ROW_I4;
            gB_ptr[u] = gB_expert + static_cast<size_t>(kb_loc) * gB_row_stride_i4 + nb_base_i4 + off_i4;
            sB_wr[u]  = smem_base + A_STAGE + idx * 16;
        }
        gB_step_i4 = 4 * gB_row_stride_i4;
    }
    else
    {
        // Transposed dgrad: 8 kb rows (kb_base = n_tile * 8) x 4 contiguous nb tiles
        constexpr int ROW_I4 = 4 * TILE_INT4;
        const size_t kb_base_row = static_cast<size_t>(n_tile * 8);
        #pragma unroll
        for (int u = 0; u < B_ITERS; ++u)
        {
            int idx = u * THREADS + tid;
            validB[u] = (idx < B_CHUNKS);
            int kb_loc = idx / ROW_I4;
            int off_i4 = idx - kb_loc * ROW_I4;
            gB_ptr[u] = gB_expert + (kb_base_row + kb_loc) * gB_row_stride_i4 + off_i4;
            sB_wr[u]  = smem_base + A_STAGE + idx * 16;
        }
        gB_step_i4 = static_cast<size_t>(4 * TILE_INT4);
    }

    auto issue_stage = [&](uint32_t st_off)
    {
        #pragma unroll
        for (int u = 0; u < A_ITERS; ++u)
        {
            if (u * THREADS + tid < A_CHUNKS)
                cp_async16_pred(sA_wr[u] + st_off, gA_ptr[u], predA[u]);
            gA_ptr[u] += BK;
        }
        #pragma unroll
        for (int u = 0; u < B_ITERS; ++u)
        {
            if (validB[u])
                cp_async16(sB_wr[u] + st_off, gB_ptr[u]);
            gB_ptr[u] += gB_step_i4;
        }
    };

    // Lane-constant EXL3 unpack & repack metadata
    const DqLaneMeta<BITS, HALF> dq_meta(lane);
    using RepackMetaT = std::conditional_t<TRANSPOSED, RepackDgradMeta, RepackFwdMeta>;
    const RepackMetaT repack_meta(lane);

    // Accumulators:
    //   - (!IS_FP8 && !BLOCK_SCALE): int32_t acc[MT][NT][4]
    //   - (!IS_FP8 &&  BLOCK_SCALE): int32_t tmp_acc[MT][NT][4] + float acc[MT][NT][4]
    //   - ( IS_FP8 && !BLOCK_SCALE): float acc[MT][NT][4]
    //   - ( IS_FP8 &&  BLOCK_SCALE): float tmp_acc[MT][NT][4] + float acc[MT][NT][4]
    using InnerAccT = std::conditional_t<IS_FP8, float, int32_t>;
    using FinalAccT = std::conditional_t<(IS_FP8 || BLOCK_SCALE), float, int32_t>;

    InnerAccT inner_acc[MT][NT][4];
    FinalAccT outer_acc[BLOCK_SCALE ? MT : 1][BLOCK_SCALE ? NT : 1][4];

    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            inner_acc[i][j][0] = inner_acc[i][j][1] = inner_acc[i][j][2] = inner_acc[i][j][3] = InnerAccT(0);

    if constexpr (BLOCK_SCALE)
    {
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int j = 0; j < NT; ++j)
                outer_acc[i][j][0] = outer_acc[i][j][1] = outer_acc[i][j][2] = outer_acc[i][j][3] = 0.0f;
    }

    // Helper: decode ONE 16x16 EXL3 tile (sub_k in 0..3) for warp `warp` into (b_lo, b_hi)
    auto decode_b_tile = [&](uint32_t st_off, int sub_k, uint32_t& b_lo, uint32_t& b_hi)
    {
        const uint8_t* sB_stage = smem + st_off + A_STAGE;
        const uint32_t* t_ptr;
        if constexpr (!TRANSPOSED)
            t_ptr = reinterpret_cast<const uint32_t*>(sB_stage + (sub_k * 8 + warp) * TILE_BYTES);
        else
            t_ptr = reinterpret_cast<const uint32_t*>(sB_stage + (warp * 4 + sub_k) * TILE_BYTES);

        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        dq_extract_w8<BITS, HALF>(t_ptr, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
        uint32_t u_c0 = decode_mul1_4x<IS_FP8>(w0, w1, w2, w3);
        uint32_t u_c8 = decode_mul1_4x<IS_FP8>(w4, w5, w6, w7);
        if constexpr (!TRANSPOSED)
            repack_fwd_16x16(u_c0, u_c8, repack_meta, b_lo, b_hi);
        else
            repack_dgrad_16x16(u_c0, u_c8, repack_meta, b_lo, b_hi);
    };

    auto decode_b_substep = [&](uint32_t st_off, int kk, uint32_t bf_dst[NT][2])
    {
        decode_b_tile(st_off, 2 * kk + 0, bf_dst[0][0], bf_dst[1][0]);
        decode_b_tile(st_off, 2 * kk + 1, bf_dst[0][1], bf_dst[1][1]);
    };

    auto run_mma = [&](InnerAccT* acc_ij, const uint32_t* a_frag, const uint32_t* b_frag)
    {
        if constexpr (IS_FP8) mma_m16n8k32_e4m3(acc_ij, a_frag, b_frag);
        else                  mma_m16n8k32_s8(acc_ij, a_frag, b_frag);
    };

    // -------------------------------------------------------------------------
    // 3. Multi-stage cp.async pipelined K-loop (zero-bubble B-decode overlap)
    // -------------------------------------------------------------------------
    const int KT = K_red / BK;
    const int num_k_blocks = K_red >> 7;  // K_red / 128

    // Prologue: prefetch STAGES - 1 stages
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s)
    {
        if (s < KT) issue_stage(static_cast<uint32_t>(s * STAGE_STRIDE));
        cp_async_commit();
    }

    uint32_t rd_off = 0;
    uint32_t wr_off = static_cast<uint32_t>((STAGES - 1) * STAGE_STRIDE);
    constexpr uint32_t MAX_OFF = static_cast<uint32_t>((STAGES - 1) * STAGE_STRIDE);

    uint32_t af[2][4];
    uint32_t bf[2][NT][2];

    cp_async_wait<STAGES - 2>();
    __syncthreads();

    const int lane_g = lane >> 2;

    if constexpr (STAGES == 4)
    {
        // Zero-bubble 4-stage pipeline: bf[0] for kt=0 is decoded in prologue,
        // bf[1] is overlapped with kk=0 (i == MT-2, MT-1), and bf[0] for kt+1 is
        // overlapped with kk=1 (i == MT-2, MT-1) using stage (kt+1)%4 already in SMEM!
        if (KT > 0)
            decode_b_substep(0u, 0, bf[0]);

        for (int kt = 0; kt < KT; ++kt)
        {
            const uint32_t next_rd_off = (rd_off == MAX_OFF) ? 0u : (rd_off + STAGE_STRIDE);

            // kk = 0 (k_local = 0..31)
            ldmatrix_x4(af[0], sA_rd[0][0] + rd_off);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
            {
                if (i + 1 < MT) ldmatrix_x4(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
                if constexpr (MT >= 2)
                {
                    if (i == MT - 2)      decode_b_tile(rd_off, 2, bf[1][0][0], bf[1][1][0]);
                    else if (i == MT - 1) decode_b_tile(rd_off, 3, bf[1][0][1], bf[1][1][1]);
                }
                else
                {
                    decode_b_substep(rd_off, 1, bf[1]);
                }
                const int cur = i & 1;
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    run_mma(inner_acc[i][j], af[cur], bf[0][j]);
            }

            // Wait for stage kt+1 (already prefetched 2 steps ago) and release stage (kt-1)%4 == wr_off
            if (kt + 1 < KT)
            {
                cp_async_wait<1>();
                __syncthreads();
                if (kt + 3 < KT) issue_stage(wr_off);
                cp_async_commit();
            }

            // kk = 1 (k_local = 32..63) + overlap decode of bf[0] for kt+1
            ldmatrix_x4(af[0], sA_rd[0][1] + rd_off);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
            {
                if (i + 1 < MT) ldmatrix_x4(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
                if (kt + 1 < KT)
                {
                    if constexpr (MT >= 2)
                    {
                        if (i == MT - 2)      decode_b_tile(next_rd_off, 0, bf[0][0][0], bf[0][1][0]);
                        else if (i == MT - 1) decode_b_tile(next_rd_off, 1, bf[0][0][1], bf[0][1][1]);
                    }
                    else
                    {
                        decode_b_substep(next_rd_off, 0, bf[0]);
                    }
                }
                const int cur = i & 1;
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    run_mma(inner_acc[i][j], af[cur], bf[1][j]);
            }

            // Optional per-128-K-block scale flush (every 2 BK=64 iterations)
            if constexpr (BLOCK_SCALE)
            {
                if (kt & 1)
                {
                    const int blk_k = kt >> 1;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                    {
                        int r0 = i * 16 + lane_g;
                        int r1 = r0 + 8;
                        float sc0 = (r0 < m_valid)
                            ? __ldg(p.row_scales + static_cast<size_t>(row_base + r0) * num_k_blocks + blk_k)
                            : 0.0f;
                        float sc1 = (r1 < m_valid)
                            ? __ldg(p.row_scales + static_cast<size_t>(row_base + r1) * num_k_blocks + blk_k)
                            : 0.0f;
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                        {
                            outer_acc[i][j][0] = fmaf(static_cast<float>(inner_acc[i][j][0]), sc0, outer_acc[i][j][0]);
                            outer_acc[i][j][1] = fmaf(static_cast<float>(inner_acc[i][j][1]), sc0, outer_acc[i][j][1]);
                            outer_acc[i][j][2] = fmaf(static_cast<float>(inner_acc[i][j][2]), sc1, outer_acc[i][j][2]);
                            outer_acc[i][j][3] = fmaf(static_cast<float>(inner_acc[i][j][3]), sc1, outer_acc[i][j][3]);
                            inner_acc[i][j][0] = inner_acc[i][j][1] = inner_acc[i][j][2] = inner_acc[i][j][3] = InnerAccT(0);
                        }
                    }
                }
            }

            rd_off = next_rd_off;
            wr_off = (wr_off == MAX_OFF) ? 0u : (wr_off + STAGE_STRIDE);
        }
    }
    else
    {
        for (int kt = 0; kt < KT; ++kt)
        {
            // kk = 0 (k_local = 0..31)
            decode_b_substep(rd_off, 0, bf[0]);
            ldmatrix_x4(af[0], sA_rd[0][0] + rd_off);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
            {
                if (i + 1 < MT) ldmatrix_x4(af[(i + 1) & 1], sA_rd[i + 1][0] + rd_off);
                if constexpr (MT >= 2)
                {
                    if (i == MT - 2)      decode_b_tile(rd_off, 2, bf[1][0][0], bf[1][1][0]);
                    else if (i == MT - 1) decode_b_tile(rd_off, 3, bf[1][0][1], bf[1][1][1]);
                }
                else
                {
                    decode_b_substep(rd_off, 1, bf[1]);
                }
                const int cur = i & 1;
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    run_mma(inner_acc[i][j], af[cur], bf[0][j]);
            }

            if (kt + (STAGES - 1) < KT) issue_stage(wr_off);
            cp_async_commit();

            // kk = 1 (k_local = 32..63)
            ldmatrix_x4(af[0], sA_rd[0][1] + rd_off);
            #pragma unroll
            for (int i = 0; i < MT; ++i)
            {
                if (i + 1 < MT) ldmatrix_x4(af[(i + 1) & 1], sA_rd[i + 1][1] + rd_off);
                const int cur = i & 1;
                #pragma unroll
                for (int j = 0; j < NT; ++j)
                    run_mma(inner_acc[i][j], af[cur], bf[1][j]);
            }

            if constexpr (BLOCK_SCALE)
            {
                if (kt & 1)
                {
                    const int blk_k = kt >> 1;
                    #pragma unroll
                    for (int i = 0; i < MT; ++i)
                    {
                        int r0 = i * 16 + lane_g;
                        int r1 = r0 + 8;
                        float sc0 = (r0 < m_valid)
                            ? __ldg(p.row_scales + static_cast<size_t>(row_base + r0) * num_k_blocks + blk_k)
                            : 0.0f;
                        float sc1 = (r1 < m_valid)
                            ? __ldg(p.row_scales + static_cast<size_t>(row_base + r1) * num_k_blocks + blk_k)
                            : 0.0f;
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                        {
                            outer_acc[i][j][0] = fmaf(static_cast<float>(inner_acc[i][j][0]), sc0, outer_acc[i][j][0]);
                            outer_acc[i][j][1] = fmaf(static_cast<float>(inner_acc[i][j][1]), sc0, outer_acc[i][j][1]);
                            outer_acc[i][j][2] = fmaf(static_cast<float>(inner_acc[i][j][2]), sc1, outer_acc[i][j][2]);
                            outer_acc[i][j][3] = fmaf(static_cast<float>(inner_acc[i][j][3]), sc1, outer_acc[i][j][3]);
                            inner_acc[i][j][0] = inner_acc[i][j][1] = inner_acc[i][j][2] = inner_acc[i][j][3] = InnerAccT(0);
                        }
                    }
                }
            }

            rd_off = (rd_off == MAX_OFF) ? 0u : (rd_off + STAGE_STRIDE);
            wr_off = (wr_off == MAX_OFF) ? 0u : (wr_off + STAGE_STRIDE);

            if (kt + 1 < KT)
            {
                cp_async_wait<STAGES - 2>();
                __syncthreads();
            }
        }
    }

    // -------------------------------------------------------------------------
    // 4. Fused 128-point Output Hadamard + Post-Scale (svh / suh) Epilogue
    // -------------------------------------------------------------------------
    cp_async_wait<0>();
    __syncthreads();

    // Load 4 post-scale elements for this lane (columns n_tile*128 + lane*4 .. +3) once
    const int scale_row_idx = p.post_scale_is_global ? expert_id : tier_idx;
    float ps0 = 1.0f, ps1 = 1.0f, ps2 = 1.0f, ps3 = 1.0f;
    if (p.scale_dtype == 1 && p.post_scale != nullptr)
    {
        const __nv_bfloat16* ps_base =
            reinterpret_cast<const __nv_bfloat16*>(p.post_scale) + static_cast<size_t>(scale_row_idx) * N_out + n_tile * BN;
        uint2 raw = reinterpret_cast<const uint2*>(ps_base)[lane];
        __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
        __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
        float2 f01 = __bfloat1622float2(b01);
        float2 f23 = __bfloat1622float2(b23);
        ps0 = f01.x; ps1 = f01.y; ps2 = f23.x; ps3 = f23.y;
    }
    else if (p.scale_dtype == 2 && p.post_scale != nullptr)
    {
        const __half* ps_base =
            reinterpret_cast<const __half*>(p.post_scale) + static_cast<size_t>(scale_row_idx) * N_out + n_tile * BN;
        uint2 raw = reinterpret_cast<const uint2*>(ps_base)[lane];
        __half2 h01 = *reinterpret_cast<const __half2*>(&raw.x);
        __half2 h23 = *reinterpret_cast<const __half2*>(&raw.y);
        float2 f01 = __half22float2(h01);
        float2 f23 = __half22float2(h23);
        ps0 = f01.x; ps1 = f01.y; ps2 = f23.x; ps3 = f23.y;
    }

    constexpr float W_SCALE = IS_FP8 ? MUL1_FP8_SCALE : MUL1_S8_SCALE;
    const float w_scale_eff = p.apply_out_had ? (W_SCALE * INV_SQRT_128) : W_SCALE;

    FinalAccT* s_ep = reinterpret_cast<FinalAccT*>(smem);
    const int lane_t = lane & 3;
    constexpr int MT_PASS = EP_ROWS / 16;

    #pragma unroll
    for (int pass = 0; pass < EP_PASSES; ++pass)
    {
        if (pass > 0) __syncthreads();
        const int i_base = pass * MT_PASS;

        // Scatter warp accumulators into row-major s_ep[EP_ROWS][EP_STRIDE]
        #pragma unroll
        for (int ii = 0; ii < MT_PASS; ++ii)
        {
            const int i = i_base + ii;
            const int ep_r0 = ii * 16 + lane_g;
            const int ep_r1 = ep_r0 + 8;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
            {
                const int col = warp * 16 + j * 8 + lane_t * 2;
                if constexpr (BLOCK_SCALE)
                {
                    *reinterpret_cast<float2*>(s_ep + ep_r0 * EP_STRIDE + col) =
                        make_float2(outer_acc[i][j][0], outer_acc[i][j][1]);
                    *reinterpret_cast<float2*>(s_ep + ep_r1 * EP_STRIDE + col) =
                        make_float2(outer_acc[i][j][2], outer_acc[i][j][3]);
                }
                else if constexpr (IS_FP8)
                {
                    *reinterpret_cast<float2*>(s_ep + ep_r0 * EP_STRIDE + col) =
                        make_float2(inner_acc[i][j][0], inner_acc[i][j][1]);
                    *reinterpret_cast<float2*>(s_ep + ep_r1 * EP_STRIDE + col) =
                        make_float2(inner_acc[i][j][2], inner_acc[i][j][3]);
                }
                else
                {
                    *reinterpret_cast<int2*>(s_ep + ep_r0 * EP_STRIDE + col) =
                        make_int2(inner_acc[i][j][0], inner_acc[i][j][1]);
                    *reinterpret_cast<int2*>(s_ep + ep_r1 * EP_STRIDE + col) =
                        make_int2(inner_acc[i][j][2], inner_acc[i][j][3]);
                }
            }
        }
        __syncthreads();

        // Each warp transforms full 128-col rows in registers and writes coalesced outputs
        constexpr int ROWS_PER_WARP = EP_ROWS / 8;
        #pragma unroll
        for (int rr = 0; rr < ROWS_PER_WARP; ++rr)
        {
            const int r = warp + rr * 8;
            const int local_m = pass * EP_ROWS + r;
            if (local_m >= m_valid) continue;
            const int grow = row_base + local_m;

            float v0, v1, v2, v3;
            if constexpr (IS_FP8 || BLOCK_SCALE)
            {
                float4 vf = reinterpret_cast<const float4*>(s_ep + r * EP_STRIDE)[lane];
                v0 = vf.x; v1 = vf.y; v2 = vf.z; v3 = vf.w;
            }
            else
            {
                int4 vi = reinterpret_cast<const int4*>(s_ep + r * EP_STRIDE)[lane];
                v0 = static_cast<float>(vi.x);
                v1 = static_cast<float>(vi.y);
                v2 = static_cast<float>(vi.z);
                v3 = static_cast<float>(vi.w);
            }

            if (p.apply_out_had)
                had128_warp(v0, v1, v2, v3, lane);

            float sc = w_scale_eff;
            if constexpr (!BLOCK_SCALE)
                sc *= __ldg(p.row_scales + grow);

            v0 = v0 * sc * ps0;
            v1 = v1 * sc * ps1;
            v2 = v2 * sc * ps2;
            v3 = v3 * sc * ps3;

            const size_t out_row_off = static_cast<size_t>(grow) * N_out + n_tile * BN;
            if (p.out_dtype == 0)
            {
                __nv_bfloat162 b01 = __floats2bfloat162_rn(v0, v1);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(v2, v3);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&b01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&b23);
                reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(p.Y) + out_row_off)[lane] = out_u2;
            }
            else if (p.out_dtype == 1)
            {
                __half2 h01 = __floats2half2_rn(v0, v1);
                __half2 h23 = __floats2half2_rn(v2, v3);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&h01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&h23);
                reinterpret_cast<uint2*>(reinterpret_cast<__half*>(p.Y) + out_row_off)[lane] = out_u2;
            }
            else
            {
                reinterpret_cast<float4*>(reinterpret_cast<float*>(p.Y) + out_row_off)[lane] =
                    make_float4(v0, v1, v2, v3);
            }
        }
    }
}

}  // namespace exl3_core
