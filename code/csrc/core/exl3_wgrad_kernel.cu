#include "exl3_params.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <mutex>
#include <type_traits>

namespace exl3_core {

namespace wgrad_detail {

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

__device__ __forceinline__ void mma_m16n8k32_s8_zero(int32_t* d, const uint32_t* a, const uint32_t* b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {0,0,0,0};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_zero(float* d, const uint32_t* a, const uint32_t* b)
{
    float z = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(z));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(float* c, const uint32_t* a, const uint32_t* b)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Zero-shift Q8 fixed-point scale of 4 packed signed int8 bytes by q8 in [0, 256]:
// (b_i * q8 + 128) places the rounded signed int8 directly in byte 1 (bits [15:8]) -> ZERO SHR!
__device__ __forceinline__ uint32_t scale_4x_s8_q8(uint32_t v, int32_t q8)
{
    int32_t b0, b1, b2, b3;
    asm("bfe.s32 %0, %1, 0,  8;" : "=r"(b0) : "r"(v));
    asm("bfe.s32 %0, %1, 8,  8;" : "=r"(b1) : "r"(v));
    asm("bfe.s32 %0, %1, 16, 8;" : "=r"(b2) : "r"(v));
    asm("bfe.s32 %0, %1, 24, 8;" : "=r"(b3) : "r"(v));
    uint32_t o0 = static_cast<uint32_t>(b0 * q8 + 128);
    uint32_t o1 = static_cast<uint32_t>(b1 * q8 + 128);
    uint32_t o2 = static_cast<uint32_t>(b2 * q8 + 128);
    uint32_t o3 = static_cast<uint32_t>(b3 * q8 + 128);
    uint32_t p01 = __byte_perm(o0, o1, 0x0051u);
    uint32_t p23 = __byte_perm(o2, o3, 0x0051u);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ uint32_t scale_4x_e4m3(uint32_t v, float scale_f)
{
    uint16_t lo16 = static_cast<uint16_t>(v & 0xffffu);
    uint16_t hi16 = static_cast<uint16_t>(v >> 16);
    uint32_t h01_u, h23_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h01_u) : "h"(lo16));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h23_u) : "h"(hi16));
    float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&h01_u));
    float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&h23_u));
    uint16_t e01, e23;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e01) : "f"(f01.y * scale_f), "f"(f01.x * scale_f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(e23) : "f"(f23.y * scale_f), "f"(f23.x * scale_f));
    return static_cast<uint32_t>(e01) | (static_cast<uint32_t>(e23) << 16);
}

__device__ __forceinline__ void transpose_4x4_bytes(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3)
{
    uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
    uint32_t t1 = __byte_perm(r2, r3, 0x5140u);
    uint32_t t2 = __byte_perm(r0, r1, 0x7362u);
    uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
    c0 = __byte_perm(t0, t1, 0x5410u);
    c1 = __byte_perm(t0, t1, 0x7632u);
    c2 = __byte_perm(t2, t3, 0x5410u);
    c3 = __byte_perm(t2, t3, 0x7632u);
}

// V3 High-Throughput Grouped Rotated-Space Weight Gradient Kernel (sm_120a):
//   - Tile: BM_OUT = 128 (K), BN_OUT = 128 (N), BK_M = 64 (M_e reduction step -> 32 MMAs/warp!)
//   - 8 warps = 2x4 (WM = 64 -> MT = 4, WN = 32 -> NT = 4)
//   - 2 cp.async raw staging buffers (2 x 16 KB = 32 KB) + 1 transposed ldmatrix buffer (16 KB) = 48 KB SMEM
//     -> 2 CTAs/SM on Blackwell 101 KB SMEM, ZERO register spills!
//   - Cooperative 256-thread 4x4 byte transpose + balanced sqrt(w_m / w_max) scaling ONCE per 64 tokens
//     followed by bank-conflict-free ldmatrix.x4 + 32 pipelined m16n8k32 MMAs!
//   - L2-friendly GROUP_K = 8 swizzled tile rasterization.
template <bool IS_FP8, bool BLOCK_X, bool BLOCK_Y, bool ACCUMULATE, bool RETURN_NORMS>
__global__ void __launch_bounds__(256, 2)
exl3_grouped_wgrad_kernel(const GroupedWgradParams p)
{
    constexpr int BM_OUT = 128;
    constexpr int BN_OUT = 128;
    constexpr int BK_M   = 64;
    constexpr int MT     = 4;
    constexpr int NT     = 4;

    constexpr int X_RAW_BYTES = BK_M * BM_OUT;        // 8192 B
    constexpr int Y_RAW_BYTES = BK_M * BN_OUT;        // 8192 B
    constexpr int RAW_STRIDE  = X_RAW_BYTES + Y_RAW_BYTES;  // 16384 B (16 KB)
    constexpr int A_TR_BYTES  = BM_OUT * BK_M;        // 8192 B
    constexpr int B_TR_BYTES  = BN_OUT * BK_M;        // 8192 B
    constexpr int TR_BASE     = 2 * RAW_STRIDE;       // 32768 B
    constexpr int SMEM_BYTES  = TR_BASE + A_TR_BYTES + B_TR_BYTES;  // 49152 B (48 KB)
    static_assert(SMEM_BYTES == 49152, "expected 48 KB SMEM");

    __shared__ __align__(16) uint8_t smem[SMEM_BYTES];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 2;  // 0..1
    const int wn   = warp & 3;   // 0..3

    const int grid_k = p.K / BM_OUT;
    const int grid_n = p.N / BN_OUT;
    const int e_local = blockIdx.y;
    const int expert_id = p.expert_start + e_local;
    if (expert_id >= p.expert_end) return;

    // L2-friendly GROUP_K = 8 swizzle within expert
    constexpr int GROUP_K = 8;
    const int bid = blockIdx.x;
    const int group_size = GROUP_K * grid_n;
    const int group      = bid / group_size;
    const int first_k    = group * GROUP_K;
    const int gk_eff     = min(GROUP_K, grid_k - first_k);
    const int in_group   = bid - group * group_size;
    const int k_tile     = first_k + (in_group % gk_eff);
    const int n_tile     = in_group / gk_eff;

    const int expert_row_start = (expert_id == 0) ? 0 : __ldg(p.offsets + expert_id - 1);
    const int expert_row_end   = __ldg(p.offsets + expert_id);
    const int M_e = expert_row_end - expert_row_start;

    if (M_e <= 0 && ACCUMULATE && !RETURN_NORMS)
        return;

    const int k_base = k_tile * BM_OUT;
    const int n_base = n_tile * BN_OUT;
    const int k_blk  = k_base >> 7;
    const int n_blk  = n_base >> 7;
    const int num_k_blk = p.K >> 7;
    const int num_n_blk = p.N >> 7;

    float outer_acc[MT][NT][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int j = 0; j < NT; ++j)
            outer_acc[i][j][0] = outer_acc[i][j][1] = outer_acc[i][j][2] = outer_acc[i][j][3] = 0.0f;

    if (M_e > 0)
    {
        const uint32_t smem_base = smem_u32(smem);

        // cp.async 16B raw stage setup: 64 rows x 8 16B chunks = 512 chunks -> 2 chunks per thread
        const int cp_m0 = tid >> 3;         // 0..31
        const int cp_m1 = cp_m0 + 32;       // 32..63
        const int cp_ch = tid & 7;          // 0..7
        // XOR swizzle raw 128B rows by (m & 7) so consecutive rows have zero bank conflicts on 4-row uint32 reads
        const uint32_t sX_wr0 = smem_base + cp_m0 * 128 + (cp_ch ^ (cp_m0 & 7)) * 16;
        const uint32_t sX_wr1 = smem_base + cp_m1 * 128 + (cp_ch ^ (cp_m1 & 7)) * 16;
        const uint32_t sY_wr0 = smem_base + X_RAW_BYTES + cp_m0 * 128 + (cp_ch ^ (cp_m0 & 7)) * 16;
        const uint32_t sY_wr1 = smem_base + X_RAW_BYTES + cp_m1 * 128 + (cp_ch ^ (cp_m1 & 7)) * 16;

        const uint8_t* gX_base = p.X  + static_cast<size_t>(expert_row_start) * p.K + k_base + cp_ch * 16;
        const uint8_t* gY_base = p.dY + static_cast<size_t>(expert_row_start) * p.N + n_base + cp_ch * 16;

        const int num_m_tiles = (M_e + BK_M - 1) / BK_M;

        auto issue_raw = [&](int mt_idx, uint32_t st_off)
        {
            int m0 = mt_idx * BK_M + cp_m0;
            int m1 = mt_idx * BK_M + cp_m1;
            bool p0 = (m0 < M_e);
            bool p1 = (m1 < M_e);
            int m0s = p0 ? m0 : 0;
            int m1s = p1 ? m1 : 0;
            cp_async16_pred(sX_wr0 + st_off, gX_base + static_cast<size_t>(m0s) * p.K, p0);
            cp_async16_pred(sX_wr1 + st_off, gX_base + static_cast<size_t>(m1s) * p.K, p1);
            cp_async16_pred(sY_wr0 + st_off, gY_base + static_cast<size_t>(m0s) * p.N, p0);
            cp_async16_pred(sY_wr1 + st_off, gY_base + static_cast<size_t>(m1s) * p.N, p1);
        };

        // Compact lane coordinates for on-the-fly bank-conflict-free ldmatrix.x4 addressing (saves 12 regs -> 0 spills!)
        const int lrow   = lane & 15;
        const int lchunk = lane >> 4;  // 0..1
        const int sw_a0  = ((wm * 64 + lrow) >> 1) & 3;
        const int sw_b0  = ((wn * 32 + lrow) >> 1) & 3;
        const uint32_t sA_tr_base = smem_base + TR_BASE + (wm * 64 + lrow) * BK_M;
        const uint32_t sB_tr_base = smem_base + TR_BASE + A_TR_BYTES + (wn * 32 + lrow) * BK_M;
        const uint32_t sA_off0 = static_cast<uint32_t>((lchunk ^ sw_a0) * 16);
        const uint32_t sA_off1 = static_cast<uint32_t>(((2 + lchunk) ^ sw_a0) * 16);
        const uint32_t sB_off0 = static_cast<uint32_t>((lchunk ^ sw_b0) * 16);
        const uint32_t sB_off1 = static_cast<uint32_t>(((2 + lchunk) ^ sw_b0) * 16);

        // Cooperative 4x4 transpose coordinates:
        //   256 threads = 8 warps (m_grp in 0..7 for half 0, 8..15 for half 1) x 32 lanes (col_grp = lane*4)
        const int col_ch16 = lane >> 2;   // 0..7 (16B chunk in raw 128B row)
        const int col_sub4 = lane & 3;    // 0..3 (uint32 inside 16B chunk)
        const int dst_r0   = lane * 4;    // 0, 4, 8, ..., 124

        uint32_t* sA_tr_u32 = reinterpret_cast<uint32_t*>(smem + TR_BASE);
        uint32_t* sB_tr_u32 = reinterpret_cast<uint32_t*>(smem + TR_BASE + A_TR_BYTES);

        // Prologue: issue stage 0
        issue_raw(0, 0u);
        cp_async_commit();

        uint32_t rd_off = 0u;
        uint32_t wr_off = static_cast<uint32_t>(RAW_STRIDE);

        for (int mt = 0; mt < num_m_tiles; ++mt)
        {
            // Wait for current raw stage AND guarantee all warps finished reading sA_tr/sB_tr from mt-1
            cp_async_wait<0>();
            __syncthreads();

            // Immediately kick off cp.async for mt + 1 into the OTHER raw stage!
            if (mt + 1 < num_m_tiles)
            {
                issue_raw(mt + 1, wr_off);
                cp_async_commit();
            }

            // Compute exact 64-token w_max & balanced sqrt(w_m / w_max) in warp registers (zero SMEM!)
            const int m_base = mt * BK_M;
            float wm0 = 0.0f, wm1 = 0.0f;
            {
                int m0 = m_base + lane;
                if (m0 < M_e)
                {
                    int grow = expert_row_start + m0;
                    float sx = BLOCK_X ? __ldg(p.x_scales + static_cast<size_t>(grow) * num_k_blk + k_blk) : __ldg(p.x_scales + grow);
                    float sy = BLOCK_Y ? __ldg(p.dy_scales + static_cast<size_t>(grow) * num_n_blk + n_blk) : __ldg(p.dy_scales + grow);
                    wm0 = sx * sy;
                }
                int m1 = m_base + 32 + lane;
                if (m1 < M_e)
                {
                    int grow = expert_row_start + m1;
                    float sx = BLOCK_X ? __ldg(p.x_scales + static_cast<size_t>(grow) * num_k_blk + k_blk) : __ldg(p.x_scales + grow);
                    float sy = BLOCK_Y ? __ldg(p.dy_scales + static_cast<size_t>(grow) * num_n_blk + n_blk) : __ldg(p.dy_scales + grow);
                    wm1 = sx * sy;
                }
            }
            float wmax = fmaxf(wm0, wm1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));

            if (wmax > 0.0f)
            {
                const float inv_wmax = 1.0f / wmax;
                const float sr_half0 = sqrtf(wm0 * inv_wmax);
                const float sr_half1 = sqrtf(wm1 * inv_wmax);

                const uint32_t* sX_raw_u32 = reinterpret_cast<const uint32_t*>(smem + rd_off);
                const uint32_t* sY_raw_u32 = reinterpret_cast<const uint32_t*>(smem + rd_off + X_RAW_BYTES);

                // Cooperative 256-thread transpose + sqrt(r_m) scale (separate X & Y scopes -> 0 register spills!)
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                {
                    const int m_grp = half * 8 + warp;     // 0..15 (4-token group along BK_M=64)
                    const int m_row0 = m_grp * 4;
                    const float sr_src = (half == 0) ? sr_half0 : sr_half1;

                    const float f0 = __shfl_sync(0xffffffffu, sr_src, warp * 4 + 0);
                    const float f1 = __shfl_sync(0xffffffffu, sr_src, warp * 4 + 1);
                    const float f2 = __shfl_sync(0xffffffffu, sr_src, warp * 4 + 2);
                    const float f3 = __shfl_sync(0xffffffffu, sr_src, warp * 4 + 3);

                    const int c0 = ((col_ch16 ^ ((m_row0 + 0) & 7)) << 2) | col_sub4;
                    const int c1 = ((col_ch16 ^ ((m_row0 + 1) & 7)) << 2) | col_sub4;
                    const int c2 = ((col_ch16 ^ ((m_row0 + 2) & 7)) << 2) | col_sub4;
                    const int c3 = ((col_ch16 ^ ((m_row0 + 3) & 7)) << 2) | col_sub4;
                    const int tr_ch16 = m_grp >> 2;
                    const int tr_sub4 = m_grp & 3;

                    // Transpose & store X into sA_tr_u32
                    {
                        uint32_t x0 = sX_raw_u32[(m_row0 + 0) * 32 + c0];
                        uint32_t x1 = sX_raw_u32[(m_row0 + 1) * 32 + c1];
                        uint32_t x2 = sX_raw_u32[(m_row0 + 2) * 32 + c2];
                        uint32_t x3 = sX_raw_u32[(m_row0 + 3) * 32 + c3];
                        if constexpr (!IS_FP8)
                        {
                            x0 = scale_4x_s8_q8(x0, __float2int_rn(f0 * 256.0f));
                            x1 = scale_4x_s8_q8(x1, __float2int_rn(f1 * 256.0f));
                            x2 = scale_4x_s8_q8(x2, __float2int_rn(f2 * 256.0f));
                            x3 = scale_4x_s8_q8(x3, __float2int_rn(f3 * 256.0f));
                        }
                        else
                        {
                            x0 = scale_4x_e4m3(x0, f0); x1 = scale_4x_e4m3(x1, f1);
                            x2 = scale_4x_e4m3(x2, f2); x3 = scale_4x_e4m3(x3, f3);
                        }
                        uint32_t xc[4];
                        transpose_4x4_bytes(x0, x1, x2, x3, xc[0], xc[1], xc[2], xc[3]);
                        #pragma unroll
                        for (int s = 0; s < 4; ++s)
                        {
                            int o = (lane + s) & 3;
                            int r = dst_r0 + o;
                            int sw_ch = tr_ch16 ^ ((r >> 1) & 3);
                            sA_tr_u32[r * 16 + (sw_ch << 2) + tr_sub4] = xc[o];
                        }
                    }

                    // Transpose & store dY into sB_tr_u32
                    {
                        uint32_t y0 = sY_raw_u32[(m_row0 + 0) * 32 + c0];
                        uint32_t y1 = sY_raw_u32[(m_row0 + 1) * 32 + c1];
                        uint32_t y2 = sY_raw_u32[(m_row0 + 2) * 32 + c2];
                        uint32_t y3 = sY_raw_u32[(m_row0 + 3) * 32 + c3];
                        if constexpr (!IS_FP8)
                        {
                            y0 = scale_4x_s8_q8(y0, __float2int_rn(f0 * 256.0f));
                            y1 = scale_4x_s8_q8(y1, __float2int_rn(f1 * 256.0f));
                            y2 = scale_4x_s8_q8(y2, __float2int_rn(f2 * 256.0f));
                            y3 = scale_4x_s8_q8(y3, __float2int_rn(f3 * 256.0f));
                        }
                        else
                        {
                            y0 = scale_4x_e4m3(y0, f0); y1 = scale_4x_e4m3(y1, f1);
                            y2 = scale_4x_e4m3(y2, f2); y3 = scale_4x_e4m3(y3, f3);
                        }
                        uint32_t yc[4];
                        transpose_4x4_bytes(y0, y1, y2, y3, yc[0], yc[1], yc[2], yc[3]);
                        #pragma unroll
                        for (int s = 0; s < 4; ++s)
                        {
                            int o = (lane + s) & 3;
                            int r = dst_r0 + o;
                            int sw_ch = tr_ch16 ^ ((r >> 1) & 3);
                            sB_tr_u32[r * 16 + (sw_ch << 2) + tr_sub4] = yc[o];
                        }
                    }
                }
                __syncthreads();

                // Load all B fragments for kk=0 and kk=1 via 4 bank-conflict-free ldmatrix.x4!
                uint32_t bf0[NT][2], bf1[NT][2];
                {
                    uint32_t r0[4], r1[4], r2[4], r3[4];
                    ldmatrix_x4(r0, sB_tr_base + 0 * 16 * BK_M + sB_off0);
                    ldmatrix_x4(r1, sB_tr_base + 1 * 16 * BK_M + sB_off0);
                    ldmatrix_x4(r2, sB_tr_base + 0 * 16 * BK_M + sB_off1);
                    ldmatrix_x4(r3, sB_tr_base + 1 * 16 * BK_M + sB_off1);
                    bf0[0][0] = r0[0]; bf0[0][1] = r0[2];
                    bf0[1][0] = r0[1]; bf0[1][1] = r0[3];
                    bf0[2][0] = r1[0]; bf0[2][1] = r1[2];
                    bf0[3][0] = r1[1]; bf0[3][1] = r1[3];
                    bf1[0][0] = r2[0]; bf1[0][1] = r2[2];
                    bf1[1][0] = r2[1]; bf1[1][1] = r2[3];
                    bf1[2][0] = r3[0]; bf1[2][1] = r3[2];
                    bf1[3][0] = r3[1]; bf1[3][1] = r3[3];
                }

                // 32 pipelined m16n8k32 MMAs with ZERO RAW dependency stalls:
                // Issue all 4 independent j MMAs for kk=0 into d[4][4], then all 4 for kk=1, then flush!
                uint32_t af[4];
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                {
                    const uint32_t row_i_base = sA_tr_base + static_cast<uint32_t>(i * 16 * BK_M);
                    if constexpr (!IS_FP8)
                    {
                        int32_t d[NT][4];
                        ldmatrix_x4(af, row_i_base + sA_off0);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                            mma_m16n8k32_s8_zero(d[j], af, bf0[j]);
                        ldmatrix_x4(af, row_i_base + sA_off1);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                            mma_m16n8k32_s8(d[j], af, bf1[j]);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                        {
                            outer_acc[i][j][0] = fmaf(static_cast<float>(d[j][0]), wmax, outer_acc[i][j][0]);
                            outer_acc[i][j][1] = fmaf(static_cast<float>(d[j][1]), wmax, outer_acc[i][j][1]);
                            outer_acc[i][j][2] = fmaf(static_cast<float>(d[j][2]), wmax, outer_acc[i][j][2]);
                            outer_acc[i][j][3] = fmaf(static_cast<float>(d[j][3]), wmax, outer_acc[i][j][3]);
                        }
                    }
                    else
                    {
                        float d[NT][4];
                        ldmatrix_x4(af, row_i_base + sA_off0);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                            mma_m16n8k32_e4m3_zero(d[j], af, bf0[j]);
                        ldmatrix_x4(af, row_i_base + sA_off1);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                            mma_m16n8k32_e4m3(d[j], af, bf1[j]);
                        #pragma unroll
                        for (int j = 0; j < NT; ++j)
                        {
                            outer_acc[i][j][0] = fmaf(d[j][0], wmax, outer_acc[i][j][0]);
                            outer_acc[i][j][1] = fmaf(d[j][1], wmax, outer_acc[i][j][1]);
                            outer_acc[i][j][2] = fmaf(d[j][2], wmax, outer_acc[i][j][2]);
                            outer_acc[i][j][3] = fmaf(d[j][3], wmax, outer_acc[i][j][3]);
                        }
                    }
                }
            }
            else
            {
                __syncthreads();
            }

            uint32_t tmp = rd_off; rd_off = wr_off; wr_off = tmp;
        }
        cp_async_wait<0>();
    }

    // -------------------------------------------------------------------------
    // Coalesced 256B-Cache-Line SMEM Epilogue (reuses 48 KB smem in 2 passes of 64 rows):
    //   - Writes/accumulates out[e_local, k, n] with 100% coalesced full cache-line stores!
    //   - Computes exact 16x16 Frobenius tile_norms in registers (or after accumulate in SMEM).
    // -------------------------------------------------------------------------
    const int lane_g = lane >> 2;
    const int lane_t = lane & 3;
    const size_t expert_out_off = static_cast<size_t>(e_local) * p.K * p.N;
    const int blocks_k = p.K >> 4;
    const int blocks_n = p.N >> 4;

    // Fast in-register tile norms when !ACCUMULATE (zero extra SMEM reads)
    if constexpr (RETURN_NORMS && !ACCUMULATE)
    {
        #pragma unroll
        for (int i = 0; i < MT; ++i)
        {
            const int kb = (k_base + wm * 64 + i * 16) >> 4;
            #pragma unroll
            for (int q = 0; q < 2; ++q)
            {
                float tile_sq = 0.0f;
                #pragma unroll
                for (int jj = 0; jj < 2; ++jj)
                {
                    const int j = q * 2 + jj;
                    float v0 = p.alpha * outer_acc[i][j][0];
                    float v1 = p.alpha * outer_acc[i][j][1];
                    float v2 = p.alpha * outer_acc[i][j][2];
                    float v3 = p.alpha * outer_acc[i][j][3];
                    tile_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    tile_sq += __shfl_xor_sync(0xffffffffu, tile_sq, off);
                if (lane == 0)
                {
                    const int nb = (n_base + wn * 32 + q * 16) >> 4;
                    p.tile_norms[(static_cast<size_t>(e_local) * blocks_k + kb) * blocks_n + nb] = sqrtf(tile_sq);
                }
            }
        }
    }

    // Repurpose 48 KB SMEM as s_ep[64][132] float (33,792 B <= 49,152 B) for 100% coalesced 256B stores
    constexpr int EP_STRIDE = 132;
    float* s_ep = reinterpret_cast<float*>(smem);
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass)
    {
        if (pass > 0) __syncthreads();
        const int i_base = pass * 2;

        #pragma unroll
        for (int ii = 0; ii < 2; ++ii)
        {
            const int i = i_base + ii;
            const int ep_r0 = wm * 32 + ii * 16 + lane_g;
            const int ep_r1 = ep_r0 + 8;
            #pragma unroll
            for (int j = 0; j < NT; ++j)
            {
                const int col = wn * 32 + j * 8 + lane_t * 2;
                *reinterpret_cast<float2*>(s_ep + ep_r0 * EP_STRIDE + col) =
                    make_float2(p.alpha * outer_acc[i][j][0], p.alpha * outer_acc[i][j][1]);
                *reinterpret_cast<float2*>(s_ep + ep_r1 * EP_STRIDE + col) =
                    make_float2(p.alpha * outer_acc[i][j][2], p.alpha * outer_acc[i][j][3]);
            }
        }
        __syncthreads();

        // 8 warps x 8 rows = 64 rows; each warp writes 128 contiguous cols = exact 256B cache line!
        #pragma unroll
        for (int rr = 0; rr < 8; ++rr)
        {
            const int ep_r = warp + rr * 8;
            const int local_k = (ep_r < 32) ? (i_base * 16 + ep_r) : (64 + i_base * 16 + (ep_r - 32));
            const int gk = k_base + local_k;
            const size_t row_off = expert_out_off + static_cast<size_t>(gk) * p.N + n_base;

            float4 vf = reinterpret_cast<const float4*>(s_ep + ep_r * EP_STRIDE)[lane];
            if (p.out_dtype == 0)  // bf16: 32 lanes x 8B (uint2) = 256B coalesced store!
            {
                __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(p.out) + row_off;
                if constexpr (ACCUMULATE)
                {
                    uint2 raw = reinterpret_cast<const uint2*>(dst)[lane];
                    float2 e0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                    float2 e1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                    vf.x += e0.x; vf.y += e0.y; vf.z += e1.x; vf.w += e1.y;
                }
                __nv_bfloat162 b01 = __floats2bfloat162_rn(vf.x, vf.y);
                __nv_bfloat162 b23 = __floats2bfloat162_rn(vf.z, vf.w);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&b01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&b23);
                reinterpret_cast<uint2*>(dst)[lane] = out_u2;
            }
            else if (p.out_dtype == 1)  // fp16: 256B coalesced store
            {
                __half* dst = reinterpret_cast<__half*>(p.out) + row_off;
                if constexpr (ACCUMULATE)
                {
                    uint2 raw = reinterpret_cast<const uint2*>(dst)[lane];
                    float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
                    float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
                    vf.x += e0.x; vf.y += e0.y; vf.z += e1.x; vf.w += e1.y;
                }
                __half2 h01 = __floats2half2_rn(vf.x, vf.y);
                __half2 h23 = __floats2half2_rn(vf.z, vf.w);
                uint2 out_u2;
                out_u2.x = *reinterpret_cast<const uint32_t*>(&h01);
                out_u2.y = *reinterpret_cast<const uint32_t*>(&h23);
                reinterpret_cast<uint2*>(dst)[lane] = out_u2;
            }
            else  // fp32: 512B coalesced store
            {
                float* dst = reinterpret_cast<float*>(p.out) + row_off;
                if constexpr (ACCUMULATE)
                {
                    float4 e = reinterpret_cast<const float4*>(dst)[lane];
                    vf.x += e.x; vf.y += e.y; vf.z += e.z; vf.w += e.w;
                }
                reinterpret_cast<float4*>(dst)[lane] = vf;
            }

            if constexpr (RETURN_NORMS && ACCUMULATE)
            {
                // Write updated float4 back to s_ep to compute exact post-accumulate 16x16 norms
                reinterpret_cast<float4*>(s_ep + ep_r * EP_STRIDE)[lane] = vf;
            }
        }

        if constexpr (RETURN_NORMS && ACCUMULATE)
        {
            __syncthreads();
            // 8 warps reduce 4 rows x 8 n-tiles = 32 16x16 tiles in this 64-row pass
            // Warp w reduces all 4 kb_sub in {0..3} for nb_local = w (cols w*16 .. w*16+15)
            #pragma unroll
            for (int kb_sub = 0; kb_sub < 4; ++kb_sub)
            {
                const int ep_r0 = kb_sub * 16 + (lane >> 1);  // 0..15 (2 lanes per row, 8 cols each)
                const int col0  = warp * 16 + (lane & 1) * 8;
                float4 a = *reinterpret_cast<const float4*>(s_ep + ep_r0 * EP_STRIDE + col0);
                float4 b = *reinterpret_cast<const float4*>(s_ep + ep_r0 * EP_STRIDE + col0 + 4);
                float sq = a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w + b.x*b.x + b.y*b.y + b.z*b.z + b.w*b.w;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if (lane == 0)
                {
                    const int local_kb = (kb_sub < 2) ? (i_base + kb_sub) : (4 + i_base + (kb_sub - 2));
                    const int kb = (k_base >> 4) + local_kb;
                    const int nb = (n_base >> 4) + warp;
                    p.tile_norms[(static_cast<size_t>(e_local) * blocks_k + kb) * blocks_n + nb] = sqrtf(sq);
                }
            }
        }
    }
}

template <typename Fn>
static inline void ensure_wgrad_carveout(Fn fn)
{
    static std::once_flag flag;
    std::call_once(flag, [&]() {
        cudaFuncSetAttribute(
            reinterpret_cast<const void*>(fn),
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
    });
}

template <bool IS_FP8, bool BLOCK_X, bool BLOCK_Y, bool ACCUMULATE, bool RETURN_NORMS>
static inline void launch_one_wgrad(const GroupedWgradParams& p, dim3 grid, cudaStream_t stream)
{
    auto fn = exl3_grouped_wgrad_kernel<IS_FP8, BLOCK_X, BLOCK_Y, ACCUMULATE, RETURN_NORMS>;
    ensure_wgrad_carveout(fn);
    fn<<<grid, 256, 0, stream>>>(p);
}

template <bool IS_FP8, bool BLOCK_X, bool BLOCK_Y>
static inline void launch_wgrad_flags(
    const GroupedWgradParams& p, bool accumulate, bool return_norms, dim3 grid, cudaStream_t stream)
{
    if (!accumulate && !return_norms)
        launch_one_wgrad<IS_FP8, BLOCK_X, BLOCK_Y, false, false>(p, grid, stream);
    else if (!accumulate && return_norms)
        launch_one_wgrad<IS_FP8, BLOCK_X, BLOCK_Y, false, true >(p, grid, stream);
    else if (accumulate && !return_norms)
        launch_one_wgrad<IS_FP8, BLOCK_X, BLOCK_Y, true,  false>(p, grid, stream);
    else
        launch_one_wgrad<IS_FP8, BLOCK_X, BLOCK_Y, true,  true >(p, grid, stream);
}

}  // namespace wgrad_detail

void launch_exl3_grouped_wgrad(
    const GroupedWgradParams& p,
    bool is_fp8,
    bool block_x,
    bool block_y,
    bool accumulate,
    bool return_norms,
    cudaStream_t stream)
{
    const int e_chunk = p.expert_end - p.expert_start;
    if (e_chunk <= 0 || p.K <= 0 || p.N <= 0) return;
    const int grid_tiles = (p.K / 128) * (p.N / 128);
    dim3 grid(grid_tiles, e_chunk);

    if (!is_fp8)
    {
        if (!block_x && !block_y) wgrad_detail::launch_wgrad_flags<false, false, false>(p, accumulate, return_norms, grid, stream);
        else if (block_x && block_y) wgrad_detail::launch_wgrad_flags<false, true, true>(p, accumulate, return_norms, grid, stream);
        else if (block_x && !block_y) wgrad_detail::launch_wgrad_flags<false, true, false>(p, accumulate, return_norms, grid, stream);
        else wgrad_detail::launch_wgrad_flags<false, false, true>(p, accumulate, return_norms, grid, stream);
    }
    else
    {
        if (!block_x && !block_y) wgrad_detail::launch_wgrad_flags<true, false, false>(p, accumulate, return_norms, grid, stream);
        else if (block_x && block_y) wgrad_detail::launch_wgrad_flags<true, true, true>(p, accumulate, return_norms, grid, stream);
        else if (block_x && !block_y) wgrad_detail::launch_wgrad_flags<true, true, false>(p, accumulate, return_norms, grid, stream);
        else wgrad_detail::launch_wgrad_flags<true, false, true>(p, accumulate, return_norms, grid, stream);
    }
}

}  // namespace exl3_core
