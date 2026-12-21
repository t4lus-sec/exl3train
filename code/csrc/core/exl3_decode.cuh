#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace exl3_core {

// Exact ExLlamaV3 mul1 (codebook 2) constants:
//   w_exact = (byte_sum(idx * 0x83DCD12D) - 510.26832018) * K_INV
//   K_INV   = __ushort_as_half(0x1eee) = 1774 / 262144 = 0.00676727294921875f
//   byte_sum in [0, 1005] across all 65536 16-bit trellis indices.
//
// INT8 (s8) decode:
//   q = (byte_sum - 509) >> 2  in [-128, +124] (zero clipping, 41.90 dB SNR).
//   Zero-shift trick: dp4a.u32.s32(prod, 0x40404040, -32576) computes 64*(byte_sum - 509)
//   in [-32576, +31744]; byte 1 (bits [15:8]) is bit-exact to (byte_sum - 509) >> 2!
//   Effective weight scale: 4 * K_INV.
//
// FP8 (e4m3) decode:
//   IEEE-754 bit-hack: dp4a.u32.u32(prod, 0x01010101, 0x4A800000) yields exact float
//   2^22 + 0.5 * byte_sum = 4194304.0f + 0.5f * byte_sum.
//   Subtracting 4194559.0f yields exact 0.5 * (byte_sum - 510) in [-255.0, +247.5],
//   completely inside normal E4M3 range [-448, +448] (zero saturation, zero subnormals, 31.37 dB SNR).
//   Effective weight scale: 2 * K_INV.

constexpr uint32_t MUL1_MULT       = 0x83DCD12Du;
constexpr float    MUL1_K_INV      = 1774.0f / 262144.0f;  // 0.00676727294921875f
constexpr float    MUL1_S8_SCALE   = 4.0f * MUL1_K_INV;
constexpr float    MUL1_FP8_SCALE  = 2.0f * MUL1_K_INV;
constexpr float    INV_SQRT_128    = 0.08838834764831845f;

#define EXL3_BFE16_IMM(dst, src, pos) \
    asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(pos))

#define EXL3_FSHF_IMM(dst, lo, hi, shift) \
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(dst) : "r"(lo), "r"(hi), "n"(shift))

__device__ __forceinline__ uint32_t fshift64(uint32_t b, uint32_t a, int shift)
{
    uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    return static_cast<uint32_t>(merged >> shift);
}

template <int WORDS>
__device__ __forceinline__ int wrap_word(int i)
{
    return (i >= WORDS) ? (i - WORDS) : i;
}

template <int POS>
__device__ __forceinline__ uint32_t bfe16_const(uint32_t src)
{
    if constexpr (POS == 0) return src & 0xffffu;
    else if constexpr (POS == 16) return src >> 16;
    else if constexpr (POS == 8) return __byte_perm(src, 0u, 0x7721u);
    else
    {
        uint32_t dst;
        asm("bfe.u32 %0, %1, %2, 16;" : "=r"(dst) : "r"(src), "n"(POS));
        return dst;
    }
}

// Compact lane-constant extraction metadata (1 reg) matching ExLlamaV3 exl3_dq.cuh
template <int BITS, bool HALF>
struct DqLaneMeta
{
    uint32_t p0;

    __device__ __forceinline__ explicit DqLaneMeta(int lane_id)
    {
        const int t_offset = lane_id << 3;
        p0 = static_cast<uint32_t>(lane_id);
        if constexpr (HALF)
        {
            constexpr int bits2 = 2 * BITS + 1;
            constexpr int words = 4 * bits2;
            constexpr int gspan = 18 + 3 * BITS;
            const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
            const int e3 = e7 - 2 * bits2;
            uint32_t lo7 = static_cast<uint32_t>(wrap_word<words>((e7 - gspan) >> 5));
            uint32_t hi7 = static_cast<uint32_t>(wrap_word<words>((e7 - 1) >> 5));
            uint32_t s7  = static_cast<uint32_t>((-e7) & 31);
            uint32_t lo3 = static_cast<uint32_t>(wrap_word<words>((e3 - gspan) >> 5));
            uint32_t hi3 = static_cast<uint32_t>(wrap_word<words>((e3 - 1) >> 5));
            uint32_t s3  = static_cast<uint32_t>((-e3) & 31);
            p0 = lo7 | (hi7 << 5) | (s7 << 10) | (lo3 << 15) | (hi3 << 20) | (s3 << 25);
        }
        else if constexpr (BITS == 3)
        {
            const int b1 = (t_offset + 257) * 3;
            const int b0 = b1 - 16;
            const int b2 = b1 + 21;
            uint32_t i0 = static_cast<uint32_t>(wrap_word<24>(b0 >> 5));
            uint32_t i1 = static_cast<uint32_t>(wrap_word<24>((b2 - 1) >> 5));
            uint32_t s0 = static_cast<uint32_t>((-b2) & 31);
            uint32_t s1 = (s0 + 12u) & 31u;
            uint32_t ge20 = (s0 >= 20u) ? 1u : 0u;
            p0 = i0 | (i1 << 5) | (s0 << 10) | (s1 << 15) | (ge20 << 20);
        }
        else if constexpr (BITS == 5)
        {
            const uint32_t idx2 = static_cast<uint32_t>(((40 * lane_id + 1319) >> 5) - 40);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? (idx1 - 1u) : 39u;
            const uint32_t sh   = static_cast<uint32_t>((24 - (lane_id << 3)) & 31);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (BITS == 6)
        {
            const uint32_t idx2 = static_cast<uint32_t>(((48 * lane_id + 1583) >> 5) - 48);
            const uint32_t idx1 = idx2 - 1u;
            const uint32_t idx0 = idx1 ? (idx1 - 1u) : 47u;
            const uint32_t sh   = (lane_id & 1) ? 0u : 16u;
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
        else if constexpr (BITS == 7)
        {
            const int i0 = (56 * lane_id + 1783) >> 5;
            uint32_t idx0 = static_cast<uint32_t>(i0 >= 56 ? i0 - 56 : i0);
            uint32_t idx1 = (idx0 == 55u) ? 0u : (idx0 + 1u);
            uint32_t idx2 = (idx1 == 55u) ? 0u : (idx1 + 1u);
            uint32_t sh   = static_cast<uint32_t>(((lane_id + 1) & 3) << 3);
            p0 = idx0 | (idx1 << 6) | (idx2 << 12) | (sh << 18);
        }
    }
};

// Extract 8 raw 16-bit trellis indices for lane_id = 4*c + r (c in 0..7, r in 0..3):
//   w0..w3 = W[2r, c], W[2r+1, c], W[2r+8, c], W[2r+9, c]
//   w4..w7 = W[2r, c+8], W[2r+1, c+8], W[2r+8, c+8], W[2r+9, c+8]
template <int BITS, bool HALF>
__device__ __forceinline__ void dq_extract_w8(
    const uint32_t* __restrict__ ptr,
    const DqLaneMeta<BITS, HALF>& m,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
    if constexpr (HALF)
    {
        const uint32_t lo7 = m.p0 & 31u;
        const uint32_t hi7 = (m.p0 >> 5) & 31u;
        const uint32_t s7  = (m.p0 >> 10) & 31u;
        const uint32_t lo3 = (m.p0 >> 15) & 31u;
        const uint32_t hi3 = (m.p0 >> 20) & 31u;
        const uint32_t s3  = (m.p0 >> 25) & 31u;
        uint32_t t7 = __funnelshift_r(ptr[hi7], ptr[lo7], s7);
        w7 = t7 & 0xffffu;
        w6 = bfe16_const<BITS + 1>(t7);
        w5 = bfe16_const<2 * BITS + 1>(t7);
        w4 = bfe16_const<3 * BITS + 2>(t7);
        uint32_t t3 = __funnelshift_r(ptr[hi3], ptr[lo3], s3);
        w3 = t3 & 0xffffu;
        w2 = bfe16_const<BITS + 1>(t3);
        w1 = bfe16_const<2 * BITS + 1>(t3);
        w0 = bfe16_const<3 * BITS + 2>(t3);
    }
    else if constexpr (BITS == 1)
    {
        int t_offset = static_cast<int>(m.p0) << 3;
        uint32_t i1 = static_cast<uint32_t>(t_offset >> 5);
        uint32_t i0 = (i1 + 7u) & 7u;
        uint32_t b = __funnelshift_r(ptr[i1], ptr[i0], (~t_offset) & 24);
        w7 = b & 0xffffu;
        EXL3_BFE16_IMM(w6, b, 1); EXL3_BFE16_IMM(w5, b, 2); EXL3_BFE16_IMM(w4, b, 3);
        EXL3_BFE16_IMM(w3, b, 4); EXL3_BFE16_IMM(w2, b, 5); EXL3_BFE16_IMM(w1, b, 6); EXL3_BFE16_IMM(w0, b, 7);
    }
    else if constexpr (BITS == 2)
    {
        int t_offset = static_cast<int>(m.p0) << 3;
        uint32_t i1 = static_cast<uint32_t>(t_offset >> 4);
        uint32_t i0 = (i1 + 15u) & 15u;
        uint32_t b = __funnelshift_r(ptr[i1], ptr[i0], ((~t_offset) & 8) << 1);
        w7 = b & 0xffffu;
        EXL3_BFE16_IMM(w6, b, 2);  EXL3_BFE16_IMM(w5, b, 4);  EXL3_BFE16_IMM(w4, b, 6);
        EXL3_BFE16_IMM(w3, b, 8);  EXL3_BFE16_IMM(w2, b, 10); EXL3_BFE16_IMM(w1, b, 12); EXL3_BFE16_IMM(w0, b, 14);
    }
    else if constexpr (BITS == 3)
    {
        const uint32_t a = ptr[m.p0 & 31u];
        const uint32_t b = ptr[(m.p0 >> 5) & 31u];
        const int s0 = static_cast<int>((m.p0 >> 10) & 31u);
        const int s1 = static_cast<int>((m.p0 >> 15) & 31u);
        const bool ge20 = ((m.p0 >> 20) & 1u) != 0u;
        uint32_t t7 = __funnelshift_r(b, a, s0);
        w7 = t7 & 0xffffu;
        EXL3_BFE16_IMM(w6, t7, 3); EXL3_BFE16_IMM(w5, t7, 6); EXL3_BFE16_IMM(w4, t7, 9);
        uint32_t t3 = __funnelshift_r(ge20 ? a : b, ge20 ? 0u : a, s1);
        w3 = t3 & 0xffffu;
        EXL3_BFE16_IMM(w2, t3, 3); EXL3_BFE16_IMM(w1, t3, 6); EXL3_BFE16_IMM(w0, t3, 9);
    }
    else if constexpr (BITS == 4)
    {
        uint32_t i1 = m.p0;
        uint32_t i0 = (i1 + 31u) & 31u;
        uint32_t a = ptr[i0];
        uint32_t b = ptr[i1];
        uint32_t s;
        EXL3_FSHF_IMM(s, b, a, 20);
        w7 = b & 0xffffu;
        EXL3_BFE16_IMM(w6, b, 4); EXL3_BFE16_IMM(w5, b, 8); EXL3_BFE16_IMM(w4, b, 12); EXL3_BFE16_IMM(w3, b, 16);
        w2 = s & 0xffffu;
        EXL3_BFE16_IMM(w1, s, 4); EXL3_BFE16_IMM(w0, s, 8);
    }
    else if constexpr (BITS == 5)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        EXL3_FSHF_IMM(m0, lo, mid, 20);
        w7 = lo & 0xffffu;
        EXL3_BFE16_IMM(w6, lo, 5); EXL3_BFE16_IMM(w5, lo, 10); EXL3_BFE16_IMM(w4, lo, 15);
        w3 = m0 & 0xffffu;
        EXL3_BFE16_IMM(w2, m0, 5); EXL3_BFE16_IMM(w1, m0, 10); EXL3_BFE16_IMM(w0, m0, 15);
    }
    else if constexpr (BITS == 6)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        uint32_t m0;
        EXL3_FSHF_IMM(m0, lo, mid, 18);
        w7 = lo & 0xffffu;
        EXL3_BFE16_IMM(w6, lo, 6); EXL3_BFE16_IMM(w5, lo, 12);
        w4 = m0 & 0xffffu;
        EXL3_BFE16_IMM(w3, m0, 6); EXL3_BFE16_IMM(w2, m0, 12);
        EXL3_BFE16_IMM(w1, mid, 4); EXL3_BFE16_IMM(w0, mid, 10);
    }
    else if constexpr (BITS == 7)
    {
        const uint32_t u0 = ptr[m.p0 & 63u];
        const uint32_t u1 = ptr[(m.p0 >> 6) & 63u];
        const uint32_t u2 = ptr[(m.p0 >> 12) & 63u];
        const int sh = static_cast<int>((m.p0 >> 18) & 31u);
        const uint32_t lo  = __funnelshift_r(u2, u1, sh);
        const uint32_t mid = __funnelshift_r(u1, u0, sh);
        const uint32_t hi  = u0 >> sh;
        uint32_t m0;
        EXL3_FSHF_IMM(m0, lo, mid, 21);
        w7 = lo & 0xffffu;
        EXL3_BFE16_IMM(w6, lo, 7); EXL3_BFE16_IMM(w5, lo, 14);
        w4 = m0 & 0xffffu;
        EXL3_BFE16_IMM(w3, m0, 7); EXL3_BFE16_IMM(w2, m0, 14);
        EXL3_BFE16_IMM(w1, mid, 10);
        EXL3_FSHF_IMM(w0, mid, hi, 17);
        w0 &= 0xffffu;
    }
    else // BITS == 8
    {
        const uint32_t lane = m.p0;
        const uint32_t u0 = ptr[(2u * lane + 63u) & 63u];
        const uint32_t u1 = ptr[(2u * lane) & 63u];
        const uint32_t u2 = ptr[(2u * lane + 1u) & 63u];
        w7 = u2 & 0xffffu;
        EXL3_BFE16_IMM(w6, u2, 8); EXL3_BFE16_IMM(w5, u2, 16);
        EXL3_FSHF_IMM(w4, u2, u1, 24); w4 &= 0xffffu;
        w3 = u1 & 0xffffu;
        EXL3_BFE16_IMM(w2, u1, 8); EXL3_BFE16_IMM(w1, u1, 16);
        EXL3_FSHF_IMM(w0, u1, u0, 24); w0 &= 0xffffu;
    }
}

// Zero-shift mul1 -> 4x s8 packed into uint32_t: byte i = (byte_sum(wi * MUL1_MULT) - 509) >> 2
__device__ __forceinline__ uint32_t mul1_s8_x64(uint32_t w)
{
    uint32_t prod = w * MUL1_MULT;
    int32_t d;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(prod), "r"(0x40404040u), "r"(-32576));
    return static_cast<uint32_t>(d);
}

__device__ __forceinline__ uint32_t decode_mul1_4x_s8(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
    uint32_t d0 = mul1_s8_x64(w0);
    uint32_t d1 = mul1_s8_x64(w1);
    uint32_t d2 = mul1_s8_x64(w2);
    uint32_t d3 = mul1_s8_x64(w3);
    // Byte 1 of each d_i is the exact signed int8 value
    uint32_t p01 = __byte_perm(d0, d1, 0x0051u);
    uint32_t p23 = __byte_perm(d2, d3, 0x0051u);
    return __byte_perm(p01, p23, 0x5410u);
}

// Zero-saturation mul1 -> 4x e4m3 packed into uint32_t: byte i = e4m3(0.5 * (byte_sum(wi * MUL1_MULT) - 510))
__device__ __forceinline__ float mul1_half_f32(uint32_t w)
{
    uint32_t prod = w * MUL1_MULT;
    uint32_t fb;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(fb) : "r"(prod), "r"(0x01010101u), "r"(0x4A800000u));
    return __uint_as_float(fb) - 4194559.0f;
}

__device__ __forceinline__ uint16_t cvt_f32x2_e4m3x2(float lo, float hi)
{
    uint16_t out;
    // PTX cvt.rn.satfinite.e4m3x2.f32 d, a, b: a -> high byte [15:8], b -> low byte [7:0]
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint32_t decode_mul1_4x_e4m3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
    float f0 = mul1_half_f32(w0);
    float f1 = mul1_half_f32(w1);
    float f2 = mul1_half_f32(w2);
    float f3 = mul1_half_f32(w3);
    uint16_t p01 = cvt_f32x2_e4m3x2(f0, f1);
    uint16_t p23 = cvt_f32x2_e4m3x2(f2, f3);
    return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
}

template <bool IS_FP8>
__device__ __forceinline__ uint32_t decode_mul1_4x(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3)
{
    if constexpr (IS_FP8) return decode_mul1_4x_e4m3(w0, w1, w2, w3);
    else                  return decode_mul1_4x_s8(w0, w1, w2, w3);
}

// Precomputed lane-constant routing indices for zero-SMEM register repacking of 16x16 tiles
struct RepackFwdMeta
{
    int src_even;
    int src_odd;
    uint32_t prmt_sel;

    __device__ __forceinline__ explicit RepackFwdMeta(int lane)
    {
        int r = lane & 3;
        src_even = (lane & ~3) | ((r & 1) << 1);
        src_odd  = src_even | 1;
        prmt_sel = (r & 2) ? 0x7632u : 0x5410u;
    }
};

// Forward repack (4 SHFL + 2 PRMT per 16x16 tile):
// Turns u_c0 = {W[2r,c], W[2r+1,c], W[2r+8,c], W[2r+9,c]} and u_c8 (col c+8)
// into exact mma.m16n8k32 B-fragment words for k in 0..15:
//   b_lo = {W[4r..4r+3, c]}, b_hi = {W[4r..4r+3, c+8]}
__device__ __forceinline__ void repack_fwd_16x16(
    uint32_t u_c0, uint32_t u_c8,
    const RepackFwdMeta& rm,
    uint32_t& b_lo, uint32_t& b_hi)
{
    uint32_t e0 = __shfl_sync(0xffffffffu, u_c0, rm.src_even);
    uint32_t o0 = __shfl_sync(0xffffffffu, u_c0, rm.src_odd);
    b_lo = __byte_perm(e0, o0, rm.prmt_sel);

    uint32_t e1 = __shfl_sync(0xffffffffu, u_c8, rm.src_even);
    uint32_t o1 = __shfl_sync(0xffffffffu, u_c8, rm.src_odd);
    b_hi = __byte_perm(e1, o1, rm.prmt_sel);
}

struct RepackDgradMeta
{
    uint32_t sel1;
    uint32_t sel2;
    int c1;
    int src_lane;

    __device__ __forceinline__ explicit RepackDgradMeta(int lane)
    {
        int c = lane >> 2;
        int t = lane & 3;
        int g = lane >> 2;
        sel1 = (c & 1) ? 0x3715u : 0x6240u;
        sel2 = (c & 2) ? 0x3276u : 0x5410u;
        c1   = (c >> 1) & 1;
        src_lane = ((t & 1) << 4) | ((t & 2) << 2) | ((g & 1) << 2) | (g >> 1);
    }
};

// Zero-SMEM in-register 16x16 transpose repack for dgrad (7 SHFL + 4 PRMT per 16x16 tile):
// Turns u_c0, u_c8 (in W[k, n] layout) into exact mma.m16n8k32 B-fragment words for W^T[n, k]:
//   b_lo = {W[g,   4t..4t+3]}  (output k = g in 0..7,   reduction n = 4t..4t+3)
//   b_hi = {W[g+8, 4t..4t+3]}  (output k = g+8 in 8..15, reduction n = 4t..4t+3)
__device__ __forceinline__ void repack_dgrad_16x16(
    uint32_t u_c0, uint32_t u_c8,
    const RepackDgradMeta& rm,
    uint32_t& b_lo, uint32_t& b_hi)
{
    // Stage 1: pair c with c^1 (xor 4) -> group 2 consecutive n's per k-parity
    uint32_t peer_c0 = __shfl_xor_sync(0xffffffffu, u_c0, 4);
    uint32_t peer_c8 = __shfl_xor_sync(0xffffffffu, u_c8, 4);
    uint32_t p_lo = __byte_perm(u_c0, peer_c0, rm.sel1);
    uint32_t p_hi = __byte_perm(u_c8, peer_c8, rm.sel1);

    // Stage 2: pair c with c^2 (xor 8) -> group 4 consecutive n's per k
    uint32_t peer_p_lo = __shfl_xor_sync(0xffffffffu, p_lo, 8);
    uint32_t peer_p_hi = __shfl_xor_sync(0xffffffffu, p_hi, 8);
    uint32_t q_n0 = __byte_perm(p_lo, peer_p_lo, rm.sel2);
    uint32_t q_n8 = __byte_perm(p_hi, peer_p_hi, rm.sel2);

    // Stage 2.5: swap q_n8 (c1=0) with q_n0 (c1=1) so c1 indexes n_half and reg indexes k_strip
    uint32_t send = rm.c1 ? q_n0 : q_n8;
    uint32_t recv = __shfl_xor_sync(0xffffffffu, send, 8);
    uint32_t v_strip0 = rm.c1 ? recv : q_n0;
    uint32_t v_strip1 = rm.c1 ? q_n8 : recv;

    // Stage 3: route to exact mma.m16n8k32 (g, t) lane
    b_lo = __shfl_sync(0xffffffffu, v_strip0, rm.src_lane);
    b_hi = __shfl_sync(0xffffffffu, v_strip1, rm.src_lane);
}

// 128-point Sylvester Hadamard transform across 1 warp (4 floats per lane, unnormalized; caller applies 1/sqrt(128))
__device__ __forceinline__ void had128_warp(float& v0, float& v1, float& v2, float& v3, int lane)
{
    float s0 = v0 + v1, d0 = v0 - v1;
    float s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1;
    float h2 = s0 - s1, h3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xffffffffu, h0, i));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xffffffffu, h1, i));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xffffffffu, h2, i));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xffffffffu, h3, i));
    }
    v0 = h0; v1 = h1; v2 = h2; v3 = h3;
}

}  // namespace exl3_core
