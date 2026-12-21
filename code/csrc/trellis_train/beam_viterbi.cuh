#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include "launch_api.h"

namespace trellis_train {

// ============================================================================
// Exact ExLlamaV3 `mul1` Codebook Constants & 3-Instruction Blackwell Decode
// ============================================================================
static constexpr uint32_t MUL1_MULT = 0x83DCD12Du;
// EXACT __ushort_as_half(0x1eee) = 1774.0 / 262144.0 = 0.00676727294921875f!
static constexpr float MUL1_K_INV = 0.00676727294921875f;
static constexpr float MUL1_K_BIAS_F16 = -10.3828125f;            // exact __ushort_as_half(0xc931)
// Exact FP32 bias for dp4a(..., 0x4B000000): (1024 - 8388608) * K_INV + K_BIAS_F16 = -56771.453125f (0.00e+00 err!)
static constexpr float MUL1_DP4A_BIAS = -56771.453125f;

// Fast 3-instruction decode from precomputed product prod = state * 0x83DCD12Du
__device__ __forceinline__ float decode_mul1_from_prod(uint32_t prod) {
    uint32_t bits = __dp4a(prod, 0x01010101u, 0x4B000000u);
    return __fmaf_rn(__uint_as_float(bits), MUL1_K_INV, MUL1_DP4A_BIAS);
}

// Fast 3-instruction decode directly returning (val - w) where bias_minus_w = MUL1_DP4A_BIAS - w
__device__ __forceinline__ float decode_mul1_diff_from_prod(uint32_t prod, float bias_minus_w) {
    uint32_t bits = __dp4a(prod, 0x01010101u, 0x4B000000u);
    return __fmaf_rn(__uint_as_float(bits), MUL1_K_INV, bias_minus_w);
}

// Bit-exact match to ExLlamaV3 `decode_3inst<2>` (FP16 rounding)
__device__ __forceinline__ float decode_mul1_exact_f16_as_f32(uint32_t state) {
    uint32_t prod = (state & 0xFFFFu) * MUL1_MULT;
    uint32_t sum = __dp4a(prod, 0x01010101u, 0x6400u);
    half h = __ushort_as_half((uint16_t)sum);
    half out = __hfma(h, __ushort_as_half(0x1eeeu), __ushort_as_half(0xc931u));
    return __half2float(out);
}

// ============================================================================
// Exact ExLlamaV3 Tensor-Core 16x16 Tile Permutation & Bitrate Geometry
// ============================================================================
__device__ __forceinline__ int tc_perm_rowmajor(int i) {
    int t = i >> 3;
    int j = i & 7;
    int r = ((t & 3) << 1) + (j & 1) + ((j & 2) ? 8 : 0);
    int c = (t >> 2) + ((j & 4) ? 8 : 0);
    return (r << 4) | c;
}

template <int K_CODE>
struct RateSpec {
    // K_CODE: 0 -> 2.0, 1 -> 2.5, 2 -> 3.0, 3 -> 3.5, 4 -> 4.0, 5 -> 1.0, 6 -> 1.5
    static constexpr int KA =
        (K_CODE == 5 || K_CODE == 6) ? 1 :
        (K_CODE == 0 || K_CODE == 1) ? 2 :
        (K_CODE == 2 || K_CODE == 3) ? 3 : 4;
    static constexpr bool IS_HALF = (K_CODE == 1 || K_CODE == 3 || K_CODE == 6);
    static constexpr int U16_WORDS = 16 * KA + (IS_HALF ? 8 : 0);
    static constexpr int U32_WORDS = U16_WORDS / 2;
    static constexpr int RING_BITS = U32_WORDS * 32;
    static constexpr int D0 = KA;
    static constexpr int TAIL_BITS = 16 - D0;
    static constexpr uint32_t TAIL_MASK = (1u << TAIL_BITS) - 1u;
    static constexpr int FIRST_FORCED =
        (K_CODE == 5) ? 241 :
        (K_CODE == 6) ? 246 :
        (K_CODE == 0) ? 249 :
        (K_CODE == 1) ? 250 :
        (K_CODE == 2) ? 251 :
        (K_CODE == 3) ? 252 : 253;

    __device__ __forceinline__ static int d_of(int i) {
        if constexpr (IS_HALF) return KA + (i & 1);
        else return KA;
    }

    __device__ __forceinline__ static int end_bit(int i) {
        if constexpr (IS_HALF) return (i + 1) * KA + ((i + 1) >> 1);
        else return (i + 1) * KA;
    }

    __device__ __forceinline__ static int rem_after(int i) {
        return RING_BITS - end_bit(i);
    }

    __device__ __forceinline__ static uint32_t unpack_state(const uint32_t* words, int i) {
        int start = end_bit(i) - 16;
        if (start < 0) start += RING_BITS;
        int wi = start >> 5;
        int o = start & 31;
        int wi_next = (wi + 1 == U32_WORDS) ? 0 : (wi + 1);
        uint64_t v = ((uint64_t)words[wi] << 32) | (uint64_t)words[wi_next];
        return (uint32_t)((v >> (48 - o)) & 0xFFFFu);
    }
};

// ============================================================================
// Fast Deterministic Counter-Based RNG for Dither & Gumbel-Boltzmann
// ============================================================================
__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ float rand_uniform01(uint32_t seed, uint32_t a, uint32_t b) {
    uint32_t h = hash_u32(seed ^ hash_u32(a * 0x9E3779B9u + b));
    return ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float rand_normal(uint32_t seed, uint32_t a, uint32_t b) {
    float u1 = rand_uniform01(seed, a, b * 2u);
    float u2 = rand_uniform01(seed, a, b * 2u + 1u);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

// ============================================================================
// Packed Cost-Key Helpers (Top-21-bit FP32 cost | 7-bit parent | 4-bit branch)
// ============================================================================
__device__ __forceinline__ uint32_t pack_key(float cost, uint32_t parent, uint32_t branch) {
    uint32_t c_bits = __float_as_uint(cost) & 0xFFFFF800u;
    return c_bits | ((parent & 0x7Fu) << 4) | (branch & 0xFu);
}

__device__ __forceinline__ float unpack_cost(uint32_t key) {
    return __uint_as_float(key & 0xFFFFF800u);
}

__device__ __forceinline__ uint32_t unpack_parent(uint32_t key) {
    return (key >> 4) & 0x7Fu;
}

__device__ __forceinline__ uint32_t unpack_branch(uint32_t key) {
    return key & 0xFu;
}

static constexpr uint32_t KEY_INF = 0x7F7FF800u;

// ============================================================================
// Sub-Warp Bitonic Sort & Merge Primitives (W in {8, 16, 32})
// ============================================================================
template <int W, bool ASC>
__device__ __forceinline__ uint32_t subwarp_bitonic_sort(uint32_t val, int l) {
    #pragma unroll
    for (int size = 2; size <= W; size <<= 1) {
        bool dir = (size == W) ? ASC : (((l & size) == 0) ? ASC : !ASC);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, stride, W);
            bool take_min = dir ? ((l & stride) == 0) : ((l & stride) != 0);
            val = take_min ? min(val, other) : max(val, other);
        }
    }
    return val;
}

template <int W, bool ASC>
__device__ __forceinline__ uint32_t subwarp_bitonic_merge(uint32_t val, int l) {
    #pragma unroll
    for (int stride = W >> 1; stride > 0; stride >>= 1) {
        uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, val, stride, W);
        bool take_min = ASC ? ((l & stride) == 0) : ((l & stride) != 0);
        val = take_min ? min(val, other) : max(val, other);
    }
    return val;
}

// ============================================================================
// Multi-Warp Block Bitonic Sort (ASC or DESC directly!) & Merge (B in {64, 128})
// ============================================================================
template <int B, bool ASC>
__device__ __forceinline__ uint32_t block_bitonic_sort(uint32_t val, uint32_t* s_buf, int tid) {
    int lane = tid & 31;
    int warp = tid >> 5;
    if constexpr (B == 64) {
        if (warp == 0) val = subwarp_bitonic_sort<32, ASC>(val, lane);
        else           val = subwarp_bitonic_sort<32, !ASC>(val, lane);
        s_buf[tid] = val;
        __syncthreads();
        uint32_t other = s_buf[tid ^ 32];
        bool take_min = ASC ? (warp == 0) : (warp != 0);
        val = take_min ? min(val, other) : max(val, other);
        val = subwarp_bitonic_merge<32, ASC>(val, lane);
        return val;
    } else if constexpr (B == 128) {
        if ((warp & 1) == 0) val = subwarp_bitonic_sort<32, ASC>(val, lane);
        else                 val = subwarp_bitonic_sort<32, !ASC>(val, lane);
        s_buf[tid] = val;
        __syncthreads();
        uint32_t other32 = s_buf[tid ^ 32];
        if (warp < 2) {
            bool take_min = ASC ? (warp == 0) : (warp != 0);
            val = take_min ? min(val, other32) : max(val, other32);
            val = subwarp_bitonic_merge<32, ASC>(val, lane);
        } else {
            bool take_min = (!ASC) ? (warp == 2) : (warp != 2);
            val = take_min ? min(val, other32) : max(val, other32);
            val = subwarp_bitonic_merge<32, !ASC>(val, lane);
        }
        s_buf[tid] = val;
        __syncthreads();
        uint32_t other64 = s_buf[tid ^ 64];
        bool take_min64 = ASC ? (tid < 64) : (tid >= 64);
        val = take_min64 ? min(val, other64) : max(val, other64);
        s_buf[tid] = val;
        __syncthreads();
        uint32_t other32b = s_buf[tid ^ 32];
        bool take_min32 = ASC ? ((tid & 32) == 0) : ((tid & 32) != 0);
        val = take_min32 ? min(val, other32b) : max(val, other32b);
        val = subwarp_bitonic_merge<32, ASC>(val, lane);
        return val;
    }
}

template <int B>
__device__ __forceinline__ uint32_t block_bitonic_merge_asc(uint32_t val, uint32_t* s_buf, int tid) {
    int lane = tid & 31;
    if constexpr (B == 64) {
        s_buf[tid] = val;
        __syncthreads();
        uint32_t other = s_buf[tid ^ 32];
        val = (tid < 32) ? min(val, other) : max(val, other);
        val = subwarp_bitonic_merge<32, true>(val, lane);
        return val;
    } else if constexpr (B == 128) {
        s_buf[tid] = val;
        __syncthreads();
        uint32_t other64 = s_buf[tid ^ 64];
        val = (tid < 64) ? min(val, other64) : max(val, other64);
        s_buf[tid] = val;
        __syncthreads();
        uint32_t other32 = s_buf[tid ^ 32];
        val = ((tid & 32) == 0) ? min(val, other32) : max(val, other32);
        val = subwarp_bitonic_merge<32, true>(val, lane);
        return val;
    }
}

// ============================================================================
// Evaluate All 2^di Children of One Parent State & Keep Top-3 in Registers
// ============================================================================
template <int DI>
__device__ __forceinline__ void eval_children_top3(
    uint32_t parent_state,
    float parent_cost,
    uint32_t parent_slot,
    float bias_minus_w,
    uint32_t& k0,
    uint32_t& k1,
    uint32_t& k2
) {
    k0 = KEY_INF;
    k1 = KEY_INF;
    k2 = KEY_INF;
    if (parent_cost >= 1e20f) return;

    constexpr int NBR = 1 << DI;
    uint32_t base_state = (parent_state << DI) & 0xFFFFu;
    uint32_t prod = base_state * MUL1_MULT;

    #pragma unroll
    for (int b = 0; b < NBR; ++b) {
        float d = decode_mul1_diff_from_prod(prod, bias_minus_w);
        float c = fmaf(d, d, parent_cost);
        uint32_t key = pack_key(c, parent_slot, (uint32_t)b);
        if (key < k0) {
            k2 = k1; k1 = k0; k0 = key;
        } else if (key < k1) {
            k2 = k1; k1 = key;
        } else if (key < k2) {
            k2 = key;
        }
        prod += MUL1_MULT;
    }
}

// ============================================================================
// Sub-Warp Beam Step (B in {8, 16, 32}): ZERO __syncthreads()!
// Supports compact 1-byte backpointer packing when PACKED_1B == true!
// ============================================================================
template <int B, int DI, bool PACKED_1B, int BR_SHIFT>
__device__ __forceinline__ void subwarp_beam_step(
    uint32_t& beam_state,
    float& beam_cost,
    float& cost_offset,
    float target_w,
    int l,
    uint8_t* bp_parent_row,
    uint8_t* bp_bits_row
) {
    float bias_minus_w = MUL1_DP4A_BIAS - target_w;
    uint32_t k0, k1, k2;
    eval_children_top3<DI>(beam_state, beam_cost, (uint32_t)l, bias_minus_w, k0, k1, k2);

    uint32_t top = subwarp_bitonic_sort<B, true>(k0, l);

    // Merge k1 (almost always needed) and k2 (with instant __ballot_sync skip!)
    {
        uint32_t cutoff = __shfl_sync(0xFFFFFFFFu, top, B - 1, B);
        if (__ballot_sync(0xFFFFFFFFu, k1 < cutoff) != 0u) {
            uint32_t k1_desc = subwarp_bitonic_sort<B, false>(k1, l);
            top = min(top, k1_desc);
            top = subwarp_bitonic_merge<B, true>(top, l);
        }
    }
    if constexpr (DI >= 3) {
        uint32_t cutoff = __shfl_sync(0xFFFFFFFFu, top, B - 1, B);
        if (__ballot_sync(0xFFFFFFFFu, k2 < cutoff) != 0u) {
            uint32_t k2_desc = subwarp_bitonic_sort<B, false>(k2, l);
            top = min(top, k2_desc);
            top = subwarp_bitonic_merge<B, true>(top, l);
        }
    }

    uint32_t parent = unpack_parent(top);
    uint32_t branch = unpack_branch(top);
    uint32_t parent_st = __shfl_sync(0xFFFFFFFFu, beam_state, (int)parent, B);
    beam_state = ((parent_st << DI) | branch) & 0xFFFFu;

    float new_c = unpack_cost(top);
    float c0 = __shfl_sync(0xFFFFFFFFu, new_c, 0, B);
    if (c0 < 1e20f) {
        beam_cost = new_c - c0;
        cost_offset += c0;
    } else {
        beam_cost = new_c;
    }

    if (bp_parent_row != nullptr) {
        if constexpr (PACKED_1B) {
            bp_parent_row[l] = (uint8_t)((parent << BR_SHIFT) | branch);
        } else {
            bp_parent_row[l] = (uint8_t)parent;
            if (bp_bits_row != nullptr) {
                uint32_t partner_br = __shfl_xor_sync(0xFFFFFFFFu, branch, 1, B);
                if ((l & 1) == 0) {
                    bp_bits_row[l >> 1] = (uint8_t)(branch | (partner_br << 4));
                }
            }
        }
    }
}

// ============================================================================
// Multi-Warp Block Beam Step (B in {64, 128}) — Lean Minimal-Sync Design!
// ============================================================================
template <int B, int DI>
__device__ __forceinline__ void block_beam_step(
    uint32_t& beam_state,
    float& beam_cost,
    float& cost_offset,
    float target_w,
    int tid,
    uint32_t* s_sort_buf,     // [B]
    uint16_t* s_states_buf,   // [B]
    uint32_t* s_scalars,      // [2]: [0]=cutoff, [1]=c0_key
    uint8_t* bp_parent_row,   // [B]
    uint8_t* bp_bits_row      // [B/2]
) {
    // Piggyback s_states_buf write on the first sync inside block_bitonic_sort!
    s_states_buf[tid] = (uint16_t)beam_state;

    float bias_minus_w = MUL1_DP4A_BIAS - target_w;
    uint32_t k0, k1, k2;
    eval_children_top3<DI>(beam_state, beam_cost, (uint32_t)tid, bias_minus_w, k0, k1, k2);

    uint32_t top = block_bitonic_sort<B, true>(k0, s_sort_buf, tid);
    if (tid == B - 1) s_scalars[0] = top;
    __syncthreads();

    // Merge k1 using direct descending block sort (saves 1 sync + 1 SMEM pass!)
    if (__syncthreads_or(k1 < s_scalars[0])) {
        uint32_t k1_desc = block_bitonic_sort<B, false>(k1, s_sort_buf, tid);
        top = min(top, k1_desc);
        top = block_bitonic_merge_asc<B>(top, s_sort_buf, tid);
        if (tid == B - 1) s_scalars[0] = top;
        __syncthreads();
    }

    // Merge k2 only for DI >= 3 and only when at least one lane beats cutoff
    if constexpr (DI >= 3) {
        if (__syncthreads_or(k2 < s_scalars[0])) {
            uint32_t k2_desc = block_bitonic_sort<B, false>(k2, s_sort_buf, tid);
            top = min(top, k2_desc);
            top = block_bitonic_merge_asc<B>(top, s_sort_buf, tid);
        }
    }

    if (tid == 0) s_scalars[1] = top;
    __syncthreads();

    uint32_t parent = unpack_parent(top);
    uint32_t branch = unpack_branch(top);
    uint32_t parent_st = (uint32_t)s_states_buf[parent];
    beam_state = ((parent_st << DI) | branch) & 0xFFFFu;

    float new_c = unpack_cost(top);
    float c0 = unpack_cost(s_scalars[1]);
    if (c0 < 1e20f) {
        beam_cost = new_c - c0;
        cost_offset += c0;
    } else {
        beam_cost = new_c;
    }

    if (bp_parent_row != nullptr) {
        bp_parent_row[tid] = (uint8_t)parent;
    }
    if (bp_bits_row != nullptr) {
        uint32_t partner_br = __shfl_xor_sync(0xFFFFFFFFu, branch, 1, 32);
        if ((tid & 1) == 0) {
            bp_bits_row[tid >> 1] = (uint8_t)(branch | (partner_br << 4));
        }
    }
    __syncthreads();
}

// ============================================================================
// Parallel 4-Thread MSB-First Trellis Packer (Bit-Exact ExLlamaV3 Format!)
// ============================================================================
template <int K_CODE>
__device__ __forceinline__ void pack_tile_bits_4threads(
    const uint8_t* out_bits,
    uint32_t* out_words,
    int t4
) {
    using Spec = RateSpec<K_CODE>;
    constexpr int WORDS_PER_Q = Spec::U32_WORDS / 4;
    static_assert(Spec::U32_WORDS % 4 == 0);
    int i_start = t4 * 64;
    int w_start = t4 * WORDS_PER_Q;
    uint32_t local_w[WORDS_PER_Q];
    #pragma unroll
    for (int w = 0; w < WORDS_PER_Q; ++w) local_w[w] = 0u;
    int pos = 0;
    for (int j = 0; j < 64; ++j) {
        int i = i_start + j;
        int di = Spec::d_of(i);
        uint32_t v = (uint32_t)out_bits[i] & ((1u << di) - 1u);
        #pragma unroll
        for (int b = 3; b >= 0; --b) {
            if (b < di) {
                if ((v >> b) & 1u) {
                    local_w[pos >> 5] |= (1u << (31 - (pos & 31)));
                }
                ++pos;
            }
        }
    }
    #pragma unroll
    for (int w = 0; w < WORDS_PER_Q; ++w) {
        out_words[w_start + w] = local_w[w];
    }
}

// ============================================================================
// Exact Closing Bridge Evaluation (steps [BRIDGE_START .. 255])
// ============================================================================
template <int K_CODE, int LA>
__device__ __forceinline__ void eval_closing_bridge(
    uint32_t beam_state,
    float beam_cost,
    float cost_offset,
    uint32_t s0,
    const half* s_target,
    float& out_best_cost,
    int& out_best_fr
) {
    using Spec = RateSpec<K_CODE>;
    constexpr int BRIDGE_START = Spec::FIRST_FORCED - LA;
    constexpr int N_STEPS = 256 - BRIDGE_START;

    int free_cnt[20];
    int forced_cnt[20];
    float t_vals[20];
    int tot_free = 0;
    #pragma unroll
    for (int s = 0; s < N_STEPS; ++s) {
        int i = BRIDGE_START + s;
        int di = Spec::d_of(i);
        int rem = Spec::rem_after(i);
        int fo = min(di, max(0, Spec::TAIL_BITS - rem));
        forced_cnt[s] = fo;
        free_cnt[s] = di - fo;
        tot_free += (di - fo);
        t_vals[s] = MUL1_DP4A_BIAS - __half2float(s_target[i]);
    }

    int n_free = 1 << tot_free;
    float best_c = 1e30f;
    int best_fr = 0;
    if (beam_cost >= 1e20f) {
        out_best_cost = 1e30f;
        out_best_fr = 0;
        return;
    }

    float base_c = beam_cost + cost_offset;
    for (int fr = 0; fr < n_free; ++fr) {
        uint32_t st = beam_state;
        float c = base_c;
        int bp = tot_free;
        #pragma unroll
        for (int s = 0; s < N_STEPS; ++s) {
            int i = BRIDGE_START + s;
            int di = Spec::d_of(i);
            int rem = Spec::rem_after(i);
            int fc = free_cnt[s];
            int fo = forced_cnt[s];
            bp -= fc;
            uint32_t fr_v = (fc > 0) ? ((fr >> bp) & ((1 << fc) - 1)) : 0u;
            uint32_t fo_v = (fo > 0) ? ((s0 >> rem) & ((1u << fo) - 1u)) : 0u;
            uint32_t step_b = (fr_v << fo) | fo_v;
            st = ((st << di) | step_b) & 0xFFFFu;
            float diff = decode_mul1_diff_from_prod(st * MUL1_MULT, t_vals[s]);
            c = fmaf(diff, diff, c);
        }
        if (c < best_c) {
            best_c = c;
            best_fr = fr;
        }
    }
    out_best_cost = best_c;
    out_best_fr = best_fr;
}

// ============================================================================
// Scalar Conversions
// ============================================================================
template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f32<half>(half v) { return __half2float(v); }

template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <> __device__ __forceinline__ half from_f32<half>(float v) { return __float2half_rn(v); }

template <int K_CODE, int STRIDE, typename ScalarT>
__device__ __forceinline__ void write_words_to_out_q(
    const uint32_t* words, ScalarT* g_out_q, size_t dense_base, int N_dim, int lane
) {
    using Spec = RateSpec<K_CODE>;
    for (int i = lane; i < 256; i += STRIDE) {
        uint32_t st = Spec::unpack_state(words, i);
        float w_val = decode_mul1_exact_f16_as_f32(st);
        int rm = tc_perm_rowmajor(i);
        int r = rm >> 4, c = rm & 15;
        g_out_q[dense_base + (size_t)r * N_dim + c] = from_f32<ScalarT>(w_val);
    }
}

template <int MODE, int STRIDE, typename ScalarT>
__device__ __forceinline__ void zero_tile_residual(
    ScalarT* g_dense, int8_t* g_r_int8, uint8_t* g_r_int4, half* g_r_scale,
    size_t dense_base, int tile_idx, int N_dim, int lane
) {
    if constexpr (MODE == 1) {
        for (int i = lane; i < 256; i += STRIDE) {
            int rm = tc_perm_rowmajor(i);
            int r = rm >> 4, c = rm & 15;
            g_dense[dense_base + (size_t)r * N_dim + c] = from_f32<ScalarT>(0.0f);
        }
    } else if constexpr (MODE == 2) {
        if (lane == 0) g_r_scale[tile_idx] = __float2half_rn(1e-4f);
        for (int i = lane; i < 256; i += STRIDE) {
            g_r_int8[(size_t)tile_idx * 256 + i] = (int8_t)0;
        }
    } else if constexpr (MODE == 3) {
        if (lane == 0) g_r_scale[tile_idx] = __float2half_rn(1e-4f);
        for (int p = lane; p < 128; p += STRIDE) {
            g_r_int4[(size_t)tile_idx * 128 + p] = (uint8_t)0x88u;
        }
    }
}

// ============================================================================
// MAIN KERNEL 1: High-Occupancy 1-Warp-Per-Block Sub-Warp Beam-Viterbi (B in {8, 16, 32})
// Runs 32/B tiles per 32-thread block -> 7 to 11 blocks/SM on Blackwell sm_120!
// ============================================================================
template <int K_CODE, int B, int LA, int MODE, typename ScalarT>
__global__ __launch_bounds__(32)
void beam_viterbi_subwarp_kernel(
    uint16_t* __restrict__ g_trellis,
    ScalarT* __restrict__ g_dense,
    int8_t* __restrict__ g_r_int8,
    uint8_t* __restrict__ g_r_int4,
    half* __restrict__ g_r_scale,
    ScalarT* __restrict__ g_out_q,
    const uint8_t* __restrict__ g_dirty_mask,
    const int32_t* __restrict__ g_dirty_ids,
    int32_t* __restrict__ g_stats,
    float* __restrict__ g_tile_delta_sq,
    int total_tiles,
    int num_launch_tiles,
    int tk,
    int tn,
    bool seeded,
    bool monotonic,
    float tau_sq,
    float dither_std,
    float temperature,
    float overrelax_target_rms,
    float overrelax_max_lam,
    uint32_t rng_seed
) {
    static_assert(B == 8 || B == 16 || B == 32);
    using Spec = RateSpec<K_CODE>;
    constexpr int TILES_PER_BLOCK = 32 / B;
    constexpr int BRIDGE_START = Spec::FIRST_FORCED - LA;
    constexpr bool PACKED_1B = (B <= 16) || (B == 32 && (K_CODE <= 2 || K_CODE >= 5));
    constexpr int BR_SHIFT = (B <= 16) ? 4 : 3;

    const int lane_id = threadIdx.x;
    const int sub_id = lane_id / B;
    const int l = lane_id & (B - 1);
    const int launch_idx = blockIdx.x * TILES_PER_BLOCK + sub_id;

    // Compact per-tile SMEM (all 4-byte aligned, half target, 1B packed bp when possible!)
    constexpr size_t BP_PARENT_BYTES = (size_t)BRIDGE_START * B;
    constexpr size_t BP_BITS_BYTES = PACKED_1B ? 0 : (size_t)BRIDGE_START * (B / 2);
    constexpr size_t PER_TILE_RAW =
        256 * sizeof(half) +            // s_target (512 B)
        32 * sizeof(uint32_t) +         // s_words (128 B)
        256 +                           // s_out_bits (256 B)
        BP_PARENT_BYTES +
        BP_BITS_BYTES;
    constexpr size_t PER_TILE_BYTES = (PER_TILE_RAW + 15) & ~size_t(15);

    extern __shared__ uint8_t smem_raw[];
    uint8_t* tile_smem = smem_raw + (size_t)sub_id * PER_TILE_BYTES;

    half* s_target = reinterpret_cast<half*>(tile_smem);
    uint32_t* s_words = reinterpret_cast<uint32_t*>(tile_smem + 512);
    uint8_t* s_out_bits = tile_smem + 640;
    uint8_t* s_bp_parent = s_out_bits + 256;
    uint8_t* s_bp_bits = PACKED_1B ? nullptr : (s_bp_parent + BP_PARENT_BYTES);

    bool valid = (launch_idx < num_launch_tiles);
    int tile_idx = 0;
    bool skipped_by_mask = false;
    if (valid) {
        tile_idx = (g_dirty_ids != nullptr) ? g_dirty_ids[launch_idx] : launch_idx;
        if (tile_idx < 0 || tile_idx >= total_tiles) {
            valid = false;
        } else if (g_dirty_mask != nullptr && g_dirty_mask[tile_idx] == 0) {
            valid = false;
            skipped_by_mask = true;
        }
    }

    const int tiles_per_e = tk * tn;
    const int e_idx = (valid || skipped_by_mask) ? (tile_idx / tiles_per_e) : 0;
    const int rem_t = (valid || skipped_by_mask) ? (tile_idx - e_idx * tiles_per_e) : 0;
    const int ti = rem_t / tn;
    const int tj = rem_t - ti * tn;
    const int K_dim = tk * 16;
    const int N_dim = tn * 16;

    uint32_t* g_tile_u32 = reinterpret_cast<uint32_t*>(g_trellis + (size_t)tile_idx * Spec::U16_WORDS);
    const size_t dense_base = ((size_t)e_idx * K_dim + (size_t)ti * 16) * N_dim + (size_t)tj * 16;

    if (skipped_by_mask && g_out_q != nullptr) {
        write_words_to_out_q<K_CODE, B>(g_tile_u32, g_out_q, dense_base, N_dim, l);
    }
    if (__all_sync(0xFFFFFFFFu, !valid)) return;

    if (valid && (seeded || MODE >= 1)) {
        for (int w = l; w < Spec::U32_WORDS; w += B) {
            s_words[w] = g_tile_u32[w];
        }
    }
    __syncwarp();

    float local_seed_mse = 0.0f;
    float r_sc = (valid && (MODE == 2 || MODE == 3)) ? __half2float(g_r_scale[tile_idx]) : 0.0f;

    if (valid) {
        for (int i = l; i < 256; i += B) {
            float target_val = 0.0f;
            if constexpr (MODE == 0) {
                int rm = tc_perm_rowmajor(i);
                int r = rm >> 4, c = rm & 15;
                target_val = to_f32(g_dense[dense_base + (size_t)r * N_dim + c]);
                if (seeded) {
                    uint32_t st_old = Spec::unpack_state(s_words, i);
                    float w_old = decode_mul1_exact_f16_as_f32(st_old);
                    float diff = w_old - target_val;
                    local_seed_mse = fmaf(diff, diff, local_seed_mse);
                }
            } else {
                uint32_t st_old = Spec::unpack_state(s_words, i);
                float w_old = decode_mul1_exact_f16_as_f32(st_old);
                float r_old = 0.0f;
                if constexpr (MODE == 1) {
                    int rm = tc_perm_rowmajor(i);
                    int r = rm >> 4, c = rm & 15;
                    r_old = to_f32(g_dense[dense_base + (size_t)r * N_dim + c]);
                } else if constexpr (MODE == 2) {
                    r_old = (float)g_r_int8[(size_t)tile_idx * 256 + i] * r_sc;
                } else if constexpr (MODE == 3) {
                    uint8_t packed_byte = g_r_int4[(size_t)tile_idx * 128 + (i >> 1)];
                    int nibble = (i & 1) ? ((packed_byte >> 4) & 0xF) : (packed_byte & 0xF);
                    r_old = (float)(nibble - 8) * r_sc;
                }
                local_seed_mse = fmaf(r_old, r_old, local_seed_mse);
                target_val = w_old + r_old;
            }
            s_target[i] = __float2half_rn(target_val);
        }
    }
    __syncwarp();

    float seed_mse = local_seed_mse;
    #pragma unroll
    for (int off = B >> 1; off > 0; off >>= 1) {
        seed_mse += __shfl_xor_sync(0xFFFFFFFFu, seed_mse, off, B);
    }

    if (valid && tau_sq > 0.0f && (seeded || MODE >= 1)) {
        if (seed_mse <= tau_sq) {
            if (g_out_q != nullptr) {
                write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, l);
            }
            valid = false;
        }
    }

    // Over-Relaxed Sparse Unbiased Trellis Commit (ORSC) for MODE >= 1:
    // Breaks the 256D Voronoi dead zone cleanly with exact E[W_new - W_old] = R_old and lam-x speedup!
    bool orsc_zero_on_commit = false;
    float local_lam_mse = 0.0f;
    if constexpr (MODE >= 1) {
        if (valid && overrelax_target_rms > 0.0f) {
            float r_rms = sqrtf(seed_mse * (1.0f / 256.0f));
            float r_min = overrelax_target_rms / fmaxf(overrelax_max_lam, 1.0f);
            if (r_rms < r_min) {
                if (g_out_q != nullptr) {
                    write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, l);
                }
                valid = false;
            } else if (r_rms < overrelax_target_rms) {
                float p_sel = r_rms / overrelax_target_rms;
                float u_sel = rand_uniform01(rng_seed ^ 0x9E3779B9u, (uint32_t)tile_idx, 0u);
                if (u_sel >= p_sel) {
                    zero_tile_residual<MODE, B>(g_dense, g_r_int8, g_r_int4, g_r_scale, dense_base, tile_idx, N_dim, l);
                    if (l == 0 && g_tile_delta_sq != nullptr) g_tile_delta_sq[tile_idx] = 0.0f;
                    if (g_out_q != nullptr) {
                        write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, l);
                    }
                    valid = false;
                } else {
                    float lam = overrelax_target_rms / fmaxf(r_rms, 1e-8f);
                    orsc_zero_on_commit = true;
                    for (int i = l; i < 256; i += B) {
                        uint32_t st_old = Spec::unpack_state(s_words, i);
                        float w_old = decode_mul1_exact_f16_as_f32(st_old);
                        float r_old = __half2float(s_target[i]) - w_old;
                        float dr = fminf(fmaxf(lam * r_old, -3.0f), 3.0f);
                        local_lam_mse = fmaf(dr, dr, local_lam_mse);
                        s_target[i] = __float2half_rn(w_old + dr);
                    }
                }
            }
        }
        float lam_mse_red = local_lam_mse;
        #pragma unroll
        for (int off = B >> 1; off > 0; off >>= 1) {
            lam_mse_red += __shfl_xor_sync(0xFFFFFFFFu, lam_mse_red, off, B);
        }
        if (orsc_zero_on_commit) seed_mse = lam_mse_red;
    }
    __syncwarp();
    if (__all_sync(0xFFFFFFFFu, !valid)) return;

    if (valid && l == 0 && g_stats != nullptr) {
        atomicAdd(&g_stats[0], 1);
    }

    if (valid && dither_std > 0.0f) {
        for (int i = l; i < 256; i += B) {
            float v = __half2float(s_target[i]) + dither_std * rand_normal(rng_seed, (uint32_t)tile_idx, (uint32_t)i);
            s_target[i] = __float2half_rn(v);
        }
    }
    __syncwarp();

    // Determine tail-biting boundary state s0
    uint32_t s0 = 0u;
    if (seeded) {
        s0 = valid ? (s_words[Spec::U32_WORDS - 1] & Spec::TAIL_MASK) : 0u;
    } else {
        // 32-step centered boundary warmup [240..255, 0..15] -> trace back to 255!
        uint32_t w_st = 0u;
        float w_cost = (l == 0) ? 0.0f : 1e25f;
        float w_off = 0.0f;
        for (int t = 0; t < 32; ++t) {
            int idx = (240 + t) & 255;
            float tw = valid ? __half2float(s_target[idx]) : 0.0f;
            if constexpr (Spec::IS_HALF) {
                if ((idx & 1) == 0) {
                    subwarp_beam_step<B, Spec::KA, false, 0>(w_st, w_cost, w_off, tw, l, s_bp_parent + t * B, nullptr);
                } else {
                    subwarp_beam_step<B, Spec::KA + 1, false, 0>(w_st, w_cost, w_off, tw, l, s_bp_parent + t * B, nullptr);
                }
            } else {
                subwarp_beam_step<B, Spec::KA, false, 0>(w_st, w_cost, w_off, tw, l, s_bp_parent + t * B, nullptr);
            }
            if (t == 15) s_words[l] = w_st;
        }
        __syncwarp();
        if (l == 0 && valid) {
            uint32_t cur = 0u;
            for (int t = 31; t >= 16; --t) cur = s_bp_parent[t * B + cur];
            s0 = s_words[cur] & Spec::TAIL_MASK;
        }
        s0 = __shfl_sync(0xFFFFFFFFu, s0, 0, B);
    }

    // Main Forward Beam-Viterbi Pass: steps 0 .. BRIDGE_START - 1
    uint32_t beam_state = s0;
    float beam_cost = (l == 0) ? 0.0f : 1e25f;
    float cost_offset = 0.0f;

    for (int i = 0; i < BRIDGE_START; ++i) {
        float tw = valid ? __half2float(s_target[i]) : 0.0f;
        uint8_t* p_row = s_bp_parent + i * B;
        uint8_t* b_row = PACKED_1B ? nullptr : (s_bp_bits + i * (B / 2));
        if constexpr (Spec::IS_HALF) {
            if ((i & 1) == 0) {
                subwarp_beam_step<B, Spec::KA, PACKED_1B, BR_SHIFT>(beam_state, beam_cost, cost_offset, tw, l, p_row, b_row);
            } else {
                subwarp_beam_step<B, Spec::KA + 1, PACKED_1B, BR_SHIFT>(beam_state, beam_cost, cost_offset, tw, l, p_row, b_row);
            }
        } else {
            subwarp_beam_step<B, Spec::KA, PACKED_1B, BR_SHIFT>(beam_state, beam_cost, cost_offset, tw, l, p_row, b_row);
        }
    }

    // Exact Closing Bridge
    float my_bridge_cost = 1e30f;
    int my_bridge_fr = 0;
    if (valid) {
        eval_closing_bridge<K_CODE, LA>(beam_state, beam_cost, cost_offset, s0, s_target, my_bridge_cost, my_bridge_fr);
    }

    float my_sel_score = my_bridge_cost;
    if (valid && temperature > 0.0f && my_bridge_cost < 1e20f) {
        float u = rand_uniform01(rng_seed ^ 0x55AA33CCu, (uint32_t)tile_idx, (uint32_t)l);
        my_sel_score = my_bridge_cost + temperature * logf(-logf(u));
    }

    float best_score = my_sel_score;
    float best_true_cost = my_bridge_cost;
    int best_b = l;
    int best_fr = my_bridge_fr;
    #pragma unroll
    for (int off = B >> 1; off > 0; off >>= 1) {
        float o_score = __shfl_xor_sync(0xFFFFFFFFu, best_score, off, B);
        float o_cost  = __shfl_xor_sync(0xFFFFFFFFu, best_true_cost, off, B);
        int o_b       = __shfl_xor_sync(0xFFFFFFFFu, best_b, off, B);
        int o_fr      = __shfl_xor_sync(0xFFFFFFFFu, best_fr, off, B);
        if (o_score < best_score) {
            best_score = o_score;
            best_true_cost = o_cost;
            best_b = o_b;
            best_fr = o_fr;
        }
    }

    bool do_commit = valid;
    if (do_commit && monotonic && (seeded || MODE >= 1) && dither_std == 0.0f && temperature == 0.0f) {
        if (best_true_cost >= seed_mse) do_commit = false;
    }

    if (do_commit && l == 0) {
        if (g_stats != nullptr) atomicAdd(&g_stats[1], 1);
        constexpr int N_STEPS = 256 - BRIDGE_START;
        int tot_free = 0;
        #pragma unroll
        for (int s = 0; s < N_STEPS; ++s) {
            int i = BRIDGE_START + s;
            int di = Spec::d_of(i);
            int rem = Spec::rem_after(i);
            int fo = min(di, max(0, Spec::TAIL_BITS - rem));
            tot_free += (di - fo);
        }
        int bp = tot_free;
        #pragma unroll
        for (int s = 0; s < N_STEPS; ++s) {
            int i = BRIDGE_START + s;
            int di = Spec::d_of(i);
            int rem = Spec::rem_after(i);
            int fo = min(di, max(0, Spec::TAIL_BITS - rem));
            int fc = di - fo;
            bp -= fc;
            uint32_t fr_v = (fc > 0) ? (((uint32_t)best_fr >> bp) & ((1u << fc) - 1u)) : 0u;
            uint32_t fo_v = (fo > 0) ? ((s0 >> rem) & ((1u << fo) - 1u)) : 0u;
            s_out_bits[i] = (uint8_t)((fr_v << fo) | fo_v);
        }
        uint32_t cur = (uint32_t)best_b;
        for (int i = BRIDGE_START - 1; i >= 0; --i) {
            if constexpr (PACKED_1B) {
                uint8_t entry = s_bp_parent[i * B + cur];
                s_out_bits[i] = entry & ((1u << BR_SHIFT) - 1u);
                cur = entry >> BR_SHIFT;
            } else {
                uint8_t packed_br = s_bp_bits[i * (B / 2) + (cur >> 1)];
                s_out_bits[i] = (cur & 1u) ? (packed_br >> 4) : (packed_br & 0xFu);
                cur = s_bp_parent[i * B + cur];
            }
        }
    }
    __syncwarp();

    if (do_commit && l < 4) {
        pack_tile_bits_4threads<K_CODE>(s_out_bits, s_words, l);
    }
    __syncwarp();

    if (do_commit) {
        if (l == 0 && g_tile_delta_sq != nullptr) g_tile_delta_sq[tile_idx] = 0.0f;
        if constexpr (MODE >= 1) {
            if (orsc_zero_on_commit) {
                for (int w = l; w < Spec::U32_WORDS; w += B) {
                    g_tile_u32[w] = s_words[w];
                }
                zero_tile_residual<MODE, B>(g_dense, g_r_int8, g_r_int4, g_r_scale, dense_base, tile_idx, N_dim, l);
                if (g_out_q != nullptr) {
                    write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, l);
                }
            } else if constexpr (MODE == 1) {
                // Compute exact FP32 residual BEFORE overwriting g_tile_u32 (zero FP16 rounding loss!)
                for (int i = l; i < 256; i += B) {
                    uint32_t st_old = Spec::unpack_state(g_tile_u32, i);
                    float w_old = decode_mul1_exact_f16_as_f32(st_old);
                    uint32_t st_new = Spec::unpack_state(s_words, i);
                    float w_new = decode_mul1_exact_f16_as_f32(st_new);
                    int rm = tc_perm_rowmajor(i);
                    int r = rm >> 4, c = rm & 15;
                    size_t off = dense_base + (size_t)r * N_dim + c;
                    float r_old = to_f32(g_dense[off]);
                    float r_new = (w_old + r_old) - w_new;
                    g_dense[off] = from_f32<ScalarT>(r_new);
                    if (g_out_q != nullptr) {
                        g_out_q[off] = from_f32<ScalarT>(w_new);
                    }
                }
                __syncwarp();
                for (int w = l; w < Spec::U32_WORDS; w += B) {
                    g_tile_u32[w] = s_words[w];
                }
            } else {
                for (int w = l; w < Spec::U32_WORDS; w += B) {
                    g_tile_u32[w] = s_words[w];
                }
                float local_amax = 0.0f;
                for (int i = l; i < 256; i += B) {
                    uint32_t st = Spec::unpack_state(s_words, i);
                    float w_new = decode_mul1_exact_f16_as_f32(st);
                    float clean_target = __half2float(s_target[i]);
                    if (dither_std > 0.0f) {
                        clean_target -= dither_std * rand_normal(rng_seed, (uint32_t)tile_idx, (uint32_t)i);
                    }
                    float r_new = clean_target - w_new;
                    s_target[i] = __float2half_rn(r_new);
                    local_amax = fmaxf(local_amax, fabsf(r_new));
                    if (g_out_q != nullptr) {
                        int rm = tc_perm_rowmajor(i);
                        int r = rm >> 4, c = rm & 15;
                        g_out_q[dense_base + (size_t)r * N_dim + c] = from_f32<ScalarT>(w_new);
                    }
                }
                #pragma unroll
                for (int off = B >> 1; off > 0; off >>= 1) {
                    local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, off, B));
                }
                constexpr float QMAX = (MODE == 2) ? 127.0f : 7.0f;
                float new_scale = fmaxf(local_amax / QMAX, 1e-7f);
                float inv_scale = 1.0f / new_scale;
                if (l == 0) g_r_scale[tile_idx] = __float2half_rn(new_scale);
                __syncwarp();

                if constexpr (MODE == 2) {
                    for (int i = l; i < 256; i += B) {
                        int q = __float2int_rn(fminf(fmaxf(__half2float(s_target[i]) * inv_scale, -127.0f), 127.0f));
                        g_r_int8[(size_t)tile_idx * 256 + i] = (int8_t)q;
                    }
                } else {
                    for (int p = l; p < 128; p += B) {
                        int i0 = p * 2, i1 = p * 2 + 1;
                        float u0 = rand_uniform01(rng_seed ^ 0xCAFEBABEu, (uint32_t)tile_idx, (uint32_t)i0);
                        float u1 = rand_uniform01(rng_seed ^ 0xCAFEBABEu, (uint32_t)tile_idx, (uint32_t)i1);
                        float s0_q = fminf(fmaxf(__half2float(s_target[i0]) * inv_scale, -7.0f), 7.0f);
                        float s1_q = fminf(fmaxf(__half2float(s_target[i1]) * inv_scale, -7.0f), 7.0f);
                        int q0 = min(max((int)floorf(s0_q + u0), -7), 7) + 8;
                        int q1 = min(max((int)floorf(s1_q + u1), -7), 7) + 8;
                        g_r_int4[(size_t)tile_idx * 128 + p] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                    }
                }
            }
        } else {
            for (int w = l; w < Spec::U32_WORDS; w += B) {
                g_tile_u32[w] = s_words[w];
            }
            if (g_out_q != nullptr) {
                write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, l);
            }
        }
    } else if (valid && g_out_q != nullptr) {
        write_words_to_out_q<K_CODE, B>(g_tile_u32, g_out_q, dense_base, N_dim, l);
    }
}

// ============================================================================
// MAIN KERNEL 2: High-Occupancy Multi-Warp Block Beam-Viterbi (B in {64, 128})
// Sized strictly <= 49.5 KB SMEM at B=128 -> 2 BLOCKS/SM on Blackwell 101 KB!
// ============================================================================
template <int K_CODE, int B, int LA, int MODE, typename ScalarT>
__global__ __launch_bounds__(B, (B == 64) ? 3 : 2)
void beam_viterbi_block_kernel(
    uint16_t* __restrict__ g_trellis,
    ScalarT* __restrict__ g_dense,
    int8_t* __restrict__ g_r_int8,
    uint8_t* __restrict__ g_r_int4,
    half* __restrict__ g_r_scale,
    ScalarT* __restrict__ g_out_q,
    const uint8_t* __restrict__ g_dirty_mask,
    const int32_t* __restrict__ g_dirty_ids,
    int32_t* __restrict__ g_stats,
    float* __restrict__ g_tile_delta_sq,
    int total_tiles,
    int num_launch_tiles,
    int tk,
    int tn,
    bool seeded,
    bool monotonic,
    float tau_sq,
    float dither_std,
    float temperature,
    float overrelax_target_rms,
    float overrelax_max_lam,
    uint32_t rng_seed
) {
    static_assert(B == 64 || B == 128);
    using Spec = RateSpec<K_CODE>;
    constexpr int BRIDGE_START = Spec::FIRST_FORCED - LA;

    const int tid = threadIdx.x;
    const int launch_idx = blockIdx.x;
    if (launch_idx >= num_launch_tiles) return;

    const int tile_idx = (g_dirty_ids != nullptr) ? g_dirty_ids[launch_idx] : launch_idx;
    if (tile_idx < 0 || tile_idx >= total_tiles) return;

    const int tiles_per_e = tk * tn;
    const int e_idx = tile_idx / tiles_per_e;
    const int rem_t = tile_idx - e_idx * tiles_per_e;
    const int ti = rem_t / tn;
    const int tj = rem_t - ti * tn;
    const int K_dim = tk * 16;
    const int N_dim = tn * 16;

    uint32_t* g_tile_u32 = reinterpret_cast<uint32_t*>(g_trellis + (size_t)tile_idx * Spec::U16_WORDS);
    const size_t dense_base = ((size_t)e_idx * K_dim + (size_t)ti * 16) * N_dim + (size_t)tj * 16;

    if (g_dirty_mask != nullptr && g_dirty_mask[tile_idx] == 0) {
        if (g_out_q != nullptr) {
            write_words_to_out_q<K_CODE, B>(g_tile_u32, g_out_q, dense_base, N_dim, tid);
        }
        return;
    }

    // Ultra-compact SMEM: B=64 -> ~25 KB (4 blocks/SM!), B=128 -> ~49.4 KB (2 blocks/SM!)
    extern __shared__ uint8_t smem_raw[];
    half* s_target = reinterpret_cast<half*>(smem_raw);                         // 512 B
    uint32_t* s_sort_buf = reinterpret_cast<uint32_t*>(smem_raw + 512);         // B*4 B (256 or 512)
    uint16_t* s_states_buf = reinterpret_cast<uint16_t*>(s_sort_buf + B);       // B*2 B (128 or 256)
    uint32_t* s_words = reinterpret_cast<uint32_t*>(s_states_buf + B);          // 128 B
    uint32_t* s_scalars = s_words + 32;                                         // 8 B (aligned 4)
    float* s_red_score = reinterpret_cast<float*>(s_scalars + 2);               // 16 B
    float* s_red_cost = s_red_score + 4;                                        // 16 B
    int* s_red_b = reinterpret_cast<int*>(s_red_cost + 4);                      // 16 B
    int* s_red_fr = s_red_b + 4;                                                // 16 B
    uint8_t* s_out_bits = reinterpret_cast<uint8_t*>(s_red_fr + 4);             // 256 B
    uint8_t* s_bp_parent = s_out_bits + 256;                                    // BRIDGE_START * B
    uint8_t* s_bp_bits = s_bp_parent + (size_t)BRIDGE_START * B;                // BRIDGE_START * (B/2)

    if (seeded || MODE >= 1) {
        if (tid < Spec::U32_WORDS) s_words[tid] = g_tile_u32[tid];
    }
    __syncthreads();

    float local_seed_mse = 0.0f;
    float r_sc = (MODE == 2 || MODE == 3) ? __half2float(g_r_scale[tile_idx]) : 0.0f;

    for (int i = tid; i < 256; i += B) {
        float target_val = 0.0f;
        if constexpr (MODE == 0) {
            int rm = tc_perm_rowmajor(i);
            int r = rm >> 4, c = rm & 15;
            target_val = to_f32(g_dense[dense_base + (size_t)r * N_dim + c]);
            if (seeded) {
                uint32_t st_old = Spec::unpack_state(s_words, i);
                float w_old = decode_mul1_exact_f16_as_f32(st_old);
                float diff = w_old - target_val;
                local_seed_mse = fmaf(diff, diff, local_seed_mse);
            }
        } else {
            uint32_t st_old = Spec::unpack_state(s_words, i);
            float w_old = decode_mul1_exact_f16_as_f32(st_old);
            float r_old = 0.0f;
            if constexpr (MODE == 1) {
                int rm = tc_perm_rowmajor(i);
                int r = rm >> 4, c = rm & 15;
                r_old = to_f32(g_dense[dense_base + (size_t)r * N_dim + c]);
            } else if constexpr (MODE == 2) {
                r_old = (float)g_r_int8[(size_t)tile_idx * 256 + i] * r_sc;
            } else if constexpr (MODE == 3) {
                uint8_t packed_byte = g_r_int4[(size_t)tile_idx * 128 + (i >> 1)];
                int nibble = (i & 1) ? ((packed_byte >> 4) & 0xF) : (packed_byte & 0xF);
                r_old = (float)(nibble - 8) * r_sc;
            }
            local_seed_mse = fmaf(r_old, r_old, local_seed_mse);
            target_val = w_old + r_old;
        }
        s_target[i] = __float2half_rn(target_val);
    }

    constexpr int NWARPS = B / 32;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_seed_mse += __shfl_xor_sync(0xFFFFFFFFu, local_seed_mse, off, 32);
    }
    if ((tid & 31) == 0) s_red_cost[tid >> 5] = local_seed_mse;
    __syncthreads();
    float seed_mse = 0.0f;
    #pragma unroll
    for (int w = 0; w < NWARPS; ++w) seed_mse += s_red_cost[w];

    if (tau_sq > 0.0f && (seeded || MODE >= 1) && seed_mse <= tau_sq) {
        if (g_out_q != nullptr) {
            write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, tid);
        }
        return;
    }

    bool orsc_zero_on_commit = false;
    if constexpr (MODE >= 1) {
        if (overrelax_target_rms > 0.0f) {
            float r_rms = sqrtf(seed_mse * (1.0f / 256.0f));
            float r_min = overrelax_target_rms / fmaxf(overrelax_max_lam, 1.0f);
            if (r_rms < r_min) {
                if (g_out_q != nullptr) {
                    write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, tid);
                }
                return;
            } else if (r_rms < overrelax_target_rms) {
                float p_sel = r_rms / overrelax_target_rms;
                float u_sel = rand_uniform01(rng_seed ^ 0x9E3779B9u, (uint32_t)tile_idx, 0u);
                if (u_sel >= p_sel) {
                    zero_tile_residual<MODE, B>(g_dense, g_r_int8, g_r_int4, g_r_scale, dense_base, tile_idx, N_dim, tid);
                    if (tid == 0 && g_tile_delta_sq != nullptr) g_tile_delta_sq[tile_idx] = 0.0f;
                    if (g_out_q != nullptr) {
                        write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, tid);
                    }
                    return;
                }
                float lam = overrelax_target_rms / fmaxf(r_rms, 1e-8f);
                orsc_zero_on_commit = true;
                float local_lam_mse = 0.0f;
                for (int i = tid; i < 256; i += B) {
                    uint32_t st_old = Spec::unpack_state(s_words, i);
                    float w_old = decode_mul1_exact_f16_as_f32(st_old);
                    float r_old = __half2float(s_target[i]) - w_old;
                    float dr = fminf(fmaxf(lam * r_old, -3.0f), 3.0f);
                    local_lam_mse = fmaf(dr, dr, local_lam_mse);
                    s_target[i] = __float2half_rn(w_old + dr);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    local_lam_mse += __shfl_xor_sync(0xFFFFFFFFu, local_lam_mse, off, 32);
                }
                if ((tid & 31) == 0) s_red_cost[tid >> 5] = local_lam_mse;
                __syncthreads();
                seed_mse = 0.0f;
                #pragma unroll
                for (int w = 0; w < NWARPS; ++w) seed_mse += s_red_cost[w];
            }
        }
    }

    if (tid == 0 && g_stats != nullptr) atomicAdd(&g_stats[0], 1);

    if (dither_std > 0.0f) {
        for (int i = tid; i < 256; i += B) {
            float v = __half2float(s_target[i]) + dither_std * rand_normal(rng_seed, (uint32_t)tile_idx, (uint32_t)i);
            s_target[i] = __float2half_rn(v);
        }
        __syncthreads();
    }

    uint32_t s0 = 0u;
    if (seeded) {
        s0 = s_words[Spec::U32_WORDS - 1] & Spec::TAIL_MASK;
    } else {
        uint32_t w_st = 0u;
        float w_cost = (tid == 0) ? 0.0f : 1e25f;
        float w_off = 0.0f;
        uint16_t saved_st15 = 0;
        for (int t = 0; t < 32; ++t) {
            int idx = (240 + t) & 255;
            float tw = __half2float(s_target[idx]);
            if constexpr (Spec::IS_HALF) {
                if ((idx & 1) == 0) {
                    block_beam_step<B, Spec::KA>(w_st, w_cost, w_off, tw, tid, s_sort_buf, s_states_buf, s_scalars,
                        s_bp_parent + t * B, nullptr);
                } else {
                    block_beam_step<B, Spec::KA + 1>(w_st, w_cost, w_off, tw, tid, s_sort_buf, s_states_buf, s_scalars,
                        s_bp_parent + t * B, nullptr);
                }
            } else {
                block_beam_step<B, Spec::KA>(w_st, w_cost, w_off, tw, tid, s_sort_buf, s_states_buf, s_scalars,
                    s_bp_parent + t * B, nullptr);
            }
            if (t == 15) saved_st15 = (uint16_t)w_st;
        }
        s_states_buf[tid] = saved_st15;
        __syncthreads();
        if (tid == 0) {
            uint32_t cur = 0u;
            for (int t = 31; t >= 16; --t) cur = s_bp_parent[t * B + cur];
            s_red_b[0] = (int)(s_states_buf[cur] & Spec::TAIL_MASK);
        }
        __syncthreads();
        s0 = (uint32_t)s_red_b[0];
    }

    uint32_t beam_state = s0;
    float beam_cost = (tid == 0) ? 0.0f : 1e25f;
    float cost_offset = 0.0f;

    for (int i = 0; i < BRIDGE_START; ++i) {
        float tw = __half2float(s_target[i]);
        uint8_t* p_row = s_bp_parent + i * B;
        uint8_t* b_row = s_bp_bits + i * (B / 2);
        if constexpr (Spec::IS_HALF) {
            if ((i & 1) == 0) {
                block_beam_step<B, Spec::KA>(beam_state, beam_cost, cost_offset, tw, tid, s_sort_buf, s_states_buf, s_scalars, p_row, b_row);
            } else {
                block_beam_step<B, Spec::KA + 1>(beam_state, beam_cost, cost_offset, tw, tid, s_sort_buf, s_states_buf, s_scalars, p_row, b_row);
            }
        } else {
            block_beam_step<B, Spec::KA>(beam_state, beam_cost, cost_offset, tw, tid, s_sort_buf, s_states_buf, s_scalars, p_row, b_row);
        }
    }

    float my_bridge_cost = 1e30f;
    int my_bridge_fr = 0;
    eval_closing_bridge<K_CODE, LA>(beam_state, beam_cost, cost_offset, s0, s_target, my_bridge_cost, my_bridge_fr);

    float my_sel_score = my_bridge_cost;
    if (temperature > 0.0f && my_bridge_cost < 1e20f) {
        float u = rand_uniform01(rng_seed ^ 0x55AA33CCu, (uint32_t)tile_idx, (uint32_t)tid);
        my_sel_score = my_bridge_cost + temperature * logf(-logf(u));
    }

    float w_score = my_sel_score;
    float w_cost = my_bridge_cost;
    int w_b = tid;
    int w_fr = my_bridge_fr;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float os = __shfl_xor_sync(0xFFFFFFFFu, w_score, off, 32);
        float oc = __shfl_xor_sync(0xFFFFFFFFu, w_cost, off, 32);
        int ob   = __shfl_xor_sync(0xFFFFFFFFu, w_b, off, 32);
        int ofr  = __shfl_xor_sync(0xFFFFFFFFu, w_fr, off, 32);
        if (os < w_score) { w_score = os; w_cost = oc; w_b = ob; w_fr = ofr; }
    }
    if ((tid & 31) == 0) {
        int wid = tid >> 5;
        s_red_score[wid] = w_score;
        s_red_cost[wid] = w_cost;
        s_red_b[wid] = w_b;
        s_red_fr[wid] = w_fr;
    }
    __syncthreads();

    if (tid == 0) {
        float best_s = s_red_score[0];
        float best_c = s_red_cost[0];
        int best_b = s_red_b[0];
        int best_fr = s_red_fr[0];
        #pragma unroll
        for (int w = 1; w < NWARPS; ++w) {
            if (s_red_score[w] < best_s) {
                best_s = s_red_score[w];
                best_c = s_red_cost[w];
                best_b = s_red_b[w];
                best_fr = s_red_fr[w];
            }
        }
        bool commit = true;
        if (monotonic && (seeded || MODE >= 1) && dither_std == 0.0f && temperature == 0.0f) {
            if (best_c >= seed_mse) commit = false;
        }
        s_red_b[0] = commit ? 1 : 0;
        if (commit) {
            if (g_stats != nullptr) atomicAdd(&g_stats[1], 1);
            constexpr int N_STEPS = 256 - BRIDGE_START;
            int tot_free = 0;
            #pragma unroll
            for (int s = 0; s < N_STEPS; ++s) {
                int i = BRIDGE_START + s;
                int di = Spec::d_of(i);
                int rem = Spec::rem_after(i);
                int fo = min(di, max(0, Spec::TAIL_BITS - rem));
                tot_free += (di - fo);
            }
            int bp = tot_free;
            #pragma unroll
            for (int s = 0; s < N_STEPS; ++s) {
                int i = BRIDGE_START + s;
                int di = Spec::d_of(i);
                int rem = Spec::rem_after(i);
                int fo = min(di, max(0, Spec::TAIL_BITS - rem));
                int fc = di - fo;
                bp -= fc;
                uint32_t fr_v = (fc > 0) ? (((uint32_t)best_fr >> bp) & ((1u << fc) - 1u)) : 0u;
                uint32_t fo_v = (fo > 0) ? ((s0 >> rem) & ((1u << fo) - 1u)) : 0u;
                s_out_bits[i] = (uint8_t)((fr_v << fo) | fo_v);
            }
            uint32_t cur = (uint32_t)best_b;
            for (int i = BRIDGE_START - 1; i >= 0; --i) {
                uint8_t packed_br = s_bp_bits[i * (B / 2) + (cur >> 1)];
                s_out_bits[i] = (cur & 1u) ? (packed_br >> 4) : (packed_br & 0xFu);
                cur = s_bp_parent[i * B + cur];
            }
        }
    }
    __syncthreads();

    if (s_red_b[0] == 0) {
        if (g_out_q != nullptr) {
            write_words_to_out_q<K_CODE, B>(g_tile_u32, g_out_q, dense_base, N_dim, tid);
        }
        return;
    }

    if (tid == 0 && g_tile_delta_sq != nullptr) g_tile_delta_sq[tile_idx] = 0.0f;

    if (tid < 4) {
        pack_tile_bits_4threads<K_CODE>(s_out_bits, s_words, tid);
    }
    __syncthreads();

    if constexpr (MODE >= 1) {
        if (orsc_zero_on_commit) {
            if (tid < Spec::U32_WORDS) {
                g_tile_u32[tid] = s_words[tid];
            }
            zero_tile_residual<MODE, B>(g_dense, g_r_int8, g_r_int4, g_r_scale, dense_base, tile_idx, N_dim, tid);
            if (g_out_q != nullptr) {
                write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, tid);
            }
        } else if constexpr (MODE == 1) {
            for (int i = tid; i < 256; i += B) {
                uint32_t st_old = Spec::unpack_state(g_tile_u32, i);
                float w_old = decode_mul1_exact_f16_as_f32(st_old);
                uint32_t st_new = Spec::unpack_state(s_words, i);
                float w_new = decode_mul1_exact_f16_as_f32(st_new);
                int rm = tc_perm_rowmajor(i);
                int r = rm >> 4, c = rm & 15;
                size_t off = dense_base + (size_t)r * N_dim + c;
                float r_old = to_f32(g_dense[off]);
                float r_new = (w_old + r_old) - w_new;
                g_dense[off] = from_f32<ScalarT>(r_new);
                if (g_out_q != nullptr) {
                    g_out_q[off] = from_f32<ScalarT>(w_new);
                }
            }
            __syncthreads();
            if (tid < Spec::U32_WORDS) {
                g_tile_u32[tid] = s_words[tid];
            }
        } else {
            if (tid < Spec::U32_WORDS) {
                g_tile_u32[tid] = s_words[tid];
            }
            float local_amax = 0.0f;
            for (int i = tid; i < 256; i += B) {
                uint32_t st = Spec::unpack_state(s_words, i);
                float w_new = decode_mul1_exact_f16_as_f32(st);
                float clean_target = __half2float(s_target[i]);
                if (dither_std > 0.0f) {
                    clean_target -= dither_std * rand_normal(rng_seed, (uint32_t)tile_idx, (uint32_t)i);
                }
                float r_new = clean_target - w_new;
                s_target[i] = __float2half_rn(r_new);
                local_amax = fmaxf(local_amax, fabsf(r_new));
                if (g_out_q != nullptr) {
                    int rm = tc_perm_rowmajor(i);
                    int r = rm >> 4, c = rm & 15;
                    g_out_q[dense_base + (size_t)r * N_dim + c] = from_f32<ScalarT>(w_new);
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                local_amax = fmaxf(local_amax, __shfl_xor_sync(0xFFFFFFFFu, local_amax, off, 32));
            }
            if ((tid & 31) == 0) s_red_score[tid >> 5] = local_amax;
            __syncthreads();
            float amax = 0.0f;
            #pragma unroll
            for (int w = 0; w < NWARPS; ++w) amax = fmaxf(amax, s_red_score[w]);

            constexpr float QMAX = (MODE == 2) ? 127.0f : 7.0f;
            float new_scale = fmaxf(amax / QMAX, 1e-7f);
            float inv_scale = 1.0f / new_scale;
            if (tid == 0) g_r_scale[tile_idx] = __float2half_rn(new_scale);

            if constexpr (MODE == 2) {
                for (int i = tid; i < 256; i += B) {
                    int q = __float2int_rn(fminf(fmaxf(__half2float(s_target[i]) * inv_scale, -127.0f), 127.0f));
                    g_r_int8[(size_t)tile_idx * 256 + i] = (int8_t)q;
                }
            } else {
                for (int p = tid; p < 128; p += B) {
                    int i0 = p * 2, i1 = p * 2 + 1;
                    float u0 = rand_uniform01(rng_seed ^ 0xCAFEBABEu, (uint32_t)tile_idx, (uint32_t)i0);
                    float u1 = rand_uniform01(rng_seed ^ 0xCAFEBABEu, (uint32_t)tile_idx, (uint32_t)i1);
                    float s0_q = fminf(fmaxf(__half2float(s_target[i0]) * inv_scale, -7.0f), 7.0f);
                    float s1_q = fminf(fmaxf(__half2float(s_target[i1]) * inv_scale, -7.0f), 7.0f);
                    int q0 = min(max((int)floorf(s0_q + u0), -7), 7) + 8;
                    int q1 = min(max((int)floorf(s1_q + u1), -7), 7) + 8;
                    g_r_int4[(size_t)tile_idx * 128 + p] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
            }
        }
    } else {
        if (tid < Spec::U32_WORDS) {
            g_tile_u32[tid] = s_words[tid];
        }
        if (g_out_q != nullptr) {
            write_words_to_out_q<K_CODE, B>(s_words, g_out_q, dense_base, N_dim, tid);
        }
    }
}

// ============================================================================
// BASELINE KERNEL 3: Warp-Parallel Trellis-BCD (Local Window Coordinate Descent)
// ============================================================================
template <int K_CODE, typename ScalarT>
__global__ __launch_bounds__(128)
void trellis_bcd_kernel(
    uint16_t* __restrict__ g_trellis,
    const ScalarT* __restrict__ g_target,
    int total_tiles,
    int tk,
    int tn,
    int sweeps
) {
    using Spec = RateSpec<K_CODE>;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int tile_idx = blockIdx.x * 4 + warp_id;
    if (tile_idx >= total_tiles) return;

    __shared__ float s_target_all[4][256];
    __shared__ uint32_t s_words_all[4][32];
    __shared__ uint8_t s_bits_all[4][256];
    __shared__ uint16_t s_states_all[4][256];

    float* s_target = s_target_all[warp_id];
    uint32_t* s_words = s_words_all[warp_id];
    uint8_t* s_bits = s_bits_all[warp_id];
    uint16_t* s_states = s_states_all[warp_id];

    const int tiles_per_e = tk * tn;
    const int e_idx = tile_idx / tiles_per_e;
    const int rem_t = tile_idx - e_idx * tiles_per_e;
    const int ti = rem_t / tn;
    const int tj = rem_t - ti * tn;
    const int K_dim = tk * 16;
    const int N_dim = tn * 16;
    const size_t dense_base = ((size_t)e_idx * K_dim + (size_t)ti * 16) * N_dim + (size_t)tj * 16;
    uint32_t* g_tile_u32 = reinterpret_cast<uint32_t*>(g_trellis + (size_t)tile_idx * Spec::U16_WORDS);

    if (lane < Spec::U32_WORDS) s_words[lane] = g_tile_u32[lane];
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        int rm = tc_perm_rowmajor(i);
        int r = rm >> 4, c = rm & 15;
        s_target[i] = to_f32(g_target[dense_base + (size_t)r * N_dim + c]);
        uint32_t st = Spec::unpack_state(s_words, i);
        s_states[i] = (uint16_t)st;
        s_bits[i] = (uint8_t)(st & ((1u << Spec::d_of(i)) - 1u));
    }
    __syncwarp();

    for (int sw = 0; sw < sweeps; ++sw) {
        for (int i0 = 0; i0 < 256; i0 += 2) {
            int i1 = (i0 + 1) & 255;
            int d0 = Spec::d_of(i0);
            int d1 = Spec::d_of(i1);
            int tot_b = d0 + d1;
            int n_combos = 1 << tot_b;
            uint32_t prev_st = s_states[(i0 + 255) & 255];

            int tail_len = 0;
            int cum = 0;
            while (cum < 16) {
                cum += Spec::d_of((i0 + 2 + tail_len) & 255);
                tail_len++;
            }

            float best_err = 1e30f;
            int best_c = 0;
            for (int c = lane; c < n_combos; c += 32) {
                uint32_t b0 = (uint32_t)(c >> d1);
                uint32_t b1 = (uint32_t)(c & ((1 << d1) - 1));
                uint32_t st = ((prev_st << d0) | b0) & 0xFFFFu;
                float diff = decode_mul1_from_prod(st * MUL1_MULT) - s_target[i0];
                float err = diff * diff;
                st = ((st << d1) | b1) & 0xFFFFu;
                diff = decode_mul1_from_prod(st * MUL1_MULT) - s_target[i1];
                err = fmaf(diff, diff, err);
                for (int t = 0; t < tail_len; ++t) {
                    int idx = (i0 + 2 + t) & 255;
                    int dt = Spec::d_of(idx);
                    st = ((st << dt) | s_bits[idx]) & 0xFFFFu;
                    diff = decode_mul1_from_prod(st * MUL1_MULT) - s_target[idx];
                    err = fmaf(diff, diff, err);
                }
                if (err < best_err) { best_err = err; best_c = c; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float oe = __shfl_xor_sync(0xFFFFFFFFu, best_err, off, 32);
                int oc = __shfl_xor_sync(0xFFFFFFFFu, best_c, off, 32);
                if (oe < best_err) { best_err = oe; best_c = oc; }
            }
            if (lane == 0) {
                uint32_t b0 = (uint32_t)(best_c >> d1);
                uint32_t b1 = (uint32_t)(best_c & ((1 << d1) - 1));
                s_bits[i0] = (uint8_t)b0;
                s_bits[i1] = (uint8_t)b1;
                uint32_t st = ((prev_st << d0) | b0) & 0xFFFFu;
                s_states[i0] = (uint16_t)st;
                st = ((st << d1) | b1) & 0xFFFFu;
                s_states[i1] = (uint16_t)st;
                for (int t = 0; t < tail_len; ++t) {
                    int idx = (i0 + 2 + t) & 255;
                    int dt = Spec::d_of(idx);
                    st = ((st << dt) | s_bits[idx]) & 0xFFFFu;
                    s_states[idx] = (uint16_t)st;
                }
            }
            __syncwarp();
        }
    }

    if (lane < 4) pack_tile_bits_4threads<K_CODE>(s_bits, s_words, lane);
    __syncwarp();
    if (lane < Spec::U32_WORDS) g_tile_u32[lane] = s_words[lane];
}

// ============================================================================
// KERNEL 4: Fused Compressed-Residual Update + Dirty-Tile Mask Builder
// ============================================================================
template <int R_MODE, typename GradT>
__global__ __launch_bounds__(256)
void ef_update_residual_kernel(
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
    int total_tiles,
    int tk,
    int tn,
    int opt_mode,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float tau_sq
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
        float v_est = (vr * vc) / vm;
        delta = -lr * g * rsqrtf(v_est + eps);
    } else if (opt_mode == 4) {
        float m_sc = __half2float(g_m_scale[tile_idx]);
        float m_old = (float)g_m_int8[(size_t)tile_idx * 256 + i] * m_sc;
        m_new = beta1 * m_old + (1.0f - beta1) * g;
        write_m = true;
        if (g_v_row != nullptr && g_v_col != nullptr && g_v_mean != nullptr) {
            float vr = g_v_row[(size_t)e_idx * K_dim + row];
            float vc = g_v_col[(size_t)e_idx * N_dim + col];
            float vm = fmaxf(g_v_mean[e_idx], 1e-30f);
            float v_est = (vr * vc) / vm;
            delta = -lr * m_new * rsqrtf(v_est + eps);
        } else {
            delta = -lr * m_new;
        }
    }

    float r_new = r_old + delta;

    __shared__ float s_mse[8];
    __shared__ float s_ramax[8];
    __shared__ float s_mamax[8];
    __shared__ float s_r_tmp[256];

    float sq = r_new * r_new;
    float ra = fabsf(r_new);
    float ma = write_m ? fabsf(m_new) : 0.0f;

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off, 32);
        ra = fmaxf(ra, __shfl_xor_sync(0xFFFFFFFFu, ra, off, 32));
        ma = fmaxf(ma, __shfl_xor_sync(0xFFFFFFFFu, ma, off, 32));
    }
    if ((i & 31) == 0) {
        s_mse[i >> 5] = sq;
        s_ramax[i >> 5] = ra;
        s_mamax[i >> 5] = ma;
    }
    if constexpr (R_MODE == 3) s_r_tmp[i] = r_new;
    __syncthreads();

    float tot_mse = 0.0f, tile_ramax = 0.0f, tile_mamax = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_mse += s_mse[w];
        tile_ramax = fmaxf(tile_ramax, s_ramax[w]);
        tile_mamax = fmaxf(tile_mamax, s_mamax[w]);
    }

    if constexpr (R_MODE == 1) {
        g_r_dense[dense_off] = from_f32<GradT>(r_new);
    } else if constexpr (R_MODE == 2) {
        float new_sc = fmaxf(tile_ramax / 127.0f, 1e-7f);
        if (i == 0) g_r_scale[tile_idx] = __float2half_rn(new_sc);
        int q = __float2int_rn(fminf(fmaxf(r_new / new_sc, -127.0f), 127.0f));
        g_r_int8[(size_t)tile_idx * 256 + i] = (int8_t)q;
    } else if constexpr (R_MODE == 3) {
        float new_sc = fmaxf(tile_ramax / 7.0f, 1e-7f);
        if (i == 0) g_r_scale[tile_idx] = __float2half_rn(new_sc);
        if (i < 128) {
            float inv_sc = 1.0f / new_sc;
            int q0 = __float2int_rn(fminf(fmaxf(s_r_tmp[2 * i] * inv_sc, -7.0f), 7.0f)) + 8;
            int q1 = __float2int_rn(fminf(fmaxf(s_r_tmp[2 * i + 1] * inv_sc, -7.0f), 7.0f)) + 8;
            g_r_int4[(size_t)tile_idx * 128 + i] = (uint8_t)((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }

    if (write_m) {
        float m_sc = fmaxf(tile_mamax / 127.0f, 1e-7f);
        if (i == 0) g_m_scale[tile_idx] = __float2half_rn(m_sc);
        int qm = __float2int_rn(fminf(fmaxf(m_new / m_sc, -127.0f), 127.0f));
        g_m_int8[(size_t)tile_idx * 256 + i] = (int8_t)qm;
    }

    if (i == 0) {
        if (g_tile_mse != nullptr) g_tile_mse[tile_idx] = tot_mse;
        if (g_dirty_mask != nullptr) g_dirty_mask[tile_idx] = (tot_mse > tau_sq) ? 1u : 0u;
    }
}

} // namespace trellis_train
