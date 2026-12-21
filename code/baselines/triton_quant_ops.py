"""High-performance Blackwell (sm_120) native Triton quantization & grouped Tensor Core GEMM kernels.

Provides honest, strong, zero-CPU-sync sm_120 baselines for:
  - MXFP4 (OCP E2M1, block-32, UE8M0 scales) quantization (RTN + Stochastic Rounding) & grouped `tl.dot_scaled`
  - NVFP4 (NVIDIA E2M1, block-16, E4M3FN scales + global FP32 scale) quantization (RTN + SR) & grouped `tl.dot_scaled`
  - FP8 E4M3 (rowwise & 128x128 blockwise) quantization, grouped `tl.dot` forward/dgrad, and grouped block-scaled `wgrad`
  - INT8 (rowwise & 128x128 blockwise) quantization, grouped `tl.dot` forward/dgrad, and grouped block-scaled `wgrad`
  - Fused MXFP4/NVFP4 -> transposed FP8 E4M3 dequantization (for zero-extra-VRAM QLoRA FP8 backward)
  - Fused master-weight-free Stochastic Rounding (SR) update kernels for MXFP4 & NVFP4
"""
from __future__ import annotations

import math
import torch
import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Zero-CPU-sync grouped tile planner (offsets [E] int32 -> tile descriptors)
# ---------------------------------------------------------------------------

@triton.jit
def _compute_tile_offsets_kernel(
    offsets_ptr,
    tile_starts_ptr,
    E: tl.constexpr,
    E_PAD: tl.constexpr,
    BM: tl.constexpr,
):
    idx = tl.arange(0, E_PAD)
    valid = idx < E
    ends = tl.load(offsets_ptr + idx, mask=valid, other=0)
    prev_idx = tl.maximum(idx - 1, 0)
    starts = tl.where(idx == 0, 0, tl.load(offsets_ptr + prev_idx, mask=valid, other=0))
    counts = tl.where(valid, ends - starts, 0)
    n_tiles = (counts + BM - 1) // BM
    tile_ends = tl.cumsum(n_tiles, axis=0)
    tile_starts = tile_ends - n_tiles
    tl.store(tile_starts_ptr + idx, tile_starts, mask=valid)
    # Store total tile count at slot E
    if tl.program_id(0) == 0:
        total = tl.sum(n_tiles, axis=0)
        tl.store(tile_starts_ptr + E, total)


@triton.jit
def _fill_tile_table_kernel(
    offsets_ptr,
    tile_starts_ptr,
    tile_eid_ptr,
    tile_row0_ptr,
    tile_rows_ptr,
    E: tl.constexpr,
    BM: tl.constexpr,
    MAX_TILES: tl.constexpr,
):
    """One program per expert fills its tile slots; last program zeroes tail."""
    pid = tl.program_id(0)
    if pid < E:
        e_end = tl.load(offsets_ptr + pid)
        e_start = 0 if pid == 0 else tl.load(offsets_ptr + pid - 1)
        cnt = e_end - e_start
        nt = (cnt + BM - 1) // BM
        t0 = tl.load(tile_starts_ptr + pid)
        for j in range(0, nt):
            r_off = j * BM
            rem = cnt - r_off
            rows = tl.minimum(rem, BM)
            tl.store(tile_eid_ptr + t0 + j, pid)
            tl.store(tile_row0_ptr + t0 + j, e_start + r_off)
            tl.store(tile_rows_ptr + t0 + j, rows)
    else:
        total = tl.load(tile_starts_ptr + E)
        tid = tl.arange(0, 256)
        for base in range(total, MAX_TILES, 256):
            pos = base + tid
            m = pos < MAX_TILES
            tl.store(tile_rows_ptr + pos, 0, mask=m)
            tl.store(tile_eid_ptr + pos, 0, mask=m)
            tl.store(tile_row0_ptr + pos, 0, mask=m)


def build_gpu_tile_plan(offsets: torch.Tensor, T_cat: int, BM: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build device-side tile plan from offsets [E] int32 with ZERO CPU-GPU sync."""
    E = offsets.shape[0]
    dev = offsets.device
    E_PAD = 1 << (max(E, 1) - 1).bit_length()
    E_PAD = max(E_PAD, 32)
    # Upper bound on number of BM-tiles across E experts totaling T_cat rows:
    max_tiles = min(T_cat, (T_cat + E * (BM - 1)) // BM)
    max_tiles = max(max_tiles, 1)

    tile_starts = torch.empty((E + 1,), dtype=torch.int32, device=dev)
    tile_eid = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    tile_row0 = torch.empty((max_tiles,), dtype=torch.int32, device=dev)
    tile_rows = torch.empty((max_tiles,), dtype=torch.int32, device=dev)

    _compute_tile_offsets_kernel[(1,)](offsets, tile_starts, E=E, E_PAD=E_PAD, BM=BM, num_warps=2)
    _fill_tile_table_kernel[(E + 1,)](
        offsets, tile_starts, tile_eid, tile_row0, tile_rows,
        E=E, BM=BM, MAX_TILES=max_tiles, num_warps=2,
    )
    return tile_eid, tile_row0, tile_rows, max_tiles


# ---------------------------------------------------------------------------
# Fast E2M1 quantization helper (RTN and Stochastic Rounding) in Triton
# ---------------------------------------------------------------------------

@triton.jit
def _f32_to_e2m1_nib(val, stochastic: tl.constexpr, rng_u):
    """Quantize float32 `val` in ~[-6, 6] to 4-bit E2M1 nibble (uint8 in 0..15).

    Codebook magnitudes: {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}
    Bit encoding: (sign << 3) | mag_idx (matches OCP MXFP4 / NVFP4 / tl.dot_scaled!).
    """
    sign = tl.where(val < 0.0, 8, 0)
    a = tl.abs(val)
    a = tl.minimum(a, 6.0)

    if stochastic:
        # Exact unbiased stochastic rounding between adjacent E2M1 grid levels!
        # Intervals: [0,0.5], [0.5,1.0], [1.0,1.5], [1.5,2.0], [2.0,3.0], [3.0,4.0], [4.0,6.0]
        lo_idx = tl.where(
            a < 0.5, 0,
            tl.where(
                a < 1.0, 1,
                tl.where(
                    a < 1.5, 2,
                    tl.where(
                        a < 2.0, 3,
                        tl.where(
                            a < 3.0, 4,
                            tl.where(a < 4.0, 5, 6),
                        ),
                    ),
                ),
            ),
        )
        lo_val = tl.where(
            lo_idx == 0, 0.0,
            tl.where(
                lo_idx == 1, 0.5,
                tl.where(
                    lo_idx == 2, 1.0,
                    tl.where(
                        lo_idx == 3, 1.5,
                        tl.where(
                            lo_idx == 4, 2.0,
                            tl.where(lo_idx == 5, 3.0, 4.0),
                        ),
                    ),
                ),
            ),
        )
        step = tl.where(lo_idx < 4, 0.5, tl.where(lo_idx < 6, 1.0, 2.0))
        prob_up = (a - lo_val) / step
        mag = tl.where(rng_u < prob_up, tl.minimum(lo_idx + 1, 7), lo_idx)
    else:
        # Round-to-nearest-even midpoints: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0
        mag = tl.where(
            a < 0.25, 0,
            tl.where(
                a <= 0.75, 1,
                tl.where(
                    a < 1.25, 2,
                    tl.where(
                        a <= 1.75, 3,
                        tl.where(
                            a < 2.5, 4,
                            tl.where(
                                a <= 3.5, 5,
                                tl.where(a < 5.0, 6, 7),
                            ),
                        ),
                    ),
                ),
            ),
        )
    return (sign | mag).to(tl.uint8)


@triton.jit
def _e2m1_nib_to_f32(nib):
    """Exact E2M1 nibble (0..15) -> float32."""
    mag = nib & 7
    v = tl.where(
        mag == 0, 0.0,
        tl.where(
            mag == 1, 0.5,
            tl.where(
                mag == 2, 1.0,
                tl.where(
                    mag == 3, 1.5,
                    tl.where(
                        mag == 4, 2.0,
                        tl.where(
                            mag == 5, 3.0,
                            tl.where(mag == 6, 4.0, 6.0),
                        ),
                    ),
                ),
            ),
        ),
    )
    return tl.where((nib & 8) != 0, -v, v)


# ---------------------------------------------------------------------------
# 1. MXFP4 Quantize / Dequantize / SR-Update / Grouped GEMM
# ---------------------------------------------------------------------------

@triton.jit
def _quant_mxfp4_kernel(
    x_ptr, out_ptr, scale_ptr,
    N_ROWS, K: tl.constexpr,
    STOCHASTIC: tl.constexpr,
    SEED,
    BLOCKS_PER_PROG: tl.constexpr,
):
    """Quantize [N_ROWS, K] -> packed [N_ROWS, K//2] uint8 (low nibble first) + scales [N_ROWS, K//32] uint8 E8M0."""
    pid = tl.program_id(0)
    n_k_blks: tl.constexpr = K // 32
    total_blks = N_ROWS * n_k_blks

    blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
    blk_mask = blk_ids < total_blks

    # Load 16 even + 16 odd elements per 32-element block
    pair = tl.arange(0, 16)
    base_elem = blk_ids[:, None].to(tl.int64) * 32
    v_even = tl.load(x_ptr + base_elem + pair[None, :] * 2, mask=blk_mask[:, None], other=0.0).to(tl.float32)
    v_odd = tl.load(x_ptr + base_elem + pair[None, :] * 2 + 1, mask=blk_mask[:, None], other=0.0).to(tl.float32)

    amax_e = tl.max(tl.abs(v_even), axis=1)
    amax_o = tl.max(tl.abs(v_odd), axis=1)
    amax = tl.maximum(tl.maximum(amax_e, amax_o), 1e-20)

    # OCP MXFP4 scale: smallest power-of-2 >= amax / 6.0 -> e = ceil(log2(amax / 6.0))
    # Clamp exponent to [-127, 127] (E8M0 byte in [0, 254], avoiding 0xFF NaN)
    e = tl.ceil(tl.log2(amax / 6.0))
    e = tl.minimum(tl.maximum(e, -127.0), 127.0)
    inv_scale = tl.exp2(-e)
    e8m0 = (e.to(tl.int32) + 127).to(tl.uint8)

    s_even = v_even * inv_scale[:, None]
    s_odd = v_odd * inv_scale[:, None]

    if STOCHASTIC:
        u_even = tl.rand(SEED, (base_elem + pair[None, :] * 2).to(tl.int32))
        u_odd = tl.rand(SEED, (base_elem + pair[None, :] * 2 + 1).to(tl.int32))
    else:
        u_even = 0.0
        u_odd = 0.0

    nib_lo = _f32_to_e2m1_nib(s_even, STOCHASTIC, u_even)
    nib_hi = _f32_to_e2m1_nib(s_odd, STOCHASTIC, u_odd)
    packed = (nib_hi << 4) | nib_lo

    base_byte = blk_ids[:, None].to(tl.int64) * 16
    tl.store(out_ptr + base_byte + pair[None, :], packed, mask=blk_mask[:, None])
    tl.store(scale_ptr + blk_ids.to(tl.int64), e8m0, mask=blk_mask)


def quantize_mxfp4_triton(
    x: torch.Tensor,
    stochastic: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K] tensor to OCP MXFP4: (packed [..., K//2] uint8, scales [..., K//32] uint8)."""
    *lead, K = x.shape
    assert K % 32 == 0, f"K={K} must be divisible by 32"
    x_2d = x.contiguous().reshape(-1, K)
    n_rows = x_2d.shape[0]
    packed = torch.empty((n_rows, K // 2), dtype=torch.uint8, device=x.device)
    scales = torch.empty((n_rows, K // 32), dtype=torch.uint8, device=x.device)
    total_blks = n_rows * (K // 32)
    bpp = 16
    grid = (triton.cdiv(total_blks, bpp),)
    safe_seed = (abs(int(seed)) * 2 + 3)
    _quant_mxfp4_kernel[grid](
        x_2d, packed, scales,
        n_rows, K=K, STOCHASTIC=stochastic, SEED=safe_seed, BLOCKS_PER_PROG=bpp,
        num_warps=4,
    )
    return packed.view(*lead, K // 2), scales.view(*lead, K // 32)


@triton.jit
def _dequant_mxfp4_kernel(
    p_ptr, s_ptr, out_ptr,
    N_ROWS, K: tl.constexpr,
    BLOCKS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    n_k_blks: tl.constexpr = K // 32
    total_blks = N_ROWS * n_k_blks
    blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
    blk_mask = blk_ids < total_blks

    pair = tl.arange(0, 16)
    base_byte = blk_ids[:, None].to(tl.int64) * 16
    b = tl.load(p_ptr + base_byte + pair[None, :], mask=blk_mask[:, None], other=0).to(tl.int32)
    e8 = tl.load(s_ptr + blk_ids.to(tl.int64), mask=blk_mask, other=127).to(tl.int32)
    scale = tl.exp2((e8 - 127).to(tl.float32))

    v_lo = _e2m1_nib_to_f32(b & 0xF) * scale[:, None]
    v_hi = _e2m1_nib_to_f32((b >> 4) & 0xF) * scale[:, None]

    base_elem = blk_ids[:, None].to(tl.int64) * 32
    tl.store(out_ptr + base_elem + pair[None, :] * 2, v_lo, mask=blk_mask[:, None])
    tl.store(out_ptr + base_elem + pair[None, :] * 2 + 1, v_hi, mask=blk_mask[:, None])


def dequantize_mxfp4_triton(
    packed: torch.Tensor,
    scales: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    *lead, half_k = packed.shape
    K = half_k * 2
    p_2d = packed.contiguous().reshape(-1, half_k)
    s_2d = scales.contiguous().reshape(-1, K // 32)
    n_rows = p_2d.shape[0]
    out = torch.empty((n_rows, K), dtype=out_dtype, device=packed.device)
    total_blks = n_rows * (K // 32)
    bpp = 16
    _dequant_mxfp4_kernel[(triton.cdiv(total_blks, bpp),)](
        p_2d, s_2d, out, n_rows, K=K, BLOCKS_PER_PROG=bpp, num_warps=4,
    )
    return out.view(*lead, K)


@triton.jit
def _sr_update_mxfp4_kernel(
    p_ptr, s_ptr, g_ptr,
    lr, wd,
    N_ROWS, K: tl.constexpr,
    SEED,
    BLOCKS_PER_PROG: tl.constexpr,
):
    """Fused master-weight-free MXFP4 SR-SGD update: w <- SR_MXFP4(w * (1 - lr*wd) - lr * grad)."""
    pid = tl.program_id(0)
    n_k_blks: tl.constexpr = K // 32
    total_blks = N_ROWS * n_k_blks
    blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
    blk_mask = blk_ids < total_blks

    pair = tl.arange(0, 16)
    base_byte = blk_ids[:, None].to(tl.int64) * 16
    b = tl.load(p_ptr + base_byte + pair[None, :], mask=blk_mask[:, None], other=0).to(tl.int32)
    e8 = tl.load(s_ptr + blk_ids.to(tl.int64), mask=blk_mask, other=127).to(tl.int32)
    scale = tl.exp2((e8 - 127).to(tl.float32))

    base_elem = blk_ids[:, None].to(tl.int64) * 32
    g_lo = tl.load(g_ptr + base_elem + pair[None, :] * 2, mask=blk_mask[:, None], other=0.0).to(tl.float32)
    g_hi = tl.load(g_ptr + base_elem + pair[None, :] * 2 + 1, mask=blk_mask[:, None], other=0.0).to(tl.float32)

    decay = 1.0 - lr * wd
    v_even = _e2m1_nib_to_f32(b & 0xF) * scale[:, None] * decay - lr * g_lo
    v_odd = _e2m1_nib_to_f32((b >> 4) & 0xF) * scale[:, None] * decay - lr * g_hi

    amax = tl.maximum(tl.maximum(tl.max(tl.abs(v_even), axis=1), tl.max(tl.abs(v_odd), axis=1)), 1e-20)
    e_new = tl.minimum(tl.maximum(tl.ceil(tl.log2(amax / 6.0)), -127.0), 127.0)
    inv_scale = tl.exp2(-e_new)
    e8_new = (e_new.to(tl.int32) + 127).to(tl.uint8)

    u_even = tl.rand(SEED, (base_elem + pair[None, :] * 2).to(tl.int32))
    u_odd = tl.rand(SEED, (base_elem + pair[None, :] * 2 + 1).to(tl.int32))
    nib_lo = _f32_to_e2m1_nib(v_even * inv_scale[:, None], True, u_even)
    nib_hi = _f32_to_e2m1_nib(v_odd * inv_scale[:, None], True, u_odd)
    tl.store(p_ptr + base_byte + pair[None, :], (nib_hi << 4) | nib_lo, mask=blk_mask[:, None])
    tl.store(s_ptr + blk_ids.to(tl.int64), e8_new, mask=blk_mask)


def sr_update_mxfp4_inplace(
    packed: torch.Tensor, scales: torch.Tensor, grad: torch.Tensor,
    lr: float, wd: float = 0.0, seed: int = 0,
):
    *lead, half_k = packed.shape
    K = half_k * 2
    p_2d = packed.reshape(-1, half_k)
    s_2d = scales.reshape(-1, K // 32)
    g_2d = grad.contiguous().reshape(-1, K)
    n_rows = p_2d.shape[0]
    total_blks = n_rows * (K // 32)
    bpp = 16
    safe_seed = (abs(int(seed)) * 2 + 3)
    _sr_update_mxfp4_kernel[(triton.cdiv(total_blks, bpp),)](
        p_2d, s_2d, g_2d, float(lr), float(wd),
        n_rows, K=K, SEED=safe_seed, BLOCKS_PER_PROG=bpp, num_warps=4,
    )


@triton.jit
def _grouped_mxfp4_gemm_kernel(
    a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr,
    tile_eid_ptr, tile_row0_ptr, tile_rows_ptr,
    N, K: tl.constexpr,
    stride_be, stride_bn, stride_se, stride_sn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Single-launch Blackwell native MXFP4 grouped GEMM via `tl.dot_scaled`."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = tl.load(tile_rows_ptr + pid_m)
    if rows <= 0:
        return
    row0 = tl.load(tile_row0_ptr + pid_m).to(tl.int64)
    eid = tl.load(tile_eid_ptr + pid_m).to(tl.int64)

    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < rows
    n_mask = rn < N

    rk_b = tl.arange(0, BK // 2)
    rk_s = tl.arange(0, BK // 32)

    a_base = a_ptr + (row0 + rm[:, None]) * (K // 2)
    as_base = as_ptr + (row0 + rm[:, None]) * (K // 32)
    b_base = b_ptr + eid * stride_be + rn[None, :].to(tl.int64) * stride_bn
    bs_base = bs_ptr + eid * stride_se + rn[:, None].to(tl.int64) * stride_sn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kb = k0 // 2 + rk_b
        ks = k0 // 32 + rk_s
        km_b = kb < (K // 2)
        km_s = ks < (K // 32)
        a = tl.load(a_base + kb[None, :], mask=m_mask[:, None] & km_b[None, :], other=0)
        a_s = tl.load(as_base + ks[None, :], mask=m_mask[:, None] & km_s[None, :], other=127)
        b = tl.load(b_base + kb[:, None], mask=n_mask[None, :] & km_b[:, None], other=0)
        b_s = tl.load(bs_base + ks[None, :], mask=n_mask[:, None] & km_s[None, :], other=127)
        acc = tl.dot_scaled(a, a_s, "e2m1", b, b_s, "e2m1", acc=acc)

    c_ptrs = c_ptr + (row0 + rm[:, None]) * N + rn[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


def grouped_mxfp4_gemm(
    a_q: torch.Tensor,     # [T_cat, K//2] uint8
    a_s: torch.Tensor,     # [T_cat, K//32] uint8 (E8M0)
    b_q: torch.Tensor,     # [E, N, K//2] uint8
    b_s: torch.Tensor,     # [E, N, K//32] uint8 (E8M0)
    offsets: torch.Tensor, # [E] int32
    out_dtype: torch.dtype = torch.bfloat16,
    tile_plan=None,
) -> torch.Tensor:
    T_cat, half_k = a_q.shape
    E, N, _ = b_q.shape
    K = half_k * 2
    mean_me = T_cat / max(E, 1)
    BM = 128 if mean_me >= 96 else 64
    BN = 128
    BK = 128
    if tile_plan is None:
        tile_eid, tile_row0, tile_rows, max_tiles = build_gpu_tile_plan(offsets, T_cat, BM)
    else:
        tile_eid, tile_row0, tile_rows, max_tiles, BM = tile_plan

    out = torch.empty((T_cat, N), dtype=out_dtype, device=a_q.device)
    grid = (max_tiles, triton.cdiv(N, BN))
    _grouped_mxfp4_gemm_kernel[grid](
        a_q, a_s, b_q, b_s, out,
        tile_eid, tile_row0, tile_rows,
        N, K=K,
        stride_be=b_q.stride(0), stride_bn=b_q.stride(1),
        stride_se=b_s.stride(0), stride_sn=b_s.stride(1),
        BM=BM, BN=BN, BK=BK,
        num_warps=4, num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# 2. NVFP4 Quantize / Dequantize / SR-Update / Grouped GEMM
# ---------------------------------------------------------------------------

@triton.jit
def _quant_nvfp4_kernel(
    x_ptr, out_ptr, bscale_ptr, tscale_ptr,
    N_ROWS, K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    STOCHASTIC: tl.constexpr,
    SEED,
    BLOCKS_PER_PROG: tl.constexpr,
):
    """Quantize [N_ROWS, K] -> NVFP4: packed [N_ROWS, K//2] u8, block_scales [N_ROWS, K//16] fp8_e4m3fn.

    `tscale_ptr` holds per-group FP32 global scale(s):
      - for activations: 1 scalar (ROWS_PER_GROUP == N_ROWS)
      - for expert weights [E, N, K]: E scalars (ROWS_PER_GROUP == N)
    """
    pid = tl.program_id(0)
    n_k_blks: tl.constexpr = K // 16
    total_blks = N_ROWS * n_k_blks

    blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
    blk_mask = blk_ids < total_blks

    row_ids = blk_ids // n_k_blks
    grp_ids = row_ids // ROWS_PER_GROUP
    t_scale = tl.load(tscale_ptr + grp_ids, mask=blk_mask, other=1.0).to(tl.float32)

    pair = tl.arange(0, 8)
    base_elem = blk_ids[:, None].to(tl.int64) * 16
    v_even = tl.load(x_ptr + base_elem + pair[None, :] * 2, mask=blk_mask[:, None], other=0.0).to(tl.float32)
    v_odd = tl.load(x_ptr + base_elem + pair[None, :] * 2 + 1, mask=blk_mask[:, None], other=0.0).to(tl.float32)

    amax = tl.maximum(tl.maximum(tl.max(tl.abs(v_even), axis=1), tl.max(tl.abs(v_odd), axis=1)), 1e-20)
    # Block scale in FP8 E4M3FN: representable in [0, 448], exact NVFP4 formula
    raw_bs = (amax / (6.0 * t_scale)).to(tl.float8e4nv)
    # Guard against underflow to 0 on tiny nonzero blocks
    bs_f32 = raw_bs.to(tl.float32)
    bs_safe = tl.where(bs_f32 == 0.0, 1.0, bs_f32)
    inv_total = 1.0 / (bs_safe * t_scale)

    s_even = tl.where(bs_f32[:, None] == 0.0, 0.0, v_even * inv_total[:, None])
    s_odd = tl.where(bs_f32[:, None] == 0.0, 0.0, v_odd * inv_total[:, None])

    if STOCHASTIC:
        u_even = tl.rand(SEED, (base_elem + pair[None, :] * 2).to(tl.int32))
        u_odd = tl.rand(SEED, (base_elem + pair[None, :] * 2 + 1).to(tl.int32))
    else:
        u_even = 0.0
        u_odd = 0.0

    nib_lo = _f32_to_e2m1_nib(s_even, STOCHASTIC, u_even)
    nib_hi = _f32_to_e2m1_nib(s_odd, STOCHASTIC, u_odd)
    packed = (nib_hi << 4) | nib_lo

    base_byte = blk_ids[:, None].to(tl.int64) * 8
    tl.store(out_ptr + base_byte + pair[None, :], packed, mask=blk_mask[:, None])
    tl.store(bscale_ptr + blk_ids.to(tl.int64), raw_bs, mask=blk_mask)


def quantize_nvfp4_triton(
    x: torch.Tensor,
    per_expert: bool = False,
    stochastic: bool = False,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [..., K] tensor to exact NVIDIA NVFP4 (E2M1, block-16 E4M3FN + FP32 tensor scale).

    Returns (packed [..., K//2] u8, block_scales [..., K//16] float8_e4m3fn, tensor_scale float32).
    If `per_expert=True` (for 3D weight [E, N, K]), returns tensor_scale of shape [E], else [1].
    """
    *lead, K = x.shape
    assert K % 16 == 0, f"K={K} must be divisible by 16"
    x_c = x.contiguous()
    if per_expert:
        assert x.dim() == 3
        E, N, _ = x.shape
        amax = x_c.abs().amax(dim=(1, 2)).float().clamp(min=1e-20)
        t_scale = (amax / (6.0 * 448.0)).contiguous()  # [E]
        rows_per_grp = N
        x_2d = x_c.view(E * N, K)
    else:
        x_2d = x_c.view(-1, K)
        amax = x_2d.abs().amax().float().clamp(min=1e-20).unsqueeze(0)
        t_scale = (amax / (6.0 * 448.0)).contiguous()  # [1]
        rows_per_grp = max(x_2d.shape[0], 1)

    n_rows = x_2d.shape[0]
    packed = torch.empty((n_rows, K // 2), dtype=torch.uint8, device=x.device)
    bscales = torch.empty((n_rows, K // 16), dtype=torch.float8_e4m3fn, device=x.device)
    total_blks = n_rows * (K // 16)
    bpp = 32
    safe_seed = (abs(int(seed)) * 2 + 3)
    _quant_nvfp4_kernel[(triton.cdiv(total_blks, bpp),)](
        x_2d, packed, bscales, t_scale,
        n_rows, K=K, ROWS_PER_GROUP=rows_per_grp,
        STOCHASTIC=stochastic, SEED=safe_seed, BLOCKS_PER_PROG=bpp,
        num_warps=4,
    )
    return packed.view(*lead, K // 2), bscales.view(*lead, K // 16), t_scale


@triton.jit
def _dequant_nvfp4_kernel(
    p_ptr, bs_ptr, ts_ptr, out_ptr,
    N_ROWS, K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    BLOCKS_PER_PROG: tl.constexpr,
):
    pid = tl.program_id(0)
    n_k_blks: tl.constexpr = K // 16
    total_blks = N_ROWS * n_k_blks
    blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
    blk_mask = blk_ids < total_blks

    row_ids = blk_ids // n_k_blks
    grp_ids = row_ids // ROWS_PER_GROUP
    t_scale = tl.load(ts_ptr + grp_ids, mask=blk_mask, other=1.0).to(tl.float32)
    b_scale = tl.load(bs_ptr + blk_ids.to(tl.int64), mask=blk_mask, other=0.0).to(tl.float32)
    scale = b_scale * t_scale

    pair = tl.arange(0, 8)
    base_byte = blk_ids[:, None].to(tl.int64) * 8
    b = tl.load(p_ptr + base_byte + pair[None, :], mask=blk_mask[:, None], other=0).to(tl.int32)
    v_lo = _e2m1_nib_to_f32(b & 0xF) * scale[:, None]
    v_hi = _e2m1_nib_to_f32((b >> 4) & 0xF) * scale[:, None]

    base_elem = blk_ids[:, None].to(tl.int64) * 16
    tl.store(out_ptr + base_elem + pair[None, :] * 2, v_lo, mask=blk_mask[:, None])
    tl.store(out_ptr + base_elem + pair[None, :] * 2 + 1, v_hi, mask=blk_mask[:, None])


def dequantize_nvfp4_triton(
    packed: torch.Tensor,
    bscales: torch.Tensor,
    tscale: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    *lead, half_k = packed.shape
    K = half_k * 2
    p_2d = packed.contiguous().reshape(-1, half_k)
    bs_2d = bscales.contiguous().reshape(-1, K // 16)
    n_rows = p_2d.shape[0]
    rows_per_grp = n_rows // max(tscale.numel(), 1)
    out = torch.empty((n_rows, K), dtype=out_dtype, device=packed.device)
    total_blks = n_rows * (K // 16)
    bpp = 32
    _dequant_nvfp4_kernel[(triton.cdiv(total_blks, bpp),)](
        p_2d, bs_2d, tscale.contiguous().view(-1), out,
        n_rows, K=K, ROWS_PER_GROUP=rows_per_grp, BLOCKS_PER_PROG=bpp, num_warps=4,
    )
    return out.view(*lead, K)


@triton.jit
def _sr_update_nvfp4_kernel(
    p_ptr, bs_ptr, ts_ptr, g_ptr,
    lr, wd,
    N_ROWS, K: tl.constexpr,
    ROWS_PER_GROUP: tl.constexpr,
    SEED,
    BLOCKS_PER_PROG: tl.constexpr,
):
    """Fused master-weight-free NVFP4 SR-SGD update (in-place per 16-block, keeping current per-expert tensor scale)."""
    pid = tl.program_id(0)
    n_k_blks: tl.constexpr = K // 16
    total_blks = N_ROWS * n_k_blks
    blk_ids = pid * BLOCKS_PER_PROG + tl.arange(0, BLOCKS_PER_PROG)
    blk_mask = blk_ids < total_blks

    row_ids = blk_ids // n_k_blks
    grp_ids = row_ids // ROWS_PER_GROUP
    t_scale = tl.load(ts_ptr + grp_ids, mask=blk_mask, other=1.0).to(tl.float32)
    b_scale = tl.load(bs_ptr + blk_ids.to(tl.int64), mask=blk_mask, other=0.0).to(tl.float32)
    scale = b_scale * t_scale

    pair = tl.arange(0, 8)
    base_byte = blk_ids[:, None].to(tl.int64) * 8
    b = tl.load(p_ptr + base_byte + pair[None, :], mask=blk_mask[:, None], other=0).to(tl.int32)

    base_elem = blk_ids[:, None].to(tl.int64) * 16
    g_lo = tl.load(g_ptr + base_elem + pair[None, :] * 2, mask=blk_mask[:, None], other=0.0).to(tl.float32)
    g_hi = tl.load(g_ptr + base_elem + pair[None, :] * 2 + 1, mask=blk_mask[:, None], other=0.0).to(tl.float32)

    decay = 1.0 - lr * wd
    v_even = _e2m1_nib_to_f32(b & 0xF) * scale[:, None] * decay - lr * g_lo
    v_odd = _e2m1_nib_to_f32((b >> 4) & 0xF) * scale[:, None] * decay - lr * g_hi

    amax = tl.maximum(tl.maximum(tl.max(tl.abs(v_even), axis=1), tl.max(tl.abs(v_odd), axis=1)), 1e-20)
    raw_bs = (amax / (6.0 * t_scale)).to(tl.float8e4nv)
    bs_f32 = raw_bs.to(tl.float32)
    bs_safe = tl.where(bs_f32 == 0.0, 1.0, bs_f32)
    inv_total = 1.0 / (bs_safe * t_scale)

    s_even = tl.where(bs_f32[:, None] == 0.0, 0.0, v_even * inv_total[:, None])
    s_odd = tl.where(bs_f32[:, None] == 0.0, 0.0, v_odd * inv_total[:, None])

    u_even = tl.rand(SEED, (base_elem + pair[None, :] * 2).to(tl.int32))
    u_odd = tl.rand(SEED, (base_elem + pair[None, :] * 2 + 1).to(tl.int32))
    nib_lo = _f32_to_e2m1_nib(s_even, True, u_even)
    nib_hi = _f32_to_e2m1_nib(s_odd, True, u_odd)
    tl.store(p_ptr + base_byte + pair[None, :], (nib_hi << 4) | nib_lo, mask=blk_mask[:, None])
    tl.store(bs_ptr + blk_ids.to(tl.int64), raw_bs, mask=blk_mask)


def sr_update_nvfp4_inplace(
    packed: torch.Tensor,
    bscales: torch.Tensor,
    tscale: torch.Tensor,
    grad: torch.Tensor,
    lr: float,
    wd: float = 0.0,
    seed: int = 0,
):
    """Fused 1-pass master-weight-free NVFP4 SR-SGD update (zero FP32 intermediate materialization)."""
    *lead, half_k = packed.shape
    K = half_k * 2
    p_2d = packed.reshape(-1, half_k)
    bs_2d = bscales.reshape(-1, K // 16)
    g_2d = grad.contiguous().reshape(-1, K)
    n_rows = p_2d.shape[0]
    rows_per_grp = n_rows // max(tscale.numel(), 1)
    total_blks = n_rows * (K // 16)
    bpp = 32
    safe_seed = (abs(int(seed)) * 2 + 3)
    _sr_update_nvfp4_kernel[(triton.cdiv(total_blks, bpp),)](
        p_2d, bs_2d, tscale.contiguous().view(-1), g_2d,
        float(lr), float(wd),
        n_rows, K=K, ROWS_PER_GROUP=rows_per_grp,
        SEED=safe_seed, BLOCKS_PER_PROG=bpp, num_warps=4,
    )


@triton.jit
def _grouped_nvfp4_gemm_kernel(
    a_ptr, as_ptr, ats_ptr,
    b_ptr, bs_ptr, bts_ptr,
    c_ptr,
    tile_eid_ptr, tile_row0_ptr, tile_rows_ptr,
    N, K: tl.constexpr,
    stride_be, stride_bn, stride_se, stride_sn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Single-launch Blackwell native NVFP4 grouped GEMM via `tl.dot_scaled` (E2M1 + E4M3FN block-16 scales)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = tl.load(tile_rows_ptr + pid_m)
    if rows <= 0:
        return
    row0 = tl.load(tile_row0_ptr + pid_m).to(tl.int64)
    eid = tl.load(tile_eid_ptr + pid_m).to(tl.int64)

    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < rows
    n_mask = rn < N

    rk_b = tl.arange(0, BK // 2)
    rk_s = tl.arange(0, BK // 16)

    a_base = a_ptr + (row0 + rm[:, None]) * (K // 2)
    as_base = as_ptr + (row0 + rm[:, None]) * (K // 16)
    b_base = b_ptr + eid * stride_be + rn[None, :].to(tl.int64) * stride_bn
    bs_base = bs_ptr + eid * stride_se + rn[:, None].to(tl.int64) * stride_sn

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kb = k0 // 2 + rk_b
        ks = k0 // 16 + rk_s
        km_b = kb < (K // 2)
        km_s = ks < (K // 16)
        a = tl.load(a_base + kb[None, :], mask=m_mask[:, None] & km_b[None, :], other=0)
        a_s = tl.load(as_base + ks[None, :], mask=m_mask[:, None] & km_s[None, :], other=0.0)
        b = tl.load(b_base + kb[:, None], mask=n_mask[None, :] & km_b[:, None], other=0)
        b_s = tl.load(bs_base + ks[None, :], mask=n_mask[:, None] & km_s[None, :], other=0.0)
        acc = tl.dot_scaled(a, a_s, "e2m1", b, b_s, "e2m1", acc=acc)

    ts = tl.load(ats_ptr).to(tl.float32) * tl.load(bts_ptr + eid).to(tl.float32)
    acc = acc * ts
    c_ptrs = c_ptr + (row0 + rm[:, None]) * N + rn[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


def grouped_nvfp4_gemm(
    a_q: torch.Tensor,      # [T_cat, K//2] uint8
    a_s: torch.Tensor,      # [T_cat, K//16] float8_e4m3fn
    a_ts: torch.Tensor,     # [1] float32
    b_q: torch.Tensor,      # [E, N, K//2] uint8
    b_s: torch.Tensor,      # [E, N, K//16] float8_e4m3fn
    b_ts: torch.Tensor,     # [E] float32
    offsets: torch.Tensor,  # [E] int32
    out_dtype: torch.dtype = torch.bfloat16,
    tile_plan=None,
) -> torch.Tensor:
    T_cat, half_k = a_q.shape
    E, N, _ = b_q.shape
    K = half_k * 2
    mean_me = T_cat / max(E, 1)
    BM = 128 if mean_me >= 96 else 64
    BN = 128
    BK = 128
    if tile_plan is None:
        tile_eid, tile_row0, tile_rows, max_tiles = build_gpu_tile_plan(offsets, T_cat, BM)
    else:
        tile_eid, tile_row0, tile_rows, max_tiles, BM = tile_plan

    out = torch.empty((T_cat, N), dtype=out_dtype, device=a_q.device)
    grid = (max_tiles, triton.cdiv(N, BN))
    _grouped_nvfp4_gemm_kernel[grid](
        a_q, a_s, a_ts, b_q, b_s, b_ts, out,
        tile_eid, tile_row0, tile_rows,
        N, K=K,
        stride_be=b_q.stride(0), stride_bn=b_q.stride(1),
        stride_se=b_s.stride(0), stride_sn=b_s.stride(1),
        BM=BM, BN=BN, BK=BK,
        num_warps=4, num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# 3. FP8 E4M3 & INT8 Rowwise Quantizers + Grouped Forward/Dgrad/Wgrad GEMMs
# ---------------------------------------------------------------------------

@triton.jit
def _quant_rowwise_8bit_kernel(
    x_ptr, q_ptr, s_ptr,
    N_ROWS, K: tl.constexpr,
    IS_FP8: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N_ROWS:
        return
    base = row.to(tl.int64) * K
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        m = rk < K
        v = tl.load(x_ptr + base + rk, mask=m, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    max_q: tl.constexpr = 448.0 if IS_FP8 else 127.0
    scale = tl.maximum(amax, 1e-12) / max_q
    inv_scale = 1.0 / scale
    tl.store(s_ptr + row, scale)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        m = rk < K
        v = tl.load(x_ptr + base + rk, mask=m, other=0.0).to(tl.float32) * inv_scale
        if IS_FP8:
            q = tl.minimum(tl.maximum(v, -448.0), 448.0).to(tl.float8e4nv)
        else:
            q = tl.extra.cuda.libdevice.rint(tl.minimum(tl.maximum(v, -127.0), 127.0)).to(tl.int8)
        tl.store(q_ptr + base + rk, q, mask=m)


def quantize_fp8_rowwise_triton(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K] -> (q [..., K] float8_e4m3fn, scales [...] float32)."""
    *lead, K = x.shape
    x_2d = x.contiguous().reshape(-1, K)
    n_rows = x_2d.shape[0]
    q = torch.empty((n_rows, K), dtype=torch.float8_e4m3fn, device=x.device)
    s = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
    bk = min(2048, 1 << (K - 1).bit_length())
    _quant_rowwise_8bit_kernel[(n_rows,)](x_2d, q, s, n_rows, K=K, IS_FP8=True, BLOCK_K=bk, num_warps=4)
    return q.view(*lead, K), s.view(*lead)


def quantize_int8_rowwise_triton(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [..., K] -> (q [..., K] int8, scales [...] float32)."""
    *lead, K = x.shape
    x_2d = x.contiguous().reshape(-1, K)
    n_rows = x_2d.shape[0]
    q = torch.empty((n_rows, K), dtype=torch.int8, device=x.device)
    s = torch.empty((n_rows,), dtype=torch.float32, device=x.device)
    bk = min(2048, 1 << (K - 1).bit_length())
    _quant_rowwise_8bit_kernel[(n_rows,)](x_2d, q, s, n_rows, K=K, IS_FP8=False, BLOCK_K=bk, num_warps=4)
    return q.view(*lead, K), s.view(*lead)


def quantize_fp8_colwise_to_T(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize W [E, K, N] -> W_T_q [E, N, K] float8_e4m3fn + scales [E, N] (or vice versa)."""
    # For forward Y = X @ W: we want B in [E, N, K] row-major (each row is output col n of W)
    return quantize_fp8_rowwise_triton(W.transpose(1, 2).contiguous())


def quantize_int8_colwise_to_T(W: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return quantize_int8_rowwise_triton(W.transpose(1, 2).contiguous())


@triton.jit
def _grouped_8bit_gemm_kernel(
    a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr,
    tile_eid_ptr, tile_row0_ptr, tile_rows_ptr,
    N, K: tl.constexpr,
    stride_be, stride_bn, stride_bse,
    IS_FP8: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Single-launch Blackwell grouped FP8 E4M3 or INT8 GEMM: C[m, n] = (A[m] @ B[e, n]) * as[m] * bs[e, n].

    b_ptr has logical shape [E, N, K] contiguous (row-major along reduction dim K).
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    rows = tl.load(tile_rows_ptr + pid_m)
    if rows <= 0:
        return
    row0 = tl.load(tile_row0_ptr + pid_m).to(tl.int64)
    eid = tl.load(tile_eid_ptr + pid_m).to(tl.int64)

    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < rows
    n_mask = rn < N
    rk = tl.arange(0, BK)

    a_base = a_ptr + (row0 + rm[:, None]) * K
    b_base = b_ptr + eid * stride_be + rn[None, :].to(tl.int64) * stride_bn

    if IS_FP8:
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            km = kk < K
            a = tl.load(a_base + kk[None, :], mask=m_mask[:, None] & km[None, :], other=0.0)
            b = tl.load(b_base + kk[:, None], mask=n_mask[None, :] & km[:, None], other=0.0)
            acc = tl.dot(a, b, acc=acc)
    else:
        acc = tl.zeros((BM, BN), dtype=tl.int32)
        for k0 in range(0, K, BK):
            kk = k0 + rk
            km = kk < K
            a = tl.load(a_base + kk[None, :], mask=m_mask[:, None] & km[None, :], other=0)
            b = tl.load(b_base + kk[:, None], mask=n_mask[None, :] & km[:, None], other=0)
            acc = tl.dot(a, b, acc=acc)

    a_s = tl.load(as_ptr + row0 + rm, mask=m_mask, other=0.0).to(tl.float32)
    b_s = tl.load(bs_ptr + eid * stride_bse + rn, mask=n_mask, other=0.0).to(tl.float32)
    out = acc.to(tl.float32) * a_s[:, None] * b_s[None, :]
    c_ptrs = c_ptr + (row0 + rm[:, None]) * N + rn[None, :]
    tl.store(c_ptrs, out.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


def grouped_fp8_gemm(
    a_q: torch.Tensor,     # [T_cat, K] float8_e4m3fn
    a_s: torch.Tensor,     # [T_cat] float32
    b_q: torch.Tensor,     # [E, N, K] float8_e4m3fn
    b_s: torch.Tensor,     # [E, N] float32
    offsets: torch.Tensor, # [E] int32
    out_dtype: torch.dtype = torch.bfloat16,
    tile_plan=None,
) -> torch.Tensor:
    T_cat, K = a_q.shape
    E, N, _ = b_q.shape
    mean_me = T_cat / max(E, 1)
    BM = 128 if mean_me >= 96 else 64
    BN, BK = 128, 128
    if tile_plan is None:
        tile_eid, tile_row0, tile_rows, max_tiles = build_gpu_tile_plan(offsets, T_cat, BM)
    else:
        tile_eid, tile_row0, tile_rows, max_tiles, BM = tile_plan

    out = torch.empty((T_cat, N), dtype=out_dtype, device=a_q.device)
    grid = (max_tiles, triton.cdiv(N, BN))
    _grouped_8bit_gemm_kernel[grid](
        a_q, a_s, b_q, b_s, out,
        tile_eid, tile_row0, tile_rows,
        N, K=K,
        stride_be=b_q.stride(0), stride_bn=b_q.stride(1), stride_bse=b_s.stride(0),
        IS_FP8=True, BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3,
    )
    return out


def grouped_int8_gemm(
    a_q: torch.Tensor,     # [T_cat, K] int8
    a_s: torch.Tensor,     # [T_cat] float32
    b_q: torch.Tensor,     # [E, N, K] int8
    b_s: torch.Tensor,     # [E, N] float32
    offsets: torch.Tensor, # [E] int32
    out_dtype: torch.dtype = torch.bfloat16,
    tile_plan=None,
) -> torch.Tensor:
    T_cat, K = a_q.shape
    E, N, _ = b_q.shape
    mean_me = T_cat / max(E, 1)
    BM = 128 if mean_me >= 96 else 64
    BN, BK = 128, 128
    if tile_plan is None:
        tile_eid, tile_row0, tile_rows, max_tiles = build_gpu_tile_plan(offsets, T_cat, BM)
    else:
        tile_eid, tile_row0, tile_rows, max_tiles, BM = tile_plan

    out = torch.empty((T_cat, N), dtype=out_dtype, device=a_q.device)
    grid = (max_tiles, triton.cdiv(N, BN))
    _grouped_8bit_gemm_kernel[grid](
        a_q, a_s, b_q, b_s, out,
        tile_eid, tile_row0, tile_rows,
        N, K=K,
        stride_be=b_q.stride(0), stride_bn=b_q.stride(1), stride_bse=b_s.stride(0),
        IS_FP8=False, BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3,
    )
    return out


# ---------------------------------------------------------------------------
# 4. Single-Launch Coalesced Pre-Quantized Grouped FP8 / INT8 WGRAD (dW[e] = X_e^T @ dY_e)
# ---------------------------------------------------------------------------

@triton.jit
def _quant_expert_colwise_kernel(
    x_ptr, q_ptr, s_ptr, offsets_ptr,
    D, IS_FP8: tl.constexpr, BD: tl.constexpr, BM: tl.constexpr,
):
    """Per-(expert, column) FP8/INT8 quantization: absorbs channel outliers cleanly for wgrad."""
    pid_d = tl.program_id(0)
    eid = tl.program_id(1)
    m_end = tl.load(offsets_ptr + eid)
    m_start = 0 if eid == 0 else tl.load(offsets_ptr + eid - 1)
    cnt = m_end - m_start
    rd = pid_d * BD + tl.arange(0, BD)
    d_mask = rd < D
    if cnt <= 0:
        tl.store(s_ptr + eid.to(tl.int64) * D + rd, 1.0, mask=d_mask)
        return
    rm = tl.arange(0, BM)
    amax = tl.zeros((BD,), dtype=tl.float32)
    for m0 in range(0, cnt, BM):
        m_idx = (m_start + m0 + rm).to(tl.int64)
        m_mask = (m0 + rm) < cnt
        v = tl.load(x_ptr + m_idx[:, None] * D + rd[None, :], mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    max_q: tl.constexpr = 448.0 if IS_FP8 else 127.0
    scale = tl.maximum(amax, 1e-12) / max_q
    inv_s = 1.0 / scale
    tl.store(s_ptr + eid.to(tl.int64) * D + rd, scale, mask=d_mask)
    for m0 in range(0, cnt, BM):
        m_idx = (m_start + m0 + rm).to(tl.int64)
        m_mask = (m0 + rm) < cnt
        v = tl.load(x_ptr + m_idx[:, None] * D + rd[None, :], mask=m_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32) * inv_s[None, :]
        if IS_FP8:
            q = tl.minimum(tl.maximum(v, -448.0), 448.0).to(tl.float8e4nv)
        else:
            q = tl.extra.cuda.libdevice.rint(tl.minimum(tl.maximum(v, -127.0), 127.0)).to(tl.int8)
        tl.store(q_ptr + m_idx[:, None] * D + rd[None, :], q, mask=m_mask[:, None] & d_mask[None, :])


@triton.jit
def _grouped_8bit_wgrad_kernel(
    xq_ptr, xs_ptr, dyq_ptr, dys_ptr, dw_ptr, offsets_ptr,
    K, N,
    IS_FP8: tl.constexpr,
    OUT_NK: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
    GROUP_K: tl.constexpr,
):
    """L2-swizzled coalesced grouped FP8 / INT8 wgrad: dW[e] = (X_e)^T @ dY_e."""
    pid = tl.program_id(0)
    eid = tl.program_id(1)

    num_pid_k = tl.cdiv(K, BK)
    num_pid_n = tl.cdiv(N, BN)
    num_pid_in_grp = GROUP_K * num_pid_n
    grp_id = pid // num_pid_in_grp
    first_pid_k = grp_id * GROUP_K
    grp_size_k = tl.minimum(num_pid_k - first_pid_k, GROUP_K)
    pid_k = first_pid_k + ((pid % num_pid_in_grp) % grp_size_k)
    pid_n = (pid % num_pid_in_grp) // grp_size_k

    m_end = tl.load(offsets_ptr + eid)
    m_start = 0 if eid == 0 else tl.load(offsets_ptr + eid - 1)
    cnt = m_end - m_start

    rk = pid_k * BK + tl.arange(0, BK)
    rn = pid_n * BN + tl.arange(0, BN)
    k_mask = rk < K
    n_mask = rn < N

    if cnt > 0:
        rm = tl.arange(0, BM)
        if IS_FP8:
            acc = tl.zeros((BK, BN), dtype=tl.float32)
            for m0 in range(0, cnt, BM):
                m_idx = (m_start + m0 + rm).to(tl.int64)
                m_mask = (m0 + rm) < cnt
                x = tl.load(xq_ptr + m_idx[:, None] * K + rk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                dy = tl.load(dyq_ptr + m_idx[:, None] * N + rn[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0.0)
                acc = tl.dot(tl.trans(x), dy, acc=acc)
        else:
            acc = tl.zeros((BK, BN), dtype=tl.int32)
            for m0 in range(0, cnt, BM):
                m_idx = (m_start + m0 + rm).to(tl.int64)
                m_mask = (m0 + rm) < cnt
                x = tl.load(xq_ptr + m_idx[:, None] * K + rk[None, :], mask=m_mask[:, None] & k_mask[None, :], other=0)
                dy = tl.load(dyq_ptr + m_idx[:, None] * N + rn[None, :], mask=m_mask[:, None] & n_mask[None, :], other=0)
                acc = tl.dot(tl.trans(x), dy, acc=acc)

        sx = tl.load(xs_ptr + eid.to(tl.int64) * K + rk, mask=k_mask, other=0.0).to(tl.float32)
        sdy = tl.load(dys_ptr + eid.to(tl.int64) * N + rn, mask=n_mask, other=0.0).to(tl.float32)
        out = acc.to(tl.float32) * sx[:, None] * sdy[None, :]
    else:
        out = tl.zeros((BK, BN), dtype=tl.float32)

    dw_base = dw_ptr + eid.to(tl.int64) * (K * N)
    if OUT_NK:
        tl.store(dw_base + rn[:, None].to(tl.int64) * K + rk[None, :], tl.trans(out).to(tl.bfloat16), mask=n_mask[:, None] & k_mask[None, :])
    else:
        tl.store(dw_base + rk[:, None].to(tl.int64) * N + rn[None, :], out.to(tl.bfloat16), mask=k_mask[:, None] & n_mask[None, :])


def _grouped_8bit_wgrad(
    x: torch.Tensor,
    dy: torch.Tensor,
    offsets: torch.Tensor,
    is_fp8: bool,
    out_dtype: torch.dtype = torch.bfloat16,
    out_nk: bool = False,
) -> torch.Tensor:
    T_cat, K = x.shape
    N = dy.shape[1]
    E = offsets.shape[0]
    q_dtype = torch.float8_e4m3fn if is_fp8 else torch.int8
    xq = torch.empty((T_cat, K), dtype=q_dtype, device=x.device)
    xs = torch.empty((E, K), dtype=torch.float32, device=x.device)
    dyq = torch.empty((T_cat, N), dtype=q_dtype, device=x.device)
    dys = torch.empty((E, N), dtype=torch.float32, device=x.device)

    _quant_expert_colwise_kernel[(triton.cdiv(K, 64), E)](
        x.contiguous(), xq, xs, offsets, K, IS_FP8=is_fp8, BD=64, BM=64, num_warps=4,
    )
    _quant_expert_colwise_kernel[(triton.cdiv(N, 64), E)](
        dy.contiguous(), dyq, dys, offsets, N, IS_FP8=is_fp8, BD=64, BM=64, num_warps=4,
    )

    dw = torch.empty((E, N, K) if out_nk else (E, K, N), dtype=out_dtype, device=x.device)
    BK, BN, BM = 128, 128, 64
    grid = (triton.cdiv(K, BK) * triton.cdiv(N, BN), E)
    _grouped_8bit_wgrad_kernel[grid](
        xq, xs, dyq, dys, dw, offsets,
        K, N, IS_FP8=is_fp8, OUT_NK=out_nk, BK=BK, BN=BN, BM=BM, GROUP_K=8, num_warps=4, num_stages=3,
    )
    return dw


def grouped_fp8_wgrad(
    x: torch.Tensor,
    dy: torch.Tensor,
    offsets: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out_nk: bool = False,
) -> torch.Tensor:
    return _grouped_8bit_wgrad(x, dy, offsets, is_fp8=True, out_dtype=out_dtype, out_nk=out_nk)


def grouped_int8_wgrad(
    x: torch.Tensor,
    dy: torch.Tensor,
    offsets: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out_nk: bool = False,
) -> torch.Tensor:
    return _grouped_8bit_wgrad(x, dy, offsets, is_fp8=False, out_dtype=out_dtype, out_nk=out_nk)


# ---------------------------------------------------------------------------
# 5. Fast Fused Zero-Transpose Dequant MXFP4/NVFP4 [E, N, K//2] -> FP8 [E, K, N]
#    AND Fused Master [E, N, K] -> FP8 [E, K, N] + Grouped Wgrad in [E, N, K]
# ---------------------------------------------------------------------------

@triton.jit
def _dequant_mxfp4_to_fp8_T_kernel(
    p_ptr, s_ptr, qT_ptr, row_s_ptr,
    N, K: tl.constexpr,
    BN: tl.constexpr,
):
    """One program handles one (expert, 32-element K-block) across all N rows!

    Reads packed MXFP4 [N, 16 bytes] + E8M0 scale [N], computes exact per-K-row
    amax across N, and writes transposed FP8 [32, N] + scales [32] in ONE pass!
    Zero intermediate BF16 materialization, zero .transpose().contiguous() copy!
    """
    kb = tl.program_id(0)   # 0 .. K//32 - 1
    eid = tl.program_id(1)  # 0 .. E - 1
    half_k: tl.constexpr = K // 2
    n_k_blks: tl.constexpr = K // 32

    p_e = p_ptr + eid.to(tl.int64) * (N * half_k) + kb * 16
    s_e = s_ptr + eid.to(tl.int64) * (N * n_k_blks) + kb

    pair = tl.arange(0, 16)
    rn_local = tl.arange(0, BN)

    # Pass 1: find amax per K-index (even/odd separated -> 16 even + 16 odd) across N
    amax_lo = tl.zeros((16,), dtype=tl.float32)
    amax_hi = tl.zeros((16,), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + rn_local
        nm = rn < N
        e8 = tl.load(s_e + rn.to(tl.int64) * n_k_blks, mask=nm, other=127).to(tl.int32)
        sc = tl.exp2((e8 - 127).to(tl.float32))
        b = tl.load(p_e + rn[:, None].to(tl.int64) * half_k + pair[None, :], mask=nm[:, None], other=0).to(tl.int32)
        v_lo = tl.abs(_e2m1_nib_to_f32(b & 0xF)) * sc[:, None]
        v_hi = tl.abs(_e2m1_nib_to_f32((b >> 4) & 0xF)) * sc[:, None]
        amax_lo = tl.maximum(amax_lo, tl.max(v_lo, axis=0))
        amax_hi = tl.maximum(amax_hi, tl.max(v_hi, axis=0))

    scale_lo = tl.maximum(amax_lo, 1e-12) / 448.0
    scale_hi = tl.maximum(amax_hi, 1e-12) / 448.0
    inv_lo = 1.0 / scale_lo
    inv_hi = 1.0 / scale_hi

    rs_base = row_s_ptr + eid.to(tl.int64) * K + kb * 32
    tl.store(rs_base + pair * 2, scale_lo)
    tl.store(rs_base + pair * 2 + 1, scale_hi)

    # Pass 2: quantize and write transposed [K, N] (coalesced along N!)
    qT_base = qT_ptr + eid.to(tl.int64) * (K * N) + (kb * 32) * N
    for n0 in range(0, N, BN):
        rn = n0 + rn_local
        nm = rn < N
        e8 = tl.load(s_e + rn.to(tl.int64) * n_k_blks, mask=nm, other=127).to(tl.int32)
        sc = tl.exp2((e8 - 127).to(tl.float32))
        b = tl.load(p_e + rn[:, None].to(tl.int64) * half_k + pair[None, :], mask=nm[:, None], other=0).to(tl.int32)
        q_lo = tl.minimum(tl.maximum(_e2m1_nib_to_f32(b & 0xF) * sc[:, None] * inv_lo[None, :], -448.0), 448.0).to(tl.float8e4nv)
        q_hi = tl.minimum(tl.maximum(_e2m1_nib_to_f32((b >> 4) & 0xF) * sc[:, None] * inv_hi[None, :], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(qT_base + (pair[:, None] * 2).to(tl.int64) * N + rn[None, :], tl.trans(q_lo), mask=nm[None, :])
        tl.store(qT_base + (pair[:, None] * 2 + 1).to(tl.int64) * N + rn[None, :], tl.trans(q_hi), mask=nm[None, :])


def dequant_mxfp4_to_fp8_transposed(
    b_q: torch.Tensor,  # [E, N, K//2] u8
    b_s: torch.Tensor,  # [E, N, K//32] u8
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-intermediate dequantize MXFP4 [E, N, K//2] -> FP8 transposed [E, K, N] + scales [E, K]."""
    E, N, half_k = b_q.shape
    K = half_k * 2
    qT = torch.empty((E, K, N), dtype=torch.float8_e4m3fn, device=b_q.device)
    sT = torch.empty((E, K), dtype=torch.float32, device=b_q.device)
    _dequant_mxfp4_to_fp8_T_kernel[(K // 32, E)](
        b_q.contiguous(), b_s.contiguous(), qT, sT, N, K=K, BN=64, num_warps=4,
    )
    return qT, sT


@triton.jit
def _dequant_nvfp4_to_fp8_T_kernel(
    p_ptr, bs_ptr, ts_ptr, qT_ptr, row_s_ptr,
    N, K: tl.constexpr,
    BN: tl.constexpr,
):
    kb = tl.program_id(0)   # 0 .. K//16 - 1
    eid = tl.program_id(1)
    half_k: tl.constexpr = K // 2
    n_k_blks: tl.constexpr = K // 16

    p_e = p_ptr + eid.to(tl.int64) * (N * half_k) + kb * 8
    bs_e = bs_ptr + eid.to(tl.int64) * (N * n_k_blks) + kb
    ts = tl.load(ts_ptr + eid).to(tl.float32)

    pair = tl.arange(0, 8)
    rn_local = tl.arange(0, BN)

    amax_lo = tl.zeros((8,), dtype=tl.float32)
    amax_hi = tl.zeros((8,), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + rn_local
        nm = rn < N
        sc = tl.load(bs_e + rn.to(tl.int64) * n_k_blks, mask=nm, other=0.0).to(tl.float32) * ts
        b = tl.load(p_e + rn[:, None].to(tl.int64) * half_k + pair[None, :], mask=nm[:, None], other=0).to(tl.int32)
        v_lo = tl.abs(_e2m1_nib_to_f32(b & 0xF)) * sc[:, None]
        v_hi = tl.abs(_e2m1_nib_to_f32((b >> 4) & 0xF)) * sc[:, None]
        amax_lo = tl.maximum(amax_lo, tl.max(v_lo, axis=0))
        amax_hi = tl.maximum(amax_hi, tl.max(v_hi, axis=0))

    scale_lo = tl.maximum(amax_lo, 1e-12) / 448.0
    scale_hi = tl.maximum(amax_hi, 1e-12) / 448.0
    inv_lo = 1.0 / scale_lo
    inv_hi = 1.0 / scale_hi

    rs_base = row_s_ptr + eid.to(tl.int64) * K + kb * 16
    tl.store(rs_base + pair * 2, scale_lo)
    tl.store(rs_base + pair * 2 + 1, scale_hi)

    qT_base = qT_ptr + eid.to(tl.int64) * (K * N) + (kb * 16) * N
    for n0 in range(0, N, BN):
        rn = n0 + rn_local
        nm = rn < N
        sc = tl.load(bs_e + rn.to(tl.int64) * n_k_blks, mask=nm, other=0.0).to(tl.float32) * ts
        b = tl.load(p_e + rn[:, None].to(tl.int64) * half_k + pair[None, :], mask=nm[:, None], other=0).to(tl.int32)
        q_lo = tl.minimum(tl.maximum(_e2m1_nib_to_f32(b & 0xF) * sc[:, None] * inv_lo[None, :], -448.0), 448.0).to(tl.float8e4nv)
        q_hi = tl.minimum(tl.maximum(_e2m1_nib_to_f32((b >> 4) & 0xF) * sc[:, None] * inv_hi[None, :], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(qT_base + (pair[:, None] * 2).to(tl.int64) * N + rn[None, :], tl.trans(q_lo), mask=nm[None, :])
        tl.store(qT_base + (pair[:, None] * 2 + 1).to(tl.int64) * N + rn[None, :], tl.trans(q_hi), mask=nm[None, :])


def dequant_nvfp4_to_fp8_transposed(
    b_q: torch.Tensor,   # [E, N, K//2] u8
    b_s: torch.Tensor,   # [E, N, K//16] fp8
    b_ts: torch.Tensor,  # [E] fp32
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-intermediate dequantize NVFP4 [E, N, K//2] -> FP8 transposed [E, K, N] + scales [E, K]."""
    E, N, half_k = b_q.shape
    K = half_k * 2
    qT = torch.empty((E, K, N), dtype=torch.float8_e4m3fn, device=b_q.device)
    sT = torch.empty((E, K), dtype=torch.float32, device=b_q.device)
    _dequant_nvfp4_to_fp8_T_kernel[(K // 16, E)](
        b_q.contiguous(), b_s.contiguous(), b_ts.contiguous().view(-1), qT, sT, N, K=K, BN=64, num_warps=4,
    )
    return qT, sT


@triton.jit
def _quant_8bit_transposed_kernel(
    w_ptr, qT_ptr, sT_ptr,
    N, K,
    IS_FP8: tl.constexpr,
    BK: tl.constexpr, BN: tl.constexpr,
):
    """Fused transpose + quantize: W [E, N, K] -> qT [E, K, N] + scales [E, K] (zero transpose copy!)."""
    pid_k = tl.program_id(0)
    eid = tl.program_id(1)
    rk = pid_k * BK + tl.arange(0, BK)
    km = rk < K
    w_e = w_ptr + eid.to(tl.int64) * (N * K)
    rn_local = tl.arange(0, BN)

    amax = tl.zeros((BK,), dtype=tl.float32)
    for n0 in range(0, N, BN):
        rn = n0 + rn_local
        nm = rn < N
        v = tl.load(w_e + rn[:, None].to(tl.int64) * K + rk[None, :], mask=nm[:, None] & km[None, :], other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))

    max_q: tl.constexpr = 448.0 if IS_FP8 else 127.0
    scale = tl.maximum(amax, 1e-12) / max_q
    inv_s = 1.0 / scale
    tl.store(sT_ptr + eid.to(tl.int64) * K + rk, scale, mask=km)

    qT_e = qT_ptr + eid.to(tl.int64) * (K * N)
    for n0 in range(0, N, BN):
        rn = n0 + rn_local
        nm = rn < N
        v = tl.load(w_e + rn[:, None].to(tl.int64) * K + rk[None, :], mask=nm[:, None] & km[None, :], other=0.0).to(tl.float32) * inv_s[None, :]
        if IS_FP8:
            q = tl.minimum(tl.maximum(v, -448.0), 448.0).to(tl.float8e4nv)
        else:
            q = tl.extra.cuda.libdevice.rint(tl.minimum(tl.maximum(v, -127.0), 127.0)).to(tl.int8)
        tl.store(qT_e + rk[:, None].to(tl.int64) * N + rn[None, :], tl.trans(q), mask=km[:, None] & nm[None, :])


def quantize_fp8_transposed_triton(W_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused W [E, N, K] -> (qT [E, K, N] fp8, sT [E, K] fp32) with zero transpose copy."""
    E, N, K = W_nk.shape
    qT = torch.empty((E, K, N), dtype=torch.float8_e4m3fn, device=W_nk.device)
    sT = torch.empty((E, K), dtype=torch.float32, device=W_nk.device)
    BK = 32
    _quant_8bit_transposed_kernel[(triton.cdiv(K, BK), E)](
        W_nk.contiguous(), qT, sT, N, K, IS_FP8=True, BK=BK, BN=64, num_warps=4,
    )
    return qT, sT


def quantize_int8_transposed_triton(W_nk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused W [E, N, K] -> (qT [E, K, N] int8, sT [E, K] fp32) with zero transpose copy."""
    E, N, K = W_nk.shape
    qT = torch.empty((E, K, N), dtype=torch.int8, device=W_nk.device)
    sT = torch.empty((E, K), dtype=torch.float32, device=W_nk.device)
    BK = 32
    _quant_8bit_transposed_kernel[(triton.cdiv(K, BK), E)](
        W_nk.contiguous(), qT, sT, N, K, IS_FP8=False, BK=BK, BN=64, num_warps=4,
    )
    return qT, sT


# ---------------------------------------------------------------------------
# 6. Fast Fused Non-GEMM MoE Ops & Fast Grouped BF16 LoRA (eliminates eager & _grouped_mm r=16 overhead)
# ---------------------------------------------------------------------------

@triton.jit
def _swiglu_bwd_kernel(da_ptr, g_ptr, u_ptr, dgu_ptr, T_cat, I, BI: tl.constexpr):
    row = tl.program_id(0)
    pi = tl.program_id(1)
    ri = pi * BI + tl.arange(0, BI)
    m = ri < I
    base_i = row.to(tl.int64) * I + ri
    da = tl.load(da_ptr + base_i, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + base_i, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + base_i, mask=m, other=0.0).to(tl.float32)
    sig = tl.sigmoid(g)
    du = da * g * sig
    dg = da * u * sig * (1.0 + g * (1.0 - sig))
    base_2i = row.to(tl.int64) * (2 * I) + ri
    tl.store(dgu_ptr + base_2i, dg.to(tl.bfloat16), mask=m)
    tl.store(dgu_ptr + base_2i + I, du.to(tl.bfloat16), mask=m)


def swiglu_bwd_triton(d_act: torch.Tensor, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    T_cat, I = d_act.shape
    d_gu = torch.empty((T_cat, 2 * I), dtype=d_act.dtype, device=d_act.device)
    BI = min(1024, 1 << (I - 1).bit_length())
    _swiglu_bwd_kernel[(T_cat, triton.cdiv(I, BI))](
        d_act.contiguous(), g.contiguous(), u.contiguous(), d_gu, T_cat, I, BI=BI, num_warps=4,
    )
    return d_gu


@triton.jit
def _weighted_scatter_bwd_kernel(dy_out_ptr, y_cat_ptr, tok_idx_ptr, probs_ptr, dy_cat_ptr, d_probs_ptr, H, BH: tl.constexpr):
    row = tl.program_id(0)
    tok = tl.load(tok_idx_ptr + row).to(tl.int64)
    p = tl.load(probs_ptr + row).to(tl.float32)
    acc_dp = 0.0
    for h0 in range(0, H, BH):
        rh = h0 + tl.arange(0, BH)
        m = rh < H
        dy_t = tl.load(dy_out_ptr + tok * H + rh, mask=m, other=0.0).to(tl.float32)
        y_e = tl.load(y_cat_ptr + row.to(tl.int64) * H + rh, mask=m, other=0.0).to(tl.float32)
        acc_dp += tl.sum(dy_t * y_e, axis=0)
        tl.store(dy_cat_ptr + row.to(tl.int64) * H + rh, (dy_t * p).to(tl.bfloat16), mask=m)
    tl.store(d_probs_ptr + row, acc_dp)


def weighted_scatter_bwd_triton(
    dy_out: torch.Tensor,
    y_cat: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    T_cat, H = y_cat.shape
    dy_cat = torch.empty_like(y_cat)
    d_probs = torch.empty((T_cat,), dtype=torch.float32, device=y_cat.device)
    BH = min(2048, 1 << (H - 1).bit_length())
    _weighted_scatter_bwd_kernel[(T_cat,)](
        dy_out.contiguous(), y_cat.contiguous(), sorted_token_idx, sorted_probs,
        dy_cat, d_probs, H, BH=BH, num_warps=4,
    )
    return dy_cat, d_probs


@triton.jit
def _grouped_bf16_gemm_kernel(
    a_ptr, b_ptr, c_ptr,
    tile_eid_ptr, tile_row0_ptr, tile_rows_ptr,
    N, K,
    stride_be, stride_bk, stride_bn,
    SCALE,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    """Fast single-launch grouped BF16 GEMM (supports tiny N=r=16 LoRA at 30x speed of _grouped_mm!)."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = tl.load(tile_rows_ptr + pid_m)
    if rows <= 0:
        return
    row0 = tl.load(tile_row0_ptr + pid_m).to(tl.int64)
    eid = tl.load(tile_eid_ptr + pid_m).to(tl.int64)

    rm = tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    m_mask = rm < rows
    n_mask = rn < N
    rk = tl.arange(0, BK)

    a_base = a_ptr + (row0 + rm[:, None]) * K
    b_base = b_ptr + eid * stride_be + rn[None, :].to(tl.int64) * stride_bn
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + rk
        km = kk < K
        a = tl.load(a_base + kk[None, :], mask=m_mask[:, None] & km[None, :], other=0.0)
        b = tl.load(b_base + kk[:, None].to(tl.int64) * stride_bk, mask=n_mask[None, :] & km[:, None], other=0.0)
        acc = tl.dot(a, b, acc=acc)
    out = acc * SCALE
    tl.store(c_ptr + (row0 + rm[:, None]) * N + rn[None, :], out.to(tl.bfloat16), mask=m_mask[:, None] & n_mask[None, :])


def grouped_bf16_gemm_triton(
    a: torch.Tensor,       # [T_cat, K] bf16
    b: torch.Tensor,       # [E, K, N] bf16 (arbitrary stride_bk, stride_bn!)
    offsets: torch.Tensor, # [E] int32
    scale: float = 1.0,
    tile_plan=None,
) -> torch.Tensor:
    T_cat, K = a.shape
    E, Kb, N = b.shape
    assert K == Kb
    mean_me = T_cat / max(E, 1)
    BM = 64 if mean_me < 96 else 128
    BN = 16 if N <= 16 else (32 if N <= 32 else (64 if N <= 64 else 128))
    BK = 16 if K <= 16 else (32 if K <= 32 else 64)
    if tile_plan is None:
        tile_eid, tile_row0, tile_rows, max_tiles = build_gpu_tile_plan(offsets, T_cat, BM)
    else:
        tile_eid, tile_row0, tile_rows, max_tiles, BM = tile_plan
    out = torch.empty((T_cat, N), dtype=torch.bfloat16, device=a.device)
    grid = (max_tiles, triton.cdiv(N, BN))
    _grouped_bf16_gemm_kernel[grid](
        a.contiguous(), b, out,
        tile_eid, tile_row0, tile_rows,
        N, K, b.stride(0), b.stride(1), b.stride(2),
        float(scale), BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _grouped_bf16_wgrad_small_kernel(
    x_ptr, dy_ptr, dw_ptr, offsets_ptr,
    K, N, SCALE,
    BK: tl.constexpr, BN: tl.constexpr, BM: tl.constexpr,
):
    """Fast single-launch BF16 wgrad for small-r LoRA (dA [E,K,r] or dB [E,r,N])."""
    pid_k = tl.program_id(0)
    pid_n = tl.program_id(1)
    eid = tl.program_id(2)
    m_end = tl.load(offsets_ptr + eid)
    m_start = 0 if eid == 0 else tl.load(offsets_ptr + eid - 1)
    cnt = m_end - m_start

    rk = pid_k * BK + tl.arange(0, BK)
    rn = pid_n * BN + tl.arange(0, BN)
    km = rk < K
    nm = rn < N
    acc = tl.zeros((BK, BN), dtype=tl.float32)
    if cnt > 0:
        rm = tl.arange(0, BM)
        for m0 in range(0, cnt, BM):
            m_idx = (m_start + m0 + rm).to(tl.int64)
            mm = (m0 + rm) < cnt
            x = tl.load(x_ptr + m_idx[:, None] * K + rk[None, :], mask=mm[:, None] & km[None, :], other=0.0)
            dy = tl.load(dy_ptr + m_idx[:, None] * N + rn[None, :], mask=mm[:, None] & nm[None, :], other=0.0)
            acc = tl.dot(tl.trans(x), dy, acc=acc)
    out = acc * SCALE
    tl.store(dw_ptr + eid.to(tl.int64) * (K * N) + rk[:, None].to(tl.int64) * N + rn[None, :], out.to(tl.bfloat16), mask=km[:, None] & nm[None, :])


def grouped_bf16_wgrad_triton(
    x: torch.Tensor,
    dy: torch.Tensor,
    offsets: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    T_cat, K = x.shape
    N = dy.shape[1]
    E = offsets.shape[0]
    BK = 16 if K <= 16 else (32 if K <= 32 else 64)
    BN = 16 if N <= 16 else (32 if N <= 32 else 64)
    BM = 64
    dw = torch.empty((E, K, N), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(K, BK), triton.cdiv(N, BN), E)
    _grouped_bf16_wgrad_small_kernel[grid](
        x.contiguous(), dy.contiguous(), dw, offsets, K, N, float(scale),
        BK=BK, BN=BN, BM=BM, num_warps=4, num_stages=2,
    )
    return dw
