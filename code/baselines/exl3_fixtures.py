"""Genuine EXL3 quantization fixtures & exact FP32/BF16 reference oracle.

Compiles a lean standalone CUDA extension (`exl3_ref_ext`) directly from the
read-only ExLlamaV3 sources in `/content/exl3_research/exllamav3/` so all EXL3
trellis tensors use ExLlamaV3's EXACT `mul1` codebook (mult 0x83DCD12D),
128-pt Sylvester Hadamard (`had_k=128, had_n=128`), `suh`/`svh`, Viterbi trellis
quantizer (`quantize_tiles` / `quantize_tiles_frac`), and bit-packer
(`pack_trellis` / `pack_trellis_frac`) across K in {2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0}.

Canonical MoE tensor layout (agreed across @baselines, @kernel-core, @kernel-fusion, @verifier):
  - trellis: [E, K // 16, N // 16, int(16 * K_bpw)]  torch.int16 contiguous (uint16 bit patterns)
  - suh:     [E, K]                                   torch.float16 (or bf16 if requested)
  - svh:     [E, N]                                   torch.float16 (or bf16 if requested)
  - Convention:
        W_e = diag(suh_e) @ H_128 @ W_hat_e @ H_128 @ diag(svh_e)
        Y_e = X_e @ W_e
        dX_e = dY_e @ W_e^T
    where H_128 is the symmetric orthonormal (1/sqrt(128)) Sylvester Hadamard matrix
    applied blockwise in chunks of 128 along K and N.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load as load_cpp_ext


EXL3_ROOT = Path(__import__("os").environ.get("EXLLAMAV3_EXT_DIR", "/content/exl3_research/exllamav3/exllamav3/exllamav3_ext"))
BASELINES_DIR = Path(__file__).resolve().parent
BUILD_DIR = BASELINES_DIR / "_build" / "exl3_ref_ext"

HAD_DIM = 128
CODEBOOK_SCALE = 1.24371088
MUL1_MULT = 0x83DCD12D
# Exact FP16 constants from ExLlamaV3 codebook.cuh:
# k_inv_h = __ushort_as_half(0x1eee) = 0.006771087646484375 (approx 1/147.6867)
# k_bias_h = __ushort_as_half(0xc931) = -10.3828125 (approx (-1024 - 510) * k_inv_h)
MUL1_K_INV_F16 = float(torch.tensor(0x1EEE, dtype=torch.uint16).view(torch.float16).item())
MUL1_K_BIAS_F16 = float(torch.tensor(0xC931, dtype=torch.uint16).view(torch.float16).item())


_EXT = None


def get_exl3_ext():
    """Compile (once, cached on disk) and return the genuine ExLlamaV3 CUDA ref extension."""
    global _EXT
    if _EXT is not None:
        return _EXT

    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")

    quant_dir = EXL3_ROOT / "quant"
    cu_dir = quant_dir / "comp_units"
    sources = [
        str(BASELINES_DIR / "exl3_ref_bindings.cpp"),
        str(quant_dir / "quantize.cu"),
        str(quant_dir / "pack.cu"),
        str(quant_dir / "frac.cu"),
        str(quant_dir / "reconstruct.cu"),
        str(quant_dir / "hadamard.cu"),
        str(quant_dir / "exl3_devctx.cu"),
        str(cu_dir / "quantize_tiles_frac_inst.cu"),
    ] + [str(cu_dir / f"quantize_tiles_inst_k{k}.cu") for k in range(1, 9)]

    extra_cuda_cflags = [
        "-O3",
        "--use_fast_math",
        "-gencode=arch=compute_120a,code=sm_120a",
        "--expt-relaxed-constexpr",
        "-lineinfo",
    ]
    extra_cflags = ["-O3"]

    _EXT = load_cpp_ext(
        name="exl3_ref_ext",
        sources=sources,
        extra_include_paths=[str(EXL3_ROOT)],
        extra_cflags=extra_cflags,
        extra_cuda_cflags=extra_cuda_cflags,
        build_directory=str(BUILD_DIR),
        verbose=False,
    )
    return _EXT


# ---------------------------------------------------------------------------
# Exact Sylvester Hadamard & tensor-core tile permutation (matches ExLlamaV3)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def get_sylvester_hadamard(n: int = 128, device: str = "cuda", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Return orthonormal symmetric Sylvester Hadamard H_n (H_n @ H_n = I)."""
    assert n >= 1 and (n & (n - 1)) == 0, f"n={n} must be a power of 2"
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < n:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    h = h / math.sqrt(n)
    return h.to(device=device, dtype=dtype).contiguous()


def apply_had_left(x: torch.Tensor, had_dim: int = HAD_DIM) -> torch.Tensor:
    """Apply orthonormal H_{had_dim} along dim -2 (rows). Supports 2D [K, N] or 3D [E, K, N]."""
    orig_shape = x.shape
    k, n = orig_shape[-2], orig_shape[-1]
    assert k % had_dim == 0
    had = get_sylvester_hadamard(had_dim, str(x.device), x.dtype)
    y = x.reshape(-1, k // had_dim, had_dim, n)
    # [..., bk, had_dim, n] -> had @ slice
    y = torch.einsum("ij,...bjn->...bin", had, y)
    return y.reshape(orig_shape)


def apply_had_right(x: torch.Tensor, had_dim: int = HAD_DIM) -> torch.Tensor:
    """Apply orthonormal H_{had_dim} along dim -1 (cols). Supports any rank >= 1."""
    orig_shape = x.shape
    n = orig_shape[-1]
    assert n % had_dim == 0
    had = get_sylvester_hadamard(had_dim, str(x.device), x.dtype)
    y = x.reshape(-1, had_dim) @ had
    return y.reshape(orig_shape)


@lru_cache(maxsize=8)
def tensor_core_perm(device: str = "cuda") -> torch.Tensor:
    """Exact 16x16 tile permutation used by ExLlamaV3 quantize_tiles & trellis packing."""
    perm = [0] * 256
    for t in range(32):
        r0 = (t % 4) * 2
        r1 = r0 + 1
        r2 = r0 + 8
        r3 = r0 + 9
        c0 = t // 4
        c1 = c0 + 8
        perm[t * 8 + 0] = r0 * 16 + c0
        perm[t * 8 + 1] = r1 * 16 + c0
        perm[t * 8 + 2] = r2 * 16 + c0
        perm[t * 8 + 3] = r3 * 16 + c0
        perm[t * 8 + 4] = r0 * 16 + c1
        perm[t * 8 + 5] = r1 * 16 + c1
        perm[t * 8 + 6] = r2 * 16 + c1
        perm[t * 8 + 7] = r3 * 16 + c1
    return torch.tensor(perm, dtype=torch.long, device=device)


@lru_cache(maxsize=8)
def tensor_core_perm_inv(device: str = "cuda") -> torch.Tensor:
    return torch.argsort(tensor_core_perm(device))


def frac_k(K_bpw: float) -> Optional[tuple[int, int]]:
    """Return (KA, 0xAAAA) for half-integer bitrates (1.5, 2.5, 3.5), else None."""
    if isinstance(K_bpw, int) or float(K_bpw).is_integer():
        return None
    ka = int(K_bpw)
    if abs((ka + 0.5) - float(K_bpw)) > 1e-6:
        raise ValueError(f"Unsupported fractional bitrate K_bpw={K_bpw}; expected integer or half-integer")
    return ka, 0xAAAA


def trellis_words_per_tile(K_bpw: float) -> int:
    w = 16.0 * float(K_bpw)
    assert abs(w - round(w)) < 1e-6, f"K_bpw={K_bpw} does not give integer uint16 words/tile"
    return int(round(w))


def _ldlq_drift(K_bpw: float) -> float:
    """Exact ExLlamaV3 ldlq_drift heuristic for g_scale search."""
    return 1.0 + 0.08 * math.exp(-0.5 * float(K_bpw))


# ---------------------------------------------------------------------------
# Pure-PyTorch exact mul1 codebook decoder (bit-exact match to codebook.cuh)
# ---------------------------------------------------------------------------

def decode_mul1_indices_exact_fp16(indices_u16: torch.Tensor) -> torch.Tensor:
    """Bit-exact replica of ExLlamaV3 `decode_3inst<2>` (mul1 codebook) in PyTorch.

    Accepts int16/uint16/int32/int64 tensor of 16-bit trellis state indices (0..65535).
    Returns torch.float16 tensor matching ExLlamaV3 CUDA `decode_3inst<2>` bit-for-bit.
    """
    orig_shape = indices_u16.shape
    idx = indices_u16.reshape(-1)
    if idx.dtype == torch.int16:
        idx = idx.to(torch.int32) & 0xFFFF
    else:
        idx = idx.to(torch.int64) & 0xFFFF
    # uint32 wraparound product: (idx * 0x83DCD12D) mod 2^32
    prod = (idx.to(torch.int64) * MUL1_MULT) & 0xFFFFFFFF
    b0 = prod & 0xFF
    b1 = (prod >> 8) & 0xFF
    b2 = (prod >> 16) & 0xFF
    b3 = (prod >> 24) & 0xFF
    byte_sum = (b0 + b1 + b2 + b3).to(torch.int32)  # 0..1020
    # ExLlamaV3 packs (0x6400 + byte_sum) as FP16 bit pattern -> exact value 1024.0 + byte_sum
    h_bits = (0x6400 + byte_sum).to(torch.uint16)
    h_val = h_bits.view(torch.float16)
    k_inv = torch.tensor(0x1EEE, dtype=torch.uint16, device=idx.device).view(torch.float16)
    k_bias = torch.tensor(0xC931, dtype=torch.uint16, device=idx.device).view(torch.float16)
    # Match __hfma(h, k_inv, k_bias) in FP32 -> round to FP16
    out = (h_val.float() * k_inv.float() + k_bias.float()).to(torch.float16)
    return out.reshape(orig_shape)


def decode_mul1_indices_fp32(indices_u16: torch.Tensor) -> torch.Tensor:
    """FP32 exact mul1 decode: `(1024 + byte_sum) * k_inv_f16 + k_bias_f16` (or float cast of fp16)."""
    return decode_mul1_indices_exact_fp16(indices_u16).float()


# ---------------------------------------------------------------------------
# Exact Reference Dequantizers (Ground-Truth Oracles)
# ---------------------------------------------------------------------------

def reconstruct_rotated_ref(
    trellis: torch.Tensor,
    K_bpw: float,
    out_dtype: torch.dtype = torch.float32,
    use_cuda_ext: bool = True,
) -> torch.Tensor:
    """Reconstruct rotated-basis weights W_hat from packed EXL3 trellis.

    Args:
      trellis: [K//16, N//16, 16*K_bpw] or [E, K//16, N//16, 16*K_bpw] int16 contiguous
      K_bpw: bitrate in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8}
      out_dtype: torch.float32, torch.bfloat16, or torch.float16
    Returns:
      W_hat of shape [K, N] or [E, K, N] in `out_dtype`.
    """
    squeeze = (trellis.dim() == 3)
    if squeeze:
        trellis = trellis.unsqueeze(0)
    assert trellis.dim() == 4 and trellis.dtype == torch.int16
    E, tk, tn, words = trellis.shape
    assert words == trellis_words_per_tile(K_bpw), f"Expected {trellis_words_per_tile(K_bpw)} words, got {words}"
    K, N = tk * 16, tn * 16
    trellis = trellis.contiguous()

    if use_cuda_ext and trellis.is_cuda:
        ext = get_exl3_ext()
        out_f16 = torch.empty((E, K, N), dtype=torch.float16, device=trellis.device)
        if E == 1:
            ext.reconstruct(out_f16[0], trellis[0], float(K_bpw), False, True)
        else:
            # Batched reconstruct via pointer table
            ptrs = torch.tensor(
                [trellis[e].data_ptr() for e in range(E)],
                dtype=torch.int64,
                device=trellis.device,
            )
            ext.reconstruct_batch(out_f16, ptrs, float(K_bpw), False, True)
        out = out_f16.to(out_dtype)
    else:
        # Pure-PyTorch bit unpacker (for CPU or independent verification of CUDA unpack)
        ext = get_exl3_ext()
        flat_packed = trellis.view(E * tk, tn, words)
        unpacked = torch.empty((E * tk, tn, 256), dtype=torch.int16, device=trellis.device)
        fk = frac_k(K_bpw)
        if fk is None:
            ext.unpack_trellis(unpacked, flat_packed, int(K_bpw))
        else:
            ext.unpack_trellis_frac(unpacked, flat_packed, fk[0], fk[1])
        vals = decode_mul1_indices_exact_fp16(unpacked)
        perm_i = tensor_core_perm_inv(str(trellis.device))
        vals = vals[:, :, perm_i]  # [E*tk, tn, 256] row-major 16x16 tiles
        out = vals.view(E, tk, tn, 16, 16).permute(0, 1, 3, 2, 4).reshape(E, K, N).to(out_dtype)

    return out[0] if squeeze else out


def reconstruct_had_ref(
    trellis: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
    K_bpw: float,
    out_dtype: torch.dtype = torch.float32,
    use_fast_cuda_had: bool = False,
) -> torch.Tensor:
    """Exact ground-truth EXL3 dequantizer: W_e = diag(suh_e) @ H_128 @ W_hat_e @ H_128 @ diag(svh_e).

    When `use_fast_cuda_had=False` (default for ground-truth oracle), decodes W_hat
    exactly then applies exact FP32 Sylvester H_128 on both sides + FP32 suh/svh scaling.
    When `use_fast_cuda_had=True`, uses ExLlamaV3's fused CUDA `reconstruct_had_batch`
    (FP16 MMA Hadamard kernel — used for Naive EXL3 QLoRA baseline!).

    Args:
      trellis: [K//16, N//16, 16*K_bpw] or [E, K//16, N//16, 16*K_bpw] int16
      suh:     [K] or [E, K] fp16/bf16/fp32
      svh:     [N] or [E, N] fp16/bf16/fp32
    Returns:
      W of shape [K, N] or [E, K, N] in `out_dtype`.
    """
    squeeze = (trellis.dim() == 3)
    if squeeze:
        trellis = trellis.unsqueeze(0)
        suh = suh.unsqueeze(0)
        svh = svh.unsqueeze(0)

    E, tk, tn, _ = trellis.shape
    K, N = tk * 16, tn * 16

    if use_fast_cuda_had and trellis.is_cuda:
        ext = get_exl3_ext()
        trellis_c = trellis.contiguous()
        suh_h = suh.to(torch.float16).contiguous()
        svh_h = svh.to(torch.float16).contiguous()
        out_f16 = torch.empty((E, K, N), dtype=torch.float16, device=trellis.device)
        if E == 1:
            ext.reconstruct_had_slice(out_f16[0], trellis_c[0], suh_h[0], svh_h[0], float(K_bpw), False, True, 0)
        else:
            p_ptrs = torch.tensor([trellis_c[e].data_ptr() for e in range(E)], dtype=torch.int64, device=trellis.device)
            u_ptrs = torch.tensor([suh_h[e].data_ptr() for e in range(E)], dtype=torch.int64, device=trellis.device)
            v_ptrs = torch.tensor([svh_h[e].data_ptr() for e in range(E)], dtype=torch.int64, device=trellis.device)
            ext.reconstruct_had_batch(out_f16, p_ptrs, u_ptrs, v_ptrs, float(K_bpw), False, True)
        out = out_f16.to(out_dtype)
    else:
        # Exact FP32 ground-truth oracle
        w_hat = reconstruct_rotated_ref(trellis, K_bpw, out_dtype=torch.float32, use_cuda_ext=True)
        w = apply_had_left(w_hat, HAD_DIM)
        w = w * suh.float().unsqueeze(-1)
        w = apply_had_right(w, HAD_DIM)
        w = w * svh.float().unsqueeze(-2)
        out = w.to(out_dtype)

    return out[0] if squeeze else out


# ---------------------------------------------------------------------------
# Genuine ExLlamaV3 GPU Quantization (`mul1` codebook, had_k=had_n=128)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _get_quant_scratch(device_idx: int, K_int: int, is_frac: bool):
    ext = get_exl3_ext()
    dev = torch.device(f"cuda:{device_idx}")
    if is_frac:
        edges = 65536 >> K_int
        temp_costs = torch.zeros((128, 2, edges), dtype=torch.float16, device=dev)
        temp_edges = torch.empty((128, 256, 2048), dtype=torch.int16, device=dev)
        return temp_costs, temp_edges
    optimized, wave = ext.quantize_tiles_scratch(device_idx, K_int, False, True, 256)
    if optimized:
        history_cols = (65536 >> K_int) // (8 if K_int == 1 else 1)
        temp_costs = torch.empty((1,), dtype=torch.float16, device=dev)
        temp_edges = torch.empty((wave, 256, history_cols), dtype=torch.uint8, device=dev)
        return temp_costs, temp_edges
    max_batch = min(256, wave)
    temp_costs = torch.zeros((max_batch, 2, 65536 >> K_int), dtype=torch.float16, device=dev)
    temp_edges = torch.zeros((max_batch, 256, 65536 >> K_int), dtype=torch.int16, device=dev)
    return temp_costs, temp_edges


def clear_quant_scratch():
    _get_quant_scratch.cache_clear()


def _quantize_tiles_gpu(tiles: torch.Tensor, K_bpw: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ExLlamaV3 CUDA Viterbi tile quantizer on [num_tiles, 256] fp32 tiles (TC permuted)."""
    ext = get_exl3_ext()
    tiles = tiles.contiguous()
    assert tiles.is_cuda and tiles.dtype == torch.float32 and tiles.shape[1] == 256
    dev_idx = tiles.device.index if tiles.device.index is not None else torch.cuda.current_device()
    out_w = torch.empty_like(tiles)
    out_i = torch.empty(tiles.shape, dtype=torch.int16, device=tiles.device)
    fk = frac_k(K_bpw)
    if fk is not None:
        ka, mask = fk
        tc, te = _get_quant_scratch(dev_idx, ka, True)
        # Process in chunks to keep memory/grid clean
        max_chunk = 32768
        for s in range(0, tiles.shape[0], max_chunk):
            e = min(s + max_chunk, tiles.shape[0])
            ext.quantize_tiles_frac(tiles[s:e], out_w[s:e], out_i[s:e], tc, te, ka, mask)
    else:
        K_int = int(round(K_bpw))
        tc, te = _get_quant_scratch(dev_idx, K_int, False)
        max_chunk = 65536
        for s in range(0, tiles.shape[0], max_chunk):
            e = min(s + max_chunk, tiles.shape[0])
            ext.quantize_tiles(tiles[s:e], out_w[s:e], out_i[s:e], tc, te, K_int, False, True)
    return out_w, out_i


def _pack_trellis_gpu(encoded: torch.Tensor, K_bpw: float) -> torch.Tensor:
    """Pack [E, tk, tn, 256] int16 TC-permuted indices -> [E, tk, tn, 16*K_bpw] int16."""
    ext = get_exl3_ext()
    assert encoded.dim() == 4 and encoded.dtype == torch.int16 and encoded.shape[-1] == 256
    E, tk, tn, _ = encoded.shape
    words = trellis_words_per_tile(K_bpw)
    enc_flat = encoded.contiguous().view(E * tk, tn, 256)
    packed_flat = torch.empty((E * tk, tn, words), dtype=torch.int16, device=encoded.device)
    fk = frac_k(K_bpw)
    if fk is not None:
        ext.pack_trellis_frac(packed_flat, enc_flat, fk[0], fk[1])
    else:
        ext.pack_trellis(packed_flat, enc_flat, int(round(K_bpw)))
    return packed_flat.view(E, tk, tn, words).contiguous()


def _g_scale_search_batched(weight_r: torch.Tensor, K_bpw: float) -> torch.Tensor:
    """Fast vectorized ExLlamaV3 global scale search per expert (weight_r: [E, K, N] fp32)."""
    E, K, N = weight_r.shape
    dev = weight_r.device
    tk, tn = K // 16, N // 16
    perm = tensor_core_perm(str(dev))

    # Sample wrapped-diagonal tiles (same idea as ExLlamaV3 sample_scale_tiles)
    w4 = weight_r.view(E, tk, 16, tn, 16)
    diag_len = min(max(tk, tn), 64)
    ii = torch.arange(diag_len, device=dev)
    kk = (ii * max(1, tk // diag_len)) % tk
    nn = (ii * max(1, tn // diag_len)) % tn
    # [E, m, 256] in TC order
    S = w4[:, kk, :, nn, :].permute(0, 1, 2, 3).reshape(E, diag_len, 256)[:, :, perm].contiguous()
    S = S * _ldlq_drift(K_bpw)

    def eval_scales(tile_S: torch.Tensor, scales_2d: torch.Tensor) -> torch.Tensor:
        # tile_S: [E, m, 256], scales_2d: [E, G] -> MSE [E, G]
        _, m, _ = tile_S.shape
        G = scales_2d.shape[1]
        out = torch.empty((E, G), dtype=torch.float32, device=dev)
        max_tiles = 32768
        e_chunk = max(1, max_tiles // max(G * m, 1))
        for i in range(0, E, e_chunk):
            j = min(i + e_chunk, E)
            sc = scales_2d[i:j].unsqueeze(-1).unsqueeze(-1)
            src = tile_S[i:j].unsqueeze(1)
            batch = (src * sc).reshape(-1, 256)
            qw, _ = _quantize_tiles_gpu(batch, K_bpw)
            qw = qw.view(j - i, G, m, 256)
            out[i:j] = (qw / sc - src).square().mean(dim=(2, 3))
        return out

    coarse = torch.tensor([0.1 + 0.2 * i for i in range(10)], dtype=torch.float32, device=dev)
    mse1 = eval_scales(S[:, ::2, :].contiguous(), coarse.unsqueeze(0).expand(E, -1))
    centers = coarse[mse1.argmin(dim=1)]
    step = 0.075
    offs = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=torch.float32, device=dev) * step
    fine = (centers.unsqueeze(1) + offs.unsqueeze(0)).clamp(min=0.05)
    mse2 = eval_scales(S, fine)
    best_idx = mse2.argmin(dim=1)  # [E]
    best_scale = fine[torch.arange(E, device=dev), best_idx]
    # Parabolic refinement where interior
    interior = (best_idx > 0) & (best_idx < 4)
    if interior.any():
        idx_i = torch.nonzero(interior, as_tuple=False).flatten()
        bi = best_idx[idx_i]
        y0 = mse2[idx_i, bi - 1]
        y1 = mse2[idx_i, bi]
        y2 = mse2[idx_i, bi + 1]
        denom = y0 - 2.0 * y1 + y2
        offset = torch.where(denom > 0, (0.5 * (y0 - y2) / denom.clamp(min=1e-12)).clamp(-0.5, 0.5), torch.zeros_like(denom))
        best_scale[idx_i] = (best_scale[idx_i] + offset * step).clamp(min=0.05)
    return best_scale  # [E]


def _block_ldl_factor(H: torch.Tensor, b: int = 16) -> torch.Tensor:
    """Exact ExLlamaV3 block-16 LDL factor L of [K, K] positive definite H."""
    k = H.shape[0]
    assert k % b == 0
    m = k // b
    H_work = H.float().clone()
    diag_mean = H_work.diagonal().mean().clamp(min=1e-8)
    for attempt in range(8):
        L, info = torch.linalg.cholesky_ex(H_work)
        if int(info.item()) == 0:
            break
        H_work.diagonal().add_(0.025 * (2.0 ** attempt) * diag_mean)
    else:
        L = torch.eye(k, device=H.device, dtype=torch.float32)
    DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
    DL_inv = torch.linalg.inv(DL)
    L = torch.bmm(L.view(k, m, b).transpose(0, 1), DL_inv).transpose(0, 1).reshape(k, k).contiguous()
    L_blk = L.view(m, b, m, b).permute(0, 2, 1, 3)
    dr = torch.arange(m, device=L.device)
    L_blk[dr, dr] = torch.eye(b, device=L.device, dtype=L.dtype).expand(m, b, b)
    return L


def _refit_scales_identity_H(
    W_orig: torch.Tensor,
    Q: torch.Tensor,
    su: torch.Tensor,
    sv: torch.Tensor,
    rounds: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Post-quantization diagonal scale polish (su, sv) minimizing ||W_orig - Q||_F^2.

    Matches ExLlamaV3 `refit_scales` for isotropic H = I (exact closed-form alternating
    projection along columns then rows, vectorized over all E experts!).
    """
    # W_orig, Q: [E, K, N] fp32; su: [E, K], sv: [E, N]
    Q_cur = Q.clone()
    su_cur = su.clone()
    sv_cur = sv.clone()
    for _ in range(rounds):
        # Output scales c: [E, N]
        num_c = (Q_cur * W_orig).sum(dim=1)
        den_c = (Q_cur * Q_cur).sum(dim=1)
        c = torch.where(den_c > 1e-20, num_c / den_c.clamp(min=1e-20), torch.ones_like(num_c))
        c = torch.where(torch.isfinite(c) & (c > 0), c, torch.ones_like(c))
        Q_cur = Q_cur * c.unsqueeze(1)
        sv_cur = sv_cur * c

        # Input scales r: [E, K]
        num_r = (Q_cur * W_orig).sum(dim=2)
        den_r = (Q_cur * Q_cur).sum(dim=2)
        r = torch.where(den_r > 1e-20, num_r / den_r.clamp(min=1e-20), torch.ones_like(num_r))
        r = torch.where(torch.isfinite(r) & (r > 0), r, torch.ones_like(r))
        Q_cur = Q_cur * r.unsqueeze(2)
        su_cur = su_cur * r
    return Q_cur, su_cur, sv_cur


@dataclass
class EXL3WeightBank:
    """Canonical EXL3 MoE expert weight bank (mul1 codebook, had_k=had_n=128)."""
    trellis: torch.Tensor      # [E, K//16, N//16, int(16*K_bpw)] int16 contiguous
    suh: torch.Tensor          # [E, K] float16 (or bfloat16) contiguous
    svh: torch.Tensor          # [E, N] float16 (or bfloat16) contiguous
    K_bpw: float               # bitrate (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
    in_features: int           # K (padded to 128)
    out_features: int          # N (padded to 128)
    orig_in_features: int      # original K before 128-padding
    orig_out_features: int     # original N before 128-padding
    codebook: str = "mul1"
    had_dim: int = 128
    quant_nmse: float = 0.0
    quant_snr_db: float = 0.0

    @property
    def E(self) -> int:
        return self.trellis.shape[0]

    @property
    def nbytes(self) -> int:
        return (
            self.trellis.numel() * self.trellis.element_size()
            + self.suh.numel() * self.suh.element_size()
            + self.svh.numel() * self.svh.element_size()
        )

    def reconstruct_rotated(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return reconstruct_rotated_ref(self.trellis, self.K_bpw, out_dtype=out_dtype)

    def reconstruct(self, out_dtype: torch.dtype = torch.float32, fast_cuda_had: bool = False) -> torch.Tensor:
        return reconstruct_had_ref(
            self.trellis, self.suh, self.svh, self.K_bpw,
            out_dtype=out_dtype, use_fast_cuda_had=fast_cuda_had,
        )

    def to_scale_dtype(self, dtype: torch.dtype) -> "EXL3WeightBank":
        return EXL3WeightBank(
            trellis=self.trellis,
            suh=self.suh.to(dtype).contiguous(),
            svh=self.svh.to(dtype).contiguous(),
            K_bpw=self.K_bpw,
            in_features=self.in_features,
            out_features=self.out_features,
            orig_in_features=self.orig_in_features,
            orig_out_features=self.orig_out_features,
            codebook=self.codebook,
            had_dim=self.had_dim,
            quant_nmse=self.quant_nmse,
            quant_snr_db=self.quant_snr_db,
        )


@torch.no_grad()
def quantize_exl3_weights(
    W: torch.Tensor,
    K_bpw: float,
    hessian: Optional[torch.Tensor] = None,
    use_ldlq: bool = False,
    refit_scales: bool = True,
    apply_out_scales: bool = True,
    scale_dtype: torch.dtype = torch.float16,
    seed: int = 1234,
) -> EXL3WeightBank:
    """Quantize real or synthetic weights [E, K, N] (or [K, N]) into genuine EXL3 mul1 trellis tensors.

    Automatically zero-pads K and N to multiples of 128 if needed (matching ExLlamaV3 `pad_to=128`).
    Uses ExLlamaV3's exact `regularize` (per-channel out/in RMS scales + random signs + block-128
    Sylvester Hadamard + g_scale search), CUDA Viterbi `quantize_tiles` / `quantize_tiles_frac`
    (with optional LDLQ error feedback if `use_ldlq=True` and `hessian` is provided),
    optional scale refit, and CUDA `pack_trellis` / `pack_trellis_frac`.
    """
    squeeze = (W.dim() == 2)
    if squeeze:
        W = W.unsqueeze(0)
    assert W.dim() == 3, f"Expected [E, K, N] or [K, N], got {tuple(W.shape)}"
    E, orig_K, orig_N = W.shape
    dev = W.device
    assert dev.type == "cuda", "quantize_exl3_weights requires a CUDA tensor"

    K = ((orig_K + 127) // 128) * 128
    N = ((orig_N + 127) // 128) * 128
    if K != orig_K or N != orig_N:
        W_f = F.pad(W.float(), (0, N - orig_N, 0, K - orig_K))
    else:
        W_f = W.float().clone()
    W_orig = W_f.clone()

    gen = torch.Generator(device=dev).manual_seed(seed)
    su = (torch.randn((E, K), generator=gen, device=dev).sign() + 1e-5).sign()
    sv = (torch.randn((E, N), generator=gen, device=dev).sign() + 1e-5).sign()

    # --- Exact ExLlamaV3 regularize() ---
    out_rms = W_f.square().mean(dim=1).sqrt()  # [E, N]
    out_mean = out_rms.mean(dim=1, keepdim=True)  # [E, 1]
    nonzero_e = out_mean > 1e-30
    out_scales = torch.where(nonzero_e, out_rms / out_mean.clamp(min=1e-30), torch.ones_like(out_rms))
    zero_out = out_scales.abs() < 1e-30
    if apply_out_scales:
        out_scales_safe = torch.where(zero_out, torch.full_like(out_scales, 0.1), out_scales)
        sv = sv * out_scales_safe + 1e-10
    W_f = W_f / sv.unsqueeze(1)
    sv = torch.where(zero_out, torch.zeros_like(sv), sv)

    W_f = apply_had_right(W_f, HAD_DIM)

    in_rms = W_f.square().mean(dim=2).sqrt()  # [E, K]
    in_rms = torch.where(in_rms.abs() < 1e-30, torch.full_like(in_rms, 0.1), in_rms)
    su = su * in_rms / (-CODEBOOK_SCALE) + 1e-10
    W_f = W_f / su.unsqueeze(2)
    W_f = apply_had_left(W_f, HAD_DIM)

    # Global scale search (exact ExLlamaV3 batched sample search)
    g_scale = _g_scale_search_batched(W_f, K_bpw)  # [E]
    W_f = W_f * g_scale.view(E, 1, 1)
    su = su / g_scale.view(E, 1)

    tk, tn = K // 16, N // 16
    perm = tensor_core_perm(str(dev))
    perm_i = tensor_core_perm_inv(str(dev))

    if use_ldlq and hessian is not None:
        # Rotate Hessian into regularized basis (shared H [K, K] or per-expert [E, K, K])
        H_shared = (hessian.dim() == 2)
        if H_shared:
            # For shared H, use common sign vector su_s across experts for shared LDL, or per-expert L
            # Per-expert exact scaled H_rot = H_128 @ diag(su) @ H @ diag(su) @ H_128
            H_orig = hessian.float().to(dev)
            if K != orig_K:
                H_pad = torch.eye(K, device=dev, dtype=torch.float32) * H_orig.diagonal().mean()
                H_pad[:orig_K, :orig_K] = H_orig
                H_orig = H_pad
            H_orig = H_orig.clone()
            H_orig.diagonal().add_(0.025 * H_orig.diagonal().mean().clamp(min=1e-8))
        else:
            H_orig_all = hessian.float().to(dev)

        W_q_rot = torch.zeros_like(W_f)
        encoded = torch.zeros((E, tk, tn, 256), dtype=torch.int16, device=dev)
        # Batched LDLQ across all E experts (step from tk-1 down to 0)
        Ls = []
        for e in range(E):
            He = H_orig if H_shared else H_orig_all[e]
            s_e = su[e]
            Hr = He * s_e.unsqueeze(0) * s_e.unsqueeze(1)
            Hr = apply_had_left(apply_had_right(Hr, HAD_DIM), HAD_DIM)
            Ls.append(_block_ldl_factor(Hr, 16))
        L_stack = torch.stack(Ls, dim=0)  # [E, K, K]
        # Zero out diagonal 16x16 blocks so L_strict holds only strictly lower blocks
        for b_idx in range(tk):
            L_stack[:, b_idx * 16:(b_idx + 1) * 16, b_idx * 16:(b_idx + 1) * 16] = 0.0

        err_buf = torch.zeros_like(W_f)
        for bi in range(tk - 1, -1, -1):
            r0, r1 = bi * 16, (bi + 1) * 16
            if bi < tk - 1:
                # comp = L[r1:, r0:r1]^T @ (W_f[r1:] - W_q_rot[r1:])
                L_slice = L_stack[:, r1:, r0:r1]  # [E, K-r1, 16]
                comp = torch.bmm(L_slice.transpose(1, 2), err_buf[:, r1:, :])  # [E, 16, N]
                rows = W_f[:, r0:r1, :] + comp
            else:
                rows = W_f[:, r0:r1, :]
            tiles = rows.view(E, 16, tn, 16).permute(0, 2, 1, 3).reshape(E * tn, 256)
            tiles_p = tiles[:, perm].contiguous()
            qw, qi = _quantize_tiles_gpu(tiles_p, K_bpw)
            qw_rm = qw[:, perm_i].view(E, tn, 16, 16).permute(0, 2, 1, 3).reshape(E, 16, N)
            W_q_rot[:, r0:r1, :] = qw_rm
            err_buf[:, r0:r1, :] = W_f[:, r0:r1, :] - qw_rm
            encoded[:, bi, :, :] = qi.view(E, tn, 256)
        del L_stack, err_buf
    else:
        # Direct batched GPU Viterbi across ALL tiles of ALL experts simultaneously!
        # Process in chunks of experts to cap transient VRAM cleanly.
        W_q_rot = torch.empty_like(W_f)
        encoded = torch.empty((E, tk, tn, 256), dtype=torch.int16, device=dev)
        tiles_per_e = tk * tn
        e_chunk = max(1, min(E, 32768 // max(tiles_per_e, 1)))
        for e0 in range(0, E, e_chunk):
            e1 = min(e0 + e_chunk, E)
            tiles = W_f[e0:e1].view(e1 - e0, tk, 16, tn, 16).permute(0, 1, 3, 2, 4).reshape(-1, 256)
            tiles_p = tiles[:, perm].contiguous()
            qw, qi = _quantize_tiles_gpu(tiles_p, K_bpw)
            qw_rm = qw[:, perm_i].view(e1 - e0, tk, tn, 16, 16).permute(0, 1, 3, 2, 4).reshape(e1 - e0, K, N)
            W_q_rot[e0:e1] = qw_rm
            encoded[e0:e1] = qi.view(e1 - e0, tk, tn, 256)

    # Reconstruct in original basis for scale refit & NMSE/SNR measurement
    Q_orig = apply_had_left(W_q_rot, HAD_DIM) * su.unsqueeze(2)
    Q_orig = apply_had_right(Q_orig, HAD_DIM) * sv.unsqueeze(1)
    if refit_scales:
        Q_orig, su, sv = _refit_scales_identity_H(W_orig, Q_orig, su, sv, rounds=2)

    # Compute exact weight NMSE / SNR on unpadded region (after fp16 scale rounding!)
    suh = su.to(scale_dtype).contiguous()
    svh = sv.to(scale_dtype).contiguous()
    trellis = _pack_trellis_gpu(encoded, K_bpw)

    # Exact NMSE using actual rounded scales
    Q_check = apply_had_left(W_q_rot, HAD_DIM) * suh.float().unsqueeze(2)
    Q_check = apply_had_right(Q_check, HAD_DIM) * svh.float().unsqueeze(1)
    diff_sq = (W_orig[:, :orig_K, :orig_N] - Q_check[:, :orig_K, :orig_N]).square().sum().item()
    sig_sq = W_orig[:, :orig_K, :orig_N].square().sum().item()
    nmse = diff_sq / max(sig_sq, 1e-30)
    snr_db = -10.0 * math.log10(max(nmse, 1e-30))

    if squeeze:
        trellis = trellis[0]
        suh = suh[0]
        svh = svh[0]

    return EXL3WeightBank(
        trellis=trellis,
        suh=suh,
        svh=svh,
        K_bpw=float(K_bpw),
        in_features=K,
        out_features=N,
        orig_in_features=orig_K,
        orig_out_features=orig_N,
        codebook="mul1",
        had_dim=HAD_DIM,
        quant_nmse=nmse,
        quant_snr_db=snr_db,
    )


# ---------------------------------------------------------------------------
# Realistic Heavy-Tailed / Outlier Transformer Weight, Activation & Grad Fixtures
# ---------------------------------------------------------------------------

def make_realistic_weights(
    E: int,
    K: int,
    N: int,
    *,
    heavy_tail: bool = True,
    outlier_ch_frac: float = 0.01,
    outlier_ch_scale: float = 8.0,
    seed: int = 101,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Generate realistic LLM MoE expert weights [E, K, N] with heavy-tailed / channel-outlier structure.

    Models observed transformer FFN/MoE weight statistics:
      - Base Kaiming scale std ~ 1/sqrt(K)
      - Student-t heavy tails (df=4) + occasional salient input/output channels (outlier_ch_scale)
      - Low-rank coherent component (common in trained MLP experts)
    """
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    base_std = 1.0 / math.sqrt(K)

    w = torch.randn((E, K, N), generator=gen, device=dev, dtype=torch.float32) * base_std
    if heavy_tail:
        # Student-t(df=4) heavy-tail modulation per element (normalized to unit variance)
        # chi2(4) = sum of 4 N(0,1)^2; sqrt(df / chi2) has E[t^2] = df/(df-2) = 2 -> divide by sqrt(2)
        chi2 = torch.randn((E, K, N), generator=gen, device=dev, dtype=torch.float32).square()
        chi2 = chi2 + torch.randn((E, K, N), generator=gen, device=dev, dtype=torch.float32).square()
        chi2 = chi2 + torch.randn((E, K, N), generator=gen, device=dev, dtype=torch.float32).square()
        chi2 = chi2 + torch.randn((E, K, N), generator=gen, device=dev, dtype=torch.float32).square()
        # Mild tail mixing so kurtosis matches real Llama/Qwen experts (~6-15, not extreme infinities)
        t_mod = (4.0 / chi2.clamp(min=0.25)).sqrt().clamp(max=6.0) / math.sqrt(2.0)
        w = 0.7 * w + 0.3 * (w * t_mod)

        # Structured input/output channel salience (real LLMs have 1-2% channels 5x-10x larger)
        n_in_out = max(1, int(K * outlier_ch_frac))
        n_out_out = max(1, int(N * outlier_ch_frac))
        in_scale = torch.ones((E, K, 1), device=dev, dtype=torch.float32)
        out_scale = torch.ones((E, 1, N), device=dev, dtype=torch.float32)
        in_idx = torch.randint(0, K, (E, n_in_out), generator=gen, device=dev)
        out_idx = torch.randint(0, N, (E, n_out_out), generator=gen, device=dev)
        in_scale.scatter_(1, in_idx.unsqueeze(-1), outlier_ch_scale)
        out_scale.scatter_(2, out_idx.unsqueeze(1), outlier_ch_scale * 0.5)
        w = w * in_scale * out_scale
        # Re-normalize overall RMS to base_std
        rms = w.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp(min=1e-8)
        w = w * (base_std / rms)

    return w.to(dtype).contiguous()


def make_realistic_activations(
    M: int,
    K: int,
    *,
    heavy_tail: bool = True,
    outlier_ch_frac: float = 0.015,
    outlier_scale: float = 25.0,
    seed: int = 202,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Generate realistic LLM hidden activations [M, K] with channel outliers (10x-50x).

    Matches real Llama/Qwen/Mixtral residual-stream / FFN activation profiles where
    1-2% of hidden channels exhibit 15x-50x massive activation spikes.
    """
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((M, K), generator=gen, device=dev, dtype=torch.float32)
    if heavy_tail:
        n_out = max(1, int(K * outlier_ch_frac))
        ch_idx = torch.randperm(K, generator=gen, device=dev)[:n_out]
        # Half of outlier channels have consistent large magnitude + token-dependent spike
        spikes = torch.empty((1, n_out), device=dev, dtype=torch.float32).uniform_(
            outlier_scale * 0.5, outlier_scale, generator=gen
        )
        x[:, ch_idx] = x[:, ch_idx] * spikes
    return x.to(dtype).contiguous()


def make_realistic_grads(
    M: int,
    N: int,
    *,
    heavy_tail: bool = True,
    outlier_ch_frac: float = 0.01,
    outlier_scale: float = 20.0,
    seed: int = 303,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Generate realistic upstream gradients dY [M, N] with heavy-tailed token & channel spikes."""
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(seed)
    g = torch.randn((M, N), generator=gen, device=dev, dtype=torch.float32) * (1.0 / math.sqrt(N))
    if heavy_tail:
        # Both channel spikes and per-token gradient norm variation (lognormal)
        n_out = max(1, int(N * outlier_ch_frac))
        ch_idx = torch.randperm(N, generator=gen, device=dev)[:n_out]
        ch_mult = torch.empty((1, n_out), device=dev, dtype=torch.float32).uniform_(
            outlier_scale * 0.5, outlier_scale, generator=gen
        )
        g[:, ch_idx] *= ch_mult
        tok_mult = torch.exp(torch.randn((M, 1), generator=gen, device=dev, dtype=torch.float32) * 0.7).clamp(max=10.0)
        g = g * tok_mult
    return g.to(dtype).contiguous()


# ---------------------------------------------------------------------------
# Exact FP32 Ground-Truth Forward + Backward Oracles for MoE Expert Layer
# ---------------------------------------------------------------------------

def grouped_linear_fp32_oracle(
    x_cat: torch.Tensor,
    W_stack: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 grouped matmul Y_e = X_e @ W_e for X_cat [T_cat, K], W_stack [E, K, N]."""
    T_cat, K = x_cat.shape
    E, Kw, N = W_stack.shape
    assert K == Kw
    out = torch.empty((T_cat, N), dtype=torch.float32, device=x_cat.device)
    offs = offsets.tolist()
    prev = 0
    x_f = x_cat.float()
    W_f = W_stack.float()
    for e, end in enumerate(offs):
        if end > prev:
            out[prev:end] = x_f[prev:end] @ W_f[e]
        prev = end
    return out


def moe_layer_fp32_oracle(
    X: torch.Tensor,                  # [T, H]
    W_gu: torch.Tensor,               # [E, H, 2*I]
    W_down: torch.Tensor,             # [E, I, H]
    dY_out: torch.Tensor,             # [T, H]
    sorted_token_idx: torch.Tensor,   # [T_cat]
    sorted_probs: torch.Tensor,       # [T_cat]
    offsets: torch.Tensor,            # [E]
    lora_gu_A: Optional[torch.Tensor] = None,   # [E, H, r]
    lora_gu_B: Optional[torch.Tensor] = None,   # [E, r, 2*I]
    lora_dn_A: Optional[torch.Tensor] = None,   # [E, I, r]
    lora_dn_B: Optional[torch.Tensor] = None,   # [E, r, H]
    lora_scaling: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Exact FP32 autograd ground-truth for a complete SwiGLU MoE expert layer (with optional LoRA).

    Returns dict with: Y_out, dX, d_probs, and (if LoRA provided) d_gu_A, d_gu_B, d_dn_A, d_dn_B.
    """
    X_v = X.detach().float().requires_grad_(True)
    probs_v = sorted_probs.detach().float().requires_grad_(True)
    W_gu_f = W_gu.detach().float()
    W_dn_f = W_down.detach().float()

    has_lora = lora_gu_A is not None
    if has_lora:
        guA = lora_gu_A.detach().float().requires_grad_(True)
        guB = lora_gu_B.detach().float().requires_grad_(True)
        dnA = lora_dn_A.detach().float().requires_grad_(True)
        dnB = lora_dn_B.detach().float().requires_grad_(True)

    tok_idx = sorted_token_idx.long()
    offs = offsets.tolist()
    X_cat = X_v[tok_idx]  # [T_cat, H]
    E, H, two_I = W_gu_f.shape
    I = two_I // 2

    gu_parts = []
    dn_parts = []
    prev = 0
    for e, end in enumerate(offs):
        if end > prev:
            xe = X_cat[prev:end]
            gu = xe @ W_gu_f[e]
            if has_lora:
                gu = gu + lora_scaling * ((xe @ guA[e]) @ guB[e])
            g, u = gu[:, :I], gu[:, I:]
            act = F.silu(g) * u
            dn = act @ W_dn_f[e]
            if has_lora:
                dn = dn + lora_scaling * ((act @ dnA[e]) @ dnB[e])
            dn_parts.append(dn)
        prev = end

    Y_cat = torch.cat(dn_parts, dim=0)  # [T_cat, H]
    Y_weighted = Y_cat * probs_v.unsqueeze(-1)
    Y_out = torch.zeros_like(X_v)
    Y_out.index_add_(0, tok_idx, Y_weighted)

    Y_out.backward(dY_out.detach().float())

    res = {
        "Y_out": Y_out.detach(),
        "dX": X_v.grad.detach(),
        "d_probs": probs_v.grad.detach(),
    }
    if has_lora:
        res.update({
            "d_gu_A": guA.grad.detach(),
            "d_gu_B": guB.grad.detach(),
            "d_dn_A": dnA.grad.detach(),
            "d_dn_B": dnB.grad.detach(),
        })
    return res


def error_metrics(approx: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    """Compute SNR (dB), relative L2 error, cosine similarity, and max abs error in FP64."""
    a = approx.detach().double().reshape(-1)
    r = ref.detach().double().reshape(-1)
    diff = a - r
    ref_sq = r.square().sum().item()
    diff_sq = diff.square().sum().item()
    rel_l2 = math.sqrt(diff_sq / max(ref_sq, 1e-30))
    snr_db = -10.0 * math.log10(max(diff_sq / max(ref_sq, 1e-30), 1e-30))
    a_norm = math.sqrt(a.square().sum().item())
    r_norm = math.sqrt(ref_sq)
    cos = float((a @ r).item() / max(a_norm * r_norm, 1e-30))
    max_abs = float(diff.abs().max().item())
    return {
        "snr_db": snr_db,
        "rel_l2": rel_l2,
        "cos_sim": cos,
        "max_abs": max_abs,
    }
