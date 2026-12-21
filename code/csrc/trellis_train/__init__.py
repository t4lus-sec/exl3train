"""Ultra-Fast Online GPU EXL3 Trellis Re-Encoder & Compressed Error-Feedback Extension (sm_120a)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.cpp_extension import load as load_cpp_ext


_THIS_DIR = Path(__file__).resolve().parent
_BUILD_DIR = _THIS_DIR / "_build"
_EXT = None


def get_trellis_train_ext(verbose: bool = False):
    """Compile (once, cached in csrc/trellis_train/_build) and return the sm_120a CUDA extension."""
    global _EXT
    if _EXT is not None:
        return _EXT

    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")

    sources = [
        str(_THIS_DIR / "bindings.cpp"),
        str(_THIS_DIR / "ef_update.cu"),
        str(_THIS_DIR / "inst_k1.cu"),
        str(_THIS_DIR / "inst_k15.cu"),
        str(_THIS_DIR / "inst_k2.cu"),
        str(_THIS_DIR / "inst_k25.cu"),
        str(_THIS_DIR / "inst_k3.cu"),
        str(_THIS_DIR / "inst_k35.cu"),
        str(_THIS_DIR / "inst_k4.cu"),
    ]

    _EXT = load_cpp_ext(
        name="exl3_trellis_train_ext",
        sources=sources,
        extra_include_paths=[str(_THIS_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode=arch=compute_120a,code=sm_120a",
            "--expt-relaxed-constexpr",
            "-lineinfo",
        ],
        build_directory=str(_BUILD_DIR),
        verbose=verbose,
    )
    return _EXT


def beam_viterbi_reencode(
    trellis: torch.Tensor,
    W_target: torch.Tensor,
    K_bpw: float,
    *,
    beam_width: int = 32,
    lookahead: int = 2,
    seeded: bool = True,
    monotonic: bool = True,
    tau_rms: float = 0.0,
    dither_std: float = 0.0,
    temperature: float = 0.0,
    rng_seed: int = 0,
    dirty_mask: Optional[torch.Tensor] = None,
    dirty_ids: Optional[torch.Tensor] = None,
    return_reconstructed: bool = False,
    stats: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """In-place ultra-fast sm_120a Warp/Multi-Warp Seeded Beam-Viterbi EXL3 re-encoder.

    Fuses tile TC-permutation, seed unpack, centered boundary warmup (when unseeded),
    exact tail-lookahead bridge closure, monotonic MSE safeguard, and bit-exact ExLlamaV3
    `mul1` trellis packing into ONE single GPU kernel launch (zero HBM scratch!).

    Args:
        trellis: [E, K//16, N//16, int(16*K_bpw)] int16 contiguous (updated in-place)
        W_target: [E, K, N] bf16/fp16/fp32 contiguous rotated-space target weights
        K_bpw: bitrate in {2.0, 2.5, 3.0, 3.5, 4.0}
        beam_width: B in {8, 16, 32, 64, 128}
        lookahead: closing bridge lookahead steps in {1, 2}
        seeded: if True, seeds tail-biting boundary from existing `trellis` and checks seed MSE
        monotonic: if True (and deterministic), only overwrites a tile if MSE strictly decreases
        tau_rms: skip tiles with tile RMS error <= tau_rms (0.0 = process all)
        dither_std: Gaussian target dither std for stochastic trellis re-encoding (0.0 = deterministic)
        temperature: Gumbel-Boltzmann temperature over top-B paths (0.0 = deterministic argmin)
        rng_seed: counter-based RNG seed for dither/Boltzmann sampling
        dirty_mask: optional [E, K//16, N//16] uint8/bool mask (0 = skip tile in 0 cycles)
        dirty_ids: optional [M_dirty] int32 compacted list of dirty tile indices (zero-waste sparse launch!)
        return_reconstructed: if True, returns reconstructed [E, K, N] tensor in W_target.dtype
        stats: optional [2] int32 GPU tensor accumulating [n_dirty_processed, n_committed]
    """
    ext = get_trellis_train_ext()
    squeeze = (trellis.dim() == 3)
    if squeeze:
        trellis = trellis.unsqueeze(0)
        W_target = W_target.unsqueeze(0)
        if dirty_mask is not None and dirty_mask.dim() == 2:
            dirty_mask = dirty_mask.unsqueeze(0)

    out_q = torch.empty_like(W_target) if return_reconstructed else None
    dm = dirty_mask.to(torch.uint8).contiguous() if dirty_mask is not None else None
    di = dirty_ids.to(torch.int32).contiguous() if dirty_ids is not None else None
    tau_sq = float(tau_rms * tau_rms * 256.0) if tau_rms > 0.0 else 0.0

    ext.beam_viterbi_reencode(
        trellis,
        W_target.contiguous(),
        float(K_bpw),
        int(beam_width),
        int(lookahead),
        bool(seeded),
        bool(monotonic),
        float(tau_sq),
        float(dither_std),
        float(temperature),
        int(rng_seed),
        dm,
        di,
        out_q,
        stats,
    )
    if return_reconstructed:
        return out_q[0] if squeeze else out_q
    return None


def ef_commit_tiles(
    trellis: torch.Tensor,
    K_bpw: float,
    *,
    r_dense: Optional[torch.Tensor] = None,
    r_int8: Optional[torch.Tensor] = None,
    r_int4: Optional[torch.Tensor] = None,
    r_scale: Optional[torch.Tensor] = None,
    beam_width: int = 32,
    lookahead: int = 2,
    seeded: bool = True,
    monotonic: bool = True,
    tau_rms: float = 0.0,
    dither_std: float = 0.0,
    temperature: float = 0.0,
    overrelax_target_rms: float = 0.0,
    overrelax_max_lam: float = 20.0,
    rng_seed: int = 0,
    dirty_mask: Optional[torch.Tensor] = None,
    dirty_ids: Optional[torch.Tensor] = None,
    stats: Optional[torch.Tensor] = None,
    tile_delta_sq: Optional[torch.Tensor] = None,
) -> None:
    """Fused Error-Feedback Direct EXL3 Commit (zero W_hat materialization, zero HBM scratch!).

    For each dirty tile (passing `dirty_mask`, `dirty_ids`, and `||R_tile||_rms > tau_rms`):
      1. Unpacks W_hat_old from `trellis` in SMEM, loads/dequantizes R_old
      2. Forms W_target = W_hat_old + R_old and exact seed_mse = ||R_old||_F^2
      3. Runs Seeded Beam-Viterbi -> W_hat_new
      4. If strictly better (or stochastic): updates `trellis` in-place and sets
         R_new = W_target - W_hat_new (preserving W_hat + R EXACTLY -> ZERO gradient underflow!)

    Supports 3 residual formats:
      - Dense (`r_dense` [E, K, N] bf16/fp16/fp32)
      - INT8 tile-scaled (`r_int8` [E, tk, tn, 256] int8 + `r_scale` [E, tk, tn] fp16 -> 1.008 B/w)
      - INT4 tile-scaled (`r_int4` [E, tk, tn, 128] uint8 + `r_scale` [E, tk, tn] fp16 -> 0.508 B/w)
    """
    ext = get_trellis_train_ext()
    if r_dense is not None:
        r_mode = 1
    elif r_int8 is not None:
        r_mode = 2
    elif r_int4 is not None:
        r_mode = 3
    else:
        raise ValueError("Provide one of r_dense, r_int8, or r_int4")

    dm = dirty_mask.to(torch.uint8).contiguous() if dirty_mask is not None else None
    di = dirty_ids.to(torch.int32).contiguous() if dirty_ids is not None else None
    tau_sq = float(tau_rms * tau_rms * 256.0) if tau_rms > 0.0 else 0.0

    ext.ef_commit_tiles(
        trellis,
        r_mode,
        r_dense,
        r_int8,
        r_int4,
        r_scale,
        float(K_bpw),
        int(beam_width),
        int(lookahead),
        bool(seeded),
        bool(monotonic),
        float(tau_sq),
        float(dither_std),
        float(temperature),
        float(overrelax_target_rms),
        float(overrelax_max_lam),
        int(rng_seed),
        dm,
        di,
        None,
        stats,
        tile_delta_sq,
    )


def ef_update_residual(
    grad: torch.Tensor,
    *,
    r_dense: Optional[torch.Tensor] = None,
    r_int8: Optional[torch.Tensor] = None,
    r_int4: Optional[torch.Tensor] = None,
    r_scale: Optional[torch.Tensor] = None,
    m_int8: Optional[torch.Tensor] = None,
    m_scale: Optional[torch.Tensor] = None,
    v_row: Optional[torch.Tensor] = None,
    v_col: Optional[torch.Tensor] = None,
    v_mean: Optional[torch.Tensor] = None,
    counts: Optional[torch.Tensor] = None,
    dirty_mask: Optional[torch.Tensor] = None,
    tile_mse: Optional[torch.Tensor] = None,
    tile_delta_sq: Optional[torch.Tensor] = None,
    opt_mode: int = 0,
    lr: float = 1e-3,
    beta1: float = 0.9,
    beta2: float = 0.99,
    eps: float = 1e-8,
    tau_rms: float = 0.0,
    max_step_abs: float = 0.0,
    rng_seed: int = 0,
) -> None:
    """Fused optimizer update directly into dense / INT8 / INT4 error-feedback residual.

    opt_mode: 0=SGD, 1=SignSGD, 2=Lion(INT8 m), 3=Adafactor(v_row/v_col), 4=Mom-INT8(+optional Adafactor v).
    """
    ext = get_trellis_train_ext()
    if r_dense is not None:
        r_mode = 1
    elif r_int8 is not None:
        r_mode = 2
    elif r_int4 is not None:
        r_mode = 3
    else:
        raise ValueError("Provide one of r_dense, r_int8, or r_int4")

    tau_sq = float(tau_rms * tau_rms * 256.0) if tau_rms > 0.0 else 0.0
    ext.ef_update_residual(
        r_mode,
        r_dense,
        r_int8,
        r_int4,
        r_scale,
        m_int8,
        m_scale,
        v_row,
        v_col,
        v_mean,
        grad.contiguous(),
        counts.to(torch.int32).contiguous() if counts is not None else None,
        dirty_mask,
        tile_mse,
        tile_delta_sq,
        int(opt_mode),
        float(lr),
        float(beta1),
        float(beta2),
        float(eps),
        float(tau_sq),
        float(max_step_abs),
        int(rng_seed),
    )


def trellis_bcd(trellis: torch.Tensor, W_target: torch.Tensor, K_bpw: float, sweeps: int = 1) -> None:
    """Fast warp-parallel Trellis-BCD local window perturbation baseline."""
    ext = get_trellis_train_ext()
    ext.trellis_bcd(trellis, W_target.contiguous(), float(K_bpw), int(sweeps))


def pack_compressed_residual(dense: torch.Tensor, bits: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack [E, K, N] tensor into INT8 ([E,tk,tn,256] int8) or INT4 ([E,tk,tn,128] uint8) + fp16 tile scales."""
    assert bits in (4, 8)
    ext = get_trellis_train_ext()
    return ext.pack_compressed_residual(dense.contiguous(), 2 if bits == 8 else 3)


def unpack_compressed_residual(
    r_q: torch.Tensor, r_scale: torch.Tensor, bits: int = 8
) -> torch.Tensor:
    """Unpack INT8/INT4 tile-compressed residual back to [E, K, N] float32."""
    assert bits in (4, 8)
    ext = get_trellis_train_ext()
    if bits == 8:
        return ext.unpack_compressed_residual(2, r_q.contiguous(), None, r_scale.contiguous())
    return ext.unpack_compressed_residual(3, None, r_q.contiguous(), r_scale.contiguous())


__all__ = [
    "get_trellis_train_ext",
    "beam_viterbi_reencode",
    "ef_commit_tiles",
    "ef_update_residual",
    "trellis_bcd",
    "pack_compressed_residual",
    "unpack_compressed_residual",
]
