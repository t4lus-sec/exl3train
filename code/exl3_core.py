"""Core CUDA kernels for Direct EXL3 MoE Training (sm_120a Blackwell).

Provides zero-materialization, zero-CPU-sync grouped MoE forward & zero-copy transposed
backward (dgrad) GEMMs with:
  - On-the-fly mul1 EXL3 trellis decoding directly in registers (no HBM weight materialization)
  - Zero-copy transposed dgrad reading the exact same [E, K/16, N/16, 16*K_bpw] trellis tensor
  - Both INT8 (s8, 656 TOPS, 41.9 dB weight SNR) and FP8 (e4m3, 710 TF, 31.4 dB weight SNR)
    Tensor Core paths (auto-dispatched from x_q / dy_q dtype)
  - Both 1D per-row scales [T_cat] and 2D per-128-block scales [T_cat, K_red//128]
  - Fused 128-pt Sylvester output Hadamard + optional per-expert svh/suh post-scaling
    directly to bfloat16, float16, or float32
  - Bitrates K_bpw in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8}
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import torch
from torch.utils.cpp_extension import load as load_cpp_ext


MUL1_K_INV: float = 1774.0 / 262144.0
MUL1_S8_SCALE: float = 4.0 * MUL1_K_INV
MUL1_FP8_SCALE: float = 2.0 * MUL1_K_INV

_CORE_DIR = Path(__file__).resolve().parent / "csrc" / "core"
_BUILD_DIR = _CORE_DIR / "_build"
_EXT = None

_OUT_DTYPE_TO_CODE = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
}


def get_exl3_core_ext(verbose: bool = False):
    """Compile (once, cached in csrc/core/_build) and return the sm_120a CUDA extension."""
    global _EXT
    if _EXT is not None:
        return _EXT

    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")

    sources = [
        str(_CORE_DIR / "bindings.cpp"),
        str(_CORE_DIR / "inst_k1.cu"),
        str(_CORE_DIR / "inst_k15.cu"),
        str(_CORE_DIR / "inst_k2.cu"),
        str(_CORE_DIR / "inst_k25.cu"),
        str(_CORE_DIR / "inst_k3.cu"),
        str(_CORE_DIR / "inst_k35.cu"),
        str(_CORE_DIR / "inst_k4.cu"),
        str(_CORE_DIR / "inst_k5.cu"),
        str(_CORE_DIR / "inst_k6.cu"),
        str(_CORE_DIR / "inst_k8.cu"),
        str(_CORE_DIR / "exl3_wgrad_kernel.cu"),
    ]

    _EXT = load_cpp_ext(
        name="exl3_core_ext",
        sources=sources,
        extra_include_paths=[str(_CORE_DIR)],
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


def _dtype_to_code(out_dtype: torch.dtype) -> int:
    if out_dtype not in _OUT_DTYPE_TO_CODE:
        raise ValueError(f"Unsupported out_dtype={out_dtype}; expected bfloat16, float16, or float32")
    return _OUT_DTYPE_TO_CODE[out_dtype]


def exl3_grouped_gemm_fwd(
    x_q: torch.Tensor,
    row_scales: torch.Tensor,
    trellis: torch.Tensor,
    svh: Optional[torch.Tensor],
    offsets: torch.Tensor,
    K_bpw: float,
    out_dtype: torch.dtype = torch.bfloat16,
    apply_out_had: bool = True,
    bm_override: int = 0,
    tier_expert_ids: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-materialization grouped EXL3 forward GEMM with fused 128-pt Hadamard + svh epilogue.

    Computes for each expert e in [0, E):
        Y_e = ((X_rot_e @ W_hat_e) @ H_128) * svh_e
    where X_rot_e = dequant(x_q[start_e:end_e], row_scales[start_e:end_e]).

    Args:
        x_q: [T_cat, K] contiguous torch.int8 or torch.float8_e4m3fn
        row_scales: [T_cat] (per-row) or [T_cat, K // 128] (per-128-block) float32 contiguous
        trellis: [E_tier, K // 16, N // 16, int(16 * K_bpw)] int16/uint16 contiguous
        svh: [E or E_tier, N] bfloat16/float16 contiguous, or None (skips post-scale multiply)
        offsets: [E] int32 exclusive-end cumsum (matches torch._grouped_mm)
        K_bpw: EXL3 bitrate in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8}
        out_dtype: torch.bfloat16 (default), torch.float16, or torch.float32
        apply_out_had: if True (default), applies fused 128-pt Sylvester Hadamard before svh
        bm_override: optional tile height override in {16, 32, 64, 128} (0 = auto)
        tier_expert_ids: optional [E_tier] int32 global expert ids for zero-copy mixed-K dispatch
        out: optional pre-allocated [T_cat, N] output tensor (used by mixed-K bucketed dispatch)

    Returns:
        Y: [T_cat, N] tensor of dtype out_dtype
    """
    ext = get_exl3_core_ext()
    return ext.exl3_grouped_gemm_fwd(
        x_q,
        row_scales,
        trellis,
        svh,
        offsets,
        float(K_bpw),
        _dtype_to_code(out_dtype),
        bool(apply_out_had),
        int(bm_override),
        tier_expert_ids,
        out,
    )


def exl3_grouped_dgrad(
    dy_q: torch.Tensor,
    row_scales: torch.Tensor,
    trellis: torch.Tensor,
    suh: Optional[torch.Tensor],
    offsets: torch.Tensor,
    K_bpw: float,
    out_dtype: torch.dtype = torch.bfloat16,
    apply_out_had: bool = True,
    bm_override: int = 0,
    tier_expert_ids: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-materialization zero-copy transposed grouped EXL3 backward dgrad.

    Reads the EXACT SAME [E_tier, K // 16, N // 16, int(16 * K_bpw)] trellis tensor as forward
    (zero transposed weight copy in VRAM!) and computes for each expert e in [0, E):
        dX_e = ((dY_rot_e @ W_hat_e^T) @ H_128) * suh_e

    Args:
        dy_q: [T_cat, N] contiguous torch.int8 or torch.float8_e4m3fn
        row_scales: [T_cat] (per-row) or [T_cat, N // 128] (per-128-block) float32 contiguous
        trellis: [E_tier, K // 16, N // 16, int(16 * K_bpw)] int16/uint16 contiguous
        suh: [E or E_tier, K] bfloat16/float16 contiguous, or None (skips post-scale multiply)
        offsets: [E] int32 exclusive-end cumsum (matches torch._grouped_mm)
        K_bpw: EXL3 bitrate in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8}
        out_dtype: torch.bfloat16 (default), torch.float16, or torch.float32
        apply_out_had: if True (default), applies fused 128-pt Sylvester Hadamard before suh
        bm_override: optional tile height override in {16, 32, 64, 128} (0 = auto)
        tier_expert_ids: optional [E_tier] int32 global expert ids for zero-copy mixed-K dispatch
        out: optional pre-allocated [T_cat, K] output tensor (used by mixed-K bucketed dispatch)

    Returns:
        dX: [T_cat, K] tensor of dtype out_dtype
    """
    ext = get_exl3_core_ext()
    return ext.exl3_grouped_dgrad(
        dy_q,
        row_scales,
        trellis,
        suh,
        offsets,
        float(K_bpw),
        _dtype_to_code(out_dtype),
        bool(apply_out_had),
        int(bm_override),
        tier_expert_ids,
        out,
    )


def exl3_grouped_mixed_k_fwd(
    x_q: torch.Tensor,
    row_scales: torch.Tensor,
    tier_trellises: dict[float, tuple[torch.Tensor, torch.Tensor]] | list[tuple[float, torch.Tensor, torch.Tensor]],
    svh: Optional[torch.Tensor],
    offsets: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    apply_out_had: bool = True,
    bm_override: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-copy, zero-CPU-sync mixed-K per-layer bucketed EXL3 forward (e.g. Inkling-2-Small {1.5, 2.0, 3.0}).

    Dispatches one kernel per bitrate tier directly into a single shared `out [T_cat, N]` tensor,
    requiring zero input permutation, zero output concatenation, and zero splitting of `svh`.

    Args:
        tier_trellises: either `{K_bpw: (trellis_tier, expert_ids_tier)}` dict or list of
            `(K_bpw, trellis_tier, expert_ids_tier)` tuples, where `trellis_tier` has shape
            `[E_tier, K//16, N//16, int(16*K_bpw)]` and `expert_ids_tier` is `[E_tier]` CUDA int32.
    """
    items = (
        [(k, v[0], v[1]) for k, v in tier_trellises.items()]
        if isinstance(tier_trellises, dict)
        else list(tier_trellises)
    )
    if not items:
        raise ValueError("tier_trellises must be non-empty")
    N_out = items[0][1].shape[2] * 16
    if out is None:
        out = torch.empty((x_q.shape[0], N_out), device=x_q.device, dtype=out_dtype)
    for k_bpw, trellis_t, eids_t in items:
        if trellis_t.shape[0] == 0:
            continue
        exl3_grouped_gemm_fwd(
            x_q,
            row_scales,
            trellis_t,
            svh,
            offsets,
            k_bpw,
            out_dtype=out_dtype,
            apply_out_had=apply_out_had,
            bm_override=bm_override,
            tier_expert_ids=eids_t,
            out=out,
        )
    return out


def exl3_grouped_mixed_k_dgrad(
    dy_q: torch.Tensor,
    row_scales: torch.Tensor,
    tier_trellises: dict[float, tuple[torch.Tensor, torch.Tensor]] | list[tuple[float, torch.Tensor, torch.Tensor]],
    suh: Optional[torch.Tensor],
    offsets: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    apply_out_had: bool = True,
    bm_override: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-copy, zero-CPU-sync mixed-K per-layer bucketed EXL3 transposed dgrad (e.g. {1.5, 2.0, 3.0})."""
    items = (
        [(k, v[0], v[1]) for k, v in tier_trellises.items()]
        if isinstance(tier_trellises, dict)
        else list(tier_trellises)
    )
    if not items:
        raise ValueError("tier_trellises must be non-empty")
    K_out = items[0][1].shape[1] * 16
    if out is None:
        out = torch.empty((dy_q.shape[0], K_out), device=dy_q.device, dtype=out_dtype)
    for k_bpw, trellis_t, eids_t in items:
        if trellis_t.shape[0] == 0:
            continue
        exl3_grouped_dgrad(
            dy_q,
            row_scales,
            trellis_t,
            suh,
            offsets,
            k_bpw,
            out_dtype=out_dtype,
            apply_out_had=apply_out_had,
            bm_override=bm_override,
            tier_expert_ids=eids_t,
            out=out,
        )
    return out


def exl3_grouped_wgrad(
    x_rot_q: torch.Tensor,
    x_scales: torch.Tensor,
    dy_rot_q: torch.Tensor,
    dy_scales: torch.Tensor,
    offsets: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    out: Optional[torch.Tensor] = None,
    alpha: float = 1.0,
    expert_start: int = 0,
    expert_end: Optional[int] = None,
    return_tile_norms: bool = False,
):
    """Grouped rotated-space weight gradient dW_hat[e] = X_rot_e^T @ dY_rot_e on INT8/FP8 Tensor Cores.

    Reads the ALREADY-rotated & quantized x_rot_q and dy_rot_q directly (ZERO extra Hadamards,
    ZERO FP16/BF16 activation dequantization buffers in HBM!). Supports:
      - Both torch.int8 and torch.float8_e4m3fn (auto-dispatched)
      - Both 1D per-row scales [T_cat] and 2D per-128-block scales [T_cat, D // 128]
      - Expert chunking [expert_start, expert_end) to bound peak transient VRAM for 120B-320B MoE
      - Optional in-place accumulation `out += alpha * dW_hat` (when `out` is provided)
      - Optional fused 16x16 Frobenius tile norms `[E_chunk, K // 16, N // 16]` for dirty-tile trellis updates

    Returns:
        dW_hat [E_chunk, K, N] if return_tile_norms is False,
        else (dW_hat [E_chunk, K, N], tile_norms [E_chunk, K // 16, N // 16] float32).
    """
    ext = get_exl3_core_ext()
    e_end = -1 if expert_end is None else int(expert_end)
    res_out, res_norms = ext.exl3_grouped_wgrad(
        x_rot_q,
        x_scales,
        dy_rot_q,
        dy_scales,
        offsets,
        _dtype_to_code(out_dtype),
        out,
        float(alpha),
        int(expert_start),
        e_end,
        bool(return_tile_norms),
    )
    if return_tile_norms:
        return res_out, res_norms
    return res_out


def quantize_rotated_acts(
    x_rot: torch.Tensor,
    mode: str = "int8",
    block_128: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference PyTorch quantizer for rotated activations/grads (for standalone testing).

    Args:
        x_rot: [T_cat, D] float/bf16/fp16 tensor (D % 128 == 0)
        mode: "int8" (symmetric amax/127) or "fp8" (e4m3fn amax/448)
        block_128: if True, returns 2D scales [T_cat, D // 128]; else 1D [T_cat]
    """
    x_f = x_rot.float()
    t_cat, d = x_f.shape
    if mode == "int8":
        qmax = 127.0
        if block_128:
            xb = x_f.view(t_cat, d // 128, 128)
            amax = xb.abs().amax(dim=-1).clamp(min=1e-12)
            scales = amax / qmax
            q = (xb / scales.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8).view(t_cat, d)
            return q.contiguous(), scales.contiguous()
        else:
            amax = x_f.abs().amax(dim=-1).clamp(min=1e-12)
            scales = amax / qmax
            q = (x_f / scales.unsqueeze(-1)).round().clamp(-127.0, 127.0).to(torch.int8)
            return q.contiguous(), scales.contiguous()
    elif mode == "fp8":
        qmax = 448.0
        if block_128:
            xb = x_f.view(t_cat, d // 128, 128)
            amax = xb.abs().amax(dim=-1).clamp(min=1e-12)
            scales = amax / qmax
            q = (xb / scales.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn).view(t_cat, d)
            return q.contiguous(), scales.contiguous()
        else:
            amax = x_f.abs().amax(dim=-1).clamp(min=1e-12)
            scales = amax / qmax
            q = (x_f / scales.unsqueeze(-1)).clamp(-qmax, qmax).to(torch.float8_e4m3fn)
            return q.contiguous(), scales.contiguous()
    else:
        raise ValueError(f"Unknown mode={mode!r}; expected 'int8' or 'fp8'")
