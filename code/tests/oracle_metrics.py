"""Independent mathematical oracle, stress generators, and quantization error metrics.

This module intentionally avoids importing code from `baselines`, `exl3_core`, or
`exl3_moe` so that every numerical check has an independent FP32 reference.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# =============================================================================
# 1. Exact Sylvester Walsh-Hadamard H_128 (orthonormal: H_128 @ H_128.T = I)
# =============================================================================

_HAD128_CACHE: Dict[Tuple[str, int], torch.Tensor] = {}


def had128_matrix_fp32(device: torch.device | str = "cpu") -> torch.Tensor:
    dev = torch.device(device)
    key = (dev.type, dev.index if dev.index is not None else -1)
    if key not in _HAD128_CACHE:
        h = torch.tensor([[1.0]], dtype=torch.float32)
        for _ in range(7):  # 2^7 = 128
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h / math.sqrt(128.0)
        _HAD128_CACHE[key] = h.to(dev).contiguous()
    return _HAD128_CACHE[key]


def had128_fp32(x: torch.Tensor) -> torch.Tensor:
    """Apply exact orthonormal H_128 blockwise along the last dimension in FP32."""
    assert x.shape[-1] % 128 == 0, f"Last dim {x.shape[-1]} must be a multiple of 128"
    h = had128_matrix_fp32(x.device)
    orig_shape = x.shape
    y = x.float().reshape(-1, 128) @ h
    return y.reshape(orig_shape)


def had128_2d_fp32(w: torch.Tensor) -> torch.Tensor:
    """Apply H_128 on BOTH rows and cols: H_128 @ W @ H_128 (blockwise 128x128)."""
    assert w.ndim >= 2
    K, N = w.shape[-2], w.shape[-1]
    assert K % 128 == 0 and N % 128 == 0
    h = had128_matrix_fp32(w.device)
    lead = w.shape[:-2]
    wf = w.float().reshape(*lead, K // 128, 128, N // 128, 128)
    # Apply H on row-128 then col-128
    wf = torch.einsum("ab,...ibjc->...iajc", h, wf)
    wf = torch.einsum("...iajc,cd->...iajd", wf, h)
    return wf.reshape(*lead, K, N)


# =============================================================================
# 2. Numerical Accuracy Metrics
# =============================================================================


@torch.no_grad()
def compute_metrics(actual: torch.Tensor, ref: torch.Tensor) -> Dict[str, float]:
    """Compute strict numerical error metrics between `actual` and FP32 `ref`."""
    a = actual.detach().float().reshape(-1)
    r = ref.detach().float().reshape(-1)
    assert a.shape == r.shape, f"Shape mismatch: {actual.shape} vs {ref.shape}"

    has_nan = bool(torch.isnan(a).any().item())
    has_inf = bool(torch.isinf(a).any().item())

    diff = a - r
    ref_norm = float(torch.linalg.vector_norm(r).item())
    act_norm = float(torch.linalg.vector_norm(a).item())
    err_norm = float(torch.linalg.vector_norm(diff).item())

    rel_l2 = err_norm / (ref_norm + 1e-12)
    if err_norm == 0.0:
        snr_db = 120.0
    elif ref_norm == 0.0:
        snr_db = -120.0
    else:
        snr_db = 20.0 * math.log10((ref_norm + 1e-12) / (err_norm + 1e-12))

    abs_diff = diff.abs()
    max_abs = float(abs_diff.max().item()) if abs_diff.numel() > 0 else 0.0
    if abs_diff.numel() > 0:
        k_idx = max(1, int(math.ceil(0.999 * abs_diff.numel())))
        p999_abs = float(torch.kthvalue(abs_diff, k_idx).values.item())
    else:
        p999_abs = 0.0

    denom = (act_norm * ref_norm) + 1e-12
    cos_sim = float(torch.dot(a, r).item() / denom) if a.numel() > 0 else 1.0

    return {
        "rel_l2": rel_l2,
        "snr_db": snr_db,
        "max_abs": max_abs,
        "p999_abs": p999_abs,
        "cos_sim": cos_sim,
        "ref_norm": ref_norm,
        "act_norm": act_norm,
        "has_nan": has_nan,
        "has_inf": has_inf,
    }


# =============================================================================
# 3. Realistic LLM Activation, Gradient & Routing Stress Generators
# =============================================================================


def make_llm_stress_tensor(
    shape: Tuple[int, ...],
    mode: str = "gaussian",
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    outlier_scale: float = 25.0,
    outlier_frac: float = 0.02,
) -> torch.Tensor:
    """Generate Gaussian or realistic heavy-tailed LLM activation/gradient tensors.

    Modes:
      - 'gaussian': standard N(0, 1)
      - 'channel_outlier': 1-3% of last-dim channels scaled by 10x..outlier_scale (LLM RMSNorm/SwiGLU outliers)
      - 'token_outlier': 2% of rows scaled by 20x..outlier_scale (massive-activation sink tokens)
      - 'mixed_outlier': heavy-tailed bulk + channel outliers (10x..50x) + token outliers (20x)
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(shape, generator=gen, dtype=torch.float32)

    if mode == "gaussian":
        pass
    elif mode == "channel_outlier":
        D = shape[-1]
        n_out = max(1, int(round(D * outlier_frac)))
        idx = torch.randperm(D, generator=gen)[:n_out]
        scales = torch.empty(n_out, dtype=torch.float32).uniform_(
            min(10.0, outlier_scale), outlier_scale, generator=gen
        )
        signs = torch.where(torch.rand(n_out, generator=gen) > 0.5, 1.0, -1.0)
        x[..., idx] = x[..., idx] * scales + signs * (0.5 * scales)
    elif mode == "token_outlier":
        T = shape[0]
        n_tok = max(1, int(round(T * outlier_frac)))
        idx = torch.randperm(T, generator=gen)[:n_tok]
        scales = torch.empty(n_tok, dtype=torch.float32).uniform_(
            min(15.0, outlier_scale), outlier_scale, generator=gen
        )
        view_shape = [n_tok] + [1] * (len(shape) - 1)
        x[idx] = x[idx] * scales.reshape(view_shape)
    elif mode == "mixed_outlier":
        # Heavy-tailed Student-t-like bulk (df=4) + channel outliers + token outliers
        chi2 = torch.randn((4, *shape), generator=gen, dtype=torch.float32).pow(2).sum(dim=0) / 4.0
        x = x / chi2.clamp_min(0.1).sqrt()
        D = shape[-1]
        n_ch = max(1, int(round(D * outlier_frac)))
        ch_idx = torch.randperm(D, generator=gen)[:n_ch]
        ch_scales = torch.empty(n_ch, dtype=torch.float32).uniform_(10.0, max(15.0, outlier_scale), generator=gen)
        x[..., ch_idx] = x[..., ch_idx] * ch_scales
        T = shape[0]
        n_tok = max(1, int(round(T * 0.01)))
        tok_idx = torch.randperm(T, generator=gen)[:n_tok]
        tok_scales = torch.empty(n_tok, dtype=torch.float32).uniform_(15.0, max(20.0, outlier_scale), generator=gen)
        x[tok_idx] = x[tok_idx] * tok_scales.reshape([n_tok] + [1] * (len(shape) - 1))
    else:
        raise ValueError(f"Unknown stress mode: {mode}")

    # Normalize RMS to ~1.0 so relative scales remain realistic for LayerNorm outputs
    rms = x.pow(2).mean().sqrt().clamp_min(1e-6)
    x = x / rms
    return x.to(device=device, dtype=dtype).contiguous()


def make_routing(
    T: int,
    E: int,
    top_k: int,
    mode: str = "uniform",
    device: torch.device | str = "cuda",
    seed: int = 123,
    custom_counts: Optional[List[int]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate (topk_ids [T, top_k] int64, topk_weights [T, top_k] float32).

    Modes:
      - 'uniform': balanced top-k routing across all E experts
      - 'zipf_1.0' / 'zipf_1.5': realistic skewed MoE routing (hot + cold/empty experts)
      - 'edge_counts': exact custom_counts per expert (with top_k=1) for boundary tests
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if mode == "edge_counts":
        assert custom_counts is not None and len(custom_counts) == E
        ids = []
        for e, c in enumerate(custom_counts):
            ids.extend([e] * c)
        T_eff = len(ids)
        perm = torch.randperm(T_eff, generator=gen)
        topk_ids = torch.tensor(ids, dtype=torch.int64)[perm].unsqueeze(1)
        topk_weights = torch.ones((T_eff, 1), dtype=torch.float32)
        return topk_ids.to(device), topk_weights.to(device)

    if mode == "uniform":
        logits = torch.randn((T, E), generator=gen, dtype=torch.float32)
    elif mode.startswith("zipf_"):
        alpha = float(mode.split("_")[1])
        ranks = torch.arange(1, E + 1, dtype=torch.float32)
        probs = ranks.pow(-alpha)
        probs = probs / probs.sum()
        # Sample top_k distinct experts per token via Gumbel-top-k
        u = torch.rand((T, E), generator=gen, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
        gumbel = -torch.log(-torch.log(u))
        logits = torch.log(probs.unsqueeze(0)) + gumbel
    else:
        raise ValueError(f"Unknown routing mode: {mode}")

    vals, idx = torch.topk(logits, k=top_k, dim=-1)
    weights = F.softmax(vals, dim=-1)
    return idx.to(device=device, dtype=torch.int64), weights.to(device=device, dtype=torch.float32)


def pack_grouped_routing(
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
) -> Dict[str, torch.Tensor]:
    """Sort tokens into contiguous expert groups (standard grouped-GEMM layout)."""
    T, top_k = topk_ids.shape
    flat_e = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    flat_tok = torch.arange(T, device=topk_ids.device, dtype=torch.int64).unsqueeze(1).expand(T, top_k).reshape(-1)

    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_w = flat_w[order]

    counts = torch.bincount(sorted_e, minlength=num_experts).to(torch.int32)
    offsets = torch.cumsum(counts, dim=0).to(torch.int32)
    starts = offsets - counts
    return {
        "order": order,
        "sorted_expert_ids": sorted_e,
        "sorted_token_ids": sorted_tok,
        "sorted_weights": sorted_w,
        "counts": counts,
        "offsets": offsets,
        "starts": starts,
    }


# =============================================================================
# 4. Independent FP32 Numerical Quantization Oracles (MXFP4, NVFP4, NF4, INT8, FP8)
# =============================================================================

_FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

_NF4_LUT = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
]


def _q_nearest_lut(x: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    # Chunk to avoid huge temporary broadcast tensor
    flat = x.reshape(-1)
    out = torch.empty_like(flat)
    chunk = 1 << 20
    for i in range(0, flat.numel(), chunk):
        sub = flat[i : i + chunk]
        idx = (sub.unsqueeze(-1) - lut).abs().argmin(dim=-1)
        out[i : i + chunk] = lut[idx]
    return out.reshape(x.shape)


@torch.no_grad()
def fake_quant_mxfp4(x: torch.Tensor, block_size: int = 32, dim: int = -1) -> torch.Tensor:
    """Exact OCP MXFP4 (E2M1 + UE8M0 power-of-2 scale per 32 elements along `dim`)."""
    if dim != -1 and dim != x.ndim - 1:
        x_t = x.movedim(dim, -1).contiguous()
        return fake_quant_mxfp4(x_t, block_size=block_size, dim=-1).movedim(-1, dim).contiguous()
    *lead, D = x.shape
    assert D % block_size == 0
    xb = x.float().reshape(*lead, D // block_size, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    scale = torch.exp2(exp)
    lut = torch.tensor(_FP4_E2M1_LUT, device=x.device, dtype=torch.float32)
    q = _q_nearest_lut(xb / scale, lut)
    return (q * scale).reshape(*lead, D)


@torch.no_grad()
def fake_quant_nvfp4(x: torch.Tensor, block_size: int = 16, dim: int = -1) -> torch.Tensor:
    """Exact Blackwell NVFP4 (E2M1 + FP8 E4M3 scale per 16 elements + global FP32 scale)."""
    if dim != -1 and dim != x.ndim - 1:
        x_t = x.movedim(dim, -1).contiguous()
        return fake_quant_nvfp4(x_t, block_size=block_size, dim=-1).movedim(-1, dim).contiguous()
    *lead, D = x.shape
    assert D % block_size == 0
    xf = x.float()
    global_amax = xf.abs().amax().clamp_min(1e-20)
    global_scale = global_amax / (6.0 * 448.0)
    xb = xf.reshape(*lead, D // block_size, block_size)
    blk_amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
    blk_scale_fp8 = (blk_amax / (6.0 * global_scale)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    eff_scale = (blk_scale_fp8 * global_scale).clamp_min(1e-20)
    lut = torch.tensor(_FP4_E2M1_LUT, device=x.device, dtype=torch.float32)
    q = _q_nearest_lut(xb / eff_scale, lut)
    return (q * eff_scale).reshape(*lead, D)


@torch.no_grad()
def _sr_e2m1(val: torch.Tensor) -> torch.Tensor:
    """Exact unbiased stochastic rounding onto FP4 E2M1 grid ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
    sgn = torch.where(val >= 0, 1.0, -1.0)
    a = val.abs().clamp(max=6.0)
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=val.device, dtype=torch.float32)
    # idx_hi in 1..7 such that grid[idx_hi - 1] <= a <= grid[idx_hi]
    idx_hi = torch.searchsorted(grid, a, right=False).clamp(1, 7)
    lo = grid[idx_hi - 1]
    hi = grid[idx_hi]
    prob = (a - lo) / (hi - lo).clamp_min(1e-12)
    u = torch.rand_like(a)
    q_mag = torch.where(u < prob, hi, lo)
    return sgn * q_mag


@torch.no_grad()
def fake_quant_mxfp4_sr(x: torch.Tensor, block_size: int = 32, dim: int = -1) -> torch.Tensor:
    """Exact OCP MXFP4 with unbiased stochastic rounding (E2M1 + UE8M0 scale per 32 elems)."""
    if dim != -1 and dim != x.ndim - 1:
        x_t = x.movedim(dim, -1).contiguous()
        return fake_quant_mxfp4_sr(x_t, block_size=block_size, dim=-1).movedim(-1, dim).contiguous()
    *lead, D = x.shape
    assert D % block_size == 0
    xb = x.float().reshape(*lead, D // block_size, block_size)
    amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-127.0, 127.0)
    scale = torch.exp2(exp)
    q = _sr_e2m1(xb / scale)
    return (q * scale).reshape(*lead, D)


@torch.no_grad()
def fake_quant_nvfp4_sr(x: torch.Tensor, block_size: int = 16, dim: int = -1) -> torch.Tensor:
    """Exact Blackwell NVFP4 with unbiased stochastic rounding (E2M1 + FP8 E4M3 blk-16 + global FP32)."""
    if dim != -1 and dim != x.ndim - 1:
        x_t = x.movedim(dim, -1).contiguous()
        return fake_quant_nvfp4_sr(x_t, block_size=block_size, dim=-1).movedim(-1, dim).contiguous()
    *lead, D = x.shape
    assert D % block_size == 0
    xf = x.float()
    global_amax = xf.abs().amax().clamp_min(1e-20)
    global_scale = global_amax / (6.0 * 448.0)
    xb = xf.reshape(*lead, D // block_size, block_size)
    blk_amax = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20)
    blk_scale_fp8 = (blk_amax / (6.0 * global_scale)).clamp(max=448.0).to(torch.float8_e4m3fn).float()
    eff_scale = (blk_scale_fp8 * global_scale).clamp_min(1e-20)
    q = _sr_e2m1(xb / eff_scale)
    return (q * eff_scale).reshape(*lead, D)


@torch.no_grad()
def fake_quant_nf4(x: torch.Tensor, block_size: int = 64, dim: int = -1) -> torch.Tensor:
    """Exact QLoRA NF4 (block-64 FP16 absmax scales)."""
    if dim != -1 and dim != x.ndim - 1:
        x_t = x.movedim(dim, -1).contiguous()
        return fake_quant_nf4(x_t, block_size=block_size, dim=-1).movedim(-1, dim).contiguous()
    *lead, D = x.shape
    assert D % block_size == 0
    xb = x.float().reshape(*lead, D // block_size, block_size)
    scale = xb.abs().amax(dim=-1, keepdim=True).clamp_min(1e-20).to(torch.float16).float()
    lut = torch.tensor(_NF4_LUT, device=x.device, dtype=torch.float32)
    q = _q_nearest_lut((xb / scale).clamp(-1.0, 1.0), lut)
    return (q * scale).reshape(*lead, D)


@torch.no_grad()
def fake_quant_fp8_rowwise(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Dynamic per-row FP8 E4M3 quantization along `dim`."""
    xf = x.float()
    amax = xf.abs().amax(dim=dim, keepdim=True).clamp_min(1e-20)
    scale = amax / 448.0
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return q * scale


@torch.no_grad()
def fake_quant_int8_rowwise(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Dynamic symmetric per-row INT8 quantization along `dim`."""
    xf = x.float()
    amax = xf.abs().amax(dim=dim, keepdim=True).clamp_min(1e-20)
    scale = amax / 127.0
    q = torch.round(xf / scale).clamp(-127.0, 127.0)
    return q * scale


# =============================================================================
# 5. Independent FP32 MoE SwiGLU + LoRA / H-LoRA Autograd Oracle
# =============================================================================


def reference_grouped_linear_fp32(
    x: torch.Tensor,
    w_kn: torch.Tensor,
    counts: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 grouped GEMM: for each expert e, y_e = x_e @ w_kn[e]."""
    E, K, N = w_kn.shape
    out = torch.empty((x.shape[0], N), device=x.device, dtype=torch.float32)
    start = 0
    counts_cpu = counts.tolist()
    for e, c in enumerate(counts_cpu):
        if c > 0:
            out[start : start + c] = x[start : start + c].float() @ w_kn[e].float()
        start += c
    return out


def reference_moe_swiglu_fp32(
    x: torch.Tensor,
    w_gu_base: torch.Tensor,  # [E, H, 2I] (or rotated w_hat when mode=='hlora')
    w_dn_base: torch.Tensor,  # [E, I, H]
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    lora_A_gu: Optional[torch.Tensor] = None,  # [E, H, r]
    lora_B_gu: Optional[torch.Tensor] = None,  # [E, r, 2I]
    lora_A_dn: Optional[torch.Tensor] = None,  # [E, I, r]
    lora_B_dn: Optional[torch.Tensor] = None,  # [E, r, H]
    lora_scale: float = 1.0,
    mode: str = "peft",  # 'peft' or 'hlora'
    suh_gu: Optional[torch.Tensor] = None,  # [E, H]
    svh_gu: Optional[torch.Tensor] = None,  # [E, 2I]
    suh_dn: Optional[torch.Tensor] = None,  # [E, I]
    svh_dn: Optional[torch.Tensor] = None,  # [E, H]
) -> torch.Tensor:
    """Exact differentiable FP32 MoE SwiGLU oracle.

    In 'peft' mode:
      W_gu_eff[e] = w_gu_base[e] + lora_scale * (lora_A_gu[e] @ lora_B_gu[e])
      W_dn_eff[e] = w_dn_base[e] + lora_scale * (lora_A_dn[e] @ lora_B_dn[e])
    In 'hlora' mode:
      w_gu_base is W_hat_gu [E, H, 2I] (in the rotated Hadamard domain!)
      W_gu_eff[e] = diag(suh_gu[e]) @ H_128 @ (W_hat_gu[e] + lora_scale * A_gu[e] @ B_gu[e]) @ H_128 @ diag(svh_gu[e])
      W_dn_eff[e] = diag(suh_dn[e]) @ H_128 @ (W_hat_dn[e] + lora_scale * A_dn[e] @ B_dn[e]) @ H_128 @ diag(svh_dn[e])
    """
    E, H, two_I = w_gu_base.shape
    I = two_I // 2
    T = x.shape[0]
    xf = x.float()
    wf_router = topk_weights.float()

    y_out = torch.zeros((T, H), device=x.device, dtype=torch.float32)

    for e in range(E):
        tok_idx, k_pos = torch.where(topk_ids == e)
        if tok_idx.numel() == 0:
            continue
        xe = xf[tok_idx]  # [M_e, H]

        if mode == "peft":
            gu = xe @ w_gu_base[e].float()
            if lora_A_gu is not None and lora_B_gu is not None:
                gu = gu + lora_scale * ((xe @ lora_A_gu[e].float()) @ lora_B_gu[e].float())
            g, u = gu[:, :I], gu[:, I:]
            act = F.silu(g) * u
            dn = act @ w_dn_base[e].float()
            if lora_A_dn is not None and lora_B_dn is not None:
                dn = dn + lora_scale * ((act @ lora_A_dn[e].float()) @ lora_B_dn[e].float())
        elif mode == "hlora":
            assert suh_gu is not None and svh_gu is not None
            assert suh_dn is not None and svh_dn is not None
            x_rot = had128_fp32(xe * suh_gu[e].float())
            gu_rot = x_rot @ w_gu_base[e].float()
            if lora_A_gu is not None and lora_B_gu is not None:
                gu_rot = gu_rot + lora_scale * ((x_rot @ lora_A_gu[e].float()) @ lora_B_gu[e].float())
            gu = had128_fp32(gu_rot) * svh_gu[e].float()
            g, u = gu[:, :I], gu[:, I:]
            act = F.silu(g) * u
            act_rot = had128_fp32(act * suh_dn[e].float())
            dn_rot = act_rot @ w_dn_base[e].float()
            if lora_A_dn is not None and lora_B_dn is not None:
                dn_rot = dn_rot + lora_scale * ((act_rot @ lora_A_dn[e].float()) @ lora_B_dn[e].float())
            dn = had128_fp32(dn_rot) * svh_dn[e].float()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        w_r = wf_router[tok_idx, k_pos].unsqueeze(-1)
        y_out = y_out.index_add(0, tok_idx, dn * w_r)

    return y_out
