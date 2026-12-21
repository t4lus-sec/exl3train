"""Full Autograd-Differentiable EXL3 MoE Layer (sm_120 Blackwell).

Integrates:
  - `@kernel-core`'s zero-materialization grouped EXL3 forward, zero-copy transposed dgrad,
    and (when available) rotated-space INT8/FP8 wgrad (`exl3_core.py`).
  - `@kernel-fusion`'s fused non-GEMM MoE CUDA pipeline (`csrc/fusion/`):
    gather+suh+H128+quant, SwiGLU+suh+H128+quant, SwiGLU-bwd+svh+H128+quant (+ free act recompute),
    zero-atomic deterministic weighted scatter-add & scatter-bwd+d_prob+svh+H128+quant.

Supports THREE training modes (all with optional trainable `suh`/`svh` diagonal modulation):
  1. `mode="direct"` (CENTERPIECE): Direct Full-Rank EXL3 Expert Training.
     Computes exact rotated-space full-rank `dW_hat_gu [E, H, 2*I]` and `dW_hat_dn [E, I, H]`
     directly from already-rotated INT8/FP8 activations and gradients (ZERO extra Hadamards!)
     and dispatches to `wgrad_hook` (streaming, zero multi-layer grad VRAM) or `.wgrad_gu/.wgrad_dn`
     for direct online EXL3 trellis updates (`@trellis-train`'s `trellis_optimizer.py` or `direct_commit.py`).
  2. `mode="hlora"`: Hadamard-Basis LoRA (`H-LoRA`):
       W_e = diag(suh_e) @ H_128 @ (W_hat_e + alpha/r * A_hat_e @ B_hat_e) @ H_128 @ diag(svh_e)
     Operates directly on the already-rotated `X_rot`, `act_rot`, `dY_rot`, `dGU_rot` tensors
     (ZERO extra [T_cat, D] Hadamards!) and commits directly into W_hat with zero weight Hadamards.
     Includes exact lossless converters `hlora_to_peft()` and `peft_to_hlora()`.
  3. `mode="peft"`: Standard PEFT Grouped Expert LoRA in original basis via zero-padding `torch._grouped_mm`:
       W_e = diag(suh_e) @ H_128 @ W_hat_e @ H_128 @ diag(svh_e) + alpha/r * A_e @ B_e
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from . import exl3_core
    from .csrc.fusion import (
        build_moe_routing,
        fused_expert_scale_bwd,
        fused_expert_scale_fwd,
        fused_gather_bwd_reduce,
        fused_gather_had128_quant,
        fused_scatter_bwd_had128_quant,
        fused_swiglu_bwd_had128_quant,
        fused_swiglu_bwd_sep_had128_quant,
        fused_swiglu_had128_quant,
        fused_weighted_scatter_fwd,
        grouped_lora_in_mm,
        grouped_lora_out_mm,
        grouped_lora_wgrad_mm,
        had128_rows,
    )
except ImportError:
    import exl3_core
    from csrc.fusion import (
        build_moe_routing,
        fused_expert_scale_bwd,
        fused_expert_scale_fwd,
        fused_gather_bwd_reduce,
        fused_gather_had128_quant,
        fused_scatter_bwd_had128_quant,
        fused_swiglu_bwd_had128_quant,
        fused_swiglu_bwd_sep_had128_quant,
        fused_swiglu_had128_quant,
        fused_weighted_scatter_fwd,
        grouped_lora_in_mm,
        grouped_lora_out_mm,
        grouped_lora_wgrad_mm,
        had128_rows,
    )


MUL1_MULT_U32: int = 0x83DCD12D


# ============================================================================
# Inkling-2 / DeepSeek-V3 Differentiable Sigmoid Top-K Router (+ Bias + Scale)
# ============================================================================

def sigmoid_topk_router(
    logits: torch.Tensor,
    top_k: int = 8,
    bias: Optional[torch.Tensor] = None,
    route_scale: float = 8.0,
    weight_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Inkling-2-Small sigmoid router with load-balance bias & route_scale.

    Expert selection uses `sigmoid(logits) + bias` (bias does not enter the gate weights),
    while gate weights use normalized unbiased `sigmoid(logits)` multiplied by `route_scale`.
    """
    sig_scores = torch.sigmoid(logits.float())
    sel_scores = sig_scores + bias.float() if bias is not None else sig_scores
    topk_idx = torch.topk(sel_scores, k=int(top_k), dim=-1).indices
    top_raw = torch.gather(sig_scores, dim=-1, index=topk_idx)
    topk_weights = (top_raw / top_raw.sum(dim=-1, keepdim=True).clamp(min=1e-20)) * float(route_scale)
    return topk_idx.to(torch.int32), topk_weights.to(weight_dtype)


# ============================================================================
# Exact Lossless H-LoRA <-> PEFT Converters
# ============================================================================

@torch.no_grad()
def hlora_to_peft(
    A_hat: torch.Tensor,
    B_hat: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact lossless conversion from H-LoRA (A_hat, B_hat) to standard PEFT LoRA (A, B).

    Satisfies:
        diag(suh_e) @ H_128 @ (A_hat_e @ B_hat_e) @ H_128 @ diag(svh_e) == A_e @ B_e

    Args:
        A_hat: [E, K, r]
        B_hat: [E, r, N]
        suh:   [E, K]
        svh:   [E, N]
    Returns:
        (A [E, K, r], B [E, r, N]) in the same dtype as (A_hat, B_hat).
    """
    E, K, r = A_hat.shape
    # A_e = diag(suh_e) @ H_128 @ A_hat_e  <=>  A_e^T = (A_hat_e^T @ H_128) * suh_e
    A_t = A_hat.transpose(1, 2).contiguous()  # [E, r, K]
    A_peft_t = had128_rows(A_t, post_scale=suh, rows_per_group=r)
    A_peft = A_peft_t.transpose(1, 2).contiguous()

    # B_e = (B_hat_e @ H_128) @ diag(svh_e)
    B_peft = had128_rows(B_hat.contiguous(), post_scale=svh, rows_per_group=r)
    return A_peft, B_peft


@torch.no_grad()
def peft_to_hlora(
    A: torch.Tensor,
    B: torch.Tensor,
    suh: torch.Tensor,
    svh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact lossless conversion from standard PEFT LoRA (A, B) to H-LoRA (A_hat, B_hat).

    Satisfies:
        A_e @ B_e == diag(suh_e) @ H_128 @ (A_hat_e @ B_hat_e) @ H_128 @ diag(svh_e)
    whenever all entries of suh, svh are nonzero.

    Args:
        A:   [E, K, r]
        B:   [E, r, N]
        suh: [E, K]
        svh: [E, N]
    Returns:
        (A_hat [E, K, r], B_hat [E, r, N]) in the same dtype as (A, B).
    """
    E, K, r = A.shape
    # A_hat_e = H_128 @ diag(suh_e^{-1}) @ A_e  <=>  A_hat_e^T = (A_e^T / suh_e) @ H_128
    A_t = A.transpose(1, 2).contiguous()  # [E, r, K]
    A_hat_t = had128_rows(A_t, pre_scale=suh, rows_per_group=r, inv_pre=True)
    A_hat = A_hat_t.transpose(1, 2).contiguous()

    # B_hat_e = (B_e @ diag(svh_e^{-1})) @ H_128
    B_hat = had128_rows(B.contiguous(), pre_scale=svh, rows_per_group=r, inv_pre=True)
    return A_hat, B_hat


# ============================================================================
# Fast Grouped GEMM Helpers (native sm_120 torch._grouped_mm with safe padding)
# ============================================================================

def _grouped_mm_2d3d(a_2d: torch.Tensor, b_3d: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Compute [T_cat, K] @ [E, K, N] -> [T_cat, N] via native sm_120 torch._grouped_mm."""
    orig_dtype = a_2d.dtype
    if a_2d.shape[0] == 0:
        return torch.zeros((0, b_3d.shape[2]), device=a_2d.device, dtype=orig_dtype)
    a = a_2d if a_2d.dtype == torch.bfloat16 else a_2d.to(torch.bfloat16)
    b = b_3d if b_3d.dtype == torch.bfloat16 else b_3d.to(torch.bfloat16)

    K = a.shape[1]
    N = b.shape[2]
    pad_k = (8 - (K % 8)) % 8
    pad_n = (8 - (N % 8)) % 8
    if pad_k:
        a = F.pad(a, (0, pad_k))
        b = F.pad(b, (0, 0, 0, pad_k))
    if pad_n:
        b = F.pad(b, (0, pad_n))

    out = torch._grouped_mm(a, b, offs=offs)
    if pad_n:
        out = out[:, :N].contiguous()
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


def _grouped_mm_2d2d_t(a_2d: torch.Tensor, b_2d: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Compute [T_cat, K]^T @ [T_cat, N] -> [E, K, N] per group via native sm_120 torch._grouped_mm."""
    orig_dtype = a_2d.dtype
    if a_2d.shape[0] == 0:
        return torch.zeros((offs.shape[0], a_2d.shape[1], b_2d.shape[1]), device=a_2d.device, dtype=orig_dtype)
    a = a_2d if a_2d.dtype == torch.bfloat16 else a_2d.to(torch.bfloat16)
    b = b_2d if b_2d.dtype == torch.bfloat16 else b_2d.to(torch.bfloat16)

    K = a.shape[1]
    N = b.shape[1]
    pad_k = (8 - (K % 8)) % 8
    pad_n = (8 - (N % 8)) % 8
    if pad_k:
        a = F.pad(a, (0, pad_k))
    if pad_n:
        b = F.pad(b, (0, pad_n))

    # a.transpose(0, 1) is [K_pad, T_cat], b is [T_cat, N_pad] -> [E, K_pad, N_pad]
    out = torch._grouped_mm(a.transpose(0, 1), b, offs=offs)
    if pad_k or pad_n:
        out = out[:, :K, :N].contiguous()
    return out if out.dtype == orig_dtype else out.to(orig_dtype)


def _lora_in_mm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, trans_w: bool = False, alpha: float = 1.0) -> torch.Tensor:
    """Fast BF16 Tensor-Core [T_cat, D] @ [E, D, r] (or [E, r, D]^T) -> [T_cat, r]."""
    r = w.shape[1] if trans_w else w.shape[2]
    D = x.shape[1]
    if r <= 64 and D % 64 == 0:
        orig_dt = x.dtype
        xb = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        wb = w if w.dtype == torch.bfloat16 else w.to(torch.bfloat16)
        out = grouped_lora_in_mm(xb, wb, offs, trans_w=trans_w, alpha=alpha)
        return out if out.dtype == orig_dt else out.to(orig_dt)
    w_eff = w.transpose(1, 2) if trans_w else w
    out = _grouped_mm_2d3d(x, w_eff, offs)
    if alpha != 1.0:
        out.mul_(alpha)
    return out


def _lora_out_mm(
    h: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
    trans_w: bool = False,
    alpha: float = 1.0,
    out_add: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast BF16 Tensor-Core [T_cat, r] @ [E, r, D] (or [E, D, r]^T) -> [T_cat, D] (+ optional fused in-place add!)."""
    r = h.shape[1]
    D = w.shape[1] if trans_w else w.shape[2]
    if r <= 64 and D % 16 == 0 and (out_add is None or out_add.dtype == torch.bfloat16):
        orig_dt = h.dtype if out_add is None else out_add.dtype
        hb = h if h.dtype == torch.bfloat16 else h.to(torch.bfloat16)
        wb = w if w.dtype == torch.bfloat16 else w.to(torch.bfloat16)
        out = grouped_lora_out_mm(hb, wb, offs, trans_w=trans_w, alpha=alpha, out_add=out_add)
        return out if out.dtype == orig_dt else out.to(orig_dt)
    w_eff = w.transpose(1, 2) if trans_w else w
    delta = _grouped_mm_2d3d(h, w_eff, offs)
    if alpha != 1.0:
        delta.mul_(alpha)
    if out_add is not None:
        return out_add + delta
    return delta


def _lora_wgrad_mm(
    a_big: torch.Tensor,
    b_rank: torch.Tensor,
    offs: torch.Tensor,
    trans_out: bool = False,
    alpha: float = 1.0,
) -> torch.Tensor:
    """Fast BF16 Tensor-Core grouped LoRA wgrad: [T_cat, D]^T @ [T_cat, r] -> [E, D, r] (or [E, r, D] if trans_out)."""
    r = b_rank.shape[1]
    D = a_big.shape[1]
    if r <= 64 and D % 16 == 0:
        orig_dt = a_big.dtype
        ab = a_big if a_big.dtype == torch.bfloat16 else a_big.to(torch.bfloat16)
        bb = b_rank if b_rank.dtype == torch.bfloat16 else b_rank.to(torch.bfloat16)
        out = grouped_lora_wgrad_mm(ab, bb, offs, trans_out=trans_out, alpha=alpha)
        return out if out.dtype == orig_dt else out.to(orig_dt)
    out = _grouped_mm_2d2d_t(b_rank, a_big, offs) if trans_out else _grouped_mm_2d2d_t(a_big, b_rank, offs)
    if alpha != 1.0:
        out.mul_(alpha)
    return out


def _dequant_rotated(x_q: torch.Tensor, scales: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Dequantize [T_cat, D] int8/fp8 with 1D [T_cat] or 2D [T_cat, D//128] float32 scales."""
    xf = x_q.to(torch.float32)
    if scales.dim() == 1:
        out = xf * scales.unsqueeze(1)
    else:
        t_cat, d = xf.shape
        out = (xf.view(t_cat, d // 128, 128) * scales.unsqueeze(-1)).view(t_cat, d)
    return out.to(out_dtype)


def _compute_rotated_wgrad(
    x_rot_q: torch.Tensor,
    x_scales: torch.Tensor,
    dy_rot_q: torch.Tensor,
    dy_scales: torch.Tensor,
    offsets: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    expert_start: int = 0,
    expert_end: Optional[int] = None,
) -> torch.Tensor:
    """Compute rotated-basis full-rank wgrad dW_hat[e] = X_rot_e^T @ dY_rot_e -> [E_chunk, K, N].

    Automatically dispatches to `@kernel-core`'s INT8/FP8 Tensor-Core `exl3_grouped_wgrad`
    when available (supporting expert chunking to cap transient VRAM on 120B-320B MoEs!),
    otherwise falls back to fast dequant + sm_120 `torch._grouped_mm`.
    """
    core_wgrad = getattr(exl3_core, "exl3_grouped_wgrad", None)
    if core_wgrad is not None:
        return core_wgrad(
            x_rot_q, x_scales, dy_rot_q, dy_scales, offsets,
            out_dtype=out_dtype, expert_start=expert_start, expert_end=expert_end,
        )
    x_bf16 = _dequant_rotated(x_rot_q, x_scales, torch.bfloat16)
    dy_bf16 = _dequant_rotated(dy_rot_q, dy_scales, torch.bfloat16)
    dw = _grouped_mm_2d2d_t(x_bf16, dy_bf16, offsets)
    if expert_start != 0 or expert_end is not None:
        dw = dw[expert_start:expert_end].contiguous()
    return dw if dw.dtype == out_dtype else dw.to(out_dtype)


def _dispatch_direct_wgrad(
    layer_ref,
    proj_name: str,
    x_rot_q: torch.Tensor,
    x_scales: torch.Tensor,
    dy_rot_q: torch.Tensor,
    dy_scales: torch.Tensor,
    offsets: torch.Tensor,
    counts: torch.Tensor,
    out_dtype: torch.dtype,
):
    """Compute & deliver rotated-space wgrad (supports optional expert-chunked streaming!)."""
    chunk_sz = getattr(layer_ref, "wgrad_expert_chunk", None)
    chunk_hook = getattr(layer_ref, "wgrad_chunk_hook", None)
    if chunk_sz is not None and chunk_hook is not None:
        E = offsets.shape[0]
        layer_ref.last_expert_counts = counts
        for e0 in range(0, E, int(chunk_sz)):
            e1 = min(E, e0 + int(chunk_sz))
            dw_c = _compute_rotated_wgrad(
                x_rot_q, x_scales, dy_rot_q, dy_scales, offsets,
                out_dtype=out_dtype, expert_start=e0, expert_end=e1,
            )
            chunk_hook(layer_ref, proj_name, dw_c, counts[e0:e1], e0, e1)
            del dw_c
    else:
        dw = _compute_rotated_wgrad(
            x_rot_q, x_scales, dy_rot_q, dy_scales, offsets, out_dtype=out_dtype
        )
        layer_ref._deliver_wgrad(proj_name, dw, counts)
        del dw


# ============================================================================
# Unified Autograd Function (Direct Full-Rank / H-LoRA / PEFT LoRA + suh/svh)
# ============================================================================

class _EXL3MoEFunction(torch.autograd.Function):
    """Fused EXL3 MoE forward & backward supporting Direct, H-LoRA, and PEFT modes."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,                      # [T, H]
        topk_idx: torch.Tensor,               # [T, k] int32/int64
        topk_weights: torch.Tensor,           # [T, k] float/bf16
        suh_gu: torch.Tensor,                 # [E, H]
        svh_gu: torch.Tensor,                 # [E, 2*I]
        suh_dn: torch.Tensor,                 # [E, I]
        svh_dn: torch.Tensor,                 # [E, H]
        lora_a_gu: Optional[torch.Tensor],    # [E, H, r] or None
        lora_b_gu: Optional[torch.Tensor],    # [E, r, 2*I] or None
        lora_a_dn: Optional[torch.Tensor],    # [E, I, r] or None
        lora_b_dn: Optional[torch.Tensor],    # [E, r, H] or None
        direct_grad_anchor: Optional[torch.Tensor],  # 1-elem anchor ensuring grad_fn attaches in direct mode even when x & probs are frozen!
        trellis_gu: torch.Tensor,             # [E, H//16, (2*I)//16, 16*K_bpw] int16 (frozen/direct-updated buffer)
        trellis_dn: torch.Tensor,             # [E, I//16, H//16, 16*K_bpw] int16
        K_bpw: float,
        mode: str,                            # "direct" | "hlora" | "peft"
        lora_scale_gu: float,
        lora_scale_dn: float,
        quant_dtype: str,                     # "int8" | "fp8"
        block_scale: bool,
        selective_recompute: bool,
        wgrad_dtype: torch.dtype,
        activation: str,                      # "silu" | "situ_softcap"
        cap_g: float,
        cap_u: float,
        layer_ref,                            # EXL3MoELayer instance (for direct wgrad delivery)
    ):
        T, H = x.shape
        E = trellis_gu.shape[0]
        I = trellis_dn.shape[1] * 16
        act_dtype = x.dtype

        # 0. Zero-CPU-sync routing metadata
        routing = build_moe_routing(topk_idx, topk_weights, E)
        src_tok = routing["src_tok"]
        row_eid = routing["row_expert_id"]
        offsets = routing["offsets"]
        inv_perm = routing["inv_perm"]
        perm = routing["perm"]
        sorted_probs = routing["sorted_probs"]
        counts = routing["counts"]

        train_suh_gu = suh_gu.requires_grad
        train_svh_gu = svh_gu.requires_grad
        train_suh_dn = suh_dn.requires_grad
        train_svh_dn = svh_dn.requires_grad
        need_d_probs = topk_weights.requires_grad

        # 1. Fused gather + suh_gu + H_128 + quant
        need_x_gathered = (mode == "peft")
        need_x_rot = (mode == "hlora")
        x_q, x_scales, x_gathered, x_rot = fused_gather_had128_quant(
            x,
            src_tok,
            row_eid,
            suh_gu,
            quant_dtype=quant_dtype,
            block_scale=block_scale,
            save_x_gathered=need_x_gathered,
            save_x_rot=need_x_rot,
        )

        # 2. gate_up projection (base EXL3 + optional LoRA/H-LoRA)
        svh_gu_for_gemm = None if train_svh_gu else svh_gu
        v_base_gu = exl3_core.exl3_grouped_gemm_fwd(
            x_q, x_scales, trellis_gu, svh_gu_for_gemm, offsets, K_bpw, out_dtype=act_dtype
        )

        h_gu = None
        v_gu_saved = None
        if mode == "direct":
            if train_svh_gu:
                v_gu_saved = v_base_gu
                gu = fused_expert_scale_fwd(v_base_gu, svh_gu, row_eid, inplace=False)
            else:
                gu = v_base_gu
        elif mode == "hlora":
            r = lora_a_gu.shape[2]
            h_gu = _lora_in_mm(x_rot, lora_a_gu, offsets, trans_w=False, alpha=1.0)
            b_eff_gu = had128_rows(
                lora_b_gu.contiguous(),
                post_scale=(None if train_svh_gu else svh_gu),
                rows_per_group=r,
            )
            v_tot_gu = _lora_out_mm(h_gu, b_eff_gu, offsets, trans_w=False, alpha=lora_scale_gu, out_add=v_base_gu)
            if train_svh_gu:
                v_gu_saved = v_tot_gu
                gu = fused_expert_scale_fwd(v_tot_gu, svh_gu, row_eid, inplace=False)
            else:
                gu = v_tot_gu
        elif mode == "peft":
            h_gu = _lora_in_mm(x_gathered, lora_a_gu, offsets, trans_w=False, alpha=1.0)
            if train_svh_gu:
                v_gu_saved = v_base_gu
                gu_base = fused_expert_scale_fwd(v_base_gu, svh_gu, row_eid, inplace=False)
                gu = _lora_out_mm(h_gu, lora_b_gu, offsets, trans_w=False, alpha=lora_scale_gu, out_add=gu_base)
            else:
                gu = _lora_out_mm(h_gu, lora_b_gu, offsets, trans_w=False, alpha=lora_scale_gu, out_add=v_base_gu)
        else:
            raise ValueError(f"Unknown mode={mode!r}")

        # 3. Fused SwiGLU / situ_softcap + suh_dn + H_128 + quant
        need_act_fwd = (mode == "peft") or train_suh_dn
        need_act_rot_fwd = (mode == "hlora")
        act_q, act_scales, act_unrot, act_rot = fused_swiglu_had128_quant(
            gu,
            row_eid,
            suh_dn,
            quant_dtype=quant_dtype,
            block_scale=block_scale,
            save_act=need_act_fwd,
            save_act_rot=need_act_rot_fwd,
            activation=activation,
            cap_g=cap_g,
            cap_u=cap_u,
        )

        # 4. down projection (base EXL3 + optional LoRA/H-LoRA)
        svh_dn_for_gemm = None if train_svh_dn else svh_dn
        v_base_dn = exl3_core.exl3_grouped_gemm_fwd(
            act_q, act_scales, trellis_dn, svh_dn_for_gemm, offsets, K_bpw, out_dtype=act_dtype
        )

        h_dn = None
        v_dn_saved = None
        if mode == "direct":
            if train_svh_dn:
                v_dn_saved = v_base_dn
                y_exp = fused_expert_scale_fwd(v_base_dn, svh_dn, row_eid, inplace=False)
            else:
                y_exp = v_base_dn
        elif mode == "hlora":
            r = lora_a_dn.shape[2]
            h_dn = _lora_in_mm(act_rot, lora_a_dn, offsets, trans_w=False, alpha=1.0)
            b_eff_dn = had128_rows(
                lora_b_dn.contiguous(),
                post_scale=(None if train_svh_dn else svh_dn),
                rows_per_group=r,
            )
            v_tot_dn = _lora_out_mm(h_dn, b_eff_dn, offsets, trans_w=False, alpha=lora_scale_dn, out_add=v_base_dn)
            if train_svh_dn:
                v_dn_saved = v_tot_dn
                y_exp = fused_expert_scale_fwd(v_tot_dn, svh_dn, row_eid, inplace=False)
            else:
                y_exp = v_tot_dn
        else:  # peft
            h_dn = _lora_in_mm(act_unrot, lora_a_dn, offsets, trans_w=False, alpha=1.0)
            if train_svh_dn:
                v_dn_saved = v_base_dn
                y_base = fused_expert_scale_fwd(v_base_dn, svh_dn, row_eid, inplace=False)
                y_exp = _lora_out_mm(h_dn, lora_b_dn, offsets, trans_w=False, alpha=lora_scale_dn, out_add=y_base)
            else:
                y_exp = _lora_out_mm(h_dn, lora_b_dn, offsets, trans_w=False, alpha=lora_scale_dn, out_add=v_base_dn)

        # 5. Fused deterministic zero-atomic weighted scatter-add
        y_out = fused_weighted_scatter_fwd(y_exp, inv_perm, topk_weights)

        # Selective activation saving to minimize VRAM
        can_recomp_act_direct = (mode == "direct") and selective_recompute and block_scale
        save_act_q = (mode == "direct") and (not can_recomp_act_direct)
        save_act_for_bwd = ((mode == "peft") and (not selective_recompute)) or train_suh_dn
        save_act_rot_for_bwd = (mode == "hlora") and (not selective_recompute)

        ctx.save_for_backward(
            x if train_suh_gu else torch.empty(0, device=x.device, dtype=act_dtype),
            suh_gu, svh_gu, suh_dn, svh_dn,
            lora_a_gu if lora_a_gu is not None else torch.empty(0, device=x.device),
            lora_b_gu if lora_b_gu is not None else torch.empty(0, device=x.device),
            lora_a_dn if lora_a_dn is not None else torch.empty(0, device=x.device),
            lora_b_dn if lora_b_dn is not None else torch.empty(0, device=x.device),
            gu,
            y_exp if need_d_probs else torch.empty(0, device=x.device, dtype=act_dtype),
            x_q if mode == "direct" else torch.empty(0, device=x.device, dtype=torch.int8),
            x_scales if mode == "direct" else torch.empty(0, device=x.device),
            act_q if save_act_q else torch.empty(0, device=x.device, dtype=torch.int8),
            act_scales if save_act_q else torch.empty(0, device=x.device),
            x_gathered if mode == "peft" else torch.empty(0, device=x.device, dtype=act_dtype),
            x_rot if mode == "hlora" else torch.empty(0, device=x.device, dtype=act_dtype),
            h_gu if h_gu is not None else torch.empty(0, device=x.device, dtype=act_dtype),
            h_dn if h_dn is not None else torch.empty(0, device=x.device, dtype=act_dtype),
            act_unrot if save_act_for_bwd else torch.empty(0, device=x.device, dtype=act_dtype),
            act_rot if save_act_rot_for_bwd else torch.empty(0, device=x.device, dtype=act_dtype),
            v_gu_saved if v_gu_saved is not None else torch.empty(0, device=x.device, dtype=act_dtype),
            v_dn_saved if v_dn_saved is not None else torch.empty(0, device=x.device, dtype=act_dtype),
            src_tok, perm, inv_perm, sorted_probs, row_eid, offsets, counts,
        )
        # Non-differentiable constant/side-effect handles on ctx
        ctx.trellis_gu = trellis_gu
        ctx.trellis_dn = trellis_dn
        ctx.K_bpw = K_bpw
        ctx.mode = mode
        ctx.lora_scale_gu = lora_scale_gu
        ctx.lora_scale_dn = lora_scale_dn
        ctx.quant_dtype = quant_dtype
        ctx.block_scale = block_scale
        ctx.selective_recompute = selective_recompute
        ctx.can_recomp_act_direct = can_recomp_act_direct
        ctx.wgrad_dtype = wgrad_dtype
        ctx.activation = activation
        ctx.cap_g = cap_g
        ctx.cap_u = cap_u
        ctx.layer_ref = layer_ref
        ctx.topk_shape = topk_weights.shape
        ctx.topk_dtype = topk_weights.dtype
        return y_out

    @staticmethod
    def backward(ctx, dy_out: torch.Tensor):
        (
            x_saved,
            suh_gu, svh_gu, suh_dn, svh_dn,
            lora_a_gu, lora_b_gu, lora_a_dn, lora_b_dn,
            gu, y_exp_saved,
            x_q_saved, x_scales_saved,
            act_q_saved, act_scales_saved,
            x_gathered_saved, x_rot_saved,
            h_gu_saved, h_dn_saved,
            act_unrot_saved, act_rot_saved,
            v_gu_saved, v_dn_saved,
            src_tok, perm, inv_perm, sorted_probs, row_eid, offsets, counts,
        ) = ctx.saved_tensors

        mode = ctx.mode
        K_bpw = ctx.K_bpw
        lora_scale_gu = ctx.lora_scale_gu
        lora_scale_dn = ctx.lora_scale_dn
        quant_dtype = ctx.quant_dtype
        block_scale = ctx.block_scale
        selective_recompute = ctx.selective_recompute
        act_dtype = dy_out.dtype
        dy_out = dy_out.contiguous()

        need_x = ctx.needs_input_grad[0]
        need_d_probs = ctx.needs_input_grad[2]
        train_suh_gu = ctx.needs_input_grad[3]
        train_svh_gu = ctx.needs_input_grad[4]
        train_suh_dn = ctx.needs_input_grad[5]
        train_svh_dn = ctx.needs_input_grad[6]
        need_a_gu = ctx.needs_input_grad[7]
        need_b_gu = ctx.needs_input_grad[8]
        need_a_dn = ctx.needs_input_grad[9]
        need_b_dn = ctx.needs_input_grad[10]

        d_topk_weights = None
        d_suh_gu = None
        d_svh_gu = None
        d_suh_dn = None
        d_svh_dn = None
        d_a_gu = None
        d_b_gu = None
        d_a_dn = None
        d_b_dn = None

        # ------------------------------------------------------------------
        # B1. Fused scatter backward + d_probs + svh_dn + H_128 + quant
        # ------------------------------------------------------------------
        need_dy_exp = (mode == "peft") or train_svh_dn
        need_dy_rot = (mode == "hlora")
        dy_q, dy_scales, d_probs_flat, dy_exp, dy_rot = fused_scatter_bwd_had128_quant(
            dy_out,
            y_exp_saved if need_d_probs else None,
            src_tok, perm, sorted_probs, row_eid, svh_dn,
            quant_dtype=quant_dtype,
            block_scale=block_scale,
            compute_d_probs=need_d_probs,
            save_dy_exp=need_dy_exp,
            save_dy_rot=need_dy_rot,
        )
        if need_d_probs:
            d_topk_weights = d_probs_flat.view(ctx.topk_shape).to(ctx.topk_dtype)

        if train_svh_dn:
            d_svh_dn_f32, _ = fused_expert_scale_bwd(
                dy_exp, v_dn_saved, svh_dn, offsets, src_tok=None, write_scaled_dx=False
            )
            d_svh_dn = d_svh_dn_f32.to(svh_dn.dtype)

        # ------------------------------------------------------------------
        # B2. Down projection dgrad (+ LoRA d_h_dn, dB_dn, and optional direct wgrad)
        # ------------------------------------------------------------------
        # Always read trellis from layer_ref so async pinned-SysRAM offload staging works seamlessly!
        trellis_dn_cur = ctx.layer_ref.trellis_dn
        trellis_gu_cur = ctx.layer_ref.trellis_gu

        suh_dn_for_dgrad = None if train_suh_dn else suh_dn
        d_act_base = exl3_core.exl3_grouped_dgrad(
            dy_q, dy_scales, trellis_dn_cur, suh_dn_for_dgrad, offsets, K_bpw, out_dtype=act_dtype
        )

        # In direct mode when act_q was saved, compute down wgrad now and release dy_q early
        if mode == "direct" and not ctx.can_recomp_act_direct:
            _dispatch_direct_wgrad(
                ctx.layer_ref, "down", act_q_saved, act_scales_saved, dy_q, dy_scales,
                offsets, counts, ctx.wgrad_dtype,
            )

        d_h_dn = None
        if mode == "direct":
            if train_suh_dn:
                d_suh_dn_f32, d_act = fused_expert_scale_bwd(
                    d_act_base, act_unrot_saved, suh_dn, offsets,
                    src_tok=None, write_scaled_dx=True, inplace_dx=True,
                )
                d_suh_dn = d_suh_dn_f32.to(suh_dn.dtype)
            else:
                d_act = d_act_base
        elif mode == "hlora":
            r = lora_a_dn.shape[2]
            if need_b_dn:
                d_b_dn = _lora_wgrad_mm(dy_rot, h_dn_saved, offsets, trans_out=True, alpha=lora_scale_dn).to(lora_b_dn.dtype)
            d_h_dn = _lora_in_mm(dy_rot, lora_b_dn, offsets, trans_w=True, alpha=lora_scale_dn)
            # d_act_lora = d_h_dn @ ((A_hat_dn^T @ H_128) * suh_dn_opt), fused in-place into d_act_base!
            a_eff_dn_t = had128_rows(
                lora_a_dn.transpose(1, 2).contiguous(),
                post_scale=(None if train_suh_dn else suh_dn),
                rows_per_group=r,
            )
            d_act_tot = _lora_out_mm(d_h_dn, a_eff_dn_t, offsets, trans_w=False, alpha=1.0, out_add=d_act_base)
            if train_suh_dn:
                d_suh_dn_f32, d_act = fused_expert_scale_bwd(
                    d_act_tot, act_unrot_saved, suh_dn, offsets,
                    src_tok=None, write_scaled_dx=True, inplace_dx=True,
                )
                d_suh_dn = d_suh_dn_f32.to(suh_dn.dtype)
            else:
                d_act = d_act_tot
        else:  # peft
            if need_b_dn:
                d_b_dn = _lora_wgrad_mm(dy_exp, h_dn_saved, offsets, trans_out=True, alpha=lora_scale_dn).to(lora_b_dn.dtype)
            d_h_dn = _lora_in_mm(dy_exp, lora_b_dn, offsets, trans_w=True, alpha=lora_scale_dn)
            if train_suh_dn:
                d_suh_dn_f32, d_act_scaled_base = fused_expert_scale_bwd(
                    d_act_base, act_unrot_saved, suh_dn, offsets,
                    src_tok=None, write_scaled_dx=True, inplace_dx=True,
                )
                d_suh_dn = d_suh_dn_f32.to(suh_dn.dtype)
                d_act = _lora_out_mm(d_h_dn, lora_a_dn, offsets, trans_w=True, alpha=1.0, out_add=d_act_scaled_base)
            else:
                d_act = _lora_out_mm(d_h_dn, lora_a_dn, offsets, trans_w=True, alpha=1.0, out_add=d_act_base)

        # ------------------------------------------------------------------
        # B3. Fused SwiGLU backward + svh_gu + H_128 + quant (+ free act recompute!)
        # ------------------------------------------------------------------
        recomp_mode = 0
        if mode == "direct" and ctx.can_recomp_act_direct:
            recomp_mode = 3  # recompute quantized (act_rot_q, act_scales)
        elif mode == "hlora" and selective_recompute and need_a_dn:
            recomp_mode = 2  # recompute act_rot
        elif mode == "peft" and selective_recompute and (not train_suh_dn) and need_a_dn:
            recomp_mode = 1  # recompute unrotated act

        need_dgu_unrot = (mode == "peft") or train_svh_gu
        need_dgu_rot = (mode == "hlora")

        dgu_q, dgu_scales, dgu_unrot, dgu_rot, act_recomp = fused_swiglu_bwd_had128_quant(
            d_act, gu, row_eid, svh_gu,
            suh_dn=(suh_dn if recomp_mode >= 2 else None),
            quant_dtype=quant_dtype,
            block_scale=block_scale,
            save_dgu=need_dgu_unrot,
            save_dgu_rot=need_dgu_rot,
            recomp_act_mode=recomp_mode,
            activation=ctx.activation,
            cap_g=ctx.cap_g,
            cap_u=ctx.cap_u,
        )

        # Finish down wgrad / dA_dn using saved or freshly recomputed activation
        if mode == "direct" and ctx.can_recomp_act_direct:
            act_q_rc, act_sc_rc = act_recomp
            _dispatch_direct_wgrad(
                ctx.layer_ref, "down", act_q_rc, act_sc_rc, dy_q, dy_scales,
                offsets, counts, ctx.wgrad_dtype,
            )
            del act_q_rc, act_sc_rc
        elif mode == "hlora" and need_a_dn:
            act_rot_for_wgrad = act_recomp if recomp_mode == 2 else act_rot_saved
            d_a_dn = _lora_wgrad_mm(act_rot_for_wgrad, d_h_dn, offsets, trans_out=False, alpha=1.0).to(lora_a_dn.dtype)
        elif mode == "peft" and need_a_dn:
            act_for_wgrad = act_recomp if recomp_mode == 1 else act_unrot_saved
            d_a_dn = _lora_wgrad_mm(act_for_wgrad, d_h_dn, offsets, trans_out=False, alpha=1.0).to(lora_a_dn.dtype)

        if train_svh_gu:
            d_svh_gu_f32, _ = fused_expert_scale_bwd(
                dgu_unrot, v_gu_saved, svh_gu, offsets, src_tok=None, write_scaled_dx=False
            )
            d_svh_gu = d_svh_gu_f32.to(svh_gu.dtype)

        # ------------------------------------------------------------------
        # B4. GateUp wgrad & dgrad
        # ------------------------------------------------------------------
        if mode == "direct":
            _dispatch_direct_wgrad(
                ctx.layer_ref, "gate_up", x_q_saved, x_scales_saved, dgu_q, dgu_scales,
                offsets, counts, ctx.wgrad_dtype,
            )

        d_x = None
        if need_x or train_suh_gu or need_a_gu or need_b_gu:
            d_h_gu = None
            if mode == "hlora":
                if need_b_gu:
                    d_b_gu = _lora_wgrad_mm(dgu_rot, h_gu_saved, offsets, trans_out=True, alpha=lora_scale_gu).to(lora_b_gu.dtype)
                if need_a_gu or need_x or train_suh_gu:
                    d_h_gu = _lora_in_mm(dgu_rot, lora_b_gu, offsets, trans_w=True, alpha=lora_scale_gu)
                if need_a_gu:
                    d_a_gu = _lora_wgrad_mm(x_rot_saved, d_h_gu, offsets, trans_out=False, alpha=1.0).to(lora_a_gu.dtype)
            elif mode == "peft":
                if need_b_gu:
                    d_b_gu = _lora_wgrad_mm(dgu_unrot, h_gu_saved, offsets, trans_out=True, alpha=lora_scale_gu).to(lora_b_gu.dtype)
                if need_a_gu or need_x:
                    d_h_gu = _lora_in_mm(dgu_unrot, lora_b_gu, offsets, trans_w=True, alpha=lora_scale_gu)
                if need_a_gu:
                    d_a_gu = _lora_wgrad_mm(x_gathered_saved, d_h_gu, offsets, trans_out=False, alpha=1.0).to(lora_a_gu.dtype)

            if need_x or train_suh_gu:
                suh_gu_for_dgrad = None if train_suh_gu else suh_gu
                dx_base = exl3_core.exl3_grouped_dgrad(
                    dgu_q, dgu_scales, trellis_gu_cur, suh_gu_for_dgrad, offsets, K_bpw, out_dtype=act_dtype
                )
                if mode == "direct":
                    if train_suh_gu:
                        d_suh_gu_f32, dx_exp = fused_expert_scale_bwd(
                            dx_base, x_saved, suh_gu, offsets,
                            src_tok=src_tok, write_scaled_dx=need_x, inplace_dx=True,
                        )
                        d_suh_gu = d_suh_gu_f32.to(suh_gu.dtype)
                    else:
                        dx_exp = dx_base
                elif mode == "hlora":
                    r = lora_a_gu.shape[2]
                    a_eff_gu_t = had128_rows(
                        lora_a_gu.transpose(1, 2).contiguous(),
                        post_scale=(None if train_suh_gu else suh_gu),
                        rows_per_group=r,
                    )
                    dx_tot = _lora_out_mm(d_h_gu, a_eff_gu_t, offsets, trans_w=False, alpha=1.0, out_add=dx_base)
                    if train_suh_gu:
                        d_suh_gu_f32, dx_exp = fused_expert_scale_bwd(
                            dx_tot, x_saved, suh_gu, offsets,
                            src_tok=src_tok, write_scaled_dx=need_x, inplace_dx=True,
                        )
                        d_suh_gu = d_suh_gu_f32.to(suh_gu.dtype)
                    else:
                        dx_exp = dx_tot
                else:  # peft
                    if train_suh_gu:
                        d_suh_gu_f32, dx_base_sc = fused_expert_scale_bwd(
                            dx_base, x_saved, suh_gu, offsets,
                            src_tok=src_tok, write_scaled_dx=need_x, inplace_dx=True,
                        )
                        d_suh_gu = d_suh_gu_f32.to(suh_gu.dtype)
                        dx_exp = _lora_out_mm(d_h_gu, lora_a_gu, offsets, trans_w=True, alpha=1.0, out_add=dx_base_sc) if need_x else None
                    else:
                        dx_exp = _lora_out_mm(d_h_gu, lora_a_gu, offsets, trans_w=True, alpha=1.0, out_add=dx_base) if need_x else None

                if need_x:
                    d_x = fused_gather_bwd_reduce(dx_exp, inv_perm)

        return (
            d_x, None, d_topk_weights,
            d_suh_gu, d_svh_gu, d_suh_dn, d_svh_dn,
            d_a_gu, d_b_gu, d_a_dn, d_b_dn,
            None,
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
        )


# ============================================================================
# User-Facing PyTorch Module: EXL3MoELayer
# ============================================================================

class EXL3MoELayer(nn.Module):
    """Differentiable EXL3 MoE Experts Module supporting Direct Training, H-LoRA, and PEFT LoRA.

    Packed EXL3 trellises (`trellis_gu`, `trellis_dn`) live as non-parameter buffers in native
    ExLlamaV3 `mul1` format (`[E, K//16, N//16, int(16*K_bpw)] int16`).

    Training modes:
      - `mode="direct"`: Direct Full-Rank EXL3 Expert Training (computes rotated-space `dW_hat_gu`
        & `dW_hat_dn` directly for `@trellis-train`'s online trellis optimizers + optional trainable `suh`/`svh`).
      - `mode="hlora"`: Hadamard-basis LoRA (+ optional trainable `suh`/`svh`) + ReLoRA-EXL3 commit.
      - `mode="peft"`: Standard PEFT grouped expert LoRA (+ optional trainable `suh`/`svh`).
    """

    def __init__(
        self,
        trellis_gu: torch.Tensor,
        suh_gu: torch.Tensor,
        svh_gu: torch.Tensor,
        trellis_dn: torch.Tensor,
        suh_dn: torch.Tensor,
        svh_dn: torch.Tensor,
        K_bpw: float,
        mode: str = "direct",
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dtype: torch.dtype = torch.bfloat16,
        train_suh_svh: bool = False,
        auto_scale_hlora: bool = False,
        quant_dtype: str = "int8",
        block_scale: bool = True,
        selective_recompute: bool = True,
        wgrad_dtype: torch.dtype = torch.bfloat16,
        activation: str = "silu",
        cap_g: float = 4.0,
        cap_u: float = 25.0,
        wgrad_hook: Optional[Callable[["EXL3MoELayer", str, torch.Tensor, torch.Tensor], None]] = None,
        wgrad_expert_chunk: Optional[int] = None,
        wgrad_chunk_hook: Optional[Callable[["EXL3MoELayer", str, torch.Tensor, torch.Tensor, int, int], None]] = None,
    ):
        super().__init__()
        assert mode in ("direct", "hlora", "peft"), f"Invalid mode={mode!r}"
        assert trellis_gu.dim() == 4 and trellis_dn.dim() == 4
        E = trellis_gu.shape[0]
        H = trellis_gu.shape[1] * 16
        I = trellis_dn.shape[1] * 16
        assert trellis_gu.shape[2] * 16 == 2 * I
        assert trellis_dn.shape[2] * 16 == H

        self.num_experts = E
        self.hidden_size = H
        self.intermediate_size = I
        self.K_bpw = float(K_bpw)
        self.mode = mode
        self.lora_rank = int(lora_rank) if mode != "direct" else 0
        self.lora_alpha = float(lora_alpha)
        self.lora_scale = (float(lora_alpha) / float(lora_rank)) if mode != "direct" and lora_rank > 0 else 1.0
        self.auto_scale_hlora = bool(auto_scale_hlora)
        if mode == "hlora" and auto_scale_hlora:
            rms_gu = (suh_gu.float().pow(2).mean().sqrt() * svh_gu.float().pow(2).mean().sqrt()).item()
            rms_dn = (suh_dn.float().pow(2).mean().sqrt() * svh_dn.float().pow(2).mean().sqrt()).item()
            self.lora_scale_gu = self.lora_scale / max(rms_gu, 1e-6)
            self.lora_scale_dn = self.lora_scale / max(rms_dn, 1e-6)
        else:
            self.lora_scale_gu = self.lora_scale
            self.lora_scale_dn = self.lora_scale
        self.train_suh_svh = bool(train_suh_svh)
        self.quant_dtype = quant_dtype
        self.block_scale = bool(block_scale)
        self.selective_recompute = bool(selective_recompute)
        self.wgrad_dtype = wgrad_dtype
        self.activation = str(activation)
        self.cap_g = float(cap_g)
        self.cap_u = float(cap_u)
        self.wgrad_hook = wgrad_hook
        self.wgrad_expert_chunk = wgrad_expert_chunk
        self.wgrad_chunk_hook = wgrad_chunk_hook

        # Native packed EXL3 trellises (updated in-place by direct training / direct commit)
        self.register_buffer("trellis_gu", trellis_gu.contiguous())
        self.register_buffer("trellis_dn", trellis_dn.contiguous())

        # Per-expert Hadamard sandwich diagonal scales (optionally trainable!)
        scale_dtype = torch.bfloat16 if train_suh_svh else suh_gu.dtype
        self.suh_gu = nn.Parameter(suh_gu.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.svh_gu = nn.Parameter(svh_gu.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.suh_dn = nn.Parameter(suh_dn.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.svh_dn = nn.Parameter(svh_dn.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)

        # Direct-mode full-rank rotated-space gradient accumulators (used when wgrad_hook is None)
        self.wgrad_gu: Optional[torch.Tensor] = None
        self.wgrad_dn: Optional[torch.Tensor] = None
        self.last_expert_counts: Optional[torch.Tensor] = None
        # Non-parameter autograd anchor so mode="direct" + train_suh_svh=False always attaches grad_fn
        # even when input x and topk_weights have requires_grad=False (zero impact on .parameters()!)
        self._direct_grad_anchor: Optional[torch.Tensor] = (
            torch.zeros(1, device=trellis_gu.device, dtype=torch.float32, requires_grad=True)
            if mode == "direct"
            else None
        )

        # LoRA / H-LoRA parameters
        device = trellis_gu.device
        if mode in ("hlora", "peft"):
            r = self.lora_rank
            self.lora_a_gu = nn.Parameter(torch.empty((E, H, r), device=device, dtype=lora_dtype))
            self.lora_b_gu = nn.Parameter(torch.zeros((E, r, 2 * I), device=device, dtype=lora_dtype))
            self.lora_a_dn = nn.Parameter(torch.empty((E, I, r), device=device, dtype=lora_dtype))
            self.lora_b_dn = nn.Parameter(torch.zeros((E, r, H), device=device, dtype=lora_dtype))
            self.reset_lora_parameters()
        else:
            self.register_parameter("lora_a_gu", None)
            self.register_parameter("lora_b_gu", None)
            self.register_parameter("lora_a_dn", None)
            self.register_parameter("lora_b_dn", None)

    @torch.no_grad()
    def reset_lora_parameters(self):
        """Standard Kaiming-uniform init on A, zero init on B (exact initial base match)."""
        if self.lora_a_gu is not None:
            # Kaiming uniform matching nn.Linear(K, r): bound = sqrt(1 / K) * sqrt(3) or a=sqrt(5)
            nn.init.kaiming_uniform_(self.lora_a_gu.transpose(1, 2), a=math.sqrt(5))
            self.lora_b_gu.zero_()
            nn.init.kaiming_uniform_(self.lora_a_dn.transpose(1, 2), a=math.sqrt(5))
            self.lora_b_dn.zero_()

    def _deliver_wgrad(self, proj_name: str, dw_hat: torch.Tensor, counts: torch.Tensor):
        self.last_expert_counts = counts
        if self.wgrad_hook is not None:
            self.wgrad_hook(self, proj_name, dw_hat, counts)
            return
        if proj_name == "gate_up":
            if self.wgrad_gu is None:
                self.wgrad_gu = dw_hat
            else:
                self.wgrad_gu.add_(dw_hat)
        elif proj_name == "down":
            if self.wgrad_dn is None:
                self.wgrad_dn = dw_hat
            else:
                self.wgrad_dn.add_(dw_hat)
        else:
            raise ValueError(f"Unknown proj_name={proj_name!r}")

    def zero_wgrad(self):
        """Clear accumulated direct-mode rotated-space gradients."""
        self.wgrad_gu = None
        self.wgrad_dn = None

    def set_wgrad_hook(
        self,
        hook: Optional[Callable[["EXL3MoELayer", str, torch.Tensor, torch.Tensor], None]],
    ):
        """Attach a streaming wgrad callback (e.g., from `@trellis-train`'s direct optimizer)."""
        self.wgrad_hook = hook

    def iter_exl3_banks(self) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, float]]:
        """Return `(proj_name, trellis, suh, svh, K_bpw)` descriptors for downstream optimizers."""
        return [
            ("gate_up", self.trellis_gu, self.suh_gu, self.svh_gu, self.K_bpw),
            ("down", self.trellis_dn, self.suh_dn, self.svh_dn, self.K_bpw),
        ]

    def _trellis_buffer_names(self) -> list[str]:
        return ["trellis_gu", "trellis_dn"]

    @torch.no_grad()
    def export_peft_lora(self) -> dict[str, torch.Tensor]:
        """Export adapters in standard PEFT basis (lossless conversion if currently in H-LoRA mode)."""
        assert self.mode in ("hlora", "peft"), "export_peft_lora requires hlora or peft mode"
        if self.mode == "peft":
            return {
                "lora_a_gu": self.lora_a_gu.detach().clone(),
                "lora_b_gu": self.lora_b_gu.detach().clone(),
                "lora_a_dn": self.lora_a_dn.detach().clone(),
                "lora_b_dn": self.lora_b_dn.detach().clone(),
            }
        a_gu, b_gu = hlora_to_peft(self.lora_a_gu, self.lora_b_gu, self.suh_gu, self.svh_gu)
        a_dn, b_dn = hlora_to_peft(self.lora_a_dn, self.lora_b_dn, self.suh_dn, self.svh_dn)
        if self.lora_scale_gu != self.lora_scale:
            b_gu = b_gu * (self.lora_scale_gu / self.lora_scale)
        if self.lora_scale_dn != self.lora_scale:
            b_dn = b_dn * (self.lora_scale_dn / self.lora_scale)
        return {
            "lora_a_gu": a_gu,
            "lora_b_gu": b_gu,
            "lora_a_dn": a_dn,
            "lora_b_dn": b_dn,
        }

    @torch.no_grad()
    def export_hlora(self) -> dict[str, torch.Tensor]:
        """Export adapters in rotated H-LoRA basis (lossless conversion if currently in PEFT mode)."""
        assert self.mode in ("hlora", "peft"), "export_hlora requires hlora or peft mode"
        if self.mode == "hlora":
            return {
                "lora_a_gu": self.lora_a_gu.detach().clone(),
                "lora_b_gu": self.lora_b_gu.detach().clone(),
                "lora_a_dn": self.lora_a_dn.detach().clone(),
                "lora_b_dn": self.lora_b_dn.detach().clone(),
            }
        a_gu, b_gu = peft_to_hlora(self.lora_a_gu, self.lora_b_gu, self.suh_gu, self.svh_gu)
        a_dn, b_dn = peft_to_hlora(self.lora_a_dn, self.lora_b_dn, self.suh_dn, self.svh_dn)
        return {
            "lora_a_gu": a_gu,
            "lora_b_gu": b_gu,
            "lora_a_dn": a_dn,
            "lora_b_dn": b_dn,
        }

    @torch.no_grad()
    def switch_lora_basis_(self, target_mode: str):
        """Losslessly convert in-place between 'hlora' and 'peft' (exact function preservation)."""
        assert self.mode in ("hlora", "peft") and target_mode in ("hlora", "peft")
        if self.mode == target_mode:
            return
        if target_mode == "peft":
            d = self.export_peft_lora()
        else:
            d = self.export_hlora()
        self.lora_a_gu.copy_(d["lora_a_gu"])
        self.lora_b_gu.copy_(d["lora_b_gu"])
        self.lora_a_dn.copy_(d["lora_a_dn"])
        self.lora_b_dn.copy_(d["lora_b_dn"])
        self.mode = target_mode

    def forward(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for [..., H] tokens with [..., k] routing indices & weights."""
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_size)
        idx_2d = topk_idx.reshape(-1, topk_idx.shape[-1])
        w_2d = topk_weights.reshape(-1, topk_weights.shape[-1])

        anchor = None
        if self.mode == "direct" and torch.is_grad_enabled():
            if self._direct_grad_anchor is None or self._direct_grad_anchor.device != x_2d.device:
                self._direct_grad_anchor = torch.zeros(1, device=x_2d.device, dtype=torch.float32, requires_grad=True)
            anchor = self._direct_grad_anchor

        out_2d = _EXL3MoEFunction.apply(
            x_2d,
            idx_2d,
            w_2d,
            self.suh_gu,
            self.svh_gu,
            self.suh_dn,
            self.svh_dn,
            self.lora_a_gu,
            self.lora_b_gu,
            self.lora_a_dn,
            self.lora_b_dn,
            anchor,
            self.trellis_gu,
            self.trellis_dn,
            self.K_bpw,
            self.mode,
            self.lora_scale_gu,
            self.lora_scale_dn,
            self.quant_dtype,
            self.block_scale,
            self.selective_recompute,
            self.wgrad_dtype,
            self.activation,
            self.cap_g,
            self.cap_u,
            self,
        )
        return out_2d.view(orig_shape)

    @classmethod
    def from_exl3_banks(
        cls,
        gu_bank,
        dn_bank,
        **kwargs,
    ) -> "EXL3MoELayer":
        """Construct directly from `@baselines`'s `EXL3WeightBank` objects."""
        assert abs(gu_bank.K_bpw - dn_bank.K_bpw) < 1e-6
        return cls(
            trellis_gu=gu_bank.trellis,
            suh_gu=gu_bank.suh,
            svh_gu=gu_bank.svh,
            trellis_dn=dn_bank.trellis,
            suh_dn=dn_bank.suh,
            svh_dn=dn_bank.svh,
            K_bpw=gu_bank.K_bpw,
            **kwargs,
        )

    @classmethod
    @torch.no_grad()
    def from_fp_weights(
        cls,
        W_gate_up: torch.Tensor,
        W_down: torch.Tensor,
        K_bpw: float = 3.5,
        **kwargs,
    ) -> "EXL3MoELayer":
        """Quantize [E, H, 2*I] and [E, I, H] FP/BF16 expert weights into genuine EXL3 & wrap."""
        try:
            from .baselines.exl3_fixtures import quantize_exl3_weights
        except ImportError:
            from baselines.exl3_fixtures import quantize_exl3_weights

        gu_bank = quantize_exl3_weights(W_gate_up, K_bpw=K_bpw)
        dn_bank = quantize_exl3_weights(W_down, K_bpw=K_bpw)
        return cls.from_exl3_banks(gu_bank, dn_bank, **kwargs)


# ============================================================================
# Production Quill / Inkling-2-Small Separate Gate/Up/Down Mixed-K MoE Layer
# ============================================================================

def _normalize_tier_spec(
    spec,
    default_k: Optional[float] = None,
) -> tuple[list[tuple[float, torch.Tensor, torch.Tensor]], int, int, int]:
    """Normalize a single uniform trellis tensor or mixed-K tier collection into coalesced buckets.

    Accepts:
      - `torch.Tensor [E, tk, tn, words]` (uniform K; requires `default_k` or inferred `words/16`)
      - `dict[float, tuple[trellis, expert_ids]]`
      - `list[tuple[K_bpw, trellis, expert_ids]]`

    Automatically coalesces duplicate `K_bpw` tiers (e.g. Hot 3.0 + Mid 3.0 on `down_proj` -> 1 bucket!)
    to minimize kernel launches while preserving exact global expert IDs.
    Returns `(buckets, E_total, K_in, N_out)`.
    """
    if isinstance(spec, torch.Tensor):
        assert spec.dim() == 4
        E = spec.shape[0]
        k_bpw = float(default_k) if default_k is not None else float(spec.shape[3]) / 16.0
        eids = torch.arange(E, device=spec.device, dtype=torch.int32)
        raw = [(k_bpw, spec.contiguous(), eids)]
    elif isinstance(spec, dict):
        raw = [(float(k), v[0].contiguous(), v[1].to(dtype=torch.int32, device=v[0].device).contiguous())
               for k, v in spec.items() if v[0].shape[0] > 0]
    else:
        raw = [(float(k), tr.contiguous(), eids.to(dtype=torch.int32, device=tr.device).contiguous())
               for k, tr, eids in spec if tr.shape[0] > 0]

    assert len(raw) > 0, "Tier trellis specification must be non-empty"
    # Coalesce identical K_bpw buckets (preserving first-seen order)
    grouped: dict[float, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for k_bpw, tr, eids in raw:
        key = round(float(k_bpw) * 2.0) / 2.0
        grouped.setdefault(key, []).append((tr, eids))

    buckets: list[tuple[float, torch.Tensor, torch.Tensor]] = []
    e_total = 0
    tk0, tn0 = raw[0][1].shape[1], raw[0][1].shape[2]
    for k_bpw, items in grouped.items():
        if len(items) == 1:
            tr, eids = items[0]
        else:
            tr = torch.cat([x[0] for x in items], dim=0).contiguous()
            eids = torch.cat([x[1] for x in items], dim=0).contiguous()
        assert tr.shape[1] == tk0 and tr.shape[2] == tn0
        assert tr.shape[0] == eids.shape[0]
        buckets.append((k_bpw, tr, eids))
        e_total += tr.shape[0]

    return buckets, e_total, tk0 * 16, tn0 * 16


class _EXL3SeparateMixedKMoEFunction(torch.autograd.Function):
    """Fused autograd for Separate Gate/Up/Down Mixed-K EXL3 MoE (Inkling-2-Small / Quill)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,                      # [T, H]
        topk_idx: torch.Tensor,               # [T, k] int32/int64
        topk_weights: torch.Tensor,           # [T, k] float/bf16
        suh_g: torch.Tensor,                  # [E, H]
        svh_g: torch.Tensor,                  # [E, I]
        suh_u: torch.Tensor,                  # [E, H]
        svh_u: torch.Tensor,                  # [E, I]
        suh_dn: torch.Tensor,                 # [E, I]
        svh_dn: torch.Tensor,                 # [E, H]
        lora_a_g: Optional[torch.Tensor],     # [E, H, r] or None
        lora_b_g: Optional[torch.Tensor],     # [E, r, I] or None
        lora_a_u: Optional[torch.Tensor],     # [E, H, r] or None
        lora_b_u: Optional[torch.Tensor],     # [E, r, I] or None
        lora_a_dn: Optional[torch.Tensor],    # [E, I, r] or None
        lora_b_dn: Optional[torch.Tensor],    # [E, r, H] or None
        direct_grad_anchor: Optional[torch.Tensor],
        mode: str,
        lora_scale_g: float,
        lora_scale_u: float,
        lora_scale_dn: float,
        quant_dtype: str,
        block_scale: bool,
        selective_recompute: bool,
        wgrad_dtype: torch.dtype,
        activation: str,
        cap_g: float,
        cap_u: float,
        layer_ref,
    ):
        E = layer_ref.num_experts
        act_dtype = x.dtype

        tiers_g = layer_ref.get_tier_trellises("gate")
        tiers_u = layer_ref.get_tier_trellises("up")
        tiers_dn = layer_ref.get_tier_trellises("down")

        # 0. Zero-CPU-sync routing metadata
        routing = build_moe_routing(topk_idx, topk_weights, E)
        src_tok = routing["src_tok"]
        row_eid = routing["row_expert_id"]
        offsets = routing["offsets"]
        inv_perm = routing["inv_perm"]
        perm = routing["perm"]
        sorted_probs = routing["sorted_probs"]
        counts = routing["counts"]

        train_suh_g = suh_g.requires_grad
        train_svh_g = svh_g.requires_grad
        train_suh_u = suh_u.requires_grad
        train_svh_u = svh_u.requires_grad
        train_suh_dn = suh_dn.requires_grad
        train_svh_dn = svh_dn.requires_grad
        need_d_probs = topk_weights.requires_grad

        # 1. Separate fused gather + suh_{g,u} + H_128 + quant (x_gathered saved once for PEFT!)
        need_x_gathered = (mode == "peft")
        need_x_rot = (mode == "hlora")
        x_q_g, x_sc_g, x_gathered, x_rot_g = fused_gather_had128_quant(
            x, src_tok, row_eid, suh_g,
            quant_dtype=quant_dtype, block_scale=block_scale,
            save_x_gathered=need_x_gathered, save_x_rot=need_x_rot,
        )
        x_q_u, x_sc_u, _, x_rot_u = fused_gather_had128_quant(
            x, src_tok, row_eid, suh_u,
            quant_dtype=quant_dtype, block_scale=block_scale,
            save_x_gathered=False, save_x_rot=need_x_rot,
        )

        # Helper for base mixed-K forward + direct/hlora/peft + optional trainable svh
        def _proj_fwd(x_q_p, x_sc_p, tiers_p, svh_p, train_svh_p, x_rot_p, x_unrot_p, la_p, lb_p, lscale_p):
            v_base = exl3_core.exl3_grouped_mixed_k_fwd(
                x_q_p, x_sc_p, tiers_p, (None if train_svh_p else svh_p), offsets, out_dtype=act_dtype
            )
            h_p = None
            v_saved = None
            if mode == "direct":
                if train_svh_p:
                    v_saved = v_base
                    out_p = fused_expert_scale_fwd(v_base, svh_p, row_eid, inplace=False)
                else:
                    out_p = v_base
            elif mode == "hlora":
                r = la_p.shape[2]
                h_p = _lora_in_mm(x_rot_p, la_p, offsets, trans_w=False, alpha=1.0)
                b_eff = had128_rows(
                    lb_p.contiguous(),
                    post_scale=(None if train_svh_p else svh_p),
                    rows_per_group=r,
                )
                v_tot = _lora_out_mm(h_p, b_eff, offsets, trans_w=False, alpha=lscale_p, out_add=v_base)
                if train_svh_p:
                    v_saved = v_tot
                    out_p = fused_expert_scale_fwd(v_tot, svh_p, row_eid, inplace=False)
                else:
                    out_p = v_tot
            else:  # peft
                h_p = _lora_in_mm(x_unrot_p, la_p, offsets, trans_w=False, alpha=1.0)
                if train_svh_p:
                    v_saved = v_base
                    y_base = fused_expert_scale_fwd(v_base, svh_p, row_eid, inplace=False)
                    out_p = _lora_out_mm(h_p, lb_p, offsets, trans_w=False, alpha=lscale_p, out_add=y_base)
                else:
                    out_p = _lora_out_mm(h_p, lb_p, offsets, trans_w=False, alpha=lscale_p, out_add=v_base)
            return out_p, h_p, v_saved

        # 2a & 2b. Separate mixed-K gate & up projections
        g, h_g, v_g_saved = _proj_fwd(
            x_q_g, x_sc_g, tiers_g, svh_g, train_svh_g, x_rot_g, x_gathered, lora_a_g, lora_b_g, lora_scale_g
        )
        u, h_u, v_u_saved = _proj_fwd(
            x_q_u, x_sc_u, tiers_u, svh_u, train_svh_u, x_rot_u, x_gathered, lora_a_u, lora_b_u, lora_scale_u
        )

        # 3. Fused situ_softcap(4,25) / SwiGLU directly from separate (g, u) + suh_dn + H_128 + quant
        need_act_fwd = (mode == "peft") or train_suh_dn
        need_act_rot_fwd = (mode == "hlora")
        act_q, act_scales, act_unrot, act_rot = fused_swiglu_had128_quant(
            g, row_eid, suh_dn,
            quant_dtype=quant_dtype, block_scale=block_scale,
            save_act=need_act_fwd, save_act_rot=need_act_rot_fwd,
            activation=activation, cap_g=cap_g, cap_u=cap_u, u_sep=u,
        )

        # 4. Mixed-K down projection
        y_exp, h_dn, v_dn_saved = _proj_fwd(
            act_q, act_scales, tiers_dn, svh_dn, train_svh_dn, act_rot, act_unrot, lora_a_dn, lora_b_dn, lora_scale_dn
        )

        # 5. Deterministic zero-atomic weighted scatter-add
        y_out = fused_weighted_scatter_fwd(y_exp, inv_perm, topk_weights)

        can_recomp_act_direct = (mode == "direct") and selective_recompute and block_scale
        save_act_q = (mode == "direct") and (not can_recomp_act_direct)
        save_act_for_bwd = ((mode == "peft") and (not selective_recompute)) or train_suh_dn
        save_act_rot_for_bwd = (mode == "hlora") and (not selective_recompute)
        need_x_saved = train_suh_g or train_suh_u

        empty_act = torch.empty(0, device=x.device, dtype=act_dtype)
        empty_i8 = torch.empty(0, device=x.device, dtype=torch.int8)
        empty_f32 = torch.empty(0, device=x.device)

        ctx.save_for_backward(
            x if need_x_saved else empty_act,
            suh_g, svh_g, suh_u, svh_u, suh_dn, svh_dn,
            lora_a_g if lora_a_g is not None else empty_f32,
            lora_b_g if lora_b_g is not None else empty_f32,
            lora_a_u if lora_a_u is not None else empty_f32,
            lora_b_u if lora_b_u is not None else empty_f32,
            lora_a_dn if lora_a_dn is not None else empty_f32,
            lora_b_dn if lora_b_dn is not None else empty_f32,
            g, u,
            y_exp if need_d_probs else empty_act,
            x_q_g if mode == "direct" else empty_i8,
            x_sc_g if mode == "direct" else empty_f32,
            x_q_u if mode == "direct" else empty_i8,
            x_sc_u if mode == "direct" else empty_f32,
            act_q if save_act_q else empty_i8,
            act_scales if save_act_q else empty_f32,
            x_gathered if mode == "peft" else empty_act,
            x_rot_g if mode == "hlora" else empty_act,
            x_rot_u if mode == "hlora" else empty_act,
            h_g if h_g is not None else empty_act,
            h_u if h_u is not None else empty_act,
            h_dn if h_dn is not None else empty_act,
            act_unrot if save_act_for_bwd else empty_act,
            act_rot if save_act_rot_for_bwd else empty_act,
            v_g_saved if v_g_saved is not None else empty_act,
            v_u_saved if v_u_saved is not None else empty_act,
            v_dn_saved if v_dn_saved is not None else empty_act,
            src_tok, perm, inv_perm, sorted_probs, row_eid, offsets, counts,
        )
        ctx.mode = mode
        ctx.lora_scale_g = lora_scale_g
        ctx.lora_scale_u = lora_scale_u
        ctx.lora_scale_dn = lora_scale_dn
        ctx.quant_dtype = quant_dtype
        ctx.block_scale = block_scale
        ctx.selective_recompute = selective_recompute
        ctx.can_recomp_act_direct = can_recomp_act_direct
        ctx.wgrad_dtype = wgrad_dtype
        ctx.activation = activation
        ctx.cap_g = cap_g
        ctx.cap_u = cap_u
        ctx.layer_ref = layer_ref
        ctx.topk_shape = topk_weights.shape
        ctx.topk_dtype = topk_weights.dtype
        return y_out

    @staticmethod
    def backward(ctx, dy_out: torch.Tensor):
        (
            x_saved,
            suh_g, svh_g, suh_u, svh_u, suh_dn, svh_dn,
            lora_a_g, lora_b_g, lora_a_u, lora_b_u, lora_a_dn, lora_b_dn,
            g_saved, u_saved, y_exp_saved,
            x_q_g_saved, x_sc_g_saved, x_q_u_saved, x_sc_u_saved,
            act_q_saved, act_scales_saved,
            x_gathered_saved, x_rot_g_saved, x_rot_u_saved,
            h_g_saved, h_u_saved, h_dn_saved,
            act_unrot_saved, act_rot_saved,
            v_g_saved, v_u_saved, v_dn_saved,
            src_tok, perm, inv_perm, sorted_probs, row_eid, offsets, counts,
        ) = ctx.saved_tensors

        mode = ctx.mode
        quant_dtype = ctx.quant_dtype
        block_scale = ctx.block_scale
        selective_recompute = ctx.selective_recompute
        act_dtype = dy_out.dtype
        dy_out = dy_out.contiguous()

        need_x = ctx.needs_input_grad[0]
        need_d_probs = ctx.needs_input_grad[2]
        train_suh_g = ctx.needs_input_grad[3]
        train_svh_g = ctx.needs_input_grad[4]
        train_suh_u = ctx.needs_input_grad[5]
        train_svh_u = ctx.needs_input_grad[6]
        train_suh_dn = ctx.needs_input_grad[7]
        train_svh_dn = ctx.needs_input_grad[8]
        need_a_g = ctx.needs_input_grad[9]
        need_b_g = ctx.needs_input_grad[10]
        need_a_u = ctx.needs_input_grad[11]
        need_b_u = ctx.needs_input_grad[12]
        need_a_dn = ctx.needs_input_grad[13]
        need_b_dn = ctx.needs_input_grad[14]

        d_x = None
        d_topk_weights = None
        d_suh_g = d_svh_g = d_suh_u = d_svh_u = d_suh_dn = d_svh_dn = None
        d_a_g = d_b_g = d_a_u = d_b_u = d_a_dn = d_b_dn = None

        tiers_g = ctx.layer_ref.get_tier_trellises("gate")
        tiers_u = ctx.layer_ref.get_tier_trellises("up")
        tiers_dn = ctx.layer_ref.get_tier_trellises("down")

        # ------------------------------------------------------------------
        # B1. Fused scatter bwd + d_probs + svh_dn + H_128 + quant
        # ------------------------------------------------------------------
        need_dy_exp = (mode == "peft") or train_svh_dn
        need_dy_rot = (mode == "hlora")
        dy_q, dy_scales, d_probs_flat, dy_exp, dy_rot = fused_scatter_bwd_had128_quant(
            dy_out,
            y_exp_saved if need_d_probs else None,
            src_tok, perm, sorted_probs, row_eid, svh_dn,
            quant_dtype=quant_dtype,
            block_scale=block_scale,
            compute_d_probs=need_d_probs,
            save_dy_exp=need_dy_exp,
            save_dy_rot=need_dy_rot,
        )
        if need_d_probs:
            d_topk_weights = d_probs_flat.view(ctx.topk_shape).to(ctx.topk_dtype)
        if train_svh_dn:
            d_svh_dn = fused_expert_scale_bwd(
                dy_exp, v_dn_saved, svh_dn, offsets, src_tok=None, write_scaled_dx=False
            )[0].to(svh_dn.dtype)

        # ------------------------------------------------------------------
        # B2. Mixed-K down dgrad (+ LoRA d_b_dn, d_h_dn, optional direct wgrad)
        # ------------------------------------------------------------------
        d_act_base = exl3_core.exl3_grouped_mixed_k_dgrad(
            dy_q, dy_scales, tiers_dn, (None if train_suh_dn else suh_dn), offsets, out_dtype=act_dtype
        )
        if mode == "direct" and not ctx.can_recomp_act_direct:
            _dispatch_direct_wgrad(
                ctx.layer_ref, "down", act_q_saved, act_scales_saved, dy_q, dy_scales,
                offsets, counts, ctx.wgrad_dtype,
            )

        d_h_dn = None
        if mode == "direct":
            if train_suh_dn:
                d_suh_dn_f32, d_act = fused_expert_scale_bwd(
                    d_act_base, act_unrot_saved, suh_dn, offsets,
                    src_tok=None, write_scaled_dx=True, inplace_dx=True,
                )
                d_suh_dn = d_suh_dn_f32.to(suh_dn.dtype)
            else:
                d_act = d_act_base
        elif mode == "hlora":
            r = lora_a_dn.shape[2]
            if need_b_dn:
                d_b_dn = _lora_wgrad_mm(dy_rot, h_dn_saved, offsets, trans_out=True, alpha=ctx.lora_scale_dn).to(lora_b_dn.dtype)
            d_h_dn = _lora_in_mm(dy_rot, lora_b_dn, offsets, trans_w=True, alpha=ctx.lora_scale_dn)
            a_eff_dn_t = had128_rows(
                lora_a_dn.transpose(1, 2).contiguous(),
                post_scale=(None if train_suh_dn else suh_dn),
                rows_per_group=r,
            )
            d_act_tot = _lora_out_mm(d_h_dn, a_eff_dn_t, offsets, trans_w=False, alpha=1.0, out_add=d_act_base)
            if train_suh_dn:
                d_suh_dn_f32, d_act = fused_expert_scale_bwd(
                    d_act_tot, act_unrot_saved, suh_dn, offsets,
                    src_tok=None, write_scaled_dx=True, inplace_dx=True,
                )
                d_suh_dn = d_suh_dn_f32.to(suh_dn.dtype)
            else:
                d_act = d_act_tot
        else:  # peft
            if need_b_dn:
                d_b_dn = _lora_wgrad_mm(dy_exp, h_dn_saved, offsets, trans_out=True, alpha=ctx.lora_scale_dn).to(lora_b_dn.dtype)
            d_h_dn = _lora_in_mm(dy_exp, lora_b_dn, offsets, trans_w=True, alpha=ctx.lora_scale_dn)
            if train_suh_dn:
                d_suh_dn_f32, d_act_sc = fused_expert_scale_bwd(
                    d_act_base, act_unrot_saved, suh_dn, offsets,
                    src_tok=None, write_scaled_dx=True, inplace_dx=True,
                )
                d_suh_dn = d_suh_dn_f32.to(suh_dn.dtype)
                d_act = _lora_out_mm(d_h_dn, lora_a_dn, offsets, trans_w=True, alpha=1.0, out_add=d_act_sc)
            else:
                d_act = _lora_out_mm(d_h_dn, lora_a_dn, offsets, trans_w=True, alpha=1.0, out_add=d_act_base)

        # ------------------------------------------------------------------
        # B3. Fused separate (G, U) activation backward + svh_{g,u} + H_128 + quant (+ free act recompute)
        # ------------------------------------------------------------------
        recomp_mode = 0
        if mode == "direct" and ctx.can_recomp_act_direct:
            recomp_mode = 3
        elif mode == "hlora" and selective_recompute and need_a_dn:
            recomp_mode = 2
        elif mode == "peft" and selective_recompute and (not train_suh_dn) and need_a_dn:
            recomp_mode = 1

        need_dg_du_unrot = (mode == "peft") or train_svh_g or train_svh_u
        need_dg_du_rot = (mode == "hlora")

        dg_q, dg_sc, du_q, du_sc, dg_unrot, du_unrot, dg_rot, du_rot, act_recomp = fused_swiglu_bwd_sep_had128_quant(
            d_act, g_saved, u_saved, row_eid, svh_g, svh_u,
            suh_dn=(suh_dn if recomp_mode >= 2 else None),
            quant_dtype=quant_dtype,
            block_scale=block_scale,
            save_dg_du=need_dg_du_unrot,
            save_dg_du_rot=need_dg_du_rot,
            recomp_act_mode=recomp_mode,
            activation=ctx.activation,
            cap_g=ctx.cap_g,
            cap_u=ctx.cap_u,
        )

        # Finish down wgrad / dA_dn
        if mode == "direct" and ctx.can_recomp_act_direct:
            act_q_rc, act_sc_rc = act_recomp
            _dispatch_direct_wgrad(
                ctx.layer_ref, "down", act_q_rc, act_sc_rc, dy_q, dy_scales,
                offsets, counts, ctx.wgrad_dtype,
            )
            del act_q_rc, act_sc_rc
        elif mode == "hlora" and need_a_dn:
            act_rot_for_wg = act_recomp if recomp_mode == 2 else act_rot_saved
            d_a_dn = _lora_wgrad_mm(act_rot_for_wg, d_h_dn, offsets, trans_out=False, alpha=1.0).to(lora_a_dn.dtype)
        elif mode == "peft" and need_a_dn:
            act_for_wg = act_recomp if recomp_mode == 1 else act_unrot_saved
            d_a_dn = _lora_wgrad_mm(act_for_wg, d_h_dn, offsets, trans_out=False, alpha=1.0).to(lora_a_dn.dtype)

        if train_svh_g:
            d_svh_g = fused_expert_scale_bwd(
                dg_unrot, v_g_saved, svh_g, offsets, src_tok=None, write_scaled_dx=False
            )[0].to(svh_g.dtype)
        if train_svh_u:
            d_svh_u = fused_expert_scale_bwd(
                du_unrot, v_u_saved, svh_u, offsets, src_tok=None, write_scaled_dx=False
            )[0].to(svh_u.dtype)

        # ------------------------------------------------------------------
        # B4a & B4b. Separate gate & up wgrad and dgrad
        # ------------------------------------------------------------------
        if mode == "direct":
            _dispatch_direct_wgrad(
                ctx.layer_ref, "gate", x_q_g_saved, x_sc_g_saved, dg_q, dg_sc,
                offsets, counts, ctx.wgrad_dtype,
            )
            _dispatch_direct_wgrad(
                ctx.layer_ref, "up", x_q_u_saved, x_sc_u_saved, du_q, du_sc,
                offsets, counts, ctx.wgrad_dtype,
            )

        def _proj_bwd(
            dq_p, dsc_p, d_unrot_p, d_rot_p, tiers_p, suh_p, train_suh_p,
            x_rot_p, h_p, la_p, lb_p, lscale_p, need_a_p, need_b_p,
        ):
            da_p = db_p = dsuh_p = dx_exp_p = None
            if not (need_x or train_suh_p or need_a_p or need_b_p):
                return da_p, db_p, dsuh_p, dx_exp_p

            dh_p = None
            if mode == "hlora":
                if need_b_p:
                    db_p = _lora_wgrad_mm(d_rot_p, h_p, offsets, trans_out=True, alpha=lscale_p).to(lb_p.dtype)
                if need_a_p or need_x or train_suh_p:
                    dh_p = _lora_in_mm(d_rot_p, lb_p, offsets, trans_w=True, alpha=lscale_p)
                if need_a_p:
                    da_p = _lora_wgrad_mm(x_rot_p, dh_p, offsets, trans_out=False, alpha=1.0).to(la_p.dtype)
            elif mode == "peft":
                if need_b_p:
                    db_p = _lora_wgrad_mm(d_unrot_p, h_p, offsets, trans_out=True, alpha=lscale_p).to(lb_p.dtype)
                if need_a_p or need_x:
                    dh_p = _lora_in_mm(d_unrot_p, lb_p, offsets, trans_w=True, alpha=lscale_p)
                if need_a_p:
                    da_p = _lora_wgrad_mm(x_gathered_saved, dh_p, offsets, trans_out=False, alpha=1.0).to(la_p.dtype)

            if need_x or train_suh_p:
                dx_base = exl3_core.exl3_grouped_mixed_k_dgrad(
                    dq_p, dsc_p, tiers_p, (None if train_suh_p else suh_p), offsets, out_dtype=act_dtype
                )
                if mode == "direct":
                    if train_suh_p:
                        dsuh_f32, dx_exp_p = fused_expert_scale_bwd(
                            dx_base, x_saved, suh_p, offsets,
                            src_tok=src_tok, write_scaled_dx=need_x, inplace_dx=True,
                        )
                        dsuh_p = dsuh_f32.to(suh_p.dtype)
                    else:
                        dx_exp_p = dx_base
                elif mode == "hlora":
                    r = la_p.shape[2]
                    a_eff_t = had128_rows(
                        la_p.transpose(1, 2).contiguous(),
                        post_scale=(None if train_suh_p else suh_p),
                        rows_per_group=r,
                    )
                    dx_tot = _lora_out_mm(dh_p, a_eff_t, offsets, trans_w=False, alpha=1.0, out_add=dx_base)
                    if train_suh_p:
                        dsuh_f32, dx_exp_p = fused_expert_scale_bwd(
                            dx_tot, x_saved, suh_p, offsets,
                            src_tok=src_tok, write_scaled_dx=need_x, inplace_dx=True,
                        )
                        dsuh_p = dsuh_f32.to(suh_p.dtype)
                    else:
                        dx_exp_p = dx_tot
                else:  # peft
                    if train_suh_p:
                        dsuh_f32, dx_base_sc = fused_expert_scale_bwd(
                            dx_base, x_saved, suh_p, offsets,
                            src_tok=src_tok, write_scaled_dx=need_x, inplace_dx=True,
                        )
                        dsuh_p = dsuh_f32.to(suh_p.dtype)
                        dx_exp_p = _lora_out_mm(dh_p, la_p, offsets, trans_w=True, alpha=1.0, out_add=dx_base_sc) if need_x else None
                    else:
                        dx_exp_p = _lora_out_mm(dh_p, la_p, offsets, trans_w=True, alpha=1.0, out_add=dx_base) if need_x else None
            return da_p, db_p, dsuh_p, dx_exp_p

        d_a_g, d_b_g, d_suh_g, dx_exp_g = _proj_bwd(
            dg_q, dg_sc, dg_unrot, dg_rot, tiers_g, suh_g, train_suh_g,
            x_rot_g_saved, h_g_saved, lora_a_g, lora_b_g, ctx.lora_scale_g, need_a_g, need_b_g,
        )
        d_a_u, d_b_u, d_suh_u, dx_exp_u = _proj_bwd(
            du_q, du_sc, du_unrot, du_rot, tiers_u, suh_u, train_suh_u,
            x_rot_u_saved, h_u_saved, lora_a_u, lora_b_u, ctx.lora_scale_u, need_a_u, need_b_u,
        )

        if need_x:
            dx_exp_g.add_(dx_exp_u)
            d_x = fused_gather_bwd_reduce(dx_exp_g, inv_perm)

        return (
            d_x, None, d_topk_weights,
            d_suh_g, d_svh_g, d_suh_u, d_svh_u, d_suh_dn, d_svh_dn,
            d_a_g, d_b_g, d_a_u, d_b_u, d_a_dn, d_b_dn,
            None,
            None, None, None, None, None, None, None, None, None, None, None, None,
        )


class EXL3SeparateMixedKMoELayer(nn.Module):
    """Production Quill / Inkling-2-Small Separate Gate/Up/Down Mixed-K EXL3 MoE Layer.

    Supports:
      - Separate `gate_proj` [H, I], `up_proj` [H, I], `down_proj` [I, H] EXL3 tensors with
        distinct `suh_{g,u,dn}` and `svh_{g,u,dn}` vectors (`inkd_v2` layout).
      - Arbitrary mixed-`K` bitrate tiers within every layer (e.g., Target-A `{1.5, 2.0, 3.0}`:
        Hot 22.0% `(3,3,3)`, Mid 28.6% `(2,2,3)`, Cold 49.4% `(1.5,1.5,2)` averaging ~2.15 bpw),
        dispatched zero-copy & zero-CPU-sync via `exl3_core.exl3_grouped_mixed_k_{fwd,dgrad}`!
      - Activation `activation="situ_softcap"` (`cap_g=4.0, cap_u=25.0`, uncapped `sigmoid(g)`)
        or `"silu"`, fused directly from separate `(G, U)` without any `torch.cat` HBM round-trip!
      - All 3 training modes (`"direct"`, `"hlora"`, `"peft"`) + optional trainable `suh`/`svh` +
        fast sm_120 `grouped_lora.cu` + `EXL3LayerOffloadManager` pinned-SysRAM double-buffering!
      - Exact `inkd_v2` safetensors checkpoint loader/exporter:
        `model.llm.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh,mul1}`.
    """

    def __init__(
        self,
        tier_trellises_g,
        suh_g: torch.Tensor,
        svh_g: torch.Tensor,
        tier_trellises_u,
        suh_u: torch.Tensor,
        svh_u: torch.Tensor,
        tier_trellises_dn,
        suh_dn: torch.Tensor,
        svh_dn: torch.Tensor,
        K_bpw_g: Optional[float] = None,
        K_bpw_u: Optional[float] = None,
        K_bpw_dn: Optional[float] = None,
        mode: str = "hlora",
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dtype: torch.dtype = torch.bfloat16,
        train_suh_svh: bool = False,
        auto_scale_hlora: bool = False,
        quant_dtype: str = "int8",
        block_scale: bool = True,
        selective_recompute: bool = True,
        wgrad_dtype: torch.dtype = torch.bfloat16,
        activation: str = "situ_softcap",
        cap_g: float = 4.0,
        cap_u: float = 25.0,
        wgrad_hook: Optional[Callable[["EXL3SeparateMixedKMoELayer", str, torch.Tensor, torch.Tensor], None]] = None,
        wgrad_expert_chunk: Optional[int] = None,
        wgrad_chunk_hook: Optional[Callable[["EXL3SeparateMixedKMoELayer", str, torch.Tensor, torch.Tensor, int, int], None]] = None,
    ):
        super().__init__()
        assert mode in ("direct", "hlora", "peft"), f"Invalid mode={mode!r}"

        buckets_g, Eg, Hg, Ig = _normalize_tier_spec(tier_trellises_g, default_k=K_bpw_g)
        buckets_u, Eu, Hu, Iu = _normalize_tier_spec(tier_trellises_u, default_k=K_bpw_u)
        buckets_d, Ed, Id, Hd = _normalize_tier_spec(tier_trellises_dn, default_k=K_bpw_dn)
        assert Eg == Eu == Ed and Hg == Hu == Hd and Ig == Iu == Id, (
            f"Dimension mismatch: gate=({Eg},{Hg},{Ig}), up=({Eu},{Hu},{Iu}), down=({Ed},{Id},{Hd})"
        )
        E, H, I = Eg, Hg, Ig

        self.num_experts = E
        self.hidden_size = H
        self.intermediate_size = I
        self.mode = mode
        self.lora_rank = int(lora_rank) if mode != "direct" else 0
        self.lora_alpha = float(lora_alpha)
        self.lora_scale = (float(lora_alpha) / float(lora_rank)) if mode != "direct" and lora_rank > 0 else 1.0
        self.auto_scale_hlora = bool(auto_scale_hlora)
        if mode == "hlora" and auto_scale_hlora:
            rms_g = (suh_g.float().pow(2).mean().sqrt() * svh_g.float().pow(2).mean().sqrt()).item()
            rms_u = (suh_u.float().pow(2).mean().sqrt() * svh_u.float().pow(2).mean().sqrt()).item()
            rms_d = (suh_dn.float().pow(2).mean().sqrt() * svh_dn.float().pow(2).mean().sqrt()).item()
            self.lora_scale_g = self.lora_scale / max(rms_g, 1e-6)
            self.lora_scale_u = self.lora_scale / max(rms_u, 1e-6)
            self.lora_scale_dn = self.lora_scale / max(rms_d, 1e-6)
        else:
            self.lora_scale_g = self.lora_scale
            self.lora_scale_u = self.lora_scale
            self.lora_scale_dn = self.lora_scale

        self.train_suh_svh = bool(train_suh_svh)
        self.quant_dtype = quant_dtype
        self.block_scale = bool(block_scale)
        self.selective_recompute = bool(selective_recompute)
        self.wgrad_dtype = wgrad_dtype
        self.activation = str(activation)
        self.cap_g = float(cap_g)
        self.cap_u = float(cap_u)
        self.wgrad_hook = wgrad_hook
        self.wgrad_expert_chunk = wgrad_expert_chunk
        self.wgrad_chunk_hook = wgrad_chunk_hook

        # Register tier trellises & expert-id maps as PyTorch buffers
        self._tier_meta: dict[str, list[tuple[float, str, str]]] = {}
        self._trellis_buf_order: list[str] = []
        total_bits = 0.0
        for proj_name, buckets in (("gate", buckets_g), ("up", buckets_u), ("down", buckets_d)):
            meta = []
            for ti, (kb, tr, eids) in enumerate(buckets):
                tr_name = f"trellis_{proj_name}_t{ti}"
                eid_name = f"eids_{proj_name}_t{ti}"
                self.register_buffer(tr_name, tr.contiguous())
                self.register_buffer(eid_name, eids.contiguous())
                meta.append((float(kb), tr_name, eid_name))
                self._trellis_buf_order.append(tr_name)
                total_bits += float(kb) * tr.shape[0]
            self._tier_meta[proj_name] = meta

        self.avg_bpw: float = total_bits / max(3 * E, 1)
        self.K_bpw: float = self.avg_bpw  # convenience alias for generic stats callers

        # Unified per-expert Hadamard scales [E, D] (optionally trainable!)
        scale_dtype = torch.bfloat16 if train_suh_svh else suh_g.dtype
        self.suh_g = nn.Parameter(suh_g.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.svh_g = nn.Parameter(svh_g.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.suh_u = nn.Parameter(suh_u.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.svh_u = nn.Parameter(svh_u.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.suh_dn = nn.Parameter(suh_dn.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)
        self.svh_dn = nn.Parameter(svh_dn.to(scale_dtype).contiguous().clone(), requires_grad=train_suh_svh)

        # Direct-mode full-rank rotated-space gradient accumulators
        self.wgrad_g: Optional[torch.Tensor] = None
        self.wgrad_u: Optional[torch.Tensor] = None
        self.wgrad_dn: Optional[torch.Tensor] = None
        self.last_expert_counts: Optional[torch.Tensor] = None

        device = buckets_g[0][1].device
        self._direct_grad_anchor: Optional[torch.Tensor] = (
            torch.zeros(1, device=device, dtype=torch.float32, requires_grad=True)
            if mode == "direct"
            else None
        )

        # LoRA / H-LoRA parameters (exact attribute naming matching ReLoRAEXL3Optimizer!)
        if mode in ("hlora", "peft"):
            r = self.lora_rank
            self.lora_a_g = nn.Parameter(torch.empty((E, H, r), device=device, dtype=lora_dtype))
            self.lora_b_g = nn.Parameter(torch.zeros((E, r, I), device=device, dtype=lora_dtype))
            self.lora_a_u = nn.Parameter(torch.empty((E, H, r), device=device, dtype=lora_dtype))
            self.lora_b_u = nn.Parameter(torch.zeros((E, r, I), device=device, dtype=lora_dtype))
            self.lora_a_dn = nn.Parameter(torch.empty((E, I, r), device=device, dtype=lora_dtype))
            self.lora_b_dn = nn.Parameter(torch.zeros((E, r, H), device=device, dtype=lora_dtype))
            self.reset_lora_parameters()
        else:
            for nm in ("lora_a_g", "lora_b_g", "lora_a_u", "lora_b_u", "lora_a_dn", "lora_b_dn"):
                self.register_parameter(nm, None)

    def get_tier_trellises(self, proj_name: str) -> list[tuple[float, torch.Tensor, torch.Tensor]]:
        """Return live `[(K_bpw, trellis_tier, expert_ids_tier), ...]` for `'gate'|'up'|'down'`."""
        return [(kb, getattr(self, tr_nm), getattr(self, eid_nm)) for kb, tr_nm, eid_nm in self._tier_meta[proj_name]]

    def _trellis_buffer_names(self) -> list[str]:
        return list(self._trellis_buf_order)

    def _uniform_trellis_or_none(self, proj_name: str) -> Optional[torch.Tensor]:
        meta = self._tier_meta[proj_name]
        if len(meta) == 1:
            return getattr(self, meta[0][1])
        return None

    @property
    def trellis_g(self) -> Optional[torch.Tensor]:
        return self._uniform_trellis_or_none("gate")

    @property
    def trellis_u(self) -> Optional[torch.Tensor]:
        return self._uniform_trellis_or_none("up")

    @property
    def trellis_dn(self) -> Optional[torch.Tensor]:
        return self._uniform_trellis_or_none("down")

    @property
    def K_bpw_g(self) -> float:
        m = self._tier_meta["gate"]
        return m[0][0] if len(m) == 1 else self.avg_bpw

    @property
    def K_bpw_u(self) -> float:
        m = self._tier_meta["up"]
        return m[0][0] if len(m) == 1 else self.avg_bpw

    @property
    def K_bpw_dn(self) -> float:
        m = self._tier_meta["down"]
        return m[0][0] if len(m) == 1 else self.avg_bpw

    def iter_exl3_tier_banks(self) -> list[tuple[str, float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """Return `(proj_name, K_bpw, trellis_tier, expert_ids_tier, suh_full, svh_full)` across all tiers."""
        scales = {
            "gate": (self.suh_g, self.svh_g),
            "up": (self.suh_u, self.svh_u),
            "down": (self.suh_dn, self.svh_dn),
        }
        out = []
        for proj_name in ("gate", "up", "down"):
            suh, svh = scales[proj_name]
            for kb, tr_t, eids_t in self.get_tier_trellises(proj_name):
                out.append((proj_name, kb, tr_t, eids_t, suh, svh))
        return out

    def iter_exl3_banks(self) -> list[tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, float]]:
        """Compatible bank summary for generic memory/optimizer utilities."""
        scales = {
            "gate": (self.suh_g, self.svh_g),
            "up": (self.suh_u, self.svh_u),
            "down": (self.suh_dn, self.svh_dn),
        }
        out = []
        for proj_name in ("gate", "up", "down"):
            suh, svh = scales[proj_name]
            tiers = self.get_tier_trellises(proj_name)
            if len(tiers) == 1:
                kb, tr_t, _ = tiers[0]
                out.append((proj_name, tr_t, suh, svh, kb))
            else:
                for kb, tr_t, eids_t in tiers:
                    idx = eids_t.long()
                    out.append((f"{proj_name}_k{kb:g}", tr_t, suh.index_select(0, idx), svh.index_select(0, idx), kb))
        return out

    @torch.no_grad()
    def reset_lora_parameters(self):
        if self.lora_a_g is not None:
            nn.init.kaiming_uniform_(self.lora_a_g.transpose(1, 2), a=math.sqrt(5))
            self.lora_b_g.zero_()
            nn.init.kaiming_uniform_(self.lora_a_u.transpose(1, 2), a=math.sqrt(5))
            self.lora_b_u.zero_()
            nn.init.kaiming_uniform_(self.lora_a_dn.transpose(1, 2), a=math.sqrt(5))
            self.lora_b_dn.zero_()

    def _deliver_wgrad(self, proj_name: str, dw_hat: torch.Tensor, counts: torch.Tensor):
        self.last_expert_counts = counts
        if self.wgrad_hook is not None:
            self.wgrad_hook(self, proj_name, dw_hat, counts)
            return
        if proj_name == "gate":
            self.wgrad_g = dw_hat if self.wgrad_g is None else self.wgrad_g.add_(dw_hat)
        elif proj_name == "up":
            self.wgrad_u = dw_hat if self.wgrad_u is None else self.wgrad_u.add_(dw_hat)
        elif proj_name == "down":
            self.wgrad_dn = dw_hat if self.wgrad_dn is None else self.wgrad_dn.add_(dw_hat)
        else:
            raise ValueError(f"Unknown proj_name={proj_name!r}")

    def zero_wgrad(self):
        self.wgrad_g = None
        self.wgrad_u = None
        self.wgrad_dn = None

    def set_wgrad_hook(
        self,
        hook: Optional[Callable[["EXL3SeparateMixedKMoELayer", str, torch.Tensor, torch.Tensor], None]],
    ):
        self.wgrad_hook = hook

    @torch.no_grad()
    def export_peft_lora(self) -> dict[str, torch.Tensor]:
        assert self.mode in ("hlora", "peft")
        if self.mode == "peft":
            return {
                "lora_a_g": self.lora_a_g.detach().clone(), "lora_b_g": self.lora_b_g.detach().clone(),
                "lora_a_u": self.lora_a_u.detach().clone(), "lora_b_u": self.lora_b_u.detach().clone(),
                "lora_a_dn": self.lora_a_dn.detach().clone(), "lora_b_dn": self.lora_b_dn.detach().clone(),
            }
        a_g, b_g = hlora_to_peft(self.lora_a_g, self.lora_b_g, self.suh_g, self.svh_g)
        a_u, b_u = hlora_to_peft(self.lora_a_u, self.lora_b_u, self.suh_u, self.svh_u)
        a_dn, b_dn = hlora_to_peft(self.lora_a_dn, self.lora_b_dn, self.suh_dn, self.svh_dn)
        if self.lora_scale_g != self.lora_scale:
            b_g = b_g * (self.lora_scale_g / self.lora_scale)
        if self.lora_scale_u != self.lora_scale:
            b_u = b_u * (self.lora_scale_u / self.lora_scale)
        if self.lora_scale_dn != self.lora_scale:
            b_dn = b_dn * (self.lora_scale_dn / self.lora_scale)
        return {
            "lora_a_g": a_g, "lora_b_g": b_g,
            "lora_a_u": a_u, "lora_b_u": b_u,
            "lora_a_dn": a_dn, "lora_b_dn": b_dn,
        }

    @torch.no_grad()
    def export_hlora(self) -> dict[str, torch.Tensor]:
        assert self.mode in ("hlora", "peft")
        if self.mode == "hlora":
            return {
                "lora_a_g": self.lora_a_g.detach().clone(), "lora_b_g": self.lora_b_g.detach().clone(),
                "lora_a_u": self.lora_a_u.detach().clone(), "lora_b_u": self.lora_b_u.detach().clone(),
                "lora_a_dn": self.lora_a_dn.detach().clone(), "lora_b_dn": self.lora_b_dn.detach().clone(),
            }
        a_g, b_g = peft_to_hlora(self.lora_a_g, self.lora_b_g, self.suh_g, self.svh_g)
        a_u, b_u = peft_to_hlora(self.lora_a_u, self.lora_b_u, self.suh_u, self.svh_u)
        a_dn, b_dn = peft_to_hlora(self.lora_a_dn, self.lora_b_dn, self.suh_dn, self.svh_dn)
        return {
            "lora_a_g": a_g, "lora_b_g": b_g,
            "lora_a_u": a_u, "lora_b_u": b_u,
            "lora_a_dn": a_dn, "lora_b_dn": b_dn,
        }

    @torch.no_grad()
    def switch_lora_basis_(self, target_mode: str):
        assert self.mode in ("hlora", "peft") and target_mode in ("hlora", "peft")
        if self.mode == target_mode:
            return
        d = self.export_peft_lora() if target_mode == "peft" else self.export_hlora()
        for nm in ("lora_a_g", "lora_b_g", "lora_a_u", "lora_b_u", "lora_a_dn", "lora_b_dn"):
            getattr(self, nm).copy_(d[nm])
        self.mode = target_mode

    def forward(
        self,
        x: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.hidden_size)
        idx_2d = topk_idx.reshape(-1, topk_idx.shape[-1])
        w_2d = topk_weights.reshape(-1, topk_weights.shape[-1])

        anchor = None
        if self.mode == "direct" and torch.is_grad_enabled():
            if self._direct_grad_anchor is None or self._direct_grad_anchor.device != x_2d.device:
                self._direct_grad_anchor = torch.zeros(1, device=x_2d.device, dtype=torch.float32, requires_grad=True)
            anchor = self._direct_grad_anchor

        out_2d = _EXL3SeparateMixedKMoEFunction.apply(
            x_2d, idx_2d, w_2d,
            self.suh_g, self.svh_g,
            self.suh_u, self.svh_u,
            self.suh_dn, self.svh_dn,
            self.lora_a_g, self.lora_b_g,
            self.lora_a_u, self.lora_b_u,
            self.lora_a_dn, self.lora_b_dn,
            anchor,
            self.mode,
            self.lora_scale_g,
            self.lora_scale_u,
            self.lora_scale_dn,
            self.quant_dtype,
            self.block_scale,
            self.selective_recompute,
            self.wgrad_dtype,
            self.activation,
            self.cap_g,
            self.cap_u,
            self,
        )
        return out_2d.view(orig_shape)

    @torch.no_grad()
    def to_inkd_v2_state_dict(
        self,
        layer_idx: int = 0,
        expert_subset: Optional[set[int] | list[int]] = None,
        include_mul1: bool = True,
        scale_dtype: torch.dtype = torch.float16,
    ) -> dict[str, torch.Tensor]:
        """Export exact ExLlamaV3 / `inkd_v2` tensor keys:
        `model.llm.layers.{layer_idx}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh,mul1}`.
        """
        subset = set(expert_subset) if expert_subset is not None else None
        mul1_val = torch.tensor(MUL1_MULT_U32, dtype=torch.uint32).view(torch.int32)
        sd: dict[str, torch.Tensor] = {}

        proj_specs = [
            ("gate", "gate_proj", self.suh_g, self.svh_g),
            ("up", "up_proj", self.suh_u, self.svh_u),
            ("down", "down_proj", self.suh_dn, self.svh_dn),
        ]
        for proj_key, sd_proj, suh_all, svh_all in proj_specs:
            suh_out = suh_all.detach().to(scale_dtype)
            svh_out = svh_all.detach().to(scale_dtype)
            for _, tr_t, eids_t in self.get_tier_trellises(proj_key):
                eids_cpu = eids_t.cpu().tolist()
                mul1_dev = mul1_val.to(tr_t.device)
                for local_i, global_e in enumerate(eids_cpu):
                    if subset is not None and global_e not in subset:
                        continue
                    pfx = f"model.llm.layers.{layer_idx}.mlp.experts.{global_e}.{sd_proj}"
                    sd[f"{pfx}.trellis"] = tr_t[local_i].contiguous()
                    sd[f"{pfx}.suh"] = suh_out[global_e].contiguous()
                    sd[f"{pfx}.svh"] = svh_out[global_e].contiguous()
                    if include_mul1:
                        sd[f"{pfx}.mul1"] = mul1_dev.clone()
        return sd

    @classmethod
    @torch.no_grad()
    def from_inkd_v2_state_dict(
        cls,
        state_dict: dict[str, torch.Tensor],
        layer_idx: int = 0,
        num_experts: Optional[int] = None,
        device: str | torch.device = "cuda",
        **kwargs,
    ) -> "EXL3SeparateMixedKMoELayer":
        """Load directly from exact ExLlamaV3 / `inkd_v2` safetensors dictionary.

        Supports arbitrary mixed-`K` bitrate assignments across all `E` experts and automatically
        coalesces experts sharing the same `K_bpw` per projection into contiguous GPU tier buckets!
        """
        dev = torch.device(device)
        prefix = f"model.llm.layers.{layer_idx}.mlp.experts."
        if num_experts is None:
            e_ids = set()
            for k in state_dict:
                if k.startswith(prefix):
                    rem = k[len(prefix):]
                    e_ids.add(int(rem.split(".", 1)[0]))
            assert len(e_ids) > 0, f"No experts found under prefix {prefix!r}"
            num_experts = max(e_ids) + 1
        E = int(num_experts)

        def _load_proj(sd_proj: str):
            by_k: dict[float, tuple[list[torch.Tensor], list[int]]] = {}
            suh_list = []
            svh_list = []
            for e in range(E):
                epfx = f"{prefix}{e}.{sd_proj}"
                tr = state_dict[f"{epfx}.trellis"]
                suh_list.append(state_dict[f"{epfx}.suh"].to(dev))
                svh_list.append(state_dict[f"{epfx}.svh"].to(dev))
                k_bpw = round((tr.shape[-1] / 16.0) * 2.0) / 2.0
                if k_bpw not in by_k:
                    by_k[k_bpw] = ([], [])
                by_k[k_bpw][0].append(tr.to(device=dev, dtype=torch.int16))
                by_k[k_bpw][1].append(e)
            tiers = []
            # Deterministic descending bitrate order (3.0 -> 2.0 -> 1.5)
            for kb in sorted(by_k.keys(), reverse=True):
                trs, eids = by_k[kb]
                tiers.append((
                    kb,
                    torch.stack(trs, dim=0).contiguous(),
                    torch.tensor(eids, dtype=torch.int32, device=dev),
                ))
            return tiers, torch.stack(suh_list, dim=0).contiguous(), torch.stack(svh_list, dim=0).contiguous()

        tiers_g, suh_g, svh_g = _load_proj("gate_proj")
        tiers_u, suh_u, svh_u = _load_proj("up_proj")
        tiers_d, suh_dn, svh_dn = _load_proj("down_proj")
        return cls(
            tier_trellises_g=tiers_g, suh_g=suh_g, svh_g=svh_g,
            tier_trellises_u=tiers_u, suh_u=suh_u, svh_u=svh_u,
            tier_trellises_dn=tiers_d, suh_dn=suh_dn, svh_dn=svh_dn,
            **kwargs,
        )

    @classmethod
    @torch.no_grad()
    def from_mixed_tier_fixture(cls, fixture, **kwargs) -> "EXL3SeparateMixedKMoELayer":
        """Construct directly from `@baselines`'s `MixedTierEXL3LayerFixture` (Target-A 2.15 bpw)."""
        order = ("hot", "mid", "cold")
        dev = fixture.gate_banks["hot"].trellis.device
        tiers_g, tiers_u, tiers_d = [], [], []
        suh_g_l, svh_g_l, suh_u_l, svh_u_l, suh_d_l, svh_d_l = [], [], [], [], [], []
        for t in order:
            if t not in fixture.tier_slices:
                continue
            s, e_end = fixture.tier_slices[t]
            eids = torch.arange(s, e_end, dtype=torch.int32, device=dev)
            bg, bu, bd = fixture.tier_bpw[t]
            gb, ub, db = fixture.gate_banks[t], fixture.up_banks[t], fixture.down_banks[t]
            tiers_g.append((bg, gb.trellis, eids))
            tiers_u.append((bu, ub.trellis, eids))
            tiers_d.append((bd, db.trellis, eids))
            suh_g_l.append(gb.suh); svh_g_l.append(gb.svh)
            suh_u_l.append(ub.suh); svh_u_l.append(ub.svh)
            suh_d_l.append(db.suh); svh_d_l.append(db.svh)
        return cls(
            tier_trellises_g=tiers_g,
            suh_g=torch.cat(suh_g_l, dim=0).contiguous(),
            svh_g=torch.cat(svh_g_l, dim=0).contiguous(),
            tier_trellises_u=tiers_u,
            suh_u=torch.cat(suh_u_l, dim=0).contiguous(),
            svh_u=torch.cat(svh_u_l, dim=0).contiguous(),
            tier_trellises_dn=tiers_d,
            suh_dn=torch.cat(suh_d_l, dim=0).contiguous(),
            svh_dn=torch.cat(svh_d_l, dim=0).contiguous(),
            **kwargs,
        )


Inkling2EXL3MoELayer = EXL3SeparateMixedKMoELayer


# ============================================================================
# Async Double-Buffered Pinned-SysRAM Layer Offload & Streaming Manager
# (Targets 96 GB VRAM + 122-128 GB SysRAM for 120B - 587B EXL3 MoE Training!)
# ============================================================================

class EXL3LayerOffloadManager:
    """Async double-buffered pinned-SysRAM streaming manager for multi-layer EXL3 MoEs.

    Works seamlessly with BOTH `EXL3MoELayer` (fused `gate_up`+`down`) AND
    `EXL3SeparateMixedKMoELayer` / `Inkling2EXL3MoELayer` (mixed-`K` `{1.5, 2.0, 3.0}` layers,
    even when different layers have slightly different Hot/Mid/Cold expert counts!).

    Packs all trellis buffers of each offloaded layer into a single contiguous pinned CPU pool
    and stages into `num_slots=2` flat GPU pools -> ONE contiguous PCIe Gen5 DMA per layer!
    """

    def __init__(
        self,
        layers: list[nn.Module],
        device: str | torch.device = "cuda",
        num_gpu_resident_layers: int = 0,
        num_slots: int = 2,
        writeback_on_backward: bool = False,
    ):
        assert len(layers) > 0
        assert num_slots >= 2, "Double buffering requires num_slots >= 2"
        self.layers = list(layers)
        self.num_layers = len(self.layers)
        self.device = torch.device(device)
        self.num_gpu_resident = max(0, min(int(num_gpu_resident_layers), self.num_layers))
        self.num_slots = int(num_slots)
        self.writeback_on_backward = bool(writeback_on_backward)

        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.cpu_pools: list[Optional[torch.Tensor]] = [None] * self.num_layers
        self._layer_buf_meta: list[list[tuple[str, torch.Size, int, int]]] = [[] for _ in range(self.num_layers)]
        self.is_offloaded: list[bool] = [False] * self.num_layers

        # Flat GPU staging pools (one contiguous int16 pool per slot!)
        self.slot_pools: list[torch.Tensor] = []
        self.slot_owner: list[int] = [-1] * self.num_slots
        self.slot_ready_ev: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(self.num_slots)]
        self.slot_done_ev: list[torch.cuda.Event] = [torch.cuda.Event() for _ in range(self.num_slots)]
        self.layer_wb_ev: list[Optional[torch.cuda.Event]] = [None] * self.num_layers

        # Backwards-compat attribute views
        self.cpu_trellis_gu: list[Optional[torch.Tensor]] = [None] * self.num_layers
        self.cpu_trellis_dn: list[Optional[torch.Tensor]] = [None] * self.num_layers
        self.slot_gu: list[torch.Tensor] = []
        self.slot_dn: list[torch.Tensor] = []

        # Stats
        self.total_h2d_bytes: int = 0
        self.total_d2h_bytes: int = 0
        self.h2d_hits: int = 0
        self.h2d_copies: int = 0

        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._offload_layers()

    @staticmethod
    def _buf_names(layer: nn.Module) -> list[str]:
        if hasattr(layer, "_trellis_buffer_names"):
            return layer._trellis_buffer_names()
        return ["trellis_gu", "trellis_dn"]

    @torch.no_grad()
    def _offload_layers(self):
        offload_indices = list(range(self.num_gpu_resident, self.num_layers))
        if not offload_indices:
            return

        max_pool_elems = 0
        for idx in offload_indices:
            layer = self.layers[idx]
            names = self._buf_names(layer)
            meta = []
            offset = 0
            for nm in names:
                t = getattr(layer, nm)
                assert t.dtype == torch.int16, f"Expected int16 trellis buffer {nm}, got {t.dtype}"
                n = t.numel()
                meta.append((nm, t.shape, n, offset))
                offset += n
            self._layer_buf_meta[idx] = meta
            max_pool_elems = max(max_pool_elems, offset)

        for _ in range(self.num_slots):
            self.slot_pools.append(torch.empty((max_pool_elems,), dtype=torch.int16, device=self.device))

        for idx in offload_indices:
            layer = self.layers[idx]
            meta = self._layer_buf_meta[idx]
            total_elems = meta[-1][3] + meta[-1][2] if meta else 0
            cpu_pool = torch.empty((total_elems,), dtype=torch.int16, device="cpu", pin_memory=True)
            for nm, shape, n, off in meta:
                t = getattr(layer, nm)
                cpu_pool[off:off + n].copy_(t.reshape(-1), non_blocking=False)
                # Release GPU memory (tiny 0-elem sentinel until acquired)
                setattr(layer, nm, torch.empty(0, dtype=torch.int16, device=self.device))
                if nm == "trellis_gu":
                    self.cpu_trellis_gu[idx] = cpu_pool[off:off + n].view(shape)
                elif nm == "trellis_dn":
                    self.cpu_trellis_dn[idx] = cpu_pool[off:off + n].view(shape)
            self.cpu_pools[idx] = cpu_pool
            self.is_offloaded[idx] = True

        # Populate legacy slot_gu / slot_dn views if first offloaded layer is EXL3MoELayer
        ref_meta = {nm: (shape, n, off) for nm, shape, n, off in self._layer_buf_meta[offload_indices[0]]}
        if "trellis_gu" in ref_meta and "trellis_dn" in ref_meta:
            g_sh, g_n, g_off = ref_meta["trellis_gu"]
            d_sh, d_n, d_off = ref_meta["trellis_dn"]
            for sp in self.slot_pools:
                self.slot_gu.append(sp[g_off:g_off + g_n].view(g_sh))
                self.slot_dn.append(sp[d_off:d_off + d_n].view(d_sh))

        torch.cuda.synchronize(self.device)

    def _slot_for(self, layer_idx: int) -> int:
        return (layer_idx - self.num_gpu_resident) % self.num_slots

    def prefetch(self, layer_idx: int):
        """Asynchronously prefetch layer `layer_idx`'s trellises in ONE contiguous PCIe DMA."""
        if layer_idx < 0 or layer_idx >= self.num_layers or not self.is_offloaded[layer_idx]:
            return
        slot = self._slot_for(layer_idx)
        if self.slot_owner[slot] == layer_idx:
            self.h2d_hits += 1
            return

        cpu_pool = self.cpu_pools[layer_idx]
        n = cpu_pool.numel()
        with torch.cuda.stream(self.copy_stream):
            self.copy_stream.wait_event(self.slot_done_ev[slot])
            if self.layer_wb_ev[layer_idx] is not None:
                self.copy_stream.wait_event(self.layer_wb_ev[layer_idx])
            self.slot_pools[slot][:n].copy_(cpu_pool, non_blocking=True)
            self.slot_ready_ev[slot].record(self.copy_stream)

        self.slot_owner[slot] = layer_idx
        self.h2d_copies += 1
        self.total_h2d_bytes += n * 2

    def acquire(self, layer_idx: int):
        """Make layer `layer_idx`'s trellises ready on the current compute stream."""
        if layer_idx < 0 or layer_idx >= self.num_layers or not self.is_offloaded[layer_idx]:
            return
        slot = self._slot_for(layer_idx)
        if self.slot_owner[slot] != layer_idx:
            self.prefetch(layer_idx)
        compute_stream = torch.cuda.current_stream(self.device)
        compute_stream.wait_event(self.slot_ready_ev[slot])
        layer = self.layers[layer_idx]
        sp = self.slot_pools[slot]
        for nm, shape, n, off in self._layer_buf_meta[layer_idx]:
            setattr(layer, nm, sp[off:off + n].view(shape))

    def release(self, layer_idx: int, writeback: bool = False):
        """Mark compute complete on `layer_idx` and optionally async D2H write back modified trellises."""
        if layer_idx < 0 or layer_idx >= self.num_layers or not self.is_offloaded[layer_idx]:
            return
        slot = self._slot_for(layer_idx)
        compute_stream = torch.cuda.current_stream(self.device)
        self.slot_done_ev[slot].record(compute_stream)

        if writeback:
            cpu_pool = self.cpu_pools[layer_idx]
            n = cpu_pool.numel()
            ev = torch.cuda.Event()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(self.slot_done_ev[slot])
                cpu_pool.copy_(self.slot_pools[slot][:n], non_blocking=True)
                ev.record(self.copy_stream)
            self.layer_wb_ev[layer_idx] = ev
            self.total_d2h_bytes += n * 2

    def attach_autograd_hooks(self):
        """Attach automatic forward/backward async prefetch & release hooks to all managed layers."""
        self.remove_hooks()
        for idx, layer in enumerate(self.layers):
            def _fwd_pre(mod, args, i=idx):
                self.acquire(i)
                self.prefetch(i + 1)

            def _fwd_post(mod, args, out, i=idx):
                self.release(i, writeback=False)

            def _bwd_pre(mod, grad_out, i=idx):
                self.acquire(i)
                self.prefetch(i - 1)

            def _bwd_post(mod, grad_in, grad_out, i=idx):
                self.release(i, writeback=self.writeback_on_backward)

            self._hooks.append(layer.register_forward_pre_hook(_fwd_pre))
            self._hooks.append(layer.register_forward_hook(_fwd_post))
            self._hooks.append(layer.register_full_backward_pre_hook(_bwd_pre))
            self._hooks.append(layer.register_full_backward_hook(_bwd_post))

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def synchronize(self):
        """Wait for all pending H2D/D2H transfers on copy_stream."""
        self.copy_stream.synchronize()

    def run_layer_major_forward(
        self,
        microbatch_inputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        layer_post_fn: Optional[Callable[[int, int, torch.Tensor], torch.Tensor]] = None,
    ) -> list[torch.Tensor]:
        """Layer-major micro-batched forward: amortizes PCIe H2D traffic by M = len(microbatch_inputs)x!"""
        M = len(microbatch_inputs)
        xs = [mb[0] for mb in microbatch_inputs]
        idxs = [mb[1] for mb in microbatch_inputs]
        ws = [mb[2] for mb in microbatch_inputs]

        if self.num_layers > 0:
            self.prefetch(0)
        for i, layer in enumerate(self.layers):
            self.acquire(i)
            self.prefetch(i + 1)
            for m in range(M):
                y = layer(xs[m], idxs[m], ws[m])
                if layer_post_fn is not None:
                    y = layer_post_fn(i, m, y)
                xs[m] = y
            self.release(i, writeback=False)
        return xs

    def memory_summary(self) -> dict[str, float]:
        """Return exact GPU staging/resident VRAM & pinned SysRAM footprint in MiB."""
        gpu_trellis_bytes = sum(t.numel() * t.element_size() for t in self.slot_pools)
        for i in range(self.num_gpu_resident):
            layer = self.layers[i]
            for nm in self._buf_names(layer):
                t = getattr(layer, nm)
                gpu_trellis_bytes += t.numel() * t.element_size()
        cpu_pinned_bytes = sum(t.numel() * t.element_size() for t in self.cpu_pools if t is not None)
        return {
            "num_layers": self.num_layers,
            "gpu_resident_layers": self.num_gpu_resident,
            "offloaded_layers": self.num_layers - self.num_gpu_resident,
            "gpu_trellis_mib": gpu_trellis_bytes / (1024 ** 2),
            "cpu_pinned_mib": cpu_pinned_bytes / (1024 ** 2),
            "total_h2d_mib": self.total_h2d_bytes / (1024 ** 2),
            "total_d2h_mib": self.total_d2h_bytes / (1024 ** 2),
            "h2d_copies": self.h2d_copies,
            "h2d_hits": self.h2d_hits,
        }

