"""Authentic, strong Blackwell (sm_120) MoE expert training baselines.

Implements BOTH:
  1. FULL DIRECT EXPERT TRAINING (fwd + dgrad + wgrad + optimizer + re-quant):
     - BF16DirectBaseline           (torch._grouped_mm BF16 + fused FP32 AdamW)
     - MXFP4FP8DirectBaseline       (Blackwell native Triton tl.dot_scaled MXFP4 fwd + Triton FP8 dgrad/wgrad;
                                     supports both `master_adamw` and `master_free_sr`!)
     - NVFP4FP8DirectBaseline       (Blackwell native Triton tl.dot_scaled NVFP4 fwd + Triton FP8 dgrad/wgrad;
                                     supports both `master_adamw` and `master_free_sr`!)
     - FP8DirectBaseline            (Blackwell native Triton grouped FP8 fwd/dgrad/wgrad + AdamW + requant)
     - INT8DirectBaseline           (Blackwell native Triton grouped INT8 fwd/dgrad/wgrad + AdamW + requant)
  2. QLORA EXPERT TRAINING (frozen base + grouped BF16 LoRA r=16 + fused LoRA AdamW):
     - BF16QLoRABaseline            (torch._grouped_mm BF16)
     - MXFP4FP8QLoRABaseline        (Triton MXFP4 fwd + FP8 dgrad; `fp8_cache=False` zero-extra-VRAM AND `fp8_cache=True` ceiling)
     - MXFP4W4A16Gnf4QLoRABaseline  (grouped-nf4-gemm `mxfp4_grouped.py` W4A16 fwd + recompute dgrad)
     - NVFP4FP8QLoRABaseline        (Triton NVFP4 fwd + FP8 dgrad; `fp8_cache=False` AND `fp8_cache=True`)
     - NF4GroupedQLoRABaseline      (grouped-nf4-gemm `gemm_4bit_grouped` fwd + `dgrad_4bit_grouped` bwd)
     - BNB4BitNF4QLoRABaseline      (bitsandbytes `bnb.nn.Linear4bit` NF4)
     - FP8QLoRABaseline             (Triton grouped FP8)
     - INT8QLoRABaseline            (Triton grouped INT8)
     - BNB8BitINT8QLoRABaseline     (bitsandbytes `bnb.nn.Linear8bitLt` INT8)
     - NaiveEXL3QLoRABaseline       (ExLlamaV3 `reconstruct_had_batch` -> BF16 + torch._grouped_mm, representing halo-exl3-qlora)
  3. Blackwell sm_120 Theoretical Roofline Calculator (`blackwell_roofline_ms`).
"""
from __future__ import annotations

import math
import sys
from typing import Optional

import torch
import torch.nn.functional as F

from .exl3_fixtures import EXL3WeightBank, quantize_exl3_weights, reconstruct_had_ref
from .triton_quant_ops import (
    build_gpu_tile_plan,
    dequant_mxfp4_to_fp8_transposed,
    dequant_nvfp4_to_fp8_transposed,
    dequantize_mxfp4_triton,
    dequantize_nvfp4_triton,
    grouped_bf16_gemm_triton,
    grouped_bf16_wgrad_triton,
    grouped_fp8_gemm,
    grouped_fp8_wgrad,
    grouped_int8_gemm,
    grouped_int8_wgrad,
    grouped_mxfp4_gemm,
    grouped_nvfp4_gemm,
    quantize_fp8_colwise_to_T,
    quantize_fp8_rowwise_triton,
    quantize_fp8_transposed_triton,
    quantize_int8_colwise_to_T,
    quantize_int8_rowwise_triton,
    quantize_int8_transposed_triton,
    quantize_mxfp4_triton,
    quantize_nvfp4_triton,
    sr_update_mxfp4_inplace,
    sr_update_nvfp4_inplace,
    swiglu_bwd_triton,
    weighted_scatter_bwd_triton,
)
from .workloads import MoEWorkload, RoutingPlan


GNF4_KERNEL_DIR = __import__("os").environ.get("GNF4_KERNEL_DIR", "/content/exl3_research/grouped-nf4-gemm/kernel")


def _import_gnf4():
    if GNF4_KERNEL_DIR not in sys.path:
        sys.path.insert(0, GNF4_KERNEL_DIR)
    import nf4_grouped
    import nf4_pack_ref
    import mxfp4_grouped
    import mxfp4_pack_ref
    return nf4_grouped, nf4_pack_ref, mxfp4_grouped, mxfp4_pack_ref


# ---------------------------------------------------------------------------
# Shared MoE Pipeline Primitives (SwiGLU, Gather/Scatter, Grouped BF16 LoRA)
# ---------------------------------------------------------------------------

def swiglu_fwd(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    I = gu.shape[-1] // 2
    g = gu[:, :I]
    u = gu[:, I:]
    act = F.silu(g) * u
    return act, g, u


def swiglu_bwd(d_act: torch.Tensor, g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    return swiglu_bwd_triton(d_act, g, u)


def weighted_scatter_fwd(
    y_cat: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_probs: torch.Tensor,
    T: int,
) -> torch.Tensor:
    y_out = torch.zeros((T, y_cat.shape[1]), dtype=y_cat.dtype, device=y_cat.device)
    y_out.index_add_(0, sorted_token_idx.long(), (y_cat * sorted_probs.to(y_cat.dtype).unsqueeze(-1)))
    return y_out


def weighted_scatter_bwd(
    dy_out: torch.Tensor,
    y_cat: torch.Tensor,
    sorted_token_idx: torch.Tensor,
    sorted_probs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return weighted_scatter_bwd_triton(dy_out, y_cat, sorted_token_idx, sorted_probs)


def gather_bwd(dx_cat: torch.Tensor, sorted_token_idx: torch.Tensor, T: int) -> torch.Tensor:
    dx = torch.zeros((T, dx_cat.shape[1]), dtype=dx_cat.dtype, device=dx_cat.device)
    dx.index_add_(0, sorted_token_idx.long(), dx_cat)
    return dx


class GroupedLoRAAdapters:
    """Zero-padding per-expert LoRA adapters using fast Triton grouped BF16 kernels (~30x faster than _grouped_mm at r=16)."""

    def __init__(self, E: int, H: int, I: int, r: int = 16, alpha: float = 32.0, device: str = "cuda", seed: int = 777):
        assert r % 16 == 0, "r must be a multiple of 16"
        self.E, self.H, self.I, self.r = E, H, I, r
        self.scaling = alpha / r
        gen = torch.Generator(device=device).manual_seed(seed)
        self.gu_A = torch.nn.Parameter((torch.randn((E, H, r), generator=gen, device=device) / math.sqrt(H)).to(torch.bfloat16))
        self.gu_B = torch.nn.Parameter((torch.randn((E, r, 2 * I), generator=gen, device=device) * 0.01).to(torch.bfloat16))
        self.dn_A = torch.nn.Parameter((torch.randn((E, I, r), generator=gen, device=device) / math.sqrt(I)).to(torch.bfloat16))
        self.dn_B = torch.nn.Parameter((torch.randn((E, r, H), generator=gen, device=device) * 0.01).to(torch.bfloat16))
        self.params = [self.gu_A, self.gu_B, self.dn_A, self.dn_B]
        self.opt = torch.optim.AdamW(self.params, lr=1e-4, weight_decay=0.0, fused=True)

    def fwd_delta(self, x_cat: torch.Tensor, A: torch.Tensor, B: torch.Tensor, offsets: torch.Tensor, tile_plan=None):
        h = grouped_bf16_gemm_triton(x_cat, A, offsets, scale=1.0, tile_plan=tile_plan)
        delta = grouped_bf16_gemm_triton(h, B, offsets, scale=self.scaling, tile_plan=tile_plan)
        return delta, h

    def bwd_delta(self, x_cat: torch.Tensor, h: torch.Tensor, d_out: torch.Tensor, A: torch.Tensor, B: torch.Tensor, offsets: torch.Tensor, tile_plan=None):
        dB = grouped_bf16_wgrad_triton(h, d_out, offsets, scale=self.scaling)
        dh = grouped_bf16_gemm_triton(d_out, B.transpose(1, 2), offsets, scale=self.scaling, tile_plan=tile_plan)
        dA = grouped_bf16_wgrad_triton(x_cat, dh, offsets, scale=1.0)
        dX = grouped_bf16_gemm_triton(dh, A.transpose(1, 2), offsets, scale=1.0, tile_plan=tile_plan)
        return dX, dA, dB

    def step_opt(self, d_gu_A, d_gu_B, d_dn_A, d_dn_B):
        self.gu_A.grad = d_gu_A
        self.gu_B.grad = d_gu_B
        self.dn_A.grad = d_dn_A
        self.dn_B.grad = d_dn_B
        self.opt.step()

    def nbytes(self) -> int:
        # BF16 params + AdamW states (2x param size in bf16/fp32 -> 3x total for fused bf16 AdamW)
        return sum(p.numel() * p.element_size() for p in self.params)


# ===========================================================================
# REGIME 1: FULL DIRECT EXPERT TRAINING BASELINES (fwd + dgrad + wgrad + opt + requant)
# ===========================================================================

class BF16DirectBaseline:
    """Unquantized BF16 full direct expert training (`torch._grouped_mm` + fused FP32 AdamW)."""
    name = "bf16_direct"
    regime = "direct"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, lr: float = 1e-4, wd: float = 0.01):
        # W_gu: [E, H, 2I], W_down: [E, I, H]
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.w_gu_bf16 = W_gu.detach().to(torch.bfloat16).contiguous()
        self.w_dn_bf16 = W_down.detach().to(torch.bfloat16).contiguous()
        self.master_gu = torch.nn.Parameter(W_gu.detach().float().clone())
        self.master_dn = torch.nn.Parameter(W_down.detach().float().clone())
        self.opt = torch.optim.AdamW([self.master_gu, self.master_dn], lr=lr, weight_decay=wd, fused=True)

    def weight_vram_bytes(self) -> int:
        return (self.w_gu_bf16.numel() + self.w_dn_bf16.numel()) * 2

    def total_state_vram_bytes(self) -> int:
        # BF16 weights (2B) + FP32 master (4B) + FP32 Adam m,v (8B) = 14 B/param
        n = self.w_gu_bf16.numel() + self.w_dn_bf16.numel()
        return n * 14

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        tok = routing.sorted_token_idx.long()
        x_cat = X[tok]  # [T_cat, H] bf16

        # Forward
        gu = torch._grouped_mm(x_cat, self.w_gu_bf16, offs=offs)
        act, g, u = swiglu_fwd(gu)
        y_cat = torch._grouped_mm(act, self.w_dn_bf16, offs=offs)
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        # Backward dgrad + wgrad
        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        d_act = torch._grouped_mm(dy_cat, self.w_dn_bf16.transpose(1, 2), offs=offs)
        dw_dn = torch._grouped_mm(act.t(), dy_cat, offs=offs)
        d_gu = swiglu_bwd(d_act, g, u)
        dx_cat = torch._grouped_mm(d_gu, self.w_gu_bf16.transpose(1, 2), offs=offs)
        dw_gu = torch._grouped_mm(x_cat.t(), d_gu, offs=offs)
        dx = gather_bwd(dx_cat, routing.sorted_token_idx, routing.T)

        if run_opt:
            self.master_gu.grad = dw_gu.float()
            self.master_dn.grad = dw_dn.float()
            self.opt.step()
            self.w_gu_bf16.copy_(self.master_gu)
            self.w_dn_bf16.copy_(self.master_dn)

        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "dW_gu": dw_gu, "dW_down": dw_dn}


class MXFP4FP8DirectBaseline:
    """Blackwell native MXFP4 (E2M1 blk-32 UE8M0) forward + FP8 E4M3 backward direct training.

    Modes:
      - `master_adamw`: FP32 master weights + fused FP32 AdamW -> re-quantize to MXFP4 (fwd) + FP8-T (bwd).
      - `master_free_sr`: ZERO master weights, ZERO Adam states; pure MXFP4 storage updated via
        unbiased Stochastic Rounding (`sr_update_mxfp4_inplace`), dequantizing to FP8-T on demand in bwd.
    """
    regime = "direct"

    def __init__(
        self,
        W_gu: torch.Tensor,
        W_down: torch.Tensor,
        mode: str = "master_adamw",
        lr: float = 1e-4,
        wd: float = 0.01,
    ):
        assert mode in ("master_adamw", "master_free_sr")
        self.mode = mode
        self.name = f"mxfp4_fp8_direct_{mode}"
        self.lr, self.wd = lr, wd
        self.step_idx = 0
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.n_params = W_gu.numel() + W_down.numel()

        # Pack MXFP4 weights in [E, N, K//2] layout (reduction dim K contiguous)
        w_gu_nk = W_gu.transpose(1, 2).contiguous()
        w_dn_nk = W_down.transpose(1, 2).contiguous()
        self.gu_q4, self.gu_s4 = quantize_mxfp4_triton(w_gu_nk)
        self.dn_q4, self.dn_s4 = quantize_mxfp4_triton(w_dn_nk)

        if mode == "master_adamw":
            # Store FP32 master in [E, N, K] layout -> ZERO transpose copy for MXFP4/FP8 re-quant!
            self.master_gu = torch.nn.Parameter(w_gu_nk.detach().float().clone())
            self.master_dn = torch.nn.Parameter(w_dn_nk.detach().float().clone())
            self.opt = torch.optim.AdamW([self.master_gu, self.master_dn], lr=lr, weight_decay=wd, fused=True)
            self.gu_fp8_T, self.gu_fp8_s = quantize_fp8_transposed_triton(self.master_gu)  # [E, H, 2I]
            self.dn_fp8_T, self.dn_fp8_s = quantize_fp8_transposed_triton(self.master_dn)  # [E, I, H]
        else:
            self.master_gu = self.master_dn = self.opt = None
            self.gu_fp8_T = self.dn_fp8_T = None

    def weight_vram_bytes(self) -> int:
        return (
            self.gu_q4.numel() + self.gu_s4.numel()
            + self.dn_q4.numel() + self.dn_s4.numel()
        )

    def total_state_vram_bytes(self) -> int:
        if self.mode == "master_adamw":
            # MXFP4 (0.53125B) + FP8-T (1.0B) + FP32 master (4B) + Adam m,v (8B) = 13.53 B/param
            return self.weight_vram_bytes() + self.n_params * 13
        # Master-weight-free SR: ONLY MXFP4 weights (0.53125 B/param)!
        return self.weight_vram_bytes()

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        self.step_idx += 1
        offs = routing.offsets
        tok = routing.sorted_token_idx.long()
        x_cat = X[tok]  # [T_cat, H] bf16
        mean_me = routing.T_cat / max(self.E, 1)
        bm = 128 if mean_me >= 96 else 64
        tp = (*build_gpu_tile_plan(offs, routing.T_cat, bm), bm)

        # Forward in Blackwell native MXFP4 (W4A4)
        xq4, xs4 = quantize_mxfp4_triton(x_cat)
        gu = grouped_mxfp4_gemm(xq4, xs4, self.gu_q4, self.gu_s4, offs, tile_plan=tp)
        act, g, u = swiglu_fwd(gu)
        aq4, as4 = quantize_mxfp4_triton(act)
        y_cat = grouped_mxfp4_gemm(aq4, as4, self.dn_q4, self.dn_s4, offs, tile_plan=tp)
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        # Backward dgrad + wgrad in Blackwell native FP8 E4M3
        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        dy_q8, dy_s8 = quantize_fp8_rowwise_triton(dy_cat)
        if self.mode == "master_adamw":
            dn_fp8_T, dn_fp8_s = self.dn_fp8_T, self.dn_fp8_s
            gu_fp8_T, gu_fp8_s = self.gu_fp8_T, self.gu_fp8_s
        else:
            dn_fp8_T, dn_fp8_s = dequant_mxfp4_to_fp8_transposed(self.dn_q4, self.dn_s4)
            gu_fp8_T, gu_fp8_s = dequant_mxfp4_to_fp8_transposed(self.gu_q4, self.gu_s4)

        d_act = grouped_fp8_gemm(dy_q8, dy_s8, dn_fp8_T, dn_fp8_s, offs, tile_plan=tp)
        dw_dn_nk = grouped_fp8_wgrad(act, dy_cat, offs, out_nk=True)
        d_gu = swiglu_bwd(d_act, g, u)
        dgu_q8, dgu_s8 = quantize_fp8_rowwise_triton(d_gu)
        dx_cat = grouped_fp8_gemm(dgu_q8, dgu_s8, gu_fp8_T, gu_fp8_s, offs, tile_plan=tp)
        dw_gu_nk = grouped_fp8_wgrad(x_cat, d_gu, offs, out_nk=True)
        dx = gather_bwd(dx_cat, routing.sorted_token_idx, routing.T)

        if run_opt:
            if self.mode == "master_adamw":
                self.master_gu.grad = dw_gu_nk.float()
                self.master_dn.grad = dw_dn_nk.float()
                self.opt.step()
                # Zero-transpose re-quantize master [E, N, K] -> MXFP4 [E, N, K//2] + FP8-T [E, K, N]
                self.gu_q4, self.gu_s4 = quantize_mxfp4_triton(self.master_gu)
                self.dn_q4, self.dn_s4 = quantize_mxfp4_triton(self.master_dn)
                self.gu_fp8_T, self.gu_fp8_s = quantize_fp8_transposed_triton(self.master_gu)
                self.dn_fp8_T, self.dn_fp8_s = quantize_fp8_transposed_triton(self.master_dn)
            else:
                # Zero-transpose fused master-weight-free Stochastic Rounding directly on MXFP4 weights!
                sr_update_mxfp4_inplace(self.gu_q4, self.gu_s4, dw_gu_nk, self.lr, self.wd, seed=self.step_idx * 2)
                sr_update_mxfp4_inplace(self.dn_q4, self.dn_s4, dw_dn_nk, self.lr, self.wd, seed=self.step_idx * 2 + 1)

        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "dW_gu": dw_gu_nk.transpose(1, 2), "dW_down": dw_dn_nk.transpose(1, 2)}


class NVFP4FP8DirectBaseline:
    """Blackwell native NVFP4 (E2M1 blk-16 E4M3 + FP32 tensor scale) forward + FP8 E4M3 backward direct training."""
    regime = "direct"

    def __init__(
        self,
        W_gu: torch.Tensor,
        W_down: torch.Tensor,
        mode: str = "master_adamw",
        lr: float = 1e-4,
        wd: float = 0.01,
    ):
        assert mode in ("master_adamw", "master_free_sr")
        self.mode = mode
        self.name = f"nvfp4_fp8_direct_{mode}"
        self.lr, self.wd = lr, wd
        self.step_idx = 0
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.n_params = W_gu.numel() + W_down.numel()

        w_gu_nk = W_gu.transpose(1, 2).contiguous()
        w_dn_nk = W_down.transpose(1, 2).contiguous()
        self.gu_q4, self.gu_s4, self.gu_ts = quantize_nvfp4_triton(w_gu_nk, per_expert=True)
        self.dn_q4, self.dn_s4, self.dn_ts = quantize_nvfp4_triton(w_dn_nk, per_expert=True)

        if mode == "master_adamw":
            self.master_gu = torch.nn.Parameter(w_gu_nk.detach().float().clone())
            self.master_dn = torch.nn.Parameter(w_dn_nk.detach().float().clone())
            self.opt = torch.optim.AdamW([self.master_gu, self.master_dn], lr=lr, weight_decay=wd, fused=True)
            self.gu_fp8_T, self.gu_fp8_s = quantize_fp8_transposed_triton(self.master_gu)
            self.dn_fp8_T, self.dn_fp8_s = quantize_fp8_transposed_triton(self.master_dn)
        else:
            self.master_gu = self.master_dn = self.opt = None

    def weight_vram_bytes(self) -> int:
        return (
            self.gu_q4.numel() + self.gu_s4.numel() + self.gu_ts.numel() * 4
            + self.dn_q4.numel() + self.dn_s4.numel() + self.dn_ts.numel() * 4
        )

    def total_state_vram_bytes(self) -> int:
        if self.mode == "master_adamw":
            return self.weight_vram_bytes() + self.n_params * 13
        return self.weight_vram_bytes()

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        self.step_idx += 1
        offs = routing.offsets
        tok = routing.sorted_token_idx.long()
        x_cat = X[tok]
        mean_me = routing.T_cat / max(self.E, 1)
        bm = 128 if mean_me >= 96 else 64
        tp = (*build_gpu_tile_plan(offs, routing.T_cat, bm), bm)

        # Forward in Blackwell native NVFP4 (W4A4)
        xq4, xs4, xts = quantize_nvfp4_triton(x_cat, per_expert=False)
        gu = grouped_nvfp4_gemm(xq4, xs4, xts, self.gu_q4, self.gu_s4, self.gu_ts, offs, tile_plan=tp)
        act, g, u = swiglu_fwd(gu)
        aq4, as4, ats = quantize_nvfp4_triton(act, per_expert=False)
        y_cat = grouped_nvfp4_gemm(aq4, as4, ats, self.dn_q4, self.dn_s4, self.dn_ts, offs, tile_plan=tp)
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        # Backward in Blackwell native FP8 E4M3
        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        dy_q8, dy_s8 = quantize_fp8_rowwise_triton(dy_cat)
        if self.mode == "master_adamw":
            dn_fp8_T, dn_fp8_s = self.dn_fp8_T, self.dn_fp8_s
            gu_fp8_T, gu_fp8_s = self.gu_fp8_T, self.gu_fp8_s
        else:
            dn_fp8_T, dn_fp8_s = dequant_nvfp4_to_fp8_transposed(self.dn_q4, self.dn_s4, self.dn_ts)
            gu_fp8_T, gu_fp8_s = dequant_nvfp4_to_fp8_transposed(self.gu_q4, self.gu_s4, self.gu_ts)

        d_act = grouped_fp8_gemm(dy_q8, dy_s8, dn_fp8_T, dn_fp8_s, offs, tile_plan=tp)
        dw_dn_nk = grouped_fp8_wgrad(act, dy_cat, offs, out_nk=True)
        d_gu = swiglu_bwd(d_act, g, u)
        dgu_q8, dgu_s8 = quantize_fp8_rowwise_triton(d_gu)
        dx_cat = grouped_fp8_gemm(dgu_q8, dgu_s8, gu_fp8_T, gu_fp8_s, offs, tile_plan=tp)
        dw_gu_nk = grouped_fp8_wgrad(x_cat, d_gu, offs, out_nk=True)
        dx = gather_bwd(dx_cat, routing.sorted_token_idx, routing.T)

        if run_opt:
            if self.mode == "master_adamw":
                self.master_gu.grad = dw_gu_nk.float()
                self.master_dn.grad = dw_dn_nk.float()
                self.opt.step()
                self.gu_q4, self.gu_s4, self.gu_ts = quantize_nvfp4_triton(self.master_gu, per_expert=True)
                self.dn_q4, self.dn_s4, self.dn_ts = quantize_nvfp4_triton(self.master_dn, per_expert=True)
                self.gu_fp8_T, self.gu_fp8_s = quantize_fp8_transposed_triton(self.master_gu)
                self.dn_fp8_T, self.dn_fp8_s = quantize_fp8_transposed_triton(self.master_dn)
            else:
                sr_update_nvfp4_inplace(self.gu_q4, self.gu_s4, self.gu_ts, dw_gu_nk, self.lr, self.wd, seed=self.step_idx * 2)
                sr_update_nvfp4_inplace(self.dn_q4, self.dn_s4, self.dn_ts, dw_dn_nk, self.lr, self.wd, seed=self.step_idx * 2 + 1)

        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "dW_gu": dw_gu_nk.transpose(1, 2), "dW_down": dw_dn_nk.transpose(1, 2)}


class EightBitDirectBaseline:
    """Blackwell native 8-bit FP8 E4M3 or INT8 full direct expert training."""
    regime = "direct"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, fmt: str = "fp8", lr: float = 1e-4, wd: float = 0.01):
        assert fmt in ("fp8", "int8")
        self.fmt = fmt
        self.name = f"{fmt}_direct"
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.n_params = W_gu.numel() + W_down.numel()

        self.master_gu = torch.nn.Parameter(W_gu.transpose(1, 2).detach().float().contiguous().clone())
        self.master_dn = torch.nn.Parameter(W_down.transpose(1, 2).detach().float().contiguous().clone())
        self.opt = torch.optim.AdamW([self.master_gu, self.master_dn], lr=lr, weight_decay=wd, fused=True)
        self._quant_weights()

    def _quant_weights(self):
        if self.fmt == "fp8":
            self.gu_q, self.gu_s = quantize_fp8_rowwise_triton(self.master_gu)      # [E, 2I, H]
            self.dn_q, self.dn_s = quantize_fp8_rowwise_triton(self.master_dn)      # [E, H, I]
            self.gu_qT, self.gu_sT = quantize_fp8_transposed_triton(self.master_gu) # [E, H, 2I]
            self.dn_qT, self.dn_sT = quantize_fp8_transposed_triton(self.master_dn) # [E, I, H]
        else:
            self.gu_q, self.gu_s = quantize_int8_rowwise_triton(self.master_gu)
            self.dn_q, self.dn_s = quantize_int8_rowwise_triton(self.master_dn)
            self.gu_qT, self.gu_sT = quantize_int8_transposed_triton(self.master_gu)
            self.dn_qT, self.dn_sT = quantize_int8_transposed_triton(self.master_dn)

    def weight_vram_bytes(self) -> int:
        return self.n_params  # 1 B/param logical (2B if dual-stored fwd+bwd)

    def total_state_vram_bytes(self) -> int:
        # 2x 8-bit copies (2B) + FP32 master (4B) + Adam m,v (8B) = 14 B/param
        return self.n_params * 14

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        tok = routing.sorted_token_idx.long()
        x_cat = X[tok]
        mean_me = routing.T_cat / max(self.E, 1)
        bm = 128 if mean_me >= 96 else 64
        tp = (*build_gpu_tile_plan(offs, routing.T_cat, bm), bm)

        q_row = quantize_fp8_rowwise_triton if self.fmt == "fp8" else quantize_int8_rowwise_triton
        g_mm = grouped_fp8_gemm if self.fmt == "fp8" else grouped_int8_gemm
        g_wg = grouped_fp8_wgrad if self.fmt == "fp8" else grouped_int8_wgrad

        xq, xs = q_row(x_cat)
        gu = g_mm(xq, xs, self.gu_q, self.gu_s, offs, tile_plan=tp)
        act, g, u = swiglu_fwd(gu)
        aq, as_ = q_row(act)
        y_cat = g_mm(aq, as_, self.dn_q, self.dn_s, offs, tile_plan=tp)
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        dyq, dys = q_row(dy_cat)
        d_act = g_mm(dyq, dys, self.dn_qT, self.dn_sT, offs, tile_plan=tp)
        dw_dn_nk = g_wg(act, dy_cat, offs, out_nk=True)
        d_gu = swiglu_bwd(d_act, g, u)
        dguq, dgus = q_row(d_gu)
        dx_cat = g_mm(dguq, dgus, self.gu_qT, self.gu_sT, offs, tile_plan=tp)
        dw_gu_nk = g_wg(x_cat, d_gu, offs, out_nk=True)
        dx = gather_bwd(dx_cat, routing.sorted_token_idx, routing.T)

        if run_opt:
            self.master_gu.grad = dw_gu_nk.float()
            self.master_dn.grad = dw_dn_nk.float()
            self.opt.step()
            self._quant_weights()

        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "dW_gu": dw_gu_nk.transpose(1, 2), "dW_down": dw_dn_nk.transpose(1, 2)}


# ===========================================================================
# REGIME 2: QLORA EXPERT TRAINING BASELINES (frozen base + grouped BF16 LoRA)
# ===========================================================================

class BF16QLoRABaseline:
    name = "bf16_qlora"
    regime = "qlora"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, r: int = 16):
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.w_gu = W_gu.detach().to(torch.bfloat16).contiguous()
        self.w_dn = W_down.detach().to(torch.bfloat16).contiguous()
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(W_gu.device))

    def weight_vram_bytes(self) -> int:
        return (self.w_gu.numel() + self.w_dn.numel()) * 2

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() + self.lora.nbytes() * 3

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        x_cat = X[routing.sorted_token_idx.long()]
        gu = torch._grouped_mm(x_cat, self.w_gu, offs=offs)
        d_gu_l, h_gu = self.lora.fwd_delta(x_cat, self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l
        act, g, u = swiglu_fwd(gu)
        y_cat = torch._grouped_mm(act, self.w_dn, offs=offs)
        d_dn_l, h_dn = self.lora.fwd_delta(act, self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        d_act = torch._grouped_mm(dy_cat, self.w_dn.transpose(1, 2), offs=offs)
        d_act_l, d_dnA, d_dnB = self.lora.bwd_delta(act, h_dn, dy_cat, self.lora.dn_A, self.lora.dn_B, offs)
        d_act = d_act + d_act_l
        d_gu = swiglu_bwd(d_act, g, u)
        dx_cat = torch._grouped_mm(d_gu, self.w_gu.transpose(1, 2), offs=offs)
        dx_l, d_guA, d_guB = self.lora.bwd_delta(x_cat, h_gu, d_gu, self.lora.gu_A, self.lora.gu_B, offs)
        dx = gather_bwd(dx_cat + dx_l, routing.sorted_token_idx, routing.T)
        if run_opt:
            self.lora.step_opt(d_guA, d_guB, d_dnA, d_dnB)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "d_gu_A": d_guA, "d_gu_B": d_guB, "d_dn_A": d_dnA, "d_dn_B": d_dnB}


class MXFP4FP8QLoRABaseline:
    """Frozen MXFP4 fwd + FP8 bwd QLoRA.

    `fp8_cache=False`: honest 4.25 bpw storage (dequantizes MXFP4 -> FP8-T on demand in bwd).
    `fp8_cache=True`:  optimistic speed ceiling (stores extra 8 bpw FP8-T copy = 12.25 bpw).
    """
    regime = "qlora"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, r: int = 16, fp8_cache: bool = False):
        self.fp8_cache = fp8_cache
        self.name = "mxfp4_fp8_qlora_cached" if fp8_cache else "mxfp4_fp8_qlora"
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.gu_q4, self.gu_s4 = quantize_mxfp4_triton(W_gu.transpose(1, 2).contiguous())
        self.dn_q4, self.dn_s4 = quantize_mxfp4_triton(W_down.transpose(1, 2).contiguous())
        if fp8_cache:
            self.gu_fp8_T, self.gu_fp8_s = dequant_mxfp4_to_fp8_transposed(self.gu_q4, self.gu_s4)
            self.dn_fp8_T, self.dn_fp8_s = dequant_mxfp4_to_fp8_transposed(self.dn_q4, self.dn_s4)
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(W_gu.device))

    def weight_vram_bytes(self) -> int:
        b = self.gu_q4.numel() + self.gu_s4.numel() + self.dn_q4.numel() + self.dn_s4.numel()
        if self.fp8_cache:
            b += self.gu_fp8_T.numel() + self.dn_fp8_T.numel()
        return b

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() + self.lora.nbytes() * 3

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        x_cat = X[routing.sorted_token_idx.long()]
        mean_me = routing.T_cat / max(self.E, 1)
        bm = 128 if mean_me >= 96 else 64
        tp = (*build_gpu_tile_plan(offs, routing.T_cat, bm), bm)

        xq4, xs4 = quantize_mxfp4_triton(x_cat)
        gu = grouped_mxfp4_gemm(xq4, xs4, self.gu_q4, self.gu_s4, offs, tile_plan=tp)
        d_gu_l, h_gu = self.lora.fwd_delta(x_cat, self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l
        act, g, u = swiglu_fwd(gu)
        aq4, as4 = quantize_mxfp4_triton(act)
        y_cat = grouped_mxfp4_gemm(aq4, as4, self.dn_q4, self.dn_s4, offs, tile_plan=tp)
        d_dn_l, h_dn = self.lora.fwd_delta(act, self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        dy_q8, dy_s8 = quantize_fp8_rowwise_triton(dy_cat)
        if self.fp8_cache:
            dn_f8, dn_fs = self.dn_fp8_T, self.dn_fp8_s
            gu_f8, gu_fs = self.gu_fp8_T, self.gu_fp8_s
        else:
            dn_f8, dn_fs = dequant_mxfp4_to_fp8_transposed(self.dn_q4, self.dn_s4)
            gu_f8, gu_fs = dequant_mxfp4_to_fp8_transposed(self.gu_q4, self.gu_s4)
        d_act = grouped_fp8_gemm(dy_q8, dy_s8, dn_f8, dn_fs, offs, tile_plan=tp)
        d_act_l, d_dnA, d_dnB = self.lora.bwd_delta(act, h_dn, dy_cat, self.lora.dn_A, self.lora.dn_B, offs)
        d_gu = swiglu_bwd(d_act + d_act_l, g, u)
        dgu_q8, dgu_s8 = quantize_fp8_rowwise_triton(d_gu)
        dx_cat = grouped_fp8_gemm(dgu_q8, dgu_s8, gu_f8, gu_fs, offs, tile_plan=tp)
        dx_l, d_guA, d_guB = self.lora.bwd_delta(x_cat, h_gu, d_gu, self.lora.gu_A, self.lora.gu_B, offs)
        dx = gather_bwd(dx_cat + dx_l, routing.sorted_token_idx, routing.T)
        if run_opt:
            self.lora.step_opt(d_guA, d_guB, d_dnA, d_dnB)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "d_gu_A": d_guA, "d_gu_B": d_guB, "d_dn_A": d_dnA, "d_dn_B": d_dnB}


class NVFP4FP8QLoRABaseline:
    """Frozen NVFP4 fwd + FP8 bwd QLoRA."""
    regime = "qlora"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, r: int = 16, fp8_cache: bool = False):
        self.fp8_cache = fp8_cache
        self.name = "nvfp4_fp8_qlora_cached" if fp8_cache else "nvfp4_fp8_qlora"
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.gu_q4, self.gu_s4, self.gu_ts = quantize_nvfp4_triton(W_gu.transpose(1, 2).contiguous(), per_expert=True)
        self.dn_q4, self.dn_s4, self.dn_ts = quantize_nvfp4_triton(W_down.transpose(1, 2).contiguous(), per_expert=True)
        if fp8_cache:
            self.gu_fp8_T, self.gu_fp8_s = dequant_nvfp4_to_fp8_transposed(self.gu_q4, self.gu_s4, self.gu_ts)
            self.dn_fp8_T, self.dn_fp8_s = dequant_nvfp4_to_fp8_transposed(self.dn_q4, self.dn_s4, self.dn_ts)
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(W_gu.device))

    def weight_vram_bytes(self) -> int:
        b = (self.gu_q4.numel() + self.gu_s4.numel() + self.gu_ts.numel() * 4
             + self.dn_q4.numel() + self.dn_s4.numel() + self.dn_ts.numel() * 4)
        if self.fp8_cache:
            b += self.gu_fp8_T.numel() + self.dn_fp8_T.numel()
        return b

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() + self.lora.nbytes() * 3

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        x_cat = X[routing.sorted_token_idx.long()]
        mean_me = routing.T_cat / max(self.E, 1)
        bm = 128 if mean_me >= 96 else 64
        tp = (*build_gpu_tile_plan(offs, routing.T_cat, bm), bm)

        xq4, xs4, xts = quantize_nvfp4_triton(x_cat, per_expert=False)
        gu = grouped_nvfp4_gemm(xq4, xs4, xts, self.gu_q4, self.gu_s4, self.gu_ts, offs, tile_plan=tp)
        d_gu_l, h_gu = self.lora.fwd_delta(x_cat, self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l
        act, g, u = swiglu_fwd(gu)
        aq4, as4, ats = quantize_nvfp4_triton(act, per_expert=False)
        y_cat = grouped_nvfp4_gemm(aq4, as4, ats, self.dn_q4, self.dn_s4, self.dn_ts, offs, tile_plan=tp)
        d_dn_l, h_dn = self.lora.fwd_delta(act, self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        dy_q8, dy_s8 = quantize_fp8_rowwise_triton(dy_cat)
        if self.fp8_cache:
            dn_f8, dn_fs = self.dn_fp8_T, self.dn_fp8_s
            gu_f8, gu_fs = self.gu_fp8_T, self.gu_fp8_s
        else:
            dn_f8, dn_fs = dequant_nvfp4_to_fp8_transposed(self.dn_q4, self.dn_s4, self.dn_ts)
            gu_f8, gu_fs = dequant_nvfp4_to_fp8_transposed(self.gu_q4, self.gu_s4, self.gu_ts)
        d_act = grouped_fp8_gemm(dy_q8, dy_s8, dn_f8, dn_fs, offs, tile_plan=tp)
        d_act_l, d_dnA, d_dnB = self.lora.bwd_delta(act, h_dn, dy_cat, self.lora.dn_A, self.lora.dn_B, offs)
        d_gu = swiglu_bwd(d_act + d_act_l, g, u)
        dgu_q8, dgu_s8 = quantize_fp8_rowwise_triton(d_gu)
        dx_cat = grouped_fp8_gemm(dgu_q8, dgu_s8, gu_f8, gu_fs, offs, tile_plan=tp)
        dx_l, d_guA, d_guB = self.lora.bwd_delta(x_cat, h_gu, d_gu, self.lora.gu_A, self.lora.gu_B, offs)
        dx = gather_bwd(dx_cat + dx_l, routing.sorted_token_idx, routing.T)
        if run_opt:
            self.lora.step_opt(d_guA, d_guB, d_dnA, d_dnB)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "d_gu_A": d_guA, "d_gu_B": d_guB, "d_dn_A": d_dnA, "d_dn_B": d_dnB}


class MXFP4W4A16Gnf4QLoRABaseline:
    """`grouped-nf4-gemm` W4A16 MXFP4 (`mxfp4_grouped.py` fwd + recompute-dequant BF16 dgrad)."""
    name = "mxfp4_w4a16_gnf4"
    regime = "qlora"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, r: int = 16):
        _, _, self.mxfp4_g, _ = _import_gnf4()
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        self.gu_b, self.gu_s = quantize_mxfp4_triton(W_gu.transpose(1, 2).contiguous())
        self.dn_b, self.dn_s = quantize_mxfp4_triton(W_down.transpose(1, 2).contiguous())
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(W_gu.device))

    def weight_vram_bytes(self) -> int:
        return self.gu_b.numel() + self.gu_s.numel() + self.dn_b.numel() + self.dn_s.numel()

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() + self.lora.nbytes() * 3

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        x_cat = X[routing.sorted_token_idx.long()]
        gu = self.mxfp4_g.gemm_mxfp4_grouped(x_cat, self.gu_b, self.gu_s, routing.active_sizes, routing.active_expert_ids)
        d_gu_l, h_gu = self.lora.fwd_delta(x_cat, self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l
        act, g, u = swiglu_fwd(gu)
        y_cat = self.mxfp4_g.gemm_mxfp4_grouped(act, self.dn_b, self.dn_s, routing.active_sizes, routing.active_expert_ids)
        d_dn_l, h_dn = self.lora.fwd_delta(act, self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        # Recompute-dequant BF16 dgrad via _grouped_mm (faster than Python loop in mxfp4_qlora.py!)
        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        w_dn_dq = dequantize_mxfp4_triton(self.dn_b, self.dn_s, out_dtype=torch.bfloat16)  # [E, H, I]
        d_act = torch._grouped_mm(dy_cat, w_dn_dq, offs=offs)
        del w_dn_dq
        d_act_l, d_dnA, d_dnB = self.lora.bwd_delta(act, h_dn, dy_cat, self.lora.dn_A, self.lora.dn_B, offs)
        d_gu = swiglu_bwd(d_act + d_act_l, g, u)
        w_gu_dq = dequantize_mxfp4_triton(self.gu_b, self.gu_s, out_dtype=torch.bfloat16)  # [E, 2I, H]
        dx_cat = torch._grouped_mm(d_gu, w_gu_dq, offs=offs)
        del w_gu_dq
        dx_l, d_guA, d_guB = self.lora.bwd_delta(x_cat, h_gu, d_gu, self.lora.gu_A, self.lora.gu_B, offs)
        dx = gather_bwd(dx_cat + dx_l, routing.sorted_token_idx, routing.T)
        if run_opt:
            self.lora.step_opt(d_guA, d_guB, d_dnA, d_dnB)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "d_gu_A": d_guA, "d_gu_B": d_guB, "d_dn_A": d_dnA, "d_dn_B": d_dnB}


class NF4GroupedQLoRABaseline:
    """`grouped-nf4-gemm` fused 4-bit NF4 forward (`gemm_4bit_grouped`) + fused dgrad (`dgrad_4bit_grouped`)."""
    name = "nf4_grouped_qlora"
    regime = "qlora"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, r: int = 16):
        self.nf4_g, nf4_pack, _, _ = _import_gnf4()
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        dev = W_gu.device
        # Vectorized NF4 packing matching nf4_pack_ref exactly (blocksize=64, high nibble first)
        self.gu_b, self.gu_s = self._pack_nf4_stack(W_gu.transpose(1, 2).contiguous())
        self.dn_b, self.dn_s = self._pack_nf4_stack(W_down.transpose(1, 2).contiguous())
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(dev))

    def _pack_nf4_stack(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        E, N, K = w.shape
        lut = torch.tensor(self.nf4_g.NF4_LUT, dtype=torch.float32, device=w.device)
        packed = torch.empty((E, N, K // 2), dtype=torch.uint8, device=w.device)
        absmax = torch.empty((E, N, K // 64), dtype=torch.float32, device=w.device)
        for e in range(E):
            blk = w[e].float().reshape(N, K // 64, 64)
            am = blk.abs().amax(dim=2).clamp_min(1e-12)
            sc = (blk / am[:, :, None]).reshape(N, K, 1)
            codes = (sc - lut).abs().argmin(dim=2)
            packed[e] = (codes[:, 0::2].to(torch.uint8) << 4) | codes[:, 1::2].to(torch.uint8)
            absmax[e] = am
        return packed.contiguous(), absmax.contiguous()

    def weight_vram_bytes(self) -> int:
        return (self.gu_b.numel() + self.gu_s.numel() * 4
                + self.dn_b.numel() + self.dn_s.numel() * 4)

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() + self.lora.nbytes() * 3

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        x_cat = X[routing.sorted_token_idx.long()]
        gu = self.nf4_g.gemm_4bit_grouped(x_cat, self.gu_b, self.gu_s, routing.active_sizes, routing.active_expert_ids)
        d_gu_l, h_gu = self.lora.fwd_delta(x_cat, self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l
        act, g, u = swiglu_fwd(gu)
        y_cat = self.nf4_g.gemm_4bit_grouped(act, self.dn_b, self.dn_s, routing.active_sizes, routing.active_expert_ids)
        d_dn_l, h_dn = self.lora.fwd_delta(act, self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        d_act = self.nf4_g.dgrad_4bit_grouped(dy_cat, self.dn_b, self.dn_s, routing.active_sizes, routing.active_expert_ids)
        d_act_l, d_dnA, d_dnB = self.lora.bwd_delta(act, h_dn, dy_cat, self.lora.dn_A, self.lora.dn_B, offs)
        d_gu = swiglu_bwd(d_act + d_act_l, g, u)
        dx_cat = self.nf4_g.dgrad_4bit_grouped(d_gu, self.gu_b, self.gu_s, routing.active_sizes, routing.active_expert_ids)
        dx_l, d_guA, d_guB = self.lora.bwd_delta(x_cat, h_gu, d_gu, self.lora.gu_A, self.lora.gu_B, offs)
        dx = gather_bwd(dx_cat + dx_l, routing.sorted_token_idx, routing.T)
        if run_opt:
            self.lora.step_opt(d_guA, d_guB, d_dnA, d_dnB)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "d_gu_A": d_guA, "d_gu_B": d_guB, "d_dn_A": d_dnA, "d_dn_B": d_dnB}


class EightBitQLoRABaseline:
    """Blackwell native Triton grouped FP8 E4M3 or INT8 QLoRA."""
    regime = "qlora"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, fmt: str = "fp8", r: int = 16):
        assert fmt in ("fp8", "int8")
        self.fmt = fmt
        self.name = f"{fmt}_qlora"
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        if fmt == "fp8":
            self.gu_q, self.gu_s = quantize_fp8_colwise_to_T(W_gu)
            self.dn_q, self.dn_s = quantize_fp8_colwise_to_T(W_down)
            self.gu_qT, self.gu_sT = quantize_fp8_rowwise_triton(W_gu)
            self.dn_qT, self.dn_sT = quantize_fp8_rowwise_triton(W_down)
        else:
            self.gu_q, self.gu_s = quantize_int8_colwise_to_T(W_gu)
            self.dn_q, self.dn_s = quantize_int8_colwise_to_T(W_down)
            self.gu_qT, self.gu_sT = quantize_int8_rowwise_triton(W_gu)
            self.dn_qT, self.dn_sT = quantize_int8_rowwise_triton(W_down)
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(W_gu.device))

    def weight_vram_bytes(self) -> int:
        # Single-copy logical 8-bit size (or 2x if caching transpose)
        return self.gu_q.numel() + self.dn_q.numel() + (self.gu_s.numel() + self.dn_s.numel()) * 4

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() * 2 + self.lora.nbytes() * 3

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        x_cat = X[routing.sorted_token_idx.long()]
        mean_me = routing.T_cat / max(self.E, 1)
        bm = 128 if mean_me >= 96 else 64
        tp = (*build_gpu_tile_plan(offs, routing.T_cat, bm), bm)
        q_row = quantize_fp8_rowwise_triton if self.fmt == "fp8" else quantize_int8_rowwise_triton
        g_mm = grouped_fp8_gemm if self.fmt == "fp8" else grouped_int8_gemm

        xq, xs = q_row(x_cat)
        gu = g_mm(xq, xs, self.gu_q, self.gu_s, offs, tile_plan=tp)
        d_gu_l, h_gu = self.lora.fwd_delta(x_cat, self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l
        act, g, u = swiglu_fwd(gu)
        aq, as_ = q_row(act)
        y_cat = g_mm(aq, as_, self.dn_q, self.dn_s, offs, tile_plan=tp)
        d_dn_l, h_dn = self.lora.fwd_delta(act, self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)

        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        dyq, dys = q_row(dy_cat)
        d_act = g_mm(dyq, dys, self.dn_qT, self.dn_sT, offs, tile_plan=tp)
        d_act_l, d_dnA, d_dnB = self.lora.bwd_delta(act, h_dn, dy_cat, self.lora.dn_A, self.lora.dn_B, offs)
        d_gu = swiglu_bwd(d_act + d_act_l, g, u)
        dguq, dgus = q_row(d_gu)
        dx_cat = g_mm(dguq, dgus, self.gu_qT, self.gu_sT, offs, tile_plan=tp)
        dx_l, d_guA, d_guB = self.lora.bwd_delta(x_cat, h_gu, d_gu, self.lora.gu_A, self.lora.gu_B, offs)
        dx = gather_bwd(dx_cat + dx_l, routing.sorted_token_idx, routing.T)
        if run_opt:
            self.lora.step_opt(d_guA, d_guB, d_dnA, d_dnB)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "d_gu_A": d_guA, "d_gu_B": d_guB, "d_dn_A": d_dnA, "d_dn_B": d_dnB}


class BNBQLoRABaseline:
    """Authentic bitsandbytes 4-bit NF4 (`Linear4bit`) or 8-bit INT8 (`Linear8bitLt`) per-expert QLoRA."""
    regime = "qlora"

    def __init__(self, W_gu: torch.Tensor, W_down: torch.Tensor, bits: int = 4, r: int = 16):
        import bitsandbytes as bnb
        assert bits in (4, 8)
        self.bits = bits
        self.name = f"bnb_{bits}bit_qlora"
        self.E, self.H, self.two_I = W_gu.shape
        self.I = self.two_I // 2
        dev = W_gu.device
        self.gu_layers = []
        self.dn_layers = []
        for e in range(self.E):
            if bits == 4:
                lg = bnb.nn.Linear4bit(self.H, self.two_I, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
                lg.weight = bnb.nn.Params4bit(W_gu[e].t().contiguous().to(torch.bfloat16).cpu(), requires_grad=False, quant_type="nf4")
                ld = bnb.nn.Linear4bit(self.I, self.H, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
                ld.weight = bnb.nn.Params4bit(W_down[e].t().contiguous().to(torch.bfloat16).cpu(), requires_grad=False, quant_type="nf4")
            else:
                lg = bnb.nn.Linear8bitLt(self.H, self.two_I, bias=False, has_fp16_weights=False)
                lg.weight = bnb.nn.Int8Params(W_gu[e].t().contiguous().to(torch.float16).cpu(), requires_grad=False)
                ld = bnb.nn.Linear8bitLt(self.I, self.H, bias=False, has_fp16_weights=False)
                ld.weight = bnb.nn.Int8Params(W_down[e].t().contiguous().to(torch.float16).cpu(), requires_grad=False)
            self.gu_layers.append(lg.to(dev))
            self.dn_layers.append(ld.to(dev))
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(dev))

    def weight_vram_bytes(self) -> int:
        n = self.E * (self.H * self.two_I + self.I * self.H)
        return int(n * (0.5625 if self.bits == 4 else 1.01))

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() + self.lora.nbytes() * 3

    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        in_dtype = torch.bfloat16 if self.bits == 4 else torch.float16
        X_v = X.detach().to(in_dtype).requires_grad_(True)
        probs_v = routing.sorted_probs.detach().float().requires_grad_(True)
        tok = routing.sorted_token_idx.long()
        offs = routing.offsets
        offs_h = offs.tolist()
        x_cat = X_v[tok]

        gu_list = []
        prev = 0
        for e, end in enumerate(offs_h):
            if end > prev:
                gu_list.append(self.gu_layers[e](x_cat[prev:end]))
            prev = end
        gu = torch.cat(gu_list, dim=0).to(torch.bfloat16)
        with torch.no_grad():
            d_gu_l, h_gu = self.lora.fwd_delta(x_cat.detach().to(torch.bfloat16), self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l.detach()
        act, g, u = swiglu_fwd(gu)
        act_in = act.to(in_dtype)

        y_list = []
        prev = 0
        for e, end in enumerate(offs_h):
            if end > prev:
                y_list.append(self.dn_layers[e](act_in[prev:end]))
            prev = end
        y_cat = torch.cat(y_list, dim=0).to(torch.bfloat16)
        with torch.no_grad():
            d_dn_l, h_dn = self.lora.fwd_delta(act.detach().to(torch.bfloat16), self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l.detach()
        y_out = torch.zeros((routing.T, self.H), dtype=torch.float32, device=X.device)
        y_out.index_add_(0, tok, y_cat.float() * probs_v.unsqueeze(-1))
        y_out.backward(dY_out.detach().float())
        return {"Y_out": y_out.detach().to(torch.bfloat16), "dX": X_v.grad.detach().to(torch.bfloat16), "d_probs": probs_v.grad.detach()}


class NaiveEXL3QLoRABaseline:
    """Naive EXL3 QLoRA (representing current `halo-exl3-qlora`):
    Reconstruct BF16 weights via ExLlamaV3 `reconstruct_had_batch` + `torch._grouped_mm`,
    recomputing reconstruction in backward so VRAM stays quantized.
    """
    regime = "qlora"

    def __init__(self, bank_gu: EXL3WeightBank, bank_dn: EXL3WeightBank, r: int = 16):
        self.bank_gu = bank_gu
        self.bank_dn = bank_dn
        self.K_bpw = bank_gu.K_bpw
        self.name = f"naive_exl3_qlora_{self.K_bpw:.1f}bpw"
        self.E = bank_gu.E
        self.H = bank_gu.in_features
        self.two_I = bank_gu.out_features
        self.I = bank_dn.in_features
        self.lora = GroupedLoRAAdapters(self.E, self.H, self.I, r=r, device=str(bank_gu.trellis.device))

    def weight_vram_bytes(self) -> int:
        return self.bank_gu.nbytes + self.bank_dn.nbytes

    def total_state_vram_bytes(self) -> int:
        return self.weight_vram_bytes() + self.lora.nbytes() * 3

    @torch.no_grad()
    def step(self, X: torch.Tensor, dY_out: torch.Tensor, routing: RoutingPlan, run_opt: bool = True) -> dict:
        offs = routing.offsets
        x_cat = X[routing.sorted_token_idx.long()]
        if x_cat.shape[1] < self.H:
            x_cat = F.pad(x_cat, (0, self.H - x_cat.shape[1]))

        # Forward: reconstruct BF16 -> _grouped_mm (drop immediately after matmul)
        w_gu = self.bank_gu.reconstruct(out_dtype=torch.bfloat16, fast_cuda_had=True)
        gu = torch._grouped_mm(x_cat, w_gu, offs=offs)
        del w_gu
        d_gu_l, h_gu = self.lora.fwd_delta(x_cat, self.lora.gu_A, self.lora.gu_B, offs)
        gu = gu + d_gu_l
        act, g, u = swiglu_fwd(gu)

        w_dn = self.bank_dn.reconstruct(out_dtype=torch.bfloat16, fast_cuda_had=True)
        y_cat = torch._grouped_mm(act, w_dn, offs=offs)
        del w_dn
        d_dn_l, h_dn = self.lora.fwd_delta(act, self.lora.dn_A, self.lora.dn_B, offs)
        y_cat = y_cat + d_dn_l
        y_out = weighted_scatter_fwd(y_cat[:, :X.shape[1]], routing.sorted_token_idx, routing.sorted_probs, routing.T)

        # Backward: recompute reconstruct -> _grouped_mm
        dy_cat, d_probs = weighted_scatter_bwd(dY_out, y_cat[:, :X.shape[1]], routing.sorted_token_idx, routing.sorted_probs)
        if dy_cat.shape[1] < self.H:
            dy_cat = F.pad(dy_cat, (0, self.H - dy_cat.shape[1]))
        w_dn = self.bank_dn.reconstruct(out_dtype=torch.bfloat16, fast_cuda_had=True)
        d_act = torch._grouped_mm(dy_cat, w_dn.transpose(1, 2), offs=offs)
        del w_dn
        d_act_l, d_dnA, d_dnB = self.lora.bwd_delta(act, h_dn, dy_cat, self.lora.dn_A, self.lora.dn_B, offs)
        d_gu = swiglu_bwd(d_act + d_act_l, g, u)

        w_gu = self.bank_gu.reconstruct(out_dtype=torch.bfloat16, fast_cuda_had=True)
        dx_cat = torch._grouped_mm(d_gu, w_gu.transpose(1, 2), offs=offs)
        del w_gu
        dx_l, d_guA, d_guB = self.lora.bwd_delta(x_cat, h_gu, d_gu, self.lora.gu_A, self.lora.gu_B, offs)
        dx = gather_bwd((dx_cat + dx_l)[:, :X.shape[1]], routing.sorted_token_idx, routing.T)
        if run_opt:
            self.lora.step_opt(d_guA, d_guB, d_dnA, d_dnB)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs, "d_gu_A": d_guA, "d_gu_B": d_guB, "d_dn_A": d_dnA, "d_dn_B": d_dnB}


# ===========================================================================
# Theoretical Blackwell RTX PRO 6000 (sm_120) Roofline Calculator
# ===========================================================================

HW_SM120 = {
    "hbm_gbs": 1460.0,     # Measured HBM bandwidth GB/s
    "bf16_tf": 378.0,      # Measured BF16 TC TFLOPS
    "int8_tops": 656.0,    # Measured INT8 TC TOPS
    "fp8_tf": 710.0,       # Measured FP8 TC TFLOPS
    "fp4_tf": 1292.0,      # Measured Blackwell NVFP4 TC TFLOPS (F.scaled_mm 4096^3)
}


def blackwell_roofline_ms(
    wl: MoEWorkload,
    T: int,
    fwd_bpw: float,
    bwd_bpw: float,
    fwd_tc_tf: float,
    bwd_tc_tf: float,
    include_wgrad: bool = True,
    wgrad_tc_tf: float = 710.0,
    use_exl3_dims: bool = False,
) -> dict[str, float]:
    """Exact theoretical HBM + Compute roofline floor (ms) for 1 MoE expert layer on sm_120."""
    H = wl.H_exl3 if use_exl3_dims else wl.H
    I = wl.I_exl3 if use_exl3_dims else wl.I
    T_cat = T * wl.k
    n_w = wl.E * 3 * H * I
    flops_fwd = 2.0 * T_cat * (3.0 * H * I)

    # Forward: read weights (fwd_bpw) + read/write acts (minimal BF16/quant traffic)
    bytes_fwd = n_w * (fwd_bpw / 8.0) + T_cat * (H * 2 + 2 * I * 2 + I * 2 + H * 2)
    hbm_fwd = bytes_fwd / (HW_SM120["hbm_gbs"] * 1e6)
    comp_fwd = flops_fwd / (fwd_tc_tf * 1e9)
    ms_fwd = max(hbm_fwd, comp_fwd)

    # Dgrad: read weights (bwd_bpw) + read/write grads
    bytes_bwd = n_w * (bwd_bpw / 8.0) + T_cat * (H * 2 + I * 2 + 2 * I * 2 + H * 2)
    hbm_bwd = bytes_bwd / (HW_SM120["hbm_gbs"] * 1e6)
    comp_bwd = flops_fwd / (bwd_tc_tf * 1e9)
    ms_bwd = max(hbm_bwd, comp_bwd)

    ms_wgrad = 0.0
    if include_wgrad:
        # Wgrad writes dW (2 B/param in BF16) + reads acts/grads (1 B/elem in 8-bit)
        bytes_wg = n_w * 2.0 + T_cat * (H + 2 * I + I + H)
        hbm_wg = bytes_wg / (HW_SM120["hbm_gbs"] * 1e6)
        comp_wg = flops_fwd / (wgrad_tc_tf * 1e9)
        ms_wgrad = max(hbm_wg, comp_wg)

    return {
        "fwd_hbm_ms": hbm_fwd,
        "fwd_comp_ms": comp_fwd,
        "fwd_ms": ms_fwd,
        "dgrad_hbm_ms": hbm_bwd,
        "dgrad_comp_ms": comp_bwd,
        "dgrad_ms": ms_bwd,
        "wgrad_ms": ms_wgrad,
        "fwd_dgrad_ms": ms_fwd + ms_bwd,
        "total_direct_ms": ms_fwd + ms_bwd + ms_wgrad,
    }


def memory_and_offload_table(
    vram_gb: float = 96.0,
    sysram_gb: float = 128.0,
    pcie_gbs: float = 50.0,
    usable_frac: float = 0.85,
) -> list[dict]:
    """Compute exact VRAM, SysRAM, PCIe offload bytes/param/step, and max MoE size (B params)
    on a target 96 GB VRAM + 128 GB SysRAM workstation (e.g. G4 RTX PRO 6000 96 GB).

    Notes:
      - `usable_frac = 0.85` reserves ~15% for activations, KV/workspace, CUDA context, and OS.
      - For offloaded direct training, weights/states that exceed VRAM reside in pinned SysRAM
        and stream layer-by-layer across PCIe (H2D for fwd/bwd/opt, D2H for updated state).
    """
    usable_vram = vram_gb * usable_frac
    usable_total = (vram_gb + sysram_gb) * usable_frac

    # Each entry: (name, regime, weight_B, state_total_B, pcie_B_per_step_if_offloaded, notes)
    # Note: pcie_B_per_step assumes layer-by-layer streaming when model+states live in SysRAM.
    rows = [
        # --- Full Direct Expert Training ---
        ("BF16 Direct (FP32 master + AdamW)", "direct", 2.00, 14.00, 2.0 + 2.0 + 12.0 + 12.0,
         "BF16(2) + FP32 master(4) + FP32 m,v(8). Offload must stream master+m,v every step."),
        ("MXFP4+FP8 Direct (FP32 master + AdamW)", "direct", 0.53125, 13.53125, 0.53125 + 1.0 + 12.0 + 12.0,
         "MXFP4(0.53) + FP8-T(1.0) + FP32 master(4) + m,v(8). Same 13.5 B/w OOM wall as BF16!"),
        ("NVFP4+FP8 Direct (FP32 master + AdamW)", "direct", 0.5625, 13.5625, 0.5625 + 1.0 + 12.0 + 12.0,
         "NVFP4(0.56) + FP8-T(1.0) + FP32 master(4) + m,v(8). OOMs >14B params on 96+128GB!"),
        ("MXFP4+FP8 Direct (BF16 master + 8b Adam)", "direct", 0.53125, 5.53125, 0.53125 + 1.0 + 4.0 + 4.0,
         "MXFP4(0.53) + FP8-T(1.0) + BF16 master(2) + 8b m,v(2). Still 5.53 B/w (>34B max in 224GB)."),
        ("NVFP4+FP8 Direct (BF16 master + 8b Adam)", "direct", 0.5625, 5.5625, 0.5625 + 1.0 + 4.0 + 4.0,
         "NVFP4(0.56) + FP8-T(1.0) + BF16 master(2) + 8b m,v(2)."),
        ("MXFP4+FP8 Direct (Master-Free SR)", "direct", 0.53125, 0.53125, 0.53125 * 3.0,
         "ZERO master/opt (0.53 B/w), but high E2M1 SR variance & dequant-to-FP8 bwd cost."),
        ("NVFP4+FP8 Direct (Master-Free SR)", "direct", 0.5625, 0.5625, 0.5625 * 3.0,
         "ZERO master/opt (0.56 B/w), lower SR variance than MXFP4 but still 4-bit E2M1 noise."),
        ("FP8 Direct (FP32 master + AdamW)", "direct", 1.00, 14.00, 1.0 + 1.0 + 12.0 + 12.0,
         "FP8(1) + FP8-T(1) + FP32 master(4) + m,v(8)."),
        ("INT8 Direct (FP32 master + AdamW)", "direct", 1.00, 14.00, 1.0 + 1.0 + 12.0 + 12.0,
         "INT8(1) + INT8-T(1) + FP32 master(4) + m,v(8)."),
        # --- Direct EXL3 Target Methods (for side-by-side capacity comparison, incl. ultra-low 1.0/1.5/2.0 bpw) ---
        ("Direct EXL3 1.0b (ReLoRA-EXL3 + suh/svh)", "direct_exl3", 0.125, 0.180, 0.125 * 2 + 0.05,
         "EXL3(0.125) + LoRA+opt(~0.055). Fits 450B in 96GB VRAM / 1.05T in 224GB! 671B fits on 1x G4!"),
        ("Direct EXL3 1.5b (ReLoRA-EXL3 + suh/svh)", "direct_exl3", 0.1875, 0.2425, 0.1875 * 2 + 0.05,
         "EXL3(0.188) + LoRA+opt(~0.055). Fits 336B in 96GB VRAM / 785B (671B DeepSeek-R1!) in 224GB!"),
        ("Direct EXL3 2.0b (ReLoRA-EXL3 + suh/svh)", "direct_exl3", 0.250, 0.305, 0.250 * 2 + 0.05,
         "EXL3(0.250) + LoRA+opt(~0.055). Fits 267B in 96GB VRAM / 624B in 224GB!"),
        ("Direct EXL3 1.5b (EF-INT4 residual, lazy C=8)", "direct_exl3", 0.1875, 0.71875, 0.1875 * 2 + 0.53 * 2,
         "EXL3(0.188) + INT4 block-scaled R(0.53). Fits 113B in 96GB VRAM / 265B in 224GB!"),
        ("Direct EXL3 2.0b (EF-INT4 residual, lazy C=8)", "direct_exl3", 0.250, 0.78125, 0.250 * 2 + 0.53 * 2,
         "EXL3(0.250) + INT4 block-scaled R(0.53). Fits 104B in 96GB VRAM / 243B in 224GB!"),
        ("Direct EXL3 3.0b (EF-INT8 residual, lazy C=8)", "direct_exl3", 0.375, 1.375, 0.375 * 2 + 1.0 * 2,
         "EXL3(0.375) + INT8 error-feedback R(1.0). Fits 138B MoE in 96+128GB! Zero FP32 master!"),
        ("Direct EXL3 3.5b (EF-INT8 residual, lazy C=8)", "direct_exl3", 0.4375, 1.4375, 0.4375 * 2 + 1.0 * 2,
         "EXL3(0.44) + INT8 R(1.0). Higher quality than NVFP4, fits 132B MoE in 96+128GB!"),
        ("Direct EXL3 3.0b (ReLoRA-EXL3 + suh/svh)", "direct_exl3", 0.375, 0.43, 0.375 * 2 + 0.05,
         "EXL3(0.375) + LoRA+opt(~0.055) + periodic direct trellis commit. Fits 190B VRAM / 440B total!"),
        ("Direct EXL3 3.5b (ReLoRA-EXL3 + suh/svh)", "direct_exl3", 0.4375, 0.49, 0.4375 * 2 + 0.05,
         "EXL3(0.44) + LoRA+opt(~0.055) + periodic commit. Fits 165B in 96GB VRAM / 385B in 224GB!"),
        # --- Frozen-Base QLoRA ---
        ("NF4 QLoRA (grouped-nf4-gemm, r=16)", "qlora", 0.5625, 0.62, 0.5625 * 2,
         "NF4(0.5625) + LoRA+opt(~0.055). Frozen base only."),
        ("MXFP4+FP8 QLoRA (zero-extra-VRAM, r=16)", "qlora", 0.53125, 0.59, 0.53125 * 2,
         "MXFP4(0.53) + LoRA+opt(~0.055). Frozen base only."),
        ("Naive EXL3 QLoRA 3.0b (halo-style, r=16)", "qlora", 0.375, 0.43, 0.375 * 2,
         "EXL3(0.375) + LoRA+opt(~0.055). Frozen base; slow reconstruct+BF16 GEMM."),
    ]

    out = []
    for name, regime, w_b, tot_b, pcie_b, notes in rows:
        max_vram_B = usable_vram / tot_b            # Billion params fitting purely in 96 GB VRAM
        max_total_B = usable_total / tot_b          # Billion params fitting in 96 GB VRAM + 128 GB SysRAM
        pcie_120b_s = (120.0 * pcie_b) / pcie_gbs   # Seconds of raw PCIe transfer per step for a 120B MoE
        fits_120b_vram = (120.0 * tot_b) <= usable_vram
        fits_120b_224 = (120.0 * tot_b) <= usable_total
        out.append({
            "name": name,
            "regime": regime,
            "weight_B_per_param": w_b,
            "total_B_per_param": tot_b,
            "pcie_B_per_param_step": pcie_b,
            "vram_120b_gb": round(120.0 * tot_b, 1),
            "max_moe_vram96_B": round(max_vram_B, 1),
            "max_moe_total224_B": round(max_total_B, 1),
            "fits_120b_96gb_vram": fits_120b_vram,
            "fits_120b_224gb_offload": fits_120b_224,
            "pcie_120b_step_s": round(pcie_120b_s, 2),
            "notes": notes,
        })
    return out

