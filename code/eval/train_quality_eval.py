"""Real Multi-Layer MoE Training Convergence & Quality Experiment on OLMoE-1B-7B-0924.

CENTERPIECE TRACK — TRUE DIRECT FULL-RANK EXPERT TRAINING (updating the expert weights
themselves — fwd + dgrad + wgrad + optimizer + re-encode/requant — across ALL 16 layers,
64 experts/layer, H=2048, I=1024, 6.44B expert params of `allenai/OLMoE-1B-7B-0924`):
  - direct_bf16                  (Unquantized BF16 full-rank direct training — gold reference)
  - direct_mxfp4_fp8_master      (MXFP4 fwd + FP8 bwd STE with BF16 master weights)
  - direct_mxfp4_fp8_sr          (Master-weight-free MXFP4 fwd + FP8 bwd via unbiased SR)
  - direct_nvfp4_fp8_master      (NVFP4 fwd + FP8 bwd STE with BF16 master weights)
  - direct_nvfp4_fp8_sr          (Master-weight-free NVFP4 fwd + FP8 bwd via unbiased SR)
  - direct_fp8                   (8-bit FP8 full-rank direct training)
  - direct_exl3_ef_{2.5,3.0,3.5,4.0}   (EF-EXL3: Error-Feedback Lazy/Dirty-Tile Beam-Viterbi + suh/svh)
  - direct_exl3_ef1_{3.0,3.5}          (Per-step Direct EXL3 Beam-Viterbi, commit_every=1)
  - direct_exl3_sr_{3.0,3.5}           (Master-weight-free Stochastic/Dithered Beam-Viterbi EXL3)
  - direct_exl3_relora_{3.0,3.5}       (Online ReLoRA-EXL3 + trainable suh/svh + Beam-Viterbi commit)

QLoRA / ADAPTER TRACK (frozen base + grouped LoRA / H-LoRA):
  - bf16_lora, mxfp4_fp8_lora, nvfp4_fp8_lora, nf4_lora, int8_lora, fp8_lora, naive_exl3_3.0_lora
  - direct_exl3_{2.5,3.0,3.5,4.0}_peft, direct_exl3_{3.0,3.5}_hlora

Every arm trains on 100% bit-identical SHA-256 verified token batches (`gsm8k` SFT or `wikitext2` LM)
and is evaluated on:
  - Step-0 (zero-shot quantized) held-out eval NLL & PPL
  - Final NATIVE-QUANTIZED held-out eval NLL & PPL (zero adapter/BF16 overhead for direct arms!)
  - Post-merge onto dense BF16 held-out eval NLL & PPL (for QLoRA arms)
  - Post-Direct-EXL3-Commit held-out eval NLL & PPL (for QLoRA EXL3 arms)
  - Persistent weight+state VRAM (GiB), peak training VRAM (GiB), wall-clock step ms & tok/s!

Run (locked):
  flock /tmp/gpu_bench.lock python3 /content/exl3_train/eval/train_quality_eval.py \
      --dataset gsm8k --steps 100 --num-layers 16 --track direct --out /content/exl3_train/eval/direct_gsm8k.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, "/content")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from exl3_train.baselines.exl3_fixtures import (
    EXL3WeightBank,
    quantize_exl3_weights,
    reconstruct_had_ref,
)
from exl3_train.eval.olmoe_data import MODEL_ID, TokenBatchBundle, build_olmoe_batches
from exl3_train.eval.timing_utils import gpu_bench_lock
from exl3_train.tests.oracle_metrics import (
    fake_quant_fp8_rowwise,
    fake_quant_int8_rowwise,
    fake_quant_mxfp4,
    fake_quant_mxfp4_sr,
    fake_quant_nf4,
    fake_quant_nvfp4,
    fake_quant_nvfp4_sr,
    had128_2d_fp32,
)

CACHE_DIR = Path("/tmp/olmoe_exl3_cache")


# =============================================================================
# EXL3 Quantization Disk Cache (Quantize OLMoE Once Per Bitrate!)
# =============================================================================


def get_or_quantize_olmoe_exl3(
    layer_idx: int,
    w_gu_ekn: torch.Tensor,
    w_dn_ekn: torch.Tensor,
    bpw: float,
    scale_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[EXL3WeightBank, EXL3WeightBank]:
    """Load cached EXL3 banks for OLMoE layer `layer_idx` at `bpw`, or quantize & cache."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"olmoe_L{layer_idx:02d}_bpw{bpw:.1f}.pt"
    if cache_path.exists():
        data = torch.load(cache_path, map_location="cuda", weights_only=False)
        b_gu = EXL3WeightBank(
            trellis=data["gu_trellis"].contiguous(),
            suh=data["gu_suh"].to(scale_dtype).contiguous(),
            svh=data["gu_svh"].to(scale_dtype).contiguous(),
            K_bpw=float(bpw),
            in_features=w_gu_ekn.shape[1],
            out_features=w_gu_ekn.shape[2],
            orig_in_features=w_gu_ekn.shape[1],
            orig_out_features=w_gu_ekn.shape[2],
        )
        b_dn = EXL3WeightBank(
            trellis=data["dn_trellis"].contiguous(),
            suh=data["dn_suh"].to(scale_dtype).contiguous(),
            svh=data["dn_svh"].to(scale_dtype).contiguous(),
            K_bpw=float(bpw),
            in_features=w_dn_ekn.shape[1],
            out_features=w_dn_ekn.shape[2],
            orig_in_features=w_dn_ekn.shape[1],
            orig_out_features=w_dn_ekn.shape[2],
        )
        return b_gu, b_dn

    b_gu = quantize_exl3_weights(w_gu_ekn, bpw, refit_scales=True, scale_dtype=torch.float16)
    b_dn = quantize_exl3_weights(w_dn_ekn, bpw, refit_scales=True, scale_dtype=torch.float16)
    torch.save(
        {
            "gu_trellis": b_gu.trellis.cpu(),
            "gu_suh": b_gu.suh.cpu(),
            "gu_svh": b_gu.svh.cpu(),
            "dn_trellis": b_dn.trellis.cpu(),
            "dn_suh": b_dn.suh.cpu(),
            "dn_svh": b_dn.svh.cpu(),
        },
        cache_path,
    )
    return b_gu.to_scale_dtype(scale_dtype), b_dn.to_scale_dtype(scale_dtype)


# =============================================================================
# Grouped Routing & Differentiable BF16 Grouped MM
# =============================================================================


def build_routing_meta(
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    T, k = top_k_index.shape
    flat_e = top_k_index.reshape(-1)
    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = order // k
    sorted_probs = top_k_weights.reshape(-1)[order]
    counts = torch.bincount(sorted_e, minlength=num_experts).to(torch.int32)
    offsets = torch.cumsum(counts, dim=0).to(torch.int32)
    return offsets, sorted_tok, order, sorted_probs


class _GroupedMMBF16Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor):
        ctx.save_for_backward(x, w, offsets)
        return torch._grouped_mm(x.to(torch.bfloat16), w.to(torch.bfloat16), offs=offsets)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x, w, offsets = ctx.saved_tensors
        dy = grad_out.to(torch.bfloat16).contiguous()
        dx = torch._grouped_mm(dy, w.to(torch.bfloat16).transpose(1, 2), offs=offsets) if ctx.needs_input_grad[0] else None
        dw = torch._grouped_mm(x.to(torch.bfloat16).transpose(0, 1), dy, offs=offsets) if ctx.needs_input_grad[1] else None
        return dx, dw, None


def diff_grouped_mm_bf16(x: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return _GroupedMMBF16Fn.apply(x, w, offsets)


# =============================================================================
# PART A: TRUE DIRECT FULL-RANK BASELINE EXPERTS (REAL Blackwell sm_120 Triton Kernels!)
# =============================================================================


class _DirectTritonQuantMoEFn(torch.autograd.Function):
    """Authentic Blackwell sm_120 hardware Tensor Core Direct Full-Rank MoE forward + backward:
      - 'bf16':      torch._grouped_mm BF16 fwd + dgrad + wgrad
      - 'mxfp4_fp8': Triton tl.dot_scaled MXFP4 W4A4 fwd + Triton FP8 dgrad + FP8 wgrad
      - 'nvfp4_fp8': Triton tl.dot_scaled NVFP4 W4A4 fwd + Triton FP8 dgrad + FP8 wgrad
      - 'fp8':       Triton FP8 W8A8 fwd + dgrad + wgrad
    Delivers full-rank dW_gu / dW_dn to `owner` via `.pending_dw_gu / .pending_dw_dn`
    so master-weight-free SR arms need ZERO BF16/FP32 weight copies!
    """

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        owner: "DirectBaselineMoEExperts",
    ):
        from exl3_train.baselines import triton_quant_ops as tqo

        T, H = x.shape
        E = owner.num_experts
        offsets, sorted_tok, _, sorted_probs = build_routing_meta(top_k_index, top_k_weights, E)
        x_cat = x[sorted_tok].to(torch.bfloat16).contiguous()
        mode = owner.q_mode
        mean_me = x_cat.shape[0] / max(E, 1)
        bm = 128 if mean_me >= 96 else 64
        tp = (*tqo.build_gpu_tile_plan(offsets, x_cat.shape[0], bm), bm)

        if mode == "bf16":
            gu = torch._grouped_mm(x_cat, owner.w_gu_bf16, offs=offsets)
            gate, up = gu.chunk(2, dim=-1)
            act = (F.silu(gate) * up).contiguous()
            y_cat = torch._grouped_mm(act, owner.w_dn_bf16, offs=offsets)
        elif mode == "mxfp4_fp8":
            xq4, xs4 = tqo.quantize_mxfp4_triton(x_cat)
            gu = tqo.grouped_mxfp4_gemm(xq4, xs4, owner.gu_q4, owner.gu_s4, offsets, tile_plan=tp)
            gate, up = gu.chunk(2, dim=-1)
            act = (F.silu(gate) * up).contiguous()
            aq4, as4 = tqo.quantize_mxfp4_triton(act)
            y_cat = tqo.grouped_mxfp4_gemm(aq4, as4, owner.dn_q4, owner.dn_s4, offsets, tile_plan=tp)
        elif mode == "nvfp4_fp8":
            xq4, xs4, xts = tqo.quantize_nvfp4_triton(x_cat, per_expert=False)
            gu = tqo.grouped_nvfp4_gemm(xq4, xs4, xts, owner.gu_q4, owner.gu_s4, owner.gu_ts, offsets, tile_plan=tp)
            gate, up = gu.chunk(2, dim=-1)
            act = (F.silu(gate) * up).contiguous()
            aq4, as4, ats = tqo.quantize_nvfp4_triton(act, per_expert=False)
            y_cat = tqo.grouped_nvfp4_gemm(aq4, as4, ats, owner.dn_q4, owner.dn_s4, owner.dn_ts, offsets, tile_plan=tp)
        elif mode == "fp8":
            xq8, xs8 = tqo.quantize_fp8_rowwise_triton(x_cat)
            gu = tqo.grouped_fp8_gemm(xq8, xs8, owner.gu_q8, owner.gu_s8, offsets, tile_plan=tp)
            gate, up = gu.chunk(2, dim=-1)
            act = (F.silu(gate) * up).contiguous()
            aq8, as8 = tqo.quantize_fp8_rowwise_triton(act)
            y_cat = tqo.grouped_fp8_gemm(aq8, as8, owner.dn_q8, owner.dn_s8, offsets, tile_plan=tp)
        else:
            raise ValueError(mode)

        weighted = y_cat * sorted_probs.to(y_cat.dtype).unsqueeze(-1)
        out = torch.zeros((T, H), device=x.device, dtype=x.dtype)
        out.index_add_(0, sorted_tok, weighted.to(out.dtype))

        ctx.owner = owner
        ctx.tp = tp
        ctx.T = T
        ctx.save_for_backward(x_cat, gu, y_cat, offsets, sorted_tok, sorted_probs)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        from exl3_train.baselines import triton_quant_ops as tqo

        owner = ctx.owner
        tp = ctx.tp
        T = ctx.T
        x_cat, gu, y_cat, offsets, sorted_tok, sorted_probs = ctx.saved_tensors
        mode = owner.q_mode

        dy_tok = grad_out[sorted_tok].to(torch.bfloat16)
        dy_cat = (dy_tok.float() * sorted_probs.float().unsqueeze(-1)).to(torch.bfloat16).contiguous()

        gate, up = gu.chunk(2, dim=-1)
        g_f = gate.float()
        sig = torch.sigmoid(g_f)
        silu_g = g_f * sig
        act = (silu_g * up.float()).to(torch.bfloat16).contiguous()

        if mode == "bf16":
            d_act = torch._grouped_mm(dy_cat, owner.w_dn_bf16.transpose(1, 2), offs=offsets)
            dw_dn = torch._grouped_mm(act.t(), dy_cat, offs=offsets)
            da_f = d_act.float()
            d_gu = torch.cat([
                (da_f * up.float() * sig * (1.0 + g_f * (1.0 - sig))).to(torch.bfloat16),
                (da_f * silu_g).to(torch.bfloat16),
            ], dim=-1).contiguous()
            dx_cat = torch._grouped_mm(d_gu, owner.w_gu_bf16.transpose(1, 2), offs=offsets)
            dw_gu = torch._grouped_mm(x_cat.t(), d_gu, offs=offsets)
        else:
            dy_q8, dy_s8 = tqo.quantize_fp8_rowwise_triton(dy_cat)
            if mode == "mxfp4_fp8":
                if owner.is_sr:
                    dn_f8, dn_fs = tqo.dequant_mxfp4_to_fp8_transposed(owner.dn_q4, owner.dn_s4)
                    gu_f8, gu_fs = tqo.dequant_mxfp4_to_fp8_transposed(owner.gu_q4, owner.gu_s4)
                else:
                    dn_f8, dn_fs = owner.dn_fp8_T, owner.dn_fp8_s
                    gu_f8, gu_fs = owner.gu_fp8_T, owner.gu_fp8_s
            elif mode == "nvfp4_fp8":
                if owner.is_sr:
                    dn_f8, dn_fs = tqo.dequant_nvfp4_to_fp8_transposed(owner.dn_q4, owner.dn_s4, owner.dn_ts)
                    gu_f8, gu_fs = tqo.dequant_nvfp4_to_fp8_transposed(owner.gu_q4, owner.gu_s4, owner.gu_ts)
                else:
                    dn_f8, dn_fs = owner.dn_fp8_T, owner.dn_fp8_s
                    gu_f8, gu_fs = owner.gu_fp8_T, owner.gu_fp8_s
            elif mode == "fp8":
                dn_f8, dn_fs = owner.dn_fp8_T, owner.dn_fp8_s
                gu_f8, gu_fs = owner.gu_fp8_T, owner.gu_fp8_s

            d_act = tqo.grouped_fp8_gemm(dy_q8, dy_s8, dn_f8, dn_fs, offsets, tile_plan=tp)
            dw_dn = tqo.grouped_fp8_wgrad(act, dy_cat, offsets)
            da_f = d_act.float()
            d_gu = torch.cat([
                (da_f * up.float() * sig * (1.0 + g_f * (1.0 - sig))).to(torch.bfloat16),
                (da_f * silu_g).to(torch.bfloat16),
            ], dim=-1).contiguous()
            dgu_q8, dgu_s8 = tqo.quantize_fp8_rowwise_triton(d_gu)
            dx_cat = tqo.grouped_fp8_gemm(dgu_q8, dgu_s8, gu_f8, gu_fs, offsets, tile_plan=tp)
            dw_gu = tqo.grouped_fp8_wgrad(x_cat, d_gu, offsets)

        # Deliver full-rank gradients directly to owner (zero cross-layer bloat for SR!)
        owner.receive_wgrad(dw_gu, dw_dn)

        dx = torch.zeros((T, owner.hidden_dim), device=grad_out.device, dtype=grad_out.dtype)
        dx.index_add_(0, sorted_tok, dx_cat.to(dx.dtype))
        return dx, None, None, None


class DirectBaselineMoEExperts(nn.Module):
    """True Full-Rank Direct Expert Training baseline powered by REAL sm_120 Triton kernels:
      - direct_bf16             (BF16 _grouped_mm + AdamW)
      - direct_mxfp4_fp8_master (Triton tl.dot_scaled MXFP4 fwd + FP8 bwd + BF16 master AdamW)
      - direct_mxfp4_fp8_sr     (Master-weight-free Triton MXFP4 + fused in-place SR kernel!)
      - direct_nvfp4_fp8_master (Triton tl.dot_scaled NVFP4 fwd + FP8 bwd + BF16 master AdamW)
      - direct_nvfp4_fp8_sr     (Master-weight-free Triton NVFP4 + fused in-place SR kernel!)
      - direct_fp8              (Triton FP8 W8A8 fwd + FP8 bwd + BF16 master AdamW)
    """

    def __init__(self, w_gu_ekn: torch.Tensor, w_dn_ekn: torch.Tensor, arm_name: str):
        super().__init__()
        from exl3_train.baselines import triton_quant_ops as tqo

        E, H, two_I = w_gu_ekn.shape
        I = two_I // 2
        self.num_experts = E
        self.hidden_dim = H
        self.intermediate_dim = I
        self.arm_name = arm_name
        self.is_sr = arm_name.endswith("_sr")
        self.sr_step_idx = 0

        if arm_name == "direct_bf16":
            self.q_mode = "bf16"
        elif arm_name.startswith("direct_mxfp4_fp8"):
            self.q_mode = "mxfp4_fp8"
        elif arm_name.startswith("direct_nvfp4_fp8"):
            self.q_mode = "nvfp4_fp8"
        elif arm_name == "direct_fp8":
            self.q_mode = "fp8"
        else:
            raise ValueError(f"Unknown direct baseline arm: {arm_name}")

        self.pending_dw_gu: Optional[torch.Tensor] = None
        self.pending_dw_dn: Optional[torch.Tensor] = None

        w_gu_b = w_gu_ekn.detach().to(torch.bfloat16).contiguous()
        w_dn_b = w_dn_ekn.detach().to(torch.bfloat16).contiguous()

        if self.q_mode == "bf16":
            self.master_gu = nn.Parameter(w_gu_b.clone())
            self.master_dn = nn.Parameter(w_dn_b.clone())
            self.w_gu_bf16 = self.master_gu
            self.w_dn_bf16 = self.master_dn
            self.base_weight_bytes = self.master_gu.nbytes + self.master_dn.nbytes
        elif self.q_mode == "mxfp4_fp8":
            self.gu_q4, self.gu_s4 = tqo.quantize_mxfp4_triton(w_gu_b.transpose(1, 2).contiguous())
            self.dn_q4, self.dn_s4 = tqo.quantize_mxfp4_triton(w_dn_b.transpose(1, 2).contiguous())
            q_bytes = self.gu_q4.nbytes + self.gu_s4.nbytes + self.dn_q4.nbytes + self.dn_s4.nbytes
            if self.is_sr:
                self.master_gu = self.master_dn = None
                self.base_weight_bytes = q_bytes
            else:
                self.master_gu = nn.Parameter(w_gu_b.clone())
                self.master_dn = nn.Parameter(w_dn_b.clone())
                self.gu_fp8_T, self.gu_fp8_s = tqo.quantize_fp8_rowwise_triton(w_gu_b)
                self.dn_fp8_T, self.dn_fp8_s = tqo.quantize_fp8_rowwise_triton(w_dn_b)
                self.base_weight_bytes = (
                    q_bytes + self.master_gu.nbytes + self.master_dn.nbytes
                    + self.gu_fp8_T.nbytes + self.dn_fp8_T.nbytes
                )
        elif self.q_mode == "nvfp4_fp8":
            self.gu_q4, self.gu_s4, self.gu_ts = tqo.quantize_nvfp4_triton(w_gu_b.transpose(1, 2).contiguous(), per_expert=True)
            self.dn_q4, self.dn_s4, self.dn_ts = tqo.quantize_nvfp4_triton(w_dn_b.transpose(1, 2).contiguous(), per_expert=True)
            q_bytes = (
                self.gu_q4.nbytes + self.gu_s4.nbytes + self.gu_ts.nbytes
                + self.dn_q4.nbytes + self.dn_s4.nbytes + self.dn_ts.nbytes
            )
            if self.is_sr:
                self.master_gu = self.master_dn = None
                self.base_weight_bytes = q_bytes
            else:
                self.master_gu = nn.Parameter(w_gu_b.clone())
                self.master_dn = nn.Parameter(w_dn_b.clone())
                self.gu_fp8_T, self.gu_fp8_s = tqo.quantize_fp8_rowwise_triton(w_gu_b)
                self.dn_fp8_T, self.dn_fp8_s = tqo.quantize_fp8_rowwise_triton(w_dn_b)
                self.base_weight_bytes = (
                    q_bytes + self.master_gu.nbytes + self.master_dn.nbytes
                    + self.gu_fp8_T.nbytes + self.dn_fp8_T.nbytes
                )
        elif self.q_mode == "fp8":
            self.master_gu = nn.Parameter(w_gu_b.clone())
            self.master_dn = nn.Parameter(w_dn_b.clone())
            self.gu_q8, self.gu_s8 = tqo.quantize_fp8_rowwise_triton(w_gu_b.transpose(1, 2).contiguous())
            self.dn_q8, self.dn_s8 = tqo.quantize_fp8_rowwise_triton(w_dn_b.transpose(1, 2).contiguous())
            self.gu_fp8_T, self.gu_fp8_s = tqo.quantize_fp8_rowwise_triton(w_gu_b)
            self.dn_fp8_T, self.dn_fp8_s = tqo.quantize_fp8_rowwise_triton(w_dn_b)
            self.base_weight_bytes = (
                self.master_gu.nbytes + self.master_dn.nbytes
                + self.gu_q8.nbytes + self.dn_q8.nbytes
                + self.gu_fp8_T.nbytes + self.dn_fp8_T.nbytes
            )

    def receive_wgrad(self, dw_gu: torch.Tensor, dw_dn: torch.Tensor):
        if self.is_sr:
            self.pending_dw_gu = dw_gu
            self.pending_dw_dn = dw_dn
        else:
            if self.master_gu.grad is None:
                self.master_gu.grad = dw_gu.to(self.master_gu.dtype)
            else:
                self.master_gu.grad.add_(dw_gu.to(self.master_gu.dtype))
            if self.master_dn.grad is None:
                self.master_dn.grad = dw_dn.to(self.master_dn.dtype)
            else:
                self.master_dn.grad.add_(dw_dn.to(self.master_dn.dtype))

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return _DirectTritonQuantMoEFn.apply(hidden_states, top_k_index, top_k_weights, self)

    @torch.no_grad()
    def post_step_requant(self, lr_sr: float = 1e-2):
        """After optimizer step: requantize master -> 4b/8b (or fused in-place SR update for SR arms!)."""
        from exl3_train.baselines import triton_quant_ops as tqo

        if self.q_mode == "bf16":
            return
        if self.is_sr:
            self.sr_step_idx += 1
            assert self.pending_dw_gu is not None and self.pending_dw_dn is not None
            # Clip per-layer gradient norm gently (matching clip_grad_norm_=1.0 stability)
            gn = (self.pending_dw_gu.float().square().sum() + self.pending_dw_dn.float().square().sum()).sqrt().item()
            scale = min(1.0, 1.0 / max(gn, 1e-8))
            eff_lr = lr_sr * scale
            if self.q_mode == "mxfp4_fp8":
                tqo.sr_update_mxfp4_inplace(self.gu_q4, self.gu_s4, self.pending_dw_gu.transpose(1, 2), eff_lr, 0.0, seed=self.sr_step_idx * 2)
                tqo.sr_update_mxfp4_inplace(self.dn_q4, self.dn_s4, self.pending_dw_dn.transpose(1, 2), eff_lr, 0.0, seed=self.sr_step_idx * 2 + 1)
            elif self.q_mode == "nvfp4_fp8":
                tqo.sr_update_nvfp4_inplace(self.gu_q4, self.gu_s4, self.gu_ts, self.pending_dw_gu.transpose(1, 2), eff_lr, 0.0, seed=self.sr_step_idx * 2)
                tqo.sr_update_nvfp4_inplace(self.dn_q4, self.dn_s4, self.dn_ts, self.pending_dw_dn.transpose(1, 2), eff_lr, 0.0, seed=self.sr_step_idx * 2 + 1)
            self.pending_dw_gu = None
            self.pending_dw_dn = None
            return

        # Master-weight arms: re-quantize updated BF16 master weights into MXFP4/NVFP4/FP8!
        if self.q_mode == "mxfp4_fp8":
            self.gu_q4, self.gu_s4 = tqo.quantize_mxfp4_triton(self.master_gu.transpose(1, 2).contiguous())
            self.dn_q4, self.dn_s4 = tqo.quantize_mxfp4_triton(self.master_dn.transpose(1, 2).contiguous())
            self.gu_fp8_T, self.gu_fp8_s = tqo.quantize_fp8_rowwise_triton(self.master_gu)
            self.dn_fp8_T, self.dn_fp8_s = tqo.quantize_fp8_rowwise_triton(self.master_dn)
        elif self.q_mode == "nvfp4_fp8":
            self.gu_q4, self.gu_s4, self.gu_ts = tqo.quantize_nvfp4_triton(self.master_gu.transpose(1, 2).contiguous(), per_expert=True)
            self.dn_q4, self.dn_s4, self.dn_ts = tqo.quantize_nvfp4_triton(self.master_dn.transpose(1, 2).contiguous(), per_expert=True)
            self.gu_fp8_T, self.gu_fp8_s = tqo.quantize_fp8_rowwise_triton(self.master_gu)
            self.dn_fp8_T, self.dn_fp8_s = tqo.quantize_fp8_rowwise_triton(self.master_dn)
        elif self.q_mode == "fp8":
            self.gu_q8, self.gu_s8 = tqo.quantize_fp8_rowwise_triton(self.master_gu.transpose(1, 2).contiguous())
            self.dn_q8, self.dn_s8 = tqo.quantize_fp8_rowwise_triton(self.master_dn.transpose(1, 2).contiguous())
            self.gu_fp8_T, self.gu_fp8_s = tqo.quantize_fp8_rowwise_triton(self.master_gu)
            self.dn_fp8_T, self.dn_fp8_s = tqo.quantize_fp8_rowwise_triton(self.master_dn)


# =============================================================================
# PART B: OUR TRUE DIRECT FULL-RANK EXL3 EXPERT TRAINING MODULE
# =============================================================================


class DirectFullRankEXL3MoEWrapper(nn.Module):
    """Wraps `@kernel-core` + `@kernel-fusion` + `@trellis-train` for TRUE DIRECT FULL-RANK
    EXL3 expert training on OLMoE-1B-7B-0924!

    Uses `EXL3MoELayer(mode="direct", train_suh_svh=True)` hooked directly into:
      - 'ef':  `EFEXL3Optimizer` (INT4 compressed residual 0.51 B/w + Adafactor + Seeded Beam-Viterbi C=4)
      - 'ef8': `EFEXL3Optimizer` (INT8 compressed residual 1.01 B/w + Adafactor + Seeded Beam-Viterbi C=4)
      - 'ef1': `PerStepDirectEXL3Optimizer(variant="ef_per_step")` (commits EVERY step C=1!)
      - 'sr':  `PerStepDirectEXL3Optimizer(variant="mwf_stochastic")` (ZERO residual, 0.38 B/w!)
    """

    def __init__(
        self,
        layer_idx: int,
        w_gu_ekn: torch.Tensor,
        w_dn_ekn: torch.Tensor,
        bpw: float,
        variant: str = "ef",
    ):
        super().__init__()
        from exl3_train import exl3_moe

        self.bpw = bpw
        self.variant = variant
        self.bank_gu, self.bank_dn = get_or_quantize_olmoe_exl3(layer_idx, w_gu_ekn, w_dn_ekn, bpw, torch.bfloat16)
        self.inner = exl3_moe.EXL3MoELayer.from_exl3_banks(
            self.bank_gu,
            self.bank_dn,
            mode="direct",
            train_suh_svh=True,
            quant_dtype="int8",
            block_scale=True,
            selective_recompute=True,
        )
        self.base_weight_bytes = self.bank_gu.nbytes + self.bank_dn.nbytes

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return self.inner(hidden_states, top_k_index, top_k_weights)


# =============================================================================
# PART C: FROZEN-BASE QLORA BASELINE & DIRECT EXL3 QLORA / H-LoRA / ReLoRA
# =============================================================================


class _FrozenGroupedQuantLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, payload: Any, offsets: torch.Tensor, mode: str):
        ctx.mode = mode
        ctx.payload = payload
        ctx.save_for_backward(offsets)
        xb = x.to(torch.bfloat16)

        if mode == "bf16":
            return torch._grouped_mm(xb, payload, offs=offsets)
        if mode == "naive_exl3":
            bank: EXL3WeightBank = payload
            w = reconstruct_had_ref(bank.trellis, bank.suh, bank.svh, bank.K_bpw, torch.bfloat16, use_fast_cuda_had=True)
            return torch._grouped_mm(xb, w, offs=offsets)
        if mode == "mxfp4_fp8":
            return torch._grouped_mm(fake_quant_mxfp4(xb.float(), 32, dim=-1).to(torch.bfloat16), payload["w_deq_fwd"], offs=offsets)
        if mode == "nvfp4_fp8":
            return torch._grouped_mm(fake_quant_nvfp4(xb.float(), 16, dim=-1).to(torch.bfloat16), payload["w_deq_fwd"], offs=offsets)
        if mode == "nf4":
            return torch._grouped_mm(xb, payload["w_deq_fwd"], offs=offsets)
        if mode == "int8":
            return torch._grouped_mm(fake_quant_int8_rowwise(xb.float(), dim=-1).to(torch.bfloat16), payload["w_deq_fwd"], offs=offsets)
        if mode == "fp8":
            return torch._grouped_mm(fake_quant_fp8_rowwise(xb.float(), dim=-1).to(torch.bfloat16), payload["w_deq_fwd"], offs=offsets)
        raise ValueError(f"Unknown mode: {mode}")

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (offsets,) = ctx.saved_tensors
        mode, payload = ctx.mode, ctx.payload
        dy = grad_out.to(torch.bfloat16).contiguous()

        if mode == "bf16":
            return torch._grouped_mm(dy, payload.transpose(1, 2), offs=offsets), None, None, None
        if mode == "naive_exl3":
            bank: EXL3WeightBank = payload
            w = reconstruct_had_ref(bank.trellis, bank.suh, bank.svh, bank.K_bpw, torch.bfloat16, use_fast_cuda_had=True)
            return torch._grouped_mm(dy, w.transpose(1, 2), offs=offsets), None, None, None
        if mode in ("mxfp4_fp8", "nvfp4_fp8"):
            dy_fp8 = fake_quant_fp8_rowwise(dy.float(), dim=-1).to(torch.bfloat16)
            return torch._grouped_mm(dy_fp8, payload["w_deq_bwd_t"], offs=offsets), None, None, None
        if mode == "nf4":
            return torch._grouped_mm(dy, payload["w_deq_fwd"].transpose(1, 2), offs=offsets), None, None, None
        if mode == "int8":
            dy_q = fake_quant_int8_rowwise(dy.float(), dim=-1).to(torch.bfloat16)
            return torch._grouped_mm(dy_q, payload["w_deq_fwd"].transpose(1, 2), offs=offsets), None, None, None
        if mode == "fp8":
            dy_q = fake_quant_fp8_rowwise(dy.float(), dim=-1).to(torch.bfloat16)
            return torch._grouped_mm(dy_q, payload["w_deq_fwd"].transpose(1, 2), offs=offsets), None, None, None
        raise ValueError(f"Unknown mode: {mode}")


class QuantizedBaselineLoRAExperts(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        w_gu_ekn: torch.Tensor,
        w_dn_ekn: torch.Tensor,
        mode: str,
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        bpw: float = 3.0,
        init_seed: int = 42,
    ):
        super().__init__()
        E, H, two_I = w_gu_ekn.shape
        I = two_I // 2
        self.num_experts, self.hidden_dim, self.intermediate_dim = E, H, I
        self.mode, self.lora_rank = mode, lora_rank
        self.lora_scale = lora_alpha / float(lora_rank)
        dev = w_gu_ekn.device

        if mode == "naive_exl3":
            b_gu, b_dn = get_or_quantize_olmoe_exl3(layer_idx, w_gu_ekn, w_dn_ekn, bpw, torch.float16)
            self.gu_payload, self.dn_payload = b_gu, b_dn
            self.base_weight_bytes = b_gu.nbytes + b_dn.nbytes
        else:
            self.gu_payload, b1 = self._make_payload(w_gu_ekn, mode)
            self.dn_payload, b2 = self._make_payload(w_dn_ekn, mode)
            self.base_weight_bytes = b1 + b2

        gen = torch.Generator(device="cpu").manual_seed(init_seed)
        a_gu = torch.empty((E, H, lora_rank), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_gu, a=math.sqrt(5), generator=gen)
        a_dn = torch.empty((E, I, lora_rank), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_dn, a=math.sqrt(5), generator=gen)

        self.lora_A_gu = nn.Parameter(a_gu.to(device=dev, dtype=torch.bfloat16))
        self.lora_B_gu = nn.Parameter(torch.zeros((E, lora_rank, 2 * I), device=dev, dtype=torch.bfloat16))
        self.lora_A_dn = nn.Parameter(a_dn.to(device=dev, dtype=torch.bfloat16))
        self.lora_B_dn = nn.Parameter(torch.zeros((E, lora_rank, H), device=dev, dtype=torch.bfloat16))

    @staticmethod
    def _make_payload(w_ekn: torch.Tensor, mode: str) -> Tuple[Any, int]:
        E, K, N = w_ekn.shape
        numel = E * K * N
        if mode == "bf16":
            return w_ekn.to(torch.bfloat16).contiguous(), numel * 2
        wf = w_ekn.float()
        if mode == "mxfp4_fp8":
            wq = fake_quant_mxfp4(wf, 32, dim=1)
            wbwd = fake_quant_fp8_rowwise(wq, dim=2).transpose(1, 2).to(torch.bfloat16).contiguous()
            return {"w_deq_fwd": wq.to(torch.bfloat16).contiguous(), "w_deq_bwd_t": wbwd}, int(numel * 4.25 / 8)
        if mode == "nvfp4_fp8":
            wq = fake_quant_nvfp4(wf, 16, dim=1)
            wbwd = fake_quant_fp8_rowwise(wq, dim=2).transpose(1, 2).to(torch.bfloat16).contiguous()
            return {"w_deq_fwd": wq.to(torch.bfloat16).contiguous(), "w_deq_bwd_t": wbwd}, int(numel * 4.50 / 8)
        if mode == "nf4":
            return {"w_deq_fwd": fake_quant_nf4(wf, 64, dim=1).to(torch.bfloat16).contiguous()}, int(numel * 4.25 / 8)
        if mode == "int8":
            return {"w_deq_fwd": fake_quant_int8_rowwise(wf, dim=1).to(torch.bfloat16).contiguous()}, int(numel)
        if mode == "fp8":
            return {"w_deq_fwd": fake_quant_fp8_rowwise(wf, dim=1).to(torch.bfloat16).contiguous()}, int(numel)
        raise ValueError(mode)

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        T, H = hidden_states.shape
        offsets, sorted_tok, _, sorted_probs = build_routing_meta(top_k_index, top_k_weights, self.num_experts)
        x_cat = hidden_states[sorted_tok].to(torch.bfloat16).contiguous()

        gu = _FrozenGroupedQuantLinearFn.apply(x_cat, self.gu_payload, offsets, self.mode)
        gu = gu + self.lora_scale * diff_grouped_mm_bf16(diff_grouped_mm_bf16(x_cat, self.lora_A_gu, offsets), self.lora_B_gu, offsets)
        gate, up = gu.chunk(2, dim=-1)
        act = (F.silu(gate) * up).contiguous()

        dn = _FrozenGroupedQuantLinearFn.apply(act, self.dn_payload, offsets, self.mode)
        dn = dn + self.lora_scale * diff_grouped_mm_bf16(diff_grouped_mm_bf16(act, self.lora_A_dn, offsets), self.lora_B_dn, offsets)

        weighted = dn * sorted_probs.to(dn.dtype).unsqueeze(-1)
        out = torch.zeros((T, H), device=hidden_states.device, dtype=hidden_states.dtype)
        out.index_add_(0, sorted_tok, weighted.to(out.dtype))
        return out

    @torch.no_grad()
    def get_peft_deltas_ekn(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.lora_scale * torch.bmm(self.lora_A_gu.float(), self.lora_B_gu.float()),
            self.lora_scale * torch.bmm(self.lora_A_dn.float(), self.lora_B_dn.float()),
        )


class DirectEXL3LoRAWrapper(nn.Module):
    """Wraps `@kernel-fusion`'s `exl3_moe.py` for PEFT LoRA, H-LoRA + suh/svh, and ReLoRA-EXL3."""

    def __init__(
        self,
        layer_idx: int,
        w_gu_ekn: torch.Tensor,
        w_dn_ekn: torch.Tensor,
        bpw: float = 3.0,
        mode: str = "peft",
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        init_seed: int = 42,
        train_scales: bool = False,
    ):
        super().__init__()
        from exl3_train import exl3_moe

        E, H, two_I = w_gu_ekn.shape
        I = two_I // 2
        self.num_experts, self.hidden_dim, self.intermediate_dim = E, H, I
        self.bpw, self.mode, self.lora_rank = bpw, mode, lora_rank
        self.lora_scale = lora_alpha / float(lora_rank)
        self.train_scales = train_scales

        self.bank_gu, self.bank_dn = get_or_quantize_olmoe_exl3(layer_idx, w_gu_ekn, w_dn_ekn, bpw, torch.bfloat16)
        self.base_weight_bytes = self.bank_gu.nbytes + self.bank_dn.nbytes
        self.register_buffer("init_suh_gu", self.bank_gu.suh.detach().clone())
        self.register_buffer("init_svh_gu", self.bank_gu.svh.detach().clone())
        self.register_buffer("init_suh_dn", self.bank_dn.suh.detach().clone())
        self.register_buffer("init_svh_dn", self.bank_dn.svh.detach().clone())
        self.committed_delta_gu_cpu: Optional[torch.Tensor] = None
        self.committed_delta_dn_cpu: Optional[torch.Tensor] = None

        inner_mode = "hlora" if mode in ("hlora", "relora") else "peft"
        self.inner = exl3_moe.EXL3MoELayer.from_exl3_banks(
            self.bank_gu,
            self.bank_dn,
            mode=inner_mode,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            train_suh_svh=train_scales,
            auto_scale_hlora=(inner_mode == "hlora"),
            quant_dtype="int8",
            block_scale=True,
            selective_recompute=True,
        )
        self._init_lora_weights(init_seed)

    def _get_inner_param(self, names: List[str]) -> Optional[torch.Tensor]:
        for nm in names:
            if hasattr(self.inner, nm) and getattr(self.inner, nm) is not None:
                return getattr(self.inner, nm)
        return None

    @torch.no_grad()
    def _init_lora_weights(self, seed: int):
        E, H, I, r = self.num_experts, self.hidden_dim, self.intermediate_dim, self.lora_rank
        gen = torch.Generator(device="cpu").manual_seed(seed)
        a_gu = torch.empty((E, H, r), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_gu, a=math.sqrt(5), generator=gen)
        a_dn = torch.empty((E, I, r), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_dn, a=math.sqrt(5), generator=gen)

        for p, src in [
            (self._get_inner_param(["lora_a_gu", "lora_A_gu", "A_gu"]), a_gu),
            (self._get_inner_param(["lora_a_dn", "lora_A_dn", "A_dn"]), a_dn),
        ]:
            if p is not None:
                if p.shape == src.shape:
                    p.copy_(src.to(p.device, p.dtype))
                elif p.shape == (src.shape[0], src.shape[2], src.shape[1]):
                    p.copy_(src.transpose(1, 2).to(p.device, p.dtype))
        for p in (
            self._get_inner_param(["lora_b_gu", "lora_B_gu", "B_gu"]),
            self._get_inner_param(["lora_b_dn", "lora_B_dn", "B_dn"]),
        ):
            if p is not None:
                p.zero_()

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return self.inner(hidden_states, top_k_index, top_k_weights)

    @torch.no_grad()
    def _current_lora_deltas_ekn(self) -> Tuple[torch.Tensor, torch.Tensor]:
        p_a_gu = self._get_inner_param(["lora_a_gu", "lora_A_gu", "A_gu"])
        p_b_gu = self._get_inner_param(["lora_b_gu", "lora_B_gu", "B_gu"])
        p_a_dn = self._get_inner_param(["lora_a_dn", "lora_A_dn", "A_dn"])
        p_b_dn = self._get_inner_param(["lora_b_dn", "lora_B_dn", "B_dn"])
        r, H, I = self.lora_rank, self.hidden_dim, self.intermediate_dim

        def _mm(A, B, K_d, N_d, scale_val: float):
            af = A.float().transpose(1, 2) if (A.shape[1] == r and A.shape[2] == K_d) else A.float()
            bf = B.float().transpose(1, 2) if (B.shape[1] == N_d and B.shape[2] == r) else B.float()
            return scale_val * torch.bmm(af, bf)

        sc_gu = float(getattr(self.inner, "lora_scale_gu", self.lora_scale))
        sc_dn = float(getattr(self.inner, "lora_scale_dn", self.lora_scale))
        d_gu_raw = _mm(p_a_gu, p_b_gu, H, 2 * I, sc_gu)
        d_dn_raw = _mm(p_a_dn, p_b_dn, I, H, sc_dn)
        if self.mode in ("hlora", "relora"):
            p_suh_gu = self._get_inner_param(["suh_gu", "gate_up_suh"])
            p_svh_gu = self._get_inner_param(["svh_gu", "gate_up_svh"])
            p_suh_dn = self._get_inner_param(["suh_dn", "down_suh"])
            p_svh_dn = self._get_inner_param(["svh_dn", "down_svh"])
            d_gu = p_suh_gu.float().unsqueeze(-1) * had128_2d_fp32(d_gu_raw) * p_svh_gu.float().unsqueeze(-2)
            d_dn = p_suh_dn.float().unsqueeze(-1) * had128_2d_fp32(d_dn_raw) * p_svh_dn.float().unsqueeze(-2)
            if self.train_scales:
                d_gu = d_gu + (
                    reconstruct_had_ref(self.bank_gu.trellis, p_suh_gu, p_svh_gu, self.bpw, torch.float32)
                    - reconstruct_had_ref(self.bank_gu.trellis, self.init_suh_gu, self.init_svh_gu, self.bpw, torch.float32)
                )
                d_dn = d_dn + (
                    reconstruct_had_ref(self.bank_dn.trellis, p_suh_dn, p_svh_dn, self.bpw, torch.float32)
                    - reconstruct_had_ref(self.bank_dn.trellis, self.init_suh_dn, self.init_svh_dn, self.bpw, torch.float32)
                )
            return d_gu, d_dn
        return d_gu_raw, d_dn_raw

    @torch.no_grad()
    def get_peft_deltas_ekn(self) -> Tuple[torch.Tensor, torch.Tensor]:
        d_gu, d_dn = self._current_lora_deltas_ekn()
        if self.committed_delta_gu_cpu is not None:
            d_gu = d_gu + self.committed_delta_gu_cpu.to(d_gu.device, torch.float32)
        if self.committed_delta_dn_cpu is not None:
            d_dn = d_dn + self.committed_delta_dn_cpu.to(d_dn.device, torch.float32)
        return d_gu, d_dn

    @torch.no_grad()
    def commit_directly_to_exl3(self, reset_lora: bool = True, reinit_seed: int = 1000) -> float:
        from exl3_train import direct_commit
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        d_gu_orig, d_dn_orig = self._current_lora_deltas_ekn()
        if self.committed_delta_gu_cpu is None:
            self.committed_delta_gu_cpu, self.committed_delta_dn_cpu = d_gu_orig.cpu(), d_dn_orig.cpu()
        else:
            self.committed_delta_gu_cpu += d_gu_orig.cpu()
            self.committed_delta_dn_cpu += d_dn_orig.cpu()

        if hasattr(direct_commit, "commit_lora_to_exl3_layer"):
            direct_commit.commit_lora_to_exl3_layer(
                self.inner,
                backend="dirty_exact",
                monotonic=True,
                over_relax_lambda="auto",
                reset_lora=reset_lora,
            )
            if not reset_lora:
                # Pure native EXL3 post-commit evaluation: zero B so LoRA contributes 0!
                self.inner.lora_b_gu.zero_()
                self.inner.lora_b_dn.zero_()
        elif hasattr(direct_commit, "commit_moe_layer"):
            direct_commit.commit_moe_layer(self.inner, reset_lora=reset_lora)
        else:
            raise RuntimeError(f"direct_commit missing commit helper; attrs={dir(direct_commit)}")
        if reset_lora:
            self._init_lora_weights(reinit_seed)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) * 1000.0


# =============================================================================
# Evaluation & Unified Runner
# =============================================================================


@torch.no_grad()
def evaluate_nll(model: nn.Module, eval_batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> Dict[str, float]:
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for inp, lbl in eval_batches:
        inp = inp.cuda(non_blocking=True)
        lbl = lbl.cuda(non_blocking=True)
        out = model(input_ids=inp, labels=lbl)
        valid = int((lbl[:, 1:] != -100).sum().item())
        total_loss += float(out.loss.item()) * valid
        total_tokens += valid
    nll = total_loss / max(1, total_tokens)
    return {"nll": nll, "ppl": math.exp(min(nll, 20.0)), "eval_tokens": total_tokens}


def _is_direct_full_rank_arm(arm_name: str) -> bool:
    return arm_name in (
        "direct_bf16",
        "direct_mxfp4_fp8_master",
        "direct_mxfp4_fp8_sr",
        "direct_nvfp4_fp8_master",
        "direct_nvfp4_fp8_sr",
        "direct_fp8",
    ) or arm_name.startswith((
        "direct_exl3_ef_",
        "direct_exl3_ef8_",
        "direct_exl3_ef1_",
        "direct_exl3_sr_",
        "direct_exl3_muon0_",
        "direct_exl3_muon0full_",
        "direct_exl3_efmuon_",
    ))


def run_single_arm(
    arm_name: str,
    model: nn.Module,
    orig_expert_weights_cpu: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    bundle: TokenBatchBundle,
    layer_indices: List[int],
    lora_rank: int = 16,
    lr_direct: float = 1e-4,
    lr_lora: float = 2e-4,
    relora_commit_every: int = 35,
    seed: int = 42,
) -> Dict[str, Any]:
    print(f"\n{'=' * 78}\nARM: {arm_name}\n{'=' * 78}")
    gc.collect()
    torch.cuda.empty_cache()

    for p in model.parameters():
        p.requires_grad_(False)

    is_direct = _is_direct_full_rank_arm(arm_name)
    lr = lr_direct if is_direct else lr_lora

    t_setup0 = time.perf_counter()
    wrappers: Dict[int, nn.Module] = {}
    total_base_bytes = 0

    for l_idx in layer_indices:
        w_gu_gpu = orig_expert_weights_cpu[l_idx][0].cuda()
        w_dn_gpu = orig_expert_weights_cpu[l_idx][1].cuda()
        l_seed = seed + l_idx * 17

        if arm_name in (
            "direct_bf16",
            "direct_mxfp4_fp8_master",
            "direct_mxfp4_fp8_sr",
            "direct_nvfp4_fp8_master",
            "direct_nvfp4_fp8_sr",
            "direct_fp8",
        ):
            mod = DirectBaselineMoEExperts(w_gu_gpu, w_dn_gpu, arm_name)
        elif arm_name.startswith((
            "direct_exl3_ef_",
            "direct_exl3_ef8_",
            "direct_exl3_ef1_",
            "direct_exl3_sr_",
            "direct_exl3_muon0_",
            "direct_exl3_muon0full_",
            "direct_exl3_efmuon_",
        )):
            parts = arm_name.split("_")
            variant = parts[2]  # ef, ef8, ef1, sr, muon0, muon0full, efmuon
            bpw = float(parts[3])
            mod = DirectFullRankEXL3MoEWrapper(l_idx, w_gu_gpu, w_dn_gpu, bpw=bpw, variant=variant)
        elif arm_name in ("bf16_lora", "mxfp4_fp8_lora", "nvfp4_fp8_lora", "nf4_lora", "int8_lora", "fp8_lora"):
            bmode = arm_name.replace("_lora", "")
            mod = QuantizedBaselineLoRAExperts(l_idx, w_gu_gpu, w_dn_gpu, bmode, lora_rank, float(lora_rank), 16.0, l_seed)
        elif arm_name.startswith("naive_exl3_"):
            bpw = float(arm_name.split("_")[2])
            mod = QuantizedBaselineLoRAExperts(l_idx, w_gu_gpu, w_dn_gpu, "naive_exl3", lora_rank, float(lora_rank), bpw, l_seed)
        elif arm_name.startswith("direct_exl3_"):
            parts = arm_name.split("_")
            bpw = float(parts[2])
            submode = parts[3]  # peft, hlora, relora, reloramuon
            eff_mode = "relora" if submode == "reloramuon" else submode
            mod = DirectEXL3LoRAWrapper(
                l_idx, w_gu_gpu, w_dn_gpu, bpw=bpw, mode=eff_mode,
                lora_rank=lora_rank, lora_alpha=float(lora_rank),
                init_seed=l_seed, train_scales=(submode in ("hlora", "relora", "reloramuon")),
            )
        else:
            raise ValueError(f"Unknown arm: {arm_name}")

        del w_gu_gpu, w_dn_gpu
        model.model.layers[l_idx].mlp.experts = mod
        wrappers[l_idx] = mod
        total_base_bytes += mod.base_weight_bytes

    torch.cuda.synchronize()
    setup_s = time.perf_counter() - t_setup0
    gc.collect()
    torch.cuda.empty_cache()

    eval_step0 = evaluate_nll(model, bundle.eval_batches)
    print(
        f"  [Step 0] Native Quantized Eval NLL={eval_step0['nll']:.4f} (PPL={eval_step0['ppl']:.2f}) | "
        f"setup={setup_s:.1f}s | expert_state={total_base_bytes/1024**3:.2f} GiB"
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    # Enable input grads so autograd flows through all 16 layers even for master-weight-free SR / Direct EXL3!
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    is_direct_baseline = arm_name in (
        "direct_bf16",
        "direct_mxfp4_fp8_master",
        "direct_mxfp4_fp8_sr",
        "direct_nvfp4_fp8_master",
        "direct_nvfp4_fp8_sr",
        "direct_fp8",
    )
    is_sr_baseline = arm_name.endswith("_sr") and not arm_name.startswith("direct_exl3_")
    is_relora = arm_name.endswith(("_relora", "_reloramuon"))
    is_direct_exl3_full = arm_name.startswith((
        "direct_exl3_ef_",
        "direct_exl3_ef8_",
        "direct_exl3_ef1_",
        "direct_exl3_sr_",
        "direct_exl3_muon0_",
        "direct_exl3_muon0full_",
        "direct_exl3_efmuon_",
    ))

    trellis_opt_inst = None
    opt = None
    if is_direct_exl3_full:
        from exl3_train import trellis_optimizer
        exl3_layers = [wrappers[l_idx].inner for l_idx in layer_indices]
        variant = arm_name.split("_")[2]
        if variant == "ef":
            trellis_opt_inst = trellis_optimizer.EFEXL3Optimizer(
                exl3_layers, lr=lr, residual_format="int4", inner_opt="adafactor",
                commit_mode="orsc", commit_interval=4, beam_width=32, lookahead=2,
            )
        elif variant == "ef8":
            trellis_opt_inst = trellis_optimizer.EFEXL3Optimizer(
                exl3_layers, lr=lr, residual_format="int8", inner_opt="adafactor",
                commit_mode="orsc", commit_interval=4, beam_width=32, lookahead=2,
            )
        elif variant == "ef1":
            trellis_opt_inst = trellis_optimizer.PerStepDirectEXL3Optimizer(
                exl3_layers, variant="ef_per_step", lr=lr, beam_width=32, lookahead=2, residual_format="int4",
            )
        elif variant == "sr":
            trellis_opt_inst = trellis_optimizer.PerStepDirectEXL3Optimizer(
                exl3_layers, variant="mwf_stochastic", lr=lr, beam_width=32, lookahead=1,
            )
        elif variant == "muon0":
            trellis_opt_inst = trellis_optimizer.MuonEXL3Optimizer(
                exl3_layers, variant="zero_mom", lr=lr, expert_subsample="auto", beam_width=16, lookahead=2,
            )
        elif variant == "muon0full":
            trellis_opt_inst = trellis_optimizer.MuonEXL3Optimizer(
                exl3_layers, variant="zero_mom", lr=lr, expert_subsample=1, beam_width=16, lookahead=2,
            )
        elif variant == "efmuon":
            trellis_opt_inst = trellis_optimizer.MuonEXL3Optimizer(
                exl3_layers, variant="ef_muon", lr=lr, commit_interval=4, beam_width=16, lookahead=2,
            )
        total_base_bytes = trellis_opt_inst.memory_stats().total_bytes
        print(f"  [Direct EXL3 Optimizer] {trellis_opt_inst.memory_stats().as_dict()}")
    elif is_relora:
        from exl3_train import trellis_optimizer
        exl3_layers = [wrappers[l_idx].inner for l_idx in layer_indices]
        if arm_name.endswith("_reloramuon"):
            trellis_opt_inst = trellis_optimizer.MuonEXL3Optimizer(
                exl3_layers, variant="relora_muon", lr=lr, merge_interval=relora_commit_every, beam_width=64,
            )
        else:
            trellis_opt_inst = trellis_optimizer.ReLoRAEXL3Optimizer(
                exl3_layers, lr=lr, merge_interval=relora_commit_every, beam_width=64, residual_preserve="svd",
            )
        total_base_bytes = trellis_opt_inst.memory_stats().total_bytes
        print(f"  [ReLoRA-EXL3 Optimizer] {trellis_opt_inst.memory_stats().as_dict()}")
    elif len(trainable_params) > 0 and not is_sr_baseline:
        opt = torch.optim.AdamW(trainable_params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)

    num_steps = len(bundle.train_batches)

    def lr_mult(step: int) -> float:
        warmup = max(1, num_steps // 10)
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, num_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_mult) if opt is not None else None

    model.train()
    torch.cuda.reset_peak_memory_stats()
    loss_curve: List[Dict[str, Any]] = []
    step_times_ms: List[float] = []

    for step, (inp, lbl) in enumerate(bundle.train_batches):
        inp = inp.cuda(non_blocking=True)
        lbl = lbl.cuda(non_blocking=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if trellis_opt_inst is not None:
            if hasattr(trellis_opt_inst, "lr"):
                trellis_opt_inst.lr = lr * lr_mult(step)
            trellis_opt_inst.zero_grad()
        elif opt is not None:
            opt.zero_grad(set_to_none=True)

        out = model(input_ids=inp, labels=lbl)
        loss = out.loss
        loss.backward()

        if trellis_opt_inst is not None:
            trellis_opt_inst.step()
        elif opt is not None:
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()

        # Post-step quantization for direct baselines (MXFP4/NVFP4/FP8)
        if is_direct_baseline:
            cur_sr_lr = (lr * 100.0) * lr_mult(step)
            for l_idx in layer_indices:
                wrappers[l_idx].post_step_requant(lr_sr=cur_sr_lr)

        torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if step >= 2:
            step_times_ms.append(dt_ms)

        loss_val = float(loss.item())
        if step == 0 or (step + 1) % 10 == 0 or step == num_steps - 1:
            loss_curve.append({"step": step + 1, "loss": loss_val, "step_ms": dt_ms})
            print(f"  step {step + 1:3d}/{num_steps}: train_loss={loss_val:.4f}  ({dt_ms:.1f} ms/step)")

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    med_step_ms = float(statistics.median(step_times_ms)) if step_times_ms else 0.0
    tok_per_s = (bundle.batch_size * bundle.seq_len) / (med_step_ms / 1000.0) if med_step_ms > 0 else 0.0

    # Flush any residual in Direct EXL3 full-rank (non-ReLoRA) before evaluating pure native EXL3 weights!
    flush_ms = None
    if (not is_relora) and trellis_opt_inst is not None and hasattr(trellis_opt_inst, "flush_all_commits"):
        torch.cuda.synchronize()
        tf0 = time.perf_counter()
        trellis_opt_inst.flush_all_commits()
        torch.cuda.synchronize()
        flush_ms = (time.perf_counter() - tf0) * 1000.0
        if hasattr(trellis_opt_inst, "commit_stats"):
            print(f"  [Flush commits] {flush_ms:.1f} ms | stats={trellis_opt_inst.commit_stats()}")

    eval_native = evaluate_nll(model, bundle.eval_batches)
    print(f"  [Final Native-Quant Eval] NLL={eval_native['nll']:.4f} (PPL={eval_native['ppl']:.2f}, delta={eval_native['nll'] - eval_step0['nll']:+.4f})")

    # For QLoRA arms (non-direct, non-relora), also run post-direct-EXL3-commit and post-merge-BF16 evaluations!
    eval_post_merge_bf16 = None
    eval_post_commit = None
    if (not is_direct) and (not is_relora):
        saved_deltas = {l_idx: wrappers[l_idx].get_peft_deltas_ekn() for l_idx in layer_indices}
        if arm_name.startswith("direct_exl3_"):
            c_ms = sum(wrappers[l_idx].commit_directly_to_exl3(reset_lora=False) for l_idx in layer_indices)
            for l_idx in layer_indices:
                assert float(wrappers[l_idx].inner.lora_b_gu.abs().max().item()) == 0.0
                assert float(wrappers[l_idx].inner.lora_b_dn.abs().max().item()) == 0.0
            eval_post_commit = evaluate_nll(model, bundle.eval_batches)
            print(f"  [Post-Direct-EXL3-Commit] NLL={eval_post_commit['nll']:.4f} (PPL={eval_post_commit['ppl']:.2f}, {c_ms:.1f} ms, lora_b_max=0.0)")

        for l_idx in layer_indices:
            w_gu_orig, w_dn_orig = orig_expert_weights_cpu[l_idx]
            d_gu, d_dn = saved_deltas[l_idx]
            w_gu_m = (w_gu_orig.cuda().float() + d_gu.float()).to(torch.bfloat16)
            w_dn_m = (w_dn_orig.cuda().float() + d_dn.float()).to(torch.bfloat16)
            model.model.layers[l_idx].mlp.experts = QuantizedBaselineLoRAExperts(l_idx, w_gu_m, w_dn_m, "bf16", lora_rank=8, lora_alpha=0.0)
            del w_gu_m, w_dn_m
        eval_post_merge_bf16 = evaluate_nll(model, bundle.eval_batches)
        print(f"  [Post-Merge Dense BF16]   NLL={eval_post_merge_bf16['nll']:.4f} (PPL={eval_post_merge_bf16['ppl']:.2f})")
    elif is_relora:
        # Final ORSC native consolidation into pure zero-adapter EXL3 mul1 trellises!
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        if hasattr(trellis_opt_inst, "commit_to_trellis"):
            trellis_opt_inst.commit_to_trellis(final_native=True)
        elif getattr(trellis_opt_inst, "_relora_impl", None) is not None:
            trellis_opt_inst._relora_impl.commit_to_trellis(final_native=True)
        else:
            for l_idx in layer_indices:
                wrappers[l_idx].commit_directly_to_exl3(reset_lora=False)
        for l_idx in layer_indices:
            assert float(wrappers[l_idx].inner.lora_b_gu.abs().max().item()) == 0.0, "lora_b_gu must be 0 post-commit!"
            assert float(wrappers[l_idx].inner.lora_b_dn.abs().max().item()) == 0.0, "lora_b_dn must be 0 post-commit!"
        torch.cuda.synchronize()
        c_ms = (time.perf_counter() - tc0) * 1000.0
        eval_post_commit = evaluate_nll(model, bundle.eval_batches)
        print(f"  [ReLoRA Final Native-EXL3] NLL={eval_post_commit['nll']:.4f} (PPL={eval_post_commit['ppl']:.2f}, {c_ms:.1f} ms, lora_b_max=0.0)")

    for l_idx in layer_indices:
        model.model.layers[l_idx].mlp.experts = nn.Identity()
    del wrappers, opt, trellis_opt_inst, trainable_params
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "track": "direct" if (is_direct or is_relora) else "qlora",
        "dataset": bundle.dataset_name,
        "train_digest": bundle.train_digest,
        "eval_digest": bundle.eval_digest,
        "num_layers": len(layer_indices),
        "num_steps": num_steps,
        "trainable_params": n_trainable,
        "expert_state_vram_gb": total_base_bytes / (1024.0 ** 3),
        "peak_train_vram_gb": peak_vram_gb,
        "median_step_ms": med_step_ms,
        "tokens_per_sec": tok_per_s,
        "flush_commit_ms": flush_ms,
        "eval_step0": eval_step0,
        "eval_native": eval_native,
        "eval_post_merge_bf16": eval_post_merge_bf16,
        "eval_post_direct_commit": eval_post_commit,
        "loss_curve": loss_curve,
    }


def main():
    parser = argparse.ArgumentParser(description="OLMoE-1B-7B-0924 Direct Full-Rank & QLoRA Quality Eval")
    parser.add_argument("--dataset", type=str, default="gsm8k", choices=["gsm8k", "wikitext2"])
    parser.add_argument("--track", type=str, default="direct", choices=["direct", "qlora", "all"])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lr-direct", type=float, default=5e-5)
    parser.add_argument("--lr-lora", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arms", type=str, default=None)
    parser.add_argument("--out", type=str, default=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "eval/quality_results.json"))
    args = parser.parse_args()

    default_direct = [
        "direct_bf16",
        "direct_mxfp4_fp8_master",
        "direct_mxfp4_fp8_sr",
        "direct_nvfp4_fp8_master",
        "direct_nvfp4_fp8_sr",
        "direct_fp8",
        "direct_exl3_ef_1.0",
        "direct_exl3_ef_1.5",
        "direct_exl3_ef_2.0",
        "direct_exl3_ef_2.5",
        "direct_exl3_ef_3.0",
        "direct_exl3_ef_3.5",
        "direct_exl3_ef_4.0",
        "direct_exl3_ef1_3.0",
        "direct_exl3_sr_3.0",
    ]
    default_qlora = [
        "bf16_lora",
        "mxfp4_fp8_lora",
        "nvfp4_fp8_lora",
        "nf4_lora",
        "naive_exl3_3.0_lora",
        "direct_exl3_1.0_hlora",
        "direct_exl3_1.5_hlora",
        "direct_exl3_2.0_hlora",
        "direct_exl3_1.5_relora",
        "direct_exl3_2.0_relora",
        "direct_exl3_2.5_peft",
        "direct_exl3_3.0_peft",
        "direct_exl3_3.5_peft",
        "direct_exl3_4.0_peft",
        "direct_exl3_3.0_hlora",
        "direct_exl3_3.0_relora",
    ]

    if args.arms:
        arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    elif args.track == "direct":
        arm_list = default_direct
    elif args.track == "qlora":
        arm_list = default_qlora
    else:
        arm_list = default_direct + default_qlora

    bundle = build_olmoe_batches(
        dataset_name=args.dataset,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        num_train_steps=args.steps,
        num_eval_batches=args.eval_batches,
        seed=args.seed,
    )
    print(
        f"Dataset={args.dataset} | steps={len(bundle.train_batches)} | eval_batches={len(bundle.eval_batches)} | "
        f"train_digest={bundle.train_digest[:16]} | eval_digest={bundle.eval_digest[:16]}"
    )

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    model.config.use_cache = False
    layer_indices = list(range(min(args.num_layers, len(model.model.layers))))

    orig_expert_weights_cpu: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for l_idx in layer_indices:
        exp = model.model.layers[l_idx].mlp.experts
        orig_expert_weights_cpu[l_idx] = (
            exp.gate_up_proj.detach().transpose(1, 2).contiguous().cpu(),
            exp.down_proj.detach().transpose(1, 2).contiguous().cpu(),
        )
        model.model.layers[l_idx].mlp.experts = nn.Identity()

    gc.collect()
    torch.cuda.empty_cache()

    results: List[Dict[str, Any]] = []
    for arm in arm_list:
        with gpu_bench_lock():
            try:
                res = run_single_arm(
                    arm_name=arm,
                    model=model,
                    orig_expert_weights_cpu=orig_expert_weights_cpu,
                    bundle=bundle,
                    layer_indices=layer_indices,
                    lora_rank=args.lora_rank,
                    lr_direct=args.lr_direct,
                    lr_lora=args.lr_lora,
                    seed=args.seed,
                )
                results.append(res)
            except Exception as exc:
                import traceback
                print(f"[ARM FAILED] {arm}: {exc}")
                traceback.print_exc()
                results.append({"arm": arm, "error": str(exc)})

        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "results": results}, f, indent=2)

    print("\n" + "=" * 120)
    print(f"SUMMARY — OLMoE-1B-7B-0924 ({args.dataset}, {args.steps} steps, {len(layer_indices)} layers, digest={bundle.train_digest[:12]})")
    print("=" * 120)
    print(
        f"{'Arm':26s} | {'Trk':6s} | {'StGB':>5s} {'PkGB':>5s} | {'ms/st':>6s} {'tok/s':>7s} | "
        f"{'Step0':>6s} {'Nativ':>6s} {'Mrg16':>6s} {'CmtEX':>6s} | {'EndLoss':>7s}"
    )
    print("-" * 120)
    for r in results:
        if "error" in r:
            print(f"{r['arm']:26s} | ERROR: {r['error']}")
            continue
        mrg = f"{r['eval_post_merge_bf16']['nll']:6.4f}" if r["eval_post_merge_bf16"] else "  (FR)"
        cmt = f"{r['eval_post_direct_commit']['nll']:6.4f}" if r["eval_post_direct_commit"] else "  (FR)"
        end_loss = r["loss_curve"][-1]["loss"] if r["loss_curve"] else float("nan")
        print(
            f"{r['arm']:26s} | {r['track']:6s} | {r['expert_state_vram_gb']:5.2f} {r['peak_train_vram_gb']:5.2f} | "
            f"{r['median_step_ms']:6.1f} {r['tokens_per_sec']:7.0f} | "
            f"{r['eval_step0']['nll']:6.4f} {r['eval_native']['nll']:6.4f} {mrg} {cmt} | {end_loss:7.4f}"
        )


if __name__ == "__main__":
    main()
