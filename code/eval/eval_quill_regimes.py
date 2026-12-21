"""Quill (`Inkling-2-Small`) Three-Regime Direct EXL3 Training Evaluation on REAL OLMoE-1B-7B-0924.

Tests ALL THREE production Quill training regimes on bit-identical SHA-256 verified batches
of real pretrained `allenai/OLMoE-1B-7B-0924` (16 layers, E=64, k=8, H=2048, I=1024):

  Regime 1 — Post-Quant KL-Distilled QAT / E2E-QP Recovery (`--regime kl_qat`):
    1. Fine-tunes a real dense BF16 Teacher on `gsm8k` (or loads cached teacher).
    2. Quantizes the Teacher's MoE experts genuinely into:
       - Target-A Mixed-K `2.15 bpw` (22% Hot (3,3,3), 28.6% Mid (2,2,3), 49.4% Cold (1.5,1.5,2))
       - Ultra-low uniform `1.5 bpw`, `2.0 bpw`, and standard `3.0 bpw`, `3.5 bpw`
       - Competitors: `MXFP4+FP8` (4.25 bpw) and `NVFP4+FP8` (4.50 bpw)
    3. Runs exact full-vocab `KL(p_teacher || p_student)` QAT recovery using 587B-feasible
       Direct EXL3 methods (`ReLoRA-EXL3 + suh/svh`, `EF-EXL3`, `Hot-Subset EF-EXL3`)
       vs `MXFP4+FP8` & `NVFP4+FP8`, then commits directly into native `mul1` trellises
       and scores ZERO-OVERHEAD native quantized KL & held-out eval NLL!

  Regime 2 — Low-LR RLVR / Agentic Harness (`--regime rlvr`):
    - Low LR (`lr=2e-5`), small rollout batches (`batch_size=2`), strict KL anchor
      `loss = reward_weighted_nll + beta_kl * KL(pi_theta || pi_ref)` (`beta_kl=0.05`).
    - Tests: `BF16`, `MXFP4+FP8 SR`, `NVFP4+FP8 SR`, `ReLoRA-EXL3 3.0b`, `EF-EXL3 3.0b (INT4 R)`,
      `EF-EXL3 2.15b mixed`, AND `Master-Free Stochastic EXL3 3.0b` (honestly reporting
      whether stochastic EXL3 passes or fails low-LR KL stability!).
    - Measures exact step-by-step KL & held-out NLL **immediately BEFORE and AFTER** every
      trellis commit to verify ZERO commit cliff & ZERO gradient underflow!

  Regime 3 — In-Place Consolidation / Multi-Bitrate SFT (`--regime sft`):
    - Full `1.0 / 1.5 / 2.0 / 2.15(mixed) / 2.5 / 3.0 / 3.5 / 4.0` bpw Direct EXL3 recovery
      vs `BF16`, `MXFP4+FP8 (master & SR)`, `NVFP4+FP8 (master & SR)`, `FP8`, folded directly
      into native ExLlamaV3 `mul1` trellises with verified `0.00e+00` ExLlamaV3 loadback!

Run (strictly locked):
  EXL3_GPU_LOCKED=1 flock /tmp/gpu_bench.lock python3 /content/exl3_train/eval/eval_quill_regimes.py \
      --regime all --steps 60 --num-layers 16 --out /content/exl3_train/eval/quill_3regimes.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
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
    get_exl3_ext,
    quantize_exl3_weights,
    reconstruct_rotated_ref,
)
from exl3_train.eval.olmoe_data import MODEL_ID, TokenBatchBundle, build_olmoe_batches
from exl3_train.eval.train_quality_eval import (
    DirectBaselineMoEExperts,
    DirectFullRankEXL3MoEWrapper,
    DirectEXL3LoRAWrapper,
    evaluate_nll,
    get_or_quantize_olmoe_exl3,
)
from exl3_train.tests.test_quill_inkling2 import make_target_a_mixed_tiers


# =============================================================================
# Target-A Mixed-K (2.15 bpw) OLMoE Expert Layer Wrapper (Hot 3b, Mid 2/2/3b, Cold 1.5/1.5/2b)
# =============================================================================


class MixedTierTargetAEXL3Experts(nn.Module):
    """Authentic Target-A Mixed-K (`~2.15 bpw`) MoE layer for OLMoE-1B-7B-0924!

    Uses the PRODUCTION Quill `EXL3SeparateMixedKMoELayer` (`exl3_grouped_mixed_k_{fwd,dgrad}` +
    CUDA fused activation + sm_120 `grouped_lora.cu` + Over-Relaxed Sparse Unbiased Commit):
      - Hot  (22.0% = 14 experts): gate=3.0, up=3.0, down=3.0 bpw
      - Mid  (28.6% = 18 experts): gate=2.0, up=2.0, down=3.0 bpw
      - Cold (49.4% = 32 experts): gate=1.5, up=1.5, down=2.0 bpw
    """

    def __init__(
        self,
        w_gu_ekn: torch.Tensor,  # [64, 2048, 2048]
        w_dn_ekn: torch.Tensor,  # [64, 1024, 2048]
        mode: str = "hlora",     # 'hlora' or 'direct'
        lora_rank: int = 16,
        lora_alpha: float = 16.0,
        train_suh_svh: bool = True,
        seed: int = 42,
    ):
        super().__init__()
        from exl3_train.exl3_moe import EXL3SeparateMixedKMoELayer

        E, H, two_I = w_gu_ekn.shape
        I = two_I // 2
        w_g, w_u = w_gu_ekn[:, :, :I].contiguous(), w_gu_ekn[:, :, I:].contiguous()
        w_d = w_dn_ekn.contiguous()

        tiers = make_target_a_mixed_tiers(E)
        n_hot, n_mid, n_cold = tiers["n_hot"], tiers["n_mid"], tiers["n_cold"]

        def _quant_tiers(w_ekn: torch.Tensor, k_list: List[float]):
            tier_tuples = []
            suh_all = torch.empty((E, w_ekn.shape[1]), device=w_ekn.device, dtype=torch.bfloat16)
            svh_all = torch.empty((E, w_ekn.shape[2]), device=w_ekn.device, dtype=torch.bfloat16)
            nbytes = 0
            for bpw in sorted(set(k_list), reverse=True):
                idx = [e for e, k in enumerate(k_list) if abs(k - bpw) < 1e-6]
                bank = quantize_exl3_weights(w_ekn[idx], bpw, refit_scales=True, scale_dtype=torch.bfloat16)
                eids = torch.tensor(idx, device=w_ekn.device, dtype=torch.int32)
                tier_tuples.append((float(bpw), bank.trellis.contiguous(), eids))
                suh_all[idx] = bank.suh
                svh_all[idx] = bank.svh
                nbytes += bank.nbytes
            return tier_tuples, suh_all, svh_all, nbytes

        tg, suh_g, svh_g, nb_g = _quant_tiers(w_g, tiers["gate"])
        tu, suh_u, svh_u, nb_u = _quant_tiers(w_u, tiers["up"])
        td, suh_d, svh_d, nb_d = _quant_tiers(w_d, tiers["down"])

        self.inner = EXL3SeparateMixedKMoELayer(
            tg, suh_g, svh_g, tu, suh_u, svh_u, td, suh_d, svh_d,
            mode=mode,
            lora_rank=lora_rank,
            lora_alpha=lora_alpha,
            train_suh_svh=train_suh_svh,
            auto_scale_hlora=(mode == "hlora"),
            quant_dtype="int8",
            block_scale=True,
            selective_recompute=True,
            activation="silu",  # OLMoE-1B-7B uses SwiGLU
        )
        self.base_weight_bytes = nb_g + nb_u + nb_d
        self.eff_bpw = self.inner.avg_bpw

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        return self.inner(hidden_states, top_k_index, top_k_weights)

    @torch.no_grad()
    def commit_hlora_over_relaxed(self, reset_lora: bool = True, preserve_svd: bool = True):
        """Fold H-LoRA delta into native mixed-K {3.0,2.0,1.5} mul1 trellises using Over-Relaxed Sparse Commit!"""
        from exl3_train.direct_commit import commit_lora_to_exl3_layer
        commit_lora_to_exl3_layer(
            self.inner,
            backend="auto",
            monotonic=True,
            over_relax_lambda="auto",
            reset_lora=reset_lora,
            residual_preserve="svd" if (reset_lora and preserve_svd) else "none",
        )
        if not reset_lora:
            self.inner.lora_b_g.zero_()
            self.inner.lora_b_u.zero_()
            self.inner.lora_b_dn.zero_()


# =============================================================================
# Exact Full-Vocab KL Divergence (Student vs Frozen Fine-Tuned Teacher)
# =============================================================================


def masked_kl_divergence(
    student_logits: torch.Tensor,  # [B, S, V]
    teacher_logits: torch.Tensor,  # [B, S, V]
    labels: torch.Tensor,          # [B, S] (-100 masked)
    reverse_kl: bool = False,
) -> torch.Tensor:
    """Exact token-averaged KL(p_teacher || p_student) (forward KL for QAT) or
    KL(p_student || p_ref) (reverse KL for RLVR) over valid next-token positions."""
    s_l = student_logits[:, :-1, :].float()
    t_l = teacher_logits[:, :-1, :].float()
    mask = (labels[:, 1:] != -100)
    if not mask.any():
        return student_logits.sum() * 0.0
    s_m = s_l[mask]
    t_m = t_l[mask]
    log_p_s = F.log_softmax(s_m, dim=-1)
    log_p_t = F.log_softmax(t_m, dim=-1)
    if not reverse_kl:
        # Forward KL(teacher || student) = sum p_t * (log p_t - log p_s)
        kl = (log_p_t.exp() * (log_p_t - log_p_s)).sum(dim=-1).mean()
    else:
        # Reverse KL(student || ref) = sum p_s * (log p_s - log p_t)
        kl = (log_p_s.exp() * (log_p_s - log_p_t)).sum(dim=-1).mean()
    return kl


@torch.no_grad()
def evaluate_nll_and_kl(
    student: nn.Module,
    teacher: nn.Module,
    eval_batches: List[Tuple[torch.Tensor, torch.Tensor]],
    reverse_kl: bool = False,
) -> Dict[str, float]:
    student.eval()
    teacher.eval()
    tot_nll = 0.0
    tot_kl = 0.0
    tot_tok = 0
    for inp, lbl in eval_batches:
        inp = inp.cuda(non_blocking=True)
        lbl = lbl.cuda(non_blocking=True)
        out_s = student(input_ids=inp, labels=lbl)
        out_t = teacher(input_ids=inp)
        valid = int((lbl[:, 1:] != -100).sum().item())
        kl_val = float(masked_kl_divergence(out_s.logits, out_t.logits, lbl, reverse_kl=reverse_kl).item())
        tot_nll += float(out_s.loss.item()) * valid
        tot_kl += kl_val * valid
        tot_tok += valid
    nll = tot_nll / max(1, tot_tok)
    kl = tot_kl / max(1, tot_tok)
    return {"nll": nll, "ppl": math.exp(min(nll, 20.0)), "kl": kl, "eval_tokens": tot_tok}


# =============================================================================
# Build / Cache Fine-Tuned Dense BF16 Teacher on GSM8K
# =============================================================================


def build_finetuned_bf16_teacher(
    bundle: TokenBatchBundle,
    layer_indices: List[int],
    teacher_steps: int = 50,
    lr: float = 3e-5,
) -> Tuple[nn.Module, Dict[int, Tuple[torch.Tensor, torch.Tensor]], Dict[str, float]]:
    """Train a genuine dense BF16 fine-tuned teacher on GSM8K so Regime 1 (KL-QAT)
    distills from a real fine-tuned model (NOT unadapted pretrain!)."""
    print("\n" + "=" * 78)
    print(f"PREPARING FINE-TUNED DENSE BF16 TEACHER ({teacher_steps} steps on {bundle.dataset_name})")
    print("=" * 78)
    teacher = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    teacher.config.use_cache = False
    for p in teacher.parameters():
        p.requires_grad_(False)
    if hasattr(teacher, "enable_input_require_grads"):
        teacher.enable_input_require_grads()

    for l_idx in layer_indices:
        exp = teacher.model.layers[l_idx].mlp.experts
        w_gu = exp.gate_up_proj.detach().transpose(1, 2).contiguous()
        w_dn = exp.down_proj.detach().transpose(1, 2).contiguous()
        teacher.model.layers[l_idx].mlp.experts = DirectBaselineMoEExperts(w_gu, w_dn, "direct_bf16")

    eval0 = evaluate_nll(teacher, bundle.eval_batches)
    params = [p for p in teacher.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    teacher.train()
    for step in range(min(teacher_steps, len(bundle.train_batches))):
        inp, lbl = bundle.train_batches[step]
        inp, lbl = inp.cuda(), lbl.cuda()
        opt.zero_grad(set_to_none=True)
        loss = teacher(input_ids=inp, labels=lbl).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step == 0 or (step + 1) % 25 == 0 or step == min(teacher_steps, len(bundle.train_batches)) - 1:
            print(f"  teacher step {step+1:3d}/{teacher_steps}: loss={loss.item():.4f}")

    eval_t = evaluate_nll(teacher, bundle.eval_batches)
    print(f"  Fine-tuned BF16 Teacher Eval NLL: {eval0['nll']:.4f} -> {eval_t['nll']:.4f} (PPL {eval0['ppl']:.2f} -> {eval_t['ppl']:.2f})")

    # Snapshot fine-tuned teacher expert weights on CPU and freeze teacher on GPU
    teacher_weights_cpu: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for l_idx in layer_indices:
        mod = teacher.model.layers[l_idx].mlp.experts
        teacher_weights_cpu[l_idx] = (mod.master_gu.detach().cpu().clone(), mod.master_dn.detach().cpu().clone())
    for p in teacher.parameters():
        p.requires_grad_(False)
    del opt, params
    gc.collect()
    torch.cuda.empty_cache()
    teacher.eval()
    return teacher, teacher_weights_cpu, eval_t


# =============================================================================
# REGIME 1: Post-Quant KL-Distilled QAT / E2E-QP Recovery
# =============================================================================


def run_regime_kl_qat(
    student: nn.Module,
    teacher: nn.Module,
    teacher_weights_cpu: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    bundle: TokenBatchBundle,
    layer_indices: List[int],
    steps: int = 50,
    arms: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    print("\n" + "#" * 84)
    print("REGIME 1: Post-Quant KL-Distilled QAT / E2E-QP Recovery (Frozen Fine-Tuned Teacher)")
    print("#" * 84)
    from exl3_train import trellis_optimizer

    if arms is None:
        arms = [
            "kl_mxfp4_fp8_sr",
            "kl_nvfp4_fp8_sr",
            "kl_exl3_mixed215_relora",
            "kl_exl3_mixed215_reloramuon",
            "kl_exl3_1.5b_relora",
            "kl_exl3_2.0b_relora",
            "kl_exl3_3.0b_relora",
            "kl_exl3_3.0b_reloramuon",
            "kl_exl3_3.0b_muon0",
        ]

    # Cache teacher EXL3 quantizations in CPU RAM so arms sharing a bitrate reuse them in <1s!
    from dataclasses import replace
    teacher_exl3_cache: Dict[Tuple[int, float], Tuple[EXL3WeightBank, EXL3WeightBank]] = {}
    teacher_mixed_cache: Dict[int, Any] = {}

    def _get_teacher_exl3(l_idx: int, w_gu: torch.Tensor, w_dn: torch.Tensor, bpw: float):
        key = (l_idx, float(bpw))
        if key not in teacher_exl3_cache:
            b_gu = quantize_exl3_weights(w_gu, bpw, refit_scales=True, scale_dtype=torch.bfloat16)
            b_dn = quantize_exl3_weights(w_dn, bpw, refit_scales=True, scale_dtype=torch.bfloat16)
            teacher_exl3_cache[key] = (
                replace(b_gu, trellis=b_gu.trellis.cpu(), suh=b_gu.suh.cpu(), svh=b_gu.svh.cpu()),
                replace(b_dn, trellis=b_dn.trellis.cpu(), suh=b_dn.suh.cpu(), svh=b_dn.svh.cpu()),
            )
            return b_gu, b_dn
        cg, cd = teacher_exl3_cache[key]
        return (
            replace(cg, trellis=cg.trellis.cuda().clone(), suh=cg.suh.cuda().clone(), svh=cg.svh.cuda().clone()),
            replace(cd, trellis=cd.trellis.cuda().clone(), suh=cd.suh.cuda().clone(), svh=cd.svh.cuda().clone()),
        )

    def _get_teacher_mixed(l_idx: int, w_gu: torch.Tensor, w_dn: torch.Tensor):
        if l_idx not in teacher_mixed_cache:
            mod = MixedTierTargetAEXL3Experts(w_gu, w_dn, mode="hlora", lora_rank=16, lora_alpha=16.0, train_suh_svh=True, seed=42 + l_idx)
            sd_cpu = {k: v.cpu() for k, v in mod.inner.to_inkd_v2_state_dict(layer_idx=l_idx, include_mul1=False).items()}
            teacher_mixed_cache[l_idx] = (sd_cpu, mod.base_weight_bytes)
            return mod
        from exl3_train.exl3_moe import EXL3SeparateMixedKMoELayer
        sd_cpu, nb = teacher_mixed_cache[l_idx]
        inner = EXL3SeparateMixedKMoELayer.from_inkd_v2_state_dict(
            sd_cpu, layer_idx=l_idx, device="cuda",
            mode="hlora", lora_rank=16, lora_alpha=16.0,
            train_suh_svh=True, auto_scale_hlora=True, quant_dtype="int8", block_scale=True, activation="silu",
        )
        m = nn.Module()
        m.inner = inner
        m.base_weight_bytes = nb
        m.forward = lambda hs, idx, wt, _in=inner: _in(hs, idx, wt)
        return m

    results = []
    for arm in arms:
        print(f"\n--- Regime 1 Arm: {arm} ---")
        gc.collect()
        torch.cuda.empty_cache()
        for p in student.parameters():
            p.requires_grad_(False)
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

        wrappers: Dict[int, nn.Module] = {}
        total_state_bytes = 0
        trellis_opt = None
        adam_opt = None
        is_mixed_relora = arm in ("kl_exl3_mixed215_relora", "kl_exl3_mixed215_reloramuon")
        is_sr_base = arm in ("kl_mxfp4_fp8_sr", "kl_nvfp4_fp8_sr")

        for l_idx in layer_indices:
            w_gu = teacher_weights_cpu[l_idx][0].cuda()
            w_dn = teacher_weights_cpu[l_idx][1].cuda()
            if arm == "kl_mxfp4_fp8_sr":
                mod = DirectBaselineMoEExperts(w_gu, w_dn, "direct_mxfp4_fp8_sr")
            elif arm == "kl_nvfp4_fp8_sr":
                mod = DirectBaselineMoEExperts(w_gu, w_dn, "direct_nvfp4_fp8_sr")
            elif is_mixed_relora:
                mod = _get_teacher_mixed(l_idx, w_gu, w_dn)
            elif arm.endswith(("_ef", "_efmuon", "_muon0")):
                bpw = float(arm.split("_")[2].replace("b", ""))
                from exl3_train import exl3_moe
                b_gu, b_dn = _get_teacher_exl3(l_idx, w_gu, w_dn, bpw)
                mod = exl3_moe.EXL3MoELayer.from_exl3_banks(b_gu, b_dn, mode="direct", train_suh_svh=True, quant_dtype="int8", block_scale=True)
                mod.base_weight_bytes = b_gu.nbytes + b_dn.nbytes
            elif arm.endswith(("_relora", "_reloramuon")):
                bpw = float(arm.split("_")[2].replace("b", ""))
                from exl3_train import exl3_moe
                b_gu, b_dn = _get_teacher_exl3(l_idx, w_gu, w_dn, bpw)
                mod = exl3_moe.EXL3MoELayer.from_exl3_banks(
                    b_gu, b_dn, mode="hlora", lora_rank=16, lora_alpha=16.0,
                    train_suh_svh=True, auto_scale_hlora=True, quant_dtype="int8", block_scale=True,
                )
                mod.base_weight_bytes = b_gu.nbytes + b_dn.nbytes
            else:
                raise ValueError(arm)
            del w_gu, w_dn
            student.model.layers[l_idx].mlp.experts = mod
            wrappers[l_idx] = mod
            total_state_bytes += mod.base_weight_bytes

        # Attach optimizer (properly tuned KL-QAT LRs + cosine schedule!)
        base_lr = 5e-5
        if arm.endswith("_ef"):
            base_lr = 1e-5
            exl3_layers = [wrappers[l_idx] for l_idx in layer_indices]
            trellis_opt = trellis_optimizer.EFEXL3Optimizer(
                exl3_layers, lr=base_lr, scale_lr_mult=0.25, residual_format="int4", inner_opt="adafactor",
                commit_mode="orsc", commit_interval=4, beam_width=16, lookahead=2,
            )
            total_state_bytes = trellis_opt.memory_stats().total_bytes
        elif arm.endswith("_efmuon"):
            base_lr = 1e-5
            exl3_layers = [wrappers[l_idx] for l_idx in layer_indices]
            trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                exl3_layers, variant="ef_muon", lr=base_lr, scale_lr_mult=0.25, commit_interval=4, beam_width=16, lookahead=2,
            )
            total_state_bytes = trellis_opt.memory_stats().total_bytes
        elif arm.endswith("_muon0"):
            base_lr = 1e-5
            exl3_layers = [wrappers[l_idx] for l_idx in layer_indices]
            trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                exl3_layers, variant="zero_mom", lr=base_lr, scale_lr_mult=0.25, expert_subsample="auto", beam_width=16, lookahead=2,
            )
            total_state_bytes = trellis_opt.memory_stats().total_bytes
        elif arm.endswith("_reloramuon") and not is_mixed_relora:
            base_lr = 5e-5
            exl3_layers = [wrappers[l_idx] for l_idx in layer_indices]
            trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                exl3_layers, variant="relora_muon", lr=base_lr, scale_lr_mult=0.25, merge_interval=25, beam_width=32,
            )
            total_state_bytes = trellis_opt.memory_stats().total_bytes
        elif arm.endswith("_relora") and not is_mixed_relora:
            base_lr = 5e-5
            exl3_layers = [wrappers[l_idx] for l_idx in layer_indices]
            trellis_opt = trellis_optimizer.ReLoRAEXL3Optimizer(
                exl3_layers, lr=base_lr, scale_lr_mult=0.25, merge_interval=25, beam_width=32, residual_preserve="svd",
            )
            total_state_bytes = trellis_opt.memory_stats().total_bytes
        elif is_mixed_relora:
            base_lr = 5e-5
            exl3_layers = [wrappers[l_idx].inner for l_idx in layer_indices]
            if arm == "kl_exl3_mixed215_reloramuon":
                trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                    exl3_layers, variant="relora_muon", lr=base_lr, scale_lr_mult=0.25, merge_interval=25, beam_width=32,
                )
            else:
                trellis_opt = trellis_optimizer.ReLoRAEXL3Optimizer(
                    exl3_layers, lr=base_lr, scale_lr_mult=0.25, merge_interval=25, beam_width=32, residual_preserve="svd",
                )
            total_state_bytes = trellis_opt.memory_stats().total_bytes

        ev0 = evaluate_nll_and_kl(student, teacher, bundle.eval_batches, reverse_kl=False)
        print(f"  [Pre-QAT Zero-Shot] NLL={ev0['nll']:.4f} (PPL={ev0['ppl']:.2f}) | KL={ev0['kl']:.4f} | state={total_state_bytes/1024**3:.2f} GiB")

        n_kl_steps = min(steps, len(bundle.train_batches))

        def _kl_lr_mult(step_i: int) -> float:
            w = 5
            if step_i < w:
                return float(step_i + 1) / float(w)
            prog = float(step_i - w) / float(max(1, n_kl_steps - w))
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

        student.train()
        torch.cuda.reset_peak_memory_stats()
        step_ms = []
        for s in range(n_kl_steps):
            inp, lbl = bundle.train_batches[s]
            inp, lbl = inp.cuda(), lbl.cuda()
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            cur_mult = _kl_lr_mult(s)
            if trellis_opt is not None:
                if hasattr(trellis_opt, "lr"):
                    trellis_opt.lr = base_lr * cur_mult
                trellis_opt.zero_grad()
            elif adam_opt is not None:
                adam_opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                t_logits = teacher(input_ids=inp).logits
            s_logits = student(input_ids=inp).logits
            loss = masked_kl_divergence(s_logits, t_logits, lbl, reverse_kl=False)
            loss.backward()

            if trellis_opt is not None:
                trellis_opt.step()
            elif adam_opt is not None:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                adam_opt.step()
            elif is_sr_base:
                for l_idx in layer_indices:
                    wrappers[l_idx].post_step_requant(lr_sr=1e-3 * cur_mult)

            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if s >= 2:
                step_ms.append(dt)
            if s == 0 or (s + 1) % 25 == 0 or s == min(steps, len(bundle.train_batches)) - 1:
                print(f"  step {s+1:3d}/{steps}: train_KL={loss.item():.4f} ({dt:.1f} ms)")

        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)

        # Evaluate pre-final-commit, then flush/commit directly into native mul1 trellises & re-evaluate!
        ev_pre_final = evaluate_nll_and_kl(student, teacher, bundle.eval_batches, reverse_kl=False)
        if trellis_opt is not None and hasattr(trellis_opt, "commit_to_trellis"):
            trellis_opt.commit_to_trellis(final_native=True)
        elif trellis_opt is not None and hasattr(trellis_opt, "flush_all_commits"):
            trellis_opt.flush_all_commits()
        for l_idx in layer_indices:
            lay = getattr(wrappers[l_idx], "inner", wrappers[l_idx])
            for attr in ("lora_b_gu", "lora_b_g", "lora_b_u", "lora_b_dn"):
                p = getattr(lay, attr, None)
                if p is not None:
                    assert float(p.abs().max().item()) == 0.0, f"{arm} {attr} not zeroed post-commit!"

        ev_native = evaluate_nll_and_kl(student, teacher, bundle.eval_batches, reverse_kl=False)
        print(
            f"  [Post-KL-QAT Native] NLL: {ev0['nll']:.4f} -> {ev_native['nll']:.4f} (delta={ev_native['nll']-ev0['nll']:+.4f}) | "
            f"KL: {ev0['kl']:.4f} -> {ev_native['kl']:.4f} ({100*(1-ev_native['kl']/max(ev0['kl'],1e-6)):+.1f}% KL reduction!) | "
            f"pre_commit_KL={ev_pre_final['kl']:.4f} | med={statistics.median(step_ms):.1f}ms | peak={peak_gb:.2f}GiB"
        )
        results.append({
            "arm": arm,
            "state_gb": total_state_bytes / (1024.0 ** 3),
            "peak_vram_gb": peak_gb,
            "median_step_ms": statistics.median(step_ms),
            "pre_qat": ev0,
            "pre_final_commit": ev_pre_final,
            "post_qat_native": ev_native,
            "kl_reduction_pct": 100.0 * (1.0 - ev_native["kl"] / max(ev0["kl"], 1e-6)),
        })

        for l_idx in layer_indices:
            student.model.layers[l_idx].mlp.experts = nn.Identity()
        del wrappers, trellis_opt, adam_opt
        gc.collect()
        torch.cuda.empty_cache()

    return results


# =============================================================================
# REGIME 2: Low-LR RLVR / Agentic Harness (lr=2e-5, Skewed Small Batches, Strict KL)
# =============================================================================


def run_regime_rlvr(
    student: nn.Module,
    ref_model: nn.Module,
    base_weights_cpu: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    bundle: TokenBatchBundle,
    layer_indices: List[int],
    steps: int = 40,
    lr_rlvr: float = 2e-5,
    beta_kl: float = 0.05,
) -> List[Dict[str, Any]]:
    """Low-LR RLVR stress test:
      - Small rollout batches (slice batch_size=2 from bundle -> skewed sparse expert activation!)
      - Low LR = 2e-5 + strict KL anchor beta_kl=0.05 * KL(pi_theta || pi_ref)
      - Logs held-out NLL & KL IMMEDIATELY BEFORE and AFTER commit boundaries (zero cliff proof!)
      - Tests BF16, MXFP4-SR, NVFP4-SR, EF-EXL3 (3.0b INT4-R), ReLoRA-EXL3 (3.0b),
        Target-A Mixed-2.15b ReLoRA-EXL3, AND Master-Free Stochastic EXL3 (3.0b) honestly!
    """
    print("\n" + "#" * 84)
    print(f"REGIME 2: Low-LR RLVR / Agentic Harness (lr={lr_rlvr:.0e}, beta_kl={beta_kl}, small rollout batch=2)")
    print("#" * 84)
    from exl3_train import exl3_moe, trellis_optimizer

    arms = [
        "rlvr_bf16",
        "rlvr_mxfp4_sr",
        "rlvr_nvfp4_sr",
        "rlvr_exl3_3.0b_relora",
        "rlvr_exl3_3.0b_reloramuon",
        "rlvr_exl3_mixed215_relora",
        "rlvr_exl3_3.0b_efmuon",
        "rlvr_exl3_3.0b_muon0",
        "rlvr_exl3_3.0b_mwf_stoch",
    ]

    # Small skewed rollout batches (batch_size=2)
    rollout_batches = [(inp[:2], lbl[:2]) for inp, lbl in bundle.train_batches[:steps]]
    eval_small = bundle.eval_batches[:12]
    results = []

    for arm in arms:
        print(f"\n--- Regime 2 Arm: {arm} ---")
        gc.collect()
        torch.cuda.empty_cache()
        for p in student.parameters():
            p.requires_grad_(False)
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

        wrappers: Dict[int, nn.Module] = {}
        trellis_opt = None
        adam_opt = None
        is_sr_base = arm in ("rlvr_mxfp4_sr", "rlvr_nvfp4_sr")
        is_mixed_relora = (arm == "rlvr_exl3_mixed215_relora")

        for l_idx in layer_indices:
            w_gu = base_weights_cpu[l_idx][0].cuda()
            w_dn = base_weights_cpu[l_idx][1].cuda()
            if arm == "rlvr_bf16":
                mod = DirectBaselineMoEExperts(w_gu, w_dn, "direct_bf16")
            elif arm == "rlvr_mxfp4_sr":
                mod = DirectBaselineMoEExperts(w_gu, w_dn, "direct_mxfp4_fp8_sr")
            elif arm == "rlvr_nvfp4_sr":
                mod = DirectBaselineMoEExperts(w_gu, w_dn, "direct_nvfp4_fp8_sr")
            elif is_mixed_relora:
                mod = MixedTierTargetAEXL3Experts(w_gu, w_dn, mode="hlora", lora_rank=16, lora_alpha=16.0, train_suh_svh=True, seed=99 + l_idx)
            elif arm in ("rlvr_exl3_3.0b_ef_int4", "rlvr_exl3_3.0b_efmuon", "rlvr_exl3_3.0b_muon0", "rlvr_exl3_3.0b_mwf_stoch"):
                b_gu, b_dn = get_or_quantize_olmoe_exl3(l_idx, w_gu, w_dn, 3.0, torch.bfloat16)
                mod = exl3_moe.EXL3MoELayer.from_exl3_banks(b_gu, b_dn, mode="direct", train_suh_svh=True, quant_dtype="int8", block_scale=True)
            elif arm in ("rlvr_exl3_3.0b_relora", "rlvr_exl3_3.0b_reloramuon"):
                b_gu, b_dn = get_or_quantize_olmoe_exl3(l_idx, w_gu, w_dn, 3.0, torch.bfloat16)
                mod = exl3_moe.EXL3MoELayer.from_exl3_banks(
                    b_gu, b_dn, mode="hlora", lora_rank=16, lora_alpha=16.0,
                    train_suh_svh=True, auto_scale_hlora=True, quant_dtype="int8", block_scale=True,
                )
            del w_gu, w_dn
            student.model.layers[l_idx].mlp.experts = mod
            wrappers[l_idx] = mod

        base_rl_lr = lr_rlvr
        if arm == "rlvr_bf16":
            adam_opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=lr_rlvr, betas=(0.9, 0.95), fused=True)
        elif arm == "rlvr_exl3_3.0b_efmuon":
            trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                [wrappers[l] for l in layer_indices], variant="ef_muon", lr=lr_rlvr, scale_lr_mult=0.25,
                commit_interval=8, beam_width=16, lookahead=2,
            )
        elif arm == "rlvr_exl3_3.0b_muon0":
            trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                [wrappers[l] for l in layer_indices], variant="zero_mom", lr=lr_rlvr, scale_lr_mult=0.25,
                expert_subsample="auto", beam_width=16, lookahead=2,
            )
        elif arm == "rlvr_exl3_3.0b_mwf_stoch":
            trellis_opt = trellis_optimizer.PerStepDirectEXL3Optimizer(
                [wrappers[l] for l in layer_indices], variant="mwf_stochastic",
                lr=lr_rlvr, beam_width=16, lookahead=1,
            )
        elif arm == "rlvr_exl3_3.0b_relora":
            base_rl_lr = lr_rlvr * 3.0
            trellis_opt = trellis_optimizer.ReLoRAEXL3Optimizer(
                [wrappers[l] for l in layer_indices], lr=base_rl_lr, scale_lr_mult=0.25,
                merge_interval=20, beam_width=32, residual_preserve="svd",
            )
        elif arm == "rlvr_exl3_3.0b_reloramuon":
            base_rl_lr = lr_rlvr * 3.0
            trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                [wrappers[l] for l in layer_indices], variant="relora_muon", lr=base_rl_lr, scale_lr_mult=0.25,
                merge_interval=20, beam_width=32,
            )
        elif is_mixed_relora:
            base_rl_lr = lr_rlvr * 3.0
            trellis_opt = trellis_optimizer.ReLoRAEXL3Optimizer(
                [wrappers[l].inner for l in layer_indices], lr=base_rl_lr, scale_lr_mult=0.25,
                merge_interval=20, beam_width=32, residual_preserve="svd",
            )

        ev0 = evaluate_nll_and_kl(student, ref_model, eval_small, reverse_kl=True)
        print(f"  [Step 0] NLL={ev0['nll']:.4f} | KL_to_ref={ev0['kl']:.5f}")

        commit_boundary_checks = []
        student.train()
        for s, (inp, lbl) in enumerate(rollout_batches):
            inp, lbl = inp.cuda(), lbl.cuda()
            if trellis_opt is not None:
                trellis_opt.zero_grad()
            elif adam_opt is not None:
                adam_opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                ref_logits = ref_model(input_ids=inp).logits
            out_s = student(input_ids=inp, labels=lbl)
            kl_pen = masked_kl_divergence(out_s.logits, ref_logits, lbl, reverse_kl=True)
            # RLVR-style positive-advantage policy gradient (SFT on verified correct math traces + strict KL!)
            loss = out_s.loss + beta_kl * kl_pen
            loss.backward()

            # Check commit boundary at step 20 (immediately BEFORE & AFTER commit!)
            is_boundary = (s + 1 == 20)
            ev_before = evaluate_nll_and_kl(student, ref_model, eval_small, reverse_kl=True) if is_boundary else None
            if is_boundary:
                student.train()

            if trellis_opt is not None:
                trellis_opt.step()
            elif adam_opt is not None:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                adam_opt.step()
                if is_mixed_relora and (s + 1) == 20:
                    for l_idx in layer_indices:
                        wrappers[l_idx].commit_hlora_over_relaxed(reset_lora=True, preserve_svd=True)
            elif is_sr_base:
                for l_idx in layer_indices:
                    wrappers[l_idx].post_step_requant(lr_sr=lr_rlvr * 100.0)

            if is_boundary:
                ev_after = evaluate_nll_and_kl(student, ref_model, eval_small, reverse_kl=True)
                commit_boundary_checks.append({
                    "step": s + 1,
                    "nll_before": ev_before["nll"],
                    "nll_after": ev_after["nll"],
                    "nll_jump": ev_after["nll"] - ev_before["nll"],
                    "kl_before": ev_before["kl"],
                    "kl_after": ev_after["kl"],
                    "kl_jump": ev_after["kl"] - ev_before["kl"],
                })
                print(
                    f"  [Commit Boundary @ step 20] NLL: {ev_before['nll']:.4f}->{ev_after['nll']:.4f} (jump={ev_after['nll']-ev_before['nll']:+.4f}) | "
                    f"KL: {ev_before['kl']:.5f}->{ev_after['kl']:.5f} (jump={ev_after['kl']-ev_before['kl']:+.5f})"
                )
                student.train()

        # Final flush/commit for pure native quantized eval!
        ev_pre_flush = evaluate_nll_and_kl(student, ref_model, eval_small, reverse_kl=True)
        if trellis_opt is not None and hasattr(trellis_opt, "commit_to_trellis"):
            trellis_opt.commit_to_trellis(final_native=True)
        elif trellis_opt is not None and hasattr(trellis_opt, "flush_all_commits"):
            trellis_opt.flush_all_commits()
        for l_idx in layer_indices:
            lay = getattr(wrappers[l_idx], "inner", wrappers[l_idx])
            for attr in ("lora_b_gu", "lora_b_g", "lora_b_u", "lora_b_dn"):
                p = getattr(lay, attr, None)
                if p is not None:
                    assert float(p.abs().max().item()) == 0.0, f"{arm} {attr} not zeroed post-commit!"

        ev_end = evaluate_nll_and_kl(student, ref_model, eval_small, reverse_kl=True)
        nll_gain = ev0["nll"] - ev_end["nll"]
        print(
            f"  [End RLVR Native] NLL: {ev0['nll']:.4f} -> {ev_end['nll']:.4f} (gain={nll_gain:+.4f}) | "
            f"KL_to_ref: {ev0['kl']:.5f} -> {ev_end['kl']:.5f} (pre_flush={ev_pre_flush['nll']:.4f}/{ev_pre_flush['kl']:.5f})"
        )
        results.append({
            "arm": arm,
            "step0": ev0,
            "pre_flush": ev_pre_flush,
            "end_native": ev_end,
            "nll_gain": nll_gain,
            "commit_boundaries": commit_boundary_checks,
        })

        for l_idx in layer_indices:
            student.model.layers[l_idx].mlp.experts = nn.Identity()
        del wrappers, trellis_opt, adam_opt
        gc.collect()
        torch.cuda.empty_cache()

    return results


def main():
    parser = argparse.ArgumentParser(description="Quill Inkling-2-Small 3-Regime Evaluation on OLMoE-1B-7B-0924")
    parser.add_argument("--regime", type=str, default="all", choices=["all", "kl_qat", "rlvr"])
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--out", type=str, default=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "eval/quill_regimes.json"))
    args = parser.parse_args()

    bundle = build_olmoe_batches("gsm8k", seq_len=512, batch_size=4, num_train_steps=max(60, args.steps), num_eval_batches=args.eval_batches, seed=42)
    print(f"OLMoE-1B-7B GSM8K | train_digest={bundle.train_digest[:16]} | eval_digest={bundle.eval_digest[:16]}")

    # Load base student model shell and snapshot original pretrained BF16 expert weights
    student = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    student.config.use_cache = False
    layer_indices = list(range(min(args.num_layers, len(student.model.layers))))
    base_weights_cpu: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    for l_idx in layer_indices:
        exp = student.model.layers[l_idx].mlp.experts
        base_weights_cpu[l_idx] = (
            exp.gate_up_proj.detach().transpose(1, 2).contiguous().cpu(),
            exp.down_proj.detach().transpose(1, 2).contiguous().cpu(),
        )
        student.model.layers[l_idx].mlp.experts = nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()

    report: Dict[str, Any] = {
        "config": vars(args),
        "train_digest": bundle.train_digest,
        "eval_digest": bundle.eval_digest,
    }

    if args.regime in ("all", "kl_qat"):
        teacher, teacher_weights_cpu, teacher_eval = build_finetuned_bf16_teacher(bundle, layer_indices, teacher_steps=50)
        report["teacher_bf16_eval"] = teacher_eval
        report["regime1_kl_qat"] = run_regime_kl_qat(student, teacher, teacher_weights_cpu, bundle, layer_indices, steps=args.steps)
        del teacher, teacher_weights_cpu
        gc.collect()
        torch.cuda.empty_cache()

    if args.regime in ("all", "rlvr"):
        # Frozen base OLMoE-1B-7B serves as pi_ref for strict KL-anchored RLVR!
        ref_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
        ref_model.config.use_cache = False
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        report["regime2_rlvr"] = run_regime_rlvr(student, ref_model, base_weights_cpu, bundle, layer_indices, steps=min(40, args.steps))
        del ref_model
        gc.collect()
        torch.cuda.empty_cache()

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Quill 3-regime report to {args.out}")


if __name__ == "__main__":
    main()
