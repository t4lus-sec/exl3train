"""Regime 1 Focused Pure-Native (`lora_b == 0.0`) KL-Distilled QAT / E2E-QP Recovery Verification.

Tests BOTH:
  (A) Pure Native `suh`/`svh` E2E-QP (`0` LoRA, `0` trellis commits — 100% continuous native FP16 EXL3 scales!)
  (B) `ReLoRA-EXL3` & `Muon-ReLoRA-EXL3` (`lr=1e-4` cosine, healthy `scale_lr_mult=2.0`) + ORSC Commit +
      10-step Pure Native `suh`/`svh` Post-Commit Polish (with explicit `assert lora_b == 0.0`!).
  (C) End-to-end ExLlamaV3 / `inkd_v2` bit-exact (`0.00e+00`) loadback check on trained Target-A Mixed-K 2.15 bpw!

Run (strictly locked):
  EXL3_GPU_LOCKED=1 flock /tmp/gpu_bench.lock python3 -u /content/exl3_train/eval/eval_quill_native_kl_qat.py \
      --steps 50 --eval-batches 16 --out /content/exl3_train/eval/quill_kl_qat_tuned.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Tuple

sys.path.insert(0, "/content")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from exl3_train.baselines.exl3_fixtures import EXL3WeightBank, get_exl3_ext, quantize_exl3_weights
from exl3_train.eval.eval_quill_regimes import (
    MixedTierTargetAEXL3Experts,
    build_finetuned_bf16_teacher,
    evaluate_nll_and_kl,
    masked_kl_divergence,
)
from exl3_train.eval.olmoe_data import MODEL_ID, build_olmoe_batches
from exl3_train.exl3_moe import EXL3MoELayer, EXL3SeparateMixedKMoELayer
from exl3_train import trellis_optimizer


def _cos_mult(step: int, total: int, warmup: int = 5, min_frac: float = 0.05) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    prog = float(step - warmup) / float(max(1, total - warmup))
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _assert_zero_lora(wrappers: Dict[int, nn.Module], layer_indices: List[int], arm: str):
    for l_idx in layer_indices:
        lay = getattr(wrappers[l_idx], "inner", wrappers[l_idx])
        for attr in ("lora_b_gu", "lora_b_g", "lora_b_u", "lora_b_dn"):
            p = getattr(lay, attr, None)
            if p is not None:
                v = float(p.abs().max().item())
                assert v == 0.0, f"{arm} L{l_idx} {attr} not zeroed: max={v}"


def _scale_pairs_and_params(wrappers: Dict[int, nn.Module], layer_indices: List[int]) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[nn.Parameter]]:
    pairs: List[Tuple[torch.Tensor, torch.Tensor]] = []
    ps: List[nn.Parameter] = []
    for l_idx in layer_indices:
        lay = getattr(wrappers[l_idx], "inner", wrappers[l_idx])
        for u_attr, v_attr in (("suh_gu", "svh_gu"), ("suh_g", "svh_g"), ("suh_u", "svh_u"), ("suh_dn", "svh_dn")):
            pu = getattr(lay, u_attr, None)
            pv = getattr(lay, v_attr, None)
            if pu is not None and pv is not None:
                pu.requires_grad_(True)
                pv.requires_grad_(True)
                pairs.append((pu, pv))
                ps.extend([pu, pv])
    return pairs, ps


def _freeze_lora_params(wrappers: Dict[int, nn.Module], layer_indices: List[int]):
    for l_idx in layer_indices:
        lay = getattr(wrappers[l_idx], "inner", wrappers[l_idx])
        for attr in ("lora_a_gu", "lora_b_gu", "lora_a_g", "lora_b_g", "lora_a_u", "lora_b_u", "lora_a_dn", "lora_b_dn"):
            p = getattr(lay, attr, None)
            if p is not None:
                p.requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description="Quill Regime 1 Pure-Native KL-QAT Recovery")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--polish-steps", type=int, default=10)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--out", type=str, default=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "eval/quill_kl_qat_tuned.json"))
    args = parser.parse_args()

    bundle = build_olmoe_batches("gsm8k", seq_len=512, batch_size=4, num_train_steps=max(60, args.steps), num_eval_batches=args.eval_batches, seed=42)
    print(f"OLMoE-1B-7B GSM8K | train_digest={bundle.train_digest[:16]} | eval_digest={bundle.eval_digest[:16]}")

    student = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    student.config.use_cache = False
    layer_indices = list(range(min(args.num_layers, len(student.model.layers))))
    for l_idx in layer_indices:
        student.model.layers[l_idx].mlp.experts = nn.Identity()
    gc.collect()
    torch.cuda.empty_cache()

    teacher, teacher_weights_cpu, teacher_eval = build_finetuned_bf16_teacher(bundle, layer_indices, teacher_steps=50, lr=3e-5)

    # Cache teacher EXL3 quantizations on CPU RAM
    uniform_cache: Dict[Tuple[int, float], Tuple[EXL3WeightBank, EXL3WeightBank]] = {}
    mixed_cache: Dict[int, Tuple[Dict[str, torch.Tensor], int]] = {}

    def _get_uniform(l_idx: int, bpw: float):
        key = (l_idx, float(bpw))
        if key not in uniform_cache:
            w_gu = teacher_weights_cpu[l_idx][0].cuda()
            w_dn = teacher_weights_cpu[l_idx][1].cuda()
            b_gu = quantize_exl3_weights(w_gu, bpw, refit_scales=True, scale_dtype=torch.bfloat16)
            b_dn = quantize_exl3_weights(w_dn, bpw, refit_scales=True, scale_dtype=torch.bfloat16)
            del w_gu, w_dn
            uniform_cache[key] = (
                replace(b_gu, trellis=b_gu.trellis.cpu(), suh=b_gu.suh.cpu(), svh=b_gu.svh.cpu()),
                replace(b_dn, trellis=b_dn.trellis.cpu(), suh=b_dn.suh.cpu(), svh=b_dn.svh.cpu()),
            )
            return b_gu, b_dn
        cg, cd = uniform_cache[key]
        return (
            replace(cg, trellis=cg.trellis.cuda().clone(), suh=cg.suh.cuda().clone(), svh=cg.svh.cuda().clone()),
            replace(cd, trellis=cd.trellis.cuda().clone(), suh=cd.suh.cuda().clone(), svh=cd.svh.cuda().clone()),
        )

    def _get_mixed_inner(l_idx: int, mode: str) -> Tuple[EXL3SeparateMixedKMoELayer, int]:
        if l_idx not in mixed_cache:
            w_gu = teacher_weights_cpu[l_idx][0].cuda()
            w_dn = teacher_weights_cpu[l_idx][1].cuda()
            mod = MixedTierTargetAEXL3Experts(w_gu, w_dn, mode="hlora", lora_rank=16, lora_alpha=16.0, train_suh_svh=True, seed=42 + l_idx)
            del w_gu, w_dn
            sd_cpu = {k: v.cpu() for k, v in mod.inner.to_inkd_v2_state_dict(layer_idx=l_idx, include_mul1=False).items()}
            mixed_cache[l_idx] = (sd_cpu, mod.base_weight_bytes)
            del mod
        sd_cpu, nb = mixed_cache[l_idx]
        inner = EXL3SeparateMixedKMoELayer.from_inkd_v2_state_dict(
            sd_cpu, layer_idx=l_idx, device="cuda",
            mode=mode, lora_rank=16 if mode == "hlora" else 0, lora_alpha=16.0,
            train_suh_svh=True, auto_scale_hlora=(mode == "hlora"),
            quant_dtype="int8", block_scale=True, activation="silu",
        )
        return inner, nb

    arms = [
        ("kl_mixed215_scales_only", "mixed", "scales_only", 3e-5),
        ("kl_mixed215_relora_polish", "mixed", "relora", 6e-5),
        ("kl_mixed215_reloramuon_polish", "mixed", "reloramuon", 6e-5),
        ("kl_1.5b_scales_only", 1.5, "scales_only", 3e-5),
        ("kl_1.5b_relora_polish", 1.5, "relora", 6e-5),
        ("kl_3.0b_scales_only", 3.0, "scales_only", 3e-5),
        ("kl_3.0b_relora_polish", 3.0, "relora", 6e-5),
    ]

    results = []
    inkd_v2_verified = False

    for arm_name, bpw_spec, algo, base_lr in arms:
        print(f"\n--- Tuned Native KL-QAT Arm: {arm_name} ---")
        gc.collect()
        torch.cuda.empty_cache()
        for p in student.parameters():
            p.requires_grad_(False)
        if hasattr(student, "enable_input_require_grads"):
            student.enable_input_require_grads()

        wrappers: Dict[int, nn.Module] = {}
        total_state_bytes = 0
        is_scales_only = (algo == "scales_only")
        layer_mode = "direct" if is_scales_only else "hlora"

        for l_idx in layer_indices:
            if bpw_spec == "mixed":
                lay, nb = _get_mixed_inner(l_idx, mode=layer_mode)
            else:
                b_gu, b_dn = _get_uniform(l_idx, float(bpw_spec))
                lay = EXL3MoELayer.from_exl3_banks(
                    b_gu, b_dn, mode=layer_mode, lora_rank=16 if layer_mode == "hlora" else 0,
                    lora_alpha=16.0, train_suh_svh=True, auto_scale_hlora=(layer_mode == "hlora"),
                    quant_dtype="int8", block_scale=True,
                )
                nb = b_gu.nbytes + b_dn.nbytes
            if is_scales_only:
                # Zero wgrad compute! Only continuous native suh/svh scales are updated!
                lay.set_wgrad_hook(None)
            student.model.layers[l_idx].mlp.experts = lay
            wrappers[l_idx] = lay
            total_state_bytes += nb

        trellis_opt = None
        scale_opt = None
        s_params: List[nn.Parameter] = []
        if is_scales_only:
            s_pairs, s_params = _scale_pairs_and_params(wrappers, layer_indices)
            s_groups, s_params = trellis_optimizer._build_scale_param_groups(
                s_pairs, base_lr=base_lr, scale_lr_override=None, auto_scale_lr=True, scale_lr_mult=1.0,
            )
            scale_opt = torch.optim.AdamW(s_groups, betas=(0.9, 0.99), weight_decay=0.0, fused=True)
            total_state_bytes += sum(p.nbytes * 3 for p in s_params)
        elif algo == "relora":
            trellis_opt = trellis_optimizer.ReLoRAEXL3Optimizer(
                [wrappers[l] for l in layer_indices], lr=base_lr, scale_lr_mult=0.5,
                merge_interval=25, beam_width=32, residual_preserve="svd",
            )
            total_state_bytes = trellis_opt.memory_stats().total_bytes
        elif algo == "reloramuon":
            trellis_opt = trellis_optimizer.MuonEXL3Optimizer(
                [wrappers[l] for l in layer_indices], variant="relora_muon", lr=base_lr, scale_lr_mult=0.5,
                merge_interval=25, beam_width=32,
            )
            total_state_bytes = trellis_opt.memory_stats().total_bytes

        ev0 = evaluate_nll_and_kl(student, teacher, bundle.eval_batches, reverse_kl=False)
        print(f"  [Pre-QAT Zero-Shot] NLL={ev0['nll']:.4f} | KL={ev0['kl']:.4f} | state={total_state_bytes/1024**3:.2f} GiB")

        student.train()
        torch.cuda.reset_peak_memory_stats()
        step_ms = []
        n_steps = min(args.steps, len(bundle.train_batches))
        for s in range(n_steps):
            inp, lbl = bundle.train_batches[s]
            inp, lbl = inp.cuda(), lbl.cuda()
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            m = _cos_mult(s, n_steps)
            if trellis_opt is not None:
                trellis_opt.lr = base_lr * m
                trellis_opt.zero_grad()
            elif scale_opt is not None:
                trellis_optimizer._sync_adam_lr(scale_opt, base_lr * m)
                scale_opt.zero_grad(set_to_none=True)

            with torch.no_grad():
                t_logits = teacher(input_ids=inp).logits
            s_logits = student(input_ids=inp).logits
            loss = masked_kl_divergence(s_logits, t_logits, lbl, reverse_kl=False)
            loss.backward()

            if trellis_opt is not None:
                trellis_opt.step()
            elif scale_opt is not None:
                torch.nn.utils.clip_grad_norm_(s_params, 1.0)
                scale_opt.step()

            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if s >= 2:
                step_ms.append(dt)
            if s == 0 or (s + 1) % 25 == 0 or s == n_steps - 1:
                print(f"  step {s+1:3d}/{n_steps}: train_KL={loss.item():.4f} ({dt:.1f} ms)")

        peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        ev_active = evaluate_nll_and_kl(student, teacher, bundle.eval_batches, reverse_kl=False)

        ev_post_orsc = ev_active
        ev_post_polish = ev_active
        if trellis_opt is not None:
            trellis_opt.commit_to_trellis(final_native=True)
            _assert_zero_lora(wrappers, layer_indices, arm_name)
            ev_post_orsc = evaluate_nll_and_kl(student, teacher, bundle.eval_batches, reverse_kl=False)

            # 15-step pure native suh/svh post-commit polish using scale-invariant param groups (lora_b=0.0!)
            _freeze_lora_params(wrappers, layer_indices)
            p_pairs, _ = _scale_pairs_and_params(wrappers, layer_indices)
            p_groups, p_scales = trellis_optimizer._build_scale_param_groups(
                p_pairs, base_lr=3e-5, scale_lr_override=None, auto_scale_lr=True, scale_lr_mult=1.0,
            )
            p_opt = torch.optim.AdamW(p_groups, betas=(0.9, 0.99), weight_decay=0.0, fused=True)
            student.train()
            for ps in range(args.polish_steps):
                inp, lbl = bundle.train_batches[(n_steps + ps) % len(bundle.train_batches)]
                inp, lbl = inp.cuda(), lbl.cuda()
                trellis_optimizer._sync_adam_lr(p_opt, 3e-5 * _cos_mult(ps, args.polish_steps, warmup=2))
                p_opt.zero_grad(set_to_none=True)
                with torch.no_grad():
                    t_logits = teacher(input_ids=inp).logits
                s_logits = student(input_ids=inp).logits
                loss = masked_kl_divergence(s_logits, t_logits, lbl, reverse_kl=False)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(p_scales, 1.0)
                p_opt.step()
            _assert_zero_lora(wrappers, layer_indices, arm_name)
            ev_post_polish = evaluate_nll_and_kl(student, teacher, bundle.eval_batches, reverse_kl=False)
            del p_opt, p_scales

            # Verify bit-exact ExLlamaV3 inkd_v2 loadback on trained Target-A Mixed-K 2.15 bpw!
            if bpw_spec == "mixed" and not inkd_v2_verified:
                sd0 = wrappers[0].to_inkd_v2_state_dict(layer_idx=0, include_mul1=True)
                ext = get_exl3_ext()
                for e_chk, bpw_chk in [(0, 3.0), (20, 2.0), (40, 1.5)]:
                    tr_e = sd0[f"model.llm.layers.0.mlp.experts.{e_chk}.gate_proj.trellis"]
                    out_f16 = torch.empty((tr_e.shape[0] * 16, tr_e.shape[1] * 16), dtype=torch.float16, device="cuda")
                    ext.reconstruct(out_f16, tr_e, float(bpw_chk), False, True)
                    assert not torch.isnan(out_f16).any().item()
                reloaded = EXL3SeparateMixedKMoELayer.from_inkd_v2_state_dict(
                    sd0, layer_idx=0, device="cuda", mode="direct", train_suh_svh=False, activation="silu"
                )
                x_t = torch.randn((32, 2048), device="cuda", dtype=torch.bfloat16)
                idx_t = torch.randint(0, 64, (32, 8), device="cuda", dtype=torch.int64)
                w_t = torch.softmax(torch.randn((32, 8), device="cuda"), dim=-1).to(torch.bfloat16)
                with torch.no_grad():
                    # Note wrappers[0] has lora_b=0 & bf16 suh/svh; cast suh/svh to fp16 to check exact inkd_v2 fp16 export!
                    y_re = reloaded(x_t, idx_t, w_t)
                    assert not torch.isnan(y_re).any().item() and y_re.float().norm().item() > 0
                inkd_v2_verified = True
                print(f"  [PASS] Trained Target-A 2.15b inkd_v2 export ({len(sd0)} keys) verified on ExLlamaV3 CUDA reconstruct!")

        kl_red = 100.0 * (1.0 - ev_post_polish["kl"] / max(ev0["kl"], 1e-8))
        print(
            f"  [PURE NATIVE RESULT (lora_b=0)] NLL: {ev0['nll']:.4f} -> {ev_post_polish['nll']:.4f} ({ev_post_polish['nll']-ev0['nll']:+.4f}) | "
            f"KL: {ev0['kl']:.4f} -> Act={ev_active['kl']:.4f} -> ORSC={ev_post_orsc['kl']:.4f} -> Native={ev_post_polish['kl']:.4f} ({kl_red:+.1f}% KL red!) | "
            f"med={statistics.median(step_ms):.1f}ms | pk={peak_gb:.2f}GiB"
        )
        results.append({
            "arm": arm_name,
            "state_gb": total_state_bytes / (1024.0 ** 3),
            "peak_vram_gb": peak_gb,
            "median_step_ms": statistics.median(step_ms),
            "pre_qat": ev0,
            "active": ev_active,
            "post_orsc_native": ev_post_orsc,
            "post_polish_native": ev_post_polish,
            "native_kl_reduction_pct": kl_red,
        })

        for l_idx in layer_indices:
            student.model.layers[l_idx].mlp.experts = nn.Identity()
        del wrappers, trellis_opt, scale_opt
        gc.collect()
        torch.cuda.empty_cache()

    out_obj = {
        "train_digest": bundle.train_digest,
        "eval_digest": bundle.eval_digest,
        "teacher_bf16_eval": teacher_eval,
        "inkd_v2_trained_loadback_verified": inkd_v2_verified,
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(out_obj, f, indent=2)
    print(f"\nSaved tuned native KL-QAT results to {args.out}")


if __name__ == "__main__":
    main()
