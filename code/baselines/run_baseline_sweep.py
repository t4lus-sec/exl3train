"""Comprehensive Baseline Speed, Numerical Quality, Roofline & Offload Sweep on sm_120.

Run under `flock /tmp/gpu_bench.lock python3 -m baselines.run_baseline_sweep` (from /content/exl3_train).
Saves structured JSON results to `/content/exl3_train/baselines/baseline_results.json`.
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
import torch

from .exl3_fixtures import (
    error_metrics,
    make_realistic_activations,
    make_realistic_grads,
    make_realistic_weights,
    moe_layer_fp32_oracle,
    quantize_exl3_weights,
)
from .competitors import (
    BF16DirectBaseline,
    BF16QLoRABaseline,
    BNBQLoRABaseline,
    EightBitDirectBaseline,
    EightBitQLoRABaseline,
    HW_SM120,
    MXFP4FP8DirectBaseline,
    MXFP4FP8QLoRABaseline,
    MXFP4W4A16Gnf4QLoRABaseline,
    NVFP4FP8DirectBaseline,
    NVFP4FP8QLoRABaseline,
    NF4GroupedQLoRABaseline,
    NaiveEXL3QLoRABaseline,
    blackwell_roofline_ms,
    memory_and_offload_table,
)
from .workloads import WORKLOADS, make_routing


def bench_gpu_ms(fn, warmup: int = 3, iters: int = 12) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def measure_pcie_bandwidth() -> dict[str, float]:
    """Measure pinned SysRAM <-> GPU PCIe bandwidth (H2D and D2H) on this G4 node."""
    nbytes = 512 * 1024 * 1024  # 512 MiB
    cpu_pin = torch.empty((nbytes,), dtype=torch.uint8, pin_memory=True)
    gpu_buf = torch.empty((nbytes,), dtype=torch.uint8, device="cuda")

    ms_h2d = bench_gpu_ms(lambda: gpu_buf.copy_(cpu_pin, non_blocking=True), warmup=3, iters=10)
    ms_d2h = bench_gpu_ms(lambda: cpu_pin.copy_(gpu_buf, non_blocking=True), warmup=3, iters=10)
    h2d_gbs = (nbytes / 1e9) / (ms_h2d / 1e3)
    d2h_gbs = (nbytes / 1e9) / (ms_d2h / 1e3)
    del cpu_pin, gpu_buf
    torch.cuda.empty_cache()
    return {"h2d_gbs": round(h2d_gbs, 2), "d2h_gbs": round(d2h_gbs, 2)}


def run_quality_sweep() -> dict:
    """Measure full MoE layer Forward + Backward (dX, d_probs, dW_gu/dW_down or LoRA grads)
    SNR, rel L2 error, and gradient cosine similarity vs exact FP32 unquantized oracle.

    Tests BOTH realistic heavy-tailed outlier tensors AND Gaussian tensors!
    """
    E, k, H, I, T = 16, 4, 1024, 512, 256
    routing = make_routing(T, E, k, mode="zipf", zipf_s=0.9, seed=42)
    results = {}

    for dist_name, heavy in [("heavy_tail_outliers", True), ("gaussian", False)]:
        W_gu = make_realistic_weights(E, H, 2 * I, heavy_tail=heavy, seed=101)
        W_dn = make_realistic_weights(E, I, H, heavy_tail=heavy, seed=102)
        X = make_realistic_activations(T, H, heavy_tail=heavy, outlier_scale=25.0, seed=201)
        dY = make_realistic_grads(T, H, heavy_tail=heavy, outlier_scale=20.0, seed=301)

        # --- Direct Training Quality (no LoRA, full W_gu & W_down) ---
        oracle_direct = moe_layer_fp32_oracle(
            X, W_gu, W_dn, dY,
            routing.sorted_token_idx, routing.sorted_probs, routing.offsets,
        )
        # Also compute exact FP32 dW_gu and dW_down via autograd
        W_gu_v = W_gu.detach().float().requires_grad_(True)
        W_dn_v = W_dn.detach().float().requires_grad_(True)
        tok = routing.sorted_token_idx.long()
        offs_h = routing.offsets.tolist()
        X_cat = X.float()[tok]
        dn_parts = []
        prev = 0
        for e, end in enumerate(offs_h):
            if end > prev:
                gu = X_cat[prev:end] @ W_gu_v[e]
                act = torch.nn.functional.silu(gu[:, :I]) * gu[:, I:]
                dn_parts.append(act @ W_dn_v[e])
            prev = end
        Y_cat = torch.cat(dn_parts, dim=0)
        Y_out_ref = torch.zeros_like(X.float())
        Y_out_ref.index_add_(0, tok, Y_cat * routing.sorted_probs.float().unsqueeze(-1))
        Y_out_ref.backward(dY.float())
        dW_gu_ref = W_gu_v.grad.detach()
        dW_dn_ref = W_dn_v.grad.detach()

        direct_arms = [
            BF16DirectBaseline(W_gu, W_dn),
            MXFP4FP8DirectBaseline(W_gu, W_dn, mode="master_adamw"),
            MXFP4FP8DirectBaseline(W_gu, W_dn, mode="master_free_sr"),
            NVFP4FP8DirectBaseline(W_gu, W_dn, mode="master_adamw"),
            NVFP4FP8DirectBaseline(W_gu, W_dn, mode="master_free_sr"),
            EightBitDirectBaseline(W_gu, W_dn, fmt="fp8"),
            EightBitDirectBaseline(W_gu, W_dn, fmt="int8"),
        ]
        dist_direct = {}
        for arm in direct_arms:
            out = arm.step(X, dY, routing, run_opt=False)
            m_y = error_metrics(out["Y_out"], oracle_direct["Y_out"])
            m_dx = error_metrics(out["dX"], oracle_direct["dX"])
            m_dp = error_metrics(out["d_probs"], oracle_direct["d_probs"])
            m_dwg = error_metrics(out["dW_gu"], dW_gu_ref)
            m_dwd = error_metrics(out["dW_down"], dW_dn_ref)
            dist_direct[arm.name] = {
                "Y_snr_db": round(m_y["snr_db"], 2), "Y_rel_l2": round(m_y["rel_l2"], 4), "Y_cos": round(m_y["cos_sim"], 6),
                "dX_snr_db": round(m_dx["snr_db"], 2), "dX_rel_l2": round(m_dx["rel_l2"], 4), "dX_cos": round(m_dx["cos_sim"], 6),
                "dprob_cos": round(m_dp["cos_sim"], 6),
                "dW_gu_snr_db": round(m_dwg["snr_db"], 2), "dW_gu_cos": round(m_dwg["cos_sim"], 6),
                "dW_dn_snr_db": round(m_dwd["snr_db"], 2), "dW_dn_cos": round(m_dwd["cos_sim"], 6),
            }
            del arm

        # Also evaluate genuine EXL3 (reconstructed exact BF16 forward/backward & weight quality) across K_bpw!
        for K_bpw in [2.0, 2.5, 3.0, 3.5, 4.0, 6.0]:
            b_gu = quantize_exl3_weights(W_gu, K_bpw=K_bpw, refit_scales=True, seed=42)
            b_dn = quantize_exl3_weights(W_dn, K_bpw=K_bpw, refit_scales=True, seed=43)
            wq_gu = b_gu.reconstruct(out_dtype=torch.float32, fast_cuda_had=False)
            wq_dn = b_dn.reconstruct(out_dtype=torch.float32, fast_cuda_had=False)
            # Compute exact forward/dgrad/wgrad on genuine EXL3 quantized weights
            arm_exl3 = BF16DirectBaseline(wq_gu, wq_dn)
            out = arm_exl3.step(X, dY, routing, run_opt=False)
            m_y = error_metrics(out["Y_out"], oracle_direct["Y_out"])
            m_dx = error_metrics(out["dX"], oracle_direct["dX"])
            m_dp = error_metrics(out["d_probs"], oracle_direct["d_probs"])
            m_dwg = error_metrics(out["dW_gu"], dW_gu_ref)
            m_dwd = error_metrics(out["dW_down"], dW_dn_ref)
            dist_direct[f"exl3_exact_{K_bpw:.1f}bpw"] = {
                "W_gu_snr_db": round(b_gu.quant_snr_db, 2),
                "W_dn_snr_db": round(b_dn.quant_snr_db, 2),
                "Y_snr_db": round(m_y["snr_db"], 2), "Y_rel_l2": round(m_y["rel_l2"], 4), "Y_cos": round(m_y["cos_sim"], 6),
                "dX_snr_db": round(m_dx["snr_db"], 2), "dX_rel_l2": round(m_dx["rel_l2"], 4), "dX_cos": round(m_dx["cos_sim"], 6),
                "dprob_cos": round(m_dp["cos_sim"], 6),
                "dW_gu_snr_db": round(m_dwg["snr_db"], 2), "dW_gu_cos": round(m_dwg["cos_sim"], 6),
                "dW_dn_snr_db": round(m_dwd["snr_db"], 2), "dW_dn_cos": round(m_dwd["cos_sim"], 6),
            }
            del b_gu, b_dn, wq_gu, wq_dn, arm_exl3

        # --- QLoRA Quality (matching LoRA r=16 adapters, comparing LoRA grads dA, dB vs BF16 LoRA oracle) ---
        bf16_qlora = BF16QLoRABaseline(W_gu, W_dn, r=16)
        oracle_qlora = moe_layer_fp32_oracle(
            X, W_gu, W_dn, dY,
            routing.sorted_token_idx, routing.sorted_probs, routing.offsets,
            lora_gu_A=bf16_qlora.lora.gu_A, lora_gu_B=bf16_qlora.lora.gu_B,
            lora_dn_A=bf16_qlora.lora.dn_A, lora_dn_B=bf16_qlora.lora.dn_B,
            lora_scaling=bf16_qlora.lora.scaling,
        )
        qlora_arms = [
            bf16_qlora,
            MXFP4FP8QLoRABaseline(W_gu, W_dn, r=16, fp8_cache=False),
            MXFP4W4A16Gnf4QLoRABaseline(W_gu, W_dn, r=16),
            NVFP4FP8QLoRABaseline(W_gu, W_dn, r=16, fp8_cache=False),
            NF4GroupedQLoRABaseline(W_gu, W_dn, r=16),
            EightBitQLoRABaseline(W_gu, W_dn, fmt="fp8", r=16),
            EightBitQLoRABaseline(W_gu, W_dn, fmt="int8", r=16),
            BNBQLoRABaseline(W_gu, W_dn, bits=4, r=16),
            BNBQLoRABaseline(W_gu, W_dn, bits=8, r=16),
        ]
        for K_bpw in [3.0, 3.5, 4.0]:
            b_gu = quantize_exl3_weights(W_gu, K_bpw=K_bpw, refit_scales=True, seed=42)
            b_dn = quantize_exl3_weights(W_dn, K_bpw=K_bpw, refit_scales=True, seed=43)
            qlora_arms.append(NaiveEXL3QLoRABaseline(b_gu, b_dn, r=16))

        dist_qlora = {}
        for arm in qlora_arms:
            out = arm.step(X, dY, routing, run_opt=False)
            m_y = error_metrics(out["Y_out"], oracle_qlora["Y_out"])
            m_dx = error_metrics(out["dX"], oracle_qlora["dX"])
            entry = {
                "Y_snr_db": round(m_y["snr_db"], 2), "Y_rel_l2": round(m_y["rel_l2"], 4), "Y_cos": round(m_y["cos_sim"], 6),
                "dX_snr_db": round(m_dx["snr_db"], 2), "dX_rel_l2": round(m_dx["rel_l2"], 4), "dX_cos": round(m_dx["cos_sim"], 6),
            }
            if "d_gu_A" in out:
                entry["d_guA_cos"] = round(error_metrics(out["d_gu_A"], oracle_qlora["d_gu_A"])["cos_sim"], 6)
                entry["d_dnB_cos"] = round(error_metrics(out["d_dn_B"], oracle_qlora["d_dn_B"])["cos_sim"], 6)
            dist_qlora[arm.name] = entry
        del qlora_arms
        torch.cuda.empty_cache()

        results[dist_name] = {"direct": dist_direct, "qlora": dist_qlora}
    return results


def run_speed_sweep() -> dict:
    """Benchmark all competitors (Direct Training + QLoRA) + Roofline across standard workloads."""
    # Core workload grid:
    # 1. Qwen3-30B-A3B across T in {512, 2048, 4096} x {uniform, zipf}
    # 2. Gemma-4-26B-A4B (T=2048, uniform & zipf — EXL3 uses padded I=768, competitors use native I=704 where supported or 768)
    # 3. Qwen3.5-35B-A3B / OLMoE-1B-7B (T=2048, uniform & zipf)
    # 4. DeepSeek-V3-like (T=2048, uniform)
    # 5. GPT-OSS-120B (T=2048, uniform — native 2880 vs EXL3 padded 2944)
    # 6. Mixtral-8x7B across T in {512, 2048, 4096} (uniform & zipf)
    bench_grid = [
        ("qwen3_30b_a3b", 512, "uniform"),
        ("qwen3_30b_a3b", 2048, "uniform"),
        ("qwen3_30b_a3b", 2048, "zipf"),
        ("qwen3_30b_a3b", 4096, "uniform"),
        ("olmoe_1b_7b", 2048, "zipf"),
        ("gemma4_26b_a4b", 2048, "uniform"),
        ("deepseek_v3_like", 2048, "uniform"),
        ("gpt_oss_120b", 2048, "uniform"),
        ("mixtral_8x7b", 512, "uniform"),
        ("mixtral_8x7b", 2048, "uniform"),
        ("mixtral_8x7b", 2048, "zipf"),
        ("mixtral_8x7b", 4096, "uniform"),
    ]

    speed_results = {}
    # Cache EXL3 quantized banks per workload so we don't re-quantize across T/routing
    exl3_cache = {}

    for wl_name, T, rmode in bench_grid:
        wl = WORKLOADS[wl_name]
        key = f"{wl_name}_T{T}_{rmode}"
        print(f"\n>>> Benchmarking {key} (E={wl.E}, k={wl.k}, H={wl.H}, I={wl.I}, mean_Me={wl.mean_me(T):.1f}) ...", flush=True)
        routing = make_routing(T, wl.E, wl.k, mode=rmode, zipf_s=0.9, seed=42)
        W_gu = make_realistic_weights(wl.E, wl.H, 2 * wl.I, heavy_tail=True, seed=101)
        W_dn = make_realistic_weights(wl.E, wl.I, wl.H, heavy_tail=True, seed=102)
        X = make_realistic_activations(T, wl.H, heavy_tail=True, seed=201)
        dY = make_realistic_grads(T, wl.H, heavy_tail=True, seed=301)

        entry = {
            "workload": wl_name, "E": wl.E, "k": wl.k, "H": wl.H, "I": wl.I,
            "H_exl3": wl.H_exl3, "I_exl3": wl.I_exl3, "T": T, "routing": rmode,
            "skew": routing.skew_stats(),
            "direct_ms": {},
            "qlora_ms": {},
            "roofline_ms": {},
        }

        # --- Theoretical Blackwell sm_120 Roofline ---
        entry["roofline_ms"] = {
            "bf16": blackwell_roofline_ms(wl, T, 16.0, 16.0, HW_SM120["bf16_tf"], HW_SM120["bf16_tf"], True, HW_SM120["bf16_tf"]),
            "mxfp4_fp8": blackwell_roofline_ms(wl, T, 4.25, 8.0, HW_SM120["fp4_tf"], HW_SM120["fp8_tf"], True, HW_SM120["fp8_tf"]),
            "nvfp4_fp8": blackwell_roofline_ms(wl, T, 4.50, 8.0, HW_SM120["fp4_tf"], HW_SM120["fp8_tf"], True, HW_SM120["fp8_tf"]),
            "fp8": blackwell_roofline_ms(wl, T, 8.0, 8.0, HW_SM120["fp8_tf"], HW_SM120["fp8_tf"], True, HW_SM120["fp8_tf"]),
            "int8": blackwell_roofline_ms(wl, T, 8.0, 8.0, HW_SM120["int8_tops"], HW_SM120["int8_tops"], True, HW_SM120["int8_tops"]),
            "nf4_bf16tc": blackwell_roofline_ms(wl, T, 4.50, 4.50, HW_SM120["bf16_tf"], HW_SM120["bf16_tf"], False),
            "exl3_3.0b_i8": blackwell_roofline_ms(wl, T, 3.0, 3.0, HW_SM120["int8_tops"], HW_SM120["int8_tops"], True, HW_SM120["int8_tops"], use_exl3_dims=True),
            "exl3_3.5b_i8": blackwell_roofline_ms(wl, T, 3.5, 3.5, HW_SM120["int8_tops"], HW_SM120["int8_tops"], True, HW_SM120["int8_tops"], use_exl3_dims=True),
            "exl3_4.0b_i8": blackwell_roofline_ms(wl, T, 4.0, 4.0, HW_SM120["int8_tops"], HW_SM120["int8_tops"], True, HW_SM120["int8_tops"], use_exl3_dims=True),
        }

        # --- Direct Training Baselines ---
        direct_builders = [
            ("bf16_direct", lambda: BF16DirectBaseline(W_gu, W_dn)),
            ("mxfp4_fp8_direct_master", lambda: MXFP4FP8DirectBaseline(W_gu, W_dn, mode="master_adamw")),
            ("mxfp4_fp8_direct_sr", lambda: MXFP4FP8DirectBaseline(W_gu, W_dn, mode="master_free_sr")),
            ("nvfp4_fp8_direct_master", lambda: NVFP4FP8DirectBaseline(W_gu, W_dn, mode="master_adamw")),
            ("nvfp4_fp8_direct_sr", lambda: NVFP4FP8DirectBaseline(W_gu, W_dn, mode="master_free_sr")),
            ("fp8_direct", lambda: EightBitDirectBaseline(W_gu, W_dn, fmt="fp8")),
            ("int8_direct", lambda: EightBitDirectBaseline(W_gu, W_dn, fmt="int8")),
        ]
        for label, build_fn in direct_builders:
            try:
                arm = build_fn()
                ms_full = bench_gpu_ms(lambda: arm.step(X, dY, routing, run_opt=True), warmup=2, iters=8)
                ms_noopt = bench_gpu_ms(lambda: arm.step(X, dY, routing, run_opt=False), warmup=2, iters=8)
                entry["direct_ms"][label] = {
                    "step_ms": round(ms_full, 3),
                    "fwd_bwd_wgrad_ms": round(ms_noopt, 3),
                    "opt_requant_ms": round(max(0.0, ms_full - ms_noopt), 3),
                    "weight_mb": round(arm.weight_vram_bytes() / 1e6, 1),
                    "state_mb": round(arm.total_state_vram_bytes() / 1e6, 1),
                }
                del arm
                torch.cuda.empty_cache()
            except Exception as e:
                entry["direct_ms"][label] = {"error": repr(e)}

        # --- QLoRA Baselines ---
        qlora_builders = [
            ("bf16_qlora", lambda: BF16QLoRABaseline(W_gu, W_dn, r=16)),
            ("mxfp4_fp8_qlora", lambda: MXFP4FP8QLoRABaseline(W_gu, W_dn, r=16, fp8_cache=False)),
            ("mxfp4_fp8_qlora_cached", lambda: MXFP4FP8QLoRABaseline(W_gu, W_dn, r=16, fp8_cache=True)),
            ("mxfp4_w4a16_gnf4", lambda: MXFP4W4A16Gnf4QLoRABaseline(W_gu, W_dn, r=16)),
            ("nvfp4_fp8_qlora", lambda: NVFP4FP8QLoRABaseline(W_gu, W_dn, r=16, fp8_cache=False)),
            ("nvfp4_fp8_qlora_cached", lambda: NVFP4FP8QLoRABaseline(W_gu, W_dn, r=16, fp8_cache=True)),
            ("nf4_grouped_qlora", lambda: NF4GroupedQLoRABaseline(W_gu, W_dn, r=16)),
            ("fp8_qlora", lambda: EightBitQLoRABaseline(W_gu, W_dn, fmt="fp8", r=16)),
            ("int8_qlora", lambda: EightBitQLoRABaseline(W_gu, W_dn, fmt="int8", r=16)),
        ]
        # Run bitsandbytes 4-bit & 8-bit on representative workloads (slow per-expert loop!)
        if key in ("qwen3_30b_a3b_T2048_uniform", "olmoe_1b_7b_T2048_uniform", "mixtral_8x7b_T2048_uniform"):
            qlora_builders.append(("bnb_4bit_qlora", lambda: BNBQLoRABaseline(W_gu, W_dn, bits=4, r=16)))
            qlora_builders.append(("bnb_8bit_qlora", lambda: BNBQLoRABaseline(W_gu, W_dn, bits=8, r=16)))

        for label, build_fn in qlora_builders:
            try:
                arm = build_fn()
                iters = 4 if label.startswith("bnb_") else 8
                ms_full = bench_gpu_ms(lambda: arm.step(X, dY, routing, run_opt=True), warmup=2, iters=iters)
                entry["qlora_ms"][label] = {
                    "step_ms": round(ms_full, 3),
                    "weight_mb": round(arm.weight_vram_bytes() / 1e6, 1),
                    "state_mb": round(arm.total_state_vram_bytes() / 1e6, 1),
                }
                del arm
                torch.cuda.empty_cache()
            except Exception as e:
                entry["qlora_ms"][label] = {"error": repr(e)}

        # --- Naive EXL3 QLoRA (3.0 bpw & 4.0 bpw) ---
        for K_bpw in (3.0, 4.0):
            ck = (wl_name, K_bpw)
            if ck not in exl3_cache:
                # Keep at most 1 cached workload to stay lean on VRAM
                if len(exl3_cache) >= 2:
                    exl3_cache.clear()
                    gc.collect()
                    torch.cuda.empty_cache()
                if wl.needs_pad:
                    Wg_pad = torch.nn.functional.pad(W_gu[:, :, :wl.I], (0, wl.I_exl3 - wl.I, 0, wl.H_exl3 - wl.H))
                    Wu_pad = torch.nn.functional.pad(W_gu[:, :, wl.I:], (0, wl.I_exl3 - wl.I, 0, wl.H_exl3 - wl.H))
                    W_gu_exl = torch.cat([Wg_pad, Wu_pad], dim=-1)
                    W_dn_exl = torch.nn.functional.pad(W_dn, (0, wl.H_exl3 - wl.H, 0, wl.I_exl3 - wl.I))
                else:
                    W_gu_exl, W_dn_exl = W_gu, W_dn
                b_gu = quantize_exl3_weights(W_gu_exl, K_bpw=K_bpw, refit_scales=False, seed=42)
                b_dn = quantize_exl3_weights(W_dn_exl, K_bpw=K_bpw, refit_scales=False, seed=43)
                exl3_cache[ck] = (b_gu, b_dn)
            b_gu, b_dn = exl3_cache[ck]
            arm = NaiveEXL3QLoRABaseline(b_gu, b_dn, r=16)
            ms_full = bench_gpu_ms(lambda: arm.step(X, dY, routing, run_opt=True), warmup=2, iters=8)
            entry["qlora_ms"][arm.name] = {
                "step_ms": round(ms_full, 3),
                "weight_mb": round(arm.weight_vram_bytes() / 1e6, 1),
                "state_mb": round(arm.total_state_vram_bytes() / 1e6, 1),
            }
            del arm

        # Print concise summary line
        d = entry["direct_ms"]
        q = entry["qlora_ms"]
        print(
            f"  DIRECT (ms): BF16={d.get('bf16_direct',{}).get('step_ms')} | "
            f"MXFP4+FP8(m)={d.get('mxfp4_fp8_direct_master',{}).get('step_ms')} | "
            f"MXFP4+FP8(sr)={d.get('mxfp4_fp8_direct_sr',{}).get('step_ms')} | "
            f"NVFP4+FP8(m)={d.get('nvfp4_fp8_direct_master',{}).get('step_ms')} | "
            f"FP8={d.get('fp8_direct',{}).get('step_ms')} | INT8={d.get('int8_direct',{}).get('step_ms')}",
            flush=True,
        )
        print(
            f"  QLORA  (ms): BF16={q.get('bf16_qlora',{}).get('step_ms')} | "
            f"MXFP4+FP8={q.get('mxfp4_fp8_qlora',{}).get('step_ms')} (cached={q.get('mxfp4_fp8_qlora_cached',{}).get('step_ms')}) | "
            f"NVFP4+FP8={q.get('nvfp4_fp8_qlora',{}).get('step_ms')} (cached={q.get('nvfp4_fp8_qlora_cached',{}).get('step_ms')}) | "
            f"NF4={q.get('nf4_grouped_qlora',{}).get('step_ms')} | "
            f"NaiveEXL3-3b={q.get('naive_exl3_qlora_3.0bpw',{}).get('step_ms')}",
            flush=True,
        )

        speed_results[key] = entry
        del W_gu, W_dn, X, dY
        gc.collect()
        torch.cuda.empty_cache()

    return speed_results


def main():
    t0 = time.time()
    print("=== 1. Measuring Pinned SysRAM <-> GPU PCIe Bandwidth ===", flush=True)
    pcie = measure_pcie_bandwidth()
    print(f"PCIe Pinned BW: H2D = {pcie['h2d_gbs']} GB/s, D2H = {pcie['d2h_gbs']} GB/s", flush=True)

    print("\n=== 2. Running 96 GB VRAM + 128 GB SysRAM Offload Budget ===", flush=True)
    pcie_avg = 0.5 * (pcie["h2d_gbs"] + pcie["d2h_gbs"])
    mem_table = memory_and_offload_table(vram_gb=96.0, sysram_gb=128.0, pcie_gbs=pcie_avg)
    for r in mem_table:
        print(f"  {r['name']:46s} | W={r['weight_B_per_param']:.3f}B | Tot={r['total_B_per_param']:6.2f}B | "
              f"120B={r['vram_120b_gb']:6.1f}GB | max96={r['max_moe_vram96_B']:5.1f}B | max224={r['max_moe_total224_B']:5.1f}B | "
              f"PCIe120B={r['pcie_120b_step_s']:5.1f}s")

    print("\n=== 3. Running Numerical Quality Sweep (Heavy-Tail Outliers & Gaussian) ===", flush=True)
    quality = run_quality_sweep()
    for dist_name, d_res in quality.items():
        print(f"\n--- Quality [{dist_name}] DIRECT ---")
        for k, v in d_res["direct"].items():
            print(f"  {k:28s} | Y={v['Y_snr_db']:5.2f}dB (rel={v['Y_rel_l2']:.4f}) | "
                  f"dX={v['dX_snr_db']:5.2f}dB (cos={v['dX_cos']:.5f}) | "
                  f"dW_gu={v['dW_gu_snr_db']:5.2f}dB (cos={v['dW_gu_cos']:.5f}) | "
                  f"dW_dn={v['dW_dn_snr_db']:5.2f}dB (cos={v['dW_dn_cos']:.5f})")
        print(f"--- Quality [{dist_name}] QLORA ---")
        for k, v in d_res["qlora"].items():
            print(f"  {k:28s} | Y={v['Y_snr_db']:5.2f}dB (rel={v['Y_rel_l2']:.4f}) | "
                  f"dX={v['dX_snr_db']:5.2f}dB (cos={v['dX_cos']:.5f}) | "
                  f"d_guA_cos={v.get('d_guA_cos','-')} | d_dnB_cos={v.get('d_dnB_cos','-')}")

    print("\n=== 4. Running Speed + Roofline Sweep across Standard Workloads ===", flush=True)
    speed = run_speed_sweep()

    out_path = Path(__file__).resolve().parent / "baseline_results.json"
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "hw_sm120": HW_SM120,
        "pcie_bw_gbs": pcie,
        "memory_offload_table": mem_table,
        "quality_sweep": quality,
        "speed_sweep": speed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full baseline sweep to {out_path} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
