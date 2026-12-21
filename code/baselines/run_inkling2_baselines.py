"""Locked Inkling-2-Small (587B, E=384, H=4608, I=2304, k=8 & k_eff=6) Competitor Baseline Benchmark.

Benchmarks FULL 1-layer production scale (12.23B routed expert params/layer, separate gate/up/down,
exact situ_softcap(4,25), sigmoid routing + bias + route_scale=8.0, 2.15 bpw mixed-tier) across:
  - BF16 (torch._grouped_mm QLoRA + Direct fwd+dgrad+wgrad; notes FP32 master+AdamW 159.5 GiB OOMs 102 GB)
  - MXFP4+FP8 (Triton tl.dot_scaled MXFP4 fwd + FP8 bwd: QLoRA uncached/cached + Direct Master-Free SR + Direct fwd+dgrad+wgrad)
  - NVFP4+FP8 (Triton tl.dot_scaled NVFP4 fwd + FP8 bwd: QLoRA uncached/cached + Direct Master-Free SR + Direct fwd+dgrad+wgrad)
  - Naive EXL3 QLoRA (2.15 bpw Target-A mixed-tier: Hot 84 [3,3,3] / Mid 110 [2,2,3] / Cold 190 [1.5,1.5,2])
  - Exact Blackwell sm_120 theoretical roofline & 218 GB capacity model.

Run under: `cd /content/exl3_train && flock /tmp/gpu_bench.lock python3 -m baselines.run_inkling2_baselines`
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path
import torch

from .competitors import HW_SM120, blackwell_roofline_ms, gather_bwd, weighted_scatter_fwd
from .exl3_fixtures import (
    error_metrics,
    make_realistic_activations,
    make_realistic_grads,
    make_realistic_weights,
)
from .inkling2_fixtures import (
    INKLING2_E,
    INKLING2_H,
    INKLING2_I,
    build_inkling2_mixed_tier_fixture,
    inkling2_218gb_capacity_model,
    inkling2_layer_fp32_oracle,
    make_sigmoid_routing,
    situ_softcap_bwd_fp32,
    situ_softcap_bwd_triton,
    situ_softcap_fwd_fp32,
    situ_softcap_fwd_triton,
)
from .triton_quant_ops import (
    build_gpu_tile_plan,
    dequant_mxfp4_to_fp8_transposed,
    dequant_nvfp4_to_fp8_transposed,
    grouped_bf16_gemm_triton,
    grouped_bf16_wgrad_triton,
    grouped_fp8_gemm,
    grouped_fp8_wgrad,
    grouped_mxfp4_gemm,
    grouped_nvfp4_gemm,
    quantize_fp8_rowwise_triton,
    quantize_mxfp4_triton,
    quantize_nvfp4_triton,
    sr_update_mxfp4_inplace,
    sr_update_nvfp4_inplace,
    weighted_scatter_bwd_triton,
)
from .workloads import WORKLOADS


def bench_gpu_ms(fn, warmup: int = 2, iters: int = 6) -> float:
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


def verify_situ_softcap_and_mixed_tier_oracle() -> dict:
    """Verify situ_softcap(4,25) autograd + Triton parity AND 2.15 bpw mixed-tier quality vs MXFP4/NVFP4."""
    # 1. Exact gradcheck on situ_softcap(4, 25)
    g = (torch.randn(32, 64, device="cuda", dtype=torch.float64) * 3.0).requires_grad_(True)
    u = (torch.randn(32, 64, device="cuda", dtype=torch.float64) * 10.0).requires_grad_(True)
    da = torch.randn(32, 64, device="cuda", dtype=torch.float64)
    y = (4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(u / 25.0))
    y.backward(da)
    dg_a, du_a = situ_softcap_bwd_fp32(da.float(), g.detach().float(), u.detach().float())
    dg_tr, du_tr = situ_softcap_bwd_triton(da.to(torch.bfloat16), g.detach().to(torch.bfloat16), u.detach().to(torch.bfloat16))
    y_tr = situ_softcap_fwd_triton(g.detach().to(torch.bfloat16), u.detach().to(torch.bfloat16))

    m_act_tr = error_metrics(y_tr, y)
    m_dg_a = error_metrics(dg_a, g.grad)
    m_du_a = error_metrics(du_a, u.grad)
    m_dg_tr = error_metrics(dg_tr, g.grad)
    m_du_tr = error_metrics(du_tr, u.grad)
    assert m_dg_a["rel_l2"] < 1e-6 and m_du_a["rel_l2"] < 1e-6, (m_dg_a, m_du_a)
    assert m_dg_tr["snr_db"] > 45.0 and m_du_tr["snr_db"] > 45.0

    # 2. Mixed-tier (2.15 bpw) Inkling-2 layer numerical quality vs MXFP4+FP8 & NVFP4+FP8 (scaled E=32, H=1024, I=512)
    E, H, I, T = 32, 1024, 512, 256
    routing = make_sigmoid_routing(T, E=E, k=6, mode="zipf", zipf_s=0.85, route_scale=8.0, seed=42)
    Wg = make_realistic_weights(E, H, I, heavy_tail=True, seed=101)
    Wu = make_realistic_weights(E, H, I, heavy_tail=True, seed=102)
    Wd = make_realistic_weights(E, I, H, heavy_tail=True, seed=103)
    X = make_realistic_activations(T, H, heavy_tail=True, outlier_scale=25.0, seed=201)
    dY = make_realistic_grads(T, H, heavy_tail=True, outlier_scale=20.0, seed=301)

    oracle = inkling2_layer_fp32_oracle(X, Wg, Wu, Wd, dY, routing)

    # Mixed-tier 2.15 bpw EXL3 fixture (exact 22%/28.6%/49.4% Hot/Mid/Cold)
    fix = build_inkling2_mixed_tier_fixture(E=E, H=H, I=I, W_gate=Wg, W_up=Wu, W_down=Wd, refit_scales=True, seed=42)
    sd_sample = fix.to_inkd_v2_state_dict(layer_idx=0, expert_subset=[0, fix.tier_slices["mid"][0], fix.tier_slices["cold"][0]])
    # Verify exact inkd_v2 key naming & trellis widths (48/32/24)
    assert sd_sample["model.llm.layers.0.mlp.experts.0.gate_proj.trellis"].shape[-1] == 48
    assert sd_sample[f"model.llm.layers.0.mlp.experts.{fix.tier_slices['mid'][0]}.gate_proj.trellis"].shape[-1] == 32
    assert sd_sample[f"model.llm.layers.0.mlp.experts.{fix.tier_slices['mid'][0]}.down_proj.trellis"].shape[-1] == 48
    assert sd_sample[f"model.llm.layers.0.mlp.experts.{fix.tier_slices['cold'][0]}.gate_proj.trellis"].shape[-1] == 24
    assert sd_sample[f"model.llm.layers.0.mlp.experts.{fix.tier_slices['cold'][0]}.down_proj.trellis"].shape[-1] == 32

    Wg_exl, Wu_exl, Wd_exl = fix.reconstruct_all(out_dtype=torch.float32, fast_cuda_had=False)
    out_exl = inkling2_layer_fp32_oracle(X, Wg_exl, Wu_exl, Wd_exl, dY, routing)

    # Compare against MXFP4+FP8 and NVFP4+FP8 on the exact same Inkling-2 layer!
    offs = routing.offsets
    tok = routing.sorted_token_idx.long()
    x_cat = X[tok]
    tp = (*build_gpu_tile_plan(offs, routing.T_cat, 64), 64)

    def run_fp4_fp8(kind: str):
        if kind == "mxfp4":
            gq, gs = quantize_mxfp4_triton(Wg.transpose(1, 2).contiguous())
            uq, us = quantize_mxfp4_triton(Wu.transpose(1, 2).contiguous())
            dq, ds = quantize_mxfp4_triton(Wd.transpose(1, 2).contiguous())
            xq, xs = quantize_mxfp4_triton(x_cat)
            g_o = grouped_mxfp4_gemm(xq, xs, gq, gs, offs, tile_plan=tp)
            u_o = grouped_mxfp4_gemm(xq, xs, uq, us, offs, tile_plan=tp)
            act = situ_softcap_fwd_triton(g_o, u_o)
            aq, as_ = quantize_mxfp4_triton(act)
            y_cat = grouped_mxfp4_gemm(aq, as_, dq, ds, offs, tile_plan=tp)
            d_f8, d_fs = dequant_mxfp4_to_fp8_transposed(dq, ds)
            g_f8, g_fs = dequant_mxfp4_to_fp8_transposed(gq, gs)
            u_f8, u_fs = dequant_mxfp4_to_fp8_transposed(uq, us)
        else:
            gq, gs, gts = quantize_nvfp4_triton(Wg.transpose(1, 2).contiguous(), per_expert=True)
            uq, us, uts = quantize_nvfp4_triton(Wu.transpose(1, 2).contiguous(), per_expert=True)
            dq, ds, dts = quantize_nvfp4_triton(Wd.transpose(1, 2).contiguous(), per_expert=True)
            xq, xs, xts = quantize_nvfp4_triton(x_cat, per_expert=False)
            g_o = grouped_nvfp4_gemm(xq, xs, xts, gq, gs, gts, offs, tile_plan=tp)
            u_o = grouped_nvfp4_gemm(xq, xs, xts, uq, us, uts, offs, tile_plan=tp)
            act = situ_softcap_fwd_triton(g_o, u_o)
            aq, as_, ats = quantize_nvfp4_triton(act, per_expert=False)
            y_cat = grouped_nvfp4_gemm(aq, as_, ats, dq, ds, dts, offs, tile_plan=tp)
            d_f8, d_fs = dequant_nvfp4_to_fp8_transposed(dq, ds, dts)
            g_f8, g_fs = dequant_nvfp4_to_fp8_transposed(gq, gs, gts)
            u_f8, u_fs = dequant_nvfp4_to_fp8_transposed(uq, us, uts)
        y_out = weighted_scatter_fwd(y_cat, routing.sorted_token_idx, routing.sorted_probs, routing.T)
        dy_cat, d_probs = weighted_scatter_bwd_triton(dY, y_cat, routing.sorted_token_idx, routing.sorted_probs)
        dyq, dys = quantize_fp8_rowwise_triton(dy_cat)
        d_act = grouped_fp8_gemm(dyq, dys, d_f8, d_fs, offs, tile_plan=tp)
        dg, du = situ_softcap_bwd_triton(d_act, g_o, u_o)
        dgq, dgs = quantize_fp8_rowwise_triton(dg)
        duq, dus = quantize_fp8_rowwise_triton(du)
        dx_cat = grouped_fp8_gemm(dgq, dgs, g_f8, g_fs, offs, tile_plan=tp) + grouped_fp8_gemm(duq, dus, u_f8, u_fs, offs, tile_plan=tp)
        dx = gather_bwd(dx_cat, routing.sorted_token_idx, routing.T)
        return {"Y_out": y_out, "dX": dx, "d_probs": d_probs}

    out_mx = run_fp4_fp8("mxfp4")
    out_nv = run_fp4_fp8("nvfp4")

    def pack_m(res):
        return {
            "Y_snr_db": round(error_metrics(res["Y_out"], oracle["Y_out"])["snr_db"], 2),
            "Y_cos": round(error_metrics(res["Y_out"], oracle["Y_out"])["cos_sim"], 6),
            "dX_snr_db": round(error_metrics(res["dX"], oracle["dX"])["snr_db"], 2),
            "dX_cos": round(error_metrics(res["dX"], oracle["dX"])["cos_sim"], 6),
            "dprob_cos": round(error_metrics(res["d_probs"], oracle["d_probs"])["cos_sim"], 6),
        }

    return {
        "situ_softcap_parity": {
            "fwd_triton_snr_db": round(m_act_tr["snr_db"], 2),
            "dg_analytic_rel_l2": m_dg_a["rel_l2"],
            "du_analytic_rel_l2": m_du_a["rel_l2"],
            "dg_triton_snr_db": round(m_dg_tr["snr_db"], 2),
            "du_triton_snr_db": round(m_du_tr["snr_db"], 2),
        },
        "mixed_tier_avg_bpw": round(fix.avg_bpw, 3),
        "inkd_v2_keys_verified": True,
        "quality_zipf_hot_aligned": {
            "exl3_mixed_2.15bpw_targetA": pack_m(out_exl),
            "mxfp4_fp8_4.25bpw": pack_m(out_mx),
            "nvfp4_fp8_4.50bpw": pack_m(out_nv),
        },
    }


class _SepLoRA:
    """Fast Triton grouped BF16 LoRA (r=16) for separate gate/up/down projections."""
    def __init__(self, E: int, H: int, I: int, r: int = 16, device: str = "cuda"):
        self.scaling = 2.0
        self.gA = torch.nn.Parameter(torch.randn(E, H, r, device=device, dtype=torch.bfloat16) * 0.01)
        self.gB = torch.nn.Parameter(torch.randn(E, r, I, device=device, dtype=torch.bfloat16) * 0.01)
        self.uA = torch.nn.Parameter(torch.randn(E, H, r, device=device, dtype=torch.bfloat16) * 0.01)
        self.uB = torch.nn.Parameter(torch.randn(E, r, I, device=device, dtype=torch.bfloat16) * 0.01)
        self.dA = torch.nn.Parameter(torch.randn(E, I, r, device=device, dtype=torch.bfloat16) * 0.01)
        self.dB = torch.nn.Parameter(torch.randn(E, r, H, device=device, dtype=torch.bfloat16) * 0.01)
        self.params = [self.gA, self.gB, self.uA, self.uB, self.dA, self.dB]
        self.opt = torch.optim.AdamW(self.params, lr=1e-4, fused=True)

    def fwd(self, x, A, B, offs, tp):
        h = grouped_bf16_gemm_triton(x, A, offs, 1.0, tile_plan=tp)
        return grouped_bf16_gemm_triton(h, B, offs, self.scaling, tile_plan=tp), h

    def bwd(self, x, h, dy, A, B, offs, tp):
        dB = grouped_bf16_wgrad_triton(h, dy, offs, self.scaling)
        dh = grouped_bf16_gemm_triton(dy, B.transpose(1, 2), offs, self.scaling, tile_plan=tp)
        dA = grouped_bf16_wgrad_triton(x, dh, offs, 1.0)
        dx = grouped_bf16_gemm_triton(dh, A.transpose(1, 2), offs, 1.0, tile_plan=tp)
        return dx, dA, dB


def bench_inkling2_production_layer() -> dict:
    """Benchmark FULL 1-layer Inkling-2-Small (E=384, H=4608, I=2304, 12.23B params) across k=8 & k_eff=6!"""
    E, H, I = INKLING2_E, INKLING2_H, INKLING2_I
    configs = [
        ("inkling2_k8_T512_zipf",  512, 8, "zipf"),
        ("inkling2_k8_T2048_zipf", 2048, 8, "zipf"),
        ("inkling2_k6_T2048_zipf", 2048, 6, "zipf"),
    ]
    routings = {name: make_sigmoid_routing(T, E=E, k=k, mode=m, zipf_s=0.85, route_scale=8.0, seed=42) for name, T, k, m in configs}
    Xs = {name: make_realistic_activations(T, H, heavy_tail=True, seed=201) for name, T, k, m in configs}
    dYs = {name: make_realistic_grads(T, H, heavy_tail=True, seed=301) for name, T, k, m in configs}

    results = {}
    for name, T, k, m in configs:
        wl = WORKLOADS["inkling2_small_587b" if k == 8 else "inkling2_small_587b_keff6"]
        results[name] = {
            "E": E, "H": H, "I": I, "k": k, "T": T, "routing": f"sigmoid_{m}",
            "skew": routings[name].skew_stats(),
            "roofline_ms": {
                "bf16": blackwell_roofline_ms(wl, T, 16.0, 16.0, HW_SM120["bf16_tf"], HW_SM120["bf16_tf"], True, HW_SM120["bf16_tf"]),
                "mxfp4_fp8": blackwell_roofline_ms(wl, T, 4.25, 8.0, HW_SM120["fp4_tf"], HW_SM120["fp8_tf"], True, HW_SM120["fp8_tf"]),
                "nvfp4_fp8": blackwell_roofline_ms(wl, T, 4.50, 8.0, HW_SM120["fp4_tf"], HW_SM120["fp8_tf"], True, HW_SM120["fp8_tf"]),
                "exl3_mixed_2.15b_i8": blackwell_roofline_ms(wl, T, 2.15, 2.15, HW_SM120["int8_tops"], HW_SM120["int8_tops"], True, HW_SM120["int8_tops"]),
            },
            "timings_ms": {},
        }

    # --- Arm 1: BF16 (torch._grouped_mm) QLoRA + Direct fwd+dgrad+wgrad ---
    print(">>> [Inkling-2 587B] Benchmarking BF16 (24.5 GB weights) ...", flush=True)
    Wg = torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(H))
    Wu = torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(H))
    Wd = torch.randn((E, I, H), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(I))
    lora = _SepLoRA(E, H, I, r=16)

    for name, T, k, _ in configs:
        r = routings[name]
        X, dY = Xs[name], dYs[name]
        offs = r.offsets
        tok = r.sorted_token_idx.long()
        bm = 64
        tp = (*build_gpu_tile_plan(offs, r.T_cat, bm), bm)

        def bf16_qlora_step():
            x_cat = X[tok]
            g = torch._grouped_mm(x_cat, Wg, offs=offs)
            dg_l, hg = lora.fwd(x_cat, lora.gA, lora.gB, offs, tp)
            g = g + dg_l
            u = torch._grouped_mm(x_cat, Wu, offs=offs)
            du_l, hu = lora.fwd(x_cat, lora.uA, lora.uB, offs, tp)
            u = u + du_l
            act = situ_softcap_fwd_triton(g, u)
            y_cat = torch._grouped_mm(act, Wd, offs=offs)
            dd_l, hd = lora.fwd(act, lora.dA, lora.dB, offs, tp)
            y_cat = y_cat + dd_l
            y_out = weighted_scatter_fwd(y_cat, r.sorted_token_idx, r.sorted_probs, T)
            dy_cat, d_probs = weighted_scatter_bwd_triton(dY, y_cat, r.sorted_token_idx, r.sorted_probs)
            d_act = torch._grouped_mm(dy_cat, Wd.transpose(1, 2), offs=offs)
            d_act_l, ddA, ddB = lora.bwd(act, hd, dy_cat, lora.dA, lora.dB, offs, tp)
            dg, du = situ_softcap_bwd_triton(d_act + d_act_l, g, u)
            dx_cat = torch._grouped_mm(dg, Wg.transpose(1, 2), offs=offs) + torch._grouped_mm(du, Wu.transpose(1, 2), offs=offs)
            dxg, dgA, dgB = lora.bwd(x_cat, hg, dg, lora.gA, lora.gB, offs, tp)
            dxu, duA, duB = lora.bwd(x_cat, hu, du, lora.uA, lora.uB, offs, tp)
            dx = gather_bwd(dx_cat + dxg + dxu, r.sorted_token_idx, T)
            for p, gr in zip(lora.params, (dgA, dgB, duA, duB, ddA, ddB)):
                p.grad = gr
            lora.opt.step()

        def bf16_direct_fwd_bwd_wgrad():
            x_cat = X[tok]
            g = torch._grouped_mm(x_cat, Wg, offs=offs)
            u = torch._grouped_mm(x_cat, Wu, offs=offs)
            act = situ_softcap_fwd_triton(g, u)
            y_cat = torch._grouped_mm(act, Wd, offs=offs)
            y_out = weighted_scatter_fwd(y_cat, r.sorted_token_idx, r.sorted_probs, T)
            dy_cat, d_probs = weighted_scatter_bwd_triton(dY, y_cat, r.sorted_token_idx, r.sorted_probs)
            d_act = torch._grouped_mm(dy_cat, Wd.transpose(1, 2), offs=offs)
            dw_d = torch._grouped_mm(act.t(), dy_cat, offs=offs)
            del dw_d
            dg, du = situ_softcap_bwd_triton(d_act, g, u)
            dx_cat = torch._grouped_mm(dg, Wg.transpose(1, 2), offs=offs) + torch._grouped_mm(du, Wu.transpose(1, 2), offs=offs)
            dw_g = torch._grouped_mm(x_cat.t(), dg, offs=offs)
            del dw_g
            dw_u = torch._grouped_mm(x_cat.t(), du, offs=offs)
            del dw_u
            dx = gather_bwd(dx_cat, r.sorted_token_idx, T)

        ms_ql = bench_gpu_ms(bf16_qlora_step)
        ms_dir = bench_gpu_ms(bf16_direct_fwd_bwd_wgrad)
        # FP32 AdamW over 12.23B params OOMs 102 GB (159.5 GiB/layer); HBM floor = 12.23B * 34B / 1460 GB/s = 284.8 ms
        results[name]["timings_ms"]["bf16_qlora"] = {"step_ms": round(ms_ql, 2), "weight_gb": 24.46}
        results[name]["timings_ms"]["bf16_direct_fwd_bwd_wgrad"] = {
            "fwd_bwd_wgrad_ms": round(ms_dir, 2),
            "fp32_adamw_oom_102gb": True,
            "fp32_adamw_hbm_floor_ms": 284.8,
            "est_total_if_fit_ms": round(ms_dir + 284.8, 2),
        }
        print(f"  {name}: BF16 QLoRA={ms_ql:.2f}ms | Direct fwd+bwd+wg={ms_dir:.2f}ms (+FP32 AdamW OOMs 102GB, floor 284.8ms)", flush=True)

    # --- Arm 2: MXFP4+FP8 (6.50 GB packed weights, fits live!) ---
    print(">>> [Inkling-2 587B] Benchmarking MXFP4+FP8 (6.50 GB weights) ...", flush=True)
    gq4, gs4 = quantize_mxfp4_triton(Wg.transpose(1, 2).contiguous())
    uq4, us4 = quantize_mxfp4_triton(Wu.transpose(1, 2).contiguous())
    dq4, ds4 = quantize_mxfp4_triton(Wd.transpose(1, 2).contiguous())
    # Free BF16 weights before creating FP8 cached copies to keep VRAM clean
    del Wg, Wu, Wd
    gc.collect()
    torch.cuda.empty_cache()

    g_f8c, g_fsc = dequant_mxfp4_to_fp8_transposed(gq4, gs4)
    u_f8c, u_fsc = dequant_mxfp4_to_fp8_transposed(uq4, us4)
    d_f8c, d_fsc = dequant_mxfp4_to_fp8_transposed(dq4, ds4)

    for name, T, k, _ in configs:
        r = routings[name]
        X, dY = Xs[name], dYs[name]
        offs = r.offsets
        tok = r.sorted_token_idx.long()
        bm = 64
        tp = (*build_gpu_tile_plan(offs, r.T_cat, bm), bm)

        def mxfp4_qlora(cached: bool):
            x_cat = X[tok]
            xq, xs = quantize_mxfp4_triton(x_cat)
            g = grouped_mxfp4_gemm(xq, xs, gq4, gs4, offs, tile_plan=tp)
            dg_l, hg = lora.fwd(x_cat, lora.gA, lora.gB, offs, tp)
            g = g + dg_l
            u = grouped_mxfp4_gemm(xq, xs, uq4, us4, offs, tile_plan=tp)
            du_l, hu = lora.fwd(x_cat, lora.uA, lora.uB, offs, tp)
            u = u + du_l
            act = situ_softcap_fwd_triton(g, u)
            aq, as_ = quantize_mxfp4_triton(act)
            y_cat = grouped_mxfp4_gemm(aq, as_, dq4, ds4, offs, tile_plan=tp)
            dd_l, hd = lora.fwd(act, lora.dA, lora.dB, offs, tp)
            y_cat = y_cat + dd_l
            y_out = weighted_scatter_fwd(y_cat, r.sorted_token_idx, r.sorted_probs, T)
            dy_cat, _ = weighted_scatter_bwd_triton(dY, y_cat, r.sorted_token_idx, r.sorted_probs)
            dyq, dys = quantize_fp8_rowwise_triton(dy_cat)
            df8, dfs = (d_f8c, d_fsc) if cached else dequant_mxfp4_to_fp8_transposed(dq4, ds4)
            d_act = grouped_fp8_gemm(dyq, dys, df8, dfs, offs, tile_plan=tp)
            if not cached: del df8, dfs
            d_act_l, ddA, ddB = lora.bwd(act, hd, dy_cat, lora.dA, lora.dB, offs, tp)
            dg, du = situ_softcap_bwd_triton(d_act + d_act_l, g, u)
            dgq, dgs = quantize_fp8_rowwise_triton(dg)
            duq, dus = quantize_fp8_rowwise_triton(du)
            gf8, gfs = (g_f8c, g_fsc) if cached else dequant_mxfp4_to_fp8_transposed(gq4, gs4)
            dx_cat = grouped_fp8_gemm(dgq, dgs, gf8, gfs, offs, tile_plan=tp)
            if not cached: del gf8, gfs
            uf8, ufs = (u_f8c, u_fsc) if cached else dequant_mxfp4_to_fp8_transposed(uq4, us4)
            dx_cat = dx_cat + grouped_fp8_gemm(duq, dus, uf8, ufs, offs, tile_plan=tp)
            if not cached: del uf8, ufs
            dxg, dgA, dgB = lora.bwd(x_cat, hg, dg, lora.gA, lora.gB, offs, tp)
            dxu, duA, duB = lora.bwd(x_cat, hu, du, lora.uA, lora.uB, offs, tp)
            dx = gather_bwd(dx_cat + dxg + dxu, r.sorted_token_idx, T)
            for p, gr in zip(lora.params, (dgA, dgB, duA, duB, ddA, ddB)):
                p.grad = gr
            lora.opt.step()

        def mxfp4_direct_sr(run_sr: bool, cached_fp8: bool):
            x_cat = X[tok]
            xq, xs = quantize_mxfp4_triton(x_cat)
            g = grouped_mxfp4_gemm(xq, xs, gq4, gs4, offs, tile_plan=tp)
            u = grouped_mxfp4_gemm(xq, xs, uq4, us4, offs, tile_plan=tp)
            act = situ_softcap_fwd_triton(g, u)
            aq, as_ = quantize_mxfp4_triton(act)
            y_cat = grouped_mxfp4_gemm(aq, as_, dq4, ds4, offs, tile_plan=tp)
            y_out = weighted_scatter_fwd(y_cat, r.sorted_token_idx, r.sorted_probs, T)
            dy_cat, _ = weighted_scatter_bwd_triton(dY, y_cat, r.sorted_token_idx, r.sorted_probs)
            dyq, dys = quantize_fp8_rowwise_triton(dy_cat)
            df8, dfs = (d_f8c, d_fsc) if cached_fp8 else dequant_mxfp4_to_fp8_transposed(dq4, ds4)
            d_act = grouped_fp8_gemm(dyq, dys, df8, dfs, offs, tile_plan=tp)
            if not cached_fp8: del df8, dfs
            dw_d = grouped_fp8_wgrad(act, dy_cat, offs, out_nk=True)
            if run_sr: sr_update_mxfp4_inplace(dq4, ds4, dw_d, 1e-4, 0.01, seed=11)
            del dw_d
            dg, du = situ_softcap_bwd_triton(d_act, g, u)
            dgq, dgs = quantize_fp8_rowwise_triton(dg)
            duq, dus = quantize_fp8_rowwise_triton(du)
            gf8, gfs = (g_f8c, g_fsc) if cached_fp8 else dequant_mxfp4_to_fp8_transposed(gq4, gs4)
            dx_cat = grouped_fp8_gemm(dgq, dgs, gf8, gfs, offs, tile_plan=tp)
            if not cached_fp8: del gf8, gfs
            dw_g = grouped_fp8_wgrad(x_cat, dg, offs, out_nk=True)
            if run_sr: sr_update_mxfp4_inplace(gq4, gs4, dw_g, 1e-4, 0.01, seed=13)
            del dw_g
            uf8, ufs = (u_f8c, u_fsc) if cached_fp8 else dequant_mxfp4_to_fp8_transposed(uq4, us4)
            dx_cat = dx_cat + grouped_fp8_gemm(duq, dus, uf8, ufs, offs, tile_plan=tp)
            if not cached_fp8: del uf8, ufs
            dw_u = grouped_fp8_wgrad(x_cat, du, offs, out_nk=True)
            if run_sr: sr_update_mxfp4_inplace(uq4, us4, dw_u, 1e-4, 0.01, seed=15)
            del dw_u
            dx = gather_bwd(dx_cat, r.sorted_token_idx, T)

        ms_q0 = bench_gpu_ms(lambda: mxfp4_qlora(False))
        ms_q1 = bench_gpu_ms(lambda: mxfp4_qlora(True))
        ms_sr = bench_gpu_ms(lambda: mxfp4_direct_sr(True, False))
        ms_dm = bench_gpu_ms(lambda: mxfp4_direct_sr(False, True))
        results[name]["timings_ms"]["mxfp4_fp8_qlora"] = {"step_ms": round(ms_q0, 2), "weight_gb": 6.50}
        results[name]["timings_ms"]["mxfp4_fp8_qlora_cached"] = {"step_ms": round(ms_q1, 2), "weight_gb": 18.73}
        results[name]["timings_ms"]["mxfp4_fp8_direct_sr"] = {"step_ms": round(ms_sr, 2), "weight_gb": 6.50, "full_587b_oom_218gb": True}
        results[name]["timings_ms"]["mxfp4_fp8_direct_master_fwd_bwd_wgrad"] = {"fwd_bwd_wgrad_ms": round(ms_dm, 2), "fp32_adamw_oom_102gb": True}
        print(f"  {name}: MXFP4+FP8 QLoRA={ms_q0:.2f}ms (cached={ms_q1:.2f}ms) | Direct SR={ms_sr:.2f}ms | Direct(m) fwd+bwd+wg={ms_dm:.2f}ms", flush=True)

    del gq4, gs4, uq4, us4, dq4, ds4, g_f8c, g_fsc, u_f8c, u_fsc, d_f8c, d_fsc
    gc.collect()
    torch.cuda.empty_cache()

    # --- Arm 3: NVFP4+FP8 (6.88 GB packed weights) ---
    print(">>> [Inkling-2 587B] Benchmarking NVFP4+FP8 (6.88 GB weights) ...", flush=True)
    tmp_g = torch.randn((E, I, H), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(H))
    gq4, gs4, gts = quantize_nvfp4_triton(tmp_g, per_expert=True)
    del tmp_g
    tmp_u = torch.randn((E, I, H), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(H))
    uq4, us4, uts = quantize_nvfp4_triton(tmp_u, per_expert=True)
    del tmp_u
    tmp_d = torch.randn((E, H, I), device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(I))
    dq4, ds4, dts = quantize_nvfp4_triton(tmp_d, per_expert=True)
    del tmp_d
    torch.cuda.empty_cache()

    g_f8c, g_fsc = dequant_nvfp4_to_fp8_transposed(gq4, gs4, gts)
    u_f8c, u_fsc = dequant_nvfp4_to_fp8_transposed(uq4, us4, uts)
    d_f8c, d_fsc = dequant_nvfp4_to_fp8_transposed(dq4, ds4, dts)

    for name, T, k, _ in configs:
        r = routings[name]
        X, dY = Xs[name], dYs[name]
        offs = r.offsets
        tok = r.sorted_token_idx.long()
        bm = 64
        tp = (*build_gpu_tile_plan(offs, r.T_cat, bm), bm)

        def nvfp4_qlora(cached: bool):
            x_cat = X[tok]
            xq, xs, xts = quantize_nvfp4_triton(x_cat, per_expert=False)
            g = grouped_nvfp4_gemm(xq, xs, xts, gq4, gs4, gts, offs, tile_plan=tp)
            dg_l, hg = lora.fwd(x_cat, lora.gA, lora.gB, offs, tp)
            g = g + dg_l
            u = grouped_nvfp4_gemm(xq, xs, xts, uq4, us4, uts, offs, tile_plan=tp)
            du_l, hu = lora.fwd(x_cat, lora.uA, lora.uB, offs, tp)
            u = u + du_l
            act = situ_softcap_fwd_triton(g, u)
            aq, as_, ats = quantize_nvfp4_triton(act, per_expert=False)
            y_cat = grouped_nvfp4_gemm(aq, as_, ats, dq4, ds4, dts, offs, tile_plan=tp)
            dd_l, hd = lora.fwd(act, lora.dA, lora.dB, offs, tp)
            y_cat = y_cat + dd_l
            y_out = weighted_scatter_fwd(y_cat, r.sorted_token_idx, r.sorted_probs, T)
            dy_cat, _ = weighted_scatter_bwd_triton(dY, y_cat, r.sorted_token_idx, r.sorted_probs)
            dyq, dys = quantize_fp8_rowwise_triton(dy_cat)
            df8, dfs = (d_f8c, d_fsc) if cached else dequant_nvfp4_to_fp8_transposed(dq4, ds4, dts)
            d_act = grouped_fp8_gemm(dyq, dys, df8, dfs, offs, tile_plan=tp)
            if not cached: del df8, dfs
            d_act_l, ddA, ddB = lora.bwd(act, hd, dy_cat, lora.dA, lora.dB, offs, tp)
            dg, du = situ_softcap_bwd_triton(d_act + d_act_l, g, u)
            dgq, dgs = quantize_fp8_rowwise_triton(dg)
            duq, dus = quantize_fp8_rowwise_triton(du)
            gf8, gfs = (g_f8c, g_fsc) if cached else dequant_nvfp4_to_fp8_transposed(gq4, gs4, gts)
            dx_cat = grouped_fp8_gemm(dgq, dgs, gf8, gfs, offs, tile_plan=tp)
            if not cached: del gf8, gfs
            uf8, ufs = (u_f8c, u_fsc) if cached else dequant_nvfp4_to_fp8_transposed(uq4, us4, uts)
            dx_cat = dx_cat + grouped_fp8_gemm(duq, dus, uf8, ufs, offs, tile_plan=tp)
            if not cached: del uf8, ufs
            dxg, dgA, dgB = lora.bwd(x_cat, hg, dg, lora.gA, lora.gB, offs, tp)
            dxu, duA, duB = lora.bwd(x_cat, hu, du, lora.uA, lora.uB, offs, tp)
            dx = gather_bwd(dx_cat + dxg + dxu, r.sorted_token_idx, T)
            for p, gr in zip(lora.params, (dgA, dgB, duA, duB, ddA, ddB)):
                p.grad = gr
            lora.opt.step()

        def nvfp4_direct_sr(run_sr: bool, cached_fp8: bool):
            x_cat = X[tok]
            xq, xs, xts = quantize_nvfp4_triton(x_cat, per_expert=False)
            g = grouped_nvfp4_gemm(xq, xs, xts, gq4, gs4, gts, offs, tile_plan=tp)
            u = grouped_nvfp4_gemm(xq, xs, xts, uq4, us4, uts, offs, tile_plan=tp)
            act = situ_softcap_fwd_triton(g, u)
            aq, as_, ats = quantize_nvfp4_triton(act, per_expert=False)
            y_cat = grouped_nvfp4_gemm(aq, as_, ats, dq4, ds4, dts, offs, tile_plan=tp)
            y_out = weighted_scatter_fwd(y_cat, r.sorted_token_idx, r.sorted_probs, T)
            dy_cat, _ = weighted_scatter_bwd_triton(dY, y_cat, r.sorted_token_idx, r.sorted_probs)
            dyq, dys = quantize_fp8_rowwise_triton(dy_cat)
            df8, dfs = (d_f8c, d_fsc) if cached_fp8 else dequant_nvfp4_to_fp8_transposed(dq4, ds4, dts)
            d_act = grouped_fp8_gemm(dyq, dys, df8, dfs, offs, tile_plan=tp)
            if not cached_fp8: del df8, dfs
            dw_d = grouped_fp8_wgrad(act, dy_cat, offs, out_nk=True)
            if run_sr: sr_update_nvfp4_inplace(dq4, ds4, dts, dw_d, 1e-4, 0.01, seed=11)
            del dw_d
            dg, du = situ_softcap_bwd_triton(d_act, g, u)
            dgq, dgs = quantize_fp8_rowwise_triton(dg)
            duq, dus = quantize_fp8_rowwise_triton(du)
            gf8, gfs = (g_f8c, g_fsc) if cached_fp8 else dequant_nvfp4_to_fp8_transposed(gq4, gs4, gts)
            dx_cat = grouped_fp8_gemm(dgq, dgs, gf8, gfs, offs, tile_plan=tp)
            if not cached_fp8: del gf8, gfs
            dw_g = grouped_fp8_wgrad(x_cat, dg, offs, out_nk=True)
            if run_sr: sr_update_nvfp4_inplace(gq4, gs4, gts, dw_g, 1e-4, 0.01, seed=13)
            del dw_g
            uf8, ufs = (u_f8c, u_fsc) if cached_fp8 else dequant_nvfp4_to_fp8_transposed(uq4, us4, uts)
            dx_cat = dx_cat + grouped_fp8_gemm(duq, dus, uf8, ufs, offs, tile_plan=tp)
            if not cached_fp8: del uf8, ufs
            dw_u = grouped_fp8_wgrad(x_cat, du, offs, out_nk=True)
            if run_sr: sr_update_nvfp4_inplace(uq4, us4, uts, dw_u, 1e-4, 0.01, seed=15)
            del dw_u
            dx = gather_bwd(dx_cat, r.sorted_token_idx, T)

        ms_q0 = bench_gpu_ms(lambda: nvfp4_qlora(False))
        ms_q1 = bench_gpu_ms(lambda: nvfp4_qlora(True))
        ms_sr = bench_gpu_ms(lambda: nvfp4_direct_sr(True, False))
        ms_dm = bench_gpu_ms(lambda: nvfp4_direct_sr(False, True))
        results[name]["timings_ms"]["nvfp4_fp8_qlora"] = {"step_ms": round(ms_q0, 2), "weight_gb": 6.88}
        results[name]["timings_ms"]["nvfp4_fp8_qlora_cached"] = {"step_ms": round(ms_q1, 2), "weight_gb": 19.11}
        results[name]["timings_ms"]["nvfp4_fp8_direct_sr"] = {"step_ms": round(ms_sr, 2), "weight_gb": 6.88, "full_587b_oom_218gb": True}
        results[name]["timings_ms"]["nvfp4_fp8_direct_master_fwd_bwd_wgrad"] = {"fwd_bwd_wgrad_ms": round(ms_dm, 2), "fp32_adamw_oom_102gb": True}
        print(f"  {name}: NVFP4+FP8 QLoRA={ms_q0:.2f}ms (cached={ms_q1:.2f}ms) | Direct SR={ms_sr:.2f}ms | Direct(m) fwd+bwd+wg={ms_dm:.2f}ms", flush=True)

    del gq4, gs4, gts, uq4, us4, uts, dq4, ds4, dts, g_f8c, g_fsc, u_f8c, u_fsc, d_f8c, d_fsc
    gc.collect()
    torch.cuda.empty_cache()

    # --- Arm 4: Naive EXL3 QLoRA (Target-A 2.15 bpw Mixed-Tier: 3.08 GiB trellises!) ---
    # Fast tile synthesis for 384x4608x2304 speed benchmark: quantize 4 experts per tier & repeat (exact bit patterns/layout/sizes!)
    print(">>> [Inkling-2 587B] Building 2.15 bpw mixed-tier EXL3 layer (3.08 GiB trellises) for Naive EXL3 QLoRA ...", flush=True)
    small_fix = build_inkling2_mixed_tier_fixture(E=16, H=H, I=I, heavy_tail=False, refit_scales=False, seed=42)
    # Tile out to exact (84, 110, 190) = 384 experts so memory footprint & CUDA kernel grid match 100% of production!
    tier_counts = {"hot": 84, "mid": 110, "cold": 190}
    g_banks, u_banks, d_banks = {}, {}, {}
    for t, cnt in tier_counts.items():
        def expand_bank(b):
            rep = (cnt + b.E - 1) // b.E
            return type(b)(
                trellis=b.trellis.repeat(rep, 1, 1, 1)[:cnt].contiguous(),
                suh=b.suh.repeat(rep, 1)[:cnt].contiguous(),
                svh=b.svh.repeat(rep, 1)[:cnt].contiguous(),
                K_bpw=b.K_bpw, in_features=b.in_features, out_features=b.out_features,
                orig_in_features=b.orig_in_features, orig_out_features=b.orig_out_features,
            )
        g_banks[t] = expand_bank(small_fix.gate_banks[t])
        u_banks[t] = expand_bank(small_fix.up_banks[t])
        d_banks[t] = expand_bank(small_fix.down_banks[t])
    del small_fix
    torch.cuda.empty_cache()

    def reconstruct_proj(banks):
        return torch.cat([banks[t].reconstruct(out_dtype=torch.bfloat16, fast_cuda_had=True) for t in ("hot", "mid", "cold")], dim=0)

    exl3_layer_gb = sum(
        g_banks[t].nbytes + u_banks[t].nbytes + d_banks[t].nbytes for t in ("hot", "mid", "cold")
    ) / 1e9

    for name, T, k, _ in configs:
        r = routings[name]
        X, dY = Xs[name], dYs[name]
        offs = r.offsets
        tok = r.sorted_token_idx.long()
        bm = 64
        tp = (*build_gpu_tile_plan(offs, r.T_cat, bm), bm)

        def naive_exl3_step():
            x_cat = X[tok]
            wg = reconstruct_proj(g_banks)
            g = torch._grouped_mm(x_cat, wg, offs=offs)
            del wg
            dg_l, hg = lora.fwd(x_cat, lora.gA, lora.gB, offs, tp)
            g = g + dg_l
            wu = reconstruct_proj(u_banks)
            u = torch._grouped_mm(x_cat, wu, offs=offs)
            del wu
            du_l, hu = lora.fwd(x_cat, lora.uA, lora.uB, offs, tp)
            u = u + du_l
            act = situ_softcap_fwd_triton(g, u)
            wd = reconstruct_proj(d_banks)
            y_cat = torch._grouped_mm(act, wd, offs=offs)
            del wd
            dd_l, hd = lora.fwd(act, lora.dA, lora.dB, offs, tp)
            y_cat = y_cat + dd_l
            y_out = weighted_scatter_fwd(y_cat, r.sorted_token_idx, r.sorted_probs, T)

            dy_cat, _ = weighted_scatter_bwd_triton(dY, y_cat, r.sorted_token_idx, r.sorted_probs)
            wd = reconstruct_proj(d_banks)
            d_act = torch._grouped_mm(dy_cat, wd.transpose(1, 2), offs=offs)
            del wd
            d_act_l, ddA, ddB = lora.bwd(act, hd, dy_cat, lora.dA, lora.dB, offs, tp)
            dg, du = situ_softcap_bwd_triton(d_act + d_act_l, g, u)
            wg = reconstruct_proj(g_banks)
            dx_cat = torch._grouped_mm(dg, wg.transpose(1, 2), offs=offs)
            del wg
            wu = reconstruct_proj(u_banks)
            dx_cat = dx_cat + torch._grouped_mm(du, wu.transpose(1, 2), offs=offs)
            del wu
            dxg, dgA, dgB = lora.bwd(x_cat, hg, dg, lora.gA, lora.gB, offs, tp)
            dxu, duA, duB = lora.bwd(x_cat, hu, du, lora.uA, lora.uB, offs, tp)
            dx = gather_bwd(dx_cat + dxg + dxu, r.sorted_token_idx, T)
            for p, gr in zip(lora.params, (dgA, dgB, duA, duB, ddA, ddB)):
                p.grad = gr
            lora.opt.step()

        ms_exl = bench_gpu_ms(naive_exl3_step)
        results[name]["timings_ms"]["naive_exl3_2.15b_qlora"] = {"step_ms": round(ms_exl, 2), "weight_gb": round(exl3_layer_gb, 2)}
        print(f"  {name}: Naive EXL3 2.15b QLoRA={ms_exl:.2f}ms (weight={exl3_layer_gb:.2f} GB)", flush=True)

    return results


def main():
    t0 = time.time()
    print("=== 1. Inkling-2-Small (587B) 218 GB Capacity Model ===", flush=True)
    cap = inkling2_218gb_capacity_model(vram_gb=96.0, sysram_gb=122.0, dense_acts_os_gib=28.0, pcie_gbs=56.65)
    print(f"Routed params: {cap['n_params_routed_B']}B | EXL3 2.15b trellises={cap['exl3_trellis_gib']} GiB + scales={cap['exl3_scales_gib']} GiB | Headroom={cap['headroom_gib']} GiB | PCIe stream 147GiB={cap['pcie_stream_147gib_s']}s")
    for row in cap["rows"]:
        tag = "FITS" if row["fits_218gb"] else "OOM "
        print(f"  [{tag}] {row['method']:64s} | W={row['weights_gib']:6.1f} | Opt={row['opt_state_gib']:6.1f} | Tot={row['total_with_dense_gib']:7.1f} GiB | 1L={row['single_layer_gib']:5.1f} GiB")

    print("\n=== 2. Verifying situ_softcap(4,25) & Mixed-Tier 2.15 bpw EXL3 Oracle ===", flush=True)
    qual = verify_situ_softcap_and_mixed_tier_oracle()
    print("  situ_softcap parity:", qual["situ_softcap_parity"])
    print("  mixed_tier avg_bpw:", qual["mixed_tier_avg_bpw"], "inkd_v2_keys_verified:", qual["inkd_v2_keys_verified"])
    for k, v in qual["quality_zipf_hot_aligned"].items():
        print(f"  {k:28s}: Y={v['Y_snr_db']:5.2f}dB (cos={v['Y_cos']:.5f}) | dX={v['dX_snr_db']:5.2f}dB (cos={v['dX_cos']:.5f}) | dprob_cos={v['dprob_cos']:.5f}")

    print("\n=== 3. Benchmarking Full 1-Layer Inkling-2-Small (E=384, H=4608, I=2304, 12.23B/layer) ===", flush=True)
    speed = bench_inkling2_production_layer()

    out_path = Path(__file__).resolve().parent / "inkling2_baselines.json"
    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "capacity_218gb": cap,
        "verification_and_quality": qual,
        "speed_benchmarks": speed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Inkling-2-Small baseline suite to {out_path} in {payload['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
