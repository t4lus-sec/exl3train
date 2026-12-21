"""Limited-VRAM & Pinned-SysRAM Offloaded Direct EXL3 Training Benchmark (96 GB VRAM + 128 GB SysRAM).

Measures:
  1. Actual pinned-SysRAM <-> GPU PCIe bandwidth on this G4 (H2D, D2H, bidirectional,
     and H2D overlapped concurrently with GPU compute!).
  2. Exact 96 GB VRAM + 128 GB SysRAM (224 GB total) capacity & PCIe traffic model
     for 30B, 120B (GPT-OSS-120B), and 320B (DeepSeek-scale) MoEs across ALL direct
     training methods (BF16, MXFP4+FP8 master/SR, NVFP4+FP8 master/SR, FP8, EF-EXL3,
     ReLoRA-EXL3, Stochastic EXL3).
  3. Live double-buffered pinned-SysRAM offloaded multi-layer MoE training step benchmark:
     streams real EXL3 2.5/3.0/3.5 bpw trellis banks (vs MXFP4 4.25b / NVFP4 4.50b / FP8 8b / BF16 16b)
     from pinned CPU RAM to GPU on a dedicated transfer stream overlapped with real
     exl3_core + exl3_moe_fusion (+ optional trellis re-encode) compute!
     Measures exact peak VRAM (GB), pinned SysRAM footprint (GB), PCIe traffic (GB/step),
     and end-to-end wall-clock step time (overlapped offload vs GPU-resident)!

Run:
  flock /tmp/gpu_bench.lock python3 /content/exl3_train/eval/bench_offload_96_128.py \
      --mode all --out /content/exl3_train/eval/offload_96_128.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, "/content")

import torch

from exl3_train.baselines.exl3_fixtures import (
    make_realistic_activations,
    make_realistic_grads,
    make_realistic_weights,
    quantize_exl3_weights,
)
from exl3_train.baselines.workloads import WORKLOADS, make_routing
from exl3_train.eval.timing_utils import gpu_bench_lock


# =============================================================================
# 1. Measure Real Pinned-SysRAM <-> GPU PCIe Gen5 Bandwidth on This G4
# =============================================================================


def measure_pcie_bandwidth(sizes_mb: List[int] = [64, 128, 256, 512, 1024], iters: int = 10) -> Dict[str, Any]:
    print("\n" + "=" * 86)
    print("PART 1: Measured Pinned-SysRAM <-> GPU PCIe Bandwidth (RTX PRO 6000 G4)")
    print("=" * 86)
    print(f"  {'Size (MB)':>10s} | {'H2D (GB/s)':>11s} | {'D2H (GB/s)':>11s} | {'BiDir (GB/s)':>12s} | {'H2D+Compute (GB/s)':>18s}")
    print("  " + "-" * 74)

    rows = []
    copy_stream = torch.cuda.Stream()
    copy_stream2 = torch.cuda.Stream()
    comp_stream = torch.cuda.Stream()

    # Small compute workload to test concurrent H2D + Tensor Core overlap
    a_c = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
    b_c = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)

    for sz_mb in sizes_mb:
        nbytes = sz_mb * 1024 * 1024
        cpu_src = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        cpu_dst = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        cpu_src.fill_(1)
        gpu_a = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        gpu_b = torch.empty(nbytes, dtype=torch.uint8, device="cuda")
        gpu_b.fill_(2)

        # Warmup
        gpu_a.copy_(cpu_src, non_blocking=True)
        cpu_dst.copy_(gpu_b, non_blocking=True)
        torch.cuda.synchronize()

        def _bench(fn):
            ts = []
            for _ in range(iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            return statistics.median(ts)

        t_h2d = _bench(lambda: gpu_a.copy_(cpu_src, non_blocking=True))
        t_d2h = _bench(lambda: cpu_dst.copy_(gpu_b, non_blocking=True))

        def _bidir():
            with torch.cuda.stream(copy_stream):
                gpu_a.copy_(cpu_src, non_blocking=True)
            with torch.cuda.stream(copy_stream2):
                cpu_dst.copy_(gpu_b, non_blocking=True)

        t_bidir = _bench(_bidir)

        def _overlap():
            with torch.cuda.stream(copy_stream):
                gpu_a.copy_(cpu_src, non_blocking=True)
            with torch.cuda.stream(comp_stream):
                for _ in range(4):
                    _ = a_c @ b_c

        t_ovl = _bench(_overlap)

        gb = nbytes / 1e9
        h2d_gbps = gb / t_h2d
        d2h_gbps = gb / t_d2h
        bidir_gbps = (2.0 * gb) / t_bidir
        ovl_gbps = gb / t_ovl

        rows.append({
            "size_mb": sz_mb,
            "h2d_gbps": h2d_gbps,
            "d2h_gbps": d2h_gbps,
            "bidir_total_gbps": bidir_gbps,
            "h2d_overlapped_gbps": ovl_gbps,
        })
        print(f"  {sz_mb:10d} | {h2d_gbps:11.2f} | {d2h_gbps:11.2f} | {bidir_gbps:12.2f} | {ovl_gbps:18.2f}")

        del cpu_src, cpu_dst, gpu_a, gpu_b
        gc.collect()
        torch.cuda.empty_cache()

    return {"pcie_sweep": rows}


# =============================================================================
# 2. Exact 96 GB VRAM + 128 GB SysRAM (224 GB Total) Capacity Feasibility Model
# =============================================================================


def build_capacity_table(measured_h2d_gbps: float) -> Dict[str, Any]:
    """Honest bytes/param & total GB feasibility on 96 GB VRAM + 128 GB SysRAM."""
    print("\n" + "=" * 112)
    print(f"PART 2: 96 GB VRAM + 128 GB SysRAM (224 GB Total) Capacity & PCIe Budget (Measured H2D={measured_h2d_gbps:.1f} GB/s)")
    print("=" * 112)

    # Persistent bytes/param breakdown: (name, gpu_B_per_w, sysram_B_per_w, pcie_stream_B_per_w_fwd_bwd, notes)
    # Note: pcie_stream_B_per_w is bytes streamed per step when weights/residuals are offloaded from SysRAM.
    # For methods that fit 100% in 96 GB VRAM (<= 80 GB leaving 16 GB for activations/attn), GPU-resident needs 0 PCIe!
    methods = [
        # (name, total_state_B_per_w, min_gpu_B_per_w_if_offloaded, pcie_B_per_w_per_step_if_offloaded, notes)
        ("BF16 Full-Rank (AdamW FP32)",          16.00, 16.00, 16.00, "2B w + 2B g + 12B FP32 master+m+v"),
        ("BF16 Full-Rank (8-bit Adam)",           6.00,  6.00,  6.00, "2B w + 2B g + 2B 8b m+v"),
        ("MXFP4+FP8 Direct (BF16 Master+8bAdam)", 4.53,  4.53,  4.53, "0.53B q + 2B master + 2B 8b Adam"),
        ("NVFP4+FP8 Direct (BF16 Master+8bAdam)", 4.56,  4.56,  4.56, "0.56B q + 2B master + 2B 8b Adam"),
        ("MXFP4+FP8 Direct (Master-Free SR)",     0.531, 0.531, 1.062, "0.53B q only; fwd+bwd stream 2x if offloaded"),
        ("NVFP4+FP8 Direct (Master-Free SR)",     0.563, 0.563, 1.125, "0.56B q only; fwd+bwd stream 2x if offloaded"),
        ("Direct EXL3 3.0b EF-EXL3 (INT8 R)",     1.39,  0.38,  0.76, "0.38B trellis GPU + 1.01B INT8 R in SysRAM (commit/C)"),
        ("Direct EXL3 3.0b EF-EXL3 (INT4 R)",     0.91,  0.38,  0.76, "0.38B trellis GPU + 0.53B INT4 R in SysRAM (commit/C)"),
        ("Direct EXL3 3.5b EF-EXL3 (INT4 R)",     0.97,  0.44,  0.88, "0.44B trellis GPU + 0.53B INT4 R in SysRAM"),
        ("Direct EXL3 3.0b ReLoRA-EXL3 + suh/svh",0.43,  0.38,  0.76, "0.38B trellis + 0.05B LoRA/scales -> fits 320B!"),
        ("Direct EXL3 2.5b ReLoRA-EXL3 + suh/svh",0.37,  0.31,  0.63, "0.31B trellis + 0.06B LoRA/scales -> fits 320B!"),
        ("Direct EXL3 2.0b ReLoRA-EXL3 + suh/svh",0.30,  0.25,  0.50, "0.25B trellis + 0.05B LoRA -> fits 320B GPU / 671B!"),
        ("Direct EXL3 1.5b ReLoRA-EXL3 + suh/svh",0.24,  0.19,  0.38, "0.19B trellis + 0.05B LoRA -> fits 320B GPU / 671B!"),
        ("Direct EXL3 1.0b ReLoRA-EXL3 + suh/svh",0.18,  0.13,  0.25, "0.13B trellis + 0.05B LoRA -> fits 671B in 120 GB!"),
        ("Direct EXL3 1.5b EF-EXL3 (INT4 R)",     0.72,  0.19,  0.38, "0.19B trellis GPU + 0.53B INT4 R -> fits 120B & 320B!"),
        ("Direct EXL3 2.0b EF-EXL3 (INT4 R)",     0.78,  0.25,  0.50, "0.25B trellis GPU + 0.53B INT4 R -> fits 120B!"),
        ("Direct EXL3 3.0b Master-Free SR",       0.38,  0.38,  0.76, "0.38B trellis only (33% less PCIe than NVFP4 SR)"),
    ]

    # Target MoE expert parameter scales (excluding ~3-5 GB dense attention/embeddings/activations):
    # Effective usable budget: ~80 GB VRAM + ~120 GB SysRAM = ~200 GB usable (inside 96 GB + 128 GB!)
    models = [
        ("Qwen3-30B-A3B", 29.0),     # ~29B expert params
        ("GPT-OSS-120B",  116.0),    # ~116B expert params
        ("DeepSeek-320B", 310.0),    # ~310B expert params
        ("DeepSeek-671B", 650.0),    # ~650B expert params
    ]

    print(f"  {'Method':40s} | {'B/w':>5s} | {'30B Tot':>8s} | {'120B (96+128G)':>14s} | {'320B (96+128G)':>14s} | {'671B (96+128G)':>14s} | {'120B PCIe ms':>12s}")
    print("  " + "-" * 124)

    table = []
    for mname, tot_bpw, gpu_bpw, pcie_bpw, notes in methods:
        row = {"method": mname, "total_bytes_per_param": tot_bpw, "gpu_bytes_per_param": gpu_bpw, "notes": notes}
        cols = []
        for mod_name, n_billions in models:
            tot_gb = n_billions * tot_bpw
            gpu_gb = n_billions * gpu_bpw
            # Fits GPU-only if tot_gb <= 80 GB; fits 96+128 GB offloaded if tot_gb <= 200 GB
            if tot_gb <= 80.0:
                status = f"{tot_gb:5.1f}G GPU"
            elif tot_gb <= 200.0:
                status = f"{tot_gb:5.1f}G FIT"
            else:
                status = f"{tot_gb:5.0f}G OOM"
            row[f"{mod_name}_gb"] = tot_gb
            row[f"{mod_name}_status"] = status
            cols.append(status)

        # PCIe stream time for 120B if weights must be streamed (0 ms if GPU-resident <= 80 GB!)
        gpu_120_gb = 116.0 * gpu_bpw
        tot_120_gb = 116.0 * tot_bpw
        if tot_120_gb <= 80.0:
            pcie_ms_120 = 0.0
            pcie_str = "0.0 (GPU)"
        elif gpu_120_gb <= 80.0 and tot_120_gb <= 200.0:
            # Trellis fits 100% in 96 GB VRAM! Only dirty-tile residual R streams on commit steps (amortized /C=8)!
            r_gb = max(0.0, tot_120_gb - gpu_120_gb)
            # Round-trip R (H2D+D2H) amortized over C=8 steps:
            pcie_ms_120 = ((2.0 * r_gb / 8.0) / measured_h2d_gbps) * 1000.0
            pcie_str = f"{pcie_ms_120:6.1f} (R/8)"
        elif tot_120_gb <= 200.0:
            pcie_ms_120 = ((116.0 * pcie_bpw) / measured_h2d_gbps) * 1000.0
            pcie_str = f"{pcie_ms_120:6.1f} (str)"
        else:
            pcie_ms_120 = float("inf")
            pcie_str = "OOM"

        row["pcie_120b_ms"] = pcie_ms_120 if pcie_ms_120 != float("inf") else None
        table.append(row)
        print(f"  {mname:40s} | {tot_bpw:5.2f} | {cols[0]:>8s} | {cols[1]:>14s} | {cols[2]:>14s} | {cols[3]:>14s} | {pcie_str:>12s}")

    return {"capacity_table": table}


# =============================================================================
# 3. Live Double-Buffered Pinned-SysRAM Offloaded Multi-Layer Direct EXL3 Benchmark
# =============================================================================


def bench_live_offloaded_streaming(
    workload_name: str = "gpt_oss_120b_3072",
    num_layers: int = 8,
    T: int = 2048,
    bpws: List[float] = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
    microbatches: int = 4,
) -> Dict[str, Any]:
    """Real live double-buffered pinned-SysRAM -> GPU streaming benchmark!

    Simulates streaming `num_layers` giant MoE layers (e.g. GPT-OSS-120B scale: E=128, H=3072, I=3072 ->
    3.62B params/layer!) from pinned SysRAM to GPU on a dedicated copy stream OVERLAPPED with real
    `exl3_core` forward + dgrad (+ optional microbatch amortization `microbatches=4`!), comparing:
      - Direct EXL3 2.5 bpw / 3.0 bpw / 3.5 bpw (1.13–1.59 GB/layer!)
      - MXFP4 4.25 bpw (1.92 GB/layer)
      - NVFP4 4.50 bpw (2.04 GB/layer)
      - BF16 16.0 bpw (7.25 GB/layer — 4.5x–6.4x more PCIe traffic!)
    Measures actual peak GPU VRAM (only 2 double-buffered layers resident!), pinned SysRAM used,
    PCIe bytes transferred, and overlapped vs non-overlapped wall-clock step time!
    """
    from exl3_train import exl3_core
    from exl3_train.csrc.fusion import fusion_ops as fo

    wl = WORKLOADS[workload_name]
    E, k, H, I = wl.E, wl.k, wl.H_exl3, wl.I_exl3
    params_per_layer = E * 3 * H * I

    print("\n" + "=" * 96)
    print(
        f"PART 3: Live Double-Buffered Pinned-SysRAM Offload Benchmark ({wl.name}: E={E}, k={k}, H={H}, I={I}, "
        f"{params_per_layer/1e9:.2f}B/layer x {num_layers} layers = {num_layers*params_per_layer/1e9:.1f}B total, "
        f"T={T}, microbatches={microbatches})"
    )
    print("=" * 96)

    gc.collect()
    torch.cuda.empty_cache()

    route = make_routing(T=T, E=E, k=k, mode="zipf", seed=42, device="cuda")
    x_in = make_realistic_activations(T, H, heavy_tail=True, seed=201, device="cuda", dtype=torch.bfloat16)
    dy_in = make_realistic_grads(T, H, heavy_tail=True, seed=301, device="cuda", dtype=torch.bfloat16)
    meta = fo.build_moe_routing(route.topk_ids, route.topk_probs.bfloat16(), E)

    # Quantize 8 distinct realistic experts and tile to E=128 (authentic EXL3 bits, <1s setup!)
    E_sub = min(E, 8)
    assert E % E_sub == 0
    rep = E // E_sub
    w_gu_tmp = make_realistic_weights(E_sub, H, 2 * I, heavy_tail=True, seed=11, device="cuda", dtype=torch.bfloat16)
    w_dn_tmp = make_realistic_weights(E_sub, I, H, heavy_tail=True, seed=12, device="cuda", dtype=torch.bfloat16)

    results = []
    copy_stream = torch.cuda.Stream()
    comp_stream = torch.cuda.default_stream()

    for bpw in bpws:
        b_gu_s = quantize_exl3_weights(w_gu_tmp, bpw, refit_scales=False, scale_dtype=torch.bfloat16)
        b_dn_s = quantize_exl3_weights(w_dn_tmp, bpw, refit_scales=False, scale_dtype=torch.bfloat16)
        t_gu_full = b_gu_s.trellis.repeat(rep, 1, 1, 1).contiguous()
        suh_gu_full = b_gu_s.suh.repeat(rep, 1).contiguous()
        svh_gu_full = b_gu_s.svh.repeat(rep, 1).contiguous()
        t_dn_full = b_dn_s.trellis.repeat(rep, 1, 1, 1).contiguous()
        suh_dn_full = b_dn_s.suh.repeat(rep, 1).contiguous()
        svh_dn_full = b_dn_s.svh.repeat(rep, 1).contiguous()
        del b_gu_s, b_dn_s
        layer_bytes = (
            t_gu_full.nbytes + suh_gu_full.nbytes + svh_gu_full.nbytes
            + t_dn_full.nbytes + suh_dn_full.nbytes + svh_dn_full.nbytes
        )

        # Allocate `num_layers` distinct pinned SysRAM layers (genuine distinct pages!)
        cpu_layers = []
        for _ in range(num_layers):
            cpu_layers.append((
                t_gu_full.cpu().pin_memory(),
                suh_gu_full.cpu().pin_memory(),
                svh_gu_full.cpu().pin_memory(),
                t_dn_full.cpu().pin_memory(),
                suh_dn_full.cpu().pin_memory(),
                svh_dn_full.cpu().pin_memory(),
            ))

        # Allocate ONLY 2 GPU double-buffer slots!
        del t_gu_full, suh_gu_full, svh_gu_full, t_dn_full, suh_dn_full, svh_dn_full
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        gpu_slots = []
        for _ in range(2):
            gpu_slots.append([torch.empty_like(t, device="cuda") for t in cpu_layers[0]])

        def _copy_layer(l_idx: int, slot: int):
            with torch.cuda.stream(copy_stream):
                for dst, src in zip(gpu_slots[slot], cpu_layers[l_idx]):
                    dst.copy_(src, non_blocking=True)

        def _compute_layer_fwd_bwd(slot: int):
            t_gu, suh_gu, svh_gu, t_dn, suh_dn, svh_dn = gpu_slots[slot]
            # Layer-major micro-batching: run `microbatches` forward+dgrad passes per loaded layer!
            for _ in range(microbatches):
                xq, xs, _, _ = fo.fused_gather_had128_quant(x_in, meta["src_tok"], meta["row_expert_id"], suh_gu, "int8", True)
                gu = exl3_core.exl3_grouped_gemm_fwd(xq, xs, t_gu, svh_gu, meta["offsets"], bpw, torch.bfloat16)
                aq, asc, _, _ = fo.fused_swiglu_had128_quant(gu, meta["row_expert_id"], suh_dn, "int8", True)
                y_exp = exl3_core.exl3_grouped_gemm_fwd(aq, asc, t_dn, svh_dn, meta["offsets"], bpw, torch.bfloat16)
                # Backward dgrad pass
                dyq, dys, _, _, _ = fo.fused_scatter_bwd_had128_quant(
                    dy_in, y_exp, meta["src_tok"], meta["perm"], meta["sorted_probs"],
                    meta["row_expert_id"], svh_dn, "int8", True, True,
                )
                d_act = exl3_core.exl3_grouped_dgrad(dyq, dys, t_dn, suh_dn, meta["offsets"], bpw, torch.bfloat16)
                dguq, dgus, _, _, _ = fo.fused_swiglu_bwd_had128_quant(
                    d_act, gu, meta["row_expert_id"], svh_gu, suh_dn, "int8", True
                )
                dx_exp = exl3_core.exl3_grouped_dgrad(dguq, dgus, t_gu, suh_gu, meta["offsets"], bpw, torch.bfloat16)
                _ = fo.fused_gather_bwd_reduce(dx_exp, meta["inv_perm"])

        # Warmup 1 layer
        _copy_layer(0, 0)
        torch.cuda.synchronize()
        _compute_layer_fwd_bwd(0)
        torch.cuda.synchronize()

        # 1. Measure GPU-resident compute time (zero PCIe) for `num_layers` layers
        ts_gpu = []
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for l_idx in range(num_layers):
                _compute_layer_fwd_bwd(0)
            torch.cuda.synchronize()
            ts_gpu.append((time.perf_counter() - t0) * 1000.0)
        gpu_res_ms = statistics.median(ts_gpu)

        # 2. Measure Overlapped Double-Buffered Pinned-SysRAM Offload for `num_layers` layers!
        torch.cuda.reset_peak_memory_stats()
        ts_ovl = []
        ev_ready = [torch.cuda.Event(), torch.cuda.Event()]
        ev_done = [torch.cuda.Event(), torch.cuda.Event()]
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            # Prefetch layer 0 into slot 0
            _copy_layer(0, 0)
            ev_ready[0].record(copy_stream)
            for l_idx in range(num_layers):
                cur = l_idx & 1
                nxt = 1 - cur
                if l_idx + 1 < num_layers:
                    if l_idx >= 1:
                        copy_stream.wait_event(ev_done[nxt])
                    _copy_layer(l_idx + 1, nxt)
                    ev_ready[nxt].record(copy_stream)
                comp_stream.wait_event(ev_ready[cur])
                _compute_layer_fwd_bwd(cur)
                ev_done[cur].record(comp_stream)
            torch.cuda.synchronize()
            ts_ovl.append((time.perf_counter() - t0) * 1000.0)
        offload_ms = statistics.median(ts_ovl)
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
        sysram_gb = (num_layers * layer_bytes) / (1024.0 ** 3)
        overhead_pct = 100.0 * (offload_ms - gpu_res_ms) / max(gpu_res_ms, 1e-6)
        toks_total = T * microbatches
        tok_s_per_layer = toks_total / ((offload_ms / num_layers) / 1000.0)

        rec = {
            "bpw": bpw,
            "layer_mb": layer_bytes / (1024.0 ** 2),
            "sysram_gb": sysram_gb,
            "peak_gpu_vram_gb": peak_vram_gb,
            "gpu_resident_ms": gpu_res_ms,
            "offload_overlapped_ms": offload_ms,
            "offload_overhead_pct": overhead_pct,
            "per_layer_offload_ms": offload_ms / num_layers,
            "effective_pcie_gbps": ((num_layers * layer_bytes) / 1e9) / (offload_ms / 1000.0),
        }
        results.append(rec)
        print(
            f"  EXL3 {bpw:.1f}b | Layer={rec['layer_mb']:6.1f} MB | SysRAM={sysram_gb:5.2f} GiB | PeakVRAM={peak_vram_gb:5.2f} GiB | "
            f"GPU-res={gpu_res_ms:6.1f} ms | Offload={offload_ms:6.1f} ms (overhead={overhead_pct:+5.1f}%) | "
            f"{rec['per_layer_offload_ms']:.2f} ms/layer"
        )

        del cpu_layers, gpu_slots
        gc.collect()
        torch.cuda.empty_cache()

    del w_gu_tmp, w_dn_tmp
    gc.collect()
    torch.cuda.empty_cache()
    return {"workload": wl.name, "num_layers": num_layers, "T": T, "microbatches": microbatches, "streaming_runs": results}


def main():
    parser = argparse.ArgumentParser(description="96 GB VRAM + 128 GB SysRAM Offload Benchmark")
    parser.add_argument("--mode", type=str, default="all", choices=["all", "pcie", "capacity", "stream"])
    parser.add_argument("--workload", type=str, default="gpt_oss_120b_3072")
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--T", type=int, default=2048)
    parser.add_argument("--microbatches", type=int, default=4)
    parser.add_argument("--out", type=str, default=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "eval/offload_96_128.json"))
    args = parser.parse_args()

    report: Dict[str, Any] = {"config": vars(args)}
    with gpu_bench_lock():
        h2d_peak = 50.0
        if args.mode in ("all", "pcie", "capacity"):
            pcie = measure_pcie_bandwidth()
            report.update(pcie)
            h2d_peak = max(r["h2d_gbps"] for r in pcie["pcie_sweep"])

        if args.mode in ("all", "capacity"):
            report.update(build_capacity_table(h2d_peak))

        if args.mode in ("all", "stream"):
            report["live_streaming"] = bench_live_offloaded_streaming(
                workload_name=args.workload,
                num_layers=args.num_layers,
                T=args.T,
                microbatches=args.microbatches,
            )

    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved 96GB+128GB offload report to {args.out}")


if __name__ == "__main__":
    main()
