"""Locked Full-Scale Quill `Inkling-2-Small` (587B, E=384, H=4608, I=2304) Speed & 218 GB Offload Benchmark.

Benchmarks FULL-SCALE 1-layer Inkling-2-Small (12.23B routed expert params/layer, Target-A Mixed-K
2.15 bpw: Hot 84 [3,3,3] / Mid 110 [2,2,3] / Cold 190 [1.5,1.5,2], separate gate/up/down,
CUDA fused `situ_softcap(4, 25)`, sigmoid routing + bias + route_scale=8.0, k=8 & k_eff=6)
using the REAL production `EXL3SeparateMixedKMoELayer` (`exl3_grouped_mixed_k_{fwd,dgrad}` zero-copy
zero-CPU-sync dispatch + `exl3_moe_fusion_ext` + `grouped_lora.cu` + `exl3_grouped_wgrad` +
`beam_viterbi_reencode` + `EXL3LayerOffloadManager`)!

  Part 1: Full-scale 1-layer (12.23B) speed across:
    - EXL3 2.15b Mixed-Tier `H-LoRA / ReLoRA (r=16 + suh/svh)` (fits 218 GB!)
    - EXL3 2.15b Mixed-Tier `PEFT LoRA (r=16)` (fits 218 GB!)
    - EXL3 2.15b Mixed-Tier `Direct (fwd + dgrad + wgrad)`
    - EXL3 2.15b Mixed-Tier `Direct (+ amortized Hot-10% EF Beam-Viterbi B=32/8)`
    Directly compared side-by-side against `@baselines`'s `inkling2_baselines.json`!
  Part 2: Live Double-Buffered Pinned-SysRAM Offload Streaming via production `EXL3LayerOffloadManager`
    for 4 full 12.23B Inkling-2-Small layers (`48.9B` params, `12.3 GiB` pinned SysRAM, `4 microbatches x T=2048`)
    verifying Peak VRAM (`< 14 GiB`!), overlapped PCIe Gen5 streaming overhead, and 48-layer (587B) projected step time!

Run (strictly locked):
  EXL3_GPU_LOCKED=1 flock /tmp/gpu_bench.lock python3 /content/exl3_train/eval/bench_quill_inkling2.py \
      --out /content/exl3_train/eval/bench_quill_inkling2.json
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
from typing import Any, Dict, List

sys.path.insert(0, "/content")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import torch

from exl3_train.baselines.exl3_fixtures import quantize_exl3_weights
from exl3_train.baselines.inkling2_fixtures import make_sigmoid_routing
from exl3_train.eval.timing_utils import flush_l2_cache
from exl3_train.exl3_moe import EXL3LayerOffloadManager, EXL3SeparateMixedKMoELayer


def _build_full_scale_mixed_215_spec(E: int = 384, H: int = 4608, I: int = 2304) -> Dict[str, Any]:
    """Build authentic full-scale 12.23B Target-A Mixed-K (2.15 bpw) separate gate/up/down tier specs.
    Quantizes 2 realistic experts per tier and tiles to exact Target-A tier sizes (84/110/190) so setup
    takes ~3s while HBM footprint (3.07 GiB/layer), trellis layout, and tensor-core work are 100% genuine.
    """
    n_hot, n_mid, n_cold = 84, 110, 190
    assert n_hot + n_mid + n_cold == E

    w_hi = torch.randn((2, H, I), device="cuda", dtype=torch.bfloat16) / math.sqrt(H)
    w_ih = torch.randn((2, I, H), device="cuda", dtype=torch.bfloat16) / math.sqrt(I)

    def _tile_bank(w_tpl, bpw, target_e):
        b = quantize_exl3_weights(w_tpl, bpw, refit_scales=False, scale_dtype=torch.float16)
        rep = (target_e + b.E - 1) // b.E
        t = b.trellis.repeat(rep, 1, 1, 1)[:target_e].contiguous()
        suh = b.suh.repeat(rep, 1)[:target_e].contiguous()
        svh = b.svh.repeat(rep, 1)[:target_e].contiguous()
        del b
        return t, suh, svh

    g_hot_t, g_hot_suh, g_hot_svh = _tile_bank(w_hi, 3.0, n_hot)
    g_mid_t, g_mid_suh, g_mid_svh = _tile_bank(w_hi, 2.0, n_mid)
    g_cld_t, g_cld_suh, g_cld_svh = _tile_bank(w_hi, 1.5, n_cold)

    u_hot_t, u_hot_suh, u_hot_svh = _tile_bank(w_hi, 3.0, n_hot)
    u_mid_t, u_mid_suh, u_mid_svh = _tile_bank(w_hi, 2.0, n_mid)
    u_cld_t, u_cld_suh, u_cld_svh = _tile_bank(w_hi, 1.5, n_cold)

    d_hm_t, d_hm_suh, d_hm_svh = _tile_bank(w_ih, 3.0, n_hot + n_mid)
    d_cld_t, d_cld_suh, d_cld_svh = _tile_bank(w_ih, 2.0, n_cold)
    del w_hi, w_ih
    torch.cuda.empty_cache()

    e_hot = torch.arange(0, n_hot, device="cuda", dtype=torch.int32)
    e_mid = torch.arange(n_hot, n_hot + n_mid, device="cuda", dtype=torch.int32)
    e_cld = torch.arange(n_hot + n_mid, E, device="cuda", dtype=torch.int32)
    e_hm = torch.arange(0, n_hot + n_mid, device="cuda", dtype=torch.int32)

    tiers_g = [(3.0, g_hot_t, e_hot), (2.0, g_mid_t, e_mid), (1.5, g_cld_t, e_cld)]
    tiers_u = [(3.0, u_hot_t, e_hot), (2.0, u_mid_t, e_mid), (1.5, u_cld_t, e_cld)]
    tiers_d = [(3.0, d_hm_t, e_hm), (2.0, d_cld_t, e_cld)]

    suh_g = torch.cat([g_hot_suh, g_mid_suh, g_cld_suh], dim=0).contiguous()
    svh_g = torch.cat([g_hot_svh, g_mid_svh, g_cld_svh], dim=0).contiguous()
    suh_u = torch.cat([u_hot_suh, u_mid_suh, u_cld_suh], dim=0).contiguous()
    svh_u = torch.cat([u_hot_svh, u_mid_svh, u_cld_svh], dim=0).contiguous()
    suh_d = torch.cat([d_hm_suh, d_cld_suh], dim=0).contiguous()
    svh_d = torch.cat([d_hm_svh, d_cld_svh], dim=0).contiguous()

    total_bytes = sum(t.nbytes for _, t, _ in tiers_g + tiers_u + tiers_d) + sum(
        s.nbytes for s in (suh_g, svh_g, suh_u, svh_u, suh_d, svh_d)
    )
    return {
        "tiers_g": tiers_g, "suh_g": suh_g, "svh_g": svh_g,
        "tiers_u": tiers_u, "suh_u": suh_u, "svh_u": svh_u,
        "tiers_d": tiers_d, "suh_d": suh_d, "svh_d": svh_d,
        "total_bytes": total_bytes,
    }


def _make_layer(spec: Dict[str, Any], mode: str, lora_rank: int = 16, train_suh_svh: bool = True, clone_trellis: bool = False) -> EXL3SeparateMixedKMoELayer:
    def _maybe(tiers):
        return [(kb, t.clone() if clone_trellis else t, e.clone() if clone_trellis else e) for kb, t, e in tiers]

    return EXL3SeparateMixedKMoELayer(
        _maybe(spec["tiers_g"]), spec["suh_g"], spec["svh_g"],
        _maybe(spec["tiers_u"]), spec["suh_u"], spec["svh_u"],
        _maybe(spec["tiers_d"]), spec["suh_d"], spec["svh_d"],
        mode=mode,
        lora_rank=lora_rank,
        lora_alpha=float(2 * lora_rank),
        train_suh_svh=train_suh_svh,
        quant_dtype="int8",
        block_scale=True,
        selective_recompute=True,
        activation="situ_softcap",
        cap_g=4.0,
        cap_u=25.0,
    ).cuda()


def main():
    parser = argparse.ArgumentParser(description="Quill Inkling-2-Small 587B Locked Speed & 218GB Offload Benchmark")
    parser.add_argument("--out", type=str, default=str(__import__("pathlib").Path(__file__).resolve().parents[1] / "eval/bench_quill_inkling2.json"))
    parser.add_argument("--include-hot-bv", action="store_true", help="Also time amortized Hot-EF Beam-Viterbi B=32/8")
    args = parser.parse_args()

    print("=" * 102)
    print("QUILL INKLING-2-SMALL (587B, E=384, H=4608, I=2304, Target-A Mixed-K 2.15 bpw) PRODUCTION BENCHMARK")
    print("=" * 102)

    # Load baselines for direct apples-to-apples speedup printout
    base_json_path = str(__import__("pathlib").Path(__file__).resolve().parents[1] / "baselines/inkling2_baselines.json")
    base_data = json.load(open(base_json_path)) if os.path.exists(base_json_path) else {}

    spec = _build_full_scale_mixed_215_spec()
    layer_gb = spec["total_bytes"] / (1024.0 ** 3)
    print(f"Built 1 full Inkling-2-Small layer (12.23B params): {layer_gb:.3f} GiB (x48 layers = {layer_gb*48:.2f} GiB!)")

    # Build production EXL3SeparateMixedKMoELayer instances (sharing trellis buffers -> minimal RAM!)
    layer_hlora = _make_layer(spec, mode="hlora", lora_rank=16, train_suh_svh=True)
    layer_peft = _make_layer(spec, mode="peft", lora_rank=16, train_suh_svh=False)
    layer_direct = _make_layer(spec, mode="direct", train_suh_svh=True)
    # Streaming wgrad hook (discards immediately like zero-RAM chunked/streaming consumer to measure true compute+HBM!)
    layer_direct.set_wgrad_hook(lambda _l, _p, _dw, _c: None)
    # Sample target for amortized Hot-10% (38 experts / 8 steps ~= 5 experts/step) Seeded Beam-Viterbi B=32
    hot_w_tgt = torch.randn((5, 4608, 2304), device="cuda", dtype=torch.bfloat16) * 0.5
    hot_w_tgt_dn = hot_w_tgt.transpose(1, 2).contiguous()

    speed_rows: List[Dict[str, Any]] = []
    for k_top, T, bkey in [
        (8, 512, "inkling2_k8_T512_zipf"),
        (8, 2048, "inkling2_k8_T2048_zipf"),
        (6, 2048, "inkling2_k6_T2048_zipf"),
    ]:
        rt = make_sigmoid_routing(T=T, E=384, k=k_top, route_scale=8.0, seed=42, device="cuda")
        x = torch.randn((T, 4608), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn((T, 4608), device="cuda", dtype=torch.bfloat16)
        topk_ids = rt.topk_ids
        topk_w = rt.topk_probs.to(torch.bfloat16).detach().requires_grad_(True)

        print(f"\n--- Workload: {bkey} (E=384, H=4608, I=2304, k={k_top}, T={T}) ---")
        btim = base_data.get("speed_benchmarks", {}).get(bkey, {}).get("timings_ms", {})
        if btim:
            print(
                f"  [Baselines ref] BF16 QLoRA={btim['bf16_qlora']['step_ms']:.2f}ms | "
                f"MXFP4+FP8 QLoRA={btim['mxfp4_fp8_qlora']['step_ms']:.2f}ms (cached={btim['mxfp4_fp8_qlora_cached']['step_ms']:.2f}ms) | "
                f"NVFP4+FP8 QLoRA={btim['nvfp4_fp8_qlora']['step_ms']:.2f}ms (cached={btim['nvfp4_fp8_qlora_cached']['step_ms']:.2f}ms) | "
                f"MXFP4 Direct-SR={btim['mxfp4_fp8_direct_sr']['step_ms']:.2f}ms (OOM-218GB!) | "
                f"NVFP4 Direct-SR={btim['nvfp4_fp8_direct_sr']['step_ms']:.2f}ms (OOM-218GB!) | "
                f"Naive EXL3 QLoRA={btim['naive_exl3_2.15b_qlora']['step_ms']:.2f}ms"
            )

        def _bench_layer(label: str, mod: EXL3SeparateMixedKMoELayer, add_hot_bv: bool = False):
            def _step():
                x.grad = None
                topk_w.grad = None
                mod.zero_grad(set_to_none=True)
                y = mod(x, topk_ids, topk_w)
                y.backward(dy)
                if add_hot_bv:
                    from exl3_train.csrc.trellis_train import beam_viterbi_reencode
                    tr_g = mod.get_tier_trellises("gate")[0][1][:5]
                    tr_u = mod.get_tier_trellises("up")[0][1][:5]
                    tr_d = mod.get_tier_trellises("down")[0][1][:5]
                    beam_viterbi_reencode(tr_g, hot_w_tgt, 3.0, beam_width=32, lookahead=2, seeded=True, monotonic=True)
                    beam_viterbi_reencode(tr_u, hot_w_tgt, 3.0, beam_width=32, lookahead=2, seeded=True, monotonic=True)
                    beam_viterbi_reencode(tr_d, hot_w_tgt_dn, 3.0, beam_width=32, lookahead=2, seeded=True, monotonic=True)

            for _ in range(3):
                _step()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            _step()
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)

            evs = []
            s_ev, e_ev = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            for _ in range(10):
                flush_l2_cache()
                torch.cuda.synchronize()
                s_ev.record()
                _step()
                e_ev.record()
                torch.cuda.synchronize()
                evs.append(float(s_ev.elapsed_time(e_ev)))
            med = statistics.median(evs)
            sp_vs_mx_q = (btim["mxfp4_fp8_qlora"]["step_ms"] / med) if btim else 0.0
            sp_vs_mx_sr = (btim["mxfp4_fp8_direct_sr"]["step_ms"] / med) if btim else 0.0
            sp_vs_naive = (btim["naive_exl3_2.15b_qlora"]["step_ms"] / med) if btim else 0.0
            print(
                f"  {label:40s} | med={med:6.2f} ms (min={min(evs):5.2f}) | "
                f"peakVRAM={peak_gb:5.2f} GiB | vs MXFP4-Q={sp_vs_mx_q:4.2f}x | "
                f"vs MXFP4-SR={sp_vs_mx_sr:4.2f}x | vs NaiveEXL3={sp_vs_naive:5.1f}x"
            )
            return {
                "workload": bkey, "k": k_top, "T": T, "mode": label,
                "median_ms": med, "min_ms": min(evs), "peak_vram_gb": peak_gb,
                "speedup_vs_mxfp4_qlora": sp_vs_mx_q,
                "speedup_vs_mxfp4_direct_sr": sp_vs_mx_sr,
                "speedup_vs_naive_exl3": sp_vs_naive,
            }

        speed_rows.append(_bench_layer("EXL3 2.15b Mixed H-LoRA/ReLoRA (r=16)", layer_hlora, False))
        speed_rows.append(_bench_layer("EXL3 2.15b Mixed PEFT LoRA (r=16)", layer_peft, False))
        speed_rows.append(_bench_layer("EXL3 2.15b Mixed Direct (fwd+dgrad+wg)", layer_direct, False))
        if args.include_hot_bv:
            speed_rows.append(_bench_layer("EXL3 2.15b Mixed Direct (+Hot-EF/8)", layer_direct, True))

    # Free single-layer instances before Part 2 offload test
    del layer_hlora, layer_peft, layer_direct, hot_w_tgt, hot_w_tgt_dn
    gc.collect()
    torch.cuda.empty_cache()

    # Part 2: Live Double-Buffered Pinned-SysRAM Streaming via production `EXL3LayerOffloadManager`!
    print("\n--- Part 2: Production EXL3LayerOffloadManager Streaming (4 x 12.23B = 48.9B params, 4 microbatches x T=2048) ---")
    n_off_layers = 4
    off_layers_hlora = [_make_layer(spec, mode="hlora", lora_rank=16, train_suh_svh=True, clone_trellis=True) for _ in range(n_off_layers)]
    # Release initial spec GPU memory before measuring peak VRAM!
    del spec
    gc.collect()
    torch.cuda.empty_cache()

    mgr = EXL3LayerOffloadManager(off_layers_hlora, device="cuda", num_gpu_resident_layers=0, num_slots=2)
    mem_sum = mgr.memory_summary()
    print(f"  EXL3LayerOffloadManager setup: {mem_sum}")

    rt2048 = make_sigmoid_routing(T=2048, E=384, k=8, route_scale=8.0, seed=42, device="cuda")
    mbs = [
        (
            torch.randn((2048, 4608), device="cuda", dtype=torch.bfloat16, requires_grad=True),
            rt2048.topk_ids,
            rt2048.topk_probs.to(torch.bfloat16).detach().requires_grad_(True),
        )
        for _ in range(4)
    ]
    dys = [torch.randn((2048, 4608), device="cuda", dtype=torch.bfloat16) for _ in range(4)]

    # Measure GPU-resident compute baseline (layer 0 kept in slot 0, 4 layers x 4 microbatches fwd+bwd)
    mgr.acquire(0)
    torch.cuda.synchronize()
    t_gpu_list = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_off_layers):
            for (xm, im, wm), dym in zip(mbs, dys):
                xm.grad = None; wm.grad = None; off_layers_hlora[0].zero_grad(set_to_none=True)
                ym = off_layers_hlora[0](xm, im, wm)
                ym.backward(dym)
        torch.cuda.synchronize()
        t_gpu_list.append((time.perf_counter() - t0) * 1000.0)
    gpu_ms = statistics.median(t_gpu_list)
    mgr.release(0, writeback=False)

    # Measure full layer-major double-buffered offload fwd+bwd across 4 distinct 12.23B layers x 4 microbatches!
    torch.cuda.reset_peak_memory_stats()
    t_ovl_list = []
    for _ in range(3):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mgr.prefetch(0)
        for li in range(n_off_layers):
            mgr.acquire(li)
            if li + 1 < n_off_layers:
                mgr.prefetch(li + 1)
            lay = off_layers_hlora[li]
            for (xm, im, wm), dym in zip(mbs, dys):
                xm.grad = None; wm.grad = None; lay.zero_grad(set_to_none=True)
                ym = lay(xm, im, wm)
                ym.backward(dym)
            mgr.release(li, writeback=False)
        torch.cuda.synchronize()
        t_ovl_list.append((time.perf_counter() - t0) * 1000.0)
    ovl_ms = statistics.median(t_ovl_list)
    peak_off_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    ovh_pct = 100.0 * (ovl_ms - gpu_ms) / max(gpu_ms, 1e-6)
    proj_48l_s = ovl_ms * (48.0 / n_off_layers) / 1000.0
    proj_tok_s = (2048 * 4) / proj_48l_s
    print(
        f"  4 layers (48.9B) x 4 microbatches (8,192 tok) H-LoRA/ReLoRA fwd+bwd:\n"
        f"    GPU-resident={gpu_ms:.1f} ms | Offload-overlapped={ovl_ms:.1f} ms (overhead={ovh_pct:+.1f}%) | "
        f"PeakVRAM={peak_off_gb:.2f} GiB | PinnedSysRAM={mem_sum['cpu_pinned_mib']/1024.0:.2f} GiB\n"
        f"    Projected 48-layer (587B) Inkling-2-Small step = {proj_48l_s:.2f} s ({proj_tok_s:.0f} tok/s)!"
    )

    out_data = {
        "layer_gib": layer_gb,
        "full_48l_gib": layer_gb * 48,
        "speed_rows": speed_rows,
        "offload_4l_4mb_hlora": {
            "n_layers": n_off_layers,
            "microbatches": 4,
            "T": 2048,
            "gpu_resident_ms": gpu_ms,
            "offload_ms": ovl_ms,
            "overhead_pct": ovh_pct,
            "peak_vram_gb": peak_off_gb,
            "pinned_sysram_gb": mem_sum["cpu_pinned_mib"] / 1024.0,
            "proj_48l_step_s": proj_48l_s,
            "proj_48l_tok_per_s": proj_tok_s,
            "manager_summary": mem_sum,
        },
    }
    with open(args.out, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"Saved Inkling-2-Small production benchmark to {args.out}")


if __name__ == "__main__":
    main()
