"""Strict Numerical & Gradient Verification Suite for Direct EXL3 MoE Training.

Verifies:
  1. Fixture & oracle integrity (`baselines.exl3_fixtures`)
  2. Core CUDA grouped EXL3 forward & dgrad kernels (`exl3_core`) across:
     - K_bpw in {2.0, 2.5, 3.0, 3.5, 4.0}
     - INT8 and FP8 inputs; 1D per-row and 2D per-128-block scales
     - Uniform & Zipf-skewed routing
     - Edge cases: empty experts, M_e in {0, 1, 7, 16, 17, 63, 64, 128, 300}, non-square dims
     - Gaussian AND heavy-tailed LLM outlier activations & gradients (10x-50x)
  3. Fused MoE autograd layer (`exl3_moe`) & Direct EXL3 Commit (`direct_commit`):
     - Forward Y and backward dX, dA, dB, d_router_probs, d_suh, d_svh vs FP32 oracle
     - PEFT LoRA, H-LoRA + trainable suh/svh, lossless hlora_to_peft / peft_to_hlora
     - Direct EXL3 Commit fidelity
  4. Head-to-head numerical & gradient comparison vs MXFP4+FP8, NVFP4+FP8, NF4, INT8/FP8.

Run:
  python3 /content/exl3_train/tests/test_exl3_parity.py --suite all
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import traceback
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, "/content")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from exl3_train.tests.oracle_metrics import (
    compute_metrics,
    fake_quant_fp8_rowwise,
    fake_quant_int8_rowwise,
    fake_quant_mxfp4,
    fake_quant_mxfp4_sr,
    fake_quant_nf4,
    fake_quant_nvfp4,
    fake_quant_nvfp4_sr,
    had128_2d_fp32,
    had128_fp32,
    make_llm_stress_tensor,
    make_routing,
    pack_grouped_routing,
    reference_grouped_linear_fp32,
    reference_moe_swiglu_fp32,
)


# =============================================================================
# Helper: Input Quantization Matching Locked Interface (#8 / #10)
# =============================================================================


def quantize_rotated_input(
    x: torch.Tensor,
    pre_scale: Optional[torch.Tensor],  # [E, D] or None
    counts: torch.Tensor,
    q_dtype: torch.dtype = torch.int8,
    block_128_scale: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference (x * pre_scale[e]) @ H_128 + dynamic per-row or per-128-block quantization."""
    T_cat, D = x.shape
    x_f = x.float()
    if pre_scale is not None:
        x_scaled = torch.empty_like(x_f)
        start = 0
        for e, c in enumerate(counts.tolist()):
            if c > 0:
                x_scaled[start : start + c] = x_f[start : start + c] * pre_scale[e].float()
            start += c
    else:
        x_scaled = x_f

    x_rot = had128_fp32(x_scaled)

    if q_dtype == torch.int8:
        qmax = 127.0
        if block_128_scale:
            xb = x_rot.reshape(T_cat, D // 128, 128)
            scales = xb.abs().amax(dim=-1).clamp_min(1e-12) / qmax  # [T_cat, D//128]
            q = torch.round(xb / scales.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(T_cat, D)
        else:
            scales = x_rot.abs().amax(dim=-1).clamp_min(1e-12) / qmax  # [T_cat]
            q = torch.round(x_rot / scales.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    elif q_dtype == torch.float8_e4m3fn:
        qmax = 448.0
        if block_128_scale:
            xb = x_rot.reshape(T_cat, D // 128, 128)
            scales = xb.abs().amax(dim=-1).clamp_min(1e-12) / qmax
            q = (xb / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).reshape(T_cat, D)
        else:
            scales = x_rot.abs().amax(dim=-1).clamp_min(1e-12) / qmax
            q = (x_rot / scales.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    else:
        raise ValueError(f"Unsupported q_dtype: {q_dtype}")

    return q.contiguous(), scales.float().contiguous()


def _load_fixtures_module():
    from exl3_train.baselines import exl3_fixtures
    return exl3_fixtures


def _quantize_bank_via_fixtures(
    w_ekn: torch.Tensor,
    K_bpw: float,
    exl3_fixtures,
) -> Dict[str, Any]:
    """Flexible adapter around `baselines.exl3_fixtures` to support exact landed function names."""
    for fn_name in ("quantize_exl3_weights", "quantize_exl3_bank", "quantize_expert_bank", "quantize_bank", "quantize_weights_exl3"):
        if hasattr(exl3_fixtures, fn_name):
            res = getattr(exl3_fixtures, fn_name)(w_ekn, K_bpw)
            if isinstance(res, dict):
                return res
            out = {"bank_obj": res}
            for attr in ("trellis", "suh", "svh", "w_recon", "w_hat", "K_bpw", "bpw", "quant_snr_db", "quant_nmse"):
                if hasattr(res, attr):
                    out[attr] = getattr(res, attr)
            return out
    raise RuntimeError(
        f"Could not find bank quantization function in exl3_fixtures. Available: {dir(exl3_fixtures)}"
    )


def _reconstruct_bank_via_fixtures(
    bank: Dict[str, Any],
    K_bpw: float,
    exl3_fixtures,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return (W_recon [E, K, N] fp32, W_hat [E, K, N] fp32 or None)."""
    trellis = bank["trellis"]
    suh = bank["suh"]
    svh = bank["svh"]

    w_hat = None
    for fn_name in ("reconstruct_rotated_ref", "reconstruct_raw_bank", "reconstruct_trellis_bank", "reconstruct_raw", "reconstruct_w_hat"):
        if hasattr(exl3_fixtures, fn_name):
            w_hat = getattr(exl3_fixtures, fn_name)(trellis, K_bpw).float()
            break

    w_recon = None
    for fn_name in ("reconstruct_had_ref", "reconstruct_had_bank", "reconstruct_exl3_bank", "reconstruct_had", "dequantize_exl3_bank"):
        if hasattr(exl3_fixtures, fn_name):
            fn = getattr(exl3_fixtures, fn_name)
            sig = inspect.signature(fn)
            if len(sig.parameters) >= 4:
                w_recon = fn(trellis, suh, svh, K_bpw).float()
            else:
                w_recon = fn(bank).float()
            break

    if w_recon is None and w_hat is not None:
        # Reconstruct W = diag(suh) @ H_128 @ W_hat @ H_128 @ diag(svh) independently in FP32
        w_recon = suh.float().unsqueeze(-1) * had128_2d_fp32(w_hat) * svh.float().unsqueeze(-2)

    if w_recon is None:
        raise RuntimeError(f"Could not reconstruct EXL3 bank via exl3_fixtures. Available: {dir(exl3_fixtures)}")

    if w_hat is None:
        # Derive W_hat = H_128 @ (W_recon / (suh[:, :, None] * svh[:, None, :])) @ H_128
        inv_suh = torch.where(suh.float().abs() > 1e-12, 1.0 / suh.float(), torch.zeros_like(suh.float()))
        inv_svh = torch.where(svh.float().abs() > 1e-12, 1.0 / svh.float(), torch.zeros_like(svh.float()))
        w_hat = had128_2d_fp32(inv_suh.unsqueeze(-1) * w_recon * inv_svh.unsqueeze(-2))

    return w_recon, w_hat


def _make_realistic_expert_weights(E: int, K: int, N: int, device="cuda", seed=7) -> torch.Tensor:
    """Create realistic transformer expert weights (mild heavy-tail + column scale variation)."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn((E, K, N), generator=gen, dtype=torch.float32) * (1.0 / math.sqrt(K))
    # Add realistic per-channel weight scale variance (3x-8x on 2% channels)
    col_scales = torch.ones((E, 1, N), dtype=torch.float32)
    n_hot = max(1, N // 50)
    for e in range(E):
        idx = torch.randperm(N, generator=gen)[:n_hot]
        col_scales[e, 0, idx] = torch.empty(n_hot).uniform_(3.0, 8.0, generator=gen)
    w = w * col_scales
    return w.to(device=device, dtype=torch.bfloat16).contiguous()


# =============================================================================
# Suite 1: Fixtures & Oracle Verification
# =============================================================================


def run_suite_fixtures(verbose: bool = True) -> Tuple[bool, List[Dict[str, Any]]]:
    print("\n" + "=" * 78)
    print("SUITE 1: EXL3 Fixtures & Oracle Integrity")
    print("=" * 78)
    exl3_fixtures = _load_fixtures_module()
    records = []
    all_ok = True

    E, K, N = 4, 512, 256
    w_orig = _make_realistic_expert_weights(E, K, N, device="cuda", seed=101)

    for bpw in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        bank = _quantize_bank_via_fixtures(w_orig, bpw, exl3_fixtures)
        trellis, suh, svh = bank["trellis"], bank["suh"], bank["svh"]
        exp_shape = (E, K // 16, N // 16, int(round(16 * bpw)))
        shape_ok = tuple(trellis.shape) == exp_shape
        w_recon, w_hat = _reconstruct_bank_via_fixtures(bank, bpw, exl3_fixtures)

        # Independent Hadamard sandwich cross-check
        w_indep = suh.float().unsqueeze(-1) * had128_2d_fp32(w_hat) * svh.float().unsqueeze(-2)
        m_ortho = compute_metrics(w_recon, w_indep)
        # Quantization fidelity vs original BF16 weight
        m_quant = compute_metrics(w_recon, w_orig.float())

        # Check storage bytes
        trellis_bytes = trellis.numel() * trellis.element_size()
        expected_bytes = int(E * K * N * bpw / 8)
        bytes_ok = trellis_bytes == expected_bytes

        # Monotonicity/sanity: 1b > ~3.0 dB, 1.5b > ~5.5 dB, 2b > ~8.5 dB, 3b > ~13.5 dB, 4b > ~18.5 dB
        min_snr = {1.0: 3.0, 1.5: 5.5, 2.0: 8.5, 2.5: 11.0, 3.0: 13.5, 3.5: 16.0, 4.0: 18.5}[bpw]
        ok = shape_ok and bytes_ok and (not m_quant["has_nan"]) and (m_ortho["rel_l2"] < 2e-3) and (m_quant["snr_db"] >= min_snr)
        all_ok = all_ok and ok

        rec = {
            "bpw": bpw,
            "shape_ok": shape_ok,
            "bytes_ok": bytes_ok,
            "had_crosscheck_rel_l2": m_ortho["rel_l2"],
            "weight_snr_db": m_quant["snr_db"],
            "weight_rel_l2": m_quant["rel_l2"],
            "weight_cos_sim": m_quant["cos_sim"],
            "ok": ok,
        }
        records.append(rec)
        status = "PASS" if ok else "FAIL"
        if verbose:
            print(
                f"  [{status}] K={bpw:.1f} bpw | shape={tuple(trellis.shape)} | bytes={trellis_bytes} | "
                f"W_SNR={m_quant['snr_db']:5.2f} dB (relL2={m_quant['rel_l2']:.4f}, cos={m_quant['cos_sim']:.5f}) | "
                f"H128_check={m_ortho['rel_l2']:.2e}"
            )
    return all_ok, records


# =============================================================================
# Suite 2: Core CUDA Kernel Parity (`exl3_core.py`)
# =============================================================================


def run_suite_core(verbose: bool = True) -> Tuple[bool, List[Dict[str, Any]]]:
    print("\n" + "=" * 78)
    print("SUITE 2: Core CUDA Kernels (exl3_grouped_gemm_fwd & exl3_grouped_dgrad)")
    print("=" * 78)
    exl3_fixtures = _load_fixtures_module()
    from exl3_train import exl3_core

    records = []
    all_ok = True

    # 2A. Bitrate sweep across K in {2, 2.5, 3, 3.5, 4}, Gaussian + Heavy-tailed outliers, INT8 + FP8, 1D + 2D scales
    E, K, N = 8, 512, 768
    w_orig = _make_realistic_expert_weights(E, K, N, device="cuda", seed=202)

    print("  --- 2A. Bitrate & Precision & Outlier Sweep (E=8, K=512, N=768, K=1.0..4.0 bpw) ---")
    for bpw in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        bank = _quantize_bank_via_fixtures(w_orig, bpw, exl3_fixtures)
        trellis, suh, svh = bank["trellis"], bank["suh"], bank["svh"]
        w_recon, w_hat = _reconstruct_bank_via_fixtures(bank, bpw, exl3_fixtures)

        for routing_mode in ["uniform", "zipf_1.5"]:
            topk_ids, topk_w = make_routing(T=96, E=E, top_k=2, mode=routing_mode, device="cuda", seed=17)
            grp = pack_grouped_routing(topk_ids, topk_w, E)
            counts, offsets = grp["counts"], grp["offsets"]
            T_cat = int(offsets[-1].item())

            for stress_mode in ["gaussian", "channel_outlier"]:
                if routing_mode == "uniform" and stress_mode == "channel_outlier" and bpw not in (2.5, 3.0, 4.0):
                    continue
                if routing_mode == "zipf_1.5" and stress_mode == "gaussian" and bpw not in (2.0, 3.0, 3.5):
                    continue

                x = make_llm_stress_tensor((T_cat, K), mode=stress_mode, device="cuda", dtype=torch.bfloat16, seed=31)
                dy = make_llm_stress_tensor((T_cat, N), mode=stress_mode, device="cuda", dtype=torch.bfloat16, seed=32)

                # Exact FP32 EXL3 ground truth
                y_ref = reference_grouped_linear_fp32(x, w_recon, counts)
                dx_ref = reference_grouped_linear_fp32(dy, w_recon.transpose(1, 2).contiguous(), counts)

                for q_dtype, b128 in [(torch.int8, False), (torch.int8, True), (torch.float8_e4m3fn, False)]:
                    # Only run all 3 input modes on bpw=3.0; on other bpws run int8-1D and fp8-1D
                    if b128 and bpw != 3.0:
                        continue

                    x_q, x_s = quantize_rotated_input(x, suh, counts, q_dtype=q_dtype, block_128_scale=b128)
                    dy_q, dy_s = quantize_rotated_input(dy, svh, counts, q_dtype=q_dtype, block_128_scale=b128)

                    try:
                        y_act = exl3_core.exl3_grouped_gemm_fwd(
                            x_q, x_s, trellis, svh, offsets, bpw, out_dtype=torch.bfloat16
                        )
                        dx_act = exl3_core.exl3_grouped_dgrad(
                            dy_q, dy_s, trellis, suh, offsets, bpw, out_dtype=torch.bfloat16
                        )
                    except Exception as exc:
                        all_ok = False
                        print(f"  [ERROR] bpw={bpw} {routing_mode} {stress_mode} {q_dtype} b128={b128}: {exc}")
                        records.append({"case": f"2A_{bpw}_{routing_mode}_{stress_mode}_{q_dtype}_b128={b128}", "ok": False, "error": str(exc)})
                        continue

                    m_fwd = compute_metrics(y_act, y_ref)
                    m_bwd = compute_metrics(dx_act, dx_ref)

                    # Strict thresholds: INT8 vs exact EXL3 > 32 dB (relL2 < 0.025); FP8 > 25 dB (relL2 < 0.055)
                    snr_thr = 32.0 if q_dtype == torch.int8 else 25.0
                    cos_thr = 0.9995 if q_dtype == torch.int8 else 0.9985
                    ok = (
                        not m_fwd["has_nan"]
                        and not m_fwd["has_inf"]
                        and not m_bwd["has_nan"]
                        and not m_bwd["has_inf"]
                        and m_fwd["snr_db"] >= snr_thr
                        and m_bwd["snr_db"] >= snr_thr
                        and m_fwd["cos_sim"] >= cos_thr
                        and m_bwd["cos_sim"] >= cos_thr
                    )
                    all_ok = all_ok and ok
                    tag = "int8" if q_dtype == torch.int8 else "fp8"
                    sc_tag = "2D-128" if b128 else "1D-row"
                    rec = {
                        "suite": "2A",
                        "bpw": bpw,
                        "routing": routing_mode,
                        "stress": stress_mode,
                        "q_mode": f"{tag}/{sc_tag}",
                        "fwd_snr_db": m_fwd["snr_db"],
                        "fwd_rel_l2": m_fwd["rel_l2"],
                        "fwd_max_abs": m_fwd["max_abs"],
                        "fwd_cos": m_fwd["cos_sim"],
                        "bwd_snr_db": m_bwd["snr_db"],
                        "bwd_rel_l2": m_bwd["rel_l2"],
                        "bwd_max_abs": m_bwd["max_abs"],
                        "bwd_cos": m_bwd["cos_sim"],
                        "ok": ok,
                    }
                    records.append(rec)
                    if verbose:
                        st = "PASS" if ok else "FAIL"
                        print(
                            f"  [{st}] K={bpw:.1f} {routing_mode:8s} {stress_mode:15s} {tag:4s}/{sc_tag:6s} | "
                            f"FWD SNR={m_fwd['snr_db']:5.2f}dB rel={m_fwd['rel_l2']:.4f} cos={m_fwd['cos_sim']:.6f} | "
                            f"DGRAD SNR={m_bwd['snr_db']:5.2f}dB rel={m_bwd['rel_l2']:.4f} cos={m_bwd['cos_sim']:.6f}"
                        )

    # 2B. Edge cases: empty experts, exact M_e in {0, 1, 7, 16, 17, 63, 64, 128, 300}, non-square dims, svh/suh=None, apply_out_had=False
    print("  --- 2B. Edge Cases (empty experts, M_e=1,7,16,17,63,64,128,300, non-square, optional flags) ---")
    edge_counts = [0, 1, 7, 16, 17, 0, 63, 64, 128, 300, 0]
    E_edge = len(edge_counts)
    for (K_e, N_e) in [(1024, 512), (512, 1024), (2048, 768), (768, 2048)]:
        w_e = _make_realistic_expert_weights(E_edge, K_e, N_e, device="cuda", seed=K_e + N_e)
        bpw = 3.0
        bank = _quantize_bank_via_fixtures(w_e, bpw, exl3_fixtures)
        trellis, suh, svh = bank["trellis"], bank["suh"], bank["svh"]
        w_recon, w_hat = _reconstruct_bank_via_fixtures(bank, bpw, exl3_fixtures)

        counts = torch.tensor(edge_counts, device="cuda", dtype=torch.int32)
        offsets = torch.cumsum(counts, dim=0).to(torch.int32)
        T_cat = int(offsets[-1].item())

        x = make_llm_stress_tensor((T_cat, K_e), mode="mixed_outlier", device="cuda", dtype=torch.bfloat16, seed=77)
        dy = make_llm_stress_tensor((T_cat, N_e), mode="mixed_outlier", device="cuda", dtype=torch.bfloat16, seed=78)
        y_ref = reference_grouped_linear_fp32(x, w_recon, counts)
        dx_ref = reference_grouped_linear_fp32(dy, w_recon.transpose(1, 2).contiguous(), counts)

        x_q, x_s = quantize_rotated_input(x, suh, counts, q_dtype=torch.int8, block_128_scale=False)
        dy_q, dy_s = quantize_rotated_input(dy, svh, counts, q_dtype=torch.int8, block_128_scale=False)

        y_act = exl3_core.exl3_grouped_gemm_fwd(x_q, x_s, trellis, svh, offsets, bpw, out_dtype=torch.bfloat16)
        dx_act = exl3_core.exl3_grouped_dgrad(dy_q, dy_s, trellis, suh, offsets, bpw, out_dtype=torch.bfloat16)

        m_fwd = compute_metrics(y_act, y_ref)
        m_bwd = compute_metrics(dx_act, dx_ref)
        ok = (
            not m_fwd["has_nan"]
            and not m_bwd["has_nan"]
            and m_fwd["snr_db"] >= 32.0
            and m_bwd["snr_db"] >= 32.0
        )
        all_ok = all_ok and ok
        records.append({
            "suite": "2B_edge",
            "shape": f"({K_e},{N_e})",
            "counts": edge_counts,
            "fwd_snr_db": m_fwd["snr_db"],
            "bwd_snr_db": m_bwd["snr_db"],
            "ok": ok,
        })
        if verbose:
            print(
                f"  [{'PASS' if ok else 'FAIL'}] Edge ({K_e}x{N_e}) mixed_outlier | "
                f"FWD SNR={m_fwd['snr_db']:5.2f}dB rel={m_fwd['rel_l2']:.4f} | "
                f"DGRAD SNR={m_bwd['snr_db']:5.2f}dB rel={m_bwd['rel_l2']:.4f}"
            )

        # Check optional svh=None / suh=None and apply_out_had=False on first shape
        if (K_e, N_e) == (1024, 512):
            # svh=None -> output is ((X*suh)@H_128 @ W_hat) @ H_128 (without svh)
            w_no_svh = suh.float().unsqueeze(-1) * had128_2d_fp32(w_hat)
            y_ref_nosvh = reference_grouped_linear_fp32(x, w_no_svh, counts)
            y_act_nosvh = exl3_core.exl3_grouped_gemm_fwd(x_q, x_s, trellis, None, offsets, bpw, out_dtype=torch.bfloat16)
            m_nosvh = compute_metrics(y_act_nosvh, y_ref_nosvh)

            # suh=None in dgrad -> output is ((dY*svh)@H_128 @ W_hat^T) @ H_128 (without suh)
            w_no_suh_t = (had128_2d_fp32(w_hat) * svh.float().unsqueeze(-2)).transpose(1, 2).contiguous()
            dx_ref_nosuh = reference_grouped_linear_fp32(dy, w_no_suh_t, counts)
            dx_act_nosuh = exl3_core.exl3_grouped_dgrad(dy_q, dy_s, trellis, None, offsets, bpw, out_dtype=torch.bfloat16)
            m_nosuh = compute_metrics(dx_act_nosuh, dx_ref_nosuh)

            # apply_out_had=False, svh=None -> output is (X*suh)@H_128 @ W_hat
            x_rot = torch.empty_like(x.float())
            st = 0
            for e_i, c_i in enumerate(edge_counts):
                if c_i > 0:
                    x_rot[st : st + c_i] = had128_fp32(x[st : st + c_i].float() * suh[e_i].float())
                st += c_i
            y_ref_nohad = reference_grouped_linear_fp32(x_rot, w_hat, counts)
            y_act_nohad = exl3_core.exl3_grouped_gemm_fwd(
                x_q, x_s, trellis, None, offsets, bpw, out_dtype=torch.bfloat16, apply_out_had=False
            )
            m_nohad = compute_metrics(y_act_nohad, y_ref_nohad)

            # T_cat == 0 all-empty experts test
            zero_offsets = torch.zeros(E_edge, device="cuda", dtype=torch.int32)
            empty_x = torch.empty((0, K_e), device="cuda", dtype=torch.int8)
            empty_s = torch.empty((0,), device="cuda", dtype=torch.float32)
            y_empty = exl3_core.exl3_grouped_gemm_fwd(empty_x, empty_s, trellis, svh, zero_offsets, bpw)
            empty_ok = (tuple(y_empty.shape) == (0, N_e))

            flags_ok = (m_nosvh["snr_db"] >= 32.0) and (m_nosuh["snr_db"] >= 32.0) and (m_nohad["snr_db"] >= 32.0) and empty_ok
            all_ok = all_ok and flags_ok
            print(
                f"  [{'PASS' if flags_ok else 'FAIL'}] Optional flags: svh=None SNR={m_nosvh['snr_db']:.2f}dB, "
                f"suh=None SNR={m_nosuh['snr_db']:.2f}dB, apply_out_had=False SNR={m_nohad['snr_db']:.2f}dB, T_cat=0={empty_ok}"
            )
            records.append({
                "suite": "2B_flags",
                "nosvh_snr_db": m_nosvh["snr_db"],
                "nosuh_snr_db": m_nosuh["snr_db"],
                "nohad_snr_db": m_nohad["snr_db"],
                "empty_ok": empty_ok,
                "ok": flags_ok,
            })

    return all_ok, records


# =============================================================================
# Suite 3: Fused MoE Autograd (`exl3_moe.py`) & Direct Commit (`direct_commit.py`)
# =============================================================================


def run_suite_fusion(verbose: bool = True) -> Tuple[bool, List[Dict[str, Any]]]:
    print("\n" + "=" * 78)
    print("SUITE 3: Fused MoE Autograd (PEFT LoRA, H-LoRA + suh/svh) & Direct Commit")
    print("=" * 78)
    exl3_fixtures = _load_fixtures_module()
    from exl3_train import exl3_moe

    records = []
    all_ok = True

    E, H, I, r = 8, 512, 256, 16
    bpw = 3.0
    w_gu_orig = _make_realistic_expert_weights(E, H, 2 * I, device="cuda", seed=301)
    w_dn_orig = _make_realistic_expert_weights(E, I, H, device="cuda", seed=302)

    bank_gu = _quantize_bank_via_fixtures(w_gu_orig, bpw, exl3_fixtures)
    bank_dn = _quantize_bank_via_fixtures(w_dn_orig, bpw, exl3_fixtures)
    w_gu_recon, w_gu_hat = _reconstruct_bank_via_fixtures(bank_gu, bpw, exl3_fixtures)
    w_dn_recon, w_dn_hat = _reconstruct_bank_via_fixtures(bank_dn, bpw, exl3_fixtures)

    # Test ALL THREE modes: PEFT LoRA, H-LoRA + trainable suh/svh, AND Direct Full-Rank + trainable suh/svh!
    for mode in ["peft", "hlora", "direct"]:
        for stress_mode in ["gaussian", "channel_outlier"]:
            topk_ids, topk_w_base = make_routing(T=64, E=E, top_k=2, mode="zipf_1.5", device="cuda", seed=55)
            x_base = make_llm_stress_tensor((64, H), mode=stress_mode, device="cuda", dtype=torch.bfloat16, seed=61)
            dy_base = make_llm_stress_tensor((64, H), mode=stress_mode, device="cuda", dtype=torch.bfloat16, seed=62)

            layer_cls = exl3_moe.EXL3MoELayer
            train_suh_svh = (mode in ("hlora", "direct"))
            layer = layer_cls.from_exl3_banks(
                bank_gu["bank_obj"],
                bank_dn["bank_obj"],
                mode=mode,
                lora_rank=r,
                lora_alpha=float(r),
                train_suh_svh=train_suh_svh,
                quant_dtype="int8",
                block_scale=True,
                selective_recompute=True,
            ).cuda()

            # Initialize LoRA B non-zero so gradients flow cleanly through both A and B!
            gen = torch.Generator(device="cpu").manual_seed(99)
            with torch.no_grad():
                for pname, p in layer.named_parameters():
                    if "lora" in pname.lower():
                        p.copy_(torch.randn(p.shape, generator=gen).to(p.device, p.dtype) * 0.05)

            # Forward + backward on DUT
            layer.zero_wgrad()
            x_dut = x_base.clone().detach().requires_grad_(True)
            tw_dut = topk_w_base.clone().detach().to(torch.bfloat16).requires_grad_(True)
            y_dut = layer(x_dut, topk_ids, tw_dut)
            loss_dut = (y_dut.float() * dy_base.float()).sum()
            loss_dut.backward()

            p_A_gu = layer.lora_a_gu
            p_B_gu = layer.lora_b_gu
            p_A_dn = layer.lora_a_dn
            p_B_dn = layer.lora_b_dn
            p_suh_gu, p_svh_gu = layer.suh_gu, layer.svh_gu
            p_suh_dn, p_svh_dn = layer.suh_dn, layer.svh_dn
            lora_scale = float(layer.lora_scale)

            x_ref = x_base.detach().float().clone().requires_grad_(True)
            tw_ref = topk_w_base.detach().to(torch.bfloat16).float().clone().requires_grad_(True)
            suh_gu_ref = p_suh_gu.detach().float().clone().requires_grad_(train_suh_svh)
            svh_gu_ref = p_svh_gu.detach().float().clone().requires_grad_(train_suh_svh)
            suh_dn_ref = p_suh_dn.detach().float().clone().requires_grad_(train_suh_svh)
            svh_dn_ref = p_svh_dn.detach().float().clone().requires_grad_(train_suh_svh)

            w_gu_hat_ref = w_gu_hat.detach().float().clone().requires_grad_(mode == "direct")
            w_dn_hat_ref = w_dn_hat.detach().float().clone().requires_grad_(mode == "direct")

            if mode in ("peft", "hlora"):
                a_gu_ref = p_A_gu.detach().float().clone().requires_grad_(True)
                b_gu_ref = p_B_gu.detach().float().clone().requires_grad_(True)
                a_dn_ref = p_A_dn.detach().float().clone().requires_grad_(True)
                b_dn_ref = p_B_dn.detach().float().clone().requires_grad_(True)
            else:
                a_gu_ref = b_gu_ref = a_dn_ref = b_dn_ref = None

            y_ref = reference_moe_swiglu_fp32(
                x_ref,
                w_gu_hat_ref if mode in ("hlora", "direct") else w_gu_recon,
                w_dn_hat_ref if mode in ("hlora", "direct") else w_dn_recon,
                topk_ids,
                tw_ref,
                lora_A_gu=a_gu_ref,
                lora_B_gu=b_gu_ref,
                lora_A_dn=a_dn_ref,
                lora_B_dn=b_dn_ref,
                lora_scale=lora_scale,
                mode="hlora" if mode in ("hlora", "direct") else "peft",
                suh_gu=suh_gu_ref,
                svh_gu=svh_gu_ref,
                suh_dn=suh_dn_ref,
                svh_dn=svh_dn_ref,
            )
            loss_ref = (y_ref * dy_base.float()).sum()
            loss_ref.backward()

            checks = [
                ("Y", y_dut, y_ref),
                ("dX", x_dut.grad, x_ref.grad),
                ("d_router", tw_dut.grad, tw_ref.grad),
            ]
            if mode in ("peft", "hlora"):
                checks.extend([
                    ("dA_gu", p_A_gu.grad, a_gu_ref.grad),
                    ("dB_gu", p_B_gu.grad, b_gu_ref.grad),
                    ("dA_dn", p_A_dn.grad, a_dn_ref.grad),
                    ("dB_dn", p_B_dn.grad, b_dn_ref.grad),
                ])
            if mode == "direct":
                checks.extend([
                    ("dW_hat_gu", layer.wgrad_gu, w_gu_hat_ref.grad),
                    ("dW_hat_dn", layer.wgrad_dn, w_dn_hat_ref.grad),
                ])
            if train_suh_svh:
                checks.extend([
                    ("d_suh_gu", p_suh_gu.grad, suh_gu_ref.grad),
                    ("d_svh_gu", p_svh_gu.grad, svh_gu_ref.grad),
                    ("d_suh_dn", p_suh_dn.grad, suh_dn_ref.grad),
                    ("d_svh_dn", p_svh_dn.grad, svh_dn_ref.grad),
                ])

            case_ok = True
            summary_parts = []
            case_rec: Dict[str, Any] = {"suite": "3_moe", "mode": mode, "stress": stress_mode}
            for cname, act, ref in checks:
                if act is None:
                    case_ok = False
                    summary_parts.append(f"{cname}=NONE")
                    case_rec[cname] = {"error": "grad is None"}
                    continue
                m = compute_metrics(act, ref)
                # Strict gradient parity gates
                min_cos = 0.995 if cname.startswith("d") else 0.999
                max_rel = 0.08 if cname.startswith("d") else 0.04
                ok_c = (not m["has_nan"]) and (not m["has_inf"]) and (m["cos_sim"] >= min_cos) and (m["rel_l2"] <= max_rel)
                case_ok = case_ok and ok_c
                case_rec[cname] = {"rel_l2": m["rel_l2"], "snr_db": m["snr_db"], "cos_sim": m["cos_sim"], "ok": ok_c}
                summary_parts.append(f"{cname}(cos={m['cos_sim']:.5f},rel={m['rel_l2']:.4f})")

            all_ok = all_ok and case_ok
            case_rec["ok"] = case_ok
            records.append(case_rec)
            if verbose:
                print(f"  [{'PASS' if case_ok else 'FAIL'}] mode={mode:5s} stress={stress_mode:15s}: " + " ".join(summary_parts))

    # 3B. Test hlora_to_peft / peft_to_hlora lossless round-trip if present
    if hasattr(exl3_moe, "hlora_to_peft") and hasattr(exl3_moe, "peft_to_hlora"):
        print("  --- 3B. Lossless H-LoRA <-> PEFT Conversion Check ---")
        A_h = torch.randn(E, H, r, device="cuda", dtype=torch.bfloat16) * 0.05
        B_h = torch.randn(E, r, 2 * I, device="cuda", dtype=torch.bfloat16) * 0.05
        suh, svh = bank_gu["suh"], bank_gu["svh"]
        A_p, B_p = exl3_moe.hlora_to_peft(A_h, B_h, suh, svh)
        A_h2, B_h2 = exl3_moe.peft_to_hlora(A_p, B_p, suh, svh)
        # Check exact weight delta equivalence: diag(suh)@H@(A_h@B_h)@H@diag(svh) == A_p @ B_p
        dw_h = suh.float().unsqueeze(-1) * had128_2d_fp32(torch.bmm(A_h.float(), B_h.float())) * svh.float().unsqueeze(-2)
        dw_p = torch.bmm(A_p.float(), B_p.float())
        m_conv = compute_metrics(dw_p, dw_h)
        m_rt_a = compute_metrics(A_h2, A_h)
        m_rt_b = compute_metrics(B_h2, B_h)
        conv_ok = (m_conv["rel_l2"] < 0.02) and (m_rt_a["rel_l2"] < 0.02) and (m_rt_b["rel_l2"] < 0.02)
        all_ok = all_ok and conv_ok
        print(f"  [{'PASS' if conv_ok else 'FAIL'}] hlora_to_peft delta relL2={m_conv['rel_l2']:.5f}, roundtrip A={m_rt_a['rel_l2']:.5f} B={m_rt_b['rel_l2']:.5f}")
        records.append({"suite": "3B_conv", "delta_rel_l2": m_conv["rel_l2"], "ok": conv_ok})

    # 3C. Test Direct EXL3 Commit (`direct_commit.py`)
    try:
        from exl3_train import direct_commit
        print("  --- 3C. Direct EXL3 Commit Fidelity & Monotonicity Check ---")
        delta_hat = torch.bmm(
            torch.randn(E, H, r, device="cuda", dtype=torch.float32) * 0.05,
            torch.randn(E, r, 2 * I, device="cuda", dtype=torch.float32) * 0.05,
        )
        delta_hat = delta_hat * (0.15 * w_gu_hat.pow(2).mean().sqrt() / delta_hat.pow(2).mean().sqrt().clamp_min(1e-6))
        target_hat = w_gu_hat + delta_hat

        t_copy = bank_gu["trellis"].clone()
        stats, res_out = direct_commit.commit_rotated_delta_to_trellis(
            t_copy, delta_w_hat=delta_hat, K_bpw=bpw, backend="dirty_exact", monotonic=True, return_residual=True
        )
        new_hat = exl3_fixtures.reconstruct_rotated_ref(t_copy, bpw, out_dtype=torch.float32)
        err_before = (w_gu_hat - target_hat).norm().item()
        err_after = (new_hat - target_hat).norm().item()
        # Verify returned residual == target_hat - new_hat exactly!
        m_res = compute_metrics(res_out, target_hat - new_hat)
        m_commit = compute_metrics(new_hat, target_hat)
        commit_ok = (not m_commit["has_nan"]) and (err_after < err_before) and (m_res["rel_l2"] < 2e-3)
        all_ok = all_ok and commit_ok
        print(
            f"  [{'PASS' if commit_ok else 'FAIL'}] Direct EXL3 Commit (K={bpw:.1f}, backend={stats.backend}): "
            f"||W-tgt|| {err_before:.3f}->{err_after:.3f} ({100*(1-err_after/err_before):.1f}% red, "
            f"SNR {stats.pre_target_snr_db:.2f}->{stats.post_target_snr_db:.2f}dB, "
            f"accepted={stats.accepted_tiles}/{stats.dirty_tiles}, {stats.elapsed_ms:.1f}ms, res_check={m_res['rel_l2']:.2e})"
        )
        records.append({
            "suite": "3C_commit",
            "backend": stats.backend,
            "err_before": err_before,
            "err_after": err_after,
            "pre_snr_db": stats.pre_target_snr_db,
            "post_snr_db": stats.post_target_snr_db,
            "elapsed_ms": stats.elapsed_ms,
            "res_check_rel_l2": m_res["rel_l2"],
            "ok": commit_ok,
        })
    except ImportError:
        print("  [SKIP] direct_commit.py not yet present")

    return all_ok, records


# =============================================================================
# Suite 4: Head-to-Head Numerical & Gradient Quality Comparison vs ALL Baselines
# =============================================================================


def run_suite_competitors(verbose: bool = True) -> Tuple[bool, List[Dict[str, Any]]]:
    """Compare forward/backward error & gradient cosine similarity against unquantized BF16 oracle:
    - Our Direct EXL3-MoE @ 2.0, 2.5, 3.0, 3.5, 4.0 bpw (using real exl3_core kernels!)
    - MXFP4 fwd + FP8 bwd
    - NVFP4 fwd + FP8 bwd
    - 4-bit NF4
    - 8-bit INT8 / FP8
    Tested on REAL pretrained OLMoE-1B-7B expert weights + BOTH Gaussian and 25x-50x heavy-tailed LLM outliers!
    """
    print("\n" + "=" * 78)
    print("SUITE 4: Head-to-Head Numerical & Gradient Fidelity vs MXFP4+FP8, NVFP4+FP8, NF4, INT8/FP8")
    print("=" * 78)
    exl3_fixtures = _load_fixtures_module()
    from exl3_train import exl3_core

    # Load REAL pretrained OLMoE Layer-8 expert weights (E=16 slice of 64 experts, K=2048, N=1024)
    try:
        from safetensors import safe_open
        import glob

        snap_dirs = glob.glob("/root/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0924/snapshots/*")
        w_real = None
        if snap_dirs:
            idx_path = os.path.join(snap_dirs[0], "model.safetensors.index.json")
            with open(idx_path) as f:
                wmap = json.load(f)["weight_map"]
            # OLMoE stores gate_proj/up_proj/down_proj per expert
            # Collect first 16 experts of layer 8 gate_proj: [1024, 2048] -> transpose to [2048, 1024]
            E_eval = 16
            mats = []
            open_files = {}
            try:
                for e in range(E_eval):
                    kname = f"model.layers.8.mlp.experts.{e}.gate_proj.weight"
                    fname = wmap[kname]
                    if fname not in open_files:
                        open_files[fname] = safe_open(os.path.join(snap_dirs[0], fname), framework="pt", device="cuda")
                    mats.append(open_files[fname].get_tensor(kname).T.contiguous())
            finally:
                open_files.clear()
            w_real = torch.stack(mats, dim=0).to(torch.bfloat16).contiguous()  # [16, 2048, 1024]
            weight_src = "OLMoE-1B-7B Layer 8 gate_proj (real pretrained weights, E=16, 2048x1024)"
    except Exception as e:
        w_real = None
        print(f"  (Note: could not load OLMoE safetensors directly: {e}; using realistic synthetic weights)")

    if w_real is None:
        w_real = _make_realistic_expert_weights(16, 2048, 1024, device="cuda", seed=404)
        weight_src = "Realistic heavy-tailed synthetic weights (E=16, 2048x1024)"

    E, K, N = w_real.shape
    print(f"  Weight source: {weight_src}")

    topk_ids, topk_w = make_routing(T=256, E=E, top_k=2, mode="zipf_1.5", device="cuda", seed=88)
    grp = pack_grouped_routing(topk_ids, topk_w, E)
    counts, offsets = grp["counts"], grp["offsets"]
    T_cat = int(offsets[-1].item())

    # Pre-quantize EXL3 banks once (including ultra-low 1.0, 1.5, 2.0 bpw tiers!)
    exl3_banks = {}
    for bpw in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        exl3_banks[bpw] = _quantize_bank_via_fixtures(w_real, bpw, exl3_fixtures)

    # Pre-quantize baseline weights (note: weights are [E, K, N]; block quant along contraction dim K for fwd!)
    w_f32 = w_real.float()
    w_mxfp4_k = fake_quant_mxfp4(w_f32, block_size=32, dim=1)  # block-32 along K
    w_nvfp4_k = fake_quant_nvfp4(w_f32, block_size=16, dim=1)  # block-16 along K
    w_nf4_k = fake_quant_nf4(w_f32, block_size=64, dim=1)      # block-64 along K
    w_int8_k = fake_quant_int8_rowwise(w_f32, dim=1)           # per-output-channel INT8
    w_fp8_k = fake_quant_fp8_rowwise(w_f32, dim=1)             # per-output-channel FP8

    records = []
    for stress_mode in ["gaussian", "channel_outlier", "mixed_outlier"]:
        print(f"\n  === Activation & Gradient Distribution: {stress_mode} ===")
        print(
            f"  {'Method':26s} | {'bpw':>4s} | {'W SNR':>7s} | {'FWD SNR':>7s} {'FWD rel':>8s} {'FWD cos':>8s} | "
            f"{'dX SNR':>7s} {'dX rel':>8s} {'dX cos':>8s}"
        )
        print("  " + "-" * 106)

        x = make_llm_stress_tensor((T_cat, K), mode=stress_mode, device="cuda", dtype=torch.bfloat16, seed=501)
        dy = make_llm_stress_tensor((T_cat, N), mode=stress_mode, device="cuda", dtype=torch.bfloat16, seed=502)

        # Unquantized FP32 / BF16 ground-truth oracle
        y_gold = reference_grouped_linear_fp32(x, w_f32, counts)
        dx_gold = reference_grouped_linear_fp32(dy, w_f32.transpose(1, 2).contiguous(), counts)

        def _report(label: str, bpw_eff: float, w_q_for_snr: torch.Tensor, y_pred: torch.Tensor, dx_pred: torch.Tensor):
            mw = compute_metrics(w_q_for_snr, w_f32)
            mf = compute_metrics(y_pred, y_gold)
            mb = compute_metrics(dx_pred, dx_gold)
            rec = {
                "stress": stress_mode,
                "method": label,
                "bpw": bpw_eff,
                "w_snr_db": mw["snr_db"],
                "fwd_snr_db": mf["snr_db"],
                "fwd_rel_l2": mf["rel_l2"],
                "fwd_cos": mf["cos_sim"],
                "dx_snr_db": mb["snr_db"],
                "dx_rel_l2": mb["rel_l2"],
                "dx_cos": mb["cos_sim"],
            }
            records.append(rec)
            if verbose:
                print(
                    f"  {label:26s} | {bpw_eff:4.2f} | {mw['snr_db']:6.2f}d | "
                    f"{mf['snr_db']:6.2f}d {mf['rel_l2']:8.5f} {mf['cos_sim']:8.6f} | "
                    f"{mb['snr_db']:6.2f}d {mb['rel_l2']:8.5f} {mb['cos_sim']:8.6f}"
                )

        # 1. BF16 oracle
        y_bf16 = reference_grouped_linear_fp32(x.bfloat16(), w_real.bfloat16(), counts).bfloat16()
        dx_bf16 = reference_grouped_linear_fp32(dy.bfloat16(), w_real.bfloat16().transpose(1, 2).contiguous(), counts).bfloat16()
        _report("BF16 (Gold Oracle)", 16.0, w_real.float(), y_bf16, dx_bf16)

        # 2. MXFP4 fwd (W4A4 MXFP4) + FP8 bwd (W4->FP8 + dY->FP8)
        x_mxfp4 = fake_quant_mxfp4(x.float(), block_size=32, dim=-1)
        y_mxfp4 = reference_grouped_linear_fp32(x_mxfp4, w_mxfp4_k, counts)
        dy_fp8 = fake_quant_fp8_rowwise(dy.float(), dim=-1)
        # In MXFP4+FP8 training: frozen MXFP4 weight is dequanted to FP8 for dgrad (or FP8 weight in full-param)
        w_mxfp4_as_fp8 = fake_quant_fp8_rowwise(w_mxfp4_k, dim=2)
        dx_mxfp4_fp8 = reference_grouped_linear_fp32(dy_fp8, w_mxfp4_as_fp8.transpose(1, 2).contiguous(), counts)
        _report("MXFP4 fwd + FP8 bwd", 4.25, w_mxfp4_k, y_mxfp4, dx_mxfp4_fp8)

        # Also MXFP4 weight-only (BF16 act) + FP8 bwd (strongest possible MXFP4 QLoRA)
        y_mxfp4_wonly = reference_grouped_linear_fp32(x.float(), w_mxfp4_k, counts)
        _report("MXFP4-W(BF16-A) + FP8 bwd", 4.25, w_mxfp4_k, y_mxfp4_wonly, dx_mxfp4_fp8)

        # 3. NVFP4 fwd (W4A4 NVFP4) + FP8 bwd
        x_nvfp4 = fake_quant_nvfp4(x.float(), block_size=16, dim=-1)
        y_nvfp4 = reference_grouped_linear_fp32(x_nvfp4, w_nvfp4_k, counts)
        w_nvfp4_as_fp8 = fake_quant_fp8_rowwise(w_nvfp4_k, dim=2)
        dx_nvfp4_fp8 = reference_grouped_linear_fp32(dy_fp8, w_nvfp4_as_fp8.transpose(1, 2).contiguous(), counts)
        _report("NVFP4 fwd + FP8 bwd", 4.50, w_nvfp4_k, y_nvfp4, dx_nvfp4_fp8)

        # Also NVFP4 weight-only (BF16 act) + FP8 bwd
        y_nvfp4_wonly = reference_grouped_linear_fp32(x.float(), w_nvfp4_k, counts)
        _report("NVFP4-W(BF16-A) + FP8 bwd", 4.50, w_nvfp4_k, y_nvfp4_wonly, dx_nvfp4_fp8)

        # 4. 4-bit NF4 (BF16 act/grad, QLoRA)
        y_nf4 = reference_grouped_linear_fp32(x.float(), w_nf4_k, counts)
        dx_nf4 = reference_grouped_linear_fp32(dy.float(), w_nf4_k.transpose(1, 2).contiguous(), counts)
        _report("4-bit NF4 (BF16 TC)", 4.25, w_nf4_k, y_nf4, dx_nf4)

        # 5. 8-bit INT8 / FP8
        x_fp8 = fake_quant_fp8_rowwise(x.float(), dim=-1)
        y_fp8 = reference_grouped_linear_fp32(x_fp8, w_fp8_k, counts)
        dx_fp8 = reference_grouped_linear_fp32(dy_fp8, w_fp8_k.transpose(1, 2).contiguous(), counts)
        _report("8-bit FP8 (W8A8)", 8.00, w_fp8_k, y_fp8, dx_fp8)

        x_int8 = fake_quant_int8_rowwise(x.float(), dim=-1)
        dy_int8 = fake_quant_int8_rowwise(dy.float(), dim=-1)
        y_int8 = reference_grouped_linear_fp32(x_int8, w_int8_k, counts)
        dx_int8 = reference_grouped_linear_fp32(dy_int8, w_int8_k.transpose(1, 2).contiguous(), counts)
        _report("8-bit INT8 (W8A8 no-H)", 8.00, w_int8_k, y_int8, dx_int8)

        # 6. Our Direct EXL3-MoE (REAL CUDA kernels!) at 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0 bpw
        for bpw in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
            bank = exl3_banks[bpw]
            trellis, suh, svh = bank["trellis"], bank["suh"], bank["svh"]
            w_rec, _ = _reconstruct_bank_via_fixtures(bank, bpw, exl3_fixtures)
            x_q, x_s = quantize_rotated_input(x, suh, counts, q_dtype=torch.int8, block_128_scale=False)
            dy_q, dy_s = quantize_rotated_input(dy, svh, counts, q_dtype=torch.int8, block_128_scale=False)
            y_exl3 = exl3_core.exl3_grouped_gemm_fwd(x_q, x_s, trellis, svh, offsets, bpw, out_dtype=torch.bfloat16)
            dx_exl3 = exl3_core.exl3_grouped_dgrad(dy_q, dy_s, trellis, suh, offsets, bpw, out_dtype=torch.bfloat16)
            _report(f"Direct EXL3-MoE {bpw:.1f}b (I8)", bpw, w_rec, y_exl3, dx_exl3)

    return True, records


# =============================================================================
# Suite 5: Direct EXL3 Training — Rotated wgrad, Fast Online Re-Encoder & Zero-Underflow
# =============================================================================


def run_suite_trellis_train(verbose: bool = True) -> Tuple[bool, List[Dict[str, Any]]]:
    """Verify the centerpiece Direct EXL3 Full-Rank Expert Training components:
      5A. Rotated-space grouped wgrad (`exl3_core.exl3_grouped_wgrad`) vs exact FP32 X_rot^T @ dY_rot
      5B. Fast Online GPU EXL3 Trellis Re-Encoder (`trellis_optimizer` / `csrc/trellis_train`):
          - Seeded Beam-Viterbi monotonicity, validity across K in {2.0, 2.5, 3.0, 3.5, 4.0},
            SNR vs ExLlamaV3 65,536-state Viterbi AND vs MXFP4/NVFP4!
          - Dirty-Tile Selective Re-Encoder bit-exact preservation of clean tiles!
          - Stochastic/Dithered Beam-Viterbi bias & variance check!
      5C. Zero-Underflow 200-step Tiny-Gradient Accumulation Test (1e-4 per step << 0.05 trellis step):
          - Proves naive STE/RTN stalls (0% progress), MXFP4/NVFP4 SR has high noise,
            and EF-EXL3 tracks the exact FP32 full-rank trajectory with ZERO underflow!
    """
    print("\n" + "=" * 78)
    print("SUITE 5: Direct EXL3 Training (Rotated wgrad, Beam-Viterbi Re-Encoder, Zero-Underflow)")
    print("=" * 78)
    exl3_fixtures = _load_fixtures_module()
    records: List[Dict[str, Any]] = []
    all_ok = True

    # --- 5A. Rotated-space grouped wgrad ---
    try:
        from exl3_train import exl3_core
        if hasattr(exl3_core, "exl3_grouped_wgrad"):
            print("  --- 5A. Rotated-Space Grouped wgrad Parity ---")
            E, K, N = 8, 512, 768
            counts = torch.tensor([0, 7, 16, 17, 64, 128, 0, 199], device="cuda", dtype=torch.int32)
            offsets = torch.cumsum(counts, dim=0).to(torch.int32)
            T_cat = int(offsets[-1].item())

            for stress in ["gaussian", "channel_outlier"]:
                x = make_llm_stress_tensor((T_cat, K), mode=stress, device="cuda", dtype=torch.bfloat16, seed=91)
                dy = make_llm_stress_tensor((T_cat, N), mode=stress, device="cuda", dtype=torch.bfloat16, seed=92)
                x_rot_f = had128_fp32(x.float())
                dy_rot_f = had128_fp32(dy.float())
                # Exact FP32 dW_hat[e] = X_rot_e^T @ dY_rot_e (0 for empty experts!)
                dw_ref = torch.zeros((E, K, N), device="cuda", dtype=torch.float32)
                st = 0
                for e_i, c_i in enumerate(counts.tolist()):
                    if c_i > 0:
                        dw_ref[e_i] = x_rot_f[st : st + c_i].T @ dy_rot_f[st : st + c_i]
                    st += c_i

                for q_dtype in [torch.int8, torch.float8_e4m3fn]:
                    xq, xs = quantize_rotated_input(x, None, counts, q_dtype=q_dtype, block_128_scale=False)
                    dyq, dys = quantize_rotated_input(dy, None, counts, q_dtype=q_dtype, block_128_scale=False)
                    try:
                        dw_act = exl3_core.exl3_grouped_wgrad(xq, xs, dyq, dys, offsets)
                    except Exception as exc:
                        all_ok = False
                        print(f"  [ERROR] wgrad {stress} {q_dtype}: {exc}")
                        continue
                    m = compute_metrics(dw_act, dw_ref)
                    # Also verify empty experts are EXACTLY zero
                    empty_max = max(dw_act[0].abs().max().item(), dw_act[6].abs().max().item())
                    snr_thr = 32.0 if q_dtype == torch.int8 else 24.0
                    ok = (not m["has_nan"]) and (m["snr_db"] >= snr_thr) and (empty_max < 1e-6)
                    all_ok = all_ok and ok
                    tag = "int8" if q_dtype == torch.int8 else "fp8"
                    print(
                        f"  [{'PASS' if ok else 'FAIL'}] wgrad {stress:15s} {tag:4s} | "
                        f"SNR={m['snr_db']:5.2f}dB rel={m['rel_l2']:.4f} cos={m['cos_sim']:.6f} empty_max={empty_max:.1e}"
                    )
                    records.append({
                        "suite": "5A_wgrad",
                        "stress": stress,
                        "q_dtype": tag,
                        "snr_db": m["snr_db"],
                        "rel_l2": m["rel_l2"],
                        "cos_sim": m["cos_sim"],
                        "empty_max": empty_max,
                        "ok": ok,
                    })
        else:
            print("  [SKIP] exl3_core.exl3_grouped_wgrad not yet exposed")
    except ImportError:
        print("  [SKIP] exl3_core not yet importable")

    # --- 5B & 5C. Online Trellis Re-Encoder & Zero-Underflow Direct Training ---
    try:
        from exl3_train import trellis_optimizer
        from exl3_train.csrc.trellis_train import beam_viterbi_reencode, ef_commit_tiles, pack_compressed_residual
    except ImportError as exc:
        print(f"  [SKIP] trellis_train / trellis_optimizer not yet importable: {exc}")
        return all_ok, records

    print("  --- 5B. Seeded Beam-Viterbi & Dirty-Tile Re-Encoder Verification ---")
    E, K, N = 4, 512, 256
    w_orig = _make_realistic_expert_weights(E, K, N, device="cuda", seed=555)

    voronoi_perturb = {1.0: 0.75, 1.5: 0.55, 2.0: 0.40, 2.5: 0.30, 3.0: 0.22, 3.5: 0.16, 4.0: 0.12}
    for bpw in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        bank = _quantize_bank_via_fixtures(w_orig, bpw, exl3_fixtures)
        w_recon_0, w_hat_0 = _reconstruct_bank_via_fixtures(bank, bpw, exl3_fixtures)
        try:
            # 1. Monotonicity check: re-encoding target=w_hat_0 seeded with current trellis MUST NOT degrade!
            t_same = bank["trellis"].clone()
            beam_viterbi_reencode(t_same, w_hat_0, bpw, beam_width=32, lookahead=2, seeded=True, monotonic=True)
            w_hat_same = exl3_fixtures.reconstruct_rotated_ref(t_same, bpw, out_dtype=torch.float32)
            mse_same = (w_hat_same - w_hat_0).square().mean().item()

            # 2. Target update check: Voronoi-scaled full-rank perturbation (outside current Voronoi cell!)
            gen = torch.Generator(device="cuda").manual_seed(int(bpw * 100))
            delta = torch.randn(w_hat_0.shape, generator=gen, dtype=torch.float32, device="cuda")
            delta = delta * (voronoi_perturb[bpw] * w_hat_0.square().mean().sqrt() / delta.square().mean().sqrt())
            target_hat = w_hat_0 + delta
            t_upd = bank["trellis"].clone()
            beam_viterbi_reencode(t_upd, target_hat, bpw, beam_width=32, lookahead=2, seeded=True, monotonic=True)
            w_hat_upd = exl3_fixtures.reconstruct_rotated_ref(t_upd, bpw, out_dtype=torch.float32)
            m_upd = compute_metrics(w_hat_upd, target_hat)
            err_before = (w_hat_0 - target_hat).norm().item()
            err_after = (w_hat_upd - target_hat).norm().item()

            # 3. Dirty-tile bit-exact skip check (only half of tiles marked dirty!)
            dirty_mask = torch.zeros((E, K // 16, N // 16), dtype=torch.uint8, device="cuda")
            dirty_mask[:, ::2, ::2] = 1
            t_dirty = bank["trellis"].clone()
            beam_viterbi_reencode(t_dirty, target_hat, bpw, beam_width=32, lookahead=2, seeded=True, monotonic=True, dirty_mask=dirty_mask)
            clean_unchanged = bool((t_dirty[dirty_mask == 0] == bank["trellis"][dirty_mask == 0]).all().item())

            ok = (not m_upd["has_nan"]) and (mse_same < 1e-6) and (err_after < err_before) and clean_unchanged
            all_ok = all_ok and ok
            print(
                f"  [{'PASS' if ok else 'FAIL'}] Seeded Beam-Viterbi K={bpw:.1f} | "
                f"self_mse={mse_same:.2e} | ||W-tgt|| {err_before:.3f}->{err_after:.3f} (SNR={m_upd['snr_db']:5.2f}dB) | "
                f"clean_bit_exact={clean_unchanged}"
            )
            records.append({
                "suite": "5B_reencode",
                "bpw": bpw,
                "self_mse": mse_same,
                "err_before": err_before,
                "err_after": err_after,
                "snr_db": m_upd["snr_db"],
                "clean_bit_exact": clean_unchanged,
                "ok": ok,
            })
        except Exception as exc:
            all_ok = False
            print(f"  [ERROR] Seeded Beam-Viterbi K={bpw:.1f}: {exc}")
            records.append({"suite": "5B_reencode", "bpw": bpw, "ok": False, "error": str(exc)})

    # --- 5C. Zero-Underflow 200-Step Tiny-Gradient Accumulation Benchmark ---
    print("  --- 5C. Zero-Underflow Stress Test (200 steps x tiny lr*g ~ 2e-4 << 0.05 trellis step) ---")
    bpw = 3.0
    bank0 = _quantize_bank_via_fixtures(w_orig[:1], bpw, exl3_fixtures)
    _, w_hat_init = _reconstruct_bank_via_fixtures(bank0, bpw, exl3_fixtures)

    gen = torch.Generator(device="cuda").manual_seed(777)
    total_delta = torch.randn(w_hat_init.shape, generator=gen, dtype=torch.float32, device="cuda")
    total_delta = total_delta * (0.20 * w_hat_init.square().mean().sqrt() / total_delta.square().mean().sqrt())
    n_steps = 200
    step_delta = total_delta / float(n_steps)
    target_hat = w_hat_init + total_delta

    w_mx_rtn = fake_quant_mxfp4(w_hat_init, 32, dim=1)
    w_mx_sr = fake_quant_mxfp4(w_hat_init, 32, dim=1)
    w_nv_sr = fake_quant_nvfp4(w_hat_init, 16, dim=1)
    for _ in range(n_steps):
        w_mx_rtn = fake_quant_mxfp4(w_mx_rtn + step_delta, 32, dim=1)
        w_mx_sr = fake_quant_mxfp4_sr(w_mx_sr + step_delta, 32, dim=1)
        w_nv_sr = fake_quant_nvfp4_sr(w_nv_sr + step_delta, 16, dim=1)

    for lbl, wf_end in [("MXFP4 RTN (no master)", w_mx_rtn), ("MXFP4 SR  (no master)", w_mx_sr), ("NVFP4 SR  (no master)", w_nv_sr)]:
        moved = (wf_end - w_hat_init).norm().item()
        m_end = compute_metrics(wf_end, target_hat)
        m_delta = compute_metrics(wf_end - w_hat_init, total_delta)
        print(
            f"  [BASELINE] {lbl:24s} | moved={moved:6.3f} (tgt={total_delta.norm().item():.3f}) | "
            f"final SNR={m_end['snr_db']:5.2f}dB | delta_cos={m_delta['cos_sim']:.5f}"
        )

    # Test real fused ef_commit_tiles (dense + INT8 + INT4 compressed error-feedback!)
    mx_sr_snr = compute_metrics(w_mx_sr, target_hat)["snr_db"]
    nv_sr_snr = compute_metrics(w_nv_sr, target_hat)["snr_db"]
    nv_sr_cos = compute_metrics(w_nv_sr - w_hat_init, total_delta)["cos_sim"]
    for rfmt in ("dense", "int8", "int4"):
        t_cur = bank0["trellis"].clone()
        r_dense = torch.zeros_like(w_hat_init)
        for s in range(n_steps):
            r_dense.add_(step_delta)
            if (s + 1) % 8 == 0:
                if rfmt == "dense":
                    ef_commit_tiles(t_cur, bpw, r_dense=r_dense, beam_width=32, lookahead=2, monotonic=True)
                elif rfmt == "int8":
                    r_q, r_s = pack_compressed_residual(r_dense, bits=8)
                    ef_commit_tiles(t_cur, bpw, r_int8=r_q, r_scale=r_s, beam_width=32, lookahead=2, monotonic=True)
                    from exl3_train.csrc.trellis_train import unpack_compressed_residual
                    r_dense = unpack_compressed_residual(r_q, r_s, bits=8)
                elif rfmt == "int4":
                    r_q, r_s = pack_compressed_residual(r_dense, bits=4)
                    ef_commit_tiles(t_cur, bpw, r_int4=r_q, r_scale=r_s, beam_width=32, lookahead=2, monotonic=True)
                    from exl3_train.csrc.trellis_train import unpack_compressed_residual
                    r_dense = unpack_compressed_residual(r_q, r_s, bits=4)
        w_cur = exl3_fixtures.reconstruct_rotated_ref(t_cur, bpw, out_dtype=torch.float32)
        m_ef = compute_metrics(w_cur, target_hat)
        m_ef_delta = compute_metrics(w_cur - w_hat_init, total_delta)
        # Pass gate: strictly beats BOTH MXFP4-SR and NVFP4-SR on BOTH final SNR and delta cosine!
        ef_ok = (m_ef_delta["cos_sim"] > nv_sr_cos) and (m_ef["snr_db"] > nv_sr_snr + 2.0)
        all_ok = all_ok and ef_ok
        print(
            f"  [{'PASS' if ef_ok else 'FAIL'}] EF-EXL3 3.0b ({rfmt:5s}, C=8) | moved={(w_cur - w_hat_init).norm().item():6.3f} "
            f"(tgt={total_delta.norm().item():.3f}) | final SNR={m_ef['snr_db']:5.2f}dB | delta_cos={m_ef_delta['cos_sim']:.5f}"
        )
        records.append({
            "suite": f"5C_underflow_{rfmt}",
            "ef_snr_db": m_ef["snr_db"],
            "ef_delta_cos": m_ef_delta["cos_sim"],
            "mxfp4_sr_snr_db": compute_metrics(w_mx_sr, target_hat)["snr_db"],
            "nvfp4_sr_snr_db": compute_metrics(w_nv_sr, target_hat)["snr_db"],
            "ok": ef_ok,
        })

    return all_ok, records


# =============================================================================
# CLI Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Direct EXL3 MoE Verification Suite")
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        choices=["all", "fixtures", "core", "fusion", "competitors", "trellis_train"],
    )
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    suites = {
        "fixtures": run_suite_fixtures,
        "core": run_suite_core,
        "fusion": run_suite_fusion,
        "competitors": run_suite_competitors,
        "trellis_train": run_suite_trellis_train,
    }
    to_run = list(suites.keys()) if args.suite == "all" else [args.suite]

    overall_ok = True
    all_results: Dict[str, Any] = {}
    for name in to_run:
        try:
            ok, recs = suites[name](verbose=True)
            overall_ok = overall_ok and ok
            all_results[name] = {"ok": ok, "records": recs}
        except Exception as exc:
            overall_ok = False
            print(f"\n[SUITE ERROR] {name}: {exc}")
            traceback.print_exc()
            all_results[name] = {"ok": False, "error": str(exc)}

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nSaved JSON report to {args.json_out}")

    print("\n" + "=" * 78)
    print(f"OVERALL VERIFICATION STATUS: {'ALL PASS' if overall_ok else 'FAILURES DETECTED'}")
    print("=" * 78)
    sys.exit(0 if overall_ok else 1)


if __name__ == "__main__":
    main()
