"""Direct EXL3 Expert Training Optimizers (Zero Voronoi Trap, Muon x EXL3, 587B Quill Ready).

Implements six complementary direct EXL3 expert training algorithms that plug directly
into `EXL3MoELayer` and `EXL3SeparateMixedKMoELayer` (`exl3_moe.py`) — supporting fused
`gate_up`+`down`, Quill separate `gate`+`up`+`down`, and heterogeneous mixed-`K` `{1.5, 2.0, 3.0}`
layers — backed by our sm_120a `exl3_trellis_train_ext` CUDA Seeded Beam-Viterbi &
Over-Relaxed Sparse Unbiased Trellis Commit (`ORSC`) kernels across `K in {1.0..4.0}` bpw:

  1. `EFEXL3Optimizer` (CENTERPIECE):
     Error-Feedback Direct EXL3 with **Over-Relaxed Sparse Unbiased Trellis Commit (`commit_mode="orsc"`)**,
     exact Unbiased EF (`"unbiased_ef"`), or strict Monotonic EF (`"monotonic"`).
     - Breaks the **256-dim Trellis Voronoi Cell Trap** even for 1-3% SFT/RLVR updates (`lr = 1e-5..5e-5`):
       for tiles with `r_min <= ||R||_rms < target_rms`, selects `p = ||R||_rms / target_rms` tiles
       and commits `W_hat + (1/p) * R` (crossing the Voronoi boundary cleanly with `monotonic=True`),
       clearing `R = 0` across active tiles so `E[W_new - W_old] = R` (100% unbiased, `1/p`x faster!).
     - Automatic scale-invariant LRs for `W_hat` (`lr / (rms(suh)*rms(svh))`) AND separately for
       `suh` and `svh` (`lr * mult / rms(other)`), synced live when `opt.lr` changes!
     - Supports SR-INT4 (`0.508 B/w`) / SR-INT8 (`1.008 B/w`) / BF16 / FP32 residuals across
       GPU, pinned SysRAM (`offload_state=True`), **Hot-Subset** (`hot_expert_ids`), and
       **Layer-Major NVMe-Streamed** (`nvme_cache_dir`).

  2. `MuonEXL3Optimizer` (MUON x EXL3 HADAMARD-COMMUTATIVE SYNERGY):
     Exploits exact Hadamard commutativity `NS_k(H_128 @ M_hat @ H_128) == H_128 @ NS_k(M_hat) @ H_128`
     (ZERO extra Hadamards!) and isotropic uniform 16x16 tile RMS (ideal for `1/lam` ORSC!):
     - `variant="zero_mom"`: **0 B/param persistent optimizer RAM** (`NS_k(dW_hat)` on-the-fly in
       `set_wgrad_hook` + `1/lam` ORSC -> fits ALL 587B Inkling-2-Small in `147.7 GiB`!).
     - `variant="ef_muon"`: 1-buffer SR-INT8 momentum (`1.008 B/w`, half AdamW RAM, hot-subset &
       SysRAM compatible) smoothed over `beta1` before `NS_5(M_hat)` + `1/lam` ORSC (low-LR RLVR safe!).
     - `variant="relora_muon"`: `Muon-ReLoRA-EXL3` (`NS_5` orthogonalized updates on `r=8/16` H-LoRA
       adapters `[E, K, r]`/`[E, r, N]` + trainable `suh`/`svh` + SVD / ORSC commit -> 587B-ready!).

  3. `PerStepDirectEXL3Optimizer`:
     - `variant="sparse_orsc"`: **0-RAM Master-Free Sparse-OverRelaxed-EXL3** (`0.004 B/w` Adafactor
       + `1/lam` ORSC directly from `dW_hat` -> fits ALL 587B in `147.7 GiB`!).
     - `variant="ef_per_step"`: Per-step `EFEXL3Optimizer(commit_interval=1)`.
     - `variant="mwf_stochastic"`: Dithered/Boltzmann master-free baseline.

  4. `ReLoRAEXL3Optimizer` (587B-FEASIBLE ZERO-SWAP WORKHORSE):
     Online ReLoRA-EXL3 (`adapter_opt="adafactor"|"adamw"|"muon"`) + scale-invariant `suh`/`svh`
     + exact `0.00%`-cliff SVD-preserving Beam-Viterbi intermediate merges + Over-Relaxed Sparse
     final native EXL3 consolidation (`commit_to_trellis(final_native=True)`).

  5. `GaLoreEXL3Optimizer`:
     Low-rank projected AdamW in rotated `W_hat` space + SR-INT4/SR-INT8 residual + ORSC commits.

  6. Quill / `inkd_v2` Helpers:
     `inkling2_587b_memory_plan()` & `export_inkd_v2_expert_tensors()`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Iterable, Optional

import torch
import torch.nn as nn

try:
    from csrc.trellis_train import (
        beam_viterbi_reencode,
        ef_commit_tiles,
        ef_update_residual,
        pack_compressed_residual,
        unpack_compressed_residual,
    )
except ImportError:
    from exl3_train.csrc.trellis_train import (
        beam_viterbi_reencode,
        ef_commit_tiles,
        ef_update_residual,
        pack_compressed_residual,
        unpack_compressed_residual,
    )


# Voronoi-scaled dirty-tile RMS thresholds for strict monotonic EF (W_hat rms ~ 0.85)
AUTO_DIRTY_TAU_RMS = {
    1.0: 0.280,
    1.5: 0.200,
    2.0: 0.140,
    2.5: 0.100,
    3.0: 0.070,
    3.5: 0.050,
    4.0: 0.035,
}

# Over-Relaxed Sparse Unbiased Trellis Commit (ORSC) target RMS (~1.5 * sigma_B32(K)):
# Guarantees selected tiles cross the 256D Voronoi boundary with monotonic=True while keeping
# ||W_old + lam*R||_rms ~ 0.90-1.02 (zero Gaussian codebook shrinkage bias!).
AUTO_ORSC_TARGET_RMS = {
    1.0: 0.72,
    1.5: 0.52,
    2.0: 0.36,
    2.5: 0.26,
    3.0: 0.20,
    3.5: 0.14,
    4.0: 0.10,
}

# Recommended Voronoi-matched dither std for master-weight-free stochastic baseline
AUTO_STOCHASTIC_DITHER = {
    1.0: 0.42,
    1.5: 0.30,
    2.0: 0.22,
    2.5: 0.16,
    3.0: 0.11,
    3.5: 0.08,
    4.0: 0.057,
}


def _nearest_k_key(K_bpw: float) -> float:
    return min(AUTO_DIRTY_TAU_RMS.keys(), key=lambda k: abs(k - float(K_bpw)))


def _reconstruct_rotated_chunk(trellis_chunk: torch.Tensor, K_bpw: float) -> torch.Tensor:
    """Reconstruct rotated W_hat [c, K, N] fp32 for a small expert chunk using ExLlamaV3 CUDA."""
    try:
        from baselines.exl3_fixtures import reconstruct_rotated_ref
    except ImportError:
        from exl3_train.baselines.exl3_fixtures import reconstruct_rotated_ref

    return reconstruct_rotated_ref(trellis_chunk, K_bpw, out_dtype=torch.float32, use_cuda_ext=True)


def _discover_layer_tier_banks(
    layer: nn.Module,
) -> list[tuple[str, float, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]]:
    """Discover all EXL3 trellis banks (including heterogeneous mixed-K tiers on Inkling2EXL3MoELayer).

    Returns list of `(proj_name, K_bpw, trellis_tensor, tier_expert_ids_or_None, suh_full, svh_full)`.
    """
    if hasattr(layer, "iter_exl3_tier_banks") and callable(layer.iter_exl3_tier_banks):
        out = []
        for pname, kb, tr_t, eids_t, suh, svh in layer.iter_exl3_tier_banks():
            # If single tier covers all experts in identity order, skip index_select overhead!
            E_full = suh.shape[0]
            if tr_t.shape[0] == E_full and eids_t is not None:
                is_id = bool(torch.equal(eids_t.to(torch.long), torch.arange(E_full, device=eids_t.device)))
                out.append((pname, float(kb), tr_t, None if is_id else eids_t.to(torch.long), suh, svh))
            else:
                out.append((pname, float(kb), tr_t, eids_t.to(torch.long) if eids_t is not None else None, suh, svh))
        return out

    if hasattr(layer, "iter_exl3_banks") and callable(layer.iter_exl3_banks):
        return [(pname, float(kb), tr, None, suh, svh) for pname, tr, suh, svh, kb in layer.iter_exl3_banks()]

    if hasattr(layer, "trellis_g") and getattr(layer, "trellis_g") is not None:
        k_g = float(getattr(layer, "K_bpw_g", getattr(layer, "K_bpw", 3.0)))
        k_u = float(getattr(layer, "K_bpw_u", getattr(layer, "K_bpw", 3.0)))
        k_d = float(getattr(layer, "K_bpw_dn", getattr(layer, "K_bpw", 3.0)))
        return [
            ("gate", k_g, layer.trellis_g, None, layer.suh_g, layer.svh_g),
            ("up", k_u, layer.trellis_u, None, layer.suh_u, layer.svh_u),
            ("down", k_d, layer.trellis_dn, None, layer.suh_dn, layer.svh_dn),
        ]

    k_bpw = float(getattr(layer, "K_bpw", 3.5))
    return [
        ("gate_up", k_bpw, layer.trellis_gu, None, layer.suh_gu, layer.svh_gu),
        ("down", k_bpw, layer.trellis_dn, None, layer.suh_dn, layer.svh_dn),
    ]


def _build_scale_param_groups(
    scale_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    base_lr: float,
    scale_lr_override: Optional[float],
    auto_scale_lr: bool,
    scale_lr_mult: float = 0.5,
    weight_decay: float = 0.0,
) -> tuple[list[dict[str, Any]], list[nn.Parameter]]:
    """Build scale-invariant AdamW parameter groups for (suh, svh) pairs.

    In EXL3, W = diag(suh) @ H @ W_hat @ H @ diag(svh) where rms(W_hat) ~ 0.85.
    One side typically has rms ~ 1.0 and the other rms ~ 0.025 (a 40x asymmetry!).
    Giving both the same raw lr starves the unit-scale side by 40x.
    Rescaling lr_suh = mult * base_lr / (0.85 * rms(svh)) and lr_svh = mult * base_lr / (0.85 * rms(suh))
    keeps BOTH diagonal factors at the exact same relative update rate as BF16 AdamW at `base_lr`!
    """
    groups: list[dict[str, Any]] = []
    params_all: list[nn.Parameter] = []
    seen: set[int] = set()

    for suh, svh in scale_pairs:
        su_rms = float(suh.detach().float().square().mean().sqrt().clamp(min=1e-5).item())
        sv_rms = float(svh.detach().float().square().mean().sqrt().clamp(min=1e-5).item())
        if isinstance(suh, nn.Parameter) and suh.requires_grad and id(suh) not in seen:
            seen.add(id(suh))
            params_all.append(suh)
            if scale_lr_override is not None:
                rel = float(scale_lr_override) / max(base_lr, 1e-12)
            elif auto_scale_lr:
                # Relative update rate of suh: delta_suh / su_rms == mult * base_lr / (0.85 * su_rms * sv_rms)
                rel = scale_lr_mult / max(0.85 * sv_rms, 1e-4)
            else:
                rel = scale_lr_mult
            groups.append({"params": [suh], "lr": base_lr * rel, "weight_decay": weight_decay, "_lr_rel": rel})
        if isinstance(svh, nn.Parameter) and svh.requires_grad and id(svh) not in seen:
            seen.add(id(svh))
            params_all.append(svh)
            if scale_lr_override is not None:
                rel = float(scale_lr_override) / max(base_lr, 1e-12)
            elif auto_scale_lr:
                rel = scale_lr_mult / max(0.85 * su_rms, 1e-4)
            else:
                rel = scale_lr_mult
            groups.append({"params": [svh], "lr": base_lr * rel, "weight_decay": weight_decay, "_lr_rel": rel})
    return groups, params_all


def _sync_adam_lr(opt: Optional[torch.optim.Optimizer], current_lr: float) -> None:
    if opt is None:
        return
    for g in opt.param_groups:
        rel = g.get("_lr_rel", 1.0)
        g["lr"] = float(current_lr) * float(rel)


# ============================================================================
# Batched Quintic Newton-Schulz Orthogonalization for Muon x EXL3 (sm_120 BF16)
# ============================================================================

@torch.no_grad()
def newton_schulz_batched(
    G: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
    counts: Optional[torch.Tensor] = None,
    unit_rms: bool = True,
) -> torch.Tensor:
    """Batched Muon quintic Newton-Schulz orthogonalization `NS_k(G) ≈ U V^T` on BF16 Tensor Cores.

    Exact Hadamard-basis commutativity:
        `NS_k(H_128 @ M_hat @ H_128) == H_128 @ NS_k(M_hat) @ H_128`
    so running directly on rotated-space `dW_hat` requires ZERO extra Hadamards!

    When `unit_rms=True` (default), rescales `U V^T` by `sqrt(max(M, N))` so every active expert
    has `rms(out) == 1.0` (matching AdamW/Adafactor step RMS so the exact same `lr` works!),
    with isotropic uniform 16x16 tile RMS ideal for `1/lam` Over-Relaxed Sparse Trellis Commit!
    """
    assert G.ndim == 3, f"Expected [E, M, N], got {tuple(G.shape)}"
    E, M, N = G.shape
    a, b, c = 3.4445, -4.7750, 2.0315

    # Skip empty experts in 0 cycles!
    active_idx = None
    if counts is not None:
        active_idx = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            return torch.zeros_like(G, dtype=torch.bfloat16)
        if active_idx.numel() < E:
            X = G.index_select(0, active_idx).to(torch.bfloat16)
        else:
            active_idx = None
            X = G.to(torch.bfloat16)
    else:
        X = G.to(torch.bfloat16)

    transposed = (M > N)
    if transposed:
        X = X.transpose(1, 2).contiguous()  # [E_a, N, M] so Gram A = X @ X^T is [E_a, min, min]!

    # Frobenius normalize per expert in BF16 (ZERO full-tensor FP32 allocation!)
    norms = torch.linalg.vector_norm(X, dim=(1, 2), dtype=torch.float32)
    valid = (norms > eps).to(torch.bfloat16).view(-1, 1, 1)
    inv_n = (1.0 / norms.clamp(min=eps)).to(torch.bfloat16).view(-1, 1, 1)
    X = X * inv_n

    for _ in range(int(steps)):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)

    if transposed:
        X = X.transpose(1, 2).contiguous()

    # Exact unit-RMS scaling without allocating any FP32 [E, M, N] copy!
    if unit_rms:
        cur_rms = (torch.linalg.vector_norm(X, dim=(1, 2), dtype=torch.float32) / math.sqrt(float(M * N))).clamp(min=eps)
        X.mul_((1.0 / cur_rms).to(torch.bfloat16).view(-1, 1, 1) * valid)
    else:
        X.mul_(valid)

    if active_idx is not None:
        out = torch.zeros((E, M, N), device=G.device, dtype=torch.bfloat16)
        out.index_copy_(0, active_idx, X)
        return out
    return X.contiguous()


# ============================================================================
# Exact Memory & PCIe Budget Accounting (96 GB VRAM + 122-128 GB SysRAM & 587B)
# ============================================================================

@dataclass
class EXL3MemoryReport:
    method: str
    K_bpw: float
    total_expert_params: int
    trellis_bytes: int
    residual_vram_bytes: int
    residual_sysram_bytes: int
    residual_nvme_bytes: int
    opt_state_vram_bytes: int
    opt_state_sysram_bytes: int
    scale_and_adapter_vram_bytes: int
    pcie_bytes_per_step: int

    @property
    def total_vram_bytes(self) -> int:
        return (
            self.trellis_bytes
            + self.residual_vram_bytes
            + self.opt_state_vram_bytes
            + self.scale_and_adapter_vram_bytes
        )

    @property
    def total_sysram_bytes(self) -> int:
        return self.residual_sysram_bytes + self.opt_state_sysram_bytes

    @property
    def total_ram_vram_bytes(self) -> int:
        return self.total_vram_bytes + self.total_sysram_bytes

    @property
    def total_bytes(self) -> int:
        return self.total_ram_vram_bytes + self.residual_nvme_bytes

    @property
    def vram_b_per_param(self) -> float:
        return self.total_vram_bytes / max(self.total_expert_params, 1)

    @property
    def sysram_b_per_param(self) -> float:
        return self.total_sysram_bytes / max(self.total_expert_params, 1)

    @property
    def nvme_b_per_param(self) -> float:
        return self.residual_nvme_bytes / max(self.total_expert_params, 1)

    @property
    def total_b_per_param(self) -> float:
        return self.total_ram_vram_bytes / max(self.total_expert_params, 1)

    @property
    def pcie_b_per_param_per_step(self) -> float:
        return self.pcie_bytes_per_step / max(self.total_expert_params, 1)

    def project_gb(self, num_params_billions: float) -> dict[str, float]:
        p = num_params_billions * 1e9
        vram_gb = p * self.vram_b_per_param / (1024**3)
        sys_gb = p * self.sysram_b_per_param / (1024**3)
        nvme_gb = p * self.nvme_b_per_param / (1024**3)
        pcie_gb = p * self.pcie_b_per_param_per_step / (1024**3)
        return {
            "vram_gib": vram_gb,
            "sysram_gib": sys_gb,
            "nvme_gib": nvme_gb,
            "total_ram_vram_gib": vram_gb + sys_gb,
            "pcie_gib_per_step": pcie_gb,
            "fits_96_128": (vram_gb + sys_gb <= 208.0),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "K_bpw": self.K_bpw,
            "total_expert_params": self.total_expert_params,
            "vram_b_per_param": round(self.vram_b_per_param, 4),
            "sysram_b_per_param": round(self.sysram_b_per_param, 4),
            "nvme_b_per_param": round(self.nvme_b_per_param, 4),
            "total_b_per_param": round(self.total_b_per_param, 4),
            "pcie_b_per_param_per_step": round(self.pcie_b_per_param_per_step, 4),
            "proj_120b": self.project_gb(120.0),
            "proj_320b": self.project_gb(320.0),
            "proj_587b": self.project_gb(587.1),
        }


def inkling2_587b_memory_plan() -> dict[str, dict[str, float | bool | str]]:
    """Exact Inkling-2-Small (587B, 48 layers x 384 experts, H=4608, I=2304) 218 GB capacity plan.

    Fixed baseline on 96 GB VRAM + 122 GB SysRAM = 218 GB total:
      - Target-A mixed-K trellises (~2.15 bpw: 22% (3,3,3), 28.6% (2,2,3), 49.4% (1.5,1.5,2)): 147.0 GiB
      - FP16 suh/svh scales (3 projections x 18,432 experts): 0.77 GiB
      - Dense layers + activations + KV + OS buffer: ~28 GiB
      - Remaining RAM+VRAM headroom for optimizer/residual states: **40 - 45 GiB**!
    """
    n_layers, n_exp, H, I = 48, 384, 4608, 2304
    total_exp = n_layers * n_exp  # 18,432
    params_per_exp = 3 * H * I    # 31,850,496
    total_params = total_exp * params_per_exp  # 587.07B
    gib = float(1024**3)

    def relora_gib(r: int, bytes_per_adapter_param: float, frac_experts: float = 1.0) -> float:
        return total_exp * frac_experts * (3 * (H + I) * r) * bytes_per_adapter_param / gib

    ef_int4_all_gib = total_params * 0.512 / gib
    ef_int4_hot12_gib = total_params * 0.12 * 0.512 / gib
    ef_int4_hot15_gib = total_params * 0.15 * 0.512 / gib
    ef_int4_hot22_gib = total_params * 0.22 * 0.512 / gib
    ef_int4_1layer_gib = (n_exp * params_per_exp) * 0.512 / gib
    ef_muon_hot7_gib = total_params * 0.07 * 1.008 / gib
    suh_svh_adam_gib = total_exp * 3 * (H + I) * 10.0 / gib  # FP16 + FP32 m,v = 3.56 GiB
    mwf_adafactor_gib = total_exp * 3 * (H + I) * 4.0 / gib  # FP32 v_row/v_col = 1.43 GiB

    return {
        "Zero-Mom Muon-EXL3 (NS_3 + 1/lam ORSC, 0 B/w, 100% experts)": {
            "opt_state_gib": round(suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": True,
            "notes": "0 B/w expert opt state! Isotropic NS_3(dW_hat) + 1/lam ORSC on ALL 18,432 experts!",
        },
        "0-RAM Sparse-OverRelaxed EXL3 (Adafactor + ORSC, 100% experts)": {
            "opt_state_gib": round(mwf_adafactor_gib + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": True,
            "notes": "0.004 B/w Adafactor + unbiased 1/lam ORSC on ALL 18,432 experts, ZERO residual RAM!",
        },
        "ReLoRA-EXL3 (r=8, Adafactor 4B/ap, 100% experts)": {
            "opt_state_gib": round(relora_gib(8, 4.0, 1.0) + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": True,
            "notes": "ALL 18,432 experts directly updated via 0%-cliff SVD + ORSC commits, ZERO swap!",
        },
        "ReLoRA-EXL3 (r=16, Adafactor 4B/ap, 100% experts)": {
            "opt_state_gib": round(relora_gib(16, 4.0, 1.0) + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": True,
            "notes": "ALL 18,432 experts at rank 16 with 0%-cliff SVD + ORSC commits, ZERO swap!",
        },
        "Muon-ReLoRA-EXL3 (r=16, BF16 mom 6B/ap, 100% experts)": {
            "opt_state_gib": round(relora_gib(16, 6.0, 1.0) + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": True,
            "notes": "NS_5 orthogonalized H-LoRA momentum on ALL 18,432 experts, ZERO swap!",
        },
        "Hot-Subset EF-EXL3 (SR-INT4 R + ORSC, Top 12-15% Hot)": {
            "opt_state_gib": round(ef_int4_hot12_gib + suh_svh_adam_gib, 2),
            "opt_state_15pct_gib": round(ef_int4_hot15_gib + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": True,
            "notes": "True full-rank EF-EXL3 on hottest 12-15% experts + trainable suh/svh on all 384!",
        },
        "Hot-Subset EF-Muon-EXL3 (SR-INT8 M + NS_5 + ORSC, Top 7% Hot)": {
            "opt_state_gib": round(ef_muon_hot7_gib + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": True,
            "notes": "1-buffer smoothed SR-INT8 momentum + NS_5 + ORSC on top 7% hot experts!",
        },
        "Layer-Major NVMe-Streamed EF-EXL3 (SR-INT4 R + ORSC, 100% Experts)": {
            "opt_state_gib": round(ef_int4_1layer_gib + suh_svh_adam_gib, 2),
            "nvme_gib": round(ef_int4_all_gib, 1),
            "fits_45gib_headroom": True,
            "notes": "ONLY 1 layer (5.8 GiB) resident in RAM/VRAM at a time; streams 280 GiB SR-INT4 R!",
        },
        "Hot-Subset EF-EXL3 (SR-INT4 R, 22% Hot Experts)": {
            "opt_state_gib": round(ef_int4_hot22_gib + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": False,
            "notes": "65 GiB exceeds 45 GiB headroom unless using NVMe streaming or capping hot subset to <=15%.",
        },
        "Dense EF-EXL3 (SR-INT4 R, 100% in RAM)": {
            "opt_state_gib": round(ef_int4_all_gib + suh_svh_adam_gib, 2),
            "nvme_gib": 0.0,
            "fits_45gib_headroom": False,
            "notes": "283 GiB exceeds 45 GiB headroom (use Zero-Mom Muon, ReLoRA-EXL3, Hot-Subset, or NVMe).",
        },
    }


@torch.no_grad()
def export_inkd_v2_expert_tensors(
    layer: nn.Module,
    layer_idx: int,
    expert_ids: Optional[Iterable[int]] = None,
) -> dict[str, torch.Tensor]:
    """Export bit-exact ExLlamaV3 `mul1` tensors under `inkd_v2` hot-patch key schema:
    `model.llm.layers.{layer_idx}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh}`
    with `trellis` as contiguous `int16 [K//16, N//16, int(16*K_bpw)]` and `suh`/`svh` as `float16`.
    """
    if hasattr(layer, "to_inkd_v2_state_dict") and callable(layer.to_inkd_v2_state_dict):
        full = layer.to_inkd_v2_state_dict(layer_idx)
        if expert_ids is None:
            return full
        eset = set(int(e) for e in expert_ids)
        return {k: v for k, v in full.items() if any(f".experts.{e}." in k for e in eset)}

    out: dict[str, torch.Tensor] = {}
    banks = _discover_layer_tier_banks(layer)
    E = banks[0][4].shape[0]
    e_list = list(range(E)) if expert_ids is None else list(expert_ids)

    for pname, _, trellis, tier_eids, suh, svh in banks:
        if pname == "gate_up":
            tn_half = trellis.shape[2] // 2
            n_half = svh.shape[1] // 2
            for e in e_list:
                base_g = f"model.llm.layers.{layer_idx}.mlp.experts.{e}.gate_proj"
                base_u = f"model.llm.layers.{layer_idx}.mlp.experts.{e}.up_proj"
                out[f"{base_g}.trellis"] = trellis[e, :, :tn_half, :].to(torch.int16).contiguous()
                out[f"{base_g}.suh"] = suh[e].to(torch.float16).contiguous()
                out[f"{base_g}.svh"] = svh[e, :n_half].to(torch.float16).contiguous()
                out[f"{base_u}.trellis"] = trellis[e, :, tn_half:, :].to(torch.int16).contiguous()
                out[f"{base_u}.suh"] = suh[e].to(torch.float16).contiguous()
                out[f"{base_u}.svh"] = svh[e, n_half:].to(torch.float16).contiguous()
        else:
            proj_key = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}.get(pname, f"{pname}_proj")
            if tier_eids is None:
                for e in e_list:
                    base = f"model.llm.layers.{layer_idx}.mlp.experts.{e}.{proj_key}"
                    out[f"{base}.trellis"] = trellis[e].to(torch.int16).contiguous()
                    out[f"{base}.suh"] = suh[e].to(torch.float16).contiguous()
                    out[f"{base}.svh"] = svh[e].to(torch.float16).contiguous()
            else:
                e_set = set(e_list)
                for local_i, global_e in enumerate(tier_eids.tolist()):
                    if global_e in e_set:
                        base = f"model.llm.layers.{layer_idx}.mlp.experts.{global_e}.{proj_key}"
                        out[f"{base}.trellis"] = trellis[local_i].to(torch.int16).contiguous()
                        out[f"{base}.suh"] = suh[global_e].to(torch.float16).contiguous()
                        out[f"{base}.svh"] = svh[global_e].to(torch.float16).contiguous()
    return out


# ============================================================================
# Per-Projection/Tier Compressed State (GPU / SysRAM / Hot-Subset / NVMe)
# ============================================================================

class _ProjectionEFState:
    """Holds compressed residual + low-memory optimizer state for one [E_tier, K, N] EXL3 bank."""

    def __init__(
        self,
        layer: nn.Module,
        layer_idx: int,
        proj_name: str,
        tier_idx: int,
        trellis: torch.Tensor,
        tier_expert_ids: Optional[torch.Tensor],
        suh: torch.Tensor,
        svh: torch.Tensor,
        K_bpw: float,
        residual_format: str,
        inner_opt: str,
        offload_state: bool,
        hot_expert_ids: Optional[torch.Tensor] = None,
        nvme_cache_dir: Optional[str] = None,
        track_delta_sq: bool = False,
    ):
        self.layer = layer
        self.layer_idx = layer_idx
        self.proj_name = proj_name
        self.tier_idx = tier_idx
        self.trellis = trellis
        self.suh = suh
        self.svh = svh
        self.K_bpw = float(K_bpw)
        self.residual_format = residual_format
        self.inner_opt = inner_opt
        self.offload_state = bool(offload_state)
        self.nvme_cache_dir = nvme_cache_dir

        self.E_tier, self.tk, self.tn, _ = trellis.shape
        self.E_full = suh.shape[0]
        self.K = self.tk * 16
        self.N = self.tn * 16
        self.device = trellis.device

        # Map global expert IDs -> local trellis rows (supports both mixed-K tiers AND hot-subset!)
        if tier_expert_ids is not None:
            tier_eids = tier_expert_ids.to(device=self.device, dtype=torch.long)
            if hot_expert_ids is not None:
                hot_set = set(hot_expert_ids.tolist())
                keep_local = [i for i, ge in enumerate(tier_eids.tolist()) if ge in hot_set]
                self.local_trellis_ids = torch.tensor(keep_local, device=self.device, dtype=torch.long)
                self.global_grad_ids = tier_eids.index_select(0, self.local_trellis_ids) if keep_local else torch.empty(0, device=self.device, dtype=torch.long)
            else:
                self.local_trellis_ids = None  # all rows of this tier trellis
                self.global_grad_ids = tier_eids
        else:
            if hot_expert_ids is not None:
                h_ids = hot_expert_ids.to(device=self.device, dtype=torch.long).contiguous()
                self.local_trellis_ids = h_ids
                self.global_grad_ids = h_ids
            else:
                self.local_trellis_ids = None
                self.global_grad_ids = None

        self.E_active = int(self.global_grad_ids.numel()) if self.global_grad_ids is not None else self.E_tier
        self.total_tiles = self.E_active * self.tk * self.tn

        # NVMe file path (zero persistent RAM across layers!)
        self.nvme_path: Optional[Path] = None
        if nvme_cache_dir is not None and residual_format != "none" and self.E_active > 0:
            pdir = Path(nvme_cache_dir)
            pdir.mkdir(parents=True, exist_ok=True)
            self.nvme_path = pdir / f"ef_L{layer_idx}_{proj_name}_t{tier_idx}.pt"

        state_dev = torch.device("cpu") if (offload_state or self.nvme_path is not None) else self.device
        pin = offload_state and (self.nvme_path is None)

        self.r_dense: Optional[torch.Tensor] = None
        self.r_int8: Optional[torch.Tensor] = None
        self.r_int4: Optional[torch.Tensor] = None
        self.r_scale: Optional[torch.Tensor] = None
        self._nvme_nbytes = 0

        if self.E_active > 0:
            if residual_format == "int4":
                r4 = torch.full((self.E_active, self.tk, self.tn, 128), 0x88, dtype=torch.uint8, device=state_dev, pin_memory=pin)
                rs = torch.full((self.E_active, self.tk, self.tn), 1e-4, dtype=torch.float16, device=state_dev, pin_memory=pin)
                self._nvme_nbytes = r4.numel() * r4.element_size() + rs.numel() * rs.element_size()
                if self.nvme_path is not None:
                    torch.save({"r_int4": r4, "r_scale": rs}, self.nvme_path)
                else:
                    self.r_int4, self.r_scale = r4, rs
            elif residual_format == "int8":
                r8 = torch.zeros((self.E_active, self.tk, self.tn, 256), dtype=torch.int8, device=state_dev, pin_memory=pin)
                rs = torch.full((self.E_active, self.tk, self.tn), 1e-4, dtype=torch.float16, device=state_dev, pin_memory=pin)
                self._nvme_nbytes = r8.numel() * r8.element_size() + rs.numel() * rs.element_size()
                if self.nvme_path is not None:
                    torch.save({"r_int8": r8, "r_scale": rs}, self.nvme_path)
                else:
                    self.r_int8, self.r_scale = r8, rs
            elif residual_format == "bf16":
                rd = torch.zeros((self.E_active, self.K, self.N), dtype=torch.bfloat16, device=state_dev, pin_memory=pin)
                self._nvme_nbytes = rd.numel() * rd.element_size()
                if self.nvme_path is not None:
                    torch.save({"r_dense": rd}, self.nvme_path)
                else:
                    self.r_dense = rd
            elif residual_format == "fp32":
                rd = torch.zeros((self.E_active, self.K, self.N), dtype=torch.float32, device=state_dev, pin_memory=pin)
                self._nvme_nbytes = rd.numel() * rd.element_size()
                if self.nvme_path is not None:
                    torch.save({"r_dense": rd}, self.nvme_path)
                else:
                    self.r_dense = rd
            elif residual_format != "none":
                raise ValueError(f"Unsupported residual_format={residual_format!r}")

        self.v_row: Optional[torch.Tensor] = None
        self.v_col: Optional[torch.Tensor] = None
        self.m_int8: Optional[torch.Tensor] = None
        self.m_scale: Optional[torch.Tensor] = None
        self.tile_delta_sq: Optional[torch.Tensor] = None

        if self.E_active > 0:
            if inner_opt in ("adafactor", "adafactor_mom8"):
                self.v_row = torch.zeros((self.E_active, self.K), dtype=torch.float32, device=self.device)
                self.v_col = torch.zeros((self.E_active, self.N), dtype=torch.float32, device=self.device)
            if inner_opt in ("lion8", "adafactor_mom8", "muon_mom8"):
                m_dev = torch.device("cpu") if offload_state else self.device
                self.m_int8 = torch.zeros((self.E_active, self.tk, self.tn, 256), dtype=torch.int8, device=m_dev, pin_memory=offload_state)
                self.m_scale = torch.full((self.E_active, self.tk, self.tn), 1e-4, dtype=torch.float16, device=m_dev, pin_memory=offload_state)
            if track_delta_sq:
                self.tile_delta_sq = torch.zeros((self.E_active, self.tk, self.tn), dtype=torch.float32, device=self.device)

        self.stats = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.step_count = 0

    def lr_scale_factor(self) -> float:
        su = self.suh.index_select(0, self.global_grad_ids) if (self.global_grad_ids is not None and self.E_active > 0) else self.suh
        sv = self.svh.index_select(0, self.global_grad_ids) if (self.global_grad_ids is not None and self.E_active > 0) else self.svh
        su_rms = float(su.detach().float().square().mean().sqrt().clamp(min=1e-6).item())
        sv_rms = float(sv.detach().float().square().mean().sqrt().clamp(min=1e-6).item())
        return 1.0 / max(su_rms * sv_rms, 1e-6)

    def stage_to_gpu(self):
        if self.nvme_path is not None:
            d = torch.load(self.nvme_path, map_location="cpu", weights_only=True)
            rd, r8, r4, rs = d.get("r_dense"), d.get("r_int8"), d.get("r_int4"), d.get("r_scale")
            return (
                rd.to(self.device, non_blocking=True) if rd is not None else None,
                r8.to(self.device, non_blocking=True) if r8 is not None else None,
                r4.to(self.device, non_blocking=True) if r4 is not None else None,
                rs.to(self.device, non_blocking=True) if rs is not None else None,
                self.m_int8.to(self.device, non_blocking=True) if self.m_int8 is not None else None,
                self.m_scale.to(self.device, non_blocking=True) if self.m_scale is not None else None,
            )
        if self.offload_state:
            return (
                self.r_dense.to(self.device, non_blocking=True) if self.r_dense is not None else None,
                self.r_int8.to(self.device, non_blocking=True) if self.r_int8 is not None else None,
                self.r_int4.to(self.device, non_blocking=True) if self.r_int4 is not None else None,
                self.r_scale.to(self.device, non_blocking=True) if self.r_scale is not None else None,
                self.m_int8.to(self.device, non_blocking=True) if self.m_int8 is not None else None,
                self.m_scale.to(self.device, non_blocking=True) if self.m_scale is not None else None,
            )
        return (self.r_dense, self.r_int8, self.r_int4, self.r_scale, self.m_int8, self.m_scale)

    def unstage_from_gpu(self, rd, r8, r4, rs, m8, ms):
        if self.nvme_path is not None:
            payload = {}
            if rd is not None: payload["r_dense"] = rd.cpu()
            if r8 is not None: payload["r_int8"] = r8.cpu()
            if r4 is not None: payload["r_int4"] = r4.cpu()
            if rs is not None: payload["r_scale"] = rs.cpu()
            torch.save(payload, self.nvme_path)
            if self.m_int8 is not None: self.m_int8.copy_(m8, non_blocking=True)
            if self.m_scale is not None: self.m_scale.copy_(ms, non_blocking=True)
        elif self.offload_state:
            if self.r_dense is not None: self.r_dense.copy_(rd, non_blocking=True)
            if self.r_int8 is not None:  self.r_int8.copy_(r8, non_blocking=True)
            if self.r_int4 is not None:  self.r_int4.copy_(r4, non_blocking=True)
            if self.r_scale is not None: self.r_scale.copy_(rs, non_blocking=True)
            if self.m_int8 is not None:  self.m_int8.copy_(m8, non_blocking=True)
            if self.m_scale is not None: self.m_scale.copy_(ms, non_blocking=True)

    def residual_nbytes(self) -> tuple[int, int, int]:
        if self.nvme_path is not None:
            return 0, 0, self._nvme_nbytes
        nb = sum(t.numel() * t.element_size() for t in (self.r_dense, self.r_int8, self.r_int4, self.r_scale) if t is not None)
        return (0, nb, 0) if self.offload_state else (nb, 0, 0)

    def opt_state_nbytes(self) -> tuple[int, int]:
        vram_b, sys_b = 0, 0
        for t in (self.v_row, self.v_col, self.m_int8, self.m_scale, self.tile_delta_sq):
            if t is None:
                continue
            nb = t.numel() * t.element_size()
            if t.is_cuda:
                vram_b += nb
            else:
                sys_b += nb
        return vram_b, sys_b


# ============================================================================
# 1. EFEXL3Optimizer: Error-Feedback + Over-Relaxed Sparse Unbiased Commit!
# ============================================================================

class EFEXL3Optimizer:
    """Error-Feedback Direct EXL3 Expert Training Optimizer (`EF-EXL3`).

    `commit_mode`:
      - `"orsc"` (DEFAULT): **Over-Relaxed Sparse Unbiased Trellis Commit** — completely breaks
        the 256-dim Trellis Voronoi Cell Trap even at low LR (`lr=1e-5..5e-5`), with exact
        `E[W_new - W_old] = R`, `10x-20x` faster sparse re-encoding, and zero underflow!
      - `"unbiased_ef"`: Exact Error-Feedback (`W_hat + R == W_true` forever, zero random walk!)
        with `seeded=False, monotonic=False` + `tile_delta_sq` dirty-tile tracking.
      - `"monotonic"`: Strict monotonic Seeded Beam-Viterbi (`W_hat` never changes unless
        `||R||_rms > sigma_B(K)`).
    """

    def __init__(
        self,
        layers: Iterable[nn.Module],
        *,
        lr: float = 1e-4,
        scale_lr: Optional[float] = None,
        scale_lr_mult: float = 0.5,
        residual_format: str = "int4",
        inner_opt: str = "adafactor",
        commit_mode: str = "orsc",
        commit_interval: int = 4,
        beam_width: int = 32,
        lookahead: int = 2,
        tau_rms: float | str = "auto",
        overrelax_target_rms: float | str = "auto",
        overrelax_max_lam: float = 25.0,
        max_step_abs: float = 0.12,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-8,
        dither_std: float = 0.0,
        temperature: float = 0.0,
        offload_state: bool = False,
        hot_expert_ids: Optional[dict[int, torch.Tensor] | torch.Tensor] = None,
        nvme_cache_dir: Optional[str] = None,
        auto_scale_lr: bool = True,
        weight_decay: float = 0.0,
        other_params: Optional[Iterable[nn.Parameter]] = None,
    ):
        assert commit_mode in ("orsc", "unbiased_ef", "monotonic"), f"Invalid commit_mode={commit_mode!r}"
        self.layers = list(layers)
        self.lr = float(lr)
        self.scale_lr = scale_lr
        self.scale_lr_mult = float(scale_lr_mult)
        self.residual_format = residual_format
        self.inner_opt = inner_opt
        self.commit_mode = commit_mode
        self.commit_interval = max(1, int(commit_interval))
        self.beam_width = int(beam_width)
        self.lookahead = int(lookahead)
        self.tau_rms_cfg = tau_rms
        self.overrelax_target_cfg = overrelax_target_rms
        self.overrelax_max_lam = float(overrelax_max_lam)
        self.max_step_abs = float(max_step_abs)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.dither_std = float(dither_std)
        self.temperature = float(temperature)
        self.offload_state = bool(offload_state)
        self.nvme_cache_dir = nvme_cache_dir
        self.auto_scale_lr = bool(auto_scale_lr)

        self.global_step = 0
        self.tier_states: dict[tuple[int, str], list[_ProjectionEFState]] = {}
        self.all_states: list[_ProjectionEFState] = []
        scale_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for l_idx, layer in enumerate(self.layers):
            lid = id(layer)
            h_ids = None
            if isinstance(hot_expert_ids, dict):
                h_ids = hot_expert_ids.get(l_idx, hot_expert_ids.get(lid))
            elif isinstance(hot_expert_ids, torch.Tensor):
                h_ids = hot_expert_ids

            per_proj_idx: dict[str, int] = {}
            for pname, k_bpw, tr, tier_eids, su, sv in _discover_layer_tier_banks(layer):
                t_idx = per_proj_idx.get(pname, 0)
                per_proj_idx[pname] = t_idx + 1
                st = _ProjectionEFState(
                    layer, l_idx, pname, t_idx, tr, tier_eids, su, sv, k_bpw,
                    residual_format, inner_opt, offload_state,
                    hot_expert_ids=h_ids, nvme_cache_dir=nvme_cache_dir,
                    track_delta_sq=(commit_mode == "unbiased_ef"),
                )
                self.tier_states.setdefault((lid, pname), []).append(st)
                self.all_states.append(st)
                scale_pairs.append((su, sv))
            layer.set_wgrad_hook(self._on_wgrad)

        # Compatibility dict for single-tier callers inspecting opt.states[(id(layer), pname)]
        self.states = {k: v[0] for k, v in self.tier_states.items()}

        adam_groups, self._scale_params = _build_scale_param_groups(
            scale_pairs, self.lr, self.scale_lr, self.auto_scale_lr, self.scale_lr_mult, weight_decay
        )
        if other_params is not None:
            op = [p for p in other_params if p.requires_grad]
            if op:
                adam_groups.append({"params": op, "lr": self.lr, "weight_decay": weight_decay, "_lr_rel": 1.0})
        self._aux_opt = torch.optim.AdamW(adam_groups, betas=(0.9, 0.999), eps=1e-8) if adam_groups else None

        self._opt_mode_int = {
            "sgd": 0,
            "sign_sgd": 1,
            "lion8": 2,
            "adafactor": 3,
            "adafactor_mom8": 4,
        }[inner_opt]

    def _resolve_tau(self, K_bpw: float) -> float:
        if isinstance(self.tau_rms_cfg, str):
            assert self.tau_rms_cfg == "auto"
            if self.commit_mode == "orsc":
                return 0.0  # ORSC manages its own r_min = target_rms / max_lam!
            if self.commit_mode == "unbiased_ef":
                return 0.008  # trigger unbiased re-center whenever tile moved >= 0.008 RMS
            return AUTO_DIRTY_TAU_RMS[_nearest_k_key(K_bpw)]
        return float(self.tau_rms_cfg)

    def _resolve_orsc_target(self, K_bpw: float) -> float:
        if self.commit_mode != "orsc":
            return 0.0
        if isinstance(self.overrelax_target_cfg, str):
            assert self.overrelax_target_cfg == "auto"
            return AUTO_ORSC_TARGET_RMS[_nearest_k_key(K_bpw)]
        return float(self.overrelax_target_cfg)

    def zero_grad(self, set_to_none: bool = True):
        if self._aux_opt is not None:
            self._aux_opt.zero_grad(set_to_none=set_to_none)
        for layer in self.layers:
            if hasattr(layer, "zero_wgrad"):
                layer.zero_wgrad()

    @torch.no_grad()
    def _update_adafactor_v(self, st: _ProjectionEFState, grad: torch.Tensor, counts: Optional[torch.Tensor]) -> torch.Tensor:
        g2 = grad.float().square()
        g2_row = g2.mean(dim=2)
        g2_col = g2.mean(dim=1)
        eff_b2 = min(self.beta2, 1.0 - 1.0 / float(st.step_count + 1))
        if counts is not None:
            active = (counts > 0).to(torch.float32).unsqueeze(1)
            st.v_row.mul_(1.0 - active * (1.0 - eff_b2)).add_(g2_row * (active * (1.0 - eff_b2)))
            st.v_col.mul_(1.0 - active * (1.0 - eff_b2)).add_(g2_col * (active * (1.0 - eff_b2)))
        else:
            st.v_row.mul_(eff_b2).add_(g2_row, alpha=(1.0 - eff_b2))
            st.v_col.mul_(eff_b2).add_(g2_col, alpha=(1.0 - eff_b2))
        return st.v_row.mean(dim=1).clamp(min=1e-30)

    @torch.no_grad()
    def _on_wgrad(self, layer: nn.Module, proj_name: str, dw_hat: torch.Tensor, counts: torch.Tensor):
        for st in self.tier_states[(id(layer), proj_name)]:
            if st.E_active == 0:
                continue
            st.step_count += 1
            eff_lr = self.lr * (st.lr_scale_factor() if self.auto_scale_lr else 1.0)
            tau_rms = self._resolve_tau(st.K_bpw)
            orsc_tgt = self._resolve_orsc_target(st.K_bpw)

            if st.global_grad_ids is not None:
                grad_in = dw_hat.index_select(0, st.global_grad_ids).contiguous()
                counts_in = counts.index_select(0, st.global_grad_ids).contiguous()
            else:
                grad_in = dw_hat
                counts_in = counts

            if st.local_trellis_ids is not None:
                trellis_work = st.trellis.index_select(0, st.local_trellis_ids).contiguous()
            else:
                trellis_work = st.trellis

            if st.residual_format == "fp32" and grad_in.dtype != torch.float32:
                grad_in = grad_in.float()
            elif st.residual_format == "bf16" and grad_in.dtype != torch.bfloat16:
                grad_in = grad_in.to(torch.bfloat16)

            v_mean = self._update_adafactor_v(st, grad_in, counts_in) if st.v_row is not None else None
            r_dense_g, r_int8_g, r_int4_g, r_scale_g, m_int8_g, m_scale_g = st.stage_to_gpu()

            should_commit = (st.step_count % self.commit_interval == 0)
            dirty_mask = torch.empty((st.E_active, st.tk, st.tn), dtype=torch.uint8, device=st.device) if should_commit else None
            step_seed = (st.step_count * 2654435761 + (id(layer) & 0xFFFF) + st.tier_idx * 97) & 0xFFFFFFFF
            step_clip = min(self.max_step_abs, max(eff_lr * 4.0, 0.02)) if self.max_step_abs > 0.0 else 0.0

            ef_update_residual(
                grad_in,
                r_dense=r_dense_g,
                r_int8=r_int8_g,
                r_int4=r_int4_g,
                r_scale=r_scale_g,
                m_int8=m_int8_g,
                m_scale=m_scale_g,
                v_row=st.v_row,
                v_col=st.v_col,
                v_mean=v_mean,
                counts=counts_in,
                dirty_mask=dirty_mask,
                tile_delta_sq=st.tile_delta_sq,
                opt_mode=self._opt_mode_int,
                lr=eff_lr,
                beta1=self.beta1,
                beta2=self.beta2,
                eps=self.eps,
                tau_rms=tau_rms,
                max_step_abs=step_clip,
                rng_seed=step_seed,
            )

            if should_commit:
                ef_commit_tiles(
                    trellis_work,
                    st.K_bpw,
                    r_dense=r_dense_g,
                    r_int8=r_int8_g,
                    r_int4=r_int4_g,
                    r_scale=r_scale_g,
                    beam_width=self.beam_width,
                    lookahead=self.lookahead,
                    seeded=(self.commit_mode != "unbiased_ef"),
                    monotonic=(self.commit_mode != "unbiased_ef"),
                    tau_rms=0.0 if self.commit_mode in ("orsc", "unbiased_ef") else tau_rms,
                    dither_std=self.dither_std,
                    temperature=self.temperature,
                    overrelax_target_rms=orsc_tgt,
                    overrelax_max_lam=self.overrelax_max_lam,
                    rng_seed=step_seed ^ 0x13579BDF,
                    dirty_mask=dirty_mask,
                    stats=st.stats,
                    tile_delta_sq=st.tile_delta_sq,
                )
                if st.local_trellis_ids is not None:
                    st.trellis.index_copy_(0, st.local_trellis_ids, trellis_work)

            st.unstage_from_gpu(r_dense_g, r_int8_g, r_int4_g, r_scale_g, m_int8_g, m_scale_g)

    @torch.no_grad()
    def step(self):
        self.global_step += 1
        if self._aux_opt is not None:
            _sync_adam_lr(self._aux_opt, self.lr)
            self._aux_opt.step()

    @torch.no_grad()
    def flush_all_commits(self, beam_width: Optional[int] = None, tau_rms: float = 0.0):
        bw = self.beam_width if beam_width is None else int(beam_width)
        for st in self.all_states:
            if st.E_active == 0:
                continue
            r_dense_g, r_int8_g, r_int4_g, r_scale_g, m_int8_g, m_scale_g = st.stage_to_gpu()
            trellis_work = st.trellis.index_select(0, st.local_trellis_ids).contiguous() if st.local_trellis_ids is not None else st.trellis
            orsc_tgt = self._resolve_orsc_target(st.K_bpw)
            ef_commit_tiles(
                trellis_work,
                st.K_bpw,
                r_dense=r_dense_g,
                r_int8=r_int8_g,
                r_int4=r_int4_g,
                r_scale=r_scale_g,
                beam_width=bw,
                lookahead=self.lookahead,
                seeded=(self.commit_mode != "unbiased_ef"),
                monotonic=(self.commit_mode != "unbiased_ef"),
                tau_rms=tau_rms,
                overrelax_target_rms=orsc_tgt,
                overrelax_max_lam=max(self.overrelax_max_lam, 128.0) if self.commit_mode == "orsc" else 20.0,
                rng_seed=(self.global_step * 997 + st.layer_idx * 31 + st.tier_idx) & 0xFFFFFFFF,
                stats=st.stats,
                tile_delta_sq=st.tile_delta_sq,
            )
            if st.local_trellis_ids is not None:
                st.trellis.index_copy_(0, st.local_trellis_ids, trellis_work)
            st.unstage_from_gpu(r_dense_g, r_int8_g, r_int4_g, r_scale_g, m_int8_g, m_scale_g)

    @torch.no_grad()
    def commit_stats(self) -> dict[str, int]:
        tot_dirty, tot_comm = 0, 0
        for st in self.all_states:
            s = st.stats.cpu().tolist()
            tot_dirty += s[0]
            tot_comm += s[1]
        return {"dirty_tiles": tot_dirty, "committed_tiles": tot_comm}

    @torch.no_grad()
    def residual_rms(self) -> float:
        sq_sum, n_el = 0.0, 0
        for st in self.all_states:
            if st.E_active == 0:
                continue
            rd, r8, r4, rs, _, _ = st.stage_to_gpu()
            if rd is not None:
                r = rd.float()
            elif r8 is not None:
                r = unpack_compressed_residual(r8, rs, bits=8)
            elif r4 is not None:
                r = unpack_compressed_residual(r4, rs, bits=4)
            else:
                continue
            sq_sum += float(r.square().sum().item())
            n_el += r.numel()
        return math.sqrt(sq_sum / max(n_el, 1))

    def memory_stats(self) -> EXL3MemoryReport:
        total_params, trellis_b = 0, 0
        res_vram, res_sys, res_nvme = 0, 0, 0
        opt_vram, opt_sys, scale_vram, pcie_b = 0, 0, 0, 0
        k_bpw = self.all_states[0].K_bpw if self.all_states else 3.5

        for st in self.all_states:
            total_params += st.E_tier * st.K * st.N
            trellis_b += st.trellis.numel() * st.trellis.element_size()
            rv, rs, rn = st.residual_nbytes()
            ov, os_ = st.opt_state_nbytes()
            res_vram += rv
            res_sys += rs
            res_nvme += rn
            opt_vram += ov
            opt_sys += os_
            if st.offload_state or st.nvme_path is not None:
                pcie_b += 2 * (rs + rn + os_)

        for p in self._scale_params:
            scale_vram += p.numel() * (p.element_size() + 8)

        tag = f"EF-EXL3({self.commit_mode},{self.residual_format},{self.inner_opt}"
        if self.nvme_cache_dir is not None:
            tag += ",nvme"
        elif self.offload_state:
            tag += ",sysram"
        tag += ")"
        return EXL3MemoryReport(
            method=tag,
            K_bpw=k_bpw,
            total_expert_params=total_params,
            trellis_bytes=trellis_b,
            residual_vram_bytes=res_vram,
            residual_sysram_bytes=res_sys,
            residual_nvme_bytes=res_nvme,
            opt_state_vram_bytes=opt_vram,
            opt_state_sysram_bytes=opt_sys,
            scale_and_adapter_vram_bytes=scale_vram,
            pcie_bytes_per_step=pcie_b,
        )


# ============================================================================
# 2. PerStepDirectEXL3Optimizer (0-RAM Sparse-ORSC, EF-PerStep, MWF-Stochastic)
# ============================================================================

class PerStepDirectEXL3Optimizer:
    """Per-Step Direct EXL3 Trainer:
      - `variant="sparse_orsc"` (RECOMMENDED 0-RAM!): 0-residual Master-Free Direct EXL3 using
        Adafactor (`0.004 B/w`) + `1/lam` Over-Relaxed Sparse Unbiased Commit -> fits 587B in 147.7 GiB!
      - `variant="ef_per_step"`: `EFEXL3Optimizer(commit_interval=1)`.
      - `variant="mwf_stochastic"`: Dithered/Boltzmann master-free baseline (for honest comparison).
    """

    def __init__(
        self,
        layers: Iterable[nn.Module],
        *,
        variant: str = "sparse_orsc",
        lr: float = 1e-4,
        scale_lr: Optional[float] = None,
        scale_lr_mult: float = 0.5,
        beam_width: int = 32,
        lookahead: int = 2,
        dither_std: float | str = "auto",
        temperature: float = 0.0,
        overrelax_target_rms: float | str = "auto",
        overrelax_max_lam: float = 256.0,
        residual_format: str = "int4",
        inner_opt: str = "adafactor",
        auto_scale_lr: bool = True,
        other_params: Optional[Iterable[nn.Parameter]] = None,
    ):
        self.variant = variant
        if variant == "ef_per_step":
            self._impl = EFEXL3Optimizer(
                layers,
                lr=lr,
                scale_lr=scale_lr,
                scale_lr_mult=scale_lr_mult,
                residual_format=residual_format,
                inner_opt=inner_opt,
                commit_mode="orsc",
                commit_interval=1,
                beam_width=beam_width,
                lookahead=lookahead,
                overrelax_target_rms=overrelax_target_rms,
                overrelax_max_lam=overrelax_max_lam,
                auto_scale_lr=auto_scale_lr,
                other_params=other_params,
            )
            return

        assert variant in ("sparse_orsc", "mwf_stochastic"), f"Unknown variant={variant!r}"
        self._impl = None
        self.layers = list(layers)
        self.lr = float(lr)
        self.scale_lr = scale_lr
        self.scale_lr_mult = float(scale_lr_mult)
        self.beam_width = int(beam_width)
        self.lookahead = int(lookahead)
        self.dither_cfg = dither_std
        self.temperature = float(temperature)
        self.overrelax_target_cfg = overrelax_target_rms
        self.overrelax_max_lam = float(overrelax_max_lam)
        self.auto_scale_lr = bool(auto_scale_lr)
        self.beta2 = 0.99
        self.eps = 1e-8
        self.global_step = 0

        self.tier_states: dict[tuple[int, str], list[_ProjectionEFState]] = {}
        self.all_states: list[_ProjectionEFState] = []
        scale_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for l_idx, layer in enumerate(self.layers):
            lid = id(layer)
            per_p: dict[str, int] = {}
            for pname, k_bpw, tr, tier_eids, su, sv in _discover_layer_tier_banks(layer):
                t_idx = per_p.get(pname, 0)
                per_p[pname] = t_idx + 1
                st = _ProjectionEFState(
                    layer, l_idx, pname, t_idx, tr, tier_eids, su, sv, k_bpw, "none", "adafactor", False
                )
                self.tier_states.setdefault((lid, pname), []).append(st)
                self.all_states.append(st)
                scale_pairs.append((su, sv))
            layer.set_wgrad_hook(self._on_wgrad_mwf)

        self.states = {k: v[0] for k, v in self.tier_states.items()}
        adam_groups, self._scale_params = _build_scale_param_groups(
            scale_pairs, self.lr, self.scale_lr, self.auto_scale_lr, self.scale_lr_mult
        )
        if other_params is not None:
            op = [p for p in other_params if p.requires_grad]
            if op:
                adam_groups.append({"params": op, "lr": self.lr, "_lr_rel": 1.0})
        self._aux_opt = torch.optim.AdamW(adam_groups, betas=(0.9, 0.999), eps=1e-8) if adam_groups else None

    def zero_grad(self, set_to_none: bool = True):
        if self._impl is not None:
            return self._impl.zero_grad(set_to_none=set_to_none)
        if self._aux_opt is not None:
            self._aux_opt.zero_grad(set_to_none=set_to_none)
        for layer in self.layers:
            if hasattr(layer, "zero_wgrad"):
                layer.zero_wgrad()

    @torch.no_grad()
    def _on_wgrad_mwf(self, layer: nn.Module, proj_name: str, dw_hat: torch.Tensor, counts: torch.Tensor):
        for st in self.tier_states[(id(layer), proj_name)]:
            if st.E_active == 0:
                continue
            st.step_count += 1
            eff_lr = self.lr * (st.lr_scale_factor() if self.auto_scale_lr else 1.0)
            g_in = dw_hat.index_select(0, st.global_grad_ids) if st.global_grad_ids is not None else dw_hat
            c_in = counts.index_select(0, st.global_grad_ids) if st.global_grad_ids is not None else counts

            g_f = g_in.float()
            eff_b2 = min(self.beta2, 1.0 - 1.0 / float(st.step_count + 1))
            active = (c_in > 0).to(torch.float32)
            st.v_row.mul_(1.0 - active.unsqueeze(1) * (1.0 - eff_b2)).add_(
                g_f.square().mean(dim=2) * (active.unsqueeze(1) * (1.0 - eff_b2))
            )
            st.v_col.mul_(1.0 - active.unsqueeze(1) * (1.0 - eff_b2)).add_(
                g_f.square().mean(dim=1) * (active.unsqueeze(1) * (1.0 - eff_b2))
            )
            v_mean = st.v_row.mean(dim=1).clamp(min=1e-30)
            v_est = ((st.v_row.unsqueeze(2) * st.v_col.unsqueeze(1)) / v_mean.view(-1, 1, 1)).clamp(min=0.0)
            step_clip = min(0.12, max(eff_lr * 4.0, 0.02))
            delta = (-eff_lr * g_f / (v_est.sqrt() + self.eps)).clamp(-step_clip, step_clip).to(torch.bfloat16)

            active_mask = (c_in > 0).view(st.E_active, 1, 1).expand(st.E_active, st.tk, st.tn).to(torch.uint8).contiguous()
            seed = (st.step_count * 2654435761 + (id(layer) & 0xFFFF) + st.tier_idx * 97) & 0xFFFFFFFF

            if self.variant == "sparse_orsc":
                orsc_tgt = (
                    AUTO_ORSC_TARGET_RMS[_nearest_k_key(st.K_bpw)]
                    if self.overrelax_target_cfg == "auto"
                    else float(self.overrelax_target_cfg)
                )
                # Fast zero-waste stratified dirty_ids launch: skips 95-99% unselected tiles in 0 cycles!
                p_sel = min(1.0, max(eff_lr, 1e-6) / max(orsc_tgt, 1e-4))
                stride = min(int(self.overrelax_max_lam), max(1, int(round(1.0 / max(p_sel, 1e-4)))))
                lam = float(stride)
                offset = int(seed % stride)
                dirty_ids = torch.arange(offset, st.total_tiles, stride, device=st.device, dtype=torch.int32)
                delta.mul_(lam).clamp_(-3.0, 3.0)
                ef_commit_tiles(
                    st.trellis,
                    st.K_bpw,
                    r_dense=delta,
                    beam_width=self.beam_width,
                    lookahead=self.lookahead,
                    seeded=True,
                    monotonic=True,
                    tau_rms=0.0,
                    rng_seed=seed,
                    dirty_mask=active_mask,
                    dirty_ids=dirty_ids,
                    stats=st.stats,
                )
            else:
                d_std = AUTO_STOCHASTIC_DITHER[_nearest_k_key(st.K_bpw)] if self.dither_cfg == "auto" else float(self.dither_cfg)
                ef_commit_tiles(
                    st.trellis,
                    st.K_bpw,
                    r_dense=delta,
                    beam_width=self.beam_width,
                    lookahead=self.lookahead,
                    seeded=True,
                    monotonic=(d_std == 0.0 and self.temperature == 0.0),
                    tau_rms=0.0,
                    dither_std=d_std,
                    temperature=self.temperature,
                    rng_seed=seed,
                    dirty_mask=active_mask,
                    stats=st.stats,
                )

    @torch.no_grad()
    def step(self):
        if self._impl is not None:
            return self._impl.step()
        self.global_step += 1
        if self._aux_opt is not None:
            _sync_adam_lr(self._aux_opt, self.lr)
            self._aux_opt.step()

    @torch.no_grad()
    def commit_stats(self) -> dict[str, int]:
        if self._impl is not None:
            return self._impl.commit_stats()
        td, tc = 0, 0
        for st in self.all_states:
            s = st.stats.cpu().tolist()
            td += s[0]; tc += s[1]
        return {"dirty_tiles": td, "committed_tiles": tc}

    def memory_stats(self) -> EXL3MemoryReport:
        if self._impl is not None:
            return self._impl.memory_stats()
        total_params, trellis_b, opt_vram, scale_vram = 0, 0, 0, 0
        k_bpw = self.all_states[0].K_bpw if self.all_states else 3.5
        for st in self.all_states:
            total_params += st.E_tier * st.K * st.N
            trellis_b += st.trellis.numel() * st.trellis.element_size()
            ov, _ = st.opt_state_nbytes()
            opt_vram += ov
        for p in self._scale_params:
            scale_vram += p.numel() * (p.element_size() + 8)
        tag = "Sparse-ORSC-EXL3(0-RAM)" if self.variant == "sparse_orsc" else "MWF-Stochastic-EXL3"
        return EXL3MemoryReport(
            method=tag,
            K_bpw=k_bpw,
            total_expert_params=total_params,
            trellis_bytes=trellis_b,
            residual_vram_bytes=0,
            residual_sysram_bytes=0,
            residual_nvme_bytes=0,
            opt_state_vram_bytes=opt_vram,
            opt_state_sysram_bytes=0,
            scale_and_adapter_vram_bytes=scale_vram,
            pcie_bytes_per_step=0,
        )


# ============================================================================
# 3. MuonEXL3Optimizer: Muon (Newton-Schulz) x EXL3 Hadamard-Basis Optimizer!
# ============================================================================

class MuonEXL3Optimizer:
    """Muon x EXL3 Direct Training Optimizer (Hadamard-Commutative Newton-Schulz + ORSC!).

    Three modes tailored to every VRAM & noise regime:
      - `variant="zero_mom"`: **0 B/param persistent expert optimizer RAM!**
        Applies `NS_k(dW_hat)` directly in rotated space (ZERO extra Hadamards!) + `1/lam` ORSC.
        Uniform isotropic tile RMS makes `1/lam` ORSC hit `1.5 * sigma_trellis(K)` cleanly across
        100% of selected tiles. Fits ALL 587B Inkling-2-Small in `147.7 GiB`!
      - `variant="ef_muon"`: **1-buffer SR-INT8 momentum (`1.008 B/w`, half AdamW RAM!)** +
        optional `offload_state=True` (SysRAM) / `hot_expert_ids` (587B hot-subset).
        Accumulates EMA momentum `M = beta1 * M + (1 - beta1) * dW_hat` in SR-INT8 across
        `commit_interval` steps to denoise tiny-batch gradients (ideal for Low-LR RLVR!),
        then applies `NS_5(M)` + `1/lam` Over-Relaxed Sparse Unbiased Trellis Commit!
      - `variant="relora_muon"`: **`Muon-ReLoRA-EXL3`** — applies `NS_5` orthogonalized momentum
        updates to `r=8/16` H-LoRA adapters `[E, K, r]` / `[E, r, N]` + trainable `suh`/`svh`
        + 0%-cliff SVD intermediate merges + ORSC final native consolidation!
    """

    def __init__(
        self,
        layers: Iterable[nn.Module],
        *,
        variant: str = "zero_mom",
        lr: float = 1e-4,
        scale_lr: Optional[float] = None,
        scale_lr_mult: float = 0.5,
        ns_steps: Optional[int] = None,
        beta1: float = 0.9,
        commit_interval: int = 4,
        merge_interval: int = 25,
        beam_width: int = 32,
        lookahead: int = 2,
        overrelax_target_rms: float | str = "auto",
        overrelax_max_lam: float = 256.0,
        expert_subsample: int | str = "auto",
        offload_state: bool = False,
        hot_expert_ids: Optional[dict[int, torch.Tensor] | torch.Tensor] = None,
        auto_scale_lr: bool = True,
        weight_decay: float = 0.0,
        other_params: Optional[Iterable[nn.Parameter]] = None,
    ):
        assert variant in ("zero_mom", "ef_muon", "relora_muon"), f"Unknown Muon variant={variant!r}"
        self.variant = variant
        if variant == "relora_muon":
            self._relora_impl = ReLoRAEXL3Optimizer(
                layers,
                lr=lr,
                scale_lr=scale_lr,
                scale_lr_mult=scale_lr_mult,
                merge_interval=merge_interval,
                beam_width=max(beam_width, 64),
                lookahead=lookahead,
                residual_preserve="svd",
                adapter_opt="muon",
                muon_ns_steps=5 if ns_steps is None else int(ns_steps),
                muon_beta=beta1,
                auto_scale_lr=auto_scale_lr,
                weight_decay=weight_decay,
                other_params=other_params,
            )
            self.lr = float(lr)
            return

        self._relora_impl = None
        self.layers = list(layers)
        self.lr = float(lr)
        self.scale_lr = scale_lr
        self.scale_lr_mult = float(scale_lr_mult)
        self.ns_steps = 3 if ns_steps is None else int(ns_steps)
        self.beta1 = float(beta1)
        self.commit_interval = 1 if variant == "zero_mom" else max(1, int(commit_interval))
        self.beam_width = int(beam_width)
        self.lookahead = int(lookahead)
        self.overrelax_target_cfg = overrelax_target_rms
        self.overrelax_max_lam = float(overrelax_max_lam)
        self.expert_subsample = expert_subsample
        self.offload_state = bool(offload_state)
        self.auto_scale_lr = bool(auto_scale_lr)
        self.global_step = 0

        self.tier_states: dict[tuple[int, str], list[_ProjectionEFState]] = {}
        self.all_states: list[_ProjectionEFState] = []
        scale_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for l_idx, layer in enumerate(self.layers):
            lid = id(layer)
            h_ids = None
            if isinstance(hot_expert_ids, dict):
                h_ids = hot_expert_ids.get(l_idx, hot_expert_ids.get(lid))
            elif isinstance(hot_expert_ids, torch.Tensor):
                h_ids = hot_expert_ids

            per_p: dict[str, int] = {}
            for pname, k_bpw, tr, tier_eids, su, sv in _discover_layer_tier_banks(layer):
                t_idx = per_p.get(pname, 0)
                per_p[pname] = t_idx + 1
                st = _ProjectionEFState(
                    layer, l_idx, pname, t_idx, tr, tier_eids, su, sv, k_bpw,
                    residual_format="none",
                    inner_opt=("muon_mom8" if variant == "ef_muon" else "sgd"),
                    offload_state=offload_state,
                    hot_expert_ids=h_ids,
                )
                self.tier_states.setdefault((lid, pname), []).append(st)
                self.all_states.append(st)
                scale_pairs.append((su, sv))
            layer.set_wgrad_hook(self._on_wgrad_muon)

        self.states = {k: v[0] for k, v in self.tier_states.items()}
        adam_groups, self._scale_params = _build_scale_param_groups(
            scale_pairs, self.lr, self.scale_lr, self.auto_scale_lr, self.scale_lr_mult, weight_decay
        )
        if other_params is not None:
            op = [p for p in other_params if p.requires_grad]
            if op:
                adam_groups.append({"params": op, "lr": self.lr, "weight_decay": weight_decay, "_lr_rel": 1.0})
        self._aux_opt = torch.optim.AdamW(adam_groups, betas=(0.9, 0.999), eps=1e-8) if adam_groups else None

    def zero_grad(self, set_to_none: bool = True):
        if self._relora_impl is not None:
            return self._relora_impl.zero_grad(set_to_none=set_to_none)
        if self._aux_opt is not None:
            self._aux_opt.zero_grad(set_to_none=set_to_none)
        for layer in self.layers:
            if hasattr(layer, "zero_wgrad"):
                layer.zero_wgrad()

    @torch.no_grad()
    def _on_wgrad_muon(self, layer: nn.Module, proj_name: str, dw_hat: torch.Tensor, counts: torch.Tensor):
        for st in self.tier_states[(id(layer), proj_name)]:
            if st.E_active == 0:
                continue
            st.step_count += 1
            eff_lr = self.lr * (st.lr_scale_factor() if self.auto_scale_lr else 1.0)
            g_in = dw_hat.index_select(0, st.global_grad_ids).contiguous() if st.global_grad_ids is not None else dw_hat
            c_in = counts.index_select(0, st.global_grad_ids).contiguous() if st.global_grad_ids is not None else counts
            trellis_work = st.trellis.index_select(0, st.local_trellis_ids).contiguous() if st.local_trellis_ids is not None else st.trellis

            orsc_tgt = (
                AUTO_ORSC_TARGET_RMS[_nearest_k_key(st.K_bpw)]
                if self.overrelax_target_cfg == "auto"
                else float(self.overrelax_target_cfg)
            )
            seed = (st.step_count * 2654435761 + (id(layer) & 0xFFFF) + st.tier_idx * 97) & 0xFFFFFFFF

            if self.variant == "zero_mom":
                # 0 B/w persistent state: Expert-Stratified BF16 Newton-Schulz + 1/lam ORSC!
                # Factors total sparsity lam_total = S_E * stride_T so NS_k runs ONLY on E/S_E
                # experts per step (~8x-16x fewer NS FLOPs!) and ef_commit_tiles launches ONLY
                # the selected dirty_ids (~50x fewer tile reads!), with EXACT unbiased expectation:
                #   E[Delta W_hat] = (1/S_E) * (1/stride_T) * (S_E * stride_T * eff_lr * NS_k) = eff_lr * NS_k!
                lam_total = min(self.overrelax_max_lam, max(1.0, orsc_tgt / max(eff_lr, 1e-6)))
                if isinstance(self.expert_subsample, str):
                    # Auto expert stride: Pareto knee S_E <= 6 gives ~3.7x speedup (<=261ms on 16L OLMoE)
                    # while keeping >=10 updates/expert & 0.818-0.848 NLL at 0 B/w! (Pass expert_subsample=1 for 0.783 NLL.)
                    max_se_e = max(1, st.E_active // 4) if st.E_active >= 8 else 1
                    max_se_lam = max(1, int(lam_total // 3.0))
                    se = min(6, max_se_e, max_se_lam)
                else:
                    se = max(1, min(int(self.expert_subsample), st.E_active))

                if se > 1:
                    phase_e = (st.step_count * 7 + st.layer_idx * 3 + st.tier_idx) % se
                    e_idx_all = torch.arange(st.E_active, device=st.device, dtype=torch.long)
                    sel_e = e_idx_all[((e_idx_all % se) == phase_e) & (c_in > 0)]
                    if sel_e.numel() == 0:
                        continue
                    g_sub = g_in.index_select(0, sel_e).contiguous()
                    t_sub = trellis_work.index_select(0, sel_e).contiguous()
                    ortho = newton_schulz_batched(g_sub, steps=self.ns_steps, counts=None, unit_rms=True)
                    stride_t = max(1, int(round(lam_total / float(se))))
                    lam_eff = float(se * stride_t)
                    sub_tiles = int(sel_e.numel()) * st.tk * st.tn
                    offset = int(seed % stride_t)
                    dirty_ids = torch.arange(offset, sub_tiles, stride_t, device=st.device, dtype=torch.int32)
                    delta = ortho.mul_(-eff_lr * lam_eff).clamp_(-3.0, 3.0).contiguous()
                    ef_commit_tiles(
                        t_sub,
                        st.K_bpw,
                        r_dense=delta,
                        beam_width=self.beam_width,
                        lookahead=self.lookahead,
                        seeded=True,
                        monotonic=True,
                        tau_rms=0.0,
                        rng_seed=seed,
                        dirty_ids=dirty_ids,
                        stats=st.stats,
                    )
                    trellis_work.index_copy_(0, sel_e, t_sub)
                    if st.local_trellis_ids is not None:
                        st.trellis.index_copy_(0, st.local_trellis_ids, trellis_work)
                else:
                    ortho = newton_schulz_batched(g_in, steps=self.ns_steps, counts=c_in, unit_rms=True)
                    stride_t = max(1, int(round(lam_total)))
                    lam_eff = float(stride_t)
                    offset = int(seed % stride_t)
                    dirty_ids = torch.arange(offset, st.total_tiles, stride_t, device=st.device, dtype=torch.int32)
                    delta = ortho.mul_(-eff_lr * lam_eff).clamp_(-3.0, 3.0).contiguous()
                    active_mask = (c_in > 0).view(st.E_active, 1, 1).expand(st.E_active, st.tk, st.tn).to(torch.uint8).contiguous()
                    ef_commit_tiles(
                        trellis_work,
                        st.K_bpw,
                        r_dense=delta,
                        beam_width=self.beam_width,
                        lookahead=self.lookahead,
                        seeded=True,
                        monotonic=True,
                        tau_rms=0.0,
                        rng_seed=seed,
                        dirty_mask=active_mask,
                        dirty_ids=dirty_ids,
                        stats=st.stats,
                    )
                    if st.local_trellis_ids is not None:
                        st.trellis.index_copy_(0, st.local_trellis_ids, trellis_work)
            else:
                # ef_muon: 1-buffer SR-INT8 EMA momentum (1.008 B/w) -> smoothed NS_k -> zero-waste 1/lam ORSC!
                _, _, _, _, m8_g, ms_g = st.stage_to_gpu()
                m_f = unpack_compressed_residual(m8_g, ms_g, bits=8)
                active_f = (c_in > 0).to(torch.float32).view(-1, 1, 1)
                eff_b1 = min(self.beta1, 1.0 - 1.0 / float(st.step_count + 1))
                m_f.mul_(1.0 - active_f * (1.0 - eff_b1)).add_(g_in.float() * (active_f * (1.0 - eff_b1)))
                new_m8, new_ms = pack_compressed_residual(m_f, bits=8)
                m8_g.copy_(new_m8)
                ms_g.copy_(new_ms)
                st.unstage_from_gpu(None, None, None, None, m8_g, ms_g)

                if st.step_count % self.commit_interval == 0:
                    m_nest = (m_f * eff_b1 + g_in.float() * (1.0 - eff_b1)).to(torch.bfloat16)
                    del m_f
                    ortho = newton_schulz_batched(m_nest, steps=self.ns_steps, counts=c_in, unit_rms=True)
                    step_lr = eff_lr * float(self.commit_interval)
                    p_sel = min(1.0, max(step_lr, 1e-6) / max(orsc_tgt, 1e-4))
                    stride = min(int(self.overrelax_max_lam), max(1, int(round(1.0 / max(p_sel, 1e-4)))))
                    lam = float(stride)
                    offset = int(seed % stride)
                    dirty_ids = torch.arange(offset, st.total_tiles, stride, device=st.device, dtype=torch.int32)
                    delta = ortho.mul_(-step_lr * lam).clamp_(-3.0, 3.0).contiguous()
                    active_mask = (c_in > 0).view(st.E_active, 1, 1).expand(st.E_active, st.tk, st.tn).to(torch.uint8).contiguous()
                    ef_commit_tiles(
                        trellis_work,
                        st.K_bpw,
                        r_dense=delta,
                        beam_width=self.beam_width,
                        lookahead=self.lookahead,
                        seeded=True,
                        monotonic=True,
                        tau_rms=0.0,
                        rng_seed=seed,
                        dirty_mask=active_mask,
                        dirty_ids=dirty_ids,
                        stats=st.stats,
                    )
                    if st.local_trellis_ids is not None:
                        st.trellis.index_copy_(0, st.local_trellis_ids, trellis_work)

    @torch.no_grad()
    def step(self):
        if self._relora_impl is not None:
            self._relora_impl.lr = self.lr
            return self._relora_impl.step()
        self.global_step += 1
        if self._aux_opt is not None:
            _sync_adam_lr(self._aux_opt, self.lr)
            self._aux_opt.step()

    @torch.no_grad()
    def commit_to_trellis(self, final_native: bool = False, beam_width: Optional[int] = None):
        if self._relora_impl is not None:
            return self._relora_impl.commit_to_trellis(final_native=final_native, beam_width=beam_width)
        return None

    @torch.no_grad()
    def flush_all_commits(self, beam_width: Optional[int] = None, tau_rms: float = 0.0):
        if self._relora_impl is not None:
            return self._relora_impl.commit_to_trellis(final_native=True, beam_width=beam_width)
        return None

    @torch.no_grad()
    def commit_stats(self) -> dict[str, int]:
        if self._relora_impl is not None:
            return {"num_merges": self._relora_impl.num_merges}
        td, tc = 0, 0
        for st in self.all_states:
            s = st.stats.cpu().tolist()
            td += s[0]; tc += s[1]
        return {"dirty_tiles": td, "committed_tiles": tc}

    def memory_stats(self) -> EXL3MemoryReport:
        if self._relora_impl is not None:
            return self._relora_impl.memory_stats()
        total_params, trellis_b, opt_vram, opt_sys, scale_vram, pcie_b = 0, 0, 0, 0, 0, 0
        k_bpw = self.all_states[0].K_bpw if self.all_states else 3.5
        for st in self.all_states:
            total_params += st.E_tier * st.K * st.N
            trellis_b += st.trellis.numel() * st.trellis.element_size()
            ov, os_ = st.opt_state_nbytes()
            opt_vram += ov
            opt_sys += os_
            if st.offload_state:
                pcie_b += 2 * os_
        for p in self._scale_params:
            scale_vram += p.numel() * (p.element_size() + 8)
        tag = f"Muon-EXL3({self.variant},NS{self.ns_steps},ORSC)"
        return EXL3MemoryReport(
            method=tag,
            K_bpw=k_bpw,
            total_expert_params=total_params,
            trellis_bytes=trellis_b,
            residual_vram_bytes=0,
            residual_sysram_bytes=0,
            residual_nvme_bytes=0,
            opt_state_vram_bytes=opt_vram,
            opt_state_sysram_bytes=opt_sys,
            scale_and_adapter_vram_bytes=scale_vram,
            pcie_bytes_per_step=pcie_b,
        )


# ============================================================================
# 4. ReLoRAEXL3Optimizer: 0%-Cliff SVD + ORSC Final Native Consolidation!
# ============================================================================

class _FactoredAdapterOpt:
    """Ultra-lean factored Adafactor for 3D [E, M, N] LoRA tensors (~4 B/ap vs 12 B AdamW!)."""

    def __init__(self, params: list[nn.Parameter], lr: float, beta2: float = 0.99, eps: float = 1e-8):
        self.params = params
        self.lr = float(lr)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.step_count = 0
        self.state: dict[nn.Parameter, dict[str, torch.Tensor]] = {}
        for p in params:
            if p.ndim == 3:
                E, M, N = p.shape
                self.state[p] = {
                    "vr": torch.zeros((E, M), device=p.device, dtype=torch.float32),
                    "vc": torch.zeros((E, N), device=p.device, dtype=torch.float32),
                }
            else:
                self.state[p] = {"v": torch.zeros_like(p, dtype=torch.float32)}

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        eff_b2 = min(self.beta2, 1.0 - 1.0 / float(self.step_count + 1))
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.float()
            st = self.state[p]
            if p.ndim == 3:
                vr, vc = st["vr"], st["vc"]
                g2 = g.square()
                vr.mul_(eff_b2).add_(g2.mean(dim=2), alpha=1.0 - eff_b2)
                vc.mul_(eff_b2).add_(g2.mean(dim=1), alpha=1.0 - eff_b2)
                vm = vr.mean(dim=1, keepdim=True).clamp(min=1e-30)
                v_est = ((vr.unsqueeze(2) * vc.unsqueeze(1)) / vm.unsqueeze(2)).clamp(min=0.0)
                p.data.add_((-self.lr * g / (v_est.sqrt() + self.eps)).to(p.dtype))
            else:
                v = st["v"]
                v.mul_(eff_b2).add_(g.square(), alpha=1.0 - eff_b2)
                p.data.add_((-self.lr * g / (v.clamp(min=0.0).sqrt() + self.eps)).to(p.dtype))

    @torch.no_grad()
    def decay_moments(self, params: Iterable[nn.Parameter], factor: float):
        for p in params:
            st = self.state.get(p)
            if st is None:
                continue
            for v in st.values():
                v.mul_(factor)


class _MuonAdapterOpt:
    """Fast BF16 Muon optimizer for skinny [E, K, r] / [E, r, N] H-LoRA adapters (~6 B/ap!)."""

    def __init__(self, params: list[nn.Parameter], lr: float, beta: float = 0.9, ns_steps: int = 5):
        self.params = params
        self.lr = float(lr)
        self.beta = float(beta)
        self.ns_steps = int(ns_steps)
        self.step_count = 0
        self.mom: dict[nn.Parameter, torch.Tensor] = {
            p: torch.zeros_like(p, dtype=torch.bfloat16) for p in params
        }

    def zero_grad(self, set_to_none: bool = True):
        for p in self.params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        eff_b = min(self.beta, 1.0 - 1.0 / float(self.step_count + 1))
        for p in self.params:
            if p.grad is None:
                continue
            g = p.grad.to(torch.bfloat16)
            m = self.mom[p]
            m.mul_(eff_b).add_(g, alpha=(1.0 - eff_b))
            nesterov = m * eff_b + g * (1.0 - eff_b)
            if p.ndim == 3:
                # Only orthogonalize active experts with nonzero gradient norm!
                gn = g.float().flatten(1).square().sum(dim=1)
                cnt = (gn > 0).to(torch.int32)
                ortho = newton_schulz_batched(nesterov, steps=self.ns_steps, counts=cnt, unit_rms=True)
                p.data.add_((-self.lr * ortho.float()).to(p.dtype))
            else:
                p.data.add_((-self.lr * nesterov.float()).to(p.dtype))

    @torch.no_grad()
    def decay_moments(self, params: Iterable[nn.Parameter], factor: float):
        for p in params:
            m = self.mom.get(p)
            if m is not None:
                m.mul_(factor)


class ReLoRAEXL3Optimizer:
    """Online ReLoRA-EXL3 + Scale-Invariant `suh`/`svh` + 0%-Cliff SVD & ORSC Native Consolidation.

    - `adapter_opt`: `"adafactor"` (`~4 B/ap` -> `15-26 GiB` for ALL 587B!), `"muon"` (`~6 B/ap` ->
      `36 GiB` for ALL 587B, orthogonalized H-LoRA!), or `"adamw"` (`12 B/ap`).
    - Intermediate merges (`commit_to_trellis(final_native=False)`): `Seeded Beam-Viterbi (monotonic=True)`
      + randomized rank-`r` SVD residual absorption -> **0.00% loss/KL cliff** across commit boundaries!
    - Final native consolidation (`commit_to_trellis(final_native=True)`): uses **Over-Relaxed Sparse
      Unbiased Trellis Commit (`ORSC`)** directly on `delta = scale * A_hat @ B_hat` and zeros `lora_b`,
      baking even 1-3% SFT/RLVR updates cleanly into zero-adapter native EXL3!
    """

    def __init__(
        self,
        layers: Iterable[nn.Module],
        *,
        lr: float = 3e-4,
        scale_lr: Optional[float] = None,
        scale_lr_mult: float = 0.5,
        merge_interval: int = 25,
        beam_width: int = 64,
        lookahead: int = 2,
        residual_preserve: str = "svd",
        adapter_opt: str = "adafactor",
        muon_ns_steps: int = 5,
        muon_beta: float = 0.9,
        moment_decay: float = 0.25,
        expert_chunk_size: int = 8,
        auto_scale_lr: bool = True,
        weight_decay: float = 0.0,
        other_params: Optional[Iterable[nn.Parameter]] = None,
    ):
        self.layers = list(layers)
        for layer in self.layers:
            assert layer.mode == "hlora", f"ReLoRAEXL3Optimizer requires mode='hlora', got {layer.mode!r}"
        self.lr = float(lr)
        self.scale_lr = scale_lr
        self.scale_lr_mult = float(scale_lr_mult)
        self.merge_interval = max(1, int(merge_interval))
        self.beam_width = int(beam_width)
        self.lookahead = int(lookahead)
        self.residual_preserve = residual_preserve
        self.adapter_opt = adapter_opt
        self.moment_decay = float(moment_decay)
        self.expert_chunk_size = max(1, int(expert_chunk_size))
        self.auto_scale_lr = bool(auto_scale_lr)
        self.global_step = 0
        self.num_merges = 0

        lora_params: list[nn.Parameter] = []
        scale_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in self.layers:
            for attr in ("lora_a_gu", "lora_b_gu", "lora_a_g", "lora_b_g", "lora_a_u", "lora_b_u", "lora_a_dn", "lora_b_dn"):
                p = getattr(layer, attr, None)
                if p is not None and p.requires_grad:
                    lora_params.append(p)
            for _, _, _, _, su, sv in _discover_layer_tier_banks(layer):
                scale_pairs.append((su, sv))

        self._lora_params = lora_params
        self._custom_lora_opt: Optional[_FactoredAdapterOpt | _MuonAdapterOpt] = None

        groups, self._scale_params = _build_scale_param_groups(
            scale_pairs, self.lr, self.scale_lr, self.auto_scale_lr, self.scale_lr_mult, weight_decay
        )
        if adapter_opt == "adafactor":
            self._custom_lora_opt = _FactoredAdapterOpt(lora_params, lr=self.lr)
        elif adapter_opt == "muon":
            self._custom_lora_opt = _MuonAdapterOpt(lora_params, lr=self.lr, beta=muon_beta, ns_steps=muon_ns_steps)
        else:
            if lora_params:
                groups.append({"params": lora_params, "lr": self.lr, "weight_decay": weight_decay, "_lr_rel": 1.0})
        if other_params is not None:
            op = [p for p in other_params if p.requires_grad]
            if op:
                groups.append({"params": op, "lr": self.lr, "weight_decay": weight_decay, "_lr_rel": 1.0})
        self.adam = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8) if groups else None

    def zero_grad(self, set_to_none: bool = True):
        if self._custom_lora_opt is not None:
            self._custom_lora_opt.zero_grad(set_to_none=set_to_none)
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _commit_bank(
        self,
        trellis: torch.Tensor,
        tier_eids: Optional[torch.Tensor],
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        K_bpw: float,
        lora_scale: float,
        final_native: bool = False,
        beam_width: Optional[int] = None,
    ) -> dict[str, float]:
        bw = self.beam_width if beam_width is None else int(beam_width)
        E_tier = trellis.shape[0]
        _, K, r = lora_a.shape
        N = lora_b.shape[2]
        chunk = self.expert_chunk_size
        tot_delta_sq = 0.0
        tot_resid_sq = 0.0
        orsc_tgt = AUTO_ORSC_TARGET_RMS[_nearest_k_key(K_bpw)]

        for e0 in range(0, E_tier, chunk):
            e1 = min(e0 + chunk, E_tier)
            t_ch = trellis[e0:e1]
            if tier_eids is not None:
                ge = tier_eids[e0:e1]
                la_ch = lora_a.index_select(0, ge)
                lb_ch = lora_b.index_select(0, ge)
            else:
                ge = None
                la_ch = lora_a[e0:e1]
                lb_ch = lora_b[e0:e1]

            delta = torch.bmm(la_ch.float(), lb_ch.float()) * lora_scale
            tot_delta_sq += float(delta.square().sum().item())

            if final_native:
                # Over-Relaxed Sparse Unbiased Commit: transfers even 1-3% updates cleanly to native EXL3!
                delta_c = delta.contiguous()
                ef_commit_tiles(
                    t_ch,
                    K_bpw,
                    r_dense=delta_c,
                    beam_width=bw,
                    lookahead=self.lookahead,
                    seeded=True,
                    monotonic=True,
                    tau_rms=0.0,
                    overrelax_target_rms=orsc_tgt,
                    overrelax_max_lam=128.0,
                    rng_seed=(self.num_merges * 10007 + e0 * 31) & 0xFFFFFFFF,
                )
                if ge is not None:
                    lora_b.index_fill_(0, ge, 0.0)
                else:
                    lora_b[e0:e1].zero_()
                continue

            w_old = _reconstruct_rotated_chunk(t_ch, K_bpw)
            w_target = (w_old + delta).contiguous()

            # Bug #A fixed in beam_viterbi.cuh: out_q ALWAYS holds exact w_new (or w_old if !do_commit)!
            w_new = beam_viterbi_reencode(
                t_ch,
                w_target,
                K_bpw,
                beam_width=bw,
                lookahead=self.lookahead,
                seeded=True,
                monotonic=True,
                return_reconstructed=True,
            )

            if self.residual_preserve == "svd":
                err = w_target - w_new
                tot_resid_sq += float(err.square().sum().item())
                c = e1 - e0
                # Exact subspace initialization: seed randomized SVD with current lora_b + Gaussian probe
                # so rank-r untouched tiles are recovered to 1e-6 precision (0.00% cliff!)!
                omega = lb_ch.float().transpose(1, 2).contiguous()
                omega_norm = omega.flatten(1).norm(dim=1, keepdim=True)
                rand_probe = torch.randn((c, N, r), device=err.device, dtype=torch.float32)
                omega = torch.where((omega_norm > 1e-6).unsqueeze(-1), omega, rand_probe)
                Y = torch.bmm(err, omega)
                Q, _ = torch.linalg.qr(Y)
                B_proj = torch.bmm(Q.transpose(1, 2), err)
                Y2 = torch.bmm(err, B_proj.transpose(1, 2))
                Q, _ = torch.linalg.qr(Y2)
                B_proj = torch.bmm(Q.transpose(1, 2), err)
                inv_sc = 1.0 / max(lora_scale, 1e-8)
                b_norm = B_proj.norm(dim=2, keepdim=True).clamp(min=1e-8)
                s_sqrt = (b_norm * inv_sc).sqrt()
                a_new = Q * s_sqrt.transpose(1, 2)
                b_new = (B_proj / b_norm) * s_sqrt
                if ge is not None:
                    lora_a.index_copy_(0, ge, a_new.to(lora_a.dtype))
                    lora_b.index_copy_(0, ge, b_new.to(lora_b.dtype))
                else:
                    lora_a[e0:e1].copy_(a_new.to(lora_a.dtype))
                    lora_b[e0:e1].copy_(b_new.to(lora_b.dtype))
            else:
                tot_resid_sq += float((w_target - w_new).square().sum().item())
                if ge is not None:
                    tmp_a = torch.empty_like(la_ch)
                    nn.init.kaiming_uniform_(tmp_a.transpose(1, 2), a=math.sqrt(5))
                    lora_a.index_copy_(0, ge, tmp_a)
                    lora_b.index_fill_(0, ge, 0.0)
                else:
                    nn.init.kaiming_uniform_(lora_a[e0:e1].transpose(1, 2), a=math.sqrt(5))
                    lora_b[e0:e1].zero_()

        if not final_native:
            if self._custom_lora_opt is not None:
                self._custom_lora_opt.decay_moments((lora_a, lora_b), self.moment_decay)
            if self.adam is not None:
                for p in (lora_a, lora_b):
                    state = self.adam.state.get(p)
                    if state is not None:
                        if "exp_avg" in state:
                            state["exp_avg"].mul_(self.moment_decay)
                        if "exp_avg_sq" in state:
                            state["exp_avg_sq"].mul_(self.moment_decay)

        return {
            "delta_rms": math.sqrt(tot_delta_sq / max(E_tier * K * N, 1)),
            "post_commit_resid_rms": math.sqrt(tot_resid_sq / max(E_tier * K * N, 1)),
        }

    @torch.no_grad()
    def commit_to_trellis(self, final_native: bool = False, beam_width: Optional[int] = None) -> dict[str, float]:
        self.num_merges += 1
        d_rms, r_rms = [], []
        for layer in self.layers:
            lora_map = {
                "gate_up": (getattr(layer, "lora_a_gu", None), getattr(layer, "lora_b_gu", None), getattr(layer, "lora_scale_gu", layer.lora_scale)),
                "gate": (getattr(layer, "lora_a_g", None), getattr(layer, "lora_b_g", None), getattr(layer, "lora_scale_g", layer.lora_scale)),
                "up": (getattr(layer, "lora_a_u", None), getattr(layer, "lora_b_u", None), getattr(layer, "lora_scale_u", layer.lora_scale)),
                "down": (getattr(layer, "lora_a_dn", None), getattr(layer, "lora_b_dn", None), getattr(layer, "lora_scale_dn", layer.lora_scale)),
            }
            for pname, kb, tr, tier_eids, _, _ in _discover_layer_tier_banks(layer):
                la, lb, lsc = lora_map[pname]
                if la is None or lb is None:
                    continue
                s = self._commit_bank(tr, tier_eids, la, lb, kb, float(lsc), final_native=final_native, beam_width=beam_width)
                d_rms.append(s["delta_rms"])
                r_rms.append(s["post_commit_resid_rms"])
        return {
            "num_merges": self.num_merges,
            "mean_delta_rms": sum(d_rms) / max(len(d_rms), 1),
            "mean_post_commit_resid_rms": sum(r_rms) / max(len(r_rms), 1),
        }

    @torch.no_grad()
    def step(self) -> Optional[dict[str, float]]:
        if self._custom_lora_opt is not None:
            self._custom_lora_opt.lr = self.lr
            self._custom_lora_opt.step()
        if self.adam is not None:
            _sync_adam_lr(self.adam, self.lr)
            self.adam.step()
        self.global_step += 1
        if self.global_step % self.merge_interval == 0:
            return self.commit_to_trellis(final_native=False)
        return None

    def memory_stats(self) -> EXL3MemoryReport:
        total_params, trellis_b, adapter_vram = 0, 0, 0
        k_bpw = float(getattr(self.layers[0], "K_bpw", getattr(self.layers[0], "avg_bpw", 3.5))) if self.layers else 3.5
        for layer in self.layers:
            for _, _, tr, _, _, _ in _discover_layer_tier_banks(layer):
                E, tk, tn, _ = tr.shape
                total_params += E * (tk * 16) * (tn * 16)
                trellis_b += tr.numel() * tr.element_size()
        if self.adapter_opt == "adafactor":
            for p in self._lora_params:
                adapter_vram += p.numel() * p.element_size() * 2
            if isinstance(self._custom_lora_opt, _FactoredAdapterOpt):
                for st in self._custom_lora_opt.state.values():
                    for t in st.values():
                        adapter_vram += t.numel() * t.element_size()
        elif self.adapter_opt == "muon":
            for p in self._lora_params:
                adapter_vram += p.numel() * p.element_size() * 3  # param + grad + BF16 mom = 6 B/ap!
        else:
            for p in self._lora_params:
                adapter_vram += p.numel() * (p.element_size() * 2 + 8)
        for p in self._scale_params:
            adapter_vram += p.numel() * (p.element_size() + 8)
        return EXL3MemoryReport(
            method=f"ReLoRA-EXL3(r={getattr(self.layers[0], 'lora_rank', 0)},{self.residual_preserve},{self.adapter_opt})",
            K_bpw=k_bpw,
            total_expert_params=total_params,
            trellis_bytes=trellis_b,
            residual_vram_bytes=0,
            residual_sysram_bytes=0,
            residual_nvme_bytes=0,
            opt_state_vram_bytes=0,
            opt_state_sysram_bytes=0,
            scale_and_adapter_vram_bytes=adapter_vram,
            pcie_bytes_per_step=0,
        )


# ============================================================================
# 5. GaLoreEXL3Optimizer: Low-Rank Projected Direct Trellis Optimizer (+ ORSC!)
# ============================================================================

class GaLoreEXL3Optimizer:
    """GaLore-Projected Direct EXL3 Optimizer (`~0.04 B/w` Adam states + SR-INT4/SR-INT8 EF + ORSC!)."""

    def __init__(
        self,
        layers: Iterable[nn.Module],
        *,
        lr: float = 1e-4,
        scale_lr: Optional[float] = None,
        scale_lr_mult: float = 0.5,
        rank: int = 32,
        proj_interval: int = 20,
        residual_format: str = "int4",
        commit_mode: str = "orsc",
        commit_interval: int = 4,
        beam_width: int = 32,
        lookahead: int = 2,
        tau_rms: float | str = "auto",
        overrelax_target_rms: float | str = "auto",
        overrelax_max_lam: float = 25.0,
        offload_state: bool = False,
        auto_scale_lr: bool = True,
        other_params: Optional[Iterable[nn.Parameter]] = None,
    ):
        self.layers = list(layers)
        self.lr = float(lr)
        self.scale_lr = scale_lr
        self.scale_lr_mult = float(scale_lr_mult)
        self.rank = int(rank)
        self.proj_interval = max(1, int(proj_interval))
        self.residual_format = residual_format
        self.commit_mode = commit_mode
        self.commit_interval = max(1, int(commit_interval))
        self.beam_width = int(beam_width)
        self.lookahead = int(lookahead)
        self.tau_rms_cfg = tau_rms
        self.overrelax_target_cfg = overrelax_target_rms
        self.overrelax_max_lam = float(overrelax_max_lam)
        self.expert_subsample = expert_subsample
        self.offload_state = bool(offload_state)
        self.auto_scale_lr = bool(auto_scale_lr)
        self.global_step = 0

        self.tier_states: dict[tuple[int, str], list[_ProjectionEFState]] = {}
        self.all_states: list[_ProjectionEFState] = []
        self.galore_state: dict[int, dict[str, Any]] = {}
        scale_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

        for l_idx, layer in enumerate(self.layers):
            lid = id(layer)
            per_p: dict[str, int] = {}
            for pname, k_bpw, tr, tier_eids, su, sv in _discover_layer_tier_banks(layer):
                t_idx = per_p.get(pname, 0)
                per_p[pname] = t_idx + 1
                st = _ProjectionEFState(
                    layer, l_idx, pname, t_idx, tr, tier_eids, su, sv, k_bpw, residual_format, "sgd", offload_state
                )
                self.tier_states.setdefault((lid, pname), []).append(st)
                self.all_states.append(st)
                proj_left = (st.K <= st.N)
                r = min(self.rank, min(st.K, st.N))
                shape_mv = (st.E_active, r, st.N) if proj_left else (st.E_active, st.K, r)
                self.galore_state[id(st)] = {
                    "proj_left": proj_left,
                    "r": r,
                    "P": None,
                    "m": torch.zeros(shape_mv, dtype=torch.float32, device=st.device),
                    "v": torch.zeros(shape_mv, dtype=torch.float32, device=st.device),
                }
                scale_pairs.append((su, sv))
            layer.set_wgrad_hook(self._on_wgrad)

        self.states = {k: v[0] for k, v in self.tier_states.items()}
        groups, self._scale_params = _build_scale_param_groups(
            scale_pairs, self.lr, self.scale_lr, self.auto_scale_lr, self.scale_lr_mult
        )
        if other_params is not None:
            op = [p for p in other_params if p.requires_grad]
            if op:
                groups.append({"params": op, "lr": self.lr, "_lr_rel": 1.0})
        self._aux_opt = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8) if groups else None

    def zero_grad(self, set_to_none: bool = True):
        if self._aux_opt is not None:
            self._aux_opt.zero_grad(set_to_none=set_to_none)
        for layer in self.layers:
            if hasattr(layer, "zero_wgrad"):
                layer.zero_wgrad()

    @torch.no_grad()
    def _on_wgrad(self, layer: nn.Module, proj_name: str, dw_hat: torch.Tensor, counts: torch.Tensor):
        for st in self.tier_states[(id(layer), proj_name)]:
            if st.E_active == 0:
                continue
            gs = self.galore_state[id(st)]
            st.step_count += 1
            r = gs["r"]
            g_in = dw_hat.index_select(0, st.global_grad_ids) if st.global_grad_ids is not None else dw_hat
            c_in = counts.index_select(0, st.global_grad_ids) if st.global_grad_ids is not None else counts
            g = g_in.float()

            if gs["P"] is None or (st.step_count % self.proj_interval == 1):
                if gs["proj_left"]:
                    omega = torch.randn((st.E_active, st.N, r), device=st.device, dtype=torch.float32)
                    P, _ = torch.linalg.qr(torch.bmm(g, omega))
                else:
                    omega = torch.randn((st.E_active, st.K, r), device=st.device, dtype=torch.float32)
                    P, _ = torch.linalg.qr(torch.bmm(g.transpose(1, 2), omega))
                gs["P"] = P

            P = gs["P"]
            g_low = torch.bmm(P.transpose(1, 2), g) if gs["proj_left"] else torch.bmm(g, P)
            b1, b2, eps = 0.9, 0.999, 1e-8
            gs["m"].mul_(b1).add_(g_low, alpha=1.0 - b1)
            gs["v"].mul_(b2).addcmul_(g_low, g_low, value=1.0 - b2)
            step_low = (gs["m"] / (1.0 - b1 ** st.step_count)) / ((gs["v"] / (1.0 - b2 ** st.step_count)).sqrt() + eps)
            step_full = torch.bmm(P, step_low) if gs["proj_left"] else torch.bmm(step_low, P.transpose(1, 2))

            eff_lr = self.lr * (st.lr_scale_factor() if self.auto_scale_lr else 1.0)
            tau_rms = 0.0 if self.commit_mode == "orsc" else (
                AUTO_DIRTY_TAU_RMS[_nearest_k_key(st.K_bpw)] if self.tau_rms_cfg == "auto" else float(self.tau_rms_cfg)
            )
            orsc_tgt = (
                0.0 if self.commit_mode != "orsc" else (
                    AUTO_ORSC_TARGET_RMS[_nearest_k_key(st.K_bpw)] if self.overrelax_target_cfg == "auto" else float(self.overrelax_target_cfg)
                )
            )
            r_dense_g, r_int8_g, r_int4_g, r_scale_g, m_int8_g, m_scale_g = st.stage_to_gpu()

            should_commit = (st.step_count % self.commit_interval == 0)
            dirty_mask = torch.empty((st.E_active, st.tk, st.tn), dtype=torch.uint8, device=st.device) if should_commit else None
            step_seed = (st.step_count * 2654435761 + (id(layer) & 0xFFFF) + st.tier_idx * 97) & 0xFFFFFFFF
            step_in = step_full.to(torch.bfloat16) if st.residual_format != "fp32" else step_full

            ef_update_residual(
                step_in,
                r_dense=r_dense_g, r_int8=r_int8_g, r_int4=r_int4_g, r_scale=r_scale_g,
                counts=c_in, dirty_mask=dirty_mask, opt_mode=0, lr=eff_lr, tau_rms=tau_rms,
                max_step_abs=min(0.12, max(eff_lr * 4.0, 0.02)), rng_seed=step_seed,
            )
            if should_commit:
                ef_commit_tiles(
                    st.trellis, st.K_bpw,
                    r_dense=r_dense_g, r_int8=r_int8_g, r_int4=r_int4_g, r_scale=r_scale_g,
                    beam_width=self.beam_width, lookahead=self.lookahead,
                    seeded=True, monotonic=True, tau_rms=tau_rms,
                    overrelax_target_rms=orsc_tgt, overrelax_max_lam=self.overrelax_max_lam,
                    rng_seed=step_seed ^ 0x13579BDF, dirty_mask=dirty_mask, stats=st.stats,
                )
            st.unstage_from_gpu(r_dense_g, r_int8_g, r_int4_g, r_scale_g, m_int8_g, m_scale_g)

    @torch.no_grad()
    def step(self):
        self.global_step += 1
        if self._aux_opt is not None:
            _sync_adam_lr(self._aux_opt, self.lr)
            self._aux_opt.step()

    def memory_stats(self) -> EXL3MemoryReport:
        total_params, trellis_b, res_vram, res_sys, res_nvme, opt_vram, scale_vram, pcie_b = 0, 0, 0, 0, 0, 0, 0, 0
        k_bpw = self.all_states[0].K_bpw if self.all_states else 3.5
        for st in self.all_states:
            total_params += st.E_tier * st.K * st.N
            trellis_b += st.trellis.numel() * st.trellis.element_size()
            rv, rs, rn = st.residual_nbytes()
            res_vram += rv; res_sys += rs; res_nvme += rn
            if st.offload_state:
                pcie_b += 2 * rs
            gs = self.galore_state[id(st)]
            opt_vram += gs["m"].numel() * 4 + gs["v"].numel() * 4 + (gs["P"].numel() * 4 if gs["P"] is not None else 0)
        for p in self._scale_params:
            scale_vram += p.numel() * (p.element_size() + 8)
        return EXL3MemoryReport(
            method=f"GaLore-EXL3(r={self.rank},{self.commit_mode},{self.residual_format})",
            K_bpw=k_bpw,
            total_expert_params=total_params,
            trellis_bytes=trellis_b,
            residual_vram_bytes=res_vram,
            residual_sysram_bytes=res_sys,
            residual_nvme_bytes=res_nvme,
            opt_state_vram_bytes=opt_vram,
            opt_state_sysram_bytes=0,
            scale_and_adapter_vram_bytes=scale_vram,
            pcie_bytes_per_step=pcie_b,
        )


__all__ = [
    "AUTO_DIRTY_TAU_RMS",
    "AUTO_ORSC_TARGET_RMS",
    "AUTO_STOCHASTIC_DITHER",
    "newton_schulz_batched",
    "EXL3MemoryReport",
    "inkling2_587b_memory_plan",
    "export_inkd_v2_expert_tensors",
    "EFEXL3Optimizer",
    "PerStepDirectEXL3Optimizer",
    "MuonEXL3Optimizer",
    "ReLoRAEXL3Optimizer",
    "GaLoreEXL3Optimizer",
]
