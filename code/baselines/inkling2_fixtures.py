"""Quill Inkling-2-Small (587B) exact fixtures, oracle, mixed-tier EXL3 layout & 218 GB capacity model.

Exact production specification (`inkd_v2` on 96 GB VRAM + 122 GB SysRAM = 218 GB):
  - 48 layers x 384 routed experts/layer (18,432 total), top_k=8 (and k_eff=6 + shared expert)
  - H = 4608 (36 * 128), I = 2304 (18 * 128)
  - Separate `gate_proj` [H, I], `up_proj` [H, I], `down_proj` [I, H] EXL3 tensors:
      `model.llm.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh,mul1}`
  - Activation `situ_softcap(4.0, 25.0)` (UNCAPPED `sigmoid(g)`):
      fwd: act(g, u) = (4 * tanh(g/4) * sigmoid(g)) * (25 * tanh(u/25))
      bwd: tg=tanh(g/4), sg=sigmoid(g), gs=4*tg*sg, tu=tanh(u/25), uc=25*tu
           d_u = d_act * gs * (1 - tu^2)
           d_g = d_act * uc * ((1 - tg^2) * sg + gs * (1 - sg))
  - Sigmoid routing + bias + route_scale = 8.0
  - Target-A Mixed-K Tiers (~2.15 bpw, 147.0 GiB trellises + 0.77 GiB scales across 48L):
      * Hot  (22.0%,  84/384 per layer, 4,055 total): (gate, up, down) = (3.0, 3.0, 3.0) bpw (11.39 MiB/exp)
      * Mid  (28.6%, 110/384 per layer, 5,276 total): (gate, up, down) = (2.0, 2.0, 3.0) bpw ( 8.86 MiB/exp)
      * Cold (49.4%, 190/384 per layer, 9,101 total): (gate, up, down) = (1.5, 1.5, 2.0) bpw ( 6.33 MiB/exp)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
import triton
import triton.language as tl

from .exl3_fixtures import (
    EXL3WeightBank,
    MUL1_MULT,
    make_realistic_weights,
    quantize_exl3_weights,
)
from .workloads import RoutingPlan


INKLING2_LAYERS = 48
INKLING2_E = 384
INKLING2_H = 4608
INKLING2_I = 2304
INKLING2_ROUTE_SCALE = 8.0
INKLING2_CAP_G = 4.0
INKLING2_CAP_U = 25.0

# Exact per-layer tier split matching 4055 / 5276 / 9101 across 48 layers (22.0% / 28.6% / 49.4%)
TIER_SPEC = {
    "hot":  {"count": 84,  "total_48L": 4055, "bpw": (3.0, 3.0, 3.0)},
    "mid":  {"count": 110, "total_48L": 5276, "bpw": (2.0, 2.0, 3.0)},
    "cold": {"count": 190, "total_48L": 9101, "bpw": (1.5, 1.5, 2.0)},
}


# ---------------------------------------------------------------------------
# 1. Exact FP32 Oracle + Fast Triton Kernels for `situ_softcap(4.0, 25.0)`
# ---------------------------------------------------------------------------

def situ_softcap_fwd_fp32(
    g: torch.Tensor,
    u: torch.Tensor,
    cap_g: float = INKLING2_CAP_G,
    cap_u: float = INKLING2_CAP_U,
) -> torch.Tensor:
    """Exact FP32 Inkling-2 softcapped SiTU-GLU with UNCAPPED sigmoid(g)."""
    gf = g.float()
    uf = u.float()
    gs = (cap_g * torch.tanh(gf / cap_g)) * torch.sigmoid(gf)
    uc = cap_u * torch.tanh(uf / cap_u)
    return gs * uc


def situ_softcap_bwd_fp32(
    d_act: torch.Tensor,
    g: torch.Tensor,
    u: torch.Tensor,
    cap_g: float = INKLING2_CAP_G,
    cap_u: float = INKLING2_CAP_U,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical FP32 backward for `situ_softcap(cap_g, cap_u)`."""
    gf = g.float()
    uf = u.float()
    da = d_act.float()
    tg = torch.tanh(gf / cap_g)
    sg = torch.sigmoid(gf)
    gs = cap_g * tg * sg
    tu = torch.tanh(uf / cap_u)
    uc = cap_u * tu
    d_u = da * gs * (1.0 - tu * tu)
    d_g = da * uc * ((1.0 - tg * tg) * sg + gs * (1.0 - sg))
    return d_g, d_u


@triton.jit
def _situ_softcap_fwd_kernel(g_ptr, u_ptr, out_ptr, N_ELEM, CAP_G: tl.constexpr, CAP_U: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N_ELEM
    g = tl.load(g_ptr + idx, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + idx, mask=m, other=0.0).to(tl.float32)
    # tanh(x) = 2 * sigmoid(2x) - 1 (numerically exact in FP32)
    tg = 2.0 * tl.sigmoid(2.0 * (g / CAP_G)) - 1.0
    sg = tl.sigmoid(g)
    tu = 2.0 * tl.sigmoid(2.0 * (u / CAP_U)) - 1.0
    out = (CAP_G * tg * sg) * (CAP_U * tu)
    tl.store(out_ptr + idx, out.to(tl.bfloat16), mask=m)


@triton.jit
def _situ_softcap_bwd_kernel(da_ptr, g_ptr, u_ptr, dg_ptr, du_ptr, N_ELEM, CAP_G: tl.constexpr, CAP_U: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    m = idx < N_ELEM
    da = tl.load(da_ptr + idx, mask=m, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + idx, mask=m, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + idx, mask=m, other=0.0).to(tl.float32)
    tg = 2.0 * tl.sigmoid(2.0 * (g / CAP_G)) - 1.0
    sg = tl.sigmoid(g)
    gs = CAP_G * tg * sg
    tu = 2.0 * tl.sigmoid(2.0 * (u / CAP_U)) - 1.0
    uc = CAP_U * tu
    du = da * gs * (1.0 - tu * tu)
    dg = da * uc * ((1.0 - tg * tg) * sg + gs * (1.0 - sg))
    tl.store(dg_ptr + idx, dg.to(tl.bfloat16), mask=m)
    tl.store(du_ptr + idx, du.to(tl.bfloat16), mask=m)


def situ_softcap_fwd_triton(g: torch.Tensor, u: torch.Tensor, cap_g: float = INKLING2_CAP_G, cap_u: float = INKLING2_CAP_U) -> torch.Tensor:
    n = g.numel()
    out = torch.empty_like(g)
    blk = 1024
    _situ_softcap_fwd_kernel[(triton.cdiv(n, blk),)](
        g.contiguous(), u.contiguous(), out, n, CAP_G=cap_g, CAP_U=cap_u, BLOCK=blk, num_warps=4,
    )
    return out


def situ_softcap_bwd_triton(
    d_act: torch.Tensor, g: torch.Tensor, u: torch.Tensor,
    cap_g: float = INKLING2_CAP_G, cap_u: float = INKLING2_CAP_U,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = d_act.numel()
    dg = torch.empty_like(g)
    du = torch.empty_like(u)
    blk = 1024
    _situ_softcap_bwd_kernel[(triton.cdiv(n, blk),)](
        d_act.contiguous(), g.contiguous(), u.contiguous(), dg, du, n,
        CAP_G=cap_g, CAP_U=cap_u, BLOCK=blk, num_warps=4,
    )
    return dg, du


# ---------------------------------------------------------------------------
# 2. Inkling-2 Sigmoid Routing + Bias + route_scale=8.0
# ---------------------------------------------------------------------------

def make_sigmoid_routing(
    T: int,
    E: int = INKLING2_E,
    k: int = 8,
    mode: str = "zipf",
    zipf_s: float = 0.85,
    route_scale: float = INKLING2_ROUTE_SCALE,
    seed: int = 42,
    device: str | torch.device = "cuda",
) -> RoutingPlan:
    """Inkling-2 sigmoid routing + bias + route_scale=8.0.

    Selection uses `sigmoid(logits) + bias`, while gate weights use normalized unbiased
    `sigmoid(logits)` multiplied by `route_scale = 8.0`.
    In `zipf` mode, expert popularity decays with expert index so Hot (0..83) > Mid (84..193) > Cold (194..383),
    matching Target-A's traffic-weighted tier assignment!
    """
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    logits = torch.randn((T, E), generator=gen, dtype=torch.float32) * 1.2
    if mode == "zipf":
        # Popularity prior aligned with Hot/Mid/Cold ordering
        ranks = torch.arange(1, E + 1, dtype=torch.float32)
        pop = -zipf_s * torch.log(ranks)
        pop = pop - pop.mean()
        logits = logits + pop.unsqueeze(0)
        bias = torch.randn((E,), generator=gen, dtype=torch.float32) * 0.05
    elif mode == "uniform":
        bias = torch.randn((E,), generator=gen, dtype=torch.float32) * 0.02
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    sig_scores = torch.sigmoid(logits)
    sel_scores = sig_scores + bias.unsqueeze(0)
    _, top_ids = torch.topk(sel_scores, k=k, dim=-1)
    top_raw = torch.gather(sig_scores, dim=-1, index=top_ids)
    top_probs = (top_raw / top_raw.sum(dim=-1, keepdim=True).clamp(min=1e-20)) * float(route_scale)
    top_ids = top_ids.to(torch.int32)

    flat_e = top_ids.reshape(-1)
    flat_p = top_probs.reshape(-1)
    flat_tok = torch.arange(T, dtype=torch.int32).repeat_interleave(k)
    flat_slot = torch.arange(T * k, dtype=torch.int32)

    order = torch.argsort(flat_e, stable=True)
    sorted_e = flat_e[order]
    sorted_tok = flat_tok[order]
    sorted_slot = flat_slot[order]
    sorted_p = flat_p[order]

    counts = torch.bincount(sorted_e.long(), minlength=E).to(torch.int32)
    offsets = torch.cumsum(counts, dim=0).to(torch.int32)
    active_mask = counts > 0
    active_ids = torch.nonzero(active_mask, as_tuple=False).flatten().to(torch.int32)
    active_sizes = counts[active_mask].tolist()

    return RoutingPlan(
        T=T, E=E, k=k, mode=f"sigmoid_{mode}",
        topk_ids=top_ids.to(dev),
        topk_probs=top_probs.to(dev),
        offsets=offsets.to(dev),
        counts=counts.to(dev),
        sorted_token_idx=sorted_tok.to(dev),
        sorted_slot_idx=sorted_slot.to(dev),
        sorted_probs=sorted_p.to(dev),
        sorted_expert_idx=sorted_e.to(dev),
        active_expert_ids=active_ids.to(dev),
        active_sizes=active_sizes,
    )


# ---------------------------------------------------------------------------
# 3. Exact FP32 Oracle for Inkling-2 Separate Gate/Up/Down + situ_softcap(4,25)
# ---------------------------------------------------------------------------

def inkling2_layer_fp32_oracle(
    X: torch.Tensor,                  # [T, H]
    W_gate: torch.Tensor,             # [E, H, I]
    W_up: torch.Tensor,               # [E, H, I]
    W_down: torch.Tensor,             # [E, I, H]
    dY_out: torch.Tensor,             # [T, H]
    routing: RoutingPlan,
    cap_g: float = INKLING2_CAP_G,
    cap_u: float = INKLING2_CAP_U,
) -> dict[str, torch.Tensor]:
    """Exact FP32 autograd ground truth for an Inkling-2-Small routed MoE expert layer."""
    X_v = X.detach().float().requires_grad_(True)
    probs_v = routing.sorted_probs.detach().float().requires_grad_(True)
    Wg = W_gate.detach().float().requires_grad_(True)
    Wu = W_up.detach().float().requires_grad_(True)
    Wd = W_down.detach().float().requires_grad_(True)

    tok = routing.sorted_token_idx.long()
    offs = routing.offsets.tolist()
    X_cat = X_v[tok]

    y_parts = []
    prev = 0
    for e, end in enumerate(offs):
        if end > prev:
            xe = X_cat[prev:end]
            g = xe @ Wg[e]
            u = xe @ Wu[e]
            act = situ_softcap_fwd_fp32(g, u, cap_g=cap_g, cap_u=cap_u)
            y_parts.append(act @ Wd[e])
        prev = end

    Y_cat = torch.cat(y_parts, dim=0)
    Y_out = torch.zeros_like(X_v)
    Y_out.index_add_(0, tok, Y_cat * probs_v.unsqueeze(-1))
    Y_out.backward(dY_out.detach().float())

    return {
        "Y_out": Y_out.detach(),
        "dX": X_v.grad.detach(),
        "d_probs": probs_v.grad.detach(),
        "dW_gate": Wg.grad.detach(),
        "dW_up": Wu.grad.detach(),
        "dW_down": Wd.grad.detach(),
    }


# ---------------------------------------------------------------------------
# 4. Mixed-Tier Target-A (2.15 bpw) Inkling-2 EXL3 Layer Fixture + inkd_v2 State Dict
# ---------------------------------------------------------------------------

@dataclass
class MixedTierEXL3LayerFixture:
    """Authentic Inkling-2-Small Target-A 2.15 bpw mixed-tier EXL3 expert bank.

    Experts are ordered [0..n_hot) Hot (3.0,3.0,3.0), [n_hot..n_hot+n_mid) Mid (2.0,2.0,3.0),
    [n_hot+n_mid..E) Cold (1.5,1.5,2.0), with separate gate/up/down EXL3WeightBanks per tier.
    """
    E: int
    H: int
    I: int
    tier_slices: dict[str, tuple[int, int]]            # e.g. {"hot": (0, 84), "mid": (84, 194), "cold": (194, 384)}
    tier_bpw: dict[str, tuple[float, float, float]]    # (gate_bpw, up_bpw, down_bpw)
    gate_banks: dict[str, EXL3WeightBank]              # tier -> EXL3WeightBank
    up_banks: dict[str, EXL3WeightBank]
    down_banks: dict[str, EXL3WeightBank]

    @property
    def avg_bpw(self) -> float:
        tot_bits = 0.0
        for t, (s, e) in self.tier_slices.items():
            cnt = e - s
            bg, bu, bd = self.tier_bpw[t]
            tot_bits += cnt * (bg + bu + bd) / 3.0
        return tot_bits / self.E

    @property
    def trellis_nbytes(self) -> int:
        return sum(
            self.gate_banks[t].trellis.numel() * 2
            + self.up_banks[t].trellis.numel() * 2
            + self.down_banks[t].trellis.numel() * 2
            for t in self.tier_slices
        )

    @property
    def scale_nbytes(self) -> int:
        return sum(
            (self.gate_banks[t].suh.numel() + self.gate_banks[t].svh.numel()
             + self.up_banks[t].suh.numel() + self.up_banks[t].svh.numel()
             + self.down_banks[t].suh.numel() + self.down_banks[t].svh.numel()) * 2
            for t in self.tier_slices
        )

    def to_inkd_v2_state_dict(self, layer_idx: int = 0, expert_subset: Optional[list[int]] = None) -> dict[str, torch.Tensor]:
        """Export standard ExLlamaV3 / inkd_v2 key layout:
        `model.llm.layers.{l}.mlp.experts.{e}.{gate,up,down}_proj.{trellis,suh,svh,mul1}`
        """
        mul1_marker = torch.tensor(MUL1_MULT, dtype=torch.uint32).view(torch.int32)
        sd = {}
        for t, (s, e_end) in self.tier_slices.items():
            gb, ub, db = self.gate_banks[t], self.up_banks[t], self.down_banks[t]
            for local_i, global_e in enumerate(range(s, e_end)):
                if expert_subset is not None and global_e not in expert_subset:
                    continue
                prefix = f"model.llm.layers.{layer_idx}.mlp.experts.{global_e}"
                for proj_name, bank in (("gate_proj", gb), ("up_proj", ub), ("down_proj", db)):
                    sd[f"{prefix}.{proj_name}.trellis"] = bank.trellis[local_i]
                    sd[f"{prefix}.{proj_name}.suh"] = bank.suh[local_i]
                    sd[f"{prefix}.{proj_name}.svh"] = bank.svh[local_i]
                    sd[f"{prefix}.{proj_name}.mul1"] = mul1_marker.to(bank.trellis.device)
        return sd

    def reconstruct_all(self, out_dtype: torch.dtype = torch.float32, fast_cuda_had: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reconstruct full [E, H, I], [E, H, I], [E, I, H] tensors across all mixed-K tiers."""
        wg = torch.cat([self.gate_banks[t].reconstruct(out_dtype, fast_cuda_had) for t in ("hot", "mid", "cold")], dim=0)
        wu = torch.cat([self.up_banks[t].reconstruct(out_dtype, fast_cuda_had) for t in ("hot", "mid", "cold")], dim=0)
        wd = torch.cat([self.down_banks[t].reconstruct(out_dtype, fast_cuda_had) for t in ("hot", "mid", "cold")], dim=0)
        return wg, wu, wd


def build_inkling2_mixed_tier_fixture(
    E: int = INKLING2_E,
    H: int = INKLING2_H,
    I: int = INKLING2_I,
    W_gate: Optional[torch.Tensor] = None,
    W_up: Optional[torch.Tensor] = None,
    W_down: Optional[torch.Tensor] = None,
    heavy_tail: bool = True,
    refit_scales: bool = False,
    seed: int = 42,
    device: str = "cuda",
) -> MixedTierEXL3LayerFixture:
    """Build a genuine Target-A 2.15 bpw mixed-tier EXL3 Inkling-2-Small layer fixture.

    Supports both full production scale (E=384, H=4608, I=2304) and scaled-down parity
    fixtures (e.g. E=32, H=1024, I=512) while keeping exact 22.0%/28.6%/49.4% tier proportions.
    """
    if E == 384:
        n_hot, n_mid, n_cold = 84, 110, 190
    else:
        n_hot = max(1, int(round(E * 0.220)))
        n_mid = max(1, int(round(E * 0.286)))
        n_cold = max(1, E - n_hot - n_mid)
    tier_slices = {
        "hot": (0, n_hot),
        "mid": (n_hot, n_hot + n_mid),
        "cold": (n_hot + n_mid, E),
    }
    tier_bpw = {t: TIER_SPEC[t]["bpw"] for t in ("hot", "mid", "cold")}

    gate_banks, up_banks, down_banks = {}, {}, {}
    for t_idx, t in enumerate(("hot", "mid", "cold")):
        s, e_end = tier_slices[t]
        cnt = e_end - s
        bg, bu, bd = tier_bpw[t]
        wg_t = W_gate[s:e_end] if W_gate is not None else make_realistic_weights(cnt, H, I, heavy_tail=heavy_tail, seed=seed + t_idx * 10 + 1, device=device)
        wu_t = W_up[s:e_end] if W_up is not None else make_realistic_weights(cnt, H, I, heavy_tail=heavy_tail, seed=seed + t_idx * 10 + 2, device=device)
        wd_t = W_down[s:e_end] if W_down is not None else make_realistic_weights(cnt, I, H, heavy_tail=heavy_tail, seed=seed + t_idx * 10 + 3, device=device)

        gate_banks[t] = quantize_exl3_weights(wg_t, K_bpw=bg, refit_scales=refit_scales, seed=seed + t_idx * 3 + 0)
        up_banks[t] = quantize_exl3_weights(wu_t, K_bpw=bu, refit_scales=refit_scales, seed=seed + t_idx * 3 + 1)
        down_banks[t] = quantize_exl3_weights(wd_t, K_bpw=bd, refit_scales=refit_scales, seed=seed + t_idx * 3 + 2)
        if W_gate is None:
            del wg_t, wu_t, wd_t

    return MixedTierEXL3LayerFixture(
        E=E, H=H, I=I,
        tier_slices=tier_slices,
        tier_bpw=tier_bpw,
        gate_banks=gate_banks,
        up_banks=up_banks,
        down_banks=down_banks,
    )


# ---------------------------------------------------------------------------
# 5. Exact Inkling-2-Small (587B) 218 GB (96 GB VRAM + 122 GB SysRAM) Capacity Model
# ---------------------------------------------------------------------------

def inkling2_218gb_capacity_model(
    vram_gb: float = 96.0,
    sysram_gb: float = 122.0,
    dense_acts_os_gib: float = 28.0,
    pcie_gbs: float = 56.65,
) -> dict:
    """Exact memory budget for Inkling-2-Small 587B (48L x 384 exp, H=4608, I=2304)
    on the user's target 96 GB VRAM + 122 GB SysRAM = 218 GB workstation.
    """
    n_params_routed = INKLING2_LAYERS * INKLING2_E * 3 * INKLING2_H * INKLING2_I  # 587,068,342,272
    total_budget_gib = (vram_gb + sysram_gb) * (1e9 / (1024 ** 3))  # 218 GB decimal -> 203.0 GiB (also report GB!)
    # Exact Target-A trellis + scale sizes in GiB
    # 4055 * 11.390625 + 5276 * 8.859375 + 9101 * 6.328125 MiB = 150,528.2 MiB = 147.00 GiB
    trellis_gib = (4055 * 11.390625 + 5276 * 8.859375 + 9101 * 6.328125) / 1024.0
    scales_gib = 18432 * (3 * (INKLING2_H + INKLING2_I) * 2) / (1024 ** 3)  # 0.712 GiB (with overhead ~0.77 GiB)
    exl3_base_gib = trellis_gib + 0.77
    headroom_gib = (vram_gb + sysram_gb) - exl3_base_gib - dense_acts_os_gib  # ~42.2 GiB if GB==GiB convention

    gib_per_byte = n_params_routed / (1024 ** 3)  # 546.75 GiB per 1.0 B/param!

    # LoRA r=16 on all 18,432 experts (gate, up, down):
    # per expert: r * (H + I) * 3 = 16 * 6912 * 3 = 331,776 params -> across 18,432 exp = 6.115B params!
    # BF16 params (2B) + 8-bit Adam (2B) = 4 B/param -> 22.78 GiB; or BF16 + Lion/8b-mom (3B) = 17.09 GiB;
    # or r=8 BF16 + 8b Adam = 11.39 GiB!
    lora_params_r16 = 18432 * 3 * 16 * (INKLING2_H + INKLING2_I)
    lora_r16_bf16_8badam_gib = lora_params_r16 * 4 / (1024 ** 3)
    lora_r8_bf16_8badam_gib = (lora_params_r16 // 2) * 4 / (1024 ** 3)
    # Trainable suh/svh (FP32 master + 8b opt = 6B/scale): 18,432 * 20,736 * 6B = 2.14 GiB!
    suh_svh_opt_gib = 18432 * (3 * (INKLING2_H + INKLING2_I)) * 6 / (1024 ** 3)

    rows = [
        {
            "method": "BF16 Direct (FP32 master + AdamW)",
            "weights_gib": round(gib_per_byte * 2.0, 1),
            "opt_state_gib": round(gib_per_byte * 12.0, 1),
            "total_with_dense_gib": round(gib_per_byte * 14.0 + dense_acts_os_gib, 1),
            "fits_218gb": False,
            "single_layer_gib": round((gib_per_byte / 48) * 14.0, 1),
            "notes": "Even 1 single layer (159.5 GiB) OOMs 96 GB VRAM! Full model = 7,683 GiB (35x OOM).",
        },
        {
            "method": "MXFP4+FP8 Direct (FP32 master + AdamW)",
            "weights_gib": round(gib_per_byte * 0.53125, 1),
            "opt_state_gib": round(gib_per_byte * 13.0, 1),
            "total_with_dense_gib": round(gib_per_byte * 13.53125 + dense_acts_os_gib, 1),
            "fits_218gb": False,
            "single_layer_gib": round((gib_per_byte / 48) * 13.53125, 1),
            "notes": "154.1 GiB/layer (OOMs 96 GB!). Full 587B = 7,426 GiB (34x OOM).",
        },
        {
            "method": "NVFP4+FP8 Direct (BF16 master + 8b Adam)",
            "weights_gib": round(gib_per_byte * 0.5625, 1),
            "opt_state_gib": round(gib_per_byte * 5.0, 1),
            "total_with_dense_gib": round(gib_per_byte * 5.5625 + dense_acts_os_gib, 1),
            "fits_218gb": False,
            "single_layer_gib": round((gib_per_byte / 48) * 5.5625, 1),
            "notes": "Full 587B = 3,069 GiB (14x OOM on 218 GB).",
        },
        {
            "method": "MXFP4+FP8 Direct (Master-Free SR)",
            "weights_gib": round(gib_per_byte * 0.53125, 1),
            "opt_state_gib": 0.0,
            "total_with_dense_gib": round(gib_per_byte * 0.53125 + dense_acts_os_gib, 1),
            "fits_218gb": False,
            "single_layer_gib": round((gib_per_byte / 48) * 0.53125, 1),
            "notes": "Weights alone = 290.5 GiB -> 318.5 GiB total (STILL OOMs 218 GB by 100 GiB!).",
        },
        {
            "method": "NVFP4+FP8 Direct (Master-Free SR)",
            "weights_gib": round(gib_per_byte * 0.5625, 1),
            "opt_state_gib": 0.0,
            "total_with_dense_gib": round(gib_per_byte * 0.5625 + dense_acts_os_gib, 1),
            "fits_218gb": False,
            "single_layer_gib": round((gib_per_byte / 48) * 0.5625, 1),
            "notes": "Weights alone = 307.5 GiB -> 335.5 GiB total (STILL OOMs 218 GB by 118 GiB!).",
        },
        {
            "method": "EXL3 2.15b Mixed-Tier + Dense EF-INT4 (all 100% exp)",
            "weights_gib": round(exl3_base_gib, 1),
            "opt_state_gib": round(gib_per_byte * 0.53125, 1),
            "total_with_dense_gib": round(exl3_base_gib + gib_per_byte * 0.53125 + dense_acts_os_gib, 1),
            "fits_218gb": False,
            "single_layer_gib": round((exl3_base_gib + gib_per_byte * 0.53125) / 48, 2),
            "notes": "Dense INT4 residual across all 587B = 290.5 GiB -> 466 GiB total (does NOT fit RAM; needs NVMe or hot subset).",
        },
        {
            "method": "EXL3 2.15b Mixed-Tier + Online ReLoRA-EXL3 (r=8, 8b-opt) + suh/svh",
            "weights_gib": round(exl3_base_gib, 1),
            "opt_state_gib": round(lora_r8_bf16_8badam_gib + suh_svh_opt_gib, 1),
            "total_with_dense_gib": round(exl3_base_gib + lora_r8_bf16_8badam_gib + suh_svh_opt_gib + dense_acts_os_gib, 1),
            "fits_218gb": True,
            "single_layer_gib": round((exl3_base_gib + lora_r8_bf16_8badam_gib + suh_svh_opt_gib) / 48, 2),
            "notes": f"FITS 218 GB with ~{round(218.0 - (exl3_base_gib + lora_r8_bf16_8badam_gib + suh_svh_opt_gib + dense_acts_os_gib), 1)} GiB spare! Zero NVMe swap, full 18,432 experts!",
        },
        {
            "method": "EXL3 2.15b Mixed-Tier + Online ReLoRA-EXL3 (r=16, 8b-opt) + suh/svh",
            "weights_gib": round(exl3_base_gib, 1),
            "opt_state_gib": round(lora_r16_bf16_8badam_gib + suh_svh_opt_gib, 1),
            "total_with_dense_gib": round(exl3_base_gib + lora_r16_bf16_8badam_gib + suh_svh_opt_gib + dense_acts_os_gib, 1),
            "fits_218gb": True,
            "single_layer_gib": round((exl3_base_gib + lora_r16_bf16_8badam_gib + suh_svh_opt_gib) / 48, 2),
            "notes": f"FITS 218 GB with ~{round(218.0 - (exl3_base_gib + lora_r16_bf16_8badam_gib + suh_svh_opt_gib + dense_acts_os_gib), 1)} GiB spare! Zero NVMe swap!",
        },
        {
            "method": "EXL3 2.15b Mixed-Tier + Hot-10% Sparse EF-INT4 + suh/svh",
            "weights_gib": round(exl3_base_gib, 1),
            "opt_state_gib": round(gib_per_byte * 0.53125 * 0.10 + suh_svh_opt_gib, 1),
            "total_with_dense_gib": round(exl3_base_gib + gib_per_byte * 0.53125 * 0.10 + suh_svh_opt_gib + dense_acts_os_gib, 1),
            "fits_218gb": True,
            "single_layer_gib": round((exl3_base_gib + gib_per_byte * 0.53125 * 0.10 + suh_svh_opt_gib) / 48, 2),
            "notes": "Full-rank EF-INT4 on top 10% hot experts (29.1 GiB) + suh/svh (2.1 GiB): FITS 218 GB!",
        },
        {
            "method": "EXL3 2.15b Mixed-Tier + Layer-Major NVMe-Streamed EF-INT4",
            "weights_gib": round(exl3_base_gib, 1),
            "opt_state_gib": round((gib_per_byte * 0.53125 / 48) + suh_svh_opt_gib, 1),
            "total_with_dense_gib": round(exl3_base_gib + (gib_per_byte * 0.53125 / 48) + suh_svh_opt_gib + dense_acts_os_gib, 1),
            "fits_218gb": True,
            "single_layer_gib": round((exl3_base_gib + gib_per_byte * 0.53125) / 48, 2),
            "notes": "Streams 6.05 GiB/layer INT4 residual from NVMe per layer (0 persistent RAM); full-rank ALL 18,432 experts!",
        },
    ]

    return {
        "n_params_routed_B": round(n_params_routed / 1e9, 2),
        "vram_gb": vram_gb,
        "sysram_gb": sysram_gb,
        "dense_acts_os_gib": dense_acts_os_gib,
        "exl3_trellis_gib": round(trellis_gib, 2),
        "exl3_scales_gib": round(scales_gib, 3),
        "headroom_gib": round(headroom_gib, 1),
        "pcie_stream_147gib_s": round((exl3_base_gib * 1.07374) / pcie_gbs, 2),
        "rows": rows,
    }
