"""Standard MoE benchmark workloads and routing generators (uniform & Zipf-skewed).

All shapes follow the shared swarm interface:
  - offsets: [E] int32 exclusive-end cumsum (matches torch._grouped_mm directly)
  - sorted_token_idx: [T_cat] int32 mapping grouped row -> original token index in [0, T)
  - sorted_probs: [T_cat] float32 router weights in grouped order
  - sorted_expert_idx: [T_cat] int32 expert id for each grouped row
  - counts: [E] int32 token count per expert
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch


def pad_to_128(x: int) -> int:
    return ((x + 127) // 128) * 128


@dataclass(frozen=True)
class MoEWorkload:
    name: str
    E: int
    k: int
    H: int            # original hidden dim
    I: int            # original intermediate dim (per gate/up branch; gate_up has N = 2*I)
    H_exl3: int       # 128-multiple hidden dim for EXL3
    I_exl3: int       # 128-multiple intermediate dim for EXL3
    notes: str = ""

    @property
    def needs_pad(self) -> bool:
        return (self.H != self.H_exl3) or (self.I != self.I_exl3)

    def mean_me(self, T: int) -> float:
        return (T * self.k) / self.E

    def layer_flops_fwd_bwd(self, T: int, use_exl3_dims: bool = False) -> dict[str, float]:
        """FLOPs for gate_up + down base GEMMs (fwd + dgrad = 2x fwd, excluding small LoRA)."""
        H = self.H_exl3 if use_exl3_dims else self.H
        I = self.I_exl3 if use_exl3_dims else self.I
        T_cat = T * self.k
        # gate_up: [T_cat, H] @ [H, 2*I] -> 2 * T_cat * H * 2*I
        # down:    [T_cat, I] @ [I, H]   -> 2 * T_cat * I * H
        fwd = 2.0 * T_cat * (3.0 * H * I)
        dgrad = fwd
        return {"fwd": fwd, "dgrad": dgrad, "total": fwd + dgrad}

    def weight_elements_per_layer(self, use_exl3_dims: bool = False) -> int:
        H = self.H_exl3 if use_exl3_dims else self.H
        I = self.I_exl3 if use_exl3_dims else self.I
        return self.E * 3 * H * I


WORKLOADS: dict[str, MoEWorkload] = {
    "qwen3_30b_a3b": MoEWorkload(
        name="qwen3_30b_a3b",
        E=128, k=8, H=2048, I=768,
        H_exl3=2048, I_exl3=768,
        notes="Qwen3-30B-A3B: exact 128-multiples (16x128, 6x128).",
    ),
    "gemma4_26b_a4b": MoEWorkload(
        name="gemma4_26b_a4b",
        E=128, k=8, H=2816, I=704,
        H_exl3=2816, I_exl3=768,
        notes="Gemma-4-26B-A4B: H=2816 (22x128), I=704 padded to 768 (6x128) for EXL3.",
    ),
    "qwen35_35b_a3b": MoEWorkload(
        name="qwen35_35b_a3b",
        E=128, k=8, H=2048, I=1024,
        H_exl3=2048, I_exl3=1024,
        notes="Qwen3.5-35B-A3B / DeepSeek-small style: exact 128-multiples (16x128, 8x128).",
    ),
    "deepseek_v3_like": MoEWorkload(
        name="deepseek_v3_like",
        E=128, k=8, H=4096, I=1536,
        H_exl3=4096, I_exl3=1536,
        notes="DeepSeek-style wide MoE: exact 128-multiples (32x128, 12x128).",
    ),
    "gpt_oss_120b": MoEWorkload(
        name="gpt_oss_120b",
        E=128, k=4, H=2880, I=2880,
        H_exl3=2944, I_exl3=2944,
        notes="GPT-OSS-120B: H=I=2880 padded to 2944 (23x128) for EXL3.",
    ),
    "gpt_oss_120b_3072": MoEWorkload(
        name="gpt_oss_120b_3072",
        E=128, k=4, H=3072, I=3072,
        H_exl3=3072, I_exl3=3072,
        notes="GPT-OSS-120B clean 128-multiple proxy (24x128).",
    ),
    "mixtral_8x7b": MoEWorkload(
        name="mixtral_8x7b",
        E=8, k=2, H=4096, I=14336,
        H_exl3=4096, I_exl3=14336,
        notes="Mixtral-8x7B: large-M_e regime, exact 128-multiples (32x128, 112x128).",
    ),
    "olmoe_1b_7b": MoEWorkload(
        name="olmoe_1b_7b",
        E=64, k=8, H=2048, I=1024,
        H_exl3=2048, I_exl3=1024,
        notes="OLMoE-1B-7B-0924: 16 layers, exact 128-multiples (16x128, 8x128), real-weight eval model.",
    ),
    "inkling2_small_587b": MoEWorkload(
        name="inkling2_small_587b",
        E=384, k=8, H=4608, I=2304,
        H_exl3=4608, I_exl3=2304,
        notes="Quill Inkling-2-Small 587B (48L, 18,432 exp, top-8, separate gate/up/down, situ_softcap(4,25), 2.15 bpw mixed-tier).",
    ),
    "inkling2_small_587b_keff6": MoEWorkload(
        name="inkling2_small_587b_keff6",
        E=384, k=6, H=4608, I=2304,
        H_exl3=4608, I_exl3=2304,
        notes="Quill Inkling-2-Small 587B (k_eff=6 active routed experts + shared expert, 2.15 bpw mixed-tier).",
    ),
}

STANDARD_T = (512, 2048, 4096)
STANDARD_K_BPW = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0)


@dataclass
class RoutingPlan:
    T: int
    E: int
    k: int
    mode: str                     # "uniform" or "zipf"
    topk_ids: torch.Tensor        # [T, k] int32
    topk_probs: torch.Tensor      # [T, k] float32 (rows sum to 1)
    offsets: torch.Tensor         # [E] int32 exclusive-end cumsum (torch._grouped_mm compatible)
    counts: torch.Tensor          # [E] int32 tokens per expert
    sorted_token_idx: torch.Tensor   # [T_cat] int32 -> token in [0, T)
    sorted_slot_idx: torch.Tensor    # [T_cat] int32 -> flat slot in [0, T*k)
    sorted_probs: torch.Tensor       # [T_cat] float32
    sorted_expert_idx: torch.Tensor  # [T_cat] int32
    active_expert_ids: torch.Tensor  # [G] int32 (experts with count > 0)
    active_sizes: list[int]          # [G] python ints (for grouped-nf4-gemm)

    @property
    def T_cat(self) -> int:
        return self.T * self.k

    def skew_stats(self) -> dict[str, float]:
        c = self.counts.float()
        return {
            "active_experts": int((self.counts > 0).sum().item()),
            "min_me": int(self.counts.min().item()),
            "median_me": float(c.median().item()),
            "mean_me": float(c.mean().item()),
            "p90_me": float(torch.quantile(c, 0.90).item()),
            "max_me": int(self.counts.max().item()),
            "max_over_mean": float(c.max().item() / max(c.mean().item(), 1e-6)),
        }


def make_routing(
    T: int,
    E: int,
    k: int,
    mode: str = "uniform",
    zipf_s: float = 1.05,
    seed: int = 42,
    device: str | torch.device = "cuda",
) -> RoutingPlan:
    """Generate realistic uniform or Zipf-skewed top-k MoE routing.

    Every token selects k distinct experts without replacement; router probs are
    softmax-normalized realistic top-k weights.
    """
    dev = torch.device(device)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if mode == "uniform":
        # Balanced random top-k routing (slight natural multinomial jitter, or near-exact balance)
        logits = torch.randn((T, E), generator=gen, dtype=torch.float32)
    elif mode == "zipf":
        # Realistic LLM MoE skew: Zipf popularity prior over experts + per-token noise
        # Produces realistic 3x-8x max/mean skew and occasional cold/empty experts at small T
        ranks = torch.arange(1, E + 1, dtype=torch.float32)
        prior = (1.0 / ranks.pow(zipf_s))
        prior = prior / prior.sum()
        # Gumbel-top-k sampling without replacement from Zipf prior
        u = torch.empty((T, E), dtype=torch.float32).uniform_(1e-6, 1.0 - 1e-6, generator=gen)
        gumbel = -torch.log(-torch.log(u))
        logits = torch.log(prior).unsqueeze(0) + gumbel
    else:
        raise ValueError(f"Unknown routing mode {mode!r}, expected 'uniform' or 'zipf'")

    top_vals, top_ids = torch.topk(logits, k=k, dim=-1)
    top_probs = torch.softmax(top_vals, dim=-1).to(torch.float32)
    top_ids = top_ids.to(torch.int32)

    # Sort all T*k assignments by expert id (stable)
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
        T=T,
        E=E,
        k=k,
        mode=mode,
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
