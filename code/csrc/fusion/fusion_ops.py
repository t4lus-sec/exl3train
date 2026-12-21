"""Python loader & clean API for Fused Non-GEMM MoE CUDA kernels (sm_120a)."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional

import torch
from torch.utils.cpp_extension import load

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


@lru_cache(maxsize=1)
def get_fusion_ext():
    """Compile (cached) and return the sm_120a fused MoE CUDA extension."""
    build_dir = os.path.join(_THIS_DIR, "build")
    os.makedirs(build_dir, exist_ok=True)
    src_main = os.path.join(_THIS_DIR, "moe_fusion.cu")
    src_lora = os.path.join(_THIS_DIR, "grouped_lora.cu")
    return load(
        name="exl3_moe_fusion_ext",
        sources=[src_main, src_lora],
        extra_cuda_cflags=[
            "-O3",
            "-gencode", "arch=compute_120a,code=sm_120a",
            "--expt-relaxed-constexpr",
            "-lineinfo",
        ],
        extra_cflags=["-O3"],
        build_directory=build_dir,
        verbose=False,
    )


def build_moe_routing(
    topk_idx: torch.Tensor,
    topk_weights: torch.Tensor,
    num_experts: int,
):
    """Build all zero-CPU-sync GPU routing metadata for MoE forward & backward."""
    ext = get_fusion_ext()
    T, top_k = topk_idx.shape
    flat_e = topk_idx.reshape(-1).to(torch.int32)
    row_expert_id, perm_i64 = torch.sort(flat_e)
    perm = perm_i64.to(torch.int32).contiguous()
    row_expert_id = row_expert_id.contiguous()
    flat_probs = topk_weights.reshape(-1).to(torch.float32).contiguous()

    src_tok, inv_perm_flat, sorted_probs, counts, offsets = ext.routing_finalize(
        row_expert_id, perm, flat_probs, int(num_experts), int(top_k)
    )
    return {
        "row_expert_id": row_expert_id,
        "perm": perm,
        "inv_perm": inv_perm_flat.view(T, top_k),
        "src_tok": src_tok,
        "sorted_probs": sorted_probs,
        "counts": counts,
        "offsets": offsets,
    }


def _quant_mode_int(quant_dtype: str | torch.dtype) -> int:
    if quant_dtype in ("int8", torch.int8, 0):
        return 0
    if quant_dtype in ("fp8", "fp8_e4m3", "e4m3", torch.float8_e4m3fn, 1):
        return 1
    raise ValueError(f"Unsupported quant_dtype: {quant_dtype}")


def fused_gather_had128_quant(
    x: torch.Tensor,
    src_tok: torch.Tensor,
    row_expert_id: torch.Tensor,
    suh: torch.Tensor,
    quant_dtype: str | torch.dtype = "int8",
    block_scale: bool = True,
    save_x_gathered: bool = False,
    save_x_rot: bool = False,
):
    ext = get_fusion_ext()
    x_q, scales, x_gathered, x_rot = ext.fused_gather_had128_quant(
        x.contiguous(),
        src_tok,
        row_expert_id,
        suh.contiguous(),
        _quant_mode_int(quant_dtype),
        block_scale,
        save_x_gathered,
        save_x_rot,
    )
    return (
        x_q,
        scales,
        x_gathered if save_x_gathered else None,
        x_rot if save_x_rot else None,
    )


def _act_type_int(activation: str | int) -> int:
    if activation in ("silu", "swiglu", 0):
        return 0
    if activation in ("situ_softcap", "situ", "softcap", 1):
        return 1
    raise ValueError(f"Unsupported activation: {activation!r}; expected 'silu' or 'situ_softcap'")


def fused_swiglu_had128_quant(
    gu: torch.Tensor,
    row_expert_id: torch.Tensor,
    suh_dn: torch.Tensor,
    quant_dtype: str | torch.dtype = "int8",
    block_scale: bool = True,
    save_act: bool = False,
    save_act_rot: bool = False,
    activation: str | int = "silu",
    cap_g: float = 4.0,
    cap_u: float = 25.0,
    u_sep: Optional[torch.Tensor] = None,
):
    """Fused SwiGLU or Inkling-2 situ_softcap(cap_g, cap_u) + suh_dn + H_128 + quant.

    Pass `u_sep=None` for concatenated `gu [T_cat, 2*I]`, or `gu=G [T_cat, I], u_sep=U [T_cat, I]`
    for separate gate/up tensors (zero torch.cat HBM overhead!).
    """
    ext = get_fusion_ext()
    act_q, scales, act_out, act_rot_out = ext.fused_swiglu_had128_quant(
        gu.contiguous(),
        u_sep.contiguous() if u_sep is not None else None,
        row_expert_id,
        suh_dn.contiguous(),
        _quant_mode_int(quant_dtype),
        block_scale,
        save_act,
        save_act_rot,
        _act_type_int(activation),
        float(cap_g),
        float(cap_u),
    )
    return (
        act_q,
        scales,
        act_out if save_act else None,
        act_rot_out if save_act_rot else None,
    )


def fused_swiglu_bwd_had128_quant(
    d_act: torch.Tensor,
    gu: torch.Tensor,
    row_expert_id: torch.Tensor,
    svh_gu: torch.Tensor,
    suh_dn: Optional[torch.Tensor] = None,
    quant_dtype: str | torch.dtype = "int8",
    block_scale: bool = True,
    save_dgu: bool = False,
    save_dgu_rot: bool = False,
    recomp_act_mode: int = 0,  # 0=none, 1=act, 2=act_rot, 3=act_rot_q+blk_scales
    activation: str | int = "silu",
    cap_g: float = 4.0,
    cap_u: float = 25.0,
):
    """Fused SwiGLU or Inkling-2 situ_softcap backward + svh_gu + H_128 + quant (concatenated GU)."""
    ext = get_fusion_ext()
    dgu_q, dgu_scales, _, _, dgu_out, _, dgu_rot_out, _, act_recomp, act_recomp_q, act_recomp_sc = (
        ext.fused_swiglu_bwd_had128_quant(
            d_act.contiguous(),
            gu.contiguous(),
            None,
            row_expert_id,
            svh_gu.contiguous(),
            None,
            suh_dn.contiguous() if suh_dn is not None else None,
            _quant_mode_int(quant_dtype),
            block_scale,
            False,
            save_dgu,
            save_dgu_rot,
            int(recomp_act_mode),
            _act_type_int(activation),
            float(cap_g),
            float(cap_u),
        )
    )
    if recomp_act_mode == 3:
        recomp = (act_recomp_q, act_recomp_sc)
    elif recomp_act_mode > 0:
        recomp = act_recomp
    else:
        recomp = None
    return (
        dgu_q,
        dgu_scales,
        dgu_out if save_dgu else None,
        dgu_rot_out if save_dgu_rot else None,
        recomp,
    )


def fused_swiglu_bwd_sep_had128_quant(
    d_act: torch.Tensor,
    g: torch.Tensor,
    u: torch.Tensor,
    row_expert_id: torch.Tensor,
    svh_g: torch.Tensor,
    svh_u: torch.Tensor,
    suh_dn: Optional[torch.Tensor] = None,
    quant_dtype: str | torch.dtype = "int8",
    block_scale: bool = True,
    save_dg_du: bool = False,
    save_dg_du_rot: bool = False,
    recomp_act_mode: int = 0,
    activation: str | int = "situ_softcap",
    cap_g: float = 4.0,
    cap_u: float = 25.0,
):
    """Fused SwiGLU/situ_softcap backward for separate (G, U) & (svh_g, svh_u) tensors (Inkling-2!).

    Returns: (dG_q, dG_scales, dU_q, dU_scales, dG_out, dU_out, dG_rot, dU_rot, recomp)
    """
    ext = get_fusion_ext()
    dg_q, dg_sc, du_q, du_sc, dg_out, du_out, dg_rot, du_rot, act_rc, act_rc_q, act_rc_sc = (
        ext.fused_swiglu_bwd_had128_quant(
            d_act.contiguous(),
            g.contiguous(),
            u.contiguous(),
            row_expert_id,
            svh_g.contiguous(),
            svh_u.contiguous(),
            suh_dn.contiguous() if suh_dn is not None else None,
            _quant_mode_int(quant_dtype),
            block_scale,
            True,
            save_dg_du,
            save_dg_du_rot,
            int(recomp_act_mode),
            _act_type_int(activation),
            float(cap_g),
            float(cap_u),
        )
    )
    if recomp_act_mode == 3:
        recomp = (act_rc_q, act_rc_sc)
    elif recomp_act_mode > 0:
        recomp = act_rc
    else:
        recomp = None
    return (
        dg_q, dg_sc, du_q, du_sc,
        dg_out if save_dg_du else None,
        du_out if save_dg_du else None,
        dg_rot if save_dg_du_rot else None,
        du_rot if save_dg_du_rot else None,
        recomp,
    )


def fused_weighted_scatter_fwd(
    y_exp: torch.Tensor,
    inv_perm: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    ext = get_fusion_ext()
    return ext.fused_weighted_scatter_fwd(y_exp.contiguous(), inv_perm.contiguous(), topk_weights)


def fused_gather_bwd_reduce(
    dx_exp: torch.Tensor,
    inv_perm: torch.Tensor,
) -> torch.Tensor:
    ext = get_fusion_ext()
    return ext.fused_gather_bwd_reduce(dx_exp.contiguous(), inv_perm.contiguous())


def fused_scatter_bwd_had128_quant(
    dy_out: torch.Tensor,
    y_exp: Optional[torch.Tensor],
    src_tok: torch.Tensor,
    perm: torch.Tensor,
    sorted_probs: torch.Tensor,
    row_expert_id: torch.Tensor,
    svh_dn: torch.Tensor,
    quant_dtype: str | torch.dtype = "int8",
    block_scale: bool = True,
    compute_d_probs: bool = True,
    save_dy_exp: bool = False,
    save_dy_rot: bool = False,
):
    ext = get_fusion_ext()
    dy_q, dy_scales, d_probs_flat, dy_exp, dy_rot = ext.fused_scatter_bwd_had128_quant(
        dy_out.contiguous(),
        y_exp.contiguous() if (compute_d_probs and y_exp is not None) else None,
        src_tok,
        perm,
        sorted_probs,
        row_expert_id,
        svh_dn.contiguous(),
        _quant_mode_int(quant_dtype),
        block_scale,
        compute_d_probs,
        save_dy_exp,
        save_dy_rot,
    )
    return (
        dy_q,
        dy_scales,
        d_probs_flat if compute_d_probs else None,
        dy_exp if save_dy_exp else None,
        dy_rot if save_dy_rot else None,
    )


def fused_expert_scale_fwd(
    x: torch.Tensor,
    scale: torch.Tensor,
    row_expert_id: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    ext = get_fusion_ext()
    return ext.fused_expert_scale_fwd(x.contiguous(), scale.contiguous(), row_expert_id, inplace)


def fused_expert_scale_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    scale: torch.Tensor,
    offsets: torch.Tensor,
    src_tok: Optional[torch.Tensor] = None,
    write_scaled_dx: bool = True,
    inplace_dx: bool = False,
):
    ext = get_fusion_ext()
    d_scale, dx_out = ext.fused_expert_scale_bwd(
        dy.contiguous(),
        x.contiguous(),
        scale.contiguous(),
        offsets.contiguous(),
        src_tok.contiguous() if src_tok is not None else None,
        write_scaled_dx,
        inplace_dx,
    )
    return d_scale, (dx_out if write_scaled_dx else None)


def had128_rows(
    x: torch.Tensor,
    pre_scale: Optional[torch.Tensor] = None,
    post_scale: Optional[torch.Tensor] = None,
    rows_per_group: int = 1,
    inv_pre: bool = False,
    inv_post: bool = False,
) -> torch.Tensor:
    ext = get_fusion_ext()
    return ext.had128_rows(
        x.contiguous(),
        pre_scale.contiguous() if pre_scale is not None else None,
        post_scale.contiguous() if post_scale is not None else None,
        int(rows_per_group),
        inv_pre,
        inv_post,
    )


def grouped_lora_in_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    trans_w: bool = False,
    alpha: float = 1.0,
) -> torch.Tensor:
    ext = get_fusion_ext()
    return ext.grouped_lora_in_mm(x.contiguous(), w.contiguous(), offsets.contiguous(), bool(trans_w), float(alpha))


def grouped_lora_out_mm(
    h: torch.Tensor,
    w: torch.Tensor,
    offsets: torch.Tensor,
    trans_w: bool = False,
    alpha: float = 1.0,
    out_add: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ext = get_fusion_ext()
    return ext.grouped_lora_out_mm(
        h.contiguous(),
        w.contiguous(),
        offsets.contiguous(),
        bool(trans_w),
        float(alpha),
        out_add.contiguous() if out_add is not None else None,
    )


def grouped_lora_wgrad_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    offsets: torch.Tensor,
    trans_out: bool = False,
    alpha: float = 1.0,
) -> torch.Tensor:
    ext = get_fusion_ext()
    return ext.grouped_lora_wgrad_mm(a.contiguous(), b.contiguous(), offsets.contiguous(), bool(trans_out), float(alpha))
