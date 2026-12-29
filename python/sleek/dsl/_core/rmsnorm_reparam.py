# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative ``StepGraph`` cross-GEMM RMSNorm reparameterization (CODA).

Pure Python (Layer 3 / stdlib only). Rewrites ``GEMM1 -> Residual -> RMSNorm -> GEMM2``
sequences (both BF16 SwiGLU and MXFP8 ReLU^2 blocks) under an explicit
``OPT_CONTRACT("coda_rmsnorm_commute")`` guardrail, preserving G3 ``SlabPlan`` non-overlap
and computing exact kernel-count, transient-memory, and HBM activation traffic deltas.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .base import EmitError, Where
from .graph.slabs import Block, SlabPlan, StepGraph

CODA_RMSNORM_CONTRACT = "coda_rmsnorm_commute"


def _mx_sf_elems(rows: int, cols: int, block: int = 32) -> int:
    return (-(-rows // 128)) * (-(-(cols // block) // 4)) * 512


@dataclass(frozen=True)
class LayerConfig:
    """Transformer layer dimensions and architecture mode for canonical vs CODA comparison."""

    tokens: int          # T (e.g. 16384 or 32768)
    d_model: int         # d (e.g. 768, 2048, 4096, 8192)
    ffn_dim: int         # F (SwiGLU intermediate or ReLU^2 hidden)
    mlp_kind: str = "swiglu"   # "swiglu" | "relu2"
    dtype: str = "bfloat16"    # "bfloat16" | "mxfp8" | "float16"
    tile_n: int = 128          # row-block width for partialRMS / s_prev
    tile_m: int = 128          # col-block height for dgamma partials
    has_allreduce_before_norm: bool = False  # TP row-parallel boundary before RMSNorm
    column_parallel_w1: bool = False         # TP column-parallel W1 (safe to commute r!)


@dataclass(frozen=True)
class LayerCostReport:
    """Exact G3 SlabPlan + HBM activation traffic comparison for one Transformer layer."""

    mode: str                     # "canonical" | "coda"
    fwd_kernels: int
    bwd_kernels: int
    total_kernels: int
    slab_planned_bytes: int
    slab_naive_bytes: int
    fwd_hbm_act_bytes: int        # activation + intermediate + partial R/W bytes (excl. weights)
    bwd_hbm_act_bytes: int
    total_hbm_act_bytes: int


def _act_bytes(dtype: str) -> int:
    return 2 if dtype in ("bfloat16", "float16") else 2


def build_canonical_layer_graph(cfg: LayerConfig, name: str = "canonical_layer") -> tuple[StepGraph, SlabPlan, LayerCostReport]:
    """Build canonical (unfused RMSNorm + standalone activation) Transformer layer ``StepGraph``."""
    T, d, F = cfg.tokens, cfg.d_model, cfg.ffn_dim
    is_mx = (cfg.dtype == "mxfp8")
    act_dt = "bfloat16" if cfg.dtype != "float16" else "float16"
    b_act = 2
    g = StepGraph(name)

    # Persistent layer boundary tensors
    g.declare("x_in", (T, d), act_dt, persistent=True)
    g.declare("x_out", (T, d), act_dt, persistent=True)
    g.declare("dx_out", (T, d), act_dt, persistent=True)
    g.declare("dx_in", (T, d), act_dt, persistent=True)

    # Attention output -> residual -> RMSNorm2 -> MLP
    g.declare("attn_o", (T, d), act_dt)
    g.declare("x_mid", (T, d), act_dt)
    g.declare("rstd_mlp", (T,), "float32")
    g.declare("dx_mid", (T, d), act_dt)
    g.declare("dattn_o", (T, d), act_dt)

    if is_mx:
        g.declare("xm_q_row", (T, d), "uint8", pool="mx")
        g.declare("xm_sf_row", (_mx_sf_elems(T, d),), "uint8", pool="mx")
        g.declare("xm_q_col", (T, d), "uint8", pool="mx")
        g.declare("xm_sf_col", (_mx_sf_elems(d, T),), "uint8", pool="mx")
        g.declare("dxm_norm_q", (T, d), "uint8", pool="mx")
        g.declare("dxm_norm_sf", (_mx_sf_elems(T, d),), "uint8", pool="mx")
        norm_out_t = ("xm_q_row", "xm_sf_row", "xm_q_col", "xm_sf_col", "rstd_mlp")
        norm_saved_t = ("x_mid", "rstd_mlp", "xm_q_col", "xm_sf_col")
        norm_bwd_in = ("dx_mid",)
        norm_bwd_out = ("dxm_norm_q", "dxm_norm_sf")
    else:
        g.declare("x_mid_norm", (T, d), act_dt)
        g.declare("dx_mid_norm", (T, d), act_dt)
        norm_out_t = ("x_mid_norm", "rstd_mlp")
        norm_saved_t = ("x_mid", "x_mid_norm", "rstd_mlp")
        norm_bwd_in = ("dx_mid_norm",)
        norm_bwd_out = ("dx_mid",)

    # MLP intermediates
    gu_w = 2 * F if cfg.mlp_kind == "swiglu" else F
    g.declare("mlp_pre", (T, gu_w), act_dt)
    g.declare("mlp_act", (T, F), act_dt)
    g.declare("dmlp_act", (T, F), act_dt)
    g.declare("dmlp_pre", (T, gu_w), act_dt)
    if is_mx:
        g.declare("mlp_act_q", (T, F), "uint8", pool="mx")
        g.declare("mlp_act_sf", (_mx_sf_elems(T, F),), "uint8", pool="mx")

    # Forward / backward blocks
    g.add_block(Block(
        name="attn_out_proj_res",
        inputs=("x_in",),
        outputs=("attn_o", "x_mid"),
        saved=("x_in", "attn_o"),
        bwd_inputs=("dx_mid",),
        bwd_outputs=("dx_in", "dattn_o"),
        kind="gemm_res",
        dtype=cfg.dtype,
        comm_collective="allreduce" if cfg.has_allreduce_before_norm else None,
    ))
    g.add_block(Block(
        name="mlp_rmsnorm",
        inputs=("x_mid",),
        outputs=norm_out_t,
        saved=norm_saved_t,
        bwd_inputs=norm_bwd_in,
        bwd_outputs=norm_bwd_out,
        kind="rmsnorm",
        dtype=cfg.dtype,
    ))
    g.add_block(Block(
        name="mlp_up_proj",
        inputs=(norm_out_t[0],),
        outputs=("mlp_pre",),
        saved=("mlp_pre",),
        bwd_inputs=("dmlp_pre",),
        bwd_outputs=("dx_mid_norm",) if not is_mx else ("dx_mid",),
        kind="gemm_up",
        dtype=cfg.dtype,
        comm_collective="column_parallel" if cfg.column_parallel_w1 else None,
    ))
    g.add_block(Block(
        name="mlp_activation",
        inputs=("mlp_pre",),
        outputs=("mlp_act",) if not is_mx else ("mlp_act", "mlp_act_q", "mlp_act_sf"),
        saved=("mlp_pre",),
        bwd_inputs=("dmlp_act",),
        bwd_outputs=("dmlp_pre",),
        kind="activation",
        dtype=cfg.dtype,
    ))
    g.add_block(Block(
        name="mlp_down_proj_res",
        inputs=("mlp_act" if not is_mx else "mlp_act_q", "x_mid"),
        outputs=("x_out",),
        saved=("mlp_act",),
        bwd_inputs=("dx_out",),
        bwd_outputs=("dmlp_act",),
        kind="gemm_res",
        dtype=cfg.dtype,
    ))

    slab = g.plan_slabs()
    slab.verify_no_overlap()

    # Exact activation HBM traffic (read + write bytes across non-weight activation tensors for 1 sublayer pair:
    # attn_out+res -> RMSNorm -> up/gate -> act -> down+res -> next RMSNorm)
    # Two RMSNorm boundaries per Transformer layer (pre-attn + pre-MLP)
    mx_elem = 1 if is_mx else b_act
    # Forward activation traffic per layer:
    # - 2x GEMM+res (attn_out, down): read res (T*d*2), write res (T*d*2) = 4*T*d*2
    # - 2x standalone RMSNorm (bf16: read T*d*2, write T*d*2 + rstd T*4; mx8: read T*d*2, write 2*T*d*1 + rstd)
    # - 1x up_proj: read T*d*mx_elem, write T*gu_w*2
    # - 1x standalone activation (swiglu: read T*2F*2, write T*F*mx_elem; relu2: fused in up_proj)
    # - 1x down_proj: read T*F*mx_elem
    # - 1x qkv_proj + standalone RoPE: read T*d*mx_elem, write QKV T*3d*2, RoPE read+write QK 2*T*2d*2
    fwd_norm = 2 * (T * d * b_act + T * d * (2 if is_mx else b_act) + T * 4)
    fwd_act = (T * gu_w * b_act + T * F * mx_elem) if cfg.mlp_kind == "swiglu" else 0
    fwd_rope = 2 * (T * 2 * d * b_act)  # standalone RoPE read+write Q,K
    fwd_gemms = (
        2 * (T * d * b_act + T * d * b_act)  # attn_out & down residual read + write
        + T * d * mx_elem + T * gu_w * b_act  # up_proj
        + T * F * mx_elem                      # down_proj read
        + T * d * mx_elem + T * 3 * d * b_act  # qkv_proj
    )
    fwd_hbm = fwd_norm + fwd_act + fwd_rope + fwd_gemms

    # Backward activation traffic per layer (dgrad + norm bwd + act bwd + rope bwd):
    bwd_norm = 2 * (3 * T * d * b_act + T * d * (2 if is_mx else b_act) + T * 4 + d * 4)
    bwd_act = (T * F * b_act + T * gu_w * b_act + T * gu_w * b_act) if cfg.mlp_kind == "swiglu" else 0
    bwd_rope = 2 * (T * 2 * d * b_act)
    bwd_gemms = (
        T * d * mx_elem + T * F * b_act        # down dgrad
        + T * gu_w * mx_elem + T * d * b_act   # up dgrad
        + T * d * mx_elem + T * d * b_act      # attn_out dgrad
        + T * 3 * d * mx_elem + T * d * b_act  # qkv dgrad
    )
    bwd_hbm = bwd_norm + bwd_act + bwd_rope + bwd_gemms

    # Kernels per full layer (excl. attention & wgrads):
    # Fwd: norm1, qkv, rope, attn_out+res, norm2, up, (swiglu), down+res = 8 (swiglu) or 7 (relu2)
    # Bwd: down_dg, (swiglu_bwd), up_dg, norm2_bwd, attn_out_dg, rope_bwd, qkv_dg, norm1_bwd = 8 or 7
    fwd_k = 8 if cfg.mlp_kind == "swiglu" else 7
    bwd_k = 8 if cfg.mlp_kind == "swiglu" else 7
    rep = LayerCostReport(
        mode="canonical",
        fwd_kernels=fwd_k,
        bwd_kernels=bwd_k,
        total_kernels=fwd_k + bwd_k,
        slab_planned_bytes=slab.planned_transient_bytes,
        slab_naive_bytes=slab.naive_transient_bytes,
        fwd_hbm_act_bytes=fwd_hbm,
        bwd_hbm_act_bytes=bwd_hbm,
        total_hbm_act_bytes=fwd_hbm + bwd_hbm,
    )
    return g, slab, rep


def reparameterize_coda_rmsnorm(
    cfg: LayerConfig,
    *,
    contracts: tuple[str, ...] = (),
    where: Where | None = None,
    name: str = "coda_layer",
) -> tuple[StepGraph, SlabPlan, LayerCostReport]:
    """Apply CODA cross-GEMM RMSNorm + pairwise epilogue reparameterization under ``OPT_CONTRACT``.

    Enforces ALL guardrails:
      1. ``CODA_RMSNORM_CONTRACT`` must be explicitly declared in ``contracts`` (raises ``E-CONTRACT``).
      2. Refuses ``float16`` due to dynamic-range overflow risk before deferred ``r`` normalization.
      3. Refuses ``has_allreduce_before_norm=True`` (distributed TP AllReduce breaks ``r`` commutation).
         Note: ``column_parallel_w1=True`` IS legal because scalar row ``r[i]`` commutes across column shards.
    """
    if CODA_RMSNORM_CONTRACT not in contracts:
        raise EmitError(
            "E-CONTRACT",
            f"CODA cross-GEMM RMSNorm reparameterization changes rounding/quantization order and requires "
            f"explicit OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r})",
            where,
            f"declare contracts=({CODA_RMSNORM_CONTRACT!r},)",
        )
    if cfg.dtype == "float16":
        raise EmitError(
            "E-CONTRACT",
            f"OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r}) refuses float16: deferring row-wise r across W1 "
            "can overflow FP16 max (65504) on unnormalized residual activations",
            where,
            "use dtype='bfloat16' (8-bit FP32 exponent range) or dtype='mxfp8' (per-32-block E8M0 scale)",
        )
    if cfg.has_allreduce_before_norm:
        raise EmitError(
            "E-CONTRACT",
            f"OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r}) refuses AllReduce between GEMM1 and RMSNorm: "
            "partial row-sum-of-squares cannot be computed on unreduced TP shards",
            where,
            "keep standalone RMSNorm after row-parallel AllReduce, or apply CODA only across local / column-parallel W1 boundaries",
        )

    T, d, F = cfg.tokens, cfg.d_model, cfg.ffn_dim
    is_mx = (cfg.dtype == "mxfp8")
    act_dt = "bfloat16"
    b_act = 2
    n_blks_d = max(1, d // cfg.tile_n)
    n_blks_f = max(1, F // cfg.tile_n)
    m_blks = max(1, T // cfg.tile_m)
    g = StepGraph(name)

    # Persistent layer boundary tensors
    g.declare("x_in", (T, d), act_dt, persistent=True)
    g.declare("x_out", (T, d), act_dt, persistent=True)
    g.declare("dx_out", (T, d), act_dt, persistent=True)
    g.declare("dx_in", (T, d), act_dt, persistent=True)

    # CODA fused outputs of GEMM1 (attn_out + res + gamma + partialRMS)
    g.declare("x_mid", (T, d), act_dt)
    g.declare("r_part_mlp", (T, n_blks_d), "float32")
    g.declare("rstd_mlp", (T,), "float32")
    g.declare("dx_mid", (T, d), act_dt)
    g.declare("s_part_mlp", (T, n_blks_f), "float32")
    g.declare("s_mlp", (T,), "float32")
    g.declare("dgamma_part_mlp", (m_blks, d), "float32")
    g.declare("dgamma_mlp", (d,), "float32")

    if is_mx:
        # MX8 fused directly in GEMM1 epilogue (no standalone mx_norm kernel!)
        g.declare("h2_q_row", (T, d), "uint8", pool="mx")
        g.declare("h2_sf_row", (_mx_sf_elems(T, d),), "uint8", pool="mx")
        g.declare("h2_q_col", (T, d), "uint8", pool="mx")
        g.declare("h2_sf_col", (_mx_sf_elems(d, T),), "uint8", pool="mx")
        g1_outs = ("x_mid", "h2_q_row", "h2_sf_row", "h2_q_col", "h2_sf_col", "r_part_mlp")
        g1_saved = ("x_mid", "h2_q_col", "h2_sf_col")
        g2_in = "h2_q_row"
    else:
        g.declare("h2_scaled", (T, d), act_dt)
        g1_outs = ("x_mid", "h2_scaled", "r_part_mlp")
        g1_saved = ("x_mid",)
        g2_in = "h2_scaled"

    # CODA fused GEMM2 (up/gate + deferred r + compact SwiGLU / ReLU^2 -> [T, F], NO [T, 2F] intermediate!)
    if cfg.mlp_kind == "swiglu":
        # SwiGLU forward stores compact [T, F] (and saved pre-act only if training requires it, or compact output)
        g.declare("mlp_act", (T, F), act_dt)
        g.declare("dmlp_act", (T, F), act_dt)
        g.declare("dmlp_gu", (T, 2 * F), act_dt)
        if is_mx:
            g.declare("mlp_act_q", (T, F), "uint8", pool="mx")
            g.declare("mlp_act_sf", (_mx_sf_elems(T, F),), "uint8", pool="mx")
    else:
        g.declare("mlp_pre", (T, F), act_dt)
        g.declare("mlp_act", (T, F), act_dt)
        g.declare("dmlp_act", (T, F), act_dt)
        if is_mx:
            g.declare("mlp_act_q", (T, F), "uint8", pool="mx")
            g.declare("mlp_act_sf", (_mx_sf_elems(T, F),), "uint8", pool="mx")

    # Reparameterized forward/backward blocks
    g.add_block(Block(
        name="coda_attn_out_res_partial_rms",
        inputs=("x_in",),
        outputs=g1_outs,
        saved=g1_saved,
        bwd_inputs=("dx_mid",),
        bwd_outputs=("dx_in",),
    ))
    g.add_block(Block(
        name="aux_reduce_rstd_mlp",
        inputs=("r_part_mlp",),
        outputs=("rstd_mlp",),
        saved=("rstd_mlp",),
        bwd_inputs=("dgamma_part_mlp",),
        bwd_outputs=("dgamma_mlp",),
    ))
    g.add_block(Block(
        name="coda_mlp_up_rms_act",
        inputs=(g2_in, "rstd_mlp"),
        outputs=("mlp_act",) if not is_mx else ("mlp_act", "mlp_act_q", "mlp_act_sf"),
        saved=("mlp_act", "rstd_mlp"),
        bwd_inputs=("dmlp_gu",) if cfg.mlp_kind == "swiglu" else ("dmlp_act",),
        bwd_outputs=("dx_mid", "dgamma_part_mlp"),
    ))
    g.add_block(Block(
        name="coda_mlp_down_res_partial_rms",
        inputs=("mlp_act" if not is_mx else "mlp_act_q", "x_mid"),
        outputs=("x_out",),
        saved=("mlp_act",),
        bwd_inputs=("dx_out",),
        bwd_outputs=("dmlp_gu", "s_part_mlp") if cfg.mlp_kind == "swiglu" else ("dmlp_act", "s_part_mlp"),
    ))
    g.add_block(Block(
        name="aux_reduce_s_prev",
        inputs=("s_part_mlp",),
        outputs=("s_mlp",),
        saved=(),
        bwd_inputs=("s_part_mlp",),
        bwd_outputs=("s_mlp",),
    ))

    slab = g.plan_slabs()
    slab.verify_no_overlap()

    # Exact activation HBM traffic under CODA reparameterization:
    # - 2x GEMM1 (attn_out, down): read res (T*d*2), write h1 (T*d*2), write h2 (T*d*(2 if mx else 2)), write r_part (T*n_blks_d*4)
    # - 2x tiny aux rstd reduction: read r_part (T*n_blks_d*4), write rstd (T*4)
    # - 1x GEMM2 up+rms+act: read h2 (T*d*mx_elem) + rstd (T*4), write compact mlp_act (T*F*mx_elem) [NO T*2F write/read!]
    # - 1x down_proj: read mlp_act (T*F*mx_elem)
    # - 1x qkv+rms+rope: read h2 (T*d*mx_elem) + rstd (T*4), write rotated QKV (T*3d*2) [NO standalone RoPE!]
    mx_elem = 1 if is_mx else b_act
    part_d = T * n_blks_d * 4
    part_f = T * n_blks_f * 4
    col_part_d = m_blks * d * 4
    fwd_hbm = (
        2 * (T * d * b_act + T * d * b_act + T * d * (2 if is_mx else b_act) + part_d)  # 2x GEMM1 + partials
        + 2 * (part_d + T * 4)                                                          # 2x aux rstd reduce
        + (T * d * mx_elem + T * 4 + T * F * mx_elem)                                   # fused up+rms+act (compact!)
        + (T * F * mx_elem)                                                             # down read
        + (T * d * mx_elem + T * 4 + T * 3 * d * b_act)                                 # fused qkv+rms+rope
    )
    # Backward activation traffic under CODA:
    # - down_dg + swiglu_bwd + s_part: read dx_out (T*d*mx_elem) + saved Z (T*2F*2 if swiglu else T*F*2), write dZ (T*2F*mx_elem if swiglu else T*F*mx_elem) + s_part
    # - up_dg + rms_bwd + res + dgamma_part: read dZ + h1 + skip + r + gamma + s, write dx + dgamma_part (NO standalone norm bwd!)
    # - attn_out_dg + s_part + qkv_dg + rms_bwd + dgamma_part
    gu_w = 2 * F if cfg.mlp_kind == "swiglu" else F
    bwd_hbm = (
        (T * d * mx_elem + T * gu_w * b_act + T * gu_w * mx_elem + part_f)              # down_dg + act_bwd + s_part
        + (T * gu_w * mx_elem + 2 * T * d * b_act + T * d * b_act + col_part_d)         # up_dg + rms_bwd + dgamma_part
        + (T * d * mx_elem + T * d * b_act + T * d * b_act + part_d)                    # attn_out_dg + s_part
        + (T * 3 * d * mx_elem + 2 * T * d * b_act + T * d * b_act + col_part_d)        # qkv_dg + rms_bwd + dgamma_part
        + 2 * (part_d + T * 4) + 2 * (col_part_d + d * 4)                               # tiny aux reductions
    )

    # Kernels per full layer (4 fused GEMMs + 2 tiny aux reductions fwd; 4 fused GEMMs + 4 tiny aux reductions bwd)
    # Note: aux reductions are ~3-8 us each (1/128th traffic of activation tensors)
    fwd_k = 6  # 4 fused GEMMs + 2 tiny rstd reductions (down from 8/7 full-activation kernels)
    bwd_k = 8  # 4 fused GEMMs + 4 tiny partial reductions (zero full-activation norm/act/rope kernels!)
    rep = LayerCostReport(
        mode="coda",
        fwd_kernels=fwd_k,
        bwd_kernels=bwd_k,
        total_kernels=fwd_k + bwd_k,
        slab_planned_bytes=slab.planned_transient_bytes,
        slab_naive_bytes=slab.naive_transient_bytes,
        fwd_hbm_act_bytes=fwd_hbm,
        bwd_hbm_act_bytes=bwd_hbm,
        total_hbm_act_bytes=fwd_hbm + bwd_hbm,
    )
    return g, slab, rep


def _is_rmsnorm_block(blk: Block) -> bool:
    return blk.kind == "rmsnorm" or "rmsnorm" in blk.name.lower()


def _is_allreduce_block(blk: Block) -> bool:
    return (
        blk.kind == "allreduce"
        or blk.comm_collective == "allreduce"
        or "allreduce" in blk.name.lower()
    )


def rewrite_step_graph_coda(
    step_graph: StepGraph,
    *,
    contracts: tuple[str, ...] = (),
    tile_n: int = 128,
    tile_m: int = 128,
    where: Where | None = None,
) -> tuple[StepGraph, SlabPlan]:
    """Rewrite a ``StepGraph`` in-place (returning a new ``StepGraph`` and verified ``SlabPlan``)
    by commuting RMSNorm across ``GEMM1 -> RMSNorm -> GEMM2`` boundaries under ``OPT_CONTRACT``.

    Enforces all strict guardrails on the actual ``StepGraph`` / ``Block`` IR:
      1. Requires explicit ``OPT_CONTRACT("coda_rmsnorm_commute")`` on ``contracts`` or ``step_graph.contracts``.
      2. Refuses ``float16`` / ``f16`` activations or block dtypes (overflow risk before deferred ``r``).
      3. Refuses TP ``AllReduce`` between GEMM1 and RMSNorm (either an intervening AllReduce block
         or ``comm_collective="allreduce"`` on GEMM1 / RMSNorm).
      4. Allows column-parallel ``W1`` (``comm_collective="column_parallel"`` on GEMM2) when no
         AllReduce precedes RMSNorm.
    """
    effective_contracts = tuple(dict.fromkeys((*step_graph.contracts, *contracts)))
    if CODA_RMSNORM_CONTRACT not in effective_contracts:
        raise EmitError(
            "E-CONTRACT",
            f"CODA StepGraph rewrite requires explicit OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r})",
            where,
            f"pass contracts=({CODA_RMSNORM_CONTRACT!r},) or declare it on StepGraph",
        )

    # Check float16 across declared TensorSpecs and Block dtypes
    for spec in step_graph.specs.values():
        if spec.dtype in ("float16", "f16"):
            raise EmitError(
                "E-CONTRACT",
                f"OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r}) refuses float16 tensor {spec.name!r}: "
                "deferring row-wise r across W1 can overflow FP16 max (65504)",
                where,
                "use bfloat16/float32 activations (or MXFP8 block-scaled operands)",
            )
    for blk in step_graph.blocks:
        if blk.dtype in ("float16", "f16"):
            raise EmitError(
                "E-CONTRACT",
                f"OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r}) refuses float16 block {blk.name!r}: "
                "deferring row-wise r across W1 can overflow FP16 max (65504)",
                where,
                "use dtype='bfloat16' or dtype='mxfp8'",
            )

    # Discover all (gemm1_idx, norm_idx, gemm2_idx) triplets
    blocks = list(step_graph.blocks)
    matches: dict[int, tuple[int, int, int]] = {}  # norm_idx -> (g1_idx, norm_idx, g2_idx)
    claimed: set[int] = set()
    for norm_idx, norm_blk in enumerate(blocks):
        if not _is_rmsnorm_block(norm_blk) or not norm_blk.inputs or not norm_blk.outputs:
            continue
        x_in = norm_blk.inputs[0]
        # Find producer of x_in (walking backwards from norm_idx)
        g1_idx = None
        for idx in range(norm_idx - 1, -1, -1):
            if x_in in blocks[idx].outputs:
                g1_idx = idx
                break
        if g1_idx is None:
            continue
        # Check for AllReduce on producer, norm, or any intervening block (including direct chain)
        if _is_allreduce_block(blocks[g1_idx]) or _is_allreduce_block(norm_blk):
            raise EmitError(
                "E-CONTRACT",
                f"OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r}) refuses AllReduce between GEMM1 "
                f"({blocks[g1_idx].name!r}) and RMSNorm ({norm_blk.name!r}): "
                "partial row-sum-of-squares cannot be computed on unreduced TP shards",
                where,
                "keep standalone RMSNorm after row-parallel AllReduce, or apply CODA only across local / column-parallel W1 boundaries",
            )
        for mid_idx in range(g1_idx + 1, norm_idx):
            if _is_allreduce_block(blocks[mid_idx]):
                raise EmitError(
                    "E-CONTRACT",
                    f"OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r}) refuses AllReduce block "
                    f"{blocks[mid_idx].name!r} between GEMM1 ({blocks[g1_idx].name!r}) and RMSNorm ({norm_blk.name!r})",
                    where,
                    "keep standalone RMSNorm after row-parallel AllReduce",
                )
        # If producer itself is a standalone AllReduce, check above already caught it; now find GEMM2 consumer
        norm_primary_out = norm_blk.outputs[0]
        g2_idx = None
        for idx in range(norm_idx + 1, len(blocks)):
            if norm_primary_out in blocks[idx].inputs:
                g2_idx = idx
                break
        if g2_idx is None:
            continue
        if g1_idx in claimed or norm_idx in claimed or g2_idx in claimed:
            continue
        matches[norm_idx] = (g1_idx, norm_idx, g2_idx)
        claimed.update((g1_idx, norm_idx, g2_idx))

    if not matches:
        raise EmitError(
            "E-CONTRACT",
            f"OPT_CONTRACT({CODA_RMSNORM_CONTRACT!r}) found no fusible GEMM1 -> RMSNorm -> GEMM2 sequence in StepGraph {step_graph.name!r}",
            where,
            "ensure the StepGraph has a producer block feeding an rmsnorm block feeding a consumer GEMM block",
        )

    # Build rewritten StepGraph preserving all original declarations plus CODA partial/scaled buffers
    out_g = StepGraph(f"{step_graph.name}_coda", contracts=effective_contracts)
    for spec in step_graph.specs.values():
        out_g.declare(
            spec.name, spec.shape, spec.dtype,
            persistent=spec.persistent, align=spec.align, pool=spec.pool,
        )

    def _decl_if_missing(name: str, shape: tuple[int, ...], dtype: str, *, pool: str = "default") -> str:
        if name not in out_g.specs:
            out_g.declare(name, shape, dtype, pool=pool)
        return name

    # Index replacements by original block index
    replace_map: dict[int, Block] = {}
    for g1_idx, norm_idx, g2_idx in matches.values():
        g1 = blocks[g1_idx]
        norm_blk = blocks[norm_idx]
        g2 = blocks[g2_idx]

        x_in = norm_blk.inputs[0]
        x_spec = step_graph.specs[x_in]
        if len(x_spec.shape) != 2:
            raise EmitError(
                "E-CONTRACT",
                f"CODA RMSNorm input {x_in!r} must be 2-D [M, d], got shape {x_spec.shape}",
                where,
            )
        T, d = int(x_spec.shape[0]), int(x_spec.shape[1])
        is_mx = any(
            step_graph.specs[o].pool == "mx" or step_graph.specs[o].dtype in ("uint8", "float8_e4m3fn", "e4m3")
            for o in norm_blk.outputs
        )

        # Reuse existing float32 (T,) rstd output if present, else declare a fresh one
        rstd_name = next(
            (o for o in norm_blk.outputs if step_graph.specs[o].dtype in ("float32", "f32") and step_graph.specs[o].shape == (T,)),
            None,
        )
        if rstd_name is None:
            rstd_name = _decl_if_missing(f"{norm_blk.name}_rstd", (T,), "float32")

        r_part_name = _decl_if_missing(f"{norm_blk.name}_r_part", (T, max(1, d // tile_n)), "float32")
        dgamma_part_name = _decl_if_missing(f"{norm_blk.name}_dgamma_part", (max(1, T // tile_m), d), "float32")
        dgamma_name = _decl_if_missing(f"{norm_blk.name}_dgamma", (d,), "float32")

        if is_mx:
            h2_q = _decl_if_missing(f"{norm_blk.name}_h2_q_row", (T, d), "uint8", pool="mx")
            h2_sf = _decl_if_missing(f"{norm_blk.name}_h2_sf_row", (_mx_sf_elems(T, d),), "uint8", pool="mx")
            h2_outs = (h2_q, h2_sf, r_part_name)
            h2_in = h2_q
        else:
            h2_bf16 = _decl_if_missing(f"{norm_blk.name}_h2_scaled", (T, d), "bfloat16")
            h2_outs = (h2_bf16, r_part_name)
            h2_in = h2_bf16

        norm_primary_out = norm_blk.outputs[0]
        g1_new_outputs = tuple(dict.fromkeys((*g1.outputs, *h2_outs)))
        g1_new_saved = tuple(dict.fromkeys((*g1.saved, x_in)))
        replace_map[g1_idx] = Block(
            name=f"coda_{g1.name}",
            inputs=g1.inputs,
            outputs=g1_new_outputs,
            saved=g1_new_saved,
            bwd_inputs=g1.bwd_inputs,
            bwd_outputs=g1.bwd_outputs,
            bwd_side_reads=g1.bwd_side_reads,
            bwd_side_release_after=g1.bwd_side_release_after,
            kind="coda_gemm_partial_rms",
            contracts=effective_contracts,
            comm_collective=g1.comm_collective,
            dtype=g1.dtype,
        )
        replace_map[norm_idx] = Block(
            name=f"coda_reduce_rstd_{norm_blk.name}",
            inputs=(r_part_name,),
            outputs=(rstd_name,),
            saved=(rstd_name,),
            bwd_inputs=(dgamma_part_name,),
            bwd_outputs=(dgamma_name,),
            kind="coda_reduce_rstd",
            contracts=effective_contracts,
            dtype="float32",
        )
        g2_new_inputs = tuple(dict.fromkeys(
            (*(h2_in if t == norm_primary_out else t for t in g2.inputs), rstd_name)
        ))
        g2_new_saved = tuple(dict.fromkeys((*g2.saved, x_in, rstd_name)))
        g2_new_bwd_outputs = tuple(dict.fromkeys((*g2.bwd_outputs, dgamma_part_name)))
        replace_map[g2_idx] = Block(
            name=f"coda_{g2.name}",
            inputs=g2_new_inputs,
            outputs=g2.outputs,
            saved=g2_new_saved,
            bwd_inputs=g2.bwd_inputs,
            bwd_outputs=g2_new_bwd_outputs,
            bwd_side_reads=g2.bwd_side_reads,
            bwd_side_release_after=g2.bwd_side_release_after,
            kind="coda_gemm_rms_scale",
            contracts=effective_contracts,
            comm_collective=g2.comm_collective,
            dtype=g2.dtype,
        )

    for idx, blk in enumerate(blocks):
        out_g.add_block(replace_map.get(idx, blk))

    slab = out_g.plan_slabs()
    slab.verify_no_overlap()
    return out_g, slab
