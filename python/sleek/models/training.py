# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.models.training``: Shared transformer training layout and declarative StepGraph builders.

Sleek-owned parameter arena layout and training step primitives,
declarative ``StepGraph`` / ``SlabPlan`` construction, and OOM budget guards without
any dependency on ``torch``.
"""
from __future__ import annotations

import math

import sleek.arena
from sleek.graph import Block, SlabPlan, StepGraph
from sleek.graph.runner import StepGraphRunner, check_step_graph_budget

DEFAULT_ALIGN_ELEMS = 64
TIED_HEAD_ALIASES = {"lm_head": "token_embedding"}


def blocked_scale_shape(mn: int, sf_k: int) -> tuple[int, int, int, int, int]:
    """Shape of the 128x4 blocked MXFP8 scale tensor for an ``(mn, sf_k)`` scale matrix."""
    return (-(-mn // 128), -(-sf_k // 4), 32, 4, 4)


def _sf_len(rows: int, blocks: int) -> int:
    return math.prod(blocked_scale_shape(rows, blocks))


def build_transformer_param_layout(
    *,
    vocab_size: int,
    n_layer: int,
    d_model: int,
    mlp_hidden: int,
    tied_head: bool = True,
    align_elems: int = DEFAULT_ALIGN_ELEMS,
) -> sleek.arena.Layout:
    """Build a ``sleek.arena.Layout`` for a GPT/Llama-style transformer with ``decay`` and ``nodecay`` groups.

    Deterministic parameter ordering:
      - ``decay``: ``token_embedding``, optional untied ``lm_head``, then per-layer
        ``blocks.{i}.{qkv,attn_out,up,down}``;
      - ``nodecay``: per-layer ``blocks.{i}.{attn_norm,mlp_norm}``, then ``final_norm``.
    When ``tied_head`` is True, ``lm_head`` is an alias of ``token_embedding``.
    """
    V, L, C, F = vocab_size, n_layer, d_model, mlp_hidden
    decayed = [("token_embedding", (V, C))]
    if not tied_head:
        decayed.append(("lm_head", (V, C)))
    for i in range(L):
        decayed += [
            (f"blocks.{i}.qkv", (C, 3 * C)),
            (f"blocks.{i}.attn_out", (C, C)),
            (f"blocks.{i}.up", (C, F)),
            (f"blocks.{i}.down", (F, C)),
        ]
    norms = []
    for i in range(L):
        norms += [
            (f"blocks.{i}.attn_norm", (C,)),
            (f"blocks.{i}.mlp_norm", (C,)),
        ]
    norms.append(("final_norm", (C,)))

    return sleek.arena.Layout(
        [("decay", decayed), ("nodecay", norms)],
        align=align_elems,
        aliases=TIED_HEAD_ALIASES if tied_head else None,
    )


def build_transformer_step_graph(
    *,
    tokens: int,
    channels: int,
    ffn: int,
    layers: int,
    vocab: int,
    head_rows: int = 4096,
    name: str = "transformer_step",
) -> tuple[StepGraph, SlabPlan]:
    """Build the declarative ``StepGraph`` and automatic G3 ``SlabPlan`` for a transformer training step."""
    g = StepGraph(name)
    T, C, F, V, HR = tokens, channels, ffn, vocab, min(tokens, head_rows)
    chunks = max(1, (T + HR - 1) // HR)

    # Persistent model inputs / residual stream entry
    g.declare("ids", (T,), "int64", persistent=True)
    g.declare("targets", (T,), "int64", persistent=True)
    g.declare("x_embed", (T, C), "bfloat16", persistent=True)
    g.declare("dx_embed", (T, C), "bfloat16", persistent=True)
    g.declare("loss", (1,), "float32", persistent=True)

    # Embed block
    g.declare("x_0", (T, C), "bfloat16")
    g.declare("dx_0", (T, C), "bfloat16")
    g.add_block(Block(
        name="embed",
        inputs=("ids",),
        outputs=("x_0",),
        saved=("ids",),
        bwd_inputs=("dx_0",),
        bwd_outputs=("dx_embed",),
    ))

    # L transformer layers: attn_i + mlp_i
    for i in range(layers):
        x_in = f"x_{i}"
        x_mid = f"x_mid_{i}"
        x_out = f"x_{i + 1}"
        dx_in = f"dx_{i}"
        dx_mid = f"dx_mid_{i}"
        dx_out = f"dx_{i + 1}"

        # Attention forward transients & saved states
        qkv = f"qkv_{i}"
        o_buf = f"o_{i}"
        lse_buf = f"lse_{i}"
        rstd_a = f"rstd_a_{i}"
        xa_col_q = f"xa_col_q_{i}"
        xa_col_sf = f"xa_col_sf_{i}"
        dqkv = f"dqkv_{i}"
        do_buf = f"do_{i}"
        bwd_o_col_q = f"bwd_o_col_q_{i}"
        bwd_dqkv_col_q = f"bwd_dqkv_col_q_{i}"

        g.declare(x_mid, (T, C), "bfloat16")
        g.declare(dx_mid, (T, C), "bfloat16")
        g.declare(qkv, (T, 3 * C), "float16")
        g.declare(o_buf, (T, C), "bfloat16")
        g.declare(lse_buf, (T, max(1, C // 64)), "float32")
        g.declare(rstd_a, (T,), "float32")
        g.declare(xa_col_q, (T, C), "uint8", pool="mx")
        g.declare(xa_col_sf, (_sf_len(C, T // 32),), "uint8", pool="mx")
        g.declare(dqkv, (T, 3 * C), "bfloat16")
        g.declare(do_buf, (T, C), "bfloat16")
        g.declare(bwd_o_col_q, (T, C), "uint8", pool="mx")
        g.declare(bwd_dqkv_col_q, (T, 3 * C), "uint8", pool="mx")

        # Side-stream wgrad parity: layer i's wgrad reads are released once layer i-2's backward finishes
        attn_rel = f"attn_{i - 2}" if i >= 2 else None
        g.add_block(Block(
            name=f"attn_{i}",
            inputs=(x_in,),
            outputs=(x_mid, qkv, o_buf, lse_buf, rstd_a, xa_col_q, xa_col_sf),
            saved=(x_in, qkv, o_buf, lse_buf, rstd_a, xa_col_q, xa_col_sf),
            bwd_inputs=(dx_mid,),
            bwd_outputs=(dx_in, dqkv, do_buf, bwd_o_col_q, bwd_dqkv_col_q),
            bwd_side_reads=(xa_col_q, xa_col_sf, bwd_o_col_q, bwd_dqkv_col_q),
            bwd_side_release_after=attn_rel,
        ))

        # MLP forward transients & saved states
        pre = f"pre_{i}"
        act_row_q = f"act_row_q_{i}"
        rstd_m = f"rstd_m_{i}"
        xm_col_q = f"xm_col_q_{i}"
        xm_col_sf = f"xm_col_sf_{i}"
        dpre_main_q = f"dpre_main_q_{i}"
        dpre_side_q = f"dpre_side_q_{i}"
        act_t_q = f"act_t_q_{i}"
        dpre_side_sf = f"dpre_side_sf_{i}"
        act_t_sf = f"act_t_sf_{i}"

        g.declare(x_out, (T, C), "bfloat16")
        g.declare(dx_out, (T, C), "bfloat16")
        g.declare(pre, (T, F), "bfloat16")
        g.declare(act_row_q, (T, F), "uint8", pool="mx")
        g.declare(rstd_m, (T,), "float32")
        g.declare(xm_col_q, (T, C), "uint8", pool="mx")
        g.declare(xm_col_sf, (_sf_len(C, T // 32),), "uint8", pool="mx")
        g.declare(dpre_main_q, (F, T), "uint8", pool="mx")
        g.declare(dpre_side_q, (F, T), "uint8", pool="mx")
        g.declare(act_t_q, (F, T), "uint8", pool="mx")
        g.declare(dpre_side_sf, (_sf_len(F, T // 32),), "uint8", pool="mx")
        g.declare(act_t_sf, (_sf_len(F, T // 32),), "uint8", pool="mx")

        mlp_rel = f"mlp_{i - 2}" if i >= 2 else None
        g.add_block(Block(
            name=f"mlp_{i}",
            inputs=(x_mid,),
            outputs=(x_out, pre, act_row_q, rstd_m, xm_col_q, xm_col_sf),
            saved=(x_mid, pre, rstd_m, xm_col_q, xm_col_sf),
            bwd_inputs=(dx_out,),
            bwd_outputs=(dx_mid, dpre_main_q, dpre_side_q, act_t_q, dpre_side_sf, act_t_sf),
            bwd_side_reads=(xm_col_q, xm_col_sf, dpre_side_q, act_t_q, dpre_side_sf, act_t_sf),
            bwd_side_release_after=mlp_rel,
        ))

    # Chunked LM head + loss (each chunk produces logits [HR, V] + dual MX dlogits -> shared across chunks)
    head_x_in = f"x_{layers}"
    head_dx_out = f"dx_{layers}"
    for c in range(chunks):
        logits_c = f"head_logits_{c}"
        dlog_row_q = f"head_dlog_row_q_{c}"
        dlog_col_q = f"head_dlog_col_q_{c}"
        partials_c = f"head_partials_{c}"
        g.declare(logits_c, (HR, V), "bfloat16")
        g.declare(dlog_row_q, (HR, V), "uint8", pool="mx")
        g.declare(dlog_col_q, (HR, V), "uint8", pool="mx")
        g.declare(partials_c, (HR, max(1, V // 128)), "float32")
        g.add_block(Block(
            name=f"head_chunk_{c}",
            inputs=(head_x_in, "targets"),
            outputs=(logits_c, partials_c, dlog_row_q, dlog_col_q, "loss"),
            saved=(),
            bwd_inputs=(),
            bwd_outputs=(head_dx_out,),
        ))

    plan = g.plan_slabs()
    plan.verify_no_overlap()
    return g, plan


def build_mlp_slice_graph(
    tokens: int,
    channels: int,
    ffn: int,
    *,
    up_fn,
    down_fn,
    bwd_fn,
) -> tuple[StepGraph, SlabPlan]:
    """Executable G5 vertical slice of an MLP forward + backward chain using Sleek kernels."""
    T, C, F = tokens, channels, ffn
    g = StepGraph("mlp_slice")
    g.declare("x_0", (T, C), "uint8", persistent=True)
    g.declare("x_0_sf", (_sf_len(T, C // 32),), "uint8", persistent=True)
    g.declare("r_0", (T, C), "bfloat16", persistent=True)
    g.declare("x_2", (T, C), "bfloat16", persistent=True)
    g.declare("dy_2", (T, C), "uint8", persistent=True)
    g.declare("dy_2_sf", (_sf_len(T, C // 32),), "uint8", persistent=True)

    g.declare("pre_0", (T, F), "bfloat16")
    g.declare("act_q_0", (T, F), "uint8", pool="mx")
    g.declare("act_sf_0", (_sf_len(T, F // 32),), "uint8", pool="mx")
    g.declare("main_q_0", (F, T), "uint8", pool="mx")
    g.declare("main_sf_0", (_sf_len(T, F // 32),), "uint8", pool="mx")
    g.declare("side_q_0", (F, T), "uint8", pool="mx")
    g.declare("side_sf_0", (_sf_len(F, T // 32),), "uint8", pool="mx")
    g.declare("act_t_q_0", (F, T), "uint8", pool="mx")
    g.declare("act_t_sf_0", (_sf_len(F, T // 32),), "uint8", pool="mx")

    g.declare("out_main_q", (F, T), "uint8", persistent=True)
    g.declare("out_side_q", (F, T), "uint8", persistent=True)
    g.declare("out_act_t_q", (F, T), "uint8", persistent=True)

    g.add_block(Block(
        name="mlp_up",
        inputs=("x_0", "x_0_sf"),
        outputs=("pre_0", "act_q_0", "act_sf_0"),
        saved=("pre_0",),
        bwd_inputs=("dy_2", "dy_2_sf"),
        bwd_outputs=(
            "main_q_0", "main_sf_0", "side_q_0", "side_sf_0", "act_t_q_0", "act_t_sf_0",
            "out_main_q", "out_side_q", "out_act_t_q",
        ),
        forward_fn=up_fn,
        backward_fn=bwd_fn,
    ))
    g.add_block(Block(
        name="mlp_down",
        inputs=("act_q_0", "act_sf_0", "r_0"),
        outputs=("x_2",),
        saved=(),
        bwd_inputs=(),
        bwd_outputs=(),
        forward_fn=down_fn,
        backward_fn=None,
    ))
    plan = g.plan_slabs()
    plan.verify_no_overlap()
    return g, plan


__all__ = [
    "DEFAULT_ALIGN_ELEMS",
    "StepGraphRunner",
    "TIED_HEAD_ALIASES",
    "blocked_scale_shape",
    "build_mlp_slice_graph",
    "build_transformer_param_layout",
    "build_transformer_step_graph",
    "check_step_graph_budget",
]
