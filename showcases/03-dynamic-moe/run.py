#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 3: Single-CUDA-Graph Dynamic Top-k MoE — wheel-runnable and zero-PyTorch.

Demonstrates three capabilities end-to-end using public Sleek APIs only:

  Step 1 (Static StepGraph & Slab Packing via ``sleek.graph``):
    Declares a 5-block dynamic Top-k MoE forward+backward ``StepGraph``, proves zero live
    byte-range overlap with ``plan.verify_no_overlap()``, checks device memory budget via
    ``check_step_graph_budget()``, and reports transient slab memory savings (MiB and %).

  Step 2 (Single-CUDA-Graph Dynamic Top-k MoE — BF16 and MXFP8):
    Captures the complete dynamic-capacity Top-k MoE FFN forward + backward pass (router GEMM,
    ``sleek.algorithms`` routing ``batched_topk -> radix_sort -> inv_perm -> histogram -> scan``,
    token permute, grouped expert FFN, zero-atomic unpermute-combine, and full backward) into ONE
    ``sleek.cuda.CUDAGraph`` with zero PyTorch ops and zero host syncs inside the graph.
    Replays 3 distinct dynamic routing seeds, verifies ``0`` differing bytes vs eager execution on
    every output and gradient tensor, measures median CUDA Graph replay latency, and prints
    deterministic SHA-256 digests (``SHOWCASE_03_BF16_DIGEST`` and ``SHOWCASE_03_MX8_DIGEST``).

  Step 3 (CPU ``sm_100f`` ``tcgen05`` Readiness Table):
    Plans and emits all 7 ``grouped_*`` catalog kernels for datacenter Blackwell (``sm_100f``) on
    the CPU, verifying ``tcgen05`` UMMA selection and ``0`` ``warp_mma`` occurrences alongside desk
    (``sm_120a``) live execution configurations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from dataclasses import dataclass

import numpy as np

import sleek
from sleek import algorithms
from sleek.dsl import Catalog, artefacts, make_plan
from sleek.graph import Block, SlabPlan, StepGraph, check_step_graph_budget
import sleek.hosted as hosted


GROUPED_CATALOG_KERNELS: tuple[str, ...] = (
    "grouped_bf16_dgrad",
    "grouped_bf16_gemm",
    "grouped_bf16_relu2",
    "grouped_bf16_wgrad",
    "grouped_mx8_gemm",
    "grouped_mx8_relu2",
    "grouped_mx8_wgrad",
)

DYNAMIC_SEEDS: tuple[int, int, int] = (101, 202, 303)
OUTPUT_NAMES: tuple[str, ...] = ("y", "dx", "dw_router", "dw_up", "dw_down")


@dataclass(frozen=True)
class MoEConfig:
    tokens: int = 256
    channels: int = 128
    ffn: int = 256
    num_experts: int = 16
    top_k: int = 2

    def __post_init__(self) -> None:
        if self.channels % 32 != 0 or self.ffn % 32 != 0:
            raise ValueError("MoEConfig: channels and ffn must be multiples of 32")
        if self.num_experts % 8 != 0:
            raise ValueError("MoEConfig: num_experts must be a multiple of 8")
        if self.top_k != 2 or self.top_k > self.num_experts:
            raise ValueError("MoEConfig: top_k == 2 and top_k <= num_experts required")


# --------------------------------------------------------------------------- Step 1: 5-block MoE StepGraph (CPU)
def build_moe_step_graph(
    tokens: int = 4096,
    channels: int = 768,
    ffn: int = 1536,
    num_experts: int = 64,
    top_k: int = 2,
    *,
    name: str = "showcase_03_moe_step",
) -> tuple[StepGraph, SlabPlan]:
    """Declare a 5-block dynamic Top-k MoE forward+backward ``StepGraph`` and pack disjoint transients."""
    T, C, F, E, K = tokens, channels, ffn, num_experts, top_k
    TK = T * K
    g = StepGraph(name)

    # Persistent inputs, weights, outputs, and weight gradients
    g.declare("x", (T, C), "bf16", persistent=True)
    g.declare("w_router", (E, C), "bf16", persistent=True)
    g.declare("w_up", (E, F, C), "bf16", persistent=True)
    g.declare("w_down", (E, C, F), "bf16", persistent=True)
    g.declare("y", (T, C), "bf16", persistent=True)
    g.declare("dy", (T, C), "bf16", persistent=True)
    g.declare("dx", (T, C), "bf16", persistent=True)
    g.declare("dw_router", (E, C), "bf16", persistent=True)
    g.declare("dw_up", (E, F, C), "bf16", persistent=True)
    g.declare("dw_down", (E, C, F), "bf16", persistent=True)

    # Forward transient buffers
    g.declare("logits", (T, E), "bf16")
    g.declare("topk_vals", (T, K), "f32")
    g.declare("topk_idx", (T, K), "i32")
    g.declare("gates", (T, K), "f32")
    g.declare("sorted_exp", (TK,), "i32")
    g.declare("perm", (TK,), "i32")
    g.declare("inv_perm", (TK,), "i32")
    g.declare("exp_counts", (E,), "i32")
    g.declare("exp_offsets", (E + 1,), "i32")
    g.declare("x_perm", (TK, C), "bf16")
    g.declare("pre_perm", (TK, F), "bf16")
    g.declare("act_perm", (TK, F), "bf16")
    g.declare("y_perm", (TK, C), "bf16")

    # Backward transient buffers (disjoint lifetimes reuse forward slab bytes)
    g.declare("dy_perm", (TK, C), "bf16")
    g.declare("dact_perm", (TK, F), "bf16")
    g.declare("dpre_perm", (TK, F), "bf16")
    g.declare("dx_perm", (TK, C), "bf16")
    g.declare("dgates", (T, K), "f32")
    g.declare("dlogits", (T, E), "bf16")
    g.declare("dx_router", (T, C), "bf16")
    g.declare("dx_experts", (T, C), "bf16")

    g.add_block(Block(
        name="router",
        inputs=("x", "w_router"),
        outputs=("logits",),
        saved=("x", "w_router"),
        bwd_inputs=("dlogits",),
        bwd_outputs=("dx_router", "dw_router"),
    ))
    g.add_block(Block(
        name="topk_route",
        inputs=("logits",),
        outputs=("topk_vals", "topk_idx", "gates", "sorted_exp", "perm", "inv_perm", "exp_counts", "exp_offsets"),
        saved=("topk_idx", "gates", "perm", "inv_perm", "exp_counts", "exp_offsets"),
        bwd_inputs=("dgates",),
        bwd_outputs=("dlogits",),
    ))
    g.add_block(Block(
        name="permute_in",
        inputs=("x", "perm"),
        outputs=("x_perm",),
        saved=("perm", "x_perm"),
        bwd_inputs=("dx_perm",),
        bwd_outputs=("dx_experts",),
    ))
    g.add_block(Block(
        name="expert_ffn",
        inputs=("x_perm", "w_up", "w_down", "exp_offsets"),
        outputs=("pre_perm", "act_perm", "y_perm"),
        saved=("x_perm", "pre_perm", "act_perm", "w_up", "w_down", "exp_offsets"),
        bwd_inputs=("dy_perm",),
        bwd_outputs=("dact_perm", "dpre_perm", "dx_perm", "dw_up", "dw_down"),
    ))
    g.add_block(Block(
        name="unpermute_combine",
        inputs=("y_perm", "gates", "inv_perm", "dx_router", "dx_experts"),
        outputs=("y",),
        saved=("y_perm", "gates", "inv_perm"),
        bwd_inputs=("dy",),
        bwd_outputs=("dy_perm", "dgates", "dx"),
    ))

    plan = g.plan_slabs()
    plan.verify_no_overlap()
    return g, plan


def summarize_step_graph() -> dict:
    g, plan = build_moe_step_graph()
    headroom_bytes = check_step_graph_budget(plan, device_total_bytes=16 << 30)
    mib = float(1 << 20)
    naive_mib = plan.naive_transient_bytes / mib
    planned_mib = plan.planned_transient_bytes / mib
    saved_mib = plan.saved_bytes / mib
    savings_pct = (100.0 * plan.saved_bytes / plan.naive_transient_bytes) if plan.naive_transient_bytes else 0.0
    return {
        "blocks": len(g.blocks),
        "scheduled_ops": len(plan.schedule),
        "transient_buffers": len(plan.placements),
        "persistent_mib": round(plan.persistent_bytes / mib, 2),
        "naive_transient_mib": round(naive_mib, 2),
        "planned_transient_mib": round(planned_mib, 2),
        "saved_mib": round(saved_mib, 2),
        "savings_pct": round(savings_pct, 2),
        "headroom_16gib_mib": round(headroom_bytes / mib, 2),
        "overlap_verified": True,
    }


# --------------------------------------------------------------------------- Step 2: Single-CUDAGraph MoE (GPU)
def _bf16_cuda_from_f32(arr_f32: np.ndarray, device: str = "cuda"):
    return sleek.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32)).to(sleek.bfloat16).to(device)


def _route_tokens_inplace(
    logits_f32,
    num_experts: int,
    top_k: int,
    *,
    slots_i32,
    topk_vals,
    topk_idx,
    sorted_exp,
    perm,
    sorted_slots,
    inv_perm,
    counts,
    offsets_head,
    ws_rs,
    ws_lb,
) -> None:
    """Zero-allocation, zero-host-sync device routing via ``sleek.algorithms``."""
    TK = int(logits_f32.shape[0]) * top_k
    algorithms.batched_topk(
        logits_f32, top_k, largest=True, indices=True, index_dtype=sleek.int32,
        out=topk_vals, values_out=topk_idx,
    )
    exp_flat = topk_idx.reshape((TK,))
    algorithms.radix_sort(
        exp_flat, out=sorted_exp, values=slots_i32, values_out=perm, descending=False, workspace=ws_rs,
    )
    algorithms.radix_sort(
        perm, out=sorted_slots, values=slots_i32, values_out=inv_perm, descending=False, workspace=ws_rs,
    )
    algorithms.histogram(exp_flat, bins=num_experts, lower=0, upper=num_experts, out=counts)
    algorithms.scan(counts, y=offsets_head, op="add", inclusive=False, workspace=ws_lb)


class DynamicMoEBF16:
    """Pre-allocated pure-Sleek single-CUDA-Graph dynamic Top-k BF16 MoE FFN (forward + backward)."""

    def __init__(self, cfg: MoEConfig, device: str = "cuda") -> None:
        self.cfg = cfg
        T, C, F, E, K = cfg.tokens, cfg.channels, cfg.ffn, cfg.num_experts, cfg.top_k
        TK = T * K

        self.x = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)
        self.w_router = sleek.zeros((E, C), dtype=sleek.bfloat16, device=device)
        self.w_up = sleek.zeros((E * F, C), dtype=sleek.bfloat16, device=device)
        self.w_down = sleek.zeros((E * C, F), dtype=sleek.bfloat16, device=device)
        self.dy = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)

        self.y = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)
        self.dx = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)
        self.dw_router = sleek.zeros((E, C), dtype=sleek.bfloat16, device=device)
        self.dw_up = sleek.zeros((E * F, C), dtype=sleek.bfloat16, device=device)
        self.dw_down = sleek.zeros((E * C, F), dtype=sleek.bfloat16, device=device)

        self.slots_i32 = sleek.from_numpy(np.arange(TK, dtype=np.int32)).to(device)
        self.tok_ids_const = sleek.from_numpy((np.arange(TK, dtype=np.int32) // K).reshape(TK, 1)).to(device)
        self.tok_offsets = sleek.from_numpy(np.arange(0, TK + 1, K, dtype=np.int32)).to(device)
        self.offsets_one = sleek.from_numpy(np.array([0, T], dtype=np.int32)).to(device)

        off_init = np.zeros((E + 1,), dtype=np.int32)
        off_init[E] = TK
        self.offsets = sleek.from_numpy(off_init).to(device)
        self.offsets_head = self.offsets[:E]

        self.logits_bf16 = sleek.zeros((T, E), dtype=sleek.bfloat16, device=device)
        self.logits_f32 = sleek.zeros((T, E), dtype=sleek.float32, device=device)
        self.topk_vals = sleek.zeros((T, K), dtype=sleek.float32, device=device)
        self.topk_idx = sleek.zeros((T, K), dtype=sleek.int32, device=device)
        self.gates = sleek.zeros((T, K), dtype=sleek.float32, device=device)
        self.sorted_exp = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.perm = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.sorted_slots = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.inv_perm = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.counts = sleek.zeros((E,), dtype=sleek.int32, device=device)
        self.tok_of_slot = sleek.zeros((TK, 1), dtype=sleek.int32, device=device)
        self.g_perm = sleek.zeros((TK, 1), dtype=sleek.float32, device=device)

        self.x_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.pre_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.act_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.y_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.y_scaled = sleek.zeros((TK, C), dtype=sleek.float32, device=device)

        self.dy_for_slot = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.dy_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.dg_perm = sleek.zeros((TK,), dtype=sleek.float32, device=device)
        self.dgates = sleek.zeros((TK, 1), dtype=sleek.float32, device=device)
        self.dtopk = sleek.zeros((T, K), dtype=sleek.float32, device=device)
        self.dlogits = sleek.zeros((T, E), dtype=sleek.bfloat16, device=device)
        self.dact_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.dpre_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.dx_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)

        rs_bytes = algorithms.radix_sort.plan(
            algorithms.spec((TK,), sleek.int32), values=algorithms.spec((TK,), sleek.int32),
        ).workspace_bytes
        lb_bytes = algorithms.scan.plan(
            algorithms.spec((E,), sleek.int32), op="add", inclusive=False,
        ).workspace_bytes
        self._ws_rs_buf = sleek.zeros((rs_bytes,), dtype=sleek.uint8, device=device)
        self._ws_lb_buf = sleek.zeros((lb_bytes,), dtype=sleek.uint8, device=device)

        self._k_router_fwd = hosted.kernel("bf16_gemm").prepare(a=self.x, b=self.w_router, c=self.logits_bf16)
        self._k_logits_f32 = hosted.kernel("moe_bf16_to_f32").prepare(x=self.logits_bf16, out=self.logits_f32)
        self._k_gate_softmax = hosted.kernel("moe_gate_softmax").prepare(x=self.topk_vals, gates=self.gates)
        self._k_tok_of_slot = hosted.kernel("moe_gather_i32_1d").prepare(
            ids=self.perm, x=self.tok_ids_const, out=self.tok_of_slot,
        )
        self._k_g_perm = hosted.kernel("moe_gather_f32_1d").prepare(
            ids=self.perm, x=self.gates.reshape((TK, 1)), out=self.g_perm,
        )
        self._k_perm_x = hosted.kernel("moe_permute_bf16").prepare(
            ids=self.tok_of_slot.reshape((TK,)), x=self.x, out=self.x_perm,
        )
        self._k_up_fwd = hosted.kernel("grouped_bf16_relu2").prepare(
            a=self.x_perm, b=self.w_up, offsets=self.offsets, pre=self.pre_perm, y=self.act_perm,
        )
        self._k_down_fwd = hosted.kernel("grouped_bf16_gemm").prepare(
            a=self.act_perm, b=self.w_down, offsets=self.offsets, y=self.y_perm,
        )
        self._k_y_scale = hosted.kernel("moe_scale_rows_f32").prepare(
            x=self.y_perm, s=self.g_perm.reshape((TK,)), out=self.y_scaled,
        )
        self._k_unperm_y = hosted.kernel("moe_unpermute_bf16").prepare(
            offsets=self.tok_offsets, pos=self.inv_perm, src=self.y_scaled, out=self.y,
        )

        self._k_perm_dy = hosted.kernel("moe_permute_bf16").prepare(
            ids=self.tok_of_slot.reshape((TK,)), x=self.dy, out=self.dy_for_slot,
        )
        self._k_dg_perm = hosted.kernel("moe_row_dot_bf16").prepare(
            a=self.dy_for_slot, b=self.y_perm, out=self.dg_perm,
        )
        self._k_dgates = hosted.kernel("moe_gather_f32_1d").prepare(
            ids=self.inv_perm, x=self.dg_perm.reshape((TK, 1)), out=self.dgates,
        )
        self._k_gate_bwd = hosted.kernel("moe_gate_bwd").prepare(
            gates=self.gates, dgates=self.dgates.reshape((T, K)), dtopk=self.dtopk,
        )
        self._k_dlogits = hosted.kernel("moe_dlogits_k2").prepare(
            z=self.logits_bf16, topk_idx=self.topk_idx, dtopk=self.dtopk, dlogits=self.dlogits,
        )
        self._k_router_dx = hosted.kernel("grouped_bf16_dgrad").prepare(
            a=self.dlogits, b=self.w_router, offsets=self.offsets_one, y=self.dx,
        )
        self._k_router_dw = hosted.kernel("grouped_bf16_wgrad").prepare(
            a=self.dlogits, b=self.x, offsets=self.offsets_one, y=self.dw_router,
        )
        self._k_dy_perm = hosted.kernel("moe_scale_rows_bf16").prepare(
            x=self.dy_for_slot, s=self.g_perm.reshape((TK,)), out=self.dy_perm,
        )
        self._k_down_dgrad = hosted.kernel("grouped_bf16_dgrad").prepare(
            a=self.dy_perm, b=self.w_down, offsets=self.offsets, y=self.dact_perm,
        )
        self._k_down_wgrad = hosted.kernel("grouped_bf16_wgrad").prepare(
            a=self.dy_perm, b=self.act_perm, offsets=self.offsets, y=self.dw_down,
        )
        self._k_relu2_bwd = hosted.kernel("moe_relu2_bwd").prepare(
            pre=self.pre_perm, dact=self.dact_perm, dpre=self.dpre_perm,
        )
        self._k_up_dgrad = hosted.kernel("grouped_bf16_dgrad").prepare(
            a=self.dpre_perm, b=self.w_up, offsets=self.offsets, y=self.dx_perm,
        )
        self._k_up_wgrad = hosted.kernel("grouped_bf16_wgrad").prepare(
            a=self.dpre_perm, b=self.x_perm, offsets=self.offsets, y=self.dw_up,
        )
        self._k_unperm_dx = hosted.kernel("moe_unpermute_add_bf16").prepare(
            offsets=self.tok_offsets, pos=self.inv_perm, src=self.dx_perm, base=self.dx, out=self.dx,
        )

    def step(self) -> None:
        self._k_router_fwd()
        self._k_logits_f32()
        _route_tokens_inplace(
            self.logits_f32, self.cfg.num_experts, self.cfg.top_k,
            slots_i32=self.slots_i32,
            topk_vals=self.topk_vals,
            topk_idx=self.topk_idx,
            sorted_exp=self.sorted_exp,
            perm=self.perm,
            sorted_slots=self.sorted_slots,
            inv_perm=self.inv_perm,
            counts=self.counts,
            offsets_head=self.offsets_head,
            ws_rs=algorithms.Workspace.from_tensor(self._ws_rs_buf),
            ws_lb=algorithms.Workspace.from_tensor(self._ws_lb_buf),
        )
        self._k_gate_softmax()
        self._k_tok_of_slot()
        self._k_g_perm()
        self._k_perm_x()
        self._k_up_fwd()
        self._k_down_fwd()
        self._k_y_scale()
        self._k_unperm_y()

        self._k_perm_dy()
        self._k_dg_perm()
        self._k_dgates()
        self._k_gate_bwd()
        self._k_dlogits()
        self._k_router_dx()
        self._k_router_dw()
        self._k_dy_perm()
        self._k_down_dgrad()
        self._k_down_wgrad()
        self._k_relu2_bwd()
        self._k_up_dgrad()
        self._k_up_wgrad()
        self._k_unperm_dx()


class DynamicMoEMX8:
    """Pre-allocated pure-Sleek single-CUDA-Graph dynamic Top-k MXFP8 MoE FFN (forward + backward)."""

    def __init__(self, cfg: MoEConfig, device: str = "cuda") -> None:
        self.cfg = cfg
        T, C, F, E, K = cfg.tokens, cfg.channels, cfg.ffn, cfg.num_experts, cfg.top_k
        TK = T * K

        self.x = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)
        self.w_router = sleek.zeros((E, C), dtype=sleek.bfloat16, device=device)
        self.w_up_q = sleek.zeros((E * F, C), dtype=sleek.float8_e4m3fn, device=device)
        self.w_up_sf = sleek.zeros((E * F, C // 32), dtype=sleek.uint8, device=device)
        self.w_up_t_q = sleek.zeros((E * C, F), dtype=sleek.float8_e4m3fn, device=device)
        self.w_up_t_sf = sleek.zeros((E * C, F // 32), dtype=sleek.uint8, device=device)
        self.w_down_q = sleek.zeros((E * C, F), dtype=sleek.float8_e4m3fn, device=device)
        self.w_down_sf = sleek.zeros((E * C, F // 32), dtype=sleek.uint8, device=device)
        self.w_down_t_q = sleek.zeros((E * F, C), dtype=sleek.float8_e4m3fn, device=device)
        self.w_down_t_sf = sleek.zeros((E * F, C // 32), dtype=sleek.uint8, device=device)
        self.dy = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)

        self.y = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)
        self.dx = sleek.zeros((T, C), dtype=sleek.bfloat16, device=device)
        self.dw_router = sleek.zeros((E, C), dtype=sleek.bfloat16, device=device)
        self.dw_up = sleek.zeros((E * F, C), dtype=sleek.bfloat16, device=device)
        self.dw_down = sleek.zeros((E * C, F), dtype=sleek.bfloat16, device=device)

        self.offsets_one = sleek.from_numpy(np.array([0, T], dtype=np.int32)).to(device)
        self.slots_i32 = sleek.from_numpy(np.arange(TK, dtype=np.int32)).to(device)
        self.tok_ids_const = sleek.from_numpy(np.repeat(np.arange(T, dtype=np.int32), K).reshape(TK, 1)).to(device)
        self.tok_offsets = sleek.from_numpy(np.arange(0, TK + 1, K, dtype=np.int32)).to(device)

        off_init = np.zeros((E + 1,), dtype=np.int32)
        off_init[E] = TK
        self.offsets = sleek.from_numpy(off_init).to(device)
        self.offsets_head = self.offsets[:E]

        self.logits_bf16 = sleek.zeros((T, E), dtype=sleek.bfloat16, device=device)
        self.logits_f32 = sleek.zeros((T, E), dtype=sleek.float32, device=device)
        self.topk_vals = sleek.zeros((T, K), dtype=sleek.float32, device=device)
        self.topk_idx = sleek.zeros((T, K), dtype=sleek.int32, device=device)
        self.gates = sleek.zeros((T, K), dtype=sleek.float32, device=device)
        self.sorted_exp = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.perm = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.sorted_slots = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.inv_perm = sleek.zeros((TK,), dtype=sleek.int32, device=device)
        self.counts = sleek.zeros((E,), dtype=sleek.int32, device=device)

        self.tok_of_slot = sleek.zeros((TK, 1), dtype=sleek.int32, device=device)
        self.g_perm = sleek.zeros((TK, 1), dtype=sleek.float32, device=device)
        self.x_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.x_perm_q = sleek.zeros((TK, C), dtype=sleek.float8_e4m3fn, device=device)
        self.x_perm_sf = sleek.zeros((TK, C // 32), dtype=sleek.uint8, device=device)
        self.pre_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.act_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.act_perm_q = sleek.zeros((TK, F), dtype=sleek.float8_e4m3fn, device=device)
        self.act_perm_sf = sleek.zeros((TK, F // 32), dtype=sleek.uint8, device=device)
        self.y_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.y_scaled = sleek.zeros((TK, C), dtype=sleek.float32, device=device)

        self.dy_for_slot = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.dy_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)
        self.dy_perm_q = sleek.zeros((TK, C), dtype=sleek.float8_e4m3fn, device=device)
        self.dy_perm_sf = sleek.zeros((TK, C // 32), dtype=sleek.uint8, device=device)
        self.dg_perm = sleek.zeros((TK,), dtype=sleek.float32, device=device)
        self.dgates = sleek.zeros((TK, 1), dtype=sleek.float32, device=device)
        self.dtopk = sleek.zeros((T, K), dtype=sleek.float32, device=device)
        self.dlogits = sleek.zeros((T, E), dtype=sleek.bfloat16, device=device)
        self.dact_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.dpre_perm = sleek.zeros((TK, F), dtype=sleek.bfloat16, device=device)
        self.dpre_perm_q = sleek.zeros((TK, F), dtype=sleek.float8_e4m3fn, device=device)
        self.dpre_perm_sf = sleek.zeros((TK, F // 32), dtype=sleek.uint8, device=device)
        self.dx_perm = sleek.zeros((TK, C), dtype=sleek.bfloat16, device=device)

        rs_bytes = algorithms.radix_sort.plan(
            algorithms.spec((TK,), sleek.int32), values=algorithms.spec((TK,), sleek.int32),
        ).workspace_bytes
        lb_bytes = algorithms.scan.plan(
            algorithms.spec((E,), sleek.int32), op="add", inclusive=False,
        ).workspace_bytes
        self._ws_rs_buf = sleek.zeros((rs_bytes,), dtype=sleek.uint8, device=device)
        self._ws_lb_buf = sleek.zeros((lb_bytes,), dtype=sleek.uint8, device=device)

        self._k_router_fwd = hosted.kernel("grouped_bf16_gemm").prepare(
            a=self.x, b=self.w_router, offsets=self.offsets_one, y=self.logits_bf16,
        )
        self._k_logits_f32 = hosted.kernel("moe_bf16_to_f32").prepare(x=self.logits_bf16, out=self.logits_f32)
        self._k_gate_softmax = hosted.kernel("moe_gate_softmax").prepare(x=self.topk_vals, gates=self.gates)
        self._k_tok_of_slot = hosted.kernel("moe_gather_i32_1d").prepare(
            ids=self.perm, x=self.tok_ids_const, out=self.tok_of_slot,
        )
        self._k_g_perm = hosted.kernel("moe_gather_f32_1d").prepare(
            ids=self.perm, x=self.gates.reshape((TK, 1)), out=self.g_perm,
        )
        self._k_perm_x = hosted.kernel("moe_permute_bf16").prepare(
            ids=self.tok_of_slot.reshape((TK,)), x=self.x, out=self.x_perm,
        )
        self._k_quant_x = hosted.kernel("moe_quantize_rows_flat").prepare(
            x=self.x_perm, q=self.x_perm_q, q_sf=self.x_perm_sf,
        )
        self._k_up_fwd = hosted.kernel("grouped_mx8_relu2").prepare(
            a=self.x_perm_q, a_sf=self.x_perm_sf, b=self.w_up_q, b_sf=self.w_up_sf,
            offsets=self.offsets, pre=self.pre_perm, y=self.act_perm,
        )
        self._k_quant_act = hosted.kernel("moe_quantize_rows_flat").prepare(
            x=self.act_perm, q=self.act_perm_q, q_sf=self.act_perm_sf,
        )
        self._k_down_fwd = hosted.kernel("grouped_mx8_gemm").prepare(
            a=self.act_perm_q, a_sf=self.act_perm_sf, b=self.w_down_q, b_sf=self.w_down_sf,
            offsets=self.offsets, y=self.y_perm,
        )
        self._k_y_scale = hosted.kernel("moe_scale_rows_f32").prepare(
            x=self.y_perm, s=self.g_perm.reshape((TK,)), out=self.y_scaled,
        )
        self._k_unperm_y = hosted.kernel("moe_unpermute_bf16").prepare(
            offsets=self.tok_offsets, pos=self.inv_perm, src=self.y_scaled, out=self.y,
        )

        self._k_perm_dy = hosted.kernel("moe_permute_bf16").prepare(
            ids=self.tok_of_slot.reshape((TK,)), x=self.dy, out=self.dy_for_slot,
        )
        self._k_dg_perm = hosted.kernel("moe_row_dot_bf16").prepare(
            a=self.dy_for_slot, b=self.y_perm, out=self.dg_perm,
        )
        self._k_dgates = hosted.kernel("moe_gather_f32_1d").prepare(
            ids=self.inv_perm, x=self.dg_perm.reshape((TK, 1)), out=self.dgates,
        )
        self._k_gate_bwd = hosted.kernel("moe_gate_bwd").prepare(
            gates=self.gates, dgates=self.dgates.reshape((T, K)), dtopk=self.dtopk,
        )
        self._k_dlogits = hosted.kernel("moe_dlogits_k2").prepare(
            z=self.logits_bf16, topk_idx=self.topk_idx, dtopk=self.dtopk, dlogits=self.dlogits,
        )
        self._k_router_dx = hosted.kernel("grouped_bf16_dgrad").prepare(
            a=self.dlogits, b=self.w_router, offsets=self.offsets_one, y=self.dx,
        )
        self._k_router_dw = hosted.kernel("grouped_bf16_wgrad").prepare(
            a=self.dlogits, b=self.x, offsets=self.offsets_one, y=self.dw_router,
        )
        self._k_dy_perm = hosted.kernel("moe_scale_rows_bf16").prepare(
            x=self.dy_for_slot, s=self.g_perm.reshape((TK,)), out=self.dy_perm,
        )
        self._k_quant_dy = hosted.kernel("moe_quantize_rows_flat").prepare(
            x=self.dy_perm, q=self.dy_perm_q, q_sf=self.dy_perm_sf,
        )
        self._k_down_dgrad = hosted.kernel("grouped_mx8_gemm").prepare(
            a=self.dy_perm_q, a_sf=self.dy_perm_sf, b=self.w_down_t_q, b_sf=self.w_down_t_sf,
            offsets=self.offsets, y=self.dact_perm,
        )
        self._k_down_wgrad = hosted.kernel("grouped_bf16_wgrad").prepare(
            a=self.dy_perm, b=self.act_perm, offsets=self.offsets, y=self.dw_down,
        )
        self._k_relu2_bwd = hosted.kernel("moe_relu2_bwd").prepare(
            pre=self.pre_perm, dact=self.dact_perm, dpre=self.dpre_perm,
        )
        self._k_quant_dpre = hosted.kernel("moe_quantize_rows_flat").prepare(
            x=self.dpre_perm, q=self.dpre_perm_q, q_sf=self.dpre_perm_sf,
        )
        self._k_up_dgrad = hosted.kernel("grouped_mx8_gemm").prepare(
            a=self.dpre_perm_q, a_sf=self.dpre_perm_sf, b=self.w_up_t_q, b_sf=self.w_up_t_sf,
            offsets=self.offsets, y=self.dx_perm,
        )
        self._k_up_wgrad = hosted.kernel("grouped_bf16_wgrad").prepare(
            a=self.dpre_perm, b=self.x_perm, offsets=self.offsets, y=self.dw_up,
        )
        self._k_unperm_dx = hosted.kernel("moe_unpermute_add_bf16").prepare(
            offsets=self.tok_offsets, pos=self.inv_perm, src=self.dx_perm, base=self.dx, out=self.dx,
        )

    def load_weights_from_bf16(self, wu_3d_f32: np.ndarray, wd_3d_f32: np.ndarray) -> None:
        """Quantize expert weights and their transposes into MXFP8 on-device via ``moe_quantize_rows_flat``."""
        E, F, C = self.cfg.num_experts, self.cfg.ffn, self.cfg.channels
        q_kernel = hosted.kernel("moe_quantize_rows_flat")
        pairs = (
            (wu_3d_f32.reshape(E * F, C), self.w_up_q, self.w_up_sf),
            (np.ascontiguousarray(wu_3d_f32.transpose(0, 2, 1)).reshape(E * C, F), self.w_up_t_q, self.w_up_t_sf),
            (wd_3d_f32.reshape(E * C, F), self.w_down_q, self.w_down_sf),
            (np.ascontiguousarray(wd_3d_f32.transpose(0, 2, 1)).reshape(E * F, C), self.w_down_t_q, self.w_down_t_sf),
        )
        for arr, dst_q, dst_sf in pairs:
            src_bf16 = _bf16_cuda_from_f32(arr)
            q_kernel.prepare(x=src_bf16, q=dst_q, q_sf=dst_sf)()
        sleek.cuda.synchronize()

    def step(self) -> None:
        self._k_router_fwd()
        self._k_logits_f32()
        _route_tokens_inplace(
            self.logits_f32, self.cfg.num_experts, self.cfg.top_k,
            slots_i32=self.slots_i32,
            topk_vals=self.topk_vals,
            topk_idx=self.topk_idx,
            sorted_exp=self.sorted_exp,
            perm=self.perm,
            sorted_slots=self.sorted_slots,
            inv_perm=self.inv_perm,
            counts=self.counts,
            offsets_head=self.offsets_head,
            ws_rs=algorithms.Workspace.from_tensor(self._ws_rs_buf),
            ws_lb=algorithms.Workspace.from_tensor(self._ws_lb_buf),
        )
        self._k_gate_softmax()
        self._k_tok_of_slot()
        self._k_g_perm()
        self._k_perm_x()
        self._k_quant_x()
        self._k_up_fwd()
        self._k_quant_act()
        self._k_down_fwd()
        self._k_y_scale()
        self._k_unperm_y()

        self._k_perm_dy()
        self._k_dg_perm()
        self._k_dgates()
        self._k_gate_bwd()
        self._k_dlogits()
        self._k_router_dx()
        self._k_router_dw()
        self._k_dy_perm()
        self._k_quant_dy()
        self._k_down_dgrad()
        self._k_down_wgrad()
        self._k_relu2_bwd()
        self._k_quant_dpre()
        self._k_up_dgrad()
        self._k_up_wgrad()
        self._k_unperm_dx()


def _measure_replay_median_ms(graph, stream, *, warmup: int = 5, iters: int = 21) -> float:
    for _ in range(warmup):
        graph.replay()
    stream.synchronize()
    samples_ms: list[float] = []
    for _ in range(iters):
        e0 = sleek.cuda.Event(enable_timing=True)
        e1 = sleek.cuda.Event(enable_timing=True)
        e0.record(stream)
        graph.replay()
        e1.record(stream)
        e1.synchronize()
        samples_ms.append(float(e0.elapsed_time(e1)))
    return float(statistics.median(samples_ms))


def run_dynamic_moe_precision(precision: str, cfg: MoEConfig) -> dict:
    """Capture and replay a single-CUDAGraph dynamic Top-k MoE FFN across 3 routing seeds."""
    T, C, F, E, K = cfg.tokens, cfg.channels, cfg.ffn, cfg.num_experts, cfg.top_k
    rng = np.random.default_rng(707 if precision == "bf16" else 1602)
    wu_f32 = (rng.standard_normal((E, F, C)) * 0.15).astype(np.float32)
    wd_f32 = (rng.standard_normal((E, C, F)) * 0.15).astype(np.float32)

    if precision == "bf16":
        ws_graph = DynamicMoEBF16(cfg)
        ws_eager = DynamicMoEBF16(cfg)
        wu_d = _bf16_cuda_from_f32(wu_f32.reshape(E * F, C))
        wd_d = _bf16_cuda_from_f32(wd_f32.reshape(E * C, F))
        for ws in (ws_graph, ws_eager):
            ws.w_up.copy_(wu_d)
            ws.w_down.copy_(wd_d)
    elif precision == "mxfp8":
        ws_graph = DynamicMoEMX8(cfg)
        ws_eager = DynamicMoEMX8(cfg)
        ws_graph.load_weights_from_bf16(wu_f32, wd_f32)
        ws_eager.load_weights_from_bf16(wu_f32, wd_f32)
    else:
        raise ValueError(f"Unsupported precision: {precision!r}")

    st = sleek.cuda.Stream()
    with sleek.cuda.stream(st):
        # Seed initial buffers and warm up once before capture
        init_rng = np.random.default_rng(99)
        x0 = _bf16_cuda_from_f32((init_rng.standard_normal((T, C)) * 0.25).astype(np.float32))
        wr0 = _bf16_cuda_from_f32((init_rng.standard_normal((E, C)) * 0.25).astype(np.float32))
        dy0 = _bf16_cuda_from_f32((init_rng.standard_normal((T, C)) * 0.25).astype(np.float32))
        ws_graph.x.copy_(x0)
        ws_graph.w_router.copy_(wr0)
        ws_graph.dy.copy_(dy0)
        ws_graph.step()
        st.synchronize()

        g = sleek.cuda.CUDAGraph()
        with sleek.cuda.graph(g, stream=st):
            ws_graph.step()

        digest_h = hashlib.sha256()
        total_diff_bytes = 0
        seen_counts: list[tuple[int, ...]] = []
        for seed in DYNAMIC_SEEDS:
            srng = np.random.default_rng(seed)
            x_d = _bf16_cuda_from_f32((srng.standard_normal((T, C)) * 0.25).astype(np.float32))
            wr_d = _bf16_cuda_from_f32((srng.standard_normal((E, C)) * 0.25).astype(np.float32))
            dy_d = _bf16_cuda_from_f32((srng.standard_normal((T, C)) * 0.25).astype(np.float32))
            for ws in (ws_graph, ws_eager):
                ws.x.copy_(x_d)
                ws.w_router.copy_(wr_d)
                ws.dy.copy_(dy_d)

            g.replay()
            ws_eager.step()
            st.synchronize()

            counts = tuple(int(v) for v in ws_graph.counts.to("cpu").numpy().tolist())
            assert sum(counts) == T * K, f"Expected sum(counts) == {T * K}, got {sum(counts)}"
            seen_counts.append(counts)

            for attr in OUTPUT_NAMES:
                got_b = getattr(ws_graph, attr).to("cpu").numpy().tobytes()
                ref_b = getattr(ws_eager, attr).to("cpu").numpy().tobytes()
                if got_b != ref_b:
                    total_diff_bytes += sum(a != b for a, b in zip(got_b, ref_b))
                digest_h.update(got_b)

        assert len(set(seen_counts)) == len(DYNAMIC_SEEDS), (
            f"{precision}: expected distinct dynamic routing counts across {len(DYNAMIC_SEEDS)} seeds, got {seen_counts}"
        )
        assert total_diff_bytes == 0, f"{precision}: single-CUDAGraph replay had {total_diff_bytes} differing bytes vs eager"
        median_ms = _measure_replay_median_ms(g, st)

    return {
        "precision": precision,
        "config": {
            "tokens": T,
            "channels": C,
            "ffn": F,
            "num_experts": E,
            "top_k": K,
        },
        "seeds": list(DYNAMIC_SEEDS),
        "distinct_routing_distributions": len(set(seen_counts)),
        "diff_bytes_vs_eager": total_diff_bytes,
        "median_replay_ms": round(median_ms, 4),
        "digest": digest_h.hexdigest(),
    }


# --------------------------------------------------------------------------- Step 3: sm_100f tcgen05 table (CPU)
def build_sm100f_readiness_table() -> list[dict]:
    """Compute CPU ``sm_100f`` ``tcgen05`` readiness rows for all 7 ``grouped_*`` catalog kernels."""
    cat = Catalog()
    rows: list[dict] = []
    for name in GROUPED_CATALOG_KERNELS:
        prog_120 = cat.program(name)
        p120 = make_plan(prog_120)

        prog_100 = cat.program(name)
        prog_100.target = "sm_100f"
        art100 = artefacts(prog_100)
        p100 = art100.plan
        src = art100.module

        warp_mma = src.count("warp.Mma") + src.count("warp_mma") + src.count("mma.sync")
        tcgen05_ops = src.count("tcgen05.")
        mma_op = str(p100.get("mma_op"))
        assert warp_mma == 0, f"{name}: expected 0 warp_mma on sm_100f, found {warp_mma}"
        assert tcgen05_ops > 0 and mma_op.startswith("tcgen05."), f"{name}: expected tcgen05 emission on sm_100f"

        rows.append({
            "kernel": name,
            "mode": str(p100.get("grouped_gemm.mode")),
            "precision": str(p100.get("grouped_gemm.precision")),
            "desk_sm120a_tile": list(p120.get("grouped_gemm.tile_mnk")),
            "dc_sm100f_mma_op": mma_op,
            "dc_sm100f_tile": list(p100.get("grouped_gemm.tile_mnk")),
            "dc_sm100f_tmem_cols": int(p100.get("grouped_gemm.tmem_cols")),
            "dc_sm100f_warp_mma": warp_mma,
            "dc_sm100f_tcgen05_refs": tcgen05_ops,
            "dc_sm100f_plan_hash": p100.hash()[:12],
        })
    return rows


def format_sm100f_table(rows: list[dict]) -> str:
    header = (
        f"{'Kernel':<20} {'Mode':<9} {'Desk sm_120a':<16} "
        f"{'DC sm_100f MMA Op':<22} {'Tile':<15} {'TMEM':>4} {'warp_mma':>8} {'Plan':<12}"
    )
    sep = "-" * len(header)
    lines = [header, sep]
    for r in rows:
        t120 = "x".join(str(x) for x in r["desk_sm120a_tile"])
        t100 = "x".join(str(x) for x in r["dc_sm100f_tile"])
        lines.append(
            f"{r['kernel']:<20} {r['mode']:<9} {t120:<16} "
            f"{r['dc_sm100f_mma_op']:<22} {t100:<15} {r['dc_sm100f_tmem_cols']:>4} "
            f"{r['dc_sm100f_warp_mma']:>8} {r['dc_sm100f_plan_hash']:<12}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Showcase 3: Single-CUDA-Graph Dynamic Top-k MoE (zero-PyTorch)")
    ap.add_argument("--cpu-only", action="store_true", help="Run Step 1 (StepGraph) and Step 3 (sm_100f table) only")
    ap.add_argument("--show-stats", action="store_true", help="Print wall-time and phase breakdown stats")
    args = ap.parse_args()

    t0 = time.perf_counter()
    step1 = summarize_step_graph()
    t1 = time.perf_counter() - t0
    t3_0 = time.perf_counter()
    step3_rows = build_sm100f_readiness_table()
    t3 = time.perf_counter() - t3_0

    summary: dict = {
        "sleek_file": os.path.realpath(sleek.__file__),
        "step_1_step_graph_slab_plan": step1,
        "step_3_sm100f_tcgen05_readiness": step3_rows,
    }

    t2 = 0.0
    if not args.cpu_only:
        t2_0 = time.perf_counter()
        cfg = MoEConfig()
        bf16_res = run_dynamic_moe_precision("bf16", cfg)
        mx8_res = run_dynamic_moe_precision("mxfp8", cfg)
        t2 = time.perf_counter() - t2_0
        summary["step_2_single_cuda_graph_moe"] = {
            "bf16": bf16_res,
            "mxfp8": mx8_res,
        }

    print(
        f"Step 1 (sleek.graph 5-block MoE StepGraph): "
        f"naive={step1['naive_transient_mib']:.2f} MiB -> planned={step1['planned_transient_mib']:.2f} MiB "
        f"(saved {step1['saved_mib']:.2f} MiB / {step1['savings_pct']:.1f}%, overlap=0)"
    )
    if not args.cpu_only:
        b = summary["step_2_single_cuda_graph_moe"]["bf16"]
        m = summary["step_2_single_cuda_graph_moe"]["mxfp8"]
        print(
            f"Step 2a (BF16 single-CUDAGraph MoE, 3 dynamic seeds): "
            f"diff_bytes={b['diff_bytes_vs_eager']}, median={b['median_replay_ms']:.4f} ms"
        )
        print(
            f"Step 2b (MXFP8 single-CUDAGraph MoE, 3 dynamic seeds): "
            f"diff_bytes={m['diff_bytes_vs_eager']}, median={m['median_replay_ms']:.4f} ms"
        )
    print("Step 3 (CPU sm_100f tcgen05 readiness vs desk sm_120a):")
    print(format_sm100f_table(step3_rows))
    print(json.dumps(summary, indent=2))
    if not args.cpu_only:
        print(f"SHOWCASE_03_BF16_DIGEST={summary['step_2_single_cuda_graph_moe']['bf16']['digest']}")
        print(f"SHOWCASE_03_MX8_DIGEST={summary['step_2_single_cuda_graph_moe']['mxfp8']['digest']}")
    if args.show_stats:
        wall = time.perf_counter() - t0
        gpu_s = f", step2_gpu_moe={t2:.2f}s" if not args.cpu_only else ""
        print(f"[stats] showcase=03 wall={wall:.2f}s (step1_slab={t1:.2f}s, step3_sm100f={t3:.2f}s{gpu_s}) | slab_saved={step1['savings_pct']:.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
