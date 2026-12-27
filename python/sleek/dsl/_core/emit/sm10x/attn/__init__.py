# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Model-printed SM100/SM103 ``tcgen05`` causal GQA
online-softmax prefill attention emitter (dispatcher + shared helpers, Layer 5).

Driven directly from a verified ``Tcgen05Spec`` (``build_tcgen05_attn_spec``) and a declared
``SoftmaxOrder``. Dispatches to specialized Layer-5 submodules:
  - ``ring.py`` / ``ring_roles.py``:     1-CTA / 2-CTA unified-ring pipeline (CLC + full-width ``sO``)
  - ``staged.py`` / ``staged_roles.py``: parameterized 1-CTA & 2-CTA staged pipeline
  - ``simple.py``:                       single-stage baseline & diagnostic tap paths

Supports all four programs:
  - ``attn_prefill_tc_gqa_d64``      (BM=128, Bc=64,  D=64)
  - ``attn_prefill_tc_gqa_d128``     (BM=128, Bc=64,  D=128)
  - ``attn_prefill_tc_gqa_b128_d64`` (BM=128, Bc=128, D=64)
  - ``attn_prefill_tc_gqa_b128_d128``(BM=128, Bc=128, D=128; sm_100f-only)

Also supports internal diagnostic tap modes (``diag_mode="scores_only"`` and
``diag_mode="post_block0_p"``), invoked strictly on mismatch.
"""
from __future__ import annotations

from ....base import TARGETS, EmitError
from ....graph.program import ProgramGraph
from ....softmax_order import (
    LN2_F32,
    LOG2_E_F32,
    SoftmaxOrder,
    validate_emitter_support,
    validate_softmax_contracts,
    validate_tcgen05_attn_order,
)
from ...softmax_helpers import (
    emit_ptx_float_helpers,
    emit_single_thread_row_softmax,
    emit_ring_row_softmax_helpers,
)
from ....ws import Tcgen05Spec, build_tcgen05_attn_spec
from .common import as_graph as _as_graph, slot_map as _slot_map

GEN = "sleek.dsl.tcgen05_attn v1"


from .ring import emit_ring_attn
from .simple import emit_simple_attn
from .staged import emit_staged_attn


def emit_tcgen05_attn(
    w,
    prog,
    plan,
    params_str: str,
    args_str: str,
    *,
    allow_racy: bool = False,
    diag_mode: str = "",
) -> None:
    """Emit the ``tcgen05`` online-softmax causal GQA attention module body into writer ``w``.

    Note: ``families.emit_free`` already wrote the file header and ``import cutlass / cute / cuda``.
    We emit additional ``tcgen05`` imports, explicit PTX float helpers, row softmax helpers,
    and ``make_kernel(*, info=None, allow_racy=False)``.
    """
    g = _as_graph(prog)
    if diag_mode not in ("", "scores_only", "post_block0_p"):
        raise EmitError(
            "E-SOFTMAX-ORDER",
            f"unknown tcgen05 attention diag_mode={diag_mode!r}",
            g.where,
            "use '', 'scores_only', or 'post_block0_p'",
        )

    order = SoftmaxOrder.from_dict(plan["attn.softmax_order"])
    validate_softmax_contracts(order, g.contracts, where=g.where)
    validate_tcgen05_attn_order(order, where=g.where)

    spec: Tcgen05Spec = build_tcgen05_attn_spec(g, plan)
    spec.verify(allow_racy=allow_racy)

    q_stage = int(plan.get("tcgen05.q_stage", 1))
    if bool(plan.get("tcgen05.attn_ring_pipeline", False)):
        emit_ring_attn(w, g, plan, spec, order, params_str, args_str, allow_racy=allow_racy)
        return
    if bool(plan.get("attn.pdl", False)):
        raise EmitError(
            "E-PIN",
            "attn.pdl=True on SM10x requires tcgen05.attn_ring_pipeline=True",
            g.where,
            "pin tcgen05.attn_ring_pipeline=True alongside attn.pdl=True",
        )
    if int(plan.get("tcgen05.attn_cta_group", 1)) == 2:
        emit_staged_attn(w, g, plan, spec, order, params_str, args_str, cta_group=2, allow_racy=allow_racy)
        return
    if bool(plan.get("tcgen05.correction_wg", False)):
        emit_staged_attn(w, g, plan, spec, order, params_str, args_str, cta_group=1, allow_racy=allow_racy)
        return
    if q_stage == 2:
        raise EmitError(
            "E-PIN",
            "tcgen05.q_stage=2 requires tcgen05.correction_wg=True (384-thread q2 path retired)",
            g.where,
            "pin tcgen05.correction_wg=True (512-thread) or tcgen05.q_stage=1 (192-thread)",
        )
    emit_simple_attn(
        w, g, plan, spec, order, params_str, args_str, allow_racy=allow_racy, diag_mode=diag_mode
    )
