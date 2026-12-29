# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Programs without a product: map, row and reduction families.

Split into clean per-family modules:
  lower.py        read-only ProgramGraph analysis helpers
  common.py       shared ProgramGraph views, emitter helpers, example_args, explain_sections
  map.py          elementwise map, row-image MX8, column-image MX8
  rows.py         warp-per-row, column sums, staged column MX8, batched rows
  cta_rows.py     CTA-per-row (xent, margins, mixture_loss, value_embed_mix_update)
  cta_reduce.py   streamed and tiled CTA reductions (CUB DeviceReduce, mean_loss, delta_sum)
"""
from __future__ import annotations

from . import rail_bank as _rail_bank
from . import attention as _attention
from . import batched_topk as _batched_topk
from . import bykey as _bykey
from . import select_bank as _select_bank
from . import doc_bounds as _doc_bounds
from . import dual_quantize as _dual_quantize
from . import grouped_gemm as _grouped_gemm
from . import health_scan as _health_scan
from . import model_ops as _model_ops
from . import norm_arena as _norm_arena
from . import rope as _rope
from . import transpose as _transpose
from . import windowed_pointer as _windowed_pointer
from . import histogram as _histogram
from . import partition3 as _partition3
from . import radix_sort as _radix_sort
from . import registry
from . import scan as _scan
from . import segmented_radix_sort as _segmented_radix_sort
from . import select as _select
from .common import _emit_example_args, _names, explain_sections, scalar_slots
from .cta_reduce import emit_cta_stream, emit_cta_tile
from .cta_rows import emit_cta_rows
from .gemv import emit_gemv
from .lower import _colimg, _dual_mx, reductions
from .map import emit_map, emit_map_cols
from .dual_quantize import emit_map_dual
from ...plan.families import extent_rules, fields_cols, plan_family_schema as make_plan, row_stride_bytes
from .rows import emit_rows

FAMILIES = ("map", "row", "reduction", "gemv") + registry.registered_names()

__all__ = ["FAMILIES", "registry", "make_plan", "emit", "explain_sections", "row_stride_bytes",
           "reductions", "scalar_slots", "fields_cols", "extent_rules"]


_BUILTIN_SKELETON_EMITTERS = {
    "map_dual": emit_map_dual,
    "map_cols": emit_map_cols,
    "map": emit_map,
    "cta_tile": emit_cta_tile,
    "cta_stream": emit_cta_stream,
    "cta_rows": emit_cta_rows,
    "rows": emit_rows,
    "gemv": emit_gemv,
    "attn_tcgen05": registry.get("attention").emit_fn,
    "attn_warp_tc": registry.get("attention").emit_fn,
    "attn_scalar_prefill": registry.get("attention").emit_fn,
    "attn_decode": registry.get("attention").emit_fn,
    "attn_lowp_tcgen05": registry.get("attention").emit_fn,
    "attn_lowp": registry.get("attention").emit_fn,
    "grouped_gemm_tcgen05": registry.get("grouped_gemm").emit_fn,
}


def _build_skeleton_emitters() -> dict:
    table = dict(_BUILTIN_SKELETON_EMITTERS)
    for fam_name in registry.registered_names():
        spec = registry.get(fam_name)
        if spec is not None and spec.emit_fn is not None and fam_name not in table:
            table[fam_name] = spec.emit_fn
    return table


SKELETON_TO_EMITTER: dict = _build_skeleton_emitters()


def _select_emitter(prog, plan):
    """Dispatch directly from ``plan._selected_rule.skeleton`` via ``SKELETON_TO_EMITTER`` (one path)."""
    from ...base import InternalScheduleError
    rule = getattr(plan, "_selected_rule", None)
    if rule is None:
        raise InternalScheduleError(f"{prog.name}: Plan has no _selected_rule (must be constructed via make_plan)")
    fn = SKELETON_TO_EMITTER.get(rule.skeleton)
    if fn is None:
        raise InternalScheduleError(f"{prog.name}: no emitter registered for skeleton {rule.skeleton!r} (rule {rule.name!r})")
    return fn


def emit(prog, plan):
    from ..sm12x.gemm import GEN, HEADER, _W
    w = _W()
    fam = plan["family"]
    tensors, scalars = _names(prog, plan)
    w(HEADER.format(gen=GEN, name=prog.name, phash=plan.hash(), nhash=plan.numeric_hash()).rstrip())
    w("#")
    w("# Plan (canonical text; provenance after '#'):")
    for ln in plan.text().split("\n"):
        w("#   " + ln)
    w(f'"""Kernel {prog.name!r}: generated from a typed program without a product ({GEN}); family {fam}.')
    w("")
    w("Entry points: ``make_kernel()`` returns the host function; ``example_args(rows, cols)`` builds CPU tensors")
    w("for every host parameter (run-time scalars as Python floats)."
      " No shared memory, no TMA, no synchronisation beyond a warp's shuffles.")
    w('"""')
    w("")
    w("import cuda.bindings.driver as cuda")
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("")
    w(f'FAMILY = "{fam}"')
    w("RACY = False  # nothing is refilled: the fence lint has no stage to check")
    w(f"THREADS = {plan['threads']}")
    ext = plan["extents"]
    w("EXTENTS = {" + ", ".join(f"{r[1]!r}: ({r[0]!r}, {r[2]}, {r[3]!r}" + (f", {r[4]}" if len(r) > 4 and r[4] is not None else "") + ")"
                                for r in ext) + "}")
    _select_emitter(prog, plan)(w, prog, plan, tensors, scalars)
    if fam != "gemv" and len(getattr(prog, "shape_dims", ())) != 3:
        _emit_example_args(w, prog, plan)
    return w.text()
