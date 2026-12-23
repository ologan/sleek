# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.algorithms``: Data-centric, GPU-graph-safe device-wide parallel algorithms built directly on ``sleek.dsl``.

Every algorithm follows one unified contract:
  1. ``op.plan(...)`` computes an immutable ``AlgPlan`` on the CPU (no GPU, no allocation) wrapping Sleek's
     underlying ``Plan`` (``hash()``, ``text()``, ``lock_dict()``), explicit output specs (including
     ``BoundedSpec`` for variable-length outputs), and a single aligned byte ``workspace`` ``TensorSpec``.
  2. Calling ``op(x, ...)`` dispatches on argument type:
     - Concrete ``sleek.Tensor`` (or ``Bounded``) -> executes eagerly or inside a ``CUDAGraph``. Passing an
       explicit stream-owned ``Workspace`` guarantees zero allocations and zero cross-stream races; omitting
       ``workspace`` inside a ``CUDAGraph`` raises ``CaptureError`` immediately.
     - ``GraphValue`` / ``BoundedGraphValue`` -> appends a ``Block`` + transient ``workspace`` spec into a
       ``StepGraph`` for G3 static slab packing.
  3. Zero module-level mutable tensor caches anywhere in ``sleek.algorithms``, and zero hidden host syncs.
"""
from __future__ import annotations

from typing import Any

from sleek.dsl._core.base import CARDS, default_card_for
from sleek.dsl._core.plan.core import make_plan as _make_dsl_plan
from ..ptx import resolve_target as _resolve_target
from ..graph import TensorSpec
from ._core import (
    AlgPlan,
    Bounded,
    BoundedGraphValue,
    BoundedSpec,
    GraphValue,
    Workspace,
    _align_up,
    _dsl_plan_for,
    attach_graph_op,
    compile_pred_kernel,
    graph_value,
    parse_predicate,
    pred_program_and_catalog,
    spec,
)
from ._ema import (
    EMABwdWorkspace,
    gated_ema_dp_reduce_ptx,
    gated_ema_scan,
    gated_ema_scan_bwd,
    gated_ema_scan_bwd_ptx,
    gated_ema_scan_bwd_reference_f64,
    gated_ema_scan_ptx,
    gated_ema_scan_reference_f64,
    gated_ema_step,
    gated_ema_step_ptx,
    gated_ema_step_reference_f64,
)
from ._ops import (
    SELECT_TILE as _SELECT_TILE,
    WatchdogError,
    _HIST_CTAS_PER_SM,
    _HIST_DT,
    _HIST_SMEM_MAX,
    _POLICY,
    _RS_KEY_DT,
    _RS_VAL_BYTES,
    _SCAN_POLICY,
    _SCAN_TILE_OP,
    _SELECT_DT,
    _rs_ws_layout,
    _scan_ws_bytes,
    batched_topk_impl,
    gather_rows_bounded_impl,
    gather_rows_bounded_numpy,
    gather_rows_bounded_ptx,
    grid_for,
    histogram_even_impl,
    max_blocks,
    non_trivial_runs_impl,
    partition_flagged_impl,
    partition_if_impl,
    partition_three_way_impl,
    radix_sort_impl,
    reduce_by_key_impl,
    reduce_impl,
    rle_impl,
    scan_by_key_impl,
    scan_impl,
    scatter_rows_bounded_impl,
    scatter_rows_bounded_numpy,
    scatter_rows_bounded_ptx,
    segmented_radix_sort_impl,
    select_flagged_impl,
    select_if_impl,
    unique_by_key_impl,
    unique_impl,
)
from ._segment import (
    ChunkIndices,
    gather_rows_batched,
    gather_rows_batched_numpy,
    gather_rows_batched_ptx,
    prefix_chunk_indices,
    prefix_chunk_indices_numpy,
    prefix_chunk_indices_ptx,
    scatter_rows_batched,
    scatter_rows_batched_numpy,
    scatter_rows_batched_ptx,
    segment_broadcast,
    segment_broadcast_numpy,
    segment_broadcast_ptx,
    segment_reduce_add,
    segment_reduce_add_numpy,
    segment_reduce_add_ptx,
)

__all__ = [
    "AlgPlan",
    "Bounded",
    "BoundedGraphValue",
    "BoundedSpec",
    "ChunkIndices",
    "EMABwdWorkspace",
    "GraphValue",
    "WatchdogError",
    "Workspace",
    "batched_topk",
    "gated_ema_dp_reduce_ptx",
    "gated_ema_scan",
    "gated_ema_scan_bwd",
    "gated_ema_scan_bwd_ptx",
    "gated_ema_scan_bwd_reference_f64",
    "gated_ema_scan_ptx",
    "gated_ema_scan_reference_f64",
    "gated_ema_step",
    "gated_ema_step_ptx",
    "gated_ema_step_reference_f64",
    "gather_rows_batched",
    "gather_rows_batched_numpy",
    "gather_rows_batched_ptx",
    "gather_rows_bounded",
    "gather_rows_bounded_numpy",
    "gather_rows_bounded_ptx",
    "graph_value",
    "grid_for",
    "histogram",
    "max_blocks",
    "non_trivial_runs",
    "partition",
    "partition3",
    "partition_flagged",
    "prefix_chunk_indices",
    "prefix_chunk_indices_numpy",
    "prefix_chunk_indices_ptx",
    "radix_sort",
    "reduce",
    "reduce_by_key",
    "run_length_encode",
    "scan",
    "scan_by_key",
    "scatter_rows_batched",
    "scatter_rows_batched_numpy",
    "scatter_rows_batched_ptx",
    "scatter_rows_bounded",
    "scatter_rows_bounded_numpy",
    "scatter_rows_bounded_ptx",
    "segment_broadcast",
    "segment_broadcast_numpy",
    "segment_broadcast_ptx",
    "segment_reduce_add",
    "segment_reduce_add_numpy",
    "segment_reduce_add_ptx",
    "segmented_radix_sort",
    "select",
    "select_flagged",
    "spec",
    "unique",
    "unique_by_key",
]


def _resolve_alg_target(target: str | None) -> str:
    return str(_resolve_target(target, fallback="sm_100f") or "sm_100f")


def _spec_of(x: Any) -> TensorSpec:
    if isinstance(x, TensorSpec):
        return x
    if isinstance(x, GraphValue):
        return x.spec
    if isinstance(x, BoundedGraphValue):
        return x.data
    if isinstance(x, BoundedSpec):
        return x.data
    if isinstance(x, Bounded):
        return spec(tuple(int(d) for d in x.data.shape), x.data.dtype)
    return spec(tuple(int(d) for d in x.shape), x.dtype)


def _is_graph(x: Any) -> bool:
    return isinstance(x, (GraphValue, BoundedGraphValue))


# ---------------------------------------------------------------------------------------------------- 1. reduce (N -> 1)
class _ReduceOp:
    """Data-centric device reduction (``N -> 1``) supporting concrete tensors, ``Bounded`` tensors, and ``StepGraph``."""

    def plan(self, x: Any, *, op: str = "add", target: str | None = None, max_blocks_: int | None = None,
             max_blocks: int | None = None) -> AlgPlan:
        eff_target = _resolve_alg_target(target)
        sp = _spec_of(x)
        key = (sp.dtype, op)
        if key not in _POLICY:
            raise ValueError(f"sleek.algorithms.reduce: unsupported (dtype={sp.dtype!r}, op={op!r})")
        p1, p2, threads, tile = _POLICY[key]
        n = sp.numel
        mb_arg = max_blocks if max_blocks is not None else max_blocks_
        if mb_arg is not None:
            mb = int(mb_arg)
        else:
            sms = CARDS[default_card_for(eff_target)].num_sms
            mb = (2048 // threads) * sms * 5
        prog = p2 if n > tile else p1
        ws_sp = spec((_align_up(mb * sp.itemsize, 256),), "uint8", name="ws_reduce") if n > tile else None
        out_sp = spec((1,), sp.dtype, name="out")
        return AlgPlan(
            op_name="reduce",
            program=prog,
            plan=_dsl_plan_for(prog, eff_target),
            outputs=(out_sp,),
            workspace=ws_sp,
            target=eff_target,
            meta={"op": op, "tile": tile, "threads": threads, "max_blocks": mb, "p1": p1, "p2": p2},
            _runner=self._exec_plan,
        )

    def _exec_plan(self, p: AlgPlan, x: Any, out: Any = None, *, init: Any = None,
                   max_blocks: int | None = None, partials: Any = None, workspace: Workspace | None = None):
        data = x.data if isinstance(x, Bounded) else x
        return reduce_impl(
            data, out=out, op=p.meta["op"], init=init,
            max_blocks_=max_blocks, partials=partials, workspace=workspace,
        )

    def __call__(self, x: Any, out: Any = None, op: str = "add", init: Any = None, *,
                 max_blocks: int | None = None, partials: Any = None,
                 workspace: Workspace | None = None, target: str | None = None):
        if _is_graph(x):
            g = x.graph
            p = self.plan(x, op=op, target=target, max_blocks=max_blocks)
            in_names = (x.data.name, x.count.name) if isinstance(x, BoundedGraphValue) else (x.name,)
            (h_out,) = attach_graph_op(g, "reduce", p, in_names, p.outputs, lambda ctx: None)
            return h_out
        data = x.data if isinstance(x, Bounded) else x
        return reduce_impl(data, out=out, op=op, init=init, max_blocks_=max_blocks, partials=partials, workspace=workspace)


reduce = _ReduceOp()


# ---------------------------------------------------------------------------------------------------- 2. scan (N -> N)
class _ScanOp:
    """Data-centric decoupled look-back prefix scan (``N -> N``), inclusive or exclusive."""

    def plan(self, x: Any, *, op: str = "add", inclusive: bool = True, watchdog: bool = False,
             target: str | None = None) -> AlgPlan:
        eff_target = _resolve_alg_target(target)
        sp = _spec_of(x)
        key = (sp.dtype, op, bool(inclusive))
        if key not in _SCAN_POLICY:
            raise ValueError(f"sleek.algorithms.scan: unsupported (dtype={sp.dtype!r}, op={op!r}, inclusive={inclusive!r})")
        prog = _SCAN_POLICY[key]
        if watchdog:
            prog += "_wd"
        tile = _SCAN_TILE_OP[op]
        ws_b = _scan_ws_bytes(sp.numel, tile, 1)
        ws_sp = spec((ws_b,), "uint8", name="ws_scan")
        out_sp = spec(sp.shape, sp.dtype, name="out")
        return AlgPlan(
            op_name="scan",
            program=prog,
            plan=_dsl_plan_for(prog, eff_target),
            outputs=(out_sp,),
            workspace=ws_sp,
            target=eff_target,
            meta={"op": op, "inclusive": bool(inclusive), "watchdog": bool(watchdog), "tile": tile},
            _runner=self._exec_plan,
        )

    def _exec_plan(self, p: AlgPlan, x: Any, y: Any = None, *, init: Any = None, out: Any = None,
                   workspace: Workspace | None = None):
        dst = out if out is not None else y
        return scan_impl(
            x, y=dst, op=p.meta["op"], init=init, inclusive=p.meta["inclusive"],
            watchdog=p.meta["watchdog"], workspace=workspace,
        )

    def __call__(self, x: Any, y: Any = None, op: str = "add", init: Any = None, *,
                 inclusive: bool = True, out: Any = None, watchdog: bool = False,
                 workspace: Workspace | None = None, target: str | None = None):
        if _is_graph(x):
            g = x.graph
            p = self.plan(x, op=op, inclusive=inclusive, watchdog=watchdog, target=target)
            in_names = (x.data.name, x.count.name) if isinstance(x, BoundedGraphValue) else (x.name,)
            (h_out,) = attach_graph_op(g, "scan", p, in_names, p.outputs, lambda ctx: None)
            return h_out
        dst = out if out is not None else y
        return scan_impl(x, y=dst, op=op, init=init, inclusive=inclusive, watchdog=watchdog, workspace=workspace)


scan = _ScanOp()


# ---------------------------------------------------------------------------------------------------- 3. select & partition (real ex predicates!)
class _SelectOrPartitionOp:
    """Data-centric stream compaction / two-way partition with real ``ex`` predicate trees."""

    def __init__(self, mode: str):
        self._mode = mode

    def plan(self, x: Any, *, pred: Any = "gt", arg: Any = 0, watchdog: bool = False,
             target: str | None = None, compile_expr: bool = True) -> AlgPlan:
        eff_target = _resolve_alg_target(target)
        sp = _spec_of(x)
        dt_tag = _SELECT_DT.get(sp.dtype)
        if dt_tag is None:
            raise ValueError(f"sleek.algorithms.{self._mode}: unsupported dtype={sp.dtype!r}")
        kind, key_or_op, pred_arg, pred_node = parse_predicate(pred, arg, dtype=sp.dtype)
        ws_b = _scan_ws_bytes(sp.numel, _SELECT_TILE, 1)
        ws_sp = spec((ws_b,), "uint8", name=f"ws_{self._mode}")
        out_sp = BoundedSpec(data=spec(sp.shape, sp.dtype, name="kept"), count=spec((1,), "int32", name="count"))
        if kind == "catalog":
            prog = f"{self._mode}_{dt_tag}_{key_or_op}_cub"
            if watchdog:
                prog += "_wd"
            dsl_plan = _dsl_plan_for(prog, eff_target)
            meta = {"kind": "catalog", "pred": key_or_op, "arg": pred_arg, "watchdog": bool(watchdog), "tile": _SELECT_TILE}
        else:
            if watchdog:
                raise ValueError(f"sleek.algorithms.{self._mode}: watchdog is only shipped for locked catalog predicates")
            assert pred_node is not None
            prog, dsl_prog, cat_path = pred_program_and_catalog(
                self._mode, sp.dtype, key_or_op, pred_node, target=eff_target
            )
            dsl_plan = _make_dsl_plan(dsl_prog)
            # Proposal 4.3: compile/load custom ex predicates in plan() (or first eager call), never inside capture!
            k_obj = compile_pred_kernel(prog, cat_path) if compile_expr else None
            meta = {
                "kind": "expr", "pred": key_or_op, "arg": None, "watchdog": False,
                "tile": _SELECT_TILE, "catalog": cat_path, "kernel": k_obj,
            }
        return AlgPlan(
            op_name=self._mode,
            program=prog,
            plan=dsl_plan,
            outputs=(out_sp,),
            workspace=ws_sp,
            target=eff_target,
            meta=meta,
            _runner=self._exec_plan,
        )

    def _exec_plan(self, p: AlgPlan, x: Any, *, out: Any = None, count: Any = None, num: Any = None,
                   workspace: Workspace | None = None) -> Bounded:
        cnt = count if count is not None else num
        fn = select_if_impl if self._mode == "select" else partition_if_impl
        if p.meta["kind"] == "expr":
            k_obj = p.meta.get("kernel")
            if k_obj is None:
                k_obj = compile_pred_kernel(p.program, p.meta["catalog"])
            o, c = fn(x, out=out, num=cnt, workspace=workspace, prog_override=p.program, hosted_kernel=k_obj)
        else:
            kw = {"watchdog": p.meta["watchdog"]} if self._mode == "select" else {}
            o, c = fn(x, pred=p.meta["pred"], arg=p.meta["arg"], out=out, num=cnt, workspace=workspace, **kw)
        return Bounded(o, c)

    def __call__(self, x: Any, pred: Any = "gt", arg: Any = 0, out: Any = None, num: Any = None, *,
                 count: Any = None, watchdog: bool = False, workspace: Workspace | None = None,
                 target: str | None = None):
        if _is_graph(x):
            g = x.graph
            p = self.plan(x, pred=pred, arg=arg, watchdog=watchdog, target=target, compile_expr=False)
            in_names = (x.data.name, x.count.name) if isinstance(x, BoundedGraphValue) else (x.name,)
            (h_out,) = attach_graph_op(g, self._mode, p, in_names, p.outputs, lambda ctx: None)
            return h_out
        cnt = count if count is not None else num
        if isinstance(pred, str):
            fn = select_if_impl if self._mode == "select" else partition_if_impl
            kw = {"watchdog": watchdog} if self._mode == "select" else {}
            o, c = fn(x, pred=pred, arg=arg, out=out, num=cnt, workspace=workspace, **kw)
            return Bounded(o, c)
        p = self.plan(x, pred=pred, arg=arg, watchdog=watchdog, target=target, compile_expr=True)
        return self._exec_plan(p, x, out=out, count=cnt, workspace=workspace)


select = _SelectOrPartitionOp("select")
partition = _SelectOrPartitionOp("partition")


def select_flagged(x, flags, out=None, num=None, *, count=None, workspace=None) -> Bounded:
    o, c = select_flagged_impl(x, flags, out=out, num=(count if count is not None else num), workspace=workspace)
    return Bounded(o, c)


def unique(x, out=None, num=None, *, count=None, workspace=None) -> Bounded:
    o, c = unique_impl(x, out=out, num=(count if count is not None else num), workspace=workspace)
    return Bounded(o, c)


def partition_flagged(x, flags, out=None, num=None, *, count=None, workspace=None) -> Bounded:
    o, c = partition_flagged_impl(x, flags, out=out, num=(count if count is not None else num), workspace=workspace)
    return Bounded(o, c)


def partition3(x, arg1=0, arg2=0, *, pred1="lt", pred2="gt", first=None, second=None, unselected=None,
               counts=None, num=None, workspace=None):
    return partition_three_way_impl(
        x, arg1=arg1, arg2=arg2, pred1=pred1, pred2=pred2,
        first=first, second=second, unselected=unselected,
        num=(counts if counts is not None else num), workspace=workspace,
    )


def run_length_encode(keys, unique=None, lengths=None, num=None, *, count=None, watchdog=False, workspace=None):
    return rle_impl(keys, unique=unique, lengths=lengths, num=(count if count is not None else num),
                    watchdog=watchdog, workspace=workspace)


def non_trivial_runs(keys, offsets=None, lengths=None, num=None, *, count=None, workspace=None):
    return non_trivial_runs_impl(keys, offsets=offsets, lengths=lengths, num=(count if count is not None else num), workspace=workspace)


def reduce_by_key(keys, vals, op="add", unique=None, aggs=None, num=None, *, count=None, workspace=None):
    return reduce_by_key_impl(keys, vals, op=op, unique=unique, aggs=aggs, num=(count if count is not None else num), workspace=workspace)


def scan_by_key(keys, vals, y=None, op="add", init=None, *, inclusive=True, out=None, workspace=None):
    return scan_by_key_impl(keys, vals, y=(out if out is not None else y), op=op, init=init, inclusive=inclusive, workspace=workspace)


def unique_by_key(keys, vals, keys_out=None, vals_out=None, num=None, *, count=None, workspace=None):
    return unique_by_key_impl(keys, vals, keys_out=keys_out, vals_out=vals_out, num=(count if count is not None else num), workspace=workspace)


# ---------------------------------------------------------------------------------------------------- 4. histogram (Proposal 4.4 fixed!)
class _HistogramOp:
    def plan(self, samples: Any, *, bins: int, lower: float | int, upper: float | int,
             target: str | None = None, num_sms: int | None = None) -> AlgPlan:
        eff_target = _resolve_alg_target(target)
        sp = _spec_of(samples)
        dt_tag = _HIST_DT.get(sp.dtype)
        if dt_tag is None:
            raise ValueError(f"sleek.algorithms.histogram: unsupported dtype={sp.dtype!r}")
        mode = "raw" if dt_tag == "u8" else ("priv" if bins <= 256 else ("smem" if bins <= _HIST_SMEM_MAX else "global"))
        prog = f"hist_{dt_tag}_{mode}_cub"
        ws_sp = None
        max_ctas = 0
        if mode == "global":
            # Proposal 4.4: derive max_ctas from explicit num_sms or the target's card SM count (never hardcoded!)
            sms = int(num_sms) if num_sms is not None else CARDS[default_card_for(eff_target)].num_sms
            max_ctas = max(1, sms * _HIST_CTAS_PER_SM)
            ws_sp = spec((_align_up(max_ctas * int(bins) * 4, 256),), "uint8", name="ws_hist")
        return AlgPlan(
            op_name="histogram",
            program=prog,
            plan=_dsl_plan_for(prog, eff_target),
            outputs=(spec((int(bins),), "int32", name="counts"),),
            workspace=ws_sp,
            target=eff_target,
            meta={"bins": int(bins), "lower": lower, "upper": upper, "mode": mode, "max_ctas": max_ctas},
            _runner=self._exec_plan,
        )

    def _exec_plan(self, p: AlgPlan, samples: Any, *, out=None, workspace: Workspace | None = None):
        return histogram_even_impl(samples, p.meta["bins"], p.meta["lower"], p.meta["upper"], out=out, workspace=workspace)

    def __call__(self, samples: Any, bins: int | None = None, lower: float | int = 0, upper: float | int = 0, *,
                 out=None, workspace: Workspace | None = None, target: str | None = None, num_sms: int | None = None):
        if _is_graph(samples):
            assert bins is not None
            p = self.plan(samples, bins=bins, lower=lower, upper=upper, target=target, num_sms=num_sms)
            (h_out,) = attach_graph_op(samples.graph, "histogram", p, (samples.name,), p.outputs, lambda ctx: None)
            return h_out
        return histogram_even_impl(samples, bins, lower, upper, out=out, workspace=workspace)


histogram = _HistogramOp()


# ---------------------------------------------------------------------------------------------------- 5. radix_sort, batched_topk, segmented_radix_sort
class _RadixSortOp:
    def plan(self, keys: Any, *, values: Any = None, descending: bool = False, target: str | None = None) -> AlgPlan:
        eff_target = _resolve_alg_target(target)
        ksp = _spec_of(keys)
        k_tag = _RS_KEY_DT.get(ksp.dtype)
        if k_tag is None:
            raise ValueError(f"sleek.algorithms.radix_sort: unsupported key dtype {ksp.dtype!r}")
        v_bytes = 0 if values is None else _RS_VAL_BYTES[_spec_of(values).dtype]
        ws_b, lay = _rs_ws_layout(ksp.numel, v_bytes)
        dir_tag = "desc" if descending else "asc"
        if v_bytes:
            v_tag = "i64" if v_bytes == 8 else "u32"
            prog = f"radix_sort_{k_tag}_{dir_tag}_pairs_{v_tag}_cub"
        else:
            prog = f"radix_sort_{k_tag}_{dir_tag}_cub"
        outs: list[TensorSpec] = [spec(ksp.shape, ksp.dtype, name="keys_out")]
        if values is not None:
            vsp = _spec_of(values)
            outs.append(spec(vsp.shape, vsp.dtype, name="vals_out"))
        return AlgPlan(
            op_name="radix_sort",
            program=prog,
            plan=_dsl_plan_for(prog, eff_target),
            outputs=tuple(outs),
            workspace=spec((ws_b,), "uint8", name="ws_radix_sort"),
            target=eff_target,
            meta={"descending": bool(descending), "v_bytes": v_bytes, "layout": lay},
            _runner=self._exec_plan,
        )

    def _exec_plan(self, p: AlgPlan, keys: Any, *, values=None, out=None, values_out=None,
                   begin_bit=0, end_bit=None, workspace: Workspace | None = None):
        return radix_sort_impl(
            keys, out=out, values=values, values_out=values_out,
            descending=p.meta["descending"], begin_bit=begin_bit, end_bit=end_bit, workspace=workspace,
        )

    def __call__(self, keys: Any, out: Any = None, *, values=None, values_out=None, descending: bool = False,
                 begin_bit: int = 0, end_bit: int | None = None, workspace: Workspace | None = None,
                 target: str | None = None):
        if _is_graph(keys):
            p = self.plan(keys, values=values, descending=descending, target=target)
            ins = (keys.name,) if values is None else (keys.name, values.name)
            hs = attach_graph_op(keys.graph, "radix_sort", p, ins, p.outputs, lambda ctx: None)
            return hs[0] if len(hs) == 1 else hs
        return radix_sort_impl(
            keys, out=out, values=values, values_out=values_out,
            descending=descending, begin_bit=begin_bit, end_bit=end_bit, workspace=workspace,
        )


radix_sort = _RadixSortOp()


def batched_topk(keys, k, *, segment_size=None, largest=True, values=None, indices=False,
                 index_dtype=None, out=None, values_out=None):
    return batched_topk_impl(
        keys, k, segment_size=segment_size, largest=largest, values=values,
        indices=indices, index_dtype=index_dtype, out=out, values_out=values_out,
    )


def segmented_radix_sort(keys, offsets, end_offsets=None, *, values=None, out=None, values_out=None,
                         descending=False, workspace=None):
    return segmented_radix_sort_impl(
        keys, offsets, end_offsets=end_offsets, values=values, out=out, values_out=values_out,
        descending=descending, workspace=workspace,
    )


def gather_rows_bounded(x, indices, count=None, *, out=None, stream=None, target=None):
    """CUDAGraph-safe ragged row gather ``out[0..count[0]) = x[indices[0..count[0])]`` (zero host sync).

    Accepts either separate ``(indices, count)`` tensors or a ``Bounded(data, count)`` from
    ``select_flagged`` / ``partition_flagged``.
    """
    return gather_rows_bounded_impl(x, indices, count, out=out, stream=stream, target=target)


def scatter_rows_bounded(dst, src, indices, count=None, *, accumulate: bool = False, stream=None, target=None):
    """CUDAGraph-safe deterministic ragged row scatter ``dst[indices[i]] = src[i]`` (or ``+=``) for ``i < count[0]``.

    Accepts either separate ``(indices, count)`` tensors or a ``Bounded(data, count)`` from
    ``select_flagged`` / ``partition_flagged``. Zero host sync and zero float atomics.
    """
    return scatter_rows_bounded_impl(dst, src, indices, count, accumulate=accumulate, stream=stream, target=target)
