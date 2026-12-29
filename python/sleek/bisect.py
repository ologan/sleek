# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.bisect``: Bit-exact step snapshot & binary-search first-divergence locator.

Leverages Sleek's deterministic cross-card execution to snapshot per-node output digests
(SHA-256 + raw bits + plan metadata) and pinpoint the exact first divergent node across
two configs, commits, targets, or pins.

Strictly zero ``torch`` imports (Layer 5). Reuses ``sleek.check`` bit/ULP helpers.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from . import check as _check
from ._tensor import Tensor

__all__ = [
    "BisectReport",
    "NodeDiff",
    "NodeRecord",
    "Snapshot",
    "bisect",
    "compare_snapshots",
    "snapshot",
]


def _digest_array(arr: np.ndarray, dtype_name: str) -> str:
    h = hashlib.sha256()
    h.update(dtype_name.encode("utf-8"))
    h.update(b"|")
    h.update(repr(tuple(int(d) for d in arr.shape)).encode("utf-8"))
    h.update(b"|")
    h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
    return h.hexdigest()


def _to_host_raw(val: Any) -> tuple[np.ndarray, str]:
    if isinstance(val, Tensor):
        dname = val.dtype.name
        arr = val.cpu().numpy() if val.is_cuda else val.numpy()
        return np.ascontiguousarray(arr), dname
    arr = np.ascontiguousarray(np.asarray(val))
    return arr, ("bool" if arr.dtype == np.bool_ else arr.dtype.name)


@dataclasses.dataclass(frozen=True)
class NodeRecord:
    """Recorded deterministic output metadata (and optional raw bits) for one execution node."""

    index: int
    name: str
    phase: str
    output_names: tuple[str, ...]
    digests: dict[str, str]
    dtypes: dict[str, str]
    shapes: dict[str, tuple[int, ...]]
    nbytes: dict[str, int]
    plan_hash: str = ""
    plan_meta: dict[str, Any] = dataclasses.field(default_factory=dict)
    raw_arrays: dict[str, np.ndarray] = dataclasses.field(default_factory=dict)

    def matches(self, other: NodeRecord) -> bool:
        if self.name != other.name or self.phase != other.phase:
            return False
        if self.digests != other.digests:
            return False
        return True

    def to_meta_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "phase": self.phase,
            "output_names": list(self.output_names),
            "digests": dict(self.digests),
            "dtypes": dict(self.dtypes),
            "shapes": {k: list(v) for k, v in self.shapes.items()},
            "nbytes": dict(self.nbytes),
            "plan_hash": self.plan_hash,
            "plan_meta": dict(self.plan_meta),
        }


@dataclasses.dataclass(frozen=True)
class Snapshot:
    """Serializable deterministic snapshot of a step's inputs and per-node outputs."""

    version: int
    name: str
    target: str
    metadata: dict[str, Any]
    inputs_digest: str
    input_names: tuple[str, ...]
    nodes: tuple[NodeRecord, ...]

    def save(self, path: str | Path, *, save_bits: bool = True) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        manifest = {
            "version": self.version,
            "name": self.name,
            "target": self.target,
            "metadata": self.metadata,
            "inputs_digest": self.inputs_digest,
            "input_names": list(self.input_names),
            "nodes": [n.to_meta_dict() for n in self.nodes],
            "has_bits": bool(save_bits),
        }
        payload: dict[str, Any] = {"manifest": np.asarray(json.dumps(manifest), dtype=np.str_)}
        if save_bits:
            for n in self.nodes:
                for oname, arr in n.raw_arrays.items():
                    key = f"n{n.index}__{oname}"
                    payload[key] = np.ascontiguousarray(arr)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out.stem}.", suffix=".tmp.npz", dir=str(out.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez_compressed(fh, **payload)
            os.replace(tmp_name, out)
        except BaseException:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return out

    @classmethod
    def load(cls, path: str | Path) -> Snapshot:
        p = Path(path)
        with np.load(p, allow_pickle=False) as data:
            manifest = json.loads(str(data["manifest"].item()))
            has_bits = bool(manifest.get("has_bits", False))
            nodes: list[NodeRecord] = []
            for nm in manifest.get("nodes", ()):
                idx = int(nm["index"])
                raw: dict[str, np.ndarray] = {}
                if has_bits:
                    for oname in nm.get("output_names", ()):
                        key = f"n{idx}__{oname}"
                        if key in data.files:
                            raw[oname] = np.ascontiguousarray(data[key])
                nodes.append(
                    NodeRecord(
                        index=idx,
                        name=str(nm["name"]),
                        phase=str(nm.get("phase", "fwd")),
                        output_names=tuple(nm.get("output_names", ())),
                        digests=dict(nm.get("digests", {})),
                        dtypes=dict(nm.get("dtypes", {})),
                        shapes={k: tuple(int(d) for d in v) for k, v in nm.get("shapes", {}).items()},
                        nbytes={k: int(v) for k, v in nm.get("nbytes", {}).items()},
                        plan_hash=str(nm.get("plan_hash", "")),
                        plan_meta=dict(nm.get("plan_meta", {})),
                        raw_arrays=raw,
                    )
                )
        return cls(
            version=int(manifest.get("version", 1)),
            name=str(manifest.get("name", "")),
            target=str(manifest.get("target", "")),
            metadata=dict(manifest.get("metadata", {})),
            inputs_digest=str(manifest.get("inputs_digest", "")),
            input_names=tuple(manifest.get("input_names", ())),
            nodes=tuple(nodes),
        )


@dataclasses.dataclass(frozen=True)
class NodeDiff:
    """Detailed bitwise and numerical diff for one divergent node/output."""

    index: int
    name: str
    phase: str
    output_name: str
    kind: str  # "value_diff" | "missing_output" | "shape_mismatch" | "dtype_mismatch" | "name_mismatch" | "extra_node"
    bit_diff_count: int
    numel: int
    max_ulp: int
    max_abs: float
    nan_mismatch: int
    inf_mismatch: int
    first_diff_index: tuple[int, ...] | None
    plan_diff: dict[str, tuple[Any, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "phase": self.phase,
            "output_name": self.output_name,
            "kind": self.kind,
            "bit_diff_count": self.bit_diff_count,
            "numel": self.numel,
            "max_ulp": self.max_ulp,
            "max_abs": self.max_abs,
            "nan_mismatch": self.nan_mismatch,
            "inf_mismatch": self.inf_mismatch,
            "first_diff_index": list(self.first_diff_index) if self.first_diff_index is not None else None,
            "plan_diff": {k: list(v) for k, v in self.plan_diff.items()},
        }


@dataclasses.dataclass(frozen=True)
class BisectReport:
    """Result of comparing two snapshots via binary search or linear scan."""

    label_a: str
    label_b: str
    total_nodes: int
    matched_nodes: int
    first_diff_index: int | None
    first_diff: NodeDiff | None
    search_steps: int
    input_digest_match: bool
    plan_diffs: dict[str, tuple[Any, Any]]

    @property
    def exact_match(self) -> bool:
        return self.first_diff_index is None

    def explain(self) -> str:
        if self.exact_match:
            return (
                f"BisectReport[EXACT MATCH]: {self.label_a} == {self.label_b} "
                f"({self.total_nodes}/{self.total_nodes} nodes bit-identical, "
                f"search_steps={self.search_steps}, inputs_match={self.input_digest_match})"
            )
        assert self.first_diff is not None
        fd = self.first_diff
        lines = [
            f"BisectReport[DIVERGED] {self.label_a} vs {self.label_b} "
            f"(matched {self.matched_nodes}/{self.total_nodes}, search_steps={self.search_steps})",
            f"  first_diff_index : {self.first_diff_index}  ({fd.phase}:{fd.name}, output={fd.output_name!r}, kind={fd.kind})",
            f"  stats            : bit_diffs={fd.bit_diff_count}/{fd.numel} | "
            f"max_ulp={fd.max_ulp} | max_abs={fd.max_abs:.3e} | "
            f"nan_mismatch={fd.nan_mismatch} | inf_mismatch={fd.inf_mismatch}",
        ]
        if fd.first_diff_index is not None:
            lines.append(f"  first_elem_idx   : {fd.first_diff_index}")
        if not self.input_digest_match:
            lines.append("  WARNING          : input digests differ between snapshot A and snapshot B!")
        if self.plan_diffs:
            lines.append(f"  plan_diff ({len(self.plan_diffs)} key(s)):")
            for k, (va, vb) in sorted(self.plan_diffs.items()):
                lines.append(f"    - {k}: {va!r} -> {vb!r}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "exact_match": self.exact_match,
            "label_a": self.label_a,
            "label_b": self.label_b,
            "total_nodes": self.total_nodes,
            "matched_nodes": self.matched_nodes,
            "first_diff_index": self.first_diff_index,
            "first_diff": None if self.first_diff is None else self.first_diff.to_dict(),
            "search_steps": self.search_steps,
            "input_digest_match": self.input_digest_match,
            "plan_diffs": {k: list(v) for k, v in self.plan_diffs.items()},
        }

    def __str__(self) -> str:
        return self.explain()


def _hash_inputs(inputs: Any) -> tuple[str, tuple[str, ...]]:
    h = hashlib.sha256()
    names: list[str] = []
    if isinstance(inputs, Mapping):
        for k in sorted(inputs):
            names.append(str(k))
            arr, dname = _to_host_raw(inputs[k])
            h.update(str(k).encode("utf-8"))
            h.update(_digest_array(arr, dname).encode("utf-8"))
    elif isinstance(inputs, (tuple, list)):
        for i, v in enumerate(inputs):
            names.append(f"arg{i}")
            arr, dname = _to_host_raw(v)
            h.update(_digest_array(arr, dname).encode("utf-8"))
    elif inputs is not None:
        names.append("arg0")
        arr, dname = _to_host_raw(inputs)
        h.update(_digest_array(arr, dname).encode("utf-8"))
    return h.hexdigest(), tuple(names)


def _record_node(
    index: int,
    name: str,
    phase: str,
    outputs: Mapping[str, Any],
    *,
    plan_hash: str = "",
    plan_meta: Mapping[str, Any] | None = None,
    save_bits: bool = True,
) -> NodeRecord:
    out_names = tuple(sorted(outputs.keys()))
    digests: dict[str, str] = {}
    dtypes: dict[str, str] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    nbytes: dict[str, int] = {}
    raw: dict[str, np.ndarray] = {}
    for k in out_names:
        arr, dname = _to_host_raw(outputs[k])
        digests[k] = _digest_array(arr, dname)
        dtypes[k] = dname
        shapes[k] = tuple(int(d) for d in arr.shape)
        nbytes[k] = int(arr.nbytes)
        if save_bits:
            raw[k] = arr.copy()
    return NodeRecord(
        index=index,
        name=name,
        phase=phase,
        output_names=out_names,
        digests=digests,
        dtypes=dtypes,
        shapes=shapes,
        nbytes=nbytes,
        plan_hash=plan_hash,
        plan_meta=dict(plan_meta or {}),
        raw_arrays=raw,
    )


def _extract_step_graph_pair(step_or_nodes: Any, plan: Any):
    if isinstance(step_or_nodes, tuple) and len(step_or_nodes) == 2 and hasattr(step_or_nodes[0], "plan_slabs"):
        return step_or_nodes[0], step_or_nodes[1]
    if hasattr(step_or_nodes, "plan_slabs") and hasattr(step_or_nodes, "blocks"):
        eff_plan = plan if plan is not None else step_or_nodes.plan_slabs()
        return step_or_nodes, eff_plan
    return None, None


def snapshot(
    step_or_nodes: Any,
    inputs: Any = None,
    path: str | Path | None = None,
    *,
    name: str = "",
    target: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    save_bits: bool = True,
    plan: Any = None,
) -> Snapshot:
    """Capture deterministic per-node output digests (and optional raw bits) for ``step_or_nodes``.

    Accepts:
      - A ``StepGraph`` (or ``(StepGraph, SlabPlan)`` tuple): walks ``plan.schedule`` op-by-op.
      - An ordered sequence of ``(node_name, fn)`` pairs (or plain callables): invokes ``fn(state)``
        and records each node's output dict or tensor/array.
      - A callable returning a ``dict[str, array]`` or list of ``(node_name, array_or_dict)``.
      - A pre-recorded ``Mapping[str, array]`` mapping node names to outputs.
    """
    inp_digest, inp_names = _hash_inputs(inputs)
    nodes: list[NodeRecord] = []

    sg, sg_plan = _extract_step_graph_pair(step_or_nodes, plan)
    if sg is not None and sg_plan is not None:
        ctx: dict[str, Any] = dict(inputs) if isinstance(inputs, Mapping) else {}
        blocks_by_name = {b.name: b for b in sg.blocks}
        for op in sg_plan.schedule:
            blk = blocks_by_name.get(op.block.name, op.block)
            fn = blk.forward_fn if op.phase == "fwd" else blk.backward_fn
            if fn is not None:
                fn(ctx)
            outs = {w: ctx[w] for w in op.writes if w in ctx}
            p_meta = {
                "kind": getattr(blk, "kind", ""),
                "dtype": getattr(blk, "dtype", None),
                "contracts": list(getattr(blk, "contracts", ())),
                "region": getattr(blk, "region", None),
                "reads": list(op.reads),
                "writes": list(op.writes),
            }
            p_hash = hashlib.sha256(json.dumps(p_meta, sort_keys=True).encode("utf-8")).hexdigest()[:16]
            nodes.append(
                _record_node(
                    op.index,
                    blk.name,
                    op.phase,
                    outs,
                    plan_hash=p_hash,
                    plan_meta=p_meta,
                    save_bits=save_bits,
                )
            )
        snap_name = name or str(getattr(sg, "name", "step_graph"))
    elif isinstance(step_or_nodes, Mapping):
        for idx, (k, v) in enumerate(step_or_nodes.items()):
            outs = dict(v) if isinstance(v, Mapping) else {"out": v}
            nodes.append(_record_node(idx, str(k), "fwd", outs, save_bits=save_bits))
        snap_name = name or "mapping"
    elif callable(step_or_nodes):
        res = step_or_nodes(inputs) if inputs is not None else step_or_nodes()
        if isinstance(res, Mapping):
            for idx, (k, v) in enumerate(res.items()):
                outs = dict(v) if isinstance(v, Mapping) else {"out": v}
                nodes.append(_record_node(idx, str(k), "fwd", outs, save_bits=save_bits))
        elif isinstance(res, Sequence):
            for idx, item in enumerate(res):
                if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                    nm, val = item
                else:
                    nm, val = f"node_{idx}", item
                outs = dict(val) if isinstance(val, Mapping) else {"out": val}
                nodes.append(_record_node(idx, nm, "fwd", outs, save_bits=save_bits))
        else:
            nodes.append(_record_node(0, getattr(step_or_nodes, "__name__", "step"), "fwd", {"out": res}, save_bits=save_bits))
        snap_name = name or str(getattr(step_or_nodes, "__name__", "callable"))
    elif isinstance(step_or_nodes, Sequence):
        state: Any = dict(inputs) if isinstance(inputs, Mapping) else inputs
        for idx, item in enumerate(step_or_nodes):
            if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str) and callable(item[1]):
                nm, fn = item
            elif callable(item):
                nm, fn = str(getattr(item, "__name__", f"node_{idx}")), item
            else:
                raise TypeError(f"Unsupported node entry at index {idx}: {type(item).__name__}")
            if isinstance(state, Mapping):
                before_keys = set(state.keys())
                res = fn(state)
                if isinstance(res, Mapping):
                    outs = dict(res)
                    state = dict(state)
                    state.update(res)
                elif res is not None:
                    outs = {"out": res}
                    state = res
                else:
                    changed = {k: state[k] for k in state if k not in before_keys}
                    outs = changed or dict(state)
            else:
                res = fn(state)
                outs = dict(res) if isinstance(res, Mapping) else {"out": res}
                state = res
            nodes.append(_record_node(idx, nm, "fwd", outs, save_bits=save_bits))
        snap_name = name or "nodes"
    else:
        raise TypeError(f"Unsupported step_or_nodes type: {type(step_or_nodes).__name__}")

    snap = Snapshot(
        version=1,
        name=snap_name,
        target=str(target or ""),
        metadata=dict(metadata or {}),
        inputs_digest=inp_digest,
        input_names=inp_names,
        nodes=tuple(nodes),
    )
    if path is not None:
        snap.save(path, save_bits=save_bits)
    return snap


def _diff_plan_meta(meta_a: Mapping[str, Any], meta_b: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    diffs: dict[str, tuple[Any, Any]] = {}
    for k in sorted(set(meta_a) | set(meta_b)):
        va = meta_a.get(k)
        vb = meta_b.get(k)
        if va != vb:
            diffs[k] = (va, vb)
    return diffs


def _diff_node_records(a: NodeRecord, b: NodeRecord) -> NodeDiff:
    pdiff = _diff_plan_meta(a.plan_meta, b.plan_meta)
    if a.plan_hash != b.plan_hash:
        pdiff.setdefault("plan_hash", (a.plan_hash, b.plan_hash))
    if a.index != b.index:
        pdiff["index"] = (a.index, b.index)
        return NodeDiff(
            index=a.index,
            name=a.name,
            phase=a.phase,
            output_name="",
            kind="index_mismatch",
            bit_diff_count=0,
            numel=0,
            max_ulp=0,
            max_abs=0.0,
            nan_mismatch=0,
            inf_mismatch=0,
            first_diff_index=None,
            plan_diff=pdiff,
        )
    if a.name != b.name or a.phase != b.phase:
        return NodeDiff(
            index=a.index,
            name=f"{a.name} != {b.name}",
            phase=a.phase,
            output_name="",
            kind="name_mismatch",
            bit_diff_count=0,
            numel=0,
            max_ulp=0,
            max_abs=0.0,
            nan_mismatch=0,
            inf_mismatch=0,
            first_diff_index=None,
            plan_diff=pdiff,
        )

    all_outs = sorted(set(a.output_names) | set(b.output_names))
    for oname in all_outs:
        if oname not in a.digests or oname not in b.digests:
            return NodeDiff(
                index=a.index,
                name=a.name,
                phase=a.phase,
                output_name=oname,
                kind="missing_output",
                bit_diff_count=0,
                numel=0,
                max_ulp=0,
                max_abs=0.0,
                nan_mismatch=0,
                inf_mismatch=0,
                first_diff_index=None,
                plan_diff=pdiff,
            )
        if a.digests[oname] == b.digests[oname]:
            continue
        if a.shapes.get(oname) != b.shapes.get(oname):
            return NodeDiff(
                index=a.index,
                name=a.name,
                phase=a.phase,
                output_name=oname,
                kind="shape_mismatch",
                bit_diff_count=0,
                numel=0,
                max_ulp=0,
                max_abs=0.0,
                nan_mismatch=0,
                inf_mismatch=0,
                first_diff_index=None,
                plan_diff=pdiff,
            )
        if a.dtypes.get(oname) != b.dtypes.get(oname):
            return NodeDiff(
                index=a.index,
                name=a.name,
                phase=a.phase,
                output_name=oname,
                kind="dtype_mismatch",
                bit_diff_count=0,
                numel=0,
                max_ulp=0,
                max_abs=0.0,
                nan_mismatch=0,
                inf_mismatch=0,
                first_diff_index=None,
                plan_diff=pdiff,
            )
        ra = a.raw_arrays.get(oname)
        rb = b.raw_arrays.get(oname)
        if ra is not None and rb is not None:
            rep = _check.check(ra, rb, tol="exact", dtype=a.dtypes[oname])
            return NodeDiff(
                index=a.index,
                name=a.name,
                phase=a.phase,
                output_name=oname,
                kind="value_diff",
                bit_diff_count=rep.bit_diff_count,
                numel=rep.numel,
                max_ulp=rep.max_ulp,
                max_abs=rep.max_abs,
                nan_mismatch=rep.nan_mismatch,
                inf_mismatch=rep.inf_mismatch,
                first_diff_index=rep.first_diff_index,
                plan_diff=pdiff,
            )
        return NodeDiff(
            index=a.index,
            name=a.name,
            phase=a.phase,
            output_name=oname,
            kind="value_diff",
            bit_diff_count=1,
            numel=0,
            max_ulp=0,
            max_abs=float("nan"),
            nan_mismatch=0,
            inf_mismatch=0,
            first_diff_index=None,
            plan_diff=pdiff,
        )
    raise AssertionError("Expected divergent NodeRecord pair")


def compare_snapshots(
    snap_a: Snapshot | str | Path,
    snap_b: Snapshot | str | Path,
    *,
    label_a: str | None = None,
    label_b: str | None = None,
    binary_search: bool = True,
) -> BisectReport:
    """Compare two :class:`Snapshot` objects (or ``.npz`` paths) and pinpoint the exact first divergent node."""
    sa = Snapshot.load(snap_a) if isinstance(snap_a, (str, Path)) else snap_a
    sb = Snapshot.load(snap_b) if isinstance(snap_b, (str, Path)) else snap_b
    la = label_a or sa.name or "a"
    lb = label_b or sb.name or "b"
    n_common = min(len(sa.nodes), len(sb.nodes))
    total = max(len(sa.nodes), len(sb.nodes))
    input_match = sa.inputs_digest == sb.inputs_digest

    first_idx: int | None = None
    steps = 0
    if binary_search and n_common > 0:
        # Build strictly monotone cumulative prefix SHA-256 hashes over nodes[0..i]
        # so binary search works accurately even on branched DAGs where an independent
        # later node happens to match while an earlier branch already diverged.
        prefix_a: list[bytes] = []
        ha = hashlib.sha256()
        for i in range(n_common):
            na = sa.nodes[i]
            ha.update(f"{na.index}|{na.phase}|{na.name}|".encode())
            ha.update(json.dumps(na.digests, sort_keys=True).encode("utf-8"))
            ha.update(b"\n")
            prefix_a.append(ha.digest())
        prefix_b: list[bytes] = []
        hb = hashlib.sha256()
        for i in range(n_common):
            nb = sb.nodes[i]
            hb.update(f"{nb.index}|{nb.phase}|{nb.name}|".encode())
            hb.update(json.dumps(nb.digests, sort_keys=True).encode("utf-8"))
            hb.update(b"\n")
            prefix_b.append(hb.digest())
        steps += 1
        lo, hi = 0, n_common - 1
        if prefix_a[hi] != prefix_b[hi]:
            while lo < hi:
                mid = (lo + hi) // 2
                steps += 1
                if prefix_a[mid] == prefix_b[mid]:
                    lo = mid + 1
                else:
                    hi = mid
            first_idx = lo
    else:
        for i in range(n_common):
            steps += 1
            if not sa.nodes[i].matches(sb.nodes[i]):
                first_idx = i
                break

    if first_idx is None:
        if len(sa.nodes) != len(sb.nodes):
            extra = sb.nodes[n_common] if len(sb.nodes) > n_common else sa.nodes[n_common]
            fd = NodeDiff(
                index=n_common,
                name=extra.name,
                phase=extra.phase,
                output_name="",
                kind="extra_node",
                bit_diff_count=0,
                numel=0,
                max_ulp=0,
                max_abs=0.0,
                nan_mismatch=0,
                inf_mismatch=0,
                first_diff_index=None,
                plan_diff={},
            )
            return BisectReport(
                label_a=la,
                label_b=lb,
                total_nodes=total,
                matched_nodes=n_common,
                first_diff_index=n_common,
                first_diff=fd,
                search_steps=steps,
                input_digest_match=input_match,
                plan_diffs=_diff_plan_meta(sa.metadata, sb.metadata),
            )
        return BisectReport(
            label_a=la,
            label_b=lb,
            total_nodes=total,
            matched_nodes=total,
            first_diff_index=None,
            first_diff=None,
            search_steps=steps,
            input_digest_match=input_match,
            plan_diffs=_diff_plan_meta(sa.metadata, sb.metadata),
        )

    fd = _diff_node_records(sa.nodes[first_idx], sb.nodes[first_idx])
    pdiffs = _diff_plan_meta(sa.metadata, sb.metadata)
    pdiffs.update(fd.plan_diff)
    return BisectReport(
        label_a=la,
        label_b=lb,
        total_nodes=total,
        matched_nodes=first_idx,
        first_diff_index=first_idx,
        first_diff=fd,
        search_steps=steps,
        input_digest_match=input_match,
        plan_diffs=pdiffs,
    )


def _clone_inputs(obj: Any) -> Any:
    """Recursively copy mutable arrays and Sleek tensors so ``run_a`` cannot mutate ``run_b``'s inputs."""
    if isinstance(obj, np.ndarray):
        return obj.copy()
    if isinstance(obj, Tensor):
        if hasattr(obj, "clone") and callable(obj.clone):
            return obj.clone()
        if not obj.is_cuda:
            from ._tensor import from_numpy

            return from_numpy(obj.numpy().copy()).view(obj.dtype)
        raise TypeError(
            "sleek.bisect: cannot clone CUDA Tensor without .clone(); pass a cloned copy or host numpy arrays"
        )
    if isinstance(obj, Mapping):
        return {k: _clone_inputs(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_clone_inputs(v) for v in obj)
    if isinstance(obj, list):
        return [_clone_inputs(v) for v in obj]
    return obj


def bisect(
    run_a: Any,
    run_b: Any,
    inputs: Any = None,
    *,
    label_a: str = "a",
    label_b: str = "b",
    binary_search: bool = True,
    save_dir: str | Path | None = None,
    plan_a: Any = None,
    plan_b: Any = None,
    target_a: str | None = None,
    target_b: str | None = None,
    save_bits: bool = True,
) -> BisectReport:
    """Snapshot ``run_a`` and ``run_b`` on identical ``inputs`` and locate the first divergent node."""
    inputs_a = _clone_inputs(inputs)
    inputs_b = _clone_inputs(inputs)

    pa = Path(save_dir) / "snap_a.npz" if save_dir is not None else None
    pb = Path(save_dir) / "snap_b.npz" if save_dir is not None else None
    sa = snapshot(run_a, inputs_a, pa, name=label_a, target=target_a, plan=plan_a, save_bits=save_bits)
    sb = snapshot(run_b, inputs_b, pb, name=label_b, target=target_b, plan=plan_b, save_bits=save_bits)
    return compare_snapshots(sa, sb, label_a=label_a, label_b=label_b, binary_search=binary_search)
