# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Core data-centric types for ``sleek.algorithms``: stream-owned ``Workspace``, ``Bounded`` device-count
tensors, ``AlgPlan`` (wrapping Sleek's ``Plan`` + ``TensorSpec``), single-entry eager/graph dispatch,
and real ``ex`` expression-tree predicate tracing & content-addressed compilation.

Zero module-level mutable tensor caches: every scratch buffer is owned by an explicit ``Workspace``
(or a G3 ``SlabPlan`` slice) bound to a single CUDA stream.
"""
from __future__ import annotations

import hashlib
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable

from sleek.dsl._core.base import dt as _dsl_dt
from sleek.dsl._core.expr import COMPARE as _COMPARE, Node, Proxy, canonical as _canonical
from ..graph import Block, StepGraph, TensorSpec


def _align_up(n: int, align: int = 256) -> int:
    return ((int(n) + align - 1) // align) * align


def spec(shape: tuple[int, ...], dtype: Any, name: str = "x", *, align: int = 256, pool: str = "default") -> TensorSpec:
    """Create a ``TensorSpec`` from a Sleek dtype or string name (pure Python, no GPU)."""
    dt_name = dtype if isinstance(dtype, str) else getattr(dtype, "name", str(dtype))
    return TensorSpec(name=name, shape=tuple(int(d) for d in shape), dtype=dt_name, align=align, pool=pool)


@dataclass(frozen=True)
class BoundedSpec:
    """Static specification of a variable-length output: capacity ``data`` + 1-element device ``count``."""
    data: TensorSpec
    count: TensorSpec

    @property
    def capacity(self) -> int:
        return self.data.numel


@dataclass(frozen=True)
class Bounded:
    """Runtime variable-length device buffer: capacity ``data`` tensor + device-side ``int32[1]`` ``count``.

    Keeps the valid element count strictly on the device so downstream ops and CUDA graphs consume
    variable-length outputs with zero host-device synchronization.
    """
    data: Any
    count: Any

    @property
    def capacity(self) -> int:
        return int(self.data.numel())

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def device(self):
        return self.data.device


@dataclass(frozen=True)
class GraphValue:
    """Handle to a declared tensor inside a ``StepGraph``, enabling data-flow algorithm composition."""
    graph: StepGraph
    spec: TensorSpec

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def shape(self) -> tuple[int, ...]:
        return self.spec.shape

    @property
    def dtype(self) -> str:
        return self.spec.dtype


@dataclass(frozen=True)
class BoundedGraphValue:
    """Handle to a bounded (capacity + device count) output inside a ``StepGraph``."""
    graph: StepGraph
    data: TensorSpec
    count: TensorSpec

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def dtype(self) -> str:
        return self.data.dtype


def graph_value(graph: StepGraph, name: str, shape: tuple[int, ...], dtype: Any, *,
                persistent: bool = False, align: int = 256, pool: str = "default") -> GraphValue:
    """Declare a tensor on ``graph`` and return its ``GraphValue`` handle."""
    dt_name = dtype if isinstance(dtype, str) else getattr(dtype, "name", str(dtype))
    sp = graph.declare(name, tuple(int(d) for d in shape), dt_name, persistent=persistent, align=align, pool=pool)
    return GraphValue(graph=graph, spec=sp)


class Workspace:
    """Explicit, single-stream contiguous byte scratchpad for ``sleek.algorithms``.

    Prevents cross-stream aliasing and hidden host syncs:
      - Bound to the CUDA stream active at construction (or ``stream=``); raises ``RuntimeError`` if
        used from a different stream.
      - ``check_bytes()`` never silently grows under an in-flight kernel; ``ensure_bytes()`` allows
        explicit caller-driven growth on the owning stream with ZERO host synchronization (relying on
        stream-ordered ``cuMemAllocAsync`` / ``cuMemFreeAsync`` in ``sleek-native``), refusing inside
        a ``CUDAGraph`` capture with ``CaptureError``.
      - Wraps a G3 ``SlabPlan`` uint8 slice via ``Workspace.from_tensor(buf)`` with zero allocation.
    """

    __slots__ = ("buf", "stream_handle", "nbytes", "device", "_fixed")

    def __init__(self, nbytes: int, *, device: str = "cuda", stream: Any = None):
        import sleek
        self.device = device
        self.nbytes = _align_up(max(int(nbytes), 256), 256)
        self.stream_handle = int(sleek.cuda.current_stream_handle() if stream is None else getattr(stream, "cuda_stream", stream))
        self.buf = sleek.zeros((self.nbytes,), dtype=sleek.uint8, device=device)
        self._fixed = False

    @classmethod
    def from_tensor(cls, buf: Any, *, stream: Any = None) -> "Workspace":
        import sleek
        if buf.dtype is not sleek.uint8 or buf.ndim != 1 or not buf.is_contiguous():
            raise ValueError("Workspace.from_tensor requires a 1-D contiguous uint8 tensor")
        obj = object.__new__(cls)
        obj.device = buf.device
        obj.buf = buf
        obj.nbytes = int(buf.numel())
        obj.stream_handle = int(sleek.cuda.current_stream_handle() if stream is None else getattr(stream, "cuda_stream", stream))
        obj._fixed = True
        return obj

    def check_stream(self) -> None:
        import sleek
        cur = int(sleek.cuda.current_stream_handle())
        if cur != self.stream_handle:
            raise RuntimeError(
                f"Workspace is owned by CUDA stream {self.stream_handle}, but called on stream {cur}; "
                "allocate one Workspace per stream to avoid cross-stream scratch races"
            )

    def check_bytes(self, need: int) -> None:
        if int(need) > self.nbytes:
            raise ValueError(f"Workspace too small: needs {need} bytes, has {self.nbytes} bytes")

    def ensure_bytes(self, need: int) -> None:
        """Grow this stream-owned workspace if smaller than ``need`` bytes with ZERO host sync.

        Safe on the owning stream because ``sleek-native`` frees the old storage via stream-ordered
        ``cuMemFreeAsync``. Refuses inside CUDA graph capture or on fixed ``from_tensor`` slabs.
        """
        self.check_stream()
        need_a = _align_up(max(int(need), 256), 256)
        if need_a <= self.nbytes:
            return
        if self._fixed:
            raise ValueError(f"fixed Workspace cannot grow: needs {need_a} bytes, has {self.nbytes} bytes")
        _check_not_capturing("Workspace.ensure_bytes", f"{need_a}-byte workspace growth")
        import sleek
        new_cap = max(need_a, self.nbytes * 2)
        self.buf = sleek.zeros((new_cap,), dtype=sleek.uint8, device=self.device)
        self.nbytes = new_cap

    def slice_view(self, offset: int, shape: tuple[int, ...], dtype: Any):
        """Zero-copy typed view at 256-byte-aligned byte ``offset`` inside this workspace."""
        elem_b = int(dtype.itemsize)
        numel = 1
        for d in shape:
            numel *= int(d)
        end = int(offset) + numel * elem_b
        self.check_bytes(end)
        if offset % max(elem_b, 16) != 0:
            raise ValueError(f"Workspace offset {offset} is not aligned for {dtype.name}")
        return self.buf[offset:end].view(dtype).view(*shape)


def _check_not_capturing(op_name: str, what: str) -> None:
    import sleek
    from .. import _capture
    if _capture.depth > 0:
        raise sleek.CaptureError(
            f"sleek.algorithms.{op_name}: cannot allocate {what} during CUDA Graph capture; "
            f"pass an explicit Workspace (sized via {op_name}.plan(...).workspace) and pre-allocated outputs"
        )


# ---------------------------------------------------------------------------------------------------- Real ex predicate tracing
_DT_MAP = MappingProxyType({"float32": _dsl_dt.f32, "int32": _dsl_dt.i32, "uint32": _dsl_dt.u32})
_CATALOG_PREDS = ("gt", "ge", "lt", "le", "ne")


def _extract_simple_catalog_pred(node: Node) -> tuple[str, Any] | None:
    """If ``node`` is a single comparison ``x OP lit`` (or ``lit OP x``) matching a locked CUB catalog
    predicate (``gt/ge/lt/le/ne``), return ``(pred_name, lit_value)`` for the zero-compile fast path."""
    if node.op not in _COMPARE:
        return None
    a, b = node.args
    if a.op == "in" and b.op == "lit":
        if node.op in ("lt", "le", "ne"):
            return node.op, b.attr
        return None  # eq has no dedicated locked catalog op -> general ex path
    if a.op == "lit" and b.op == "in":
        swap = {"lt": "gt", "le": "ge", "ne": "ne"}
        if node.op in swap:
            return swap[node.op], a.attr
        return None
    return None


def _serialize_expr_node(node: Node) -> str:
    """Serialize a traced ``ex`` boolean/arithmetic Node into pure-Python ``ex`` code over variable ``x``."""
    op = node.op
    if op == "in":
        return "x"
    if op == "lit":
        return repr(node.attr)
    if op in ("cast", "round"):
        return f"ex.cast({_serialize_expr_node(node.args[0])}, dt.{node.dtype.name})"
    if op == "neg":
        return f"(-{_serialize_expr_node(node.args[0])})"
    if op == "abs":
        return f"abs({_serialize_expr_node(node.args[0])})"
    if op in ("add", "sub", "mul", "div"):
        sym = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[op]
        return f"({_serialize_expr_node(node.args[0])} {sym} {_serialize_expr_node(node.args[1])})"
    if op in ("min", "max"):
        return f"ex.{op}({_serialize_expr_node(node.args[0])}, {_serialize_expr_node(node.args[1])})"
    if op in ("lt", "le", "eq", "ne"):
        sym = {"lt": "<", "le": "<=", "eq": "==", "ne": "!="}[op]
        return f"({_serialize_expr_node(node.args[0])} {sym} {_serialize_expr_node(node.args[1])})"
    if op == "where":
        return (
            f"ex.where({_serialize_expr_node(node.args[0])}, "
            f"{_serialize_expr_node(node.args[1])}, {_serialize_expr_node(node.args[2])})"
        )
    raise ValueError(f"unsupported op {op!r} in sleek.algorithms ex predicate")


def parse_predicate(pred: Any, arg: Any = 0, *, dtype: str = "int32") -> tuple[str, Any, Any, Node | None]:
    """Trace a predicate string or callable into ``(kind, key_or_op, arg_val, ex_node)``.

    - String in ``("gt", "ge", "lt", "le", "ne")`` -> ``("catalog", pred, arg, None)``
    - Callable ``lambda v: ...`` -> traced with a real ``sleek.dsl._core.expr.Proxy`` (supporting
      compound ``&``, ``|``, ``~``, ``abs``, arithmetic, ``ex.min``/``ex.max``, ``==``):
        * Single comparison matching a locked catalog op -> ``("catalog", op_name, lit, node)``
        * General compound ``ex`` tree -> ``("expr", canon_hash, None, node)``
    """
    if isinstance(pred, str):
        if pred in _CATALOG_PREDS:
            return ("catalog", pred, arg, None)
        raise ValueError(f"unsupported predicate {pred!r}; expected callable or one of {_CATALOG_PREDS}")
    if callable(pred):
        d = _DT_MAP.get(dtype)
        if d is None:
            raise ValueError(f"unsupported dtype {dtype!r} for predicate tracing")
        sym = Proxy(Node("in", (), d, "full", (0, "x")))
        res = pred(sym)
        if not isinstance(res, Proxy) or res.dtype != _dsl_dt.bool:
            raise ValueError(
                "predicate callable must return a boolean ex expression (e.g. `lambda v: v > 0` "
                "or `lambda v: (v > 0) & (v < 10)`)"
            )
        simple = _extract_simple_catalog_pred(res.node)
        if simple is not None:
            return ("catalog", simple[0], simple[1], res.node)
        h = hashlib.sha256(f"{dtype}:{_canonical(res.node)}".encode()).hexdigest()[:12]
        return ("expr", h, None, res.node)
    raise ValueError(f"unsupported predicate {pred!r}; expected callable or one of {_CATALOG_PREDS}")


_PRED_CATALOG_TEMPLATE = '''"""Content-addressed sleek.algorithms ex-predicate catalog (auto-generated)."""
from sleek.dsl import F32, I32, U32, dims, dt, ex, kernel

_TY = {{"float32": F32, "int32": I32, "uint32": U32}}


def _build():
    T = _TY[{dtype!r}]
    R, C = dims(R=1, C=None)

    @kernel(name={name!r})
    def prog(x: T[R, C]):
        pred = {expr_src}
        s = ex.select(x, pred=pred, mode={mode!r})
        return {{"out": T(s), "num": I32(ex.select_count(s))}}
    prog.target = {target!r}
    return prog


PROGRAMS = {{{name!r}: _build}}
SITES = {{}}
TESTS = PROGRAMS


def program(name, form=None):
    return PROGRAMS[name]()


def names():
    return list(PROGRAMS)
'''


def pred_program_and_catalog(
    mode: str, dtype: str, pred_hash: str, pred_node: Node, target: str | None = None
):
    """Build a content-addressed one-program catalog file for a general ``ex`` predicate and return ``(prog_name, prog, catalog_path)``."""
    from sleek.dsl._core.catalog import load_catalog
    from .. import hosted as _hosted
    from .._ptx_runtime import resolve_target

    eff_target = str(resolve_target(target, fallback="sm_100f") or "sm_100f")
    dt_tag = {"float32": "f32", "int32": "i32", "uint32": "u32"}[dtype]
    prog_name = f"{mode}_{dt_tag}_ex_{pred_hash}"
    expr_src = _serialize_expr_node(pred_node)
    cat_dir = _hosted.store().root / "alg_pred_catalogs"
    cat_path = cat_dir / f"{prog_name}_{eff_target}.py"
    if not cat_path.exists():
        cat_dir.mkdir(parents=True, exist_ok=True)
        txt = _PRED_CATALOG_TEMPLATE.format(
            dtype=dtype, name=prog_name, expr_src=expr_src, mode=mode, target=eff_target,
        )
        tmp = cat_path.with_name(f"{cat_path.name}.{os.getpid()}.{threading.get_ident()}")
        tmp.write_text(txt, encoding="utf-8")
        os.replace(tmp, cat_path)
    cat = load_catalog(str(cat_path))
    return prog_name, cat.program(prog_name), str(cat_path)


def compile_pred_kernel(prog_name: str, catalog_path: str):
    """Compile, fence-lint, GPU-oracle-verify, and load a custom ``ex``-predicate kernel via ``sleek.hosted``
    (refused during CUDA Graph capture)."""
    import sleek
    from .. import _capture, hosted as _hosted
    k = (prog_name, str(catalog_path))
    with _hosted._lock:
        already = _hosted._KERNELS.get(k)
    if already is not None:
        return already
    if _capture.depth > 0:
        raise sleek.CaptureError(
            f"sleek.algorithms: custom ex predicate {prog_name!r} was first seen during CUDA Graph capture; "
            "call op.plan(...) or run one eager warmup call before capturing the graph"
        )
    return _hosted.verify_local_kernel(
        prog_name,
        str(catalog_path),
        check_summary=f"sleek.algorithms explicit plan() GPU oracle verification ({prog_name})",
    )


def _dsl_plan_for(program: str, target: str | None = None):
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.plan.core import make_plan
    from .._ptx_runtime import resolve_target

    eff_target = str(resolve_target(target, fallback="sm_100f") or "sm_100f")
    cat = load_catalog(None)
    prog = cat.program(program)
    prog.target = eff_target
    return make_plan(prog)


@dataclass(frozen=True)
class AlgPlan:
    """Immutable, GPU-free plan for one ``sleek.algorithms`` operation.

    Built directly on Sleek's ``Plan`` (reusing ``plan.hash()``, ``plan.text()``, ``plan.lock_dict()``),
    plus explicit ``outputs`` and single-slab ``workspace`` ``TensorSpec`` for G3 ``StepGraph`` packing.
    """
    op_name: str
    program: str
    plan: Any
    outputs: tuple[TensorSpec | BoundedSpec, ...]
    workspace: TensorSpec | None
    target: str
    meta: dict[str, Any]
    _runner: Callable[..., Any]

    @property
    def plan_hash(self) -> str:
        return self.plan.hash()

    @property
    def workspace_bytes(self) -> int:
        return 0 if self.workspace is None else self.workspace.nbytes

    def explain(self) -> str:
        ws_s = f"{self.workspace.nbytes} B (align {self.workspace.align})" if self.workspace else "0 B"
        outs = ", ".join(
            f"Bounded({o.data.shape} {o.data.dtype}, count=int32[1])" if isinstance(o, BoundedSpec)
            else f"{o.shape} {o.dtype}"
            for o in self.outputs
        )
        return (
            f"sleek.algorithms.{self.op_name} [program={self.program}, target={self.target}, "
            f"plan_hash={self.plan_hash}]\n"
            f"  outputs   : {outs}\n"
            f"  workspace : {ws_s}\n"
            f"  plan      :\n" + "\n".join(f"    {ln}" for ln in self.plan.text().splitlines())
        )

    def __call__(self, *args, **kwargs):
        return self._runner(self, *args, **kwargs)


def attach_graph_op(
    graph: StepGraph,
    op_name: str,
    alg_plan: AlgPlan,
    in_names: tuple[str, ...],
    out_specs: tuple[TensorSpec | BoundedSpec, ...],
    forward_fn: Callable[[dict[str, Any]], None],
) -> tuple[GraphValue | BoundedGraphValue, ...]:
    """Attach an algorithm block (with its transient output & workspace ``TensorSpec``s) to a ``StepGraph``."""
    idx = len(graph.blocks)
    prefix = f"{op_name}_{idx}"
    declared_outs: list[str] = []
    handles: list[GraphValue | BoundedGraphValue] = []
    for k, o in enumerate(out_specs):
        if isinstance(o, BoundedSpec):
            dn = f"{prefix}_{o.data.name or f'out{k}'}"
            cn = f"{prefix}_{o.count.name or f'cnt{k}'}"
            ds = graph.declare(dn, o.data.shape, o.data.dtype, align=o.data.align, pool=o.data.pool)
            cs = graph.declare(cn, o.count.shape, o.count.dtype, align=o.count.align, pool=o.count.pool)
            declared_outs.extend([dn, cn])
            handles.append(BoundedGraphValue(graph=graph, data=ds, count=cs))
        else:
            on = f"{prefix}_{o.name or f'out{k}'}"
            ospec = graph.declare(on, o.shape, o.dtype, align=o.align, pool=o.pool)
            declared_outs.append(on)
            handles.append(GraphValue(graph=graph, spec=ospec))
    ws_names: list[str] = []
    if alg_plan.workspace is not None:
        wn = f"{prefix}_ws"
        graph.declare(wn, alg_plan.workspace.shape, alg_plan.workspace.dtype,
                      align=alg_plan.workspace.align, pool=alg_plan.workspace.pool)
        ws_names.append(wn)
    graph.add_block(Block(
        name=prefix,
        inputs=tuple(in_names),
        outputs=tuple(declared_outs + ws_names),
        forward_fn=forward_fn,
    ))
    return tuple(handles)
