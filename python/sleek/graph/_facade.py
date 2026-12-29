# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clean top-level ergonomics for ``sleek.graph``: ``capture``, ``while_``, and ``if_``.

Thin, fail-loud facades over ``ParameterizedGraph``, ``CUDAGraph``, and the CUDA 12.4+/13.5
conditional graph runners. Importing this module stays lightweight and torch-free.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .. import cuda
from .._tensor import Tensor
from ..ptx import resolve_stream
from ._cond_ptx import (
    _raw_graph,
    _raw_stream,
    _resolve_cond_kernels,
    validate_conditional_graph_spec,
)
from ._if import IfGraphRunner, _require_flag_tensor, build_if_graph
from ._while import (
    build_budgeted_while_graph,
    build_decode_while_graph,
    build_pingpong_while_graph,
    build_predicate_while_graph,
    build_while_graph,
)
from .parameterized import ParameterizedGraph

__all__ = [
    "IfElseGraphRunner",
    "capture",
    "if_",
    "select_while_strategy",
    "while_",
]

_VALID_WHILE_STRATEGIES = ("auto", "countdown", "decode", "predicate", "pingpong", "budgeted")


def _ensure_captured_graph(
    fn_or_graph: Any,
    *,
    warmup: int = 1,
    stream: cuda.Stream | int | None = None,
) -> cuda.CUDAGraph:
    """Return ``fn_or_graph`` if already a ``CUDAGraph``, else capture a zero-arg callable."""
    if isinstance(fn_or_graph, cuda.CUDAGraph):
        return fn_or_graph
    if not callable(fn_or_graph):
        raise TypeError(
            f"Expected a captured sleek.cuda.CUDAGraph or callable, got {type(fn_or_graph).__name__}"
        )
    return capture(fn_or_graph, warmup=warmup, stream=stream)


def capture(
    step: Callable[..., Any],
    *args: Any,
    warmup: int = 1,
    dynamic: dict[int, Sequence[int]] | bool | None = None,
    stream: cuda.Stream | int | None = None,
    upload: bool = True,
    **kwargs: Any,
) -> cuda.CUDAGraph | ParameterizedGraph:
    """Capture a callable into a static ``CUDAGraph`` or a dynamic ``ParameterizedGraph``.

    - ``dynamic=None`` (default): warms up ``step(*args)`` for ``warmup`` calls, synchronizes,
      captures into a single ``sleek.cuda.CUDAGraph``, uploads it when ``upload=True``, and
      returns the graph.
    - ``dynamic={arg_idx: (dim_idx, ...)}`` (or ``dynamic=True`` for pointer-only dynamic
      parameterization): returns a ``ParameterizedGraph(step, dynamic_dims=..., **kwargs)``
      supporting ``upgrade_pdl="auto"`` (fail-closed static PDL verification).
    """
    if not callable(step):
        raise TypeError(f"graph.capture expects a callable step, got {type(step).__name__}")
    if dynamic is not None and dynamic is not False:
        if dynamic is True:
            dyn_dims: dict[int, Sequence[int]] = {}
        elif isinstance(dynamic, dict):
            dyn_dims = dynamic
        else:
            raise TypeError(
                f"graph.capture dynamic= must be None, bool, or dict[int, Sequence[int]], "
                f"got {type(dynamic).__name__}"
            )
        if args:
            raise ValueError(
                "graph.capture with dynamic=... returns a ParameterizedGraph; pass sample tensor "
                "args when calling the returned graph instead of capture(..., *args)."
            )
        return ParameterizedGraph(step, dynamic_dims=dyn_dims, **kwargs)

    if kwargs:
        raise TypeError(
            f"Unexpected keyword argument(s) for static graph.capture: {sorted(kwargs)}. "
            "Pass dynamic={...} to configure a ParameterizedGraph."
        )
    n_warm = max(0, int(warmup))
    eff_s = resolve_stream(stream=stream)
    cap_s = eff_s if eff_s is not None else cuda.Stream()
    if n_warm > 0:
        with cuda.stream(cap_s):
            for _ in range(n_warm):
                step(*args)
        cap_s.synchronize()
    g = cuda.CUDAGraph()
    with cuda.graph(g, stream=cap_s):
        step(*args)
    if upload:
        g.upload(cap_s)
    return g


def select_while_strategy(
    cond: Any,
    body: Any,
    *,
    max_iters: int | Tensor | None,
    strategy: str = "auto",
    continue_flag: Tensor | None = None,
    odd_graph: Any = None,
    cur_tok: Tensor | None = None,
    delta: Tensor | None = None,
    progress: Tensor | None = None,
) -> str:
    """Resolve the concrete CUDA ``WHILE`` runner strategy (pure CPU, fail-loud validation)."""
    if not isinstance(strategy, str) or strategy not in _VALID_WHILE_STRATEGIES:
        raise ValueError(
            f"graph.while_: strategy must be one of {_VALID_WHILE_STRATEGIES}, got {strategy!r}"
        )
    if max_iters is None or isinstance(max_iters, bool):
        raise ValueError(
            f"graph.while_: max_iters must be a non-negative int (or device tensor), got {max_iters!r}"
        )
    if isinstance(max_iters, int) and max_iters < 0:
        raise ValueError(f"graph.while_: max_iters must be >= 0, got {max_iters!r}")

    if strategy != "auto":
        if strategy == "countdown" and (cond is not None or continue_flag is not None):
            raise ValueError(
                "graph.while_: strategy='countdown' does not accept cond=/continue_flag=; "
                "use strategy='predicate' or strategy='auto' for flag-controlled loops."
            )
        return strategy

    is_pair = isinstance(body, (tuple, list)) and len(body) == 2
    if delta is not None or progress is not None:
        if delta is None or progress is None:
            raise ValueError(
                "graph.while_: budgeted strategy requires both delta= and progress= device tensors"
            )
        return "budgeted"
    if odd_graph is not None or is_pair:
        return "pingpong"
    if cur_tok is not None:
        return "decode"
    if continue_flag is not None:
        return "predicate"
    if cond is not None:
        if hasattr(cond, "data_ptr") and callable(cond.data_ptr):
            return "predicate"
        raise TypeError(
            f"graph.while_: cond must be None (countdown) or a device int32 flag tensor exposing "
            f".data_ptr(), got {type(cond).__name__}. Python callables cannot execute inside a "
            "single CUDA WHILE launch."
        )
    return "countdown"


def while_(
    cond: Any,
    body: Any,
    *,
    max_iters: int,
    strategy: str = "auto",
    continue_flag: Tensor | None = None,
    step_idx: Tensor | None = None,
    odd_graph: Any = None,
    delta: Tensor | None = None,
    progress: Tensor | None = None,
    budget: Tensor | None = None,
    cur_tok: Tensor | None = None,
    eos_ids: Sequence[int] = (),
    init_flag: bool = True,
    unroll_k: int = 2,
    warmup: int = 1,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | int | None = None,
):
    """Build a single-launch CUDA 12.4+/13.5 ``WHILE`` runner over existing Sleek runners.

    Selects among ``budgeted``, ``pingpong``, ``decode``, ``predicate``, and ``countdown`` when
    ``strategy="auto"``. ``body`` may be a captured ``CUDAGraph``, a zero-arg callable (captured
    automatically via :func:`capture`), or a ``(even_body, odd_body)`` pair for ping-pong mode.
    """
    eff_cond = cond if cond is not None else continue_flag
    resolved = select_while_strategy(
        cond,
        body,
        max_iters=max_iters,
        strategy=strategy,
        continue_flag=continue_flag,
        odd_graph=odd_graph,
        cur_tok=cur_tok,
        delta=delta,
        progress=progress,
    )
    common_kw: dict[str, Any] = {
        "green_ctx": green_ctx,
        "expected_body_us": expected_body_us,
        "allow_nested_conditional": allow_nested_conditional,
        "stream": stream,
    }

    if resolved == "budgeted":
        if delta is None or progress is None:
            raise ValueError("graph.while_(strategy='budgeted') requires delta= and progress= tensors")
        step_g = _ensure_captured_graph(body, warmup=warmup, stream=stream)
        runner = build_budgeted_while_graph(
            step_g, delta=delta, progress=progress, budget=budget, **common_kw
        )
        runner.max_iters = max_iters
        return runner

    if resolved == "pingpong":
        flag = continue_flag if continue_flag is not None else eff_cond
        _require_flag_tensor(flag, name="continue_flag", context="graph.while_(strategy='pingpong')")
        if isinstance(body, (tuple, list)) and len(body) == 2:
            even_g = _ensure_captured_graph(body[0], warmup=warmup, stream=stream)
            odd_g = _ensure_captured_graph(body[1], warmup=warmup, stream=stream)
        else:
            if odd_graph is None:
                raise ValueError(
                    "graph.while_(strategy='pingpong') requires body=(even, odd) or odd_graph=..."
                )
            even_g = _ensure_captured_graph(body, warmup=warmup, stream=stream)
            odd_g = _ensure_captured_graph(odd_graph, warmup=warmup, stream=stream)
        runner = build_pingpong_while_graph(
            even_g,
            odd_g,
            continue_flag=flag,
            unroll_k=unroll_k,
            step_idx=step_idx,
            init_flag=init_flag,
            **common_kw,
        )
        runner.max_iters = max_iters
        return runner

    if resolved == "decode":
        if cur_tok is None:
            raise ValueError("graph.while_(strategy='decode') requires cur_tok= device tensor")
        dec_g = _ensure_captured_graph(body, warmup=warmup, stream=stream)
        runner = build_decode_while_graph(dec_g, cur_tok=cur_tok, eos_ids=eos_ids, **common_kw)
        runner.max_iters = max_iters
        return runner

    if resolved == "predicate":
        flag = continue_flag if continue_flag is not None else eff_cond
        _require_flag_tensor(flag, name="cond/continue_flag", context="graph.while_(strategy='predicate')")
        body_g = _ensure_captured_graph(body, warmup=warmup, stream=stream)
        runner = build_predicate_while_graph(
            body_g,
            continue_flag=flag,
            step_idx=step_idx,
            init_flag=init_flag,
            **common_kw,
        )
        runner.max_iters = max_iters
        return runner

    # countdown
    body_g = _ensure_captured_graph(body, warmup=warmup, stream=stream)
    runner = build_while_graph(body_g, **common_kw)
    runner.max_iters = max_iters
    return runner


class IfElseGraphRunner:
    """Single-launch CUDA 12.4+/13.5 two-branch ``IF / ELSE`` conditional graph runner."""

    def __init__(
        self,
        then_graph: cuda.CUDAGraph,
        else_graph: cuda.CUDAGraph,
        *,
        flag: Tensor,
        flag_b: Tensor | None = None,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        _require_flag_tensor(flag, name="flag", context="IfElseGraphRunner")
        if flag_b is not None:
            _require_flag_tensor(flag_b, name="flag_b", context="IfElseGraphRunner")
        advs: list[str] = []
        for label, g in (("then_graph", then_graph), ("else_graph", else_graph)):
            bsum = dict(g.node_summary()) if hasattr(g, "node_summary") else None
            advs.extend(
                validate_conditional_graph_spec(
                    body_graph=g,
                    body_summary=bsum,
                    green_ctx=green_ctx,
                    expected_body_us=expected_body_us,
                    unroll_k=1,
                    allow_nested_conditional=allow_nested_conditional,
                    context=f"IfElseGraphRunner({label})",
                )
            )
        self.advisories: tuple[str, ...] = tuple(advs)
        self.then_graph = then_graph
        self.else_graph = else_graph
        self.flag = flag
        self.flag_b = flag_b
        self.controller_kernel: str = "sleek_set_cond_i32" if flag_b is None else "sleek_set_cond_and_i32"

        ks = _resolve_cond_kernels()
        k_ctrl = ks[self.controller_kernel]
        gb = cuda.GraphBuilder()
        n_if, h_if, bodies = gb.add_conditional_node(
            "if", num_bodies=2, default_value=0, assign_default=True
        )
        ctrl_args: list[tuple[str, int]] = [("u64", h_if), ("u64", flag.data_ptr())]
        keep: list[Any] = [k_ctrl, flag, then_graph, else_graph]
        if flag_b is not None:
            ctrl_args.append(("u64", flag_b.data_ptr()))
            keep.append(flag_b)
        n_ctrl, _ = gb.add_kernel_node(k_ctrl.func, (1, 1, 1), (1, 1, 1), ctrl_args)
        gb.add_edge(n_ctrl, n_if)
        bodies[0].add_child_graph_node(_raw_graph(then_graph))
        bodies[1].add_child_graph_node(_raw_graph(else_graph))
        gb.keep_objects(*keep)
        self.built: cuda.BuiltGraph | None = gb.instantiate()
        self.built.upload(_raw_stream(stream))

    def launch(self, *, stream: cuda.Stream | int | None = None) -> None:
        if self.built is None:
            raise RuntimeError("IfElseGraphRunner has been reset; construct a new runner before launching")
        eff_s = resolve_stream(stream=stream)
        self.built.launch(_raw_stream(eff_s))

    def node_summary(self) -> dict[str, int]:
        if self.built is None:
            return {}
        if hasattr(self.built, "node_summary"):
            return dict(self.built.node_summary())
        return {"kernel": 1, "conditional": 1}

    def explain(self) -> str:
        status = "active" if self.built is not None else "reset"
        mode = "flag" if self.flag_b is None else "flag && flag_b"
        return (
            f"IfElseGraphRunner ({status}): ctrl={self.controller_kernel} ({mode}) -> "
            f"IF(then_graph) ELSE(else_graph)\n"
            f"  parent_nodes: {self.node_summary()} (flat depth=1, zero MEMCPY)"
        )

    def reset(self) -> None:
        self.built = None

    def close(self) -> None:
        self.reset()

    def __str__(self) -> str:
        return self.explain()


def if_(
    cond: Tensor,
    then_fn: Any,
    else_fn: Any = None,
    *,
    flag_b: Tensor | None = None,
    warmup: int = 1,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | int | None = None,
) -> IfGraphRunner | IfElseGraphRunner:
    """Build a single-launch CUDA 12.4+/13.5 ``IF`` (or ``IF / ELSE``) conditional runner.

    ``then_fn`` and optional ``else_fn`` may be captured ``CUDAGraph`` objects or zero-arg
    callables (captured automatically via :func:`capture`).
    """
    _require_flag_tensor(cond, name="cond", context="graph.if_")
    if flag_b is not None:
        _require_flag_tensor(flag_b, name="flag_b", context="graph.if_")
    then_g = _ensure_captured_graph(then_fn, warmup=warmup, stream=stream)
    if else_fn is None:
        return build_if_graph(
            then_g,
            flag=cond,
            flag_b=flag_b,
            green_ctx=green_ctx,
            expected_body_us=expected_body_us,
            allow_nested_conditional=allow_nested_conditional,
            stream=stream,
        )
    else_g = _ensure_captured_graph(else_fn, warmup=warmup, stream=stream)
    return IfElseGraphRunner(
        then_g,
        else_g,
        flag=cond,
        flag_b=flag_b,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )
