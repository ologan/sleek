# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Flat sibling CUDA 12.4+/13.5 ``IF`` and staged conditional pipeline runners."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .. import cuda
from .._dtype import int32 as _int32
from .._tensor import Tensor
from ..ptx import resolve_stream
from ._cond_ptx import (
    _raw_graph,
    _raw_stream,
    _resolve_cond_kernels,
    _resolve_zeros,
    advise_conditional_body_latency,
    validate_conditional_graph_spec,
)


def _require_flag_tensor(flag: Any, *, name: str, context: str) -> None:
    if flag is None:
        raise ValueError(f"{context}: {name} must not be None")
    if not hasattr(flag, "data_ptr") or not callable(flag.data_ptr):
        raise TypeError(f"{context}: {name} must be a device tensor exposing .data_ptr(), got {type(flag).__name__}")


_VALID_STAGE_KINDS = ("auto", "child", "if", "while")


@dataclass(frozen=True)
class StageSpec:
    """Descriptor for one stage in a flat CUDA 12.4+/13.5 staged conditional pipeline.

    Supports three stage kinds (selected via ``kind`` or inferred when ``kind='auto'``):

    - ``'child'`` (default when ``flag is None`` and ``kind='auto'``): executes ``graph``
      unconditionally as a child graph node in the flat parent ``CUDAGraph``.
    - ``'if'`` (default when ``flag is not None`` and ``kind='auto'``): gated by
      ``sleek_set_cond_i32(h, flag)`` (or ``sleek_set_cond_and_i32(h, flag, flag_b)`` when
      ``flag_b`` is set) followed by a sibling ``CU_GRAPH_COND_TYPE_IF`` node wrapping ``graph``.
    - ``'while'``: flat gated (or ungated when ``flag is None``) ``CU_GRAPH_COND_TYPE_WHILE``
      stage driven by ``sleek_cond_while_init`` -> ``WHILE`` -> ``sleek_cond_while_step``.
      When ``flag`` (and optionally ``flag_b``) is false or ``*max_iters <= 0``, the body executes
      0 times. Otherwise it executes up to ``max_iters`` times, halting early whenever
      ``*continue_flag == 0``. Setting ``graph_b`` enables ``unroll_k=2`` zero-copy ping-pong
      execution (``even_child -> sleek_while_step_counter_dual -> IF(odd_child -> sleek_cond_while_step)``).
    """

    name: str
    graph: Any
    flag: Any = None
    flag_b: Any = None
    kind: str = "auto"
    max_iters: int | Any | None = None
    continue_flag: Any = None
    step_idx: Any = None
    graph_b: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"StageSpec: name must be a non-empty string, got {self.name!r}")
        if self.graph is None:
            raise ValueError(f"StageSpec({self.name!r}): graph must not be None")
        if self.flag_b is not None and self.flag is None:
            raise ValueError(f"StageSpec({self.name!r}): flag_b requires flag to be set")
        if not isinstance(self.kind, str) or self.kind not in _VALID_STAGE_KINDS:
            raise ValueError(
                f"StageSpec({self.name!r}): kind must be one of {_VALID_STAGE_KINDS}, got {self.kind!r}"
            )

        rkind = self.resolved_kind
        while_only = [
            fname
            for fname, val in (
                ("max_iters", self.max_iters),
                ("continue_flag", self.continue_flag),
                ("step_idx", self.step_idx),
                ("graph_b", self.graph_b),
            )
            if val is not None
        ]
        if rkind == "while":
            if self.max_iters is None:
                raise ValueError(
                    f"StageSpec({self.name!r}): kind='while' requires max_iters "
                    f"(non-negative int or device int32[1] tensor)"
                )
            if isinstance(self.max_iters, bool):
                raise TypeError(
                    f"StageSpec({self.name!r}): max_iters must be a non-negative int or device tensor, got bool"
                )
            if isinstance(self.max_iters, int):
                if self.max_iters < 0:
                    raise ValueError(
                        f"StageSpec({self.name!r}): max_iters must be >= 0, got {self.max_iters!r}"
                    )
            else:
                _require_flag_tensor(
                    self.max_iters, name="max_iters", context=f"StageSpec({self.name!r})"
                )
            if self.continue_flag is not None:
                _require_flag_tensor(
                    self.continue_flag, name="continue_flag", context=f"StageSpec({self.name!r})"
                )
            if self.step_idx is not None:
                _require_flag_tensor(
                    self.step_idx, name="step_idx", context=f"StageSpec({self.name!r})"
                )
        elif rkind == "if":
            if self.flag is None:
                raise ValueError(f"StageSpec({self.name!r}): kind='if' requires flag to be set")
            if while_only:
                raise ValueError(
                    f"StageSpec({self.name!r}): {', '.join(while_only)} only allowed for kind='while', not kind='if'"
                )
        else:  # "child"
            if self.flag is not None or self.flag_b is not None:
                raise ValueError(
                    f"StageSpec({self.name!r}): flag/flag_b are not allowed for kind='child'"
                )
            if while_only:
                raise ValueError(
                    f"StageSpec({self.name!r}): {', '.join(while_only)} only allowed for kind='while', not kind='child'"
                )

    @property
    def resolved_kind(self) -> str:
        if self.kind == "auto":
            return "if" if self.flag is not None else "child"
        return self.kind

    @property
    def is_conditional(self) -> bool:
        return self.resolved_kind in ("if", "while")

    @property
    def unroll_k(self) -> int:
        return 2 if (self.resolved_kind == "while" and self.graph_b is not None) else 1

    @property
    def controller_kernel(self) -> str | None:
        rkind = self.resolved_kind
        if rkind == "child":
            return None
        if rkind == "while":
            return "sleek_cond_while_init"
        return "sleek_set_cond_i32" if self.flag_b is None else "sleek_set_cond_and_i32"


@dataclass(frozen=True)
class StagedIfPlan:
    """Pure-CPU dry-run topology & guardrail validation plan for :class:`StagedIfGraphRunner`."""

    stages: tuple[StageSpec, ...]
    stage_summaries: tuple[dict[str, int] | None, ...]
    num_conditional_stages: int
    num_unconditional_stages: int
    max_conditional_depth: int
    expected_parent_nodes: dict[str, int]
    edges: tuple[tuple[str, str], ...]
    advisories: tuple[str, ...]

    @property
    def num_if_stages(self) -> int:
        return sum(1 for st in self.stages if st.resolved_kind == "if")

    @property
    def num_while_stages(self) -> int:
        return sum(1 for st in self.stages if st.resolved_kind == "while")

    @classmethod
    def from_stages(
        cls,
        stages: Sequence[StageSpec],
        *,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        context: str = "StagedIfGraphRunner",
        warn: bool = True,
    ) -> StagedIfPlan:
        return plan_staged_if_graph(
            stages,
            green_ctx=green_ctx,
            expected_body_us=expected_body_us,
            allow_nested_conditional=allow_nested_conditional,
            context=context,
            warn=warn,
        )

    def explain(self) -> str:
        """Render a concise human-readable DAG and guardrail summary (CPU-safe, zero GPU calls)."""
        if self.num_while_stages == 0:
            header = (
                f"StagedIfPlan: {len(self.stages)} stage(s) "
                f"({self.num_conditional_stages} conditional IF, {self.num_unconditional_stages} unconditional child) "
                f"[max_cond_depth={self.max_conditional_depth}, parent_nodes={self.expected_parent_nodes}]"
            )
        else:
            header = (
                f"StagedConditionalPlan: {len(self.stages)} stage(s) "
                f"({self.num_if_stages} IF, {self.num_while_stages} WHILE, "
                f"{self.num_unconditional_stages} unconditional child) "
                f"[max_cond_depth={self.max_conditional_depth}, parent_nodes={self.expected_parent_nodes}]"
            )
        lines = [header]
        for idx, st in enumerate(self.stages):
            body_s = self.stage_summaries[idx]
            body_txt = f", body={body_s}" if body_s is not None else ""
            rkind = st.resolved_kind
            if rkind == "child":
                lines.append(f"  [{idx}] {st.name}: UNCONDITIONAL child_graph{body_txt}")
            elif rkind == "if":
                ctrl = st.controller_kernel
                lines.append(f"  [{idx}] {st.name}: IF (ctrl={ctrl}){body_txt}")
            else:
                gate = "ungated" if st.flag is None else ("flag" if st.flag_b is None else "flag && flag_b")
                step_txt = (
                    "sleek_cond_while_step"
                    if st.graph_b is None
                    else "pingpong(unroll_k=2, sleek_while_step_counter_dual + sleek_cond_while_step)"
                )
                extras: list[str] = []
                if st.continue_flag is not None:
                    extras.append("early_exit=continue_flag")
                if st.step_idx is not None:
                    extras.append("step_idx")
                extra_txt = f", {', '.join(extras)}" if extras else ""
                lines.append(
                    f"  [{idx}] {st.name}: WHILE (gate={gate}, init=sleek_cond_while_init, "
                    f"step={step_txt}{extra_txt}){body_txt}"
                )
        if self.advisories:
            lines.append(f"  advisories: {len(self.advisories)}")
            for adv in self.advisories:
                lines.append(f"    - {adv}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()


def plan_staged_if_graph(
    stages: Sequence[StageSpec],
    *,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    context: str = "StagedIfGraphRunner",
    warn: bool = True,
) -> StagedIfPlan:
    """Validate stage specs & CUDA 12.4–13.5 guardrails on CPU and return a :class:`StagedIfPlan`."""
    stage_list = tuple(stages)
    if not stage_list:
        raise ValueError(f"{context}: stages must be non-empty")
    seen_while_names: set[str] = set()
    for idx, st in enumerate(stage_list):
        if not isinstance(st, StageSpec):
            raise TypeError(f"{context}: stages[{idx}] must be a StageSpec, got {type(st).__name__}")
        if st.resolved_kind == "while":
            if st.name in seen_while_names:
                raise ValueError(f"{context}: duplicate while stage name {st.name!r}")
            seen_while_names.add(st.name)

    # Enforce GreenContext + Conditional rejection up front
    advs: list[str] = []
    if green_ctx is not None:
        validate_conditional_graph_spec(
            green_ctx=green_ctx,
            context=context,
            warn=warn,
        )

    summaries: list[dict[str, int] | None] = []
    edges: list[tuple[str, str]] = []
    prev_label: str | None = None
    n_cond = 0
    n_uncond = 0
    checked_latency = False
    max_depth = 0

    for idx, st in enumerate(stage_list):
        rkind = st.resolved_kind
        uk = st.unroll_k
        body_sum = dict(st.graph.node_summary()) if hasattr(st.graph, "node_summary") else None
        summaries.append(body_sum)
        eff_body_us: float | None = None
        if st.is_conditional and not checked_latency and expected_body_us is not None:
            eff_body_us = expected_body_us
            checked_latency = True
        if st.is_conditional:
            stage_advs = validate_conditional_graph_spec(
                body_graph=st.graph,
                body_summary=body_sum,
                green_ctx=None,
                expected_body_us=eff_body_us,
                unroll_k=uk,
                allow_nested_conditional=allow_nested_conditional,
                context=f"{context}[{st.name}]",
                warn=warn,
            )
        elif body_sum is not None:
            # Unconditional child graphs execute outside any conditional IF/WHILE body, so
            # legacy MEMCPY nodes are legal there; still enforce nested CONDITIONAL guardrails.
            child_sum = {k: v for k, v in body_sum.items() if k != "memcpy"}
            stage_advs = validate_conditional_graph_spec(
                body_graph=None,
                body_summary=child_sum,
                green_ctx=None,
                expected_body_us=None,
                unroll_k=uk,
                allow_nested_conditional=allow_nested_conditional,
                context=f"{context}[{st.name}]",
                warn=warn,
            )
        else:
            stage_advs = []
        advs.extend(stage_advs)
        child_nested = body_sum is not None and int(body_sum.get("conditional", 0)) > 0

        if rkind == "while" and st.graph_b is not None:
            body_b_sum = dict(st.graph_b.node_summary()) if hasattr(st.graph_b, "node_summary") else None
            stage_b_advs = validate_conditional_graph_spec(
                body_graph=st.graph_b,
                body_summary=body_b_sum,
                green_ctx=None,
                expected_body_us=None,
                unroll_k=uk,
                allow_nested_conditional=allow_nested_conditional,
                context=f"{context}[{st.name}:graph_b]",
                warn=warn,
            )
            advs.extend(stage_b_advs)
            if body_b_sum is not None and int(body_b_sum.get("conditional", 0)) > 0:
                child_nested = True

        if rkind == "child":
            n_uncond += 1
            base_depth = 0
            cur_label = f"child:{idx}:{st.name}"
            if prev_label is not None:
                edges.append((prev_label, cur_label))
            prev_label = cur_label
        elif rkind == "if":
            n_cond += 1
            base_depth = 1
            ctrl_label = f"ctrl:{idx}:{st.name}"
            if_label = f"if:{idx}:{st.name}"
            if prev_label is not None:
                edges.append((prev_label, ctrl_label))
            edges.append((ctrl_label, if_label))
            prev_label = if_label
        else:  # "while"
            n_cond += 1
            base_depth = 2 if st.graph_b is not None else 1
            ctrl_label = f"ctrl:{idx}:{st.name}"
            while_label = f"while:{idx}:{st.name}"
            if prev_label is not None:
                edges.append((prev_label, ctrl_label))
            edges.append((ctrl_label, while_label))
            prev_label = while_label

        max_depth = max(max_depth, base_depth + (1 if child_nested else 0))

    if not checked_latency and expected_body_us is not None:
        adv = advise_conditional_body_latency(expected_body_us, unroll_k=1, context=context, warn=warn)
        if adv is not None:
            advs.append(adv)

    parent_nodes: dict[str, int] = {}
    if n_cond > 0:
        parent_nodes["kernel"] = n_cond
        parent_nodes["conditional"] = n_cond
    if n_uncond > 0:
        parent_nodes["child_graph"] = n_uncond

    return StagedIfPlan(
        stages=stage_list,
        stage_summaries=tuple(summaries),
        num_conditional_stages=n_cond,
        num_unconditional_stages=n_uncond,
        max_conditional_depth=max_depth,
        expected_parent_nodes=parent_nodes,
        edges=tuple(edges),
        advisories=tuple(advs),
    )


class IfGraphRunner:
    """Single-launch CUDA 12.4+/13.5 ``IF`` conditional runner wrapping a captured ``CUDAGraph``.

    Builds ONE flat parent graph with a 1-thread allowlisted driver-JIT PTX controller node (``sleek_set_cond_i32``
    or ``sleek_set_cond_and_i32`` when ``flag_b`` is given) feeding a ``CU_GRAPH_COND_TYPE_IF``
    node wrapping ``body_graph``. Zero host syncs and zero ``MEMCPY`` nodes.
    """

    def __init__(
        self,
        body_graph: cuda.CUDAGraph,
        *,
        flag: Tensor,
        flag_b: Tensor | None = None,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        if body_graph is None:
            raise ValueError("IfGraphRunner: body_graph must not be None")
        if flag_b is not None and flag is None:
            raise ValueError("IfGraphRunner: flag_b requires flag to be set")
        _require_flag_tensor(flag, name="flag", context="IfGraphRunner")
        if flag_b is not None:
            _require_flag_tensor(flag_b, name="flag_b", context="IfGraphRunner")

        self._body_summary: dict[str, int] | None = (
            dict(body_graph.node_summary()) if hasattr(body_graph, "node_summary") else None
        )
        self.advisories: tuple[str, ...] = tuple(
            validate_conditional_graph_spec(
                body_graph=body_graph,
                body_summary=self._body_summary,
                green_ctx=green_ctx,
                expected_body_us=expected_body_us,
                unroll_k=1,
                allow_nested_conditional=allow_nested_conditional,
                context="IfGraphRunner",
            )
        )
        self.body_graph = body_graph
        self.flag = flag
        self.flag_b = flag_b
        self.controller_kernel: str = "sleek_set_cond_i32" if flag_b is None else "sleek_set_cond_and_i32"

        ks = _resolve_cond_kernels()
        k_ctrl = ks[self.controller_kernel]
        gb = cuda.GraphBuilder()
        n_if, h_if, bodies = gb.add_conditional_node(
            "if", num_bodies=1, default_value=0, assign_default=True
        )
        ctrl_args: list[tuple[str, int]] = [("u64", h_if), ("u64", flag.data_ptr())]
        keep: list[Any] = [k_ctrl, flag, body_graph]
        if flag_b is not None:
            ctrl_args.append(("u64", flag_b.data_ptr()))
            keep.append(flag_b)
        n_ctrl, _ = gb.add_kernel_node(k_ctrl.func, (1, 1, 1), (1, 1, 1), ctrl_args)
        gb.add_edge(n_ctrl, n_if)
        bodies[0].add_child_graph_node(_raw_graph(body_graph))
        gb.keep_objects(*keep)
        self.built: cuda.BuiltGraph | None = gb.instantiate()
        self.built.upload(_raw_stream(stream))

    def launch(self, *, stream: cuda.Stream | int | None = None) -> None:
        """Execute ``ctrl -> IF(body_graph)`` in ONE ``cuGraphLaunch`` (zero host sync)."""
        if self.built is None:
            raise RuntimeError("IfGraphRunner has been reset; construct a new runner before launching")
        eff_s = resolve_stream(stream=stream)
        self.built.launch(_raw_stream(eff_s))

    def node_summary(self) -> dict[str, int]:
        """Return parent executable graph node type counts (empty dict after ``reset()``)."""
        if self.built is None:
            return {}
        if hasattr(self.built, "node_summary"):
            return dict(self.built.node_summary())
        return {"kernel": 1, "conditional": 1}

    def explain(self) -> str:
        """Render a concise summary of this ``IF`` runner's controller, topology, and guardrails."""
        status = "active" if self.built is not None else "reset"
        mode = "flag" if self.flag_b is None else "flag && flag_b"
        body_txt = f", body={self._body_summary}" if self._body_summary is not None else ""
        return (
            f"IfGraphRunner ({status}): ctrl={self.controller_kernel} ({mode}) -> IF(body_graph)\n"
            f"  parent_nodes: {self.node_summary()}{body_txt} (flat depth=1, zero MEMCPY)"
        )

    def reset(self) -> None:
        """Release the instantiated executable graph and keep-alive references (idempotent)."""
        self.built = None

    def close(self) -> None:
        """Alias for :meth:`reset`."""
        self.reset()

    def __str__(self) -> str:
        return self.explain()


class StagedIfGraphRunner:
    """Single-launch flat CUDA 12.4+/13.5 pipeline linking unconditional, ``IF``, and gated ``WHILE`` stages.

    Composes an ordered sequence of :class:`StageSpec` entries into ONE flat parent ``CUDAGraph``
    with linear dependencies ``stage[0] -> stage[1] -> ... -> stage[k-1]``, keeping single-body
    ``WHILE`` and ``IF`` siblings strictly at ``max_conditional_depth = 1`` (100% CUDA 13.5 legal),
    zero ``MEMCPY`` nodes, and zero host syncs.
    """

    def __init__(
        self,
        stages: Sequence[StageSpec],
        *,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        plan = plan_staged_if_graph(
            stages,
            green_ctx=green_ctx,
            expected_body_us=expected_body_us,
            allow_nested_conditional=allow_nested_conditional,
            context="StagedIfGraphRunner",
        )
        for st in plan.stages:
            if st.flag is not None:
                _require_flag_tensor(st.flag, name="flag", context=f"StagedIfGraphRunner[{st.name}]")
                if st.flag_b is not None:
                    _require_flag_tensor(st.flag_b, name="flag_b", context=f"StagedIfGraphRunner[{st.name}]")
            if st.resolved_kind == "while":
                if not isinstance(st.max_iters, int):
                    _require_flag_tensor(
                        st.max_iters, name="max_iters", context=f"StagedIfGraphRunner[{st.name}]"
                    )
                if st.continue_flag is not None:
                    _require_flag_tensor(
                        st.continue_flag,
                        name="continue_flag",
                        context=f"StagedIfGraphRunner[{st.name}]",
                    )
                if st.step_idx is not None:
                    _require_flag_tensor(
                        st.step_idx, name="step_idx", context=f"StagedIfGraphRunner[{st.name}]"
                    )

        self.plan: StagedIfPlan = plan
        self.stages: tuple[StageSpec, ...] = plan.stages
        self.advisories: tuple[str, ...] = plan.advisories
        self.while_states: dict[str, Tensor] = {}
        self.while_max_iters: dict[str, Tensor] = {}

        eff_s = resolve_stream(stream=stream)
        ks = _resolve_cond_kernels() if plan.num_conditional_stages > 0 else {}
        gb = cuda.GraphBuilder()
        keep: list[Any] = []
        prev_node: int | None = None

        for st in plan.stages:
            keep.append(st.graph)
            rkind = st.resolved_kind
            if rkind == "child":
                deps = [prev_node] if prev_node is not None else []
                n_child = gb.add_child_graph_node(_raw_graph(st.graph), deps=deps)
                prev_node = n_child
            elif rkind == "if":
                n_if, h_if, bodies = gb.add_conditional_node(
                    "if", num_bodies=1, default_value=0, assign_default=True
                )
                ctrl_name = st.controller_kernel
                assert ctrl_name is not None
                k_ctrl = ks[ctrl_name]
                ctrl_args: list[tuple[str, int]] = [("u64", h_if), ("u64", st.flag.data_ptr())]
                keep.extend([k_ctrl, st.flag])
                if st.flag_b is not None:
                    ctrl_args.append(("u64", st.flag_b.data_ptr()))
                    keep.append(st.flag_b)
                ctrl_deps = [prev_node] if prev_node is not None else []
                n_ctrl, _ = gb.add_kernel_node(
                    k_ctrl.func,
                    (1, 1, 1),
                    (1, 1, 1),
                    ctrl_args,
                    deps=ctrl_deps,
                )
                gb.add_edge(n_ctrl, n_if)
                bodies[0].add_child_graph_node(_raw_graph(st.graph))
                prev_node = n_if
            else:  # "while"
                with cuda.stream(eff_s):
                    state_buf = _resolve_zeros((2,), dtype=_int32, device="cuda")
                    if isinstance(st.max_iters, int):
                        max_iters_buf = _resolve_zeros((1,), dtype=_int32, device="cuda")
                        if st.max_iters != 0:
                            max_iters_buf.fill_(int(st.max_iters))
                    else:
                        max_iters_buf = st.max_iters
                self.while_states[st.name] = state_buf
                self.while_max_iters[st.name] = max_iters_buf

                k_init = ks["sleek_cond_while_init"]
                k_step = ks["sleek_cond_while_step"]
                keep.extend([k_init, k_step, state_buf, max_iters_buf])
                if st.flag is not None:
                    keep.append(st.flag)
                if st.flag_b is not None:
                    keep.append(st.flag_b)
                if st.continue_flag is not None:
                    keep.append(st.continue_flag)
                if st.step_idx is not None:
                    keep.append(st.step_idx)

                gate_a_ptr = st.flag.data_ptr() if st.flag is not None else 0
                gate_b_ptr = st.flag_b.data_ptr() if st.flag_b is not None else 0
                state_ptr = state_buf.data_ptr()
                max_iters_ptr = max_iters_buf.data_ptr()
                cont_ptr = st.continue_flag.data_ptr() if st.continue_flag is not None else 0
                step_idx_ptr = st.step_idx.data_ptr() if st.step_idx is not None else 0

                n_while, h_while, bodies = gb.add_conditional_node(
                    "while", num_bodies=1, default_value=0, assign_default=False
                )
                ctrl_deps = [prev_node] if prev_node is not None else []
                n_init, _ = gb.add_kernel_node(
                    k_init.func,
                    (1, 1, 1),
                    (1, 1, 1),
                    [
                        ("u64", h_while),
                        ("u64", gate_a_ptr),
                        ("u64", gate_b_ptr),
                        ("u64", state_ptr),
                        ("u64", max_iters_ptr),
                        ("u64", cont_ptr),
                        ("u64", step_idx_ptr),
                    ],
                    deps=ctrl_deps,
                )
                gb.add_edge(n_init, n_while)

                body = bodies[0]
                if st.graph_b is None:
                    n_step = body.add_child_graph_node(_raw_graph(st.graph))
                    body.add_kernel_node(
                        k_step.func,
                        (1, 1, 1),
                        (1, 1, 1),
                        [
                            ("u64", h_while),
                            ("u64", state_ptr),
                            ("u64", cont_ptr),
                            ("u64", step_idx_ptr),
                        ],
                        deps=[n_step],
                    )
                else:
                    k_dual = ks["sleek_while_step_counter_dual"]
                    keep.extend([k_dual, st.graph_b])
                    n_if_odd, h_if_odd, if_bodies = body.add_conditional_node(
                        "if", num_bodies=1, default_value=0, assign_default=True
                    )
                    n_even = body.add_child_graph_node(_raw_graph(st.graph))
                    n_dual, _ = body.add_kernel_node(
                        k_dual.func,
                        (1, 1, 1),
                        (1, 1, 1),
                        [
                            ("u64", h_while),
                            ("u64", h_if_odd),
                            ("u64", cont_ptr),
                            ("u64", state_ptr),
                            ("u64", step_idx_ptr),
                        ],
                        deps=[n_even],
                    )
                    body.add_edge(n_dual, n_if_odd)
                    odd_body = if_bodies[0]
                    n_odd = odd_body.add_child_graph_node(_raw_graph(st.graph_b))
                    odd_body.add_kernel_node(
                        k_step.func,
                        (1, 1, 1),
                        (1, 1, 1),
                        [
                            ("u64", h_while),
                            ("u64", state_ptr),
                            ("u64", cont_ptr),
                            ("u64", step_idx_ptr),
                        ],
                        deps=[n_odd],
                    )
                prev_node = n_while

        gb.keep_objects(*keep)
        self.built: cuda.BuiltGraph | None = gb.instantiate()
        self.built.upload(_raw_stream(eff_s))

    def set_while_max_iters(
        self,
        stage_name: str,
        max_iters: int,
        *,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        """Update a ``while`` stage's device ``max_iters`` ceiling between launches without rebuilding."""
        if self.built is None:
            raise RuntimeError("StagedIfGraphRunner has been reset; construct a new runner before updating")
        if stage_name not in self.while_max_iters:
            raise KeyError(
                f"Unknown while stage {stage_name!r}; available: {sorted(self.while_max_iters)}"
            )
        if isinstance(max_iters, bool) or not isinstance(max_iters, int):
            raise TypeError(f"max_iters must be a non-negative int, got {type(max_iters).__name__}")
        if max_iters < 0:
            raise ValueError(f"max_iters must be >= 0, got {max_iters!r}")
        eff_s = resolve_stream(stream=stream)
        with cuda.stream(eff_s):
            self.while_max_iters[stage_name].fill_(int(max_iters))

    def while_iters_executed(
        self,
        stage_name: str,
        *,
        stream: cuda.Stream | int | None = None,
    ) -> int:
        """Synchronize and return ``iters_executed`` (``state[1]``) from the last launch for ``stage_name``."""
        if stage_name not in self.while_states:
            raise KeyError(
                f"Unknown while stage {stage_name!r}; available: {sorted(self.while_states)}"
            )
        eff_s = resolve_stream(stream=stream)
        if eff_s is not None:
            eff_s.synchronize()
        else:
            cuda.synchronize()
        return int(self.while_states[stage_name].cpu().numpy()[1])

    def launch(self, *, stream: cuda.Stream | int | None = None) -> None:
        """Execute the entire flat staged pipeline in ONE ``cuGraphLaunch`` (zero host sync)."""
        if self.built is None:
            raise RuntimeError("StagedIfGraphRunner has been reset; construct a new runner before launching")
        eff_s = resolve_stream(stream=stream)
        self.built.launch(_raw_stream(eff_s))

    def node_summary(self) -> dict[str, int]:
        """Return parent executable graph node type counts (empty dict after ``reset()``)."""
        if self.built is None:
            return {}
        if hasattr(self.built, "node_summary"):
            return dict(self.built.node_summary())
        return dict(self.plan.expected_parent_nodes)

    def explain(self) -> str:
        """Render the flat staged pipeline plan and live runner status."""
        status = "active" if self.built is not None else "reset"
        return f"StagedIfGraphRunner ({status})\n{self.plan.explain()}"

    def reset(self) -> None:
        """Release the instantiated executable graph and keep-alive references (idempotent)."""
        self.built = None

    def close(self) -> None:
        """Alias for :meth:`reset`."""
        self.reset()

    def __str__(self) -> str:
        return self.explain()


def build_if_graph(
    body_graph: cuda.CUDAGraph,
    *,
    flag: Tensor,
    flag_b: Tensor | None = None,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | int | None = None,
) -> IfGraphRunner:
    """Wrap a captured ``CUDAGraph`` in a single-launch flat CUDA ``IF`` runner (zero ``nvcc``)."""
    return IfGraphRunner(
        body_graph,
        flag=flag,
        flag_b=flag_b,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )


def build_staged_if_graph(
    stages: Sequence[StageSpec],
    *,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | int | None = None,
) -> StagedIfGraphRunner:
    """Compose ordered :class:`StageSpec` stages into ONE flat CUDA 12.4+/13.5 conditional graph runner."""
    return StagedIfGraphRunner(
        stages,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )


StagedConditionalPlan = StagedIfPlan
plan_staged_conditional_graph = plan_staged_if_graph
StagedConditionalGraphRunner = StagedIfGraphRunner
build_staged_conditional_graph = build_staged_if_graph

