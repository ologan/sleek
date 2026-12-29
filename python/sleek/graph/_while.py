# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single-launch CUDA 12.4+/13.5 ``WHILE`` conditional graph runners and builders."""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .. import cuda
from .._dtype import int32 as _int32
from .._tensor import Tensor, from_numpy
from ..ptx import resolve_stream
from ._cond_ptx import (
    _raw_graph,
    _raw_stream,
    _resolve_cond_kernels,
    _resolve_zeros,
    _validate_while_child_graph,
)


class WhileGraphRunner:
    """Single-launch CUDA 12.4+/13.5 ``WHILE`` loop wrapping any captured ``sleek.cuda.CUDAGraph``."""

    def __init__(
        self,
        body_graph: cuda.CUDAGraph,
        *,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        self.advisories: tuple[str, ...] = tuple(
            _validate_while_child_graph(
                body_graph,
                green_ctx=green_ctx,
                expected_body_us=expected_body_us,
                allow_nested_conditional=allow_nested_conditional,
                context="WhileGraphRunner",
            )
        )
        k_countdown = _resolve_cond_kernels()["sleek_while_countdown"]
        self._steps_left = _resolve_zeros((1,), dtype=_int32, device="cuda")
        gb = cuda.GraphBuilder()
        _, h_while, bodies = gb.add_conditional_node(
            "while", num_bodies=1, default_value=1, assign_default=True
        )
        n_child = bodies[0].add_child_graph_node(_raw_graph(body_graph))
        bodies[0].add_kernel_node(
            k_countdown.func,
            (1, 1, 1),
            (1, 1, 1),
            [("u64", h_while), ("u64", self._steps_left.data_ptr())],
            deps=[n_child],
        )
        gb.keep_objects(k_countdown, self._steps_left)
        self.built: cuda.BuiltGraph = gb.instantiate()
        self.built.upload(_raw_stream(stream))

    def run(self, count: int, *, stream: cuda.Stream | int | None = None) -> None:
        """Execute ``body_graph`` exactly ``count`` times on GPU in ONE single ``cuGraphLaunch``."""
        n = int(count)
        if n <= 0:
            return
        eff_s = resolve_stream(stream=stream)
        with cuda.stream(eff_s):
            self._steps_left.fill_(n)
            self.built.launch(_raw_stream(eff_s))


class DecodeWhileRunner:
    """Single-launch CUDA 12.4+/13.5 ``WHILE`` autoregressive decode loop with exact device-side EOS stopping.

    Wraps a captured single-step decode ``CUDAGraph`` inside a CUDA ``WHILE`` conditional node alongside
    a 1-thread allowlisted driver-JIT PTX EOS/step-budget checker. Executes up to ``max_steps`` decode steps in ONE single
    ``cuGraphLaunch`` with zero host-device syncs during generation and zero wasted overshoot tokens past EOS.
    """

    def __init__(
        self,
        decode_graph: cuda.CUDAGraph,
        *,
        cur_tok: Tensor,
        eos_ids: Sequence[int] = (),
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        self.advisories: tuple[str, ...] = tuple(
            _validate_while_child_graph(
                decode_graph,
                green_ctx=green_ctx,
                expected_body_us=expected_body_us,
                allow_nested_conditional=allow_nested_conditional,
                context="DecodeWhileRunner",
            )
        )
        ks = _resolve_cond_kernels()
        k_decode_init = ks["sleek_while_decode_eos_init"]
        k_decode_eos = ks["sleek_while_decode_eos"]
        eos_sorted = sorted({int(x) for x in eos_ids})
        self.eos_ids: tuple[int, ...] = tuple(eos_sorted)
        self._state = _resolve_zeros((2,), dtype=_int32, device="cuda")  # [steps_left, produced]
        eos_arr = np.array(eos_sorted if eos_sorted else [0], dtype=np.int32)
        self._eos_buf = from_numpy(eos_arr).to("cuda")
        self._n_eos = len(eos_sorted)

        gb = cuda.GraphBuilder()
        # Entry check node runs BEFORE the WHILE node so an EOS produced by prefill executes 0 body steps!
        n_init, _ = gb.add_kernel_node(
            k_decode_init.func,
            (1, 1, 1),
            (1, 1, 1),
            [
                ("u64", 0),
                ("u64", cur_tok.data_ptr()),
                ("u64", self._state.data_ptr()),
                ("u64", self._eos_buf.data_ptr()),
                ("i32", self._n_eos),
            ],
        )
        _, h_while, bodies = gb.add_conditional_node(
            "while", num_bodies=1, default_value=0, assign_default=False, deps=[n_init]
        )
        n_step = bodies[0].add_child_graph_node(_raw_graph(decode_graph))
        bodies[0].add_kernel_node(
            k_decode_eos.func,
            (1, 1, 1),
            (1, 1, 1),
            [
                ("u64", h_while),
                ("u64", cur_tok.data_ptr()),
                ("u64", self._state.data_ptr()),
                ("u64", self._eos_buf.data_ptr()),
                ("i32", self._n_eos),
            ],
            deps=[n_step],
        )
        gb.keep_objects(k_decode_init, k_decode_eos, self._state, self._eos_buf, cur_tok)
        self.built: cuda.BuiltGraph = gb.instantiate()
        self.built.update_kernel_node(
            n_init,
            k_decode_init.func,
            (1, 1, 1),
            (1, 1, 1),
            [
                ("u64", h_while),
                ("u64", cur_tok.data_ptr()),
                ("u64", self._state.data_ptr()),
                ("u64", self._eos_buf.data_ptr()),
                ("i32", self._n_eos),
            ],
        )
        self.built.upload(_raw_stream(stream))

    def launch(self, max_steps: int, *, stream: cuda.Stream | int | None = None) -> None:
        """Queue up to ``max_steps`` GPU-driven decode steps in ONE launch (asynchronous; no host sync)."""
        n = int(max_steps)
        if n <= 0:
            return
        init = np.array([n, 0], dtype=np.int32)
        eff_s = resolve_stream(stream=stream)
        with cuda.stream(eff_s):
            self._state.copy_(from_numpy(init))
            self.built.launch(_raw_stream(eff_s))

    def run(self, max_steps: int, *, stream: cuda.Stream | int | None = None) -> int:
        """Launch single-graph EOS-aware decode, synchronize once, and return exact produced step count."""
        n = int(max_steps)
        if n <= 0:
            return 0
        eff_s = resolve_stream(stream=stream)
        self.launch(n, stream=eff_s)
        if eff_s is not None:
            eff_s.synchronize()
        else:
            cuda.synchronize()
        return int(self._state.cpu().numpy()[1])


class PredicateWhileRunner:
    """Single-launch CUDA 12.4+/13.5 ``WHILE`` loop controlled by a GPU-resident ``int32`` predicate.

    Executes ``body_graph`` up to ``max_steps`` times in ONE ``cuGraphLaunch`` with zero host syncs,
    halting immediately whenever ``*continue_flag == 0`` (including 0-iteration early exit when
    ``init_flag=True``). Optionally maintains a GPU-resident ``step_idx`` tensor (``0, 1, 2, ...``)
    readable by loop-step-conditioned kernels.
    """

    def __init__(
        self,
        body_graph: cuda.CUDAGraph,
        *,
        continue_flag: Tensor,
        step_idx: Tensor | None = None,
        init_flag: bool = True,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        self.advisories: tuple[str, ...] = tuple(
            _validate_while_child_graph(
                body_graph,
                green_ctx=green_ctx,
                expected_body_us=expected_body_us,
                allow_nested_conditional=allow_nested_conditional,
                context="PredicateWhileRunner",
            )
        )
        ks = _resolve_cond_kernels()
        k_init = ks["sleek_while_flag_init"]
        k_step = ks["sleek_while_step_counter"] if step_idx is not None else ks["sleek_while_flag_step"]
        self.continue_flag = continue_flag
        self.step_idx = step_idx
        self.init_flag = bool(init_flag)
        self._state = _resolve_zeros((2,), dtype=_int32, device="cuda")  # [steps_left, iters_executed]

        gb = cuda.GraphBuilder()
        keep: list[Any] = [k_step, self._state, continue_flag]
        if step_idx is not None:
            keep.append(step_idx)

        if self.init_flag:
            n_while, h_while, bodies = gb.add_conditional_node(
                "while", num_bodies=1, default_value=0, assign_default=False
            )
            n_init, _ = gb.add_kernel_node(
                k_init.func,
                (1, 1, 1),
                (1, 1, 1),
                [
                    ("u64", h_while),
                    ("u64", continue_flag.data_ptr()),
                    ("u64", self._state.data_ptr()),
                ],
            )
            gb.add_edge(n_init, n_while)
            keep.append(k_init)
        else:
            _, h_while, bodies = gb.add_conditional_node(
                "while", num_bodies=1, default_value=1, assign_default=True
            )

        n_step = bodies[0].add_child_graph_node(_raw_graph(body_graph))
        step_args: list[tuple[str, int]] = [
            ("u64", h_while),
            ("u64", continue_flag.data_ptr()),
            ("u64", self._state.data_ptr()),
        ]
        if step_idx is not None:
            step_args.append(("u64", step_idx.data_ptr()))
        bodies[0].add_kernel_node(k_step.func, (1, 1, 1), (1, 1, 1), step_args, deps=[n_step])
        gb.keep_objects(*keep)
        self.built: cuda.BuiltGraph = gb.instantiate()
        self.built.upload(_raw_stream(stream))

    def launch(self, max_steps: int, *, stream: cuda.Stream | int | None = None) -> None:
        """Queue up to ``max_steps`` GPU-predicated iterations in ONE launch (asynchronous; no host sync)."""
        n = int(max_steps)
        if n <= 0:
            return
        init = np.array([n, 0], dtype=np.int32)
        eff_s = resolve_stream(stream=stream)
        with cuda.stream(eff_s):
            self._state.copy_(from_numpy(init))
            if self.step_idx is not None:
                self.step_idx.fill_(0)
            self.built.launch(_raw_stream(eff_s))

    def run(self, max_steps: int, *, stream: cuda.Stream | int | None = None) -> int:
        """Launch predicated ``WHILE`` loop, synchronize once, and return exact ``iters_executed``."""
        n = int(max_steps)
        if n <= 0:
            return 0
        eff_s = resolve_stream(stream=stream)
        self.launch(n, stream=eff_s)
        if eff_s is not None:
            eff_s.synchronize()
        else:
            cuda.synchronize()
        return int(self._state.cpu().numpy()[1])


class PingPongWhileRunner:
    """Zero-copy unrolled ping-pong ``WHILE`` + inline ``IF`` runner (zero ``CU_GRAPH_NODE_TYPE_MEMCPY``).

    Alternates ``even_graph`` (e.g. ``h0 -> h1``) and ``odd_graph`` (e.g. ``h1 -> h0``) ``unroll_k``
    times per ``WHILE`` iteration (``unroll_k >= 2``, even) using flat inline ``IF`` gates inside the
    ``WHILE`` body. Supports arbitrary odd or even step counts and immediate early exit on any sub-step
    with zero overshoot, zero legacy ``MEMCPY`` nodes, and amortized conditional dispatch overhead.
    """

    def __init__(
        self,
        even_graph: cuda.CUDAGraph,
        odd_graph: cuda.CUDAGraph,
        *,
        continue_flag: Tensor,
        unroll_k: int = 2,
        step_idx: Tensor | None = None,
        init_flag: bool = True,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        k = int(unroll_k)
        if k < 2 or (k % 2) != 0:
            raise ValueError(
                f"build_pingpong_while_graph: unroll_k must be an even integer >= 2 (to restore "
                f"ping-pong buffer parity on the WHILE back-edge), got {unroll_k!r}"
            )
        advs: list[str] = []
        advs.extend(
            _validate_while_child_graph(
                even_graph,
                green_ctx=green_ctx,
                expected_body_us=expected_body_us,
                unroll_k=k,
                allow_nested_conditional=allow_nested_conditional,
                context="PingPongWhileRunner(even_graph)",
            )
        )
        advs.extend(
            _validate_while_child_graph(
                odd_graph,
                green_ctx=green_ctx,
                expected_body_us=None,  # latency advisory already checked once above
                unroll_k=k,
                allow_nested_conditional=allow_nested_conditional,
                context="PingPongWhileRunner(odd_graph)",
            )
        )
        self.advisories: tuple[str, ...] = tuple(advs)
        self.unroll_k: int = k
        self.continue_flag = continue_flag
        self.step_idx = step_idx
        self.init_flag = bool(init_flag)
        self._state = _resolve_zeros((2,), dtype=_int32, device="cuda")  # [steps_left, iters_executed]

        ks = _resolve_cond_kernels()
        k_init = ks["sleek_while_flag_init"]
        k_dual = ks["sleek_while_step_counter_dual"]
        k_step = ks["sleek_while_step_counter"]

        flag_ptr = continue_flag.data_ptr()
        state_ptr = self._state.data_ptr()
        step_idx_ptr = step_idx.data_ptr() if step_idx is not None else 0

        gb = cuda.GraphBuilder()
        keep: list[Any] = [k_dual, k_step, self._state, continue_flag]
        if step_idx is not None:
            keep.append(step_idx)

        if self.init_flag:
            n_while, h_while, bodies = gb.add_conditional_node(
                "while", num_bodies=1, default_value=0, assign_default=False
            )
            n_init, _ = gb.add_kernel_node(
                k_init.func,
                (1, 1, 1),
                (1, 1, 1),
                [("u64", h_while), ("u64", flag_ptr), ("u64", state_ptr)],
            )
            gb.add_edge(n_init, n_while)
            keep.append(k_init)
        else:
            _, h_while, bodies = gb.add_conditional_node(
                "while", num_bodies=1, default_value=1, assign_default=True
            )

        body = bodies[0]
        # Pre-allocate flat inline IF nodes (default=0, assign_default=True) so an early exit at any
        # sub-step leaves all subsequent IF handles at 0 and exits WHILE cleanly with depth 1 nesting.
        if_nodes = []
        for _ in range(1, k):
            n_if, h_if, if_bodies = body.add_conditional_node(
                "if", num_bodies=1, default_value=0, assign_default=True
            )
            if_nodes.append((n_if, h_if, if_bodies[0]))

        # Sub-step 0 (even): runs unconditionally when WHILE enters, gates both h_while and IF_1.
        n_c0 = body.add_child_graph_node(_raw_graph(even_graph))
        n_g0, _ = body.add_kernel_node(
            k_dual.func,
            (1, 1, 1),
            (1, 1, 1),
            [
                ("u64", h_while),
                ("u64", if_nodes[0][1]),
                ("u64", flag_ptr),
                ("u64", state_ptr),
                ("u64", step_idx_ptr),
            ],
            deps=[n_c0],
        )
        body.add_edge(n_g0, if_nodes[0][0])

        # Sub-steps 1 .. k-1: each runs inside its flat inline IF body, alternating odd/even graphs.
        for idx, (n_if, _h_if, if_body) in enumerate(if_nodes):
            sub_step = idx + 1
            sub_graph = even_graph if (sub_step % 2 == 0) else odd_graph
            n_sub = if_body.add_child_graph_node(_raw_graph(sub_graph))
            if sub_step < k - 1:
                next_n_if, next_h_if, _ = if_nodes[idx + 1]
                if_body.add_kernel_node(
                    k_dual.func,
                    (1, 1, 1),
                    (1, 1, 1),
                    [
                        ("u64", h_while),
                        ("u64", next_h_if),
                        ("u64", flag_ptr),
                        ("u64", state_ptr),
                        ("u64", step_idx_ptr),
                    ],
                    deps=[n_sub],
                )
                body.add_edge(n_if, next_n_if)
            else:
                if_body.add_kernel_node(
                    k_step.func,
                    (1, 1, 1),
                    (1, 1, 1),
                    [
                        ("u64", h_while),
                        ("u64", flag_ptr),
                        ("u64", state_ptr),
                        ("u64", step_idx_ptr),
                    ],
                    deps=[n_sub],
                )

        gb.keep_objects(*keep)
        self.built: cuda.BuiltGraph = gb.instantiate()
        self.built.upload(_raw_stream(stream))

    def launch(self, max_steps: int, *, stream: cuda.Stream | int | None = None) -> None:
        """Queue up to ``max_steps`` zero-copy ping-pong iterations in ONE launch (asynchronous)."""
        n = int(max_steps)
        if n <= 0:
            return
        init = np.array([n, 0], dtype=np.int32)
        eff_s = resolve_stream(stream=stream)
        with cuda.stream(eff_s):
            self._state.copy_(from_numpy(init))
            if self.step_idx is not None:
                self.step_idx.fill_(0)
            self.built.launch(_raw_stream(eff_s))

    def run(self, max_steps: int, *, stream: cuda.Stream | int | None = None) -> int:
        """Launch ping-pong ``WHILE`` loop, synchronize once, and return exact ``iters_executed``."""
        n = int(max_steps)
        if n <= 0:
            return 0
        eff_s = resolve_stream(stream=stream)
        self.launch(n, stream=eff_s)
        if eff_s is not None:
            eff_s.synchronize()
        else:
            cuda.synchronize()
        return int(self._state.cpu().numpy()[1])


class BudgetedWhileRunner:
    """Single-launch CUDA 12.4+/13.5 ``WHILE`` loop with a GPU-side variable-stride progress budget.

    Wraps any captured ``step_graph`` that writes its per-round progress increment into ``delta``
    (1-element ``int32`` device tensor). Allowlisted driver-JIT PTX ``sleek_while_budget_step`` accumulates
    ``*progress += max(0, *delta)``, tracks total rounds and accumulated delta on GPU, and halts
    immediately once ``*progress >= *budget``, ``rounds_left == 0``, or ``stop_flag != 0`` —
    zero host syncs across variable-stride rounds.
    """

    def __init__(
        self,
        step_graph: cuda.CUDAGraph,
        *,
        delta: Tensor,
        progress: Tensor,
        budget: Tensor | None = None,
        green_ctx: Any = None,
        expected_body_us: float | None = None,
        allow_nested_conditional: bool = False,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        self.advisories: tuple[str, ...] = tuple(
            _validate_while_child_graph(
                step_graph,
                green_ctx=green_ctx,
                expected_body_us=expected_body_us,
                allow_nested_conditional=allow_nested_conditional,
                context="BudgetedWhileRunner",
            )
        )
        ks = _resolve_cond_kernels()
        k_init = ks["sleek_while_budget_init"]
        k_step = ks["sleek_while_budget_step"]
        self.delta = delta
        self.progress = progress
        self._budget = budget if budget is not None else _resolve_zeros((1,), dtype=_int32, device="cuda")
        self._state = _resolve_zeros((4,), dtype=_int32, device="cuda")  # [rounds_left, rounds_exec, total_delta, stop_flag]

        gb = cuda.GraphBuilder()
        n_while, h_while, bodies = gb.add_conditional_node(
            "while", num_bodies=1, default_value=0, assign_default=False
        )
        n_init, _ = gb.add_kernel_node(
            k_init.func,
            (1, 1, 1),
            (1, 1, 1),
            [
                ("u64", h_while),
                ("u64", self._budget.data_ptr()),
                ("u64", progress.data_ptr()),
                ("u64", self._state.data_ptr()),
            ],
        )
        gb.add_edge(n_init, n_while)

        n_step = bodies[0].add_child_graph_node(_raw_graph(step_graph))
        bodies[0].add_kernel_node(
            k_step.func,
            (1, 1, 1),
            (1, 1, 1),
            [
                ("u64", h_while),
                ("u64", delta.data_ptr()),
                ("u64", self._budget.data_ptr()),
                ("u64", progress.data_ptr()),
                ("u64", self._state.data_ptr()),
            ],
            deps=[n_step],
        )
        gb.keep_objects(k_init, k_step, self._state, self._budget, delta, progress)
        self.built: cuda.BuiltGraph = gb.instantiate()
        self.built.upload(_raw_stream(stream))

    @property
    def state(self) -> Tensor:
        """Device ``int32[4]`` state tensor: ``[rounds_left, rounds_executed, total_delta, stop_flag]``."""
        return self._state

    @property
    def budget(self) -> Tensor:
        """Device ``int32[1]`` budget ceiling tensor."""
        return self._budget

    def launch(
        self,
        target_budget: int,
        *,
        max_rounds: int | None = None,
        stream: cuda.Stream | int | None = None,
    ) -> None:
        """Queue variable-stride budgeted ``WHILE`` execution in ONE launch (asynchronous; no host sync)."""
        b_val = int(target_budget)
        r_val = int(max_rounds) if max_rounds is not None else max(1, b_val)
        if b_val <= 0 or r_val <= 0:
            return
        init = np.array([r_val, 0, 0, 0], dtype=np.int32)
        eff_s = resolve_stream(stream=stream)
        with cuda.stream(eff_s):
            self._budget.fill_(b_val)
            self._state.copy_(from_numpy(init))
            self.built.launch(_raw_stream(eff_s))

    def run(
        self,
        target_budget: int,
        *,
        max_rounds: int | None = None,
        stream: cuda.Stream | int | None = None,
    ) -> dict[str, int | bool]:
        """Launch budgeted ``WHILE`` loop, synchronize once, and return ``{rounds, total_delta, progress, stopped}``."""
        b_val = int(target_budget)
        r_val = int(max_rounds) if max_rounds is not None else max(1, b_val)
        if b_val <= 0 or r_val <= 0:
            cur_prog = int(self.progress.cpu().numpy()[0])
            return {"rounds": 0, "total_delta": 0, "progress": cur_prog, "stopped": False}
        eff_s = resolve_stream(stream=stream)
        self.launch(b_val, max_rounds=r_val, stream=eff_s)
        if eff_s is not None:
            eff_s.synchronize()
        else:
            cuda.synchronize()
        st = self._state.cpu().numpy()
        cur_prog = int(self.progress.cpu().numpy()[0])
        return {
            "rounds": int(st[1]),
            "total_delta": int(st[2]),
            "progress": cur_prog,
            "stopped": bool(st[3]),
        }


def build_while_graph(
    body_graph: cuda.CUDAGraph,
    *,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | None = None,
) -> WhileGraphRunner:
    """Wrap any captured ``CUDAGraph`` in a single-launch CUDA ``WHILE`` countdown runner (zero ``nvcc``)."""
    return WhileGraphRunner(
        body_graph,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )


def build_decode_while_graph(
    decode_graph: cuda.CUDAGraph,
    *,
    cur_tok: Tensor,
    eos_ids: Sequence[int] = (),
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | None = None,
) -> DecodeWhileRunner:
    """Wrap a captured decode ``CUDAGraph`` in a single-launch CUDA ``WHILE`` EOS-stopping runner."""
    return DecodeWhileRunner(
        decode_graph,
        cur_tok=cur_tok,
        eos_ids=eos_ids,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )


def build_predicate_while_graph(
    body_graph: cuda.CUDAGraph,
    *,
    continue_flag: Tensor,
    step_idx: Tensor | None = None,
    init_flag: bool = True,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | None = None,
) -> PredicateWhileRunner:
    """Wrap a captured ``CUDAGraph`` in a generic GPU-predicate ``WHILE`` runner."""
    return PredicateWhileRunner(
        body_graph,
        continue_flag=continue_flag,
        step_idx=step_idx,
        init_flag=init_flag,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )


def build_pingpong_while_graph(
    even_graph: cuda.CUDAGraph,
    odd_graph: cuda.CUDAGraph,
    *,
    continue_flag: Tensor,
    unroll_k: int = 2,
    step_idx: Tensor | None = None,
    init_flag: bool = True,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | None = None,
) -> PingPongWhileRunner:
    """Build a zero-copy unrolled ping-pong ``WHILE`` + inline ``IF`` runner (zero ``MEMCPY`` nodes)."""
    return PingPongWhileRunner(
        even_graph,
        odd_graph,
        continue_flag=continue_flag,
        unroll_k=unroll_k,
        step_idx=step_idx,
        init_flag=init_flag,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )


def build_budgeted_while_graph(
    step_graph: cuda.CUDAGraph,
    *,
    delta: Tensor,
    progress: Tensor,
    budget: Tensor | None = None,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    allow_nested_conditional: bool = False,
    stream: cuda.Stream | None = None,
) -> BudgetedWhileRunner:
    """Wrap a captured ``CUDAGraph`` in a generic GPU variable-stride budgeted ``WHILE`` runner."""
    return BudgetedWhileRunner(
        step_graph,
        delta=delta,
        progress=progress,
        budget=budget,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        allow_nested_conditional=allow_nested_conditional,
        stream=stream,
    )

