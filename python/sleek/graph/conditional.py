# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX zero-``nvcc`` CUDA 12.4+/13.5 conditional graph helpers (``IF`` / ``SWITCH`` / ``WHILE``).

Uses the CUDA driver JIT's built-in ``.extern .func cudaGraphSetConditional`` binding directly inside
tiny clean-room PTX kernels loaded via ``NativeKernel`` (``cuModuleLoadData``), requiring zero ``nvcc``
or C++ toolchain at runtime and working out-of-the-box in wheel installs.
"""
from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import numpy as np

from .. import cuda
from .._dtype import int32 as _int32
from .._ptx_runtime import NativeKernel, resolve_stream
from .._tensor import Tensor, from_numpy, zeros


def _raw_stream(stream: cuda.Stream | int | Any | None):
    """Unwrap a ``sleek.cuda.Stream``, ``int``, foreign stream, or ``None`` into ``_native.Stream | None``."""
    eff = resolve_stream(stream=stream)
    return None if eff is None else eff._s


def _raw_graph(g: cuda.CUDAGraph | Any):
    """Unwrap a ``sleek.cuda.CUDAGraph`` into its underlying ``_native.Graph`` consistently."""
    return getattr(g, "_g", g)

PTX_CONDITIONAL_KERNELS = r"""
.version 8.4
.target sm_80
.address_size 64

.extern .func cudaGraphSetConditional
(
    .param .b64 cudaGraphSetConditional_param_0,
    .param .b32 cudaGraphSetConditional_param_1
)
;

// Set a CUDA graph conditional handle from a 1-element device int32 flag.
.visible .entry sleek_set_cond_i32(
    .param .u64 p_handle,
    .param .u64 p_flag_ptr
) {
    .reg .u32 %r<2>;
    .reg .u64 %rd<3>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_flag_ptr];
    ld.global.u32 %r0, [%rd1];
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %r0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Decrement *steps_left; continue WHILE loop iff remaining > 0.
.visible .entry sleek_while_countdown(
    .param .u64 p_handle,
    .param .u64 p_steps_left
) {
    .reg .pred %p<2>;
    .reg .s32 %r<4>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<3>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_steps_left];
    ld.global.s32 %r0, [%rd1];
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_CD;
    sub.s32 %r1, %r0, 1;
    st.global.s32 [%rd1], %r1;
    setp.gt.s32 %p1, %r1, 0;
    selp.u32 %u0, 1, 0, %p1;
    bra SET_CD;
STOP_CD:
    mov.u32 %u0, 0;
SET_CD:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Entry guard for WHILE decode loop:
// Sets handle = 1 iff state[0] (steps_left) > 0 AND (*cur_tok not in eos_ids[0..n_eos]),
// so even if prefill already produced an EOS token, the WHILE body executes 0 times.
.visible .entry sleek_while_decode_eos_init(
    .param .u64 p_handle,
    .param .u64 p_cur_tok,
    .param .u64 p_state,
    .param .u64 p_eos_ids,
    .param .s32 p_n_eos
) {
    .reg .pred %p<5>;
    .reg .s32 %r<8>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<8>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_cur_tok];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_eos_ids];
    ld.param.s32 %r4, [p_n_eos];

    ld.global.s32 %r0, [%rd2+0];
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_INIT;

    setp.le.s32 %p1, %r4, 0;
    @%p1 bra CONT_INIT;
    ld.global.s32 %r2, [%rd1];
    mov.s32 %r5, 0;
LOOP_INIT:
    setp.ge.s32 %p2, %r5, %r4;
    @%p2 bra CONT_INIT;
    mul.wide.s32 %rd4, %r5, 4;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.s32 %r6, [%rd5];
    setp.eq.s32 %p3, %r2, %r6;
    @%p3 bra STOP_INIT;
    add.s32 %r5, %r5, 1;
    bra LOOP_INIT;

CONT_INIT:
    mov.u32 %u0, 1;
    bra SET_INIT;
STOP_INIT:
    mov.u32 %u0, 0;
SET_INIT:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Autoregressive WHILE decode controller:
//   state[0] = steps_left (decremented each step)
//   state[1] = produced   (incremented each step)
// Continues iff steps_left > 0 AND (*cur_tok not in eos_ids[0..n_eos]).
.visible .entry sleek_while_decode_eos(
    .param .u64 p_handle,
    .param .u64 p_cur_tok,
    .param .u64 p_state,
    .param .u64 p_eos_ids,
    .param .s32 p_n_eos
) {
    .reg .pred %p<5>;
    .reg .s32 %r<10>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<8>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_cur_tok];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_eos_ids];
    ld.param.s32 %r4, [p_n_eos];

    // produced += 1
    ld.global.s32 %r1, [%rd2+4];
    add.s32 %r1, %r1, 1;
    st.global.s32 [%rd2+4], %r1;

    // steps_left -= 1
    ld.global.s32 %r0, [%rd2+0];
    sub.s32 %r0, %r0, 1;
    st.global.s32 [%rd2+0], %r0;
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_EOS;

    // Check cur_tok against eos_ids[0..n_eos]
    setp.le.s32 %p1, %r4, 0;
    @%p1 bra CONT_EOS;
    ld.global.s32 %r2, [%rd1];
    mov.s32 %r5, 0;
LOOP_EOS:
    setp.ge.s32 %p2, %r5, %r4;
    @%p2 bra CONT_EOS;
    mul.wide.s32 %rd4, %r5, 4;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.s32 %r6, [%rd5];
    setp.eq.s32 %p3, %r2, %r6;
    @%p3 bra STOP_EOS;
    add.s32 %r5, %r5, 1;
    bra LOOP_EOS;

CONT_EOS:
    mov.u32 %u0, 1;
    bra SET_EOS;
STOP_EOS:
    mov.u32 %u0, 0;
SET_EOS:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}
"""


@functools.cache
def _cond_kernels() -> tuple[NativeKernel, NativeKernel, NativeKernel, NativeKernel]:
    return (
        NativeKernel(PTX_CONDITIONAL_KERNELS, "sleek_set_cond_i32"),
        NativeKernel(PTX_CONDITIONAL_KERNELS, "sleek_while_countdown"),
        NativeKernel(PTX_CONDITIONAL_KERNELS, "sleek_while_decode_eos_init"),
        NativeKernel(PTX_CONDITIONAL_KERNELS, "sleek_while_decode_eos"),
    )


def conditional_while_available() -> bool:
    """True when the active CUDA driver supports conditional ``WHILE`` + child graph composition."""
    caps = cuda.graph_capabilities()
    return bool(caps.get("conditional_nodes") and caps.get("child_graph_nodes"))


def _validate_while_child_graph(body_graph: cuda.CUDAGraph) -> None:
    """Refuse legacy ``CU_GRAPH_NODE_TYPE_MEMCPY`` nodes inside a ``WHILE`` child graph.

    NVIDIA CUDA 13.5 driver ``620.85.02`` segfaults inside ``cuGraphInstantiateWithFlags`` when
    a child graph embedded in a ``CU_GRAPH_COND_TYPE_WHILE`` body contains legacy 1D/3D
    ``CU_GRAPH_NODE_TYPE_MEMCPY`` nodes (whereas CUDA 13.5 ``CU_GRAPH_NODE_TYPE_MEMCPY_BATCH``
    and ``CU_GRAPH_NODE_TYPE_MEMSET`` nodes instantiate and execute cleanly). Refuse loudly
    before instantiation instead of letting ``libcuda.so`` crash the process.
    """
    summary = body_graph.node_summary()
    n_memcpy = int(summary.get("memcpy", 0))
    if n_memcpy > 0:
        raise RuntimeError(
            f"WhileGraphRunner: child graph contains {n_memcpy} legacy CU_GRAPH_NODE_TYPE_MEMCPY "
            f"node(s), which triggers a driver segfault in cuGraphInstantiateWithFlags inside a "
            f"CUDA WHILE conditional body on CUDA 13.5 drivers. Replace in-graph dst.copy_(src) "
            f"with sleek.cuda.memcpy_batch([dst], [src], [nbytes]) (CU_GRAPH_NODE_TYPE_MEMCPY_BATCH) "
            f"or use graph.replay_n(count)."
        )


class WhileGraphRunner:
    """Single-launch CUDA 12.4+/13.5 ``WHILE`` loop wrapping any captured ``sleek.cuda.CUDAGraph``."""

    def __init__(self, body_graph: cuda.CUDAGraph, *, stream: cuda.Stream | int | None = None) -> None:
        _validate_while_child_graph(body_graph)
        _, k_countdown, _, _ = _cond_kernels()
        self._steps_left = zeros((1,), dtype=_int32, device="cuda")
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
    a 1-thread pure-PTX EOS/step-budget checker. Executes up to ``max_steps`` decode steps in ONE single
    ``cuGraphLaunch`` with zero host-device syncs during generation and zero wasted overshoot tokens past EOS.
    """

    def __init__(
        self,
        decode_graph: cuda.CUDAGraph,
        *,
        cur_tok: Tensor,
        eos_ids: Sequence[int] = (),
        stream: cuda.Stream | int | None = None,
    ) -> None:
        _validate_while_child_graph(decode_graph)
        _, _, k_decode_init, k_decode_eos = _cond_kernels()
        eos_sorted = sorted({int(x) for x in eos_ids})
        self.eos_ids: tuple[int, ...] = tuple(eos_sorted)
        self._state = zeros((2,), dtype=_int32, device="cuda")  # [steps_left, produced]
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


def build_while_graph(body_graph: cuda.CUDAGraph, *, stream: cuda.Stream | None = None) -> WhileGraphRunner:
    """Wrap any captured ``CUDAGraph`` in a single-launch CUDA ``WHILE`` countdown runner (zero ``nvcc``)."""
    return WhileGraphRunner(body_graph, stream=stream)


def build_decode_while_graph(
    decode_graph: cuda.CUDAGraph,
    *,
    cur_tok: Tensor,
    eos_ids: Sequence[int] = (),
    stream: cuda.Stream | None = None,
) -> DecodeWhileRunner:
    """Wrap a captured decode ``CUDAGraph`` in a single-launch CUDA ``WHILE`` EOS-stopping runner."""
    return DecodeWhileRunner(decode_graph, cur_tok=cur_tok, eos_ids=eos_ids, stream=stream)


__all__ = [
    "DecodeWhileRunner",
    "PTX_CONDITIONAL_KERNELS",
    "WhileGraphRunner",
    "build_decode_while_graph",
    "build_while_graph",
    "conditional_while_available",
]
