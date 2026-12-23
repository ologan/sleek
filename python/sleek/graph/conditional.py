# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX zero-``nvcc`` CUDA 12.4+/13.5 conditional graph helpers (``IF`` / ``SWITCH`` / ``WHILE``).

Uses the CUDA driver JIT's built-in ``.extern .func cudaGraphSetConditional`` binding directly inside
tiny clean-room PTX kernels loaded via ``NativeKernel`` (``cuModuleLoadData``), requiring zero ``nvcc``
or C++ toolchain at runtime and working out-of-the-box in wheel installs.
"""
from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .. import cuda
from .._dtype import int32 as _int32
from .._tensor import Tensor, from_numpy, zeros
from ..ptx import NativeKernel, resolve_stream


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

// Set a CUDA graph conditional handle to 1 iff (*p_flag_a != 0) && (*p_flag_b != 0), else 0.
.visible .entry sleek_set_cond_and_i32(
    .param .u64 p_handle,
    .param .u64 p_flag_a,
    .param .u64 p_flag_b
) {
    .reg .pred %p<3>;
    .reg .u32 %r<3>;
    .reg .u64 %rd<4>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_flag_a];
    ld.param.u64 %rd2, [p_flag_b];
    ld.global.u32 %r0, [%rd1];
    ld.global.u32 %r1, [%rd2];
    setp.ne.u32 %p0, %r0, 0;
    setp.ne.u32 %p1, %r1, 0;
    and.pred %p2, %p0, %p1;
    selp.u32 %r2, 1, 0, %p2;
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %r2;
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

// Entry guard for predicate WHILE loop (supports 0-iteration early exit):
// Sets handle = 1 iff state[0] (steps_left) > 0 AND (p_continue_flag == 0 || *continue_flag != 0).
.visible .entry sleek_while_flag_init(
    .param .u64 p_handle,
    .param .u64 p_continue_flag,
    .param .u64 p_state
) {
    .reg .pred %p<4>;
    .reg .s32 %r<3>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<4>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_continue_flag];
    ld.param.u64 %rd2, [p_state];

    ld.global.s32 %r0, [%rd2+0];
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_FI;

    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra CONT_FI;
    ld.global.s32 %r1, [%rd1];
    setp.eq.s32 %p2, %r1, 0;
    @%p2 bra STOP_FI;

CONT_FI:
    mov.u32 %u0, 1;
    bra SET_FI;
STOP_FI:
    mov.u32 %u0, 0;
SET_FI:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Predicate WHILE step controller:
//   state[0] = steps_left     (decremented each step)
//   state[1] = iters_executed (incremented each step)
// Continues iff steps_left > 0 AND (p_continue_flag == 0 || *continue_flag != 0).
.visible .entry sleek_while_flag_step(
    .param .u64 p_handle,
    .param .u64 p_continue_flag,
    .param .u64 p_state
) {
    .reg .pred %p<4>;
    .reg .s32 %r<4>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<4>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_continue_flag];
    ld.param.u64 %rd2, [p_state];

    // iters_executed += 1
    ld.global.s32 %r1, [%rd2+4];
    add.s32 %r1, %r1, 1;
    st.global.s32 [%rd2+4], %r1;

    // steps_left -= 1
    ld.global.s32 %r0, [%rd2+0];
    sub.s32 %r0, %r0, 1;
    st.global.s32 [%rd2+0], %r0;
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_FS;

    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra CONT_FS;
    ld.global.s32 %r2, [%rd1];
    setp.eq.s32 %p2, %r2, 0;
    @%p2 bra STOP_FS;

CONT_FS:
    mov.u32 %u0, 1;
    bra SET_FS;
STOP_FS:
    mov.u32 %u0, 0;
SET_FS:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Predicate WHILE step controller maintaining a GPU-resident step index:
//   state[0] = steps_left     (decremented each step)
//   state[1] = iters_executed (incremented each step)
//   *step_idx = iters_executed (when p_step_idx != 0; step t observes step_idx == t)
// Continues iff steps_left > 0 AND (p_continue_flag == 0 || *continue_flag != 0).
.visible .entry sleek_while_step_counter(
    .param .u64 p_handle,
    .param .u64 p_continue_flag,
    .param .u64 p_state,
    .param .u64 p_step_idx
) {
    .reg .pred %p<5>;
    .reg .s32 %r<4>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<5>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_continue_flag];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_step_idx];

    // iters_executed += 1; mirror to *step_idx when provided
    ld.global.s32 %r1, [%rd2+4];
    add.s32 %r1, %r1, 1;
    st.global.s32 [%rd2+4], %r1;
    setp.eq.u64 %p3, %rd3, 0;
    @%p3 bra SKIP_IDX_SC;
    st.global.s32 [%rd3], %r1;
SKIP_IDX_SC:

    // steps_left -= 1
    ld.global.s32 %r0, [%rd2+0];
    sub.s32 %r0, %r0, 1;
    st.global.s32 [%rd2+0], %r0;
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_SC;

    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra CONT_SC;
    ld.global.s32 %r2, [%rd1];
    setp.eq.s32 %p2, %r2, 0;
    @%p2 bra STOP_SC;

CONT_SC:
    mov.u32 %u0, 1;
    bra SET_SC;
STOP_SC:
    mov.u32 %u0, 0;
SET_SC:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Dual-handle step controller for unrolled ping-pong WHILE + inline IF bodies:
// Sets BOTH p_handle_while and p_handle_next to the same continuation bit so an early stop
// after an intermediate sub-step skips remaining inline IF sub-steps AND exits WHILE.
.visible .entry sleek_while_step_counter_dual(
    .param .u64 p_handle_while,
    .param .u64 p_handle_next,
    .param .u64 p_continue_flag,
    .param .u64 p_state,
    .param .u64 p_step_idx
) {
    .reg .pred %p<5>;
    .reg .s32 %r<4>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<6>;

    ld.param.u64 %rd0, [p_handle_while];
    ld.param.u64 %rd4, [p_handle_next];
    ld.param.u64 %rd1, [p_continue_flag];
    ld.param.u64 %rd2, [p_state];
    ld.param.u64 %rd3, [p_step_idx];

    ld.global.s32 %r1, [%rd2+4];
    add.s32 %r1, %r1, 1;
    st.global.s32 [%rd2+4], %r1;
    setp.eq.u64 %p3, %rd3, 0;
    @%p3 bra SKIP_IDX_SCD;
    st.global.s32 [%rd3], %r1;
SKIP_IDX_SCD:

    ld.global.s32 %r0, [%rd2+0];
    sub.s32 %r0, %r0, 1;
    st.global.s32 [%rd2+0], %r0;
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_SCD;

    setp.eq.u64 %p1, %rd1, 0;
    @%p1 bra CONT_SCD;
    ld.global.s32 %r2, [%rd1];
    setp.eq.s32 %p2, %r2, 0;
    @%p2 bra STOP_SCD;

CONT_SCD:
    mov.u32 %u0, 1;
    bra SET_SCD;
STOP_SCD:
    mov.u32 %u0, 0;
SET_SCD:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd4;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Entry guard for generic variable-stride budgeted WHILE loop (supports 0-iteration early exit):
//   state[0] = rounds_left
//   state[3] = stop_flag (0 = active, != 0 = stop)
// Sets handle = 1 iff rounds_left > 0 AND *progress < *budget AND stop_flag == 0.
.visible .entry sleek_while_budget_init(
    .param .u64 p_handle,
    .param .u64 p_budget,
    .param .u64 p_progress,
    .param .u64 p_state
) {
    .reg .pred %p<4>;
    .reg .s32 %r<5>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<5>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_budget];
    ld.param.u64 %rd2, [p_progress];
    ld.param.u64 %rd3, [p_state];

    ld.global.s32 %r0, [%rd3+0];
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_BI;

    ld.global.s32 %r1, [%rd3+12];
    setp.ne.s32 %p1, %r1, 0;
    @%p1 bra STOP_BI;

    ld.global.s32 %r2, [%rd2];
    ld.global.s32 %r3, [%rd1];
    setp.ge.s32 %p2, %r2, %r3;
    @%p2 bra STOP_BI;

    mov.u32 %u0, 1;
    bra SET_BI;
STOP_BI:
    mov.u32 %u0, 0;
SET_BI:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Generic GPU-side variable-stride progress accumulator & budget WHILE controller:
//   *progress += max(0, *delta)
//   state[0] = rounds_left     (decremented by 1 each round)
//   state[1] = rounds_executed (incremented by 1 each round)
//   state[2] = total_delta     (accumulates max(0, *delta) across rounds)
//   state[3] = stop_flag       (0 = active, != 0 = stop early)
// Continues iff rounds_left > 0 AND *progress < *budget AND stop_flag == 0.
.visible .entry sleek_while_budget_step(
    .param .u64 p_handle,
    .param .u64 p_delta,
    .param .u64 p_budget,
    .param .u64 p_progress,
    .param .u64 p_state
) {
    .reg .pred %p<4>;
    .reg .s32 %r<8>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<6>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_delta];
    ld.param.u64 %rd2, [p_budget];
    ld.param.u64 %rd3, [p_progress];
    ld.param.u64 %rd4, [p_state];

    ld.global.s32 %r0, [%rd1];
    max.s32 %r0, %r0, 0;

    // *progress += delta
    ld.global.s32 %r1, [%rd3];
    add.s32 %r1, %r1, %r0;
    st.global.s32 [%rd3], %r1;

    // state[1] = rounds_executed + 1
    ld.global.s32 %r2, [%rd4+4];
    add.s32 %r2, %r2, 1;
    st.global.s32 [%rd4+4], %r2;

    // state[2] = total_delta + delta
    ld.global.s32 %r3, [%rd4+8];
    add.s32 %r3, %r3, %r0;
    st.global.s32 [%rd4+8], %r3;

    // state[0] = rounds_left - 1
    ld.global.s32 %r4, [%rd4+0];
    sub.s32 %r4, %r4, 1;
    st.global.s32 [%rd4+0], %r4;
    setp.le.s32 %p0, %r4, 0;
    @%p0 bra STOP_BS;

    // Check stop_flag (state[3])
    ld.global.s32 %r5, [%rd4+12];
    setp.ne.s32 %p1, %r5, 0;
    @%p1 bra STOP_BS;

    // Check *progress < *budget
    ld.global.s32 %r6, [%rd2];
    setp.ge.s32 %p2, %r1, %r6;
    @%p2 bra STOP_BS;

    mov.u32 %u0, 1;
    bra SET_BS;
STOP_BS:
    mov.u32 %u0, 0;
SET_BS:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Entry controller for flat gated WHILE stage:
//   Reads max_n = *p_max_iters, resets state[0] = max_n, state[1] = 0 (iters_executed),
//   resets *p_step_idx = 0 (when p_step_idx != 0),
//   evaluates ok = (max_n > 0) && (p_gate_a == 0 || *p_gate_a != 0) && (p_gate_b == 0 || *p_gate_b != 0),
//   freshly arms *p_continue_flag = 1 (when p_continue_flag != 0),
//   and calls cudaGraphSetConditional(p_handle, ok ? 1 : 0).
.visible .entry sleek_cond_while_init(
    .param .u64 p_handle,
    .param .u64 p_gate_a,
    .param .u64 p_gate_b,
    .param .u64 p_state,
    .param .u64 p_max_iters,
    .param .u64 p_continue_flag,
    .param .u64 p_step_idx
) {
    .reg .pred %p<6>;
    .reg .s32 %r<5>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<8>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_gate_a];
    ld.param.u64 %rd2, [p_gate_b];
    ld.param.u64 %rd3, [p_state];
    ld.param.u64 %rd4, [p_max_iters];
    ld.param.u64 %rd5, [p_continue_flag];
    ld.param.u64 %rd6, [p_step_idx];

    // Load max_n and reset state = [max_n, 0]
    ld.global.s32 %r0, [%rd4];
    mov.s32 %r1, 0;
    st.global.s32 [%rd3+0], %r0;
    st.global.s32 [%rd3+4], %r1;

    // Reset *step_idx = 0 when provided
    setp.eq.u64 %p0, %rd6, 0;
    @%p0 bra SKIP_IDX_GWI;
    st.global.s32 [%rd6], %r1;
SKIP_IDX_GWI:

    // Evaluate entry gate: ok = (max_n > 0) && (gate_a == 0 || *gate_a != 0) && (gate_b == 0 || *gate_b != 0)
    mov.u32 %u0, 0;
    setp.le.s32 %p1, %r0, 0;
    @%p1 bra ARM_GWI;

    setp.eq.u64 %p2, %rd1, 0;
    @%p2 bra CHECK_B_GWI;
    ld.global.s32 %r2, [%rd1];
    setp.eq.s32 %p3, %r2, 0;
    @%p3 bra ARM_GWI;

CHECK_B_GWI:
    setp.eq.u64 %p4, %rd2, 0;
    @%p4 bra OK_GWI;
    ld.global.s32 %r3, [%rd2];
    setp.eq.s32 %p5, %r3, 0;
    @%p5 bra ARM_GWI;

OK_GWI:
    mov.u32 %u0, 1;

ARM_GWI:
    // Freshly arm *continue_flag = 1 when provided
    setp.eq.u64 %p0, %rd5, 0;
    @%p0 bra SET_GWI;
    mov.s32 %r4, 1;
    st.global.s32 [%rd5], %r4;

SET_GWI:
    {
        .param .b64 param0;
        .param .b32 param1;
        st.param.b64 [param0+0], %rd0;
        st.param.b32 [param1+0], %u0;
        call.uni cudaGraphSetConditional, (param0, param1);
    }
    ret;
}

// Step controller for flat gated WHILE stage:
//   state[1] = iters_executed + 1 (mirrored to *p_step_idx when p_step_idx != 0)
//   state[0] = steps_left - 1
// Continues iff steps_left > 0 AND (p_continue_flag == 0 || *p_continue_flag != 0).
.visible .entry sleek_cond_while_step(
    .param .u64 p_handle,
    .param .u64 p_state,
    .param .u64 p_continue_flag,
    .param .u64 p_step_idx
) {
    .reg .pred %p<5>;
    .reg .s32 %r<4>;
    .reg .u32 %u<2>;
    .reg .u64 %rd<5>;

    ld.param.u64 %rd0, [p_handle];
    ld.param.u64 %rd1, [p_state];
    ld.param.u64 %rd2, [p_continue_flag];
    ld.param.u64 %rd3, [p_step_idx];

    // iters_executed += 1; mirror to *step_idx when provided
    ld.global.s32 %r1, [%rd1+4];
    add.s32 %r1, %r1, 1;
    st.global.s32 [%rd1+4], %r1;
    setp.eq.u64 %p3, %rd3, 0;
    @%p3 bra SKIP_IDX_GWS;
    st.global.s32 [%rd3], %r1;
SKIP_IDX_GWS:

    // steps_left -= 1
    ld.global.s32 %r0, [%rd1+0];
    sub.s32 %r0, %r0, 1;
    st.global.s32 [%rd1+0], %r0;
    setp.le.s32 %p0, %r0, 0;
    @%p0 bra STOP_GWS;

    setp.eq.u64 %p1, %rd2, 0;
    @%p1 bra CONT_GWS;
    ld.global.s32 %r2, [%rd2];
    setp.eq.s32 %p2, %r2, 0;
    @%p2 bra STOP_GWS;

CONT_GWS:
    mov.u32 %u0, 1;
    bra SET_GWS;
STOP_GWS:
    mov.u32 %u0, 0;
SET_GWS:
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
def _cond_kernels() -> dict[str, NativeKernel]:
    return {
        name: NativeKernel(PTX_CONDITIONAL_KERNELS, name)
        for name in (
            "sleek_set_cond_i32",
            "sleek_set_cond_and_i32",
            "sleek_while_countdown",
            "sleek_while_decode_eos_init",
            "sleek_while_decode_eos",
            "sleek_while_flag_init",
            "sleek_while_flag_step",
            "sleek_while_step_counter",
            "sleek_while_step_counter_dual",
            "sleek_while_budget_init",
            "sleek_while_budget_step",
            "sleek_cond_while_init",
            "sleek_cond_while_step",
        )
    }


CONDITIONAL_OVERHEAD_THRESHOLD_US: float = 50.0


def advise_conditional_body_latency(
    expected_body_us: float | None,
    *,
    unroll_k: int = 1,
    context: str = "WHILE",
    warn: bool = True,
) -> str | None:
    """Emit an advisory when a conditional loop body is expected to run below ~50 us per iteration.

    CUDA 12.4–13.5 conditional node dispatch incurs ~30–50 us of hardware/firmware overhead per
    iteration. When ``expected_body_us * unroll_k < 50.0``, advises unrolling the loop body
    (``unroll_k >= 2``, e.g. via ``build_pingpong_while_graph(..., unroll_k=...)``) or moving the
    loop inside a device-resident kernel.
    """
    if expected_body_us is None:
        return None
    body_us = float(expected_body_us)
    if not math.isfinite(body_us) or body_us < 0.0:
        raise ValueError(f"{context}: expected_body_us must be finite and >= 0, got {expected_body_us!r}")
    k = max(1, int(unroll_k))
    eff_us = body_us * float(k)
    if eff_us >= CONDITIONAL_OVERHEAD_THRESHOLD_US:
        return None
    rec_k = max(2, int(math.ceil(CONDITIONAL_OVERHEAD_THRESHOLD_US / max(body_us, 1.0))))
    if rec_k % 2 == 1:
        rec_k += 1
    msg = (
        f"{context}: expected conditional body latency ({body_us:.1f} us x unroll_k={k} = {eff_us:.1f} us) "
        f"is below the ~{CONDITIONAL_OVERHEAD_THRESHOLD_US:.0f} us CUDA conditional dispatch overhead; "
        f"consider unroll_k >= 2 (recommended unroll_k={rec_k}, e.g. build_pingpong_while_graph) "
        f"or a device-resident loop kernel."
    )
    if warn:
        warnings.warn(msg, RuntimeWarning, stacklevel=3)
    return msg


def validate_conditional_graph_spec(
    *,
    body_graph: cuda.CUDAGraph | Any | None = None,
    body_summary: dict[str, int] | None = None,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    unroll_k: int = 1,
    allow_nested_conditional: bool = False,
    context: str = "GraphBuilder",
    warn: bool = True,
) -> list[str]:
    """Static CUDA 12.4–13.5 validation for conditional graph nodes & child graphs.

    Enforces three driver/hardware guardrails:
      1. Rejects attaching a Runtime ``GreenContext`` handle directly to a ``CONDITIONAL`` node
         (``cudaErrorInvalidValue`` on CUDA 12.4–13.5 — bind child kernel nodes to the GreenContext
         stream instead).
      2. Refuses legacy ``CU_GRAPH_NODE_TYPE_MEMCPY`` nodes inside a ``WHILE`` child graph
         (CUDA 13.5 driver ``620.85.02`` segfault in ``cuGraphInstantiateWithFlags``) and rejects
         (or warns when ``allow_nested_conditional=True``) nested ``CU_GRAPH_NODE_TYPE_CONDITIONAL``
         nodes inside ``cudaGraphAddChildGraphNode``.
      3. Emits a clear advisory when conditional loop body latency is expected ``< 50 us``,
         recommending ``unroll_k >= 2``.

    Returns a list of emitted advisory/warning strings (empty when clean).
    """
    advisories: list[str] = []
    if green_ctx is not None:
        raise ValueError(
            f"{context}: cannot attach a Runtime GreenContext handle directly to a CUDA CONDITIONAL "
            f"node (triggers cudaErrorInvalidValue on CUDA 12.4–13.5). Capture or bind child kernel "
            f"nodes on the GreenContext stream instead."
        )
    summary = body_summary
    if summary is None and body_graph is not None and hasattr(body_graph, "node_summary"):
        summary = body_graph.node_summary()
    if summary is not None:
        n_memcpy = int(summary.get("memcpy", 0))
        if n_memcpy > 0:
            raise RuntimeError(
                f"{context}: child graph contains {n_memcpy} legacy CU_GRAPH_NODE_TYPE_MEMCPY "
                f"node(s), which triggers a driver segfault in cuGraphInstantiateWithFlags inside a "
                f"CUDA WHILE conditional body on CUDA 13.5 drivers. Replace in-graph dst.copy_(src) "
                f"with sleek.cuda.memcpy_batch([dst], [src], [nbytes]) (CU_GRAPH_NODE_TYPE_MEMCPY_BATCH), "
                f"use zero-copy ping-pong double buffering (build_pingpong_while_graph), "
                f"or use graph.replay_n(count)."
            )
        n_cond = int(summary.get("conditional", 0))
        if n_cond > 0:
            nested_msg = (
                f"{context}: child graph passed to cudaGraphAddChildGraphNode contains {n_cond} "
                f"nested CU_GRAPH_NODE_TYPE_CONDITIONAL node(s); CUDA 12.4–13.5 restricts nested "
                f"conditional child graphs. Flatten conditional sub-steps directly into the parent "
                f"GraphBuilder conditional body (e.g. build_pingpong_while_graph)."
            )
            if not allow_nested_conditional:
                raise RuntimeError(nested_msg)
            advisories.append(nested_msg)
            if warn:
                warnings.warn(nested_msg, RuntimeWarning, stacklevel=2)
    adv = advise_conditional_body_latency(
        expected_body_us, unroll_k=unroll_k, context=context, warn=warn
    )
    if adv is not None:
        advisories.append(adv)
    return advisories


def conditional_while_available() -> bool:
    """True when the active CUDA driver supports conditional ``WHILE`` + child graph composition."""
    caps = cuda.graph_capabilities()
    return bool(caps.get("conditional_nodes") and caps.get("child_graph_nodes"))


def _validate_while_child_graph(
    body_graph: cuda.CUDAGraph,
    *,
    green_ctx: Any = None,
    expected_body_us: float | None = None,
    unroll_k: int = 1,
    allow_nested_conditional: bool = False,
    context: str = "WhileGraphRunner",
) -> list[str]:
    """Validate a child graph + options before embedding inside a CUDA ``WHILE`` conditional body."""
    return validate_conditional_graph_spec(
        body_graph=body_graph,
        green_ctx=green_ctx,
        expected_body_us=expected_body_us,
        unroll_k=unroll_k,
        allow_nested_conditional=allow_nested_conditional,
        context=context,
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
        k_countdown = _cond_kernels()["sleek_while_countdown"]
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
        ks = _cond_kernels()
        k_decode_init = ks["sleek_while_decode_eos_init"]
        k_decode_eos = ks["sleek_while_decode_eos"]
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
        ks = _cond_kernels()
        k_init = ks["sleek_while_flag_init"]
        k_step = ks["sleek_while_step_counter"] if step_idx is not None else ks["sleek_while_flag_step"]
        self.continue_flag = continue_flag
        self.step_idx = step_idx
        self.init_flag = bool(init_flag)
        self._state = zeros((2,), dtype=_int32, device="cuda")  # [steps_left, iters_executed]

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
        self._state = zeros((2,), dtype=_int32, device="cuda")  # [steps_left, iters_executed]

        ks = _cond_kernels()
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
    (1-element ``int32`` device tensor). Pure-PTX ``sleek_while_budget_step`` accumulates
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
        ks = _cond_kernels()
        k_init = ks["sleek_while_budget_init"]
        k_step = ks["sleek_while_budget_step"]
        self.delta = delta
        self.progress = progress
        self._budget = budget if budget is not None else zeros((1,), dtype=_int32, device="cuda")
        self._state = zeros((4,), dtype=_int32, device="cuda")  # [rounds_left, rounds_exec, total_delta, stop_flag]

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


# ---------------------------------------------------------------------------
# Flat Sibling Conditional IF & Staged Pipeline Runners (CUDA 12.4+/13.5)
# ---------------------------------------------------------------------------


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

    Builds ONE flat parent graph with a 1-thread pure-PTX controller node (``sleek_set_cond_i32``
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

        ks = _cond_kernels()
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
        ks = _cond_kernels() if plan.num_conditional_stages > 0 else {}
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
                    state_buf = zeros((2,), dtype=_int32, device="cuda")
                    if isinstance(st.max_iters, int):
                        max_iters_buf = zeros((1,), dtype=_int32, device="cuda")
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


__all__ = [
    "BudgetedWhileRunner",
    "CONDITIONAL_OVERHEAD_THRESHOLD_US",
    "DecodeWhileRunner",
    "IfGraphRunner",
    "PTX_CONDITIONAL_KERNELS",
    "PingPongWhileRunner",
    "PredicateWhileRunner",
    "StageSpec",
    "StagedConditionalGraphRunner",
    "StagedConditionalPlan",
    "StagedIfGraphRunner",
    "StagedIfPlan",
    "WhileGraphRunner",
    "advise_conditional_body_latency",
    "build_budgeted_while_graph",
    "build_decode_while_graph",
    "build_if_graph",
    "build_pingpong_while_graph",
    "build_predicate_while_graph",
    "build_staged_conditional_graph",
    "build_staged_if_graph",
    "build_while_graph",
    "conditional_while_available",
    "plan_staged_conditional_graph",
    "plan_staged_if_graph",
    "validate_conditional_graph_spec",
]
