# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX CUDA 12.4+/13.5 conditional graph kernels and guardrail validators."""
from __future__ import annotations

import functools
import math
import sys
import warnings
from typing import Any

from .. import cuda
from .._tensor import zeros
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



def _resolve_cond_kernels() -> dict[str, NativeKernel]:
    """Resolve ``_cond_kernels`` via ``sleek.graph.conditional`` so monkeypatches on the facade apply."""
    mod = sys.modules.get("sleek.graph.conditional")
    fn = getattr(mod, "_cond_kernels", None) if mod is not None else None
    return fn() if fn is not None else _cond_kernels()


def _resolve_zeros(*args: Any, **kwargs: Any) -> Any:
    """Resolve ``zeros`` via ``sleek.graph.conditional`` so monkeypatches on the facade apply."""
    mod = sys.modules.get("sleek.graph.conditional")
    fn = getattr(mod, "zeros", None) if mod is not None else None
    return fn(*args, **kwargs) if fn is not None else zeros(*args, **kwargs)
