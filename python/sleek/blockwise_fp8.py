# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch DeepSeek-Style FP8 Blockwise Quantization & Tensor-Core GEMM (Dense + MoE Grouped).

Implements DeepSeek-V3/R1 FP8 blockwise matrix multiplication in pure PTX 8.8 with ``0 B`` local-memory
stack spills across ``sm_120a``, ``sm_100f``, and ``sm_103f``:

  - ``quantize_fp8_1x128(x) -> (x_fp8, scale_a_f32)``: row-wise ``1x128`` E4M3FN activation quantizer
    using IEEE-safe ``[-448.0, 448.0]`` clamping and hardware ``cvt.rn.satfinite.e4m3x2.f32``.
  - ``quantize_fp8_128x128(w) -> (w_fp8, scale_b_f32)``: block-wise ``128x128`` E4M3FN weight quantizer
    supporting both 2-D ``[N, K]`` dense weights and 3-D ``[E, N, K]`` MoE expert stacks.
  - ``fp8_blockwise_gemm(a_fp8, scale_a, b_fp8, scale_b, *, out=None, out_dtype="bfloat16")``:
    2-stage ``cp.async``-pipelined, XOR-swizzled (0 bank conflicts), Blackwell Tensor Core
    ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` GEMM (``BM=64, BN=128, BK=128``) with
    per-``128``-K-block FP32 accumulator scale promotion ``acc_outer += (s_a * s_b) * acc_inner``,
    arbitrary ``M >= 1`` predication, ``BF16`` or ``FP32`` outputs, and full ``CUDAGraph`` capture support.
  - ``fp8_blockwise_grouped_gemm(a_fp8, scale_a, b_fp8_experts, scale_b_experts, expert_offsets, ...)``:
    zero-host-sync ragged MoE grouped FP8 blockwise GEMM over ``[E, N, K]`` experts with ``[E + 1]``
    CSR token offsets (supports empty experts, non-multiple-of-64 expert counts, and ``CUDAGraph`` replay).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _capture
from .dsl._core.emit.sm10x.blockwise_fp8 import (
    tcgen05_blockwise_fp8_entry_name,
    tcgen05_blockwise_fp8_ptx,
    tcgen05_blockwise_fp8_smem_bytes,
)
from .dsl._core.ws.tcgen05_blockwise_fp8 import (
    BLOCKWISE_DEFAULT_ACC_STAGES,
    BLOCKWISE_DEFAULT_STAGES,
    BLOCKWISE_MAX_EXPERTS,
)
from .ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    encode_tma_2d_u8,
    encode_tma_3d_u8,
    f32_hex,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "fp8_blockwise_gemm",
    "fp8_blockwise_gemm_ptx",
    "fp8_blockwise_grouped_gemm",
    "fp8_blockwise_tcgen05_ptx",
    "fp8_e4m3fn_u8_to_f32",
    "quantize_fp8_128x128",
    "quantize_fp8_128x128_ptx",
    "quantize_fp8_1x128",
    "quantize_fp8_1x128_ptx",
]

_FP8_MAX = 448.0
_FP8_MAX_HEX = f32_hex(_FP8_MAX)  # 0f43E00000
_FP8_NEG_MAX_HEX = f32_hex(-_FP8_MAX)  # 0fC3E00000
_DEFAULT_EPS = 1e-12
_FP8_VALID_DTYPES = ("float8_e4m3fn", "uint8")


def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for bits in range(256):
        sign = -1.0 if (bits & 0x80) else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[bits] = np.nan
        elif exp == 0:
            lut[bits] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[bits] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3FN_LUT = _build_e4m3fn_lut()


def fp8_e4m3fn_u8_to_f32(u8: np.ndarray) -> np.ndarray:
    """Convert raw IEEE/OCP FP8 E4M3FN ``uint8`` bit patterns to ``float32`` on host."""
    return _E4M3FN_LUT[np.asarray(u8, dtype=np.uint8)]


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


# ---------------------------------------------------------------------------
# 1. Pure-PTX Zero-Spill Quantizers (1x128 activation & 128x128 weight)
# ---------------------------------------------------------------------------


def quantize_fp8_1x128_ptx(target: str, *, in_dtype: str = "bfloat16") -> str:
    """Emit pure-PTX 8.8 zero-spill row-wise ``1x128`` E4M3FN quantizer (1 warp per 128-elem block)."""
    norm = dtype_name(in_dtype)
    if norm not in ("bfloat16", "float32"):
        raise ValueError(f"quantize_fp8_1x128_ptx: unsupported in_dtype {in_dtype!r}")
    entry_name = f"sleek_quant_fp8_1x128_{norm}"

    if norm == "bfloat16":
        elem_bytes = 2
        lane_shift = 3  # 4 BF16 = 8 bytes/lane
        extra_regs = "    .reg .b32 %r_pk0, %r_pk1, %r_lo, %r_hi;"
        load_4 = """    ld.global.v2.b32 {%r_pk0, %r_pk1}, [%rd_x];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %f0, %r_lo;
    mov.b32 %f1, %r_hi;
    shl.b32 %r_lo, %r_pk1, 16;
    and.b32 %r_hi, %r_pk1, 0xFFFF0000;
    mov.b32 %f2, %r_lo;
    mov.b32 %f3, %r_hi;"""
    else:
        elem_bytes = 4
        lane_shift = 4  # 4 FP32 = 16 bytes/lane
        extra_regs = ""
        load_4 = "    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_x];"

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_x,
    .param .u64 p_q,
    .param .u64 p_scale,
    .param .u32 p_k,
    .param .u32 p_kb_num,
    .param .f32 p_eps
) {{
    .reg .pred %p_l0;
    .reg .u32 %r_kb, %r_m, %r_lane, %r_k, %r_kbn, %r_col, %r_lb;
    .reg .b16 %h0, %h1;
    .reg .b32 %r_out;
    .reg .u64 %rd_x, %rd_q, %rd_s, %rd_row, %rd_tmp;
    .reg .f32 %f0, %f1, %f2, %f3, %fa0, %fa1, %fam, %fsh, %fsc, %finv, %feps;
{extra_regs}

    mov.u32 %r_m, %ctaid.x;
    mov.u32 %r_kb, %ctaid.y;
    mov.u32 %r_lane, %tid.x;
    ld.param.u32 %r_k, [p_k];
    ld.param.u32 %r_kbn, [p_kb_num];
    ld.param.f32 %feps, [p_eps];

    // Global element index = m * K + kb * 128 + lane * 4
    mul.wide.u32 %rd_row, %r_m, %r_k;
    shl.b32 %r_col, %r_kb, 7;
    cvt.u64.u32 %rd_tmp, %r_col;
    add.u64 %rd_row, %rd_row, %rd_tmp;

    shl.b32 %r_lb, %r_lane, {lane_shift};
    mul.lo.u64 %rd_tmp, %rd_row, {elem_bytes};
    ld.param.u64 %rd_x, [p_x];
    add.u64 %rd_x, %rd_x, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_lb;
    add.u64 %rd_x, %rd_x, %rd_tmp;
{load_4}

    // Per-lane absmax over 4 elements + 32-lane butterfly warp max
    abs.f32 %fa0, %f0;
    abs.f32 %fa1, %f1;
    max.f32 %fam, %fa0, %fa1;
    abs.f32 %fa0, %f2;
    abs.f32 %fa1, %f3;
    max.f32 %fa0, %fa0, %fa1;
    max.f32 %fam, %fam, %fa0;

    shfl.sync.bfly.b32 %fsh, %fam, 16, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 8, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 4, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 2, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 1, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;

    // scale = max(amax / 448.0, eps); inv = 1.0 / scale
    div.rn.f32 %fsc, %fam, {_FP8_MAX_HEX};
    max.f32 %fsc, %fsc, %feps;
    div.rn.f32 %finv, 0f3F800000, %fsc;

    mul.f32 %f0, %f0, %finv;
    max.f32 %f0, %f0, {_FP8_NEG_MAX_HEX};
    min.f32 %f0, %f0, {_FP8_MAX_HEX};
    mul.f32 %f1, %f1, %finv;
    max.f32 %f1, %f1, {_FP8_NEG_MAX_HEX};
    min.f32 %f1, %f1, {_FP8_MAX_HEX};
    mul.f32 %f2, %f2, %finv;
    max.f32 %f2, %f2, {_FP8_NEG_MAX_HEX};
    min.f32 %f2, %f2, {_FP8_MAX_HEX};
    mul.f32 %f3, %f3, %finv;
    max.f32 %f3, %f3, {_FP8_NEG_MAX_HEX};
    min.f32 %f3, %f3, {_FP8_MAX_HEX};

    cvt.rn.satfinite.e4m3x2.f32 %h0, %f1, %f0;
    cvt.rn.satfinite.e4m3x2.f32 %h1, %f3, %f2;
    mov.b32 %r_out, {{%h0, %h1}};

    shl.b32 %r_lb, %r_lane, 2;
    cvt.u64.u32 %rd_tmp, %r_lb;
    ld.param.u64 %rd_q, [p_q];
    add.u64 %rd_q, %rd_q, %rd_row;
    add.u64 %rd_q, %rd_q, %rd_tmp;
    st.global.b32 [%rd_q], %r_out;

    setp.eq.u32 %p_l0, %r_lane, 0;
    @!%p_l0 bra DONE;
    mul.wide.u32 %rd_tmp, %r_m, %r_kbn;
    cvt.u64.u32 %rd_s, %r_kb;
    add.u64 %rd_tmp, %rd_tmp, %rd_s;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    ld.param.u64 %rd_s, [p_scale];
    add.u64 %rd_s, %rd_s, %rd_tmp;
    st.global.f32 [%rd_s], %fsc;
DONE:
    ret;
}}
"""


def quantize_fp8_128x128_ptx(target: str, *, in_dtype: str = "bfloat16") -> str:
    """Emit pure-PTX 8.8 zero-spill block-wise ``128x128`` E4M3FN quantizer (8 warps per 128x128 block)."""
    norm = dtype_name(in_dtype)
    if norm not in ("bfloat16", "float32"):
        raise ValueError(f"quantize_fp8_128x128_ptx: unsupported in_dtype {in_dtype!r}")
    entry_name = f"sleek_quant_fp8_128x128_{norm}"

    if norm == "bfloat16":
        elem_bytes = 2
        lane_shift = 3
        extra_regs = "    .reg .b32 %r_pk0, %r_pk1, %r_lo, %r_hi;"
        load_4 = """    ld.global.v2.b32 {%r_pk0, %r_pk1}, [%rd_x];
    shl.b32 %r_lo, %r_pk0, 16;
    and.b32 %r_hi, %r_pk0, 0xFFFF0000;
    mov.b32 %f0, %r_lo;
    mov.b32 %f1, %r_hi;
    shl.b32 %r_lo, %r_pk1, 16;
    and.b32 %r_hi, %r_pk1, 0xFFFF0000;
    mov.b32 %f2, %r_lo;
    mov.b32 %f3, %r_hi;"""
    else:
        elem_bytes = 4
        lane_shift = 4
        extra_regs = ""
        load_4 = "    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_x];"

    merge_8_warps = "\n".join(
        [
            "    ld.shared.f32 %fam, [s_max+0];",
            *[
                f"    ld.shared.f32 %fsh, [s_max+{w * 4}];\n    max.f32 %fam, %fam, %fsh;"
                for w in range(1, 8)
            ],
        ]
    )

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_w,
    .param .u64 p_q,
    .param .u64 p_scale,
    .param .u32 p_k,
    .param .u32 p_kb_num,
    .param .f32 p_eps
) {{
    .shared .align 16 .f32 s_max[8];

    .reg .pred %p_loop, %p_l0, %p_t0;
    .reg .u32 %r_kb, %r_nb, %r_tid, %r_warp, %r_lane, %r_k, %r_kbn;
    .reg .u32 %r_row, %r_nbase, %r_cbase, %r_lb, %r_sptr, %r_tmp;
    .reg .b16 %h0, %h1;
    .reg .b32 %r_out;
    .reg .u64 %rd_w_base, %rd_q_base, %rd_x, %rd_q, %rd_s, %rd_row, %rd_tmp, %rd_lbx, %rd_lbq;
    .reg .f32 %f0, %f1, %f2, %f3, %fa0, %fa1, %fam, %fsh, %fsc, %finv, %feps;
{extra_regs}

    mov.u32 %r_kb, %ctaid.x;
    mov.u32 %r_nb, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u64 %rd_w_base, [p_w];
    ld.param.u64 %rd_q_base, [p_q];
    ld.param.u32 %r_k, [p_k];
    ld.param.u32 %r_kbn, [p_kb_num];
    ld.param.f32 %feps, [p_eps];

    shl.b32 %r_nbase, %r_nb, 7;
    shl.b32 %r_cbase, %r_kb, 7;
    shl.b32 %r_lb, %r_lane, {lane_shift};
    cvt.u64.u32 %rd_lbx, %r_lb;
    shl.b32 %r_lb, %r_lane, 2;
    cvt.u64.u32 %rd_lbq, %r_lb;

    // Pass 1: find absmax across 128x128 tile (8 warps x 16 rows x 128 cols)
    mov.f32 %fam, 0f00000000;
    mov.u32 %r_row, %r_warp;
PASS1:
    add.u32 %r_tmp, %r_nbase, %r_row;
    mul.wide.u32 %rd_row, %r_tmp, %r_k;
    cvt.u64.u32 %rd_tmp, %r_cbase;
    add.u64 %rd_row, %rd_row, %rd_tmp;
    mul.lo.u64 %rd_tmp, %rd_row, {elem_bytes};
    add.u64 %rd_x, %rd_w_base, %rd_tmp;
    add.u64 %rd_x, %rd_x, %rd_lbx;
{load_4}
    abs.f32 %fa0, %f0;
    abs.f32 %fa1, %f1;
    max.f32 %fa0, %fa0, %fa1;
    max.f32 %fam, %fam, %fa0;
    abs.f32 %fa0, %f2;
    abs.f32 %fa1, %f3;
    max.f32 %fa0, %fa0, %fa1;
    max.f32 %fam, %fam, %fa0;

    add.u32 %r_row, %r_row, 8;
    setp.lt.u32 %p_loop, %r_row, 128;
    @%p_loop bra PASS1;

    // Warp + CTA max reduction
    shfl.sync.bfly.b32 %fsh, %fam, 16, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 8, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 4, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 2, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;
    shfl.sync.bfly.b32 %fsh, %fam, 1, 0x1F, 0xFFFFFFFF;
    max.f32 %fam, %fam, %fsh;

    setp.eq.u32 %p_l0, %r_lane, 0;
    @!%p_l0 bra SKIP_ST;
    shl.b32 %r_tmp, %r_warp, 2;
    mov.u32 %r_sptr, s_max;
    add.u32 %r_sptr, %r_sptr, %r_tmp;
    st.shared.f32 [%r_sptr], %fam;
SKIP_ST:
    bar.sync 0;

{merge_8_warps}
    div.rn.f32 %fsc, %fam, {_FP8_MAX_HEX};
    max.f32 %fsc, %fsc, %feps;
    div.rn.f32 %finv, 0f3F800000, %fsc;

    setp.eq.u32 %p_t0, %r_tid, 0;
    @!%p_t0 bra PASS2_START;
    mad.lo.u32 %r_tmp, %r_nb, %r_kbn, %r_kb;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    ld.param.u64 %rd_s, [p_scale];
    add.u64 %rd_s, %rd_s, %rd_tmp;
    st.global.f32 [%rd_s], %fsc;

PASS2_START:
    mov.u32 %r_row, %r_warp;
PASS2:
    add.u32 %r_tmp, %r_nbase, %r_row;
    mul.wide.u32 %rd_row, %r_tmp, %r_k;
    cvt.u64.u32 %rd_tmp, %r_cbase;
    add.u64 %rd_row, %rd_row, %rd_tmp;
    mul.lo.u64 %rd_tmp, %rd_row, {elem_bytes};
    add.u64 %rd_x, %rd_w_base, %rd_tmp;
    add.u64 %rd_x, %rd_x, %rd_lbx;
{load_4}
    mul.f32 %f0, %f0, %finv;
    max.f32 %f0, %f0, {_FP8_NEG_MAX_HEX};
    min.f32 %f0, %f0, {_FP8_MAX_HEX};
    mul.f32 %f1, %f1, %finv;
    max.f32 %f1, %f1, {_FP8_NEG_MAX_HEX};
    min.f32 %f1, %f1, {_FP8_MAX_HEX};
    mul.f32 %f2, %f2, %finv;
    max.f32 %f2, %f2, {_FP8_NEG_MAX_HEX};
    min.f32 %f2, %f2, {_FP8_MAX_HEX};
    mul.f32 %f3, %f3, %finv;
    max.f32 %f3, %f3, {_FP8_NEG_MAX_HEX};
    min.f32 %f3, %f3, {_FP8_MAX_HEX};

    cvt.rn.satfinite.e4m3x2.f32 %h0, %f1, %f0;
    cvt.rn.satfinite.e4m3x2.f32 %h1, %f3, %f2;
    mov.b32 %r_out, {{%h0, %h1}};

    add.u64 %rd_q, %rd_q_base, %rd_row;
    add.u64 %rd_q, %rd_q, %rd_lbq;
    st.global.b32 [%rd_q], %r_out;

    add.u32 %r_row, %r_row, 8;
    setp.lt.u32 %p_loop, %r_row, 128;
    @%p_loop bra PASS2;
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 2. Pure-PTX Zero-Spill Blackwell Tensor-Core FP8 Blockwise GEMM (Dense + Grouped)
# ---------------------------------------------------------------------------


def _emit_cp_async_stage(stage_tag: str, call_id: str, kb_reg: str) -> list[str]:
    """Emit 256-thread coalesced 16-byte XOR-swizzled ``cp.async.cg`` load for one ``(64x128 A, 128x128 B)`` block."""
    lines: list[str] = [
        f"    shl.b32 %r_kcol, {kb_reg}, 7;",
        "    add.u32 %r_kcol, %r_kcol, %r_tc_bytes;",
        "    cvt.u64.u32 %rd_kcol, %r_kcol;",
        f"    add.u32 %r_da_{stage_tag}_{call_id}, %r_base_a{stage_tag}, %r_smem_t0;",
        f"    add.u32 %r_db_{stage_tag}_{call_id}, %r_base_b{stage_tag}, %r_smem_t0;",
    ]
    # Load A: 64x128 bytes = 2 x 16B chunks per thread (rows t_row and t_row + 32; 32 % 8 == 0 preserves XOR swizzle!)
    for r_off in (0, 32):
        smem_addr = f"[%r_da_{stage_tag}_{call_id}+{r_off * 128}]" if r_off else f"[%r_da_{stage_tag}_{call_id}]"
        lines.extend(
            [
                "    add.u32 %r_rg, %r_m_start, %r_trow;" if r_off == 0 else f"    add.u32 %r_rg, %r_m_start, %r_trow;\n    add.u32 %r_rg, %r_rg, {r_off};",
                "    setp.lt.u32 %p_inb, %r_rg, %r_m_end;",
                "    selp.u32 %r_sz, 16, 0, %p_inb;",
                "    min.u32 %r_rg_safe, %r_rg, %r_m_last;",
                "    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_K;",
                "    add.u64 %rd_src, %rd_A, %rd_tmp;",
                "    add.u64 %rd_src, %rd_src, %rd_kcol;",
                f"    cp.async.cg.shared.global {smem_addr}, [%rd_src], 16, %r_sz;",
            ]
        )
    # Load B: 128x128 bytes = 4 x 16B chunks per thread (rows t_row + 0, 32, 64, 96)
    for r_off in (0, 32, 64, 96):
        smem_addr = f"[%r_db_{stage_tag}_{call_id}+{r_off * 128}]" if r_off else f"[%r_db_{stage_tag}_{call_id}]"
        lines.extend(
            [
                "    add.u32 %r_rg, %r_n_start, %r_trow;" if r_off == 0 else f"    add.u32 %r_rg, %r_n_start, %r_trow;\n    add.u32 %r_rg, %r_rg, {r_off};",
                "    mul.wide.u32 %rd_tmp, %r_rg, %r_K;",
                "    add.u64 %rd_src, %rd_B, %rd_tmp;",
                "    add.u64 %rd_src, %rd_src, %rd_kcol;",
                f"    cp.async.cg.shared.global {smem_addr}, [%rd_src], 16;",
            ]
        )
    lines.append("    cp.async.commit_group;")
    return lines


def _emit_compute_stage(stage_tag: str, call_id: str, kb_reg: str) -> list[str]:
    """Emit 4x k32 ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` + per-block FP32 scale promotion.

    Processes the warp's 8 N-slices in two 4-slice halves (16 inner regs instead of 32), enabling
    2 CTAs/SM occupancy (<= 128 regs/thread) with 0 B spills across sm_120a, sm_100f, and sm_103f.
    """
    lines: list[str] = [
        # Load per-block FP32 scales once for both N-halves
        f"    mul.wide.u32 %rd_tmp, {kb_reg}, 4;",
        "    add.u64 %rd_src, %rd_sb_row, %rd_tmp;",
        "    ld.global.f32 %f_sb, [%rd_src];",
        "    mov.f32 %f_sa0, 0f00000000;",
        "    mov.f32 %f_sa1, 0f00000000;",
        "    add.u64 %rd_src, %rd_sa_row0, %rd_tmp;",
        "    @%p_r0 ld.global.f32 %f_sa0, [%rd_src];",
        "    add.u64 %rd_src, %rd_sa_row1, %rd_tmp;",
        "    @%p_r1 ld.global.f32 %f_sa1, [%rd_src];",
        "    mul.f32 %f_s0, %f_sa0, %f_sb;",
        "    mul.f32 %f_s1, %f_sa1, %f_sb;",
    ]
    for half in (0, 1):
        # Zero 16-reg inner accumulator for this 16x32 half
        for j in range(4):
            for c in range(4):
                lines.append(f"    mov.f32 %in_{j}_{c}, 0f00000000;")

        for ks in range(4):
            xor_imm = ks * 2
            lda = f"%r_la_{stage_tag}_{call_id}_{half}_{ks}"
            ldb = f"%r_lb_{stage_tag}_{call_id}_{half}_{ks}"
            lines.extend(
                [
                    f"    xor.b32 %r_tmp, %r_swz_a, {xor_imm};",
                    "    shl.b32 %r_tmp, %r_tmp, 4;",
                    "    add.u32 %r_off_tmp, %r_row_a_off, %r_tmp;",
                    f"    add.u32 {lda}, %r_base_a{stage_tag}, %r_off_tmp;",
                    f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ra0, %ra1, %ra2, %ra3}}, [{lda}];",
                    f"    xor.b32 %r_tmp, %r_swz_b, {xor_imm};",
                    "    shl.b32 %r_tmp, %r_tmp, 4;",
                    "    add.u32 %r_off_tmp, %r_row_b_off, %r_tmp;",
                    f"    add.u32 {ldb}, %r_base_b{stage_tag}, %r_off_tmp;",
                ]
            )
            for p_local in (0, 1):
                p = half * 2 + p_local
                j0, j1 = 2 * p_local, 2 * p_local + 1
                b_pair_byte_off = p * 16 * 128  # 2048 bytes per 16 N-rows
                b_addr = f"[{ldb}+{b_pair_byte_off}]" if b_pair_byte_off else f"[{ldb}]"
                lines.append(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, {b_addr};")
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%in_{j0}_0, %in_{j0}_1, %in_{j0}_2, %in_{j0}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%in_{j0}_0, %in_{j0}_1, %in_{j0}_2, %in_{j0}_3}};"
                )
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%in_{j1}_0, %in_{j1}_1, %in_{j1}_2, %in_{j1}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb2, %rb3}}, "
                    f"{{%in_{j1}_0, %in_{j1}_1, %in_{j1}_2, %in_{j1}_3}};"
                )

        # Promote this half's 16-reg inner accumulator into outer[half*4 .. half*4+3]
        for j_loc in range(4):
            j_out = half * 4 + j_loc
            lines.append(f"    fma.rn.f32 %out_{j_out}_0, %in_{j_loc}_0, %f_s0, %out_{j_out}_0;")
            lines.append(f"    fma.rn.f32 %out_{j_out}_1, %in_{j_loc}_1, %f_s0, %out_{j_out}_1;")
            lines.append(f"    fma.rn.f32 %out_{j_out}_2, %in_{j_loc}_2, %f_s1, %out_{j_out}_2;")
            lines.append(f"    fma.rn.f32 %out_{j_out}_3, %in_{j_loc}_3, %f_s1, %out_{j_out}_3;")
    return lines


def fp8_blockwise_gemm_ptx(
    target: str,
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
) -> str:
    """Emit pure-PTX 8.8 zero-spill Blackwell FP8 Blockwise GEMM (``1x128`` x ``128x128``) kernel."""
    norm_out = dtype_name(out_dtype)
    if norm_out not in ("bfloat16", "float32"):
        raise ValueError(f"fp8_blockwise_gemm_ptx: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    mode_tag = "grouped" if grouped else "dense"
    entry_name = f"sleek_fp8_blockwise_{mode_tag}_{norm_out}"

    in_regs = ", ".join(f"%in_{j}_{c}" for j in range(4) for c in range(4))
    out_regs = ", ".join(f"%out_{j}_{c}" for j in range(8) for c in range(4))
    zero_outer = "\n".join(f"    mov.f32 %out_{j}_{c}, 0f00000000;" for j in range(8) for c in range(4))

    if grouped:
        extra_params = """    .param .u64 p_offsets,
    .param .u32 p_num_experts,"""
        tile_resolve = """    // Resolve (expert e, m_start, m_end) from CSR expert_offsets[0..E] without host sync
    ld.param.u64 %rd_off_ptr, [p_offsets];
    ld.param.u32 %r_E, [p_num_experts];
    mov.u32 %r_e, 0;
    mov.u32 %r_tcur, 0;
FIND_EXP:
    setp.ge.u32 %p_done, %r_e, %r_E;
    @%p_done bra EARLY_EXIT;
    mul.wide.u32 %rd_tmp, %r_e, 4;
    add.u64 %rd_src, %rd_off_ptr, %rd_tmp;
    ld.global.s32 %s_e0, [%rd_src];
    ld.global.s32 %s_e1, [%rd_src+4];
    sub.s32 %s_em, %s_e1, %s_e0;
    max.s32 %s_em, %s_em, 0;
    mov.b32 %r_em, %s_em;
    add.u32 %r_etiles, %r_em, 63;
    shr.u32 %r_etiles, %r_etiles, 6;
    add.u32 %r_tnext, %r_tcur, %r_etiles;
    setp.lt.u32 %p_found, %r_mb, %r_tnext;
    @%p_found bra GOT_EXP;
    mov.u32 %r_tcur, %r_tnext;
    add.u32 %r_e, %r_e, 1;
    bra FIND_EXP;
GOT_EXP:
    sub.u32 %r_loc_mb, %r_mb, %r_tcur;
    shl.b32 %r_loc_mb, %r_loc_mb, 6;
    mov.b32 %r_m_start, %s_e0;
    add.u32 %r_m_start, %r_m_start, %r_loc_mb;
    mov.b32 %r_m_end, %s_e1;
    setp.ge.u32 %p_done, %r_m_start, %r_m_end;
    @%p_done bra EARLY_EXIT;

    // Offset B and scale_b by expert index e
    mul.wide.u32 %rd_tmp, %r_N, %r_K;
    cvt.u64.u32 %rd_e, %r_e;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_e;
    add.u64 %rd_B, %rd_B, %rd_tmp;

    shr.u32 %r_nb_num, %r_N, 7;
    mul.lo.u32 %r_tmp, %r_nb_num, %r_kbn;
    mul.wide.u32 %rd_tmp, %r_tmp, 4;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_e;
    add.u64 %rd_SB, %rd_SB, %rd_tmp;"""
        grouped_regs = """    .reg .pred %p_done, %p_found;
    .reg .s32 %s_e0, %s_e1, %s_em;
    .reg .u32 %r_E, %r_e, %r_tcur, %r_tnext, %r_em, %r_etiles, %r_loc_mb, %r_nb_num;
    .reg .u64 %rd_off_ptr, %rd_e;"""
    else:
        extra_params = ""
        tile_resolve = """    shl.b32 %r_m_start, %r_mb, 6;
    mov.u32 %r_m_end, %r_M;
    setp.ge.u32 %p_inb, %r_m_start, %r_m_end;
    @%p_inb bra EARLY_EXIT;"""
        grouped_regs = ""

    # Precompute loop-invariant XOR-swizzled SMEM base offset (rows +32/+64/+96 preserve row&7 swizzle!)
    smem_init_lines: list[str] = [
        "    mov.u32 %r_base_a0, sA0;",
        "    mov.u32 %r_base_b0, sB0;",
        "    mov.u32 %r_base_a1, sA1;",
        "    mov.u32 %r_base_b1, sB1;",
        "    and.b32 %r_swz, %r_trow, 7;",
        "    xor.b32 %r_swz, %r_tchunk, %r_swz;",
        "    shl.b32 %r_swz, %r_swz, 4;",
        "    shl.b32 %r_tmp, %r_trow, 7;",
        "    add.u32 %r_smem_t0, %r_tmp, %r_swz;",
    ]

    load_s0_init = "\n".join(_emit_cp_async_stage("0", "i0", "%r_kb"))
    load_s1_next = "\n".join(_emit_cp_async_stage("1", "n1", "%r_kb_next"))
    load_s0_next = "\n".join(_emit_cp_async_stage("0", "n0", "%r_kb_next"))
    comp_s0 = "\n".join(_emit_compute_stage("0", "m0", "%r_kb"))
    comp_s1 = "\n".join(_emit_compute_stage("1", "m1", "%r_kb"))
    comp_s0_last = "\n".join(_emit_compute_stage("0", "l0", "%r_kb"))
    comp_s1_last = "\n".join(_emit_compute_stage("1", "l1", "%r_kb"))

    smem_ssa_regs = ", ".join(
        [
            "%r_base_a0", "%r_base_b0", "%r_base_a1", "%r_base_b1", "%r_smem_t0", "%r_off_tmp",
            "%r_da_0_i0", "%r_db_0_i0", "%r_da_1_n1", "%r_db_1_n1", "%r_da_0_n0", "%r_db_0_n0",
            *(
                f"%r_la_{s}_{cid}_{h}_{ks}"
                for s, cid in (("0", "m0"), ("1", "m1"), ("0", "l0"), ("1", "l1"))
                for h in (0, 1)
                for ks in range(4)
            ),
            *(
                f"%r_lb_{s}_{cid}_{h}_{ks}"
                for s, cid in (("0", "m0"), ("1", "m1"), ("0", "l0"), ("1", "l1"))
                for h in (0, 1)
                for ks in range(4)
            ),
        ]
    )

    # Epilogue stores (BF16x2 coalesced 4B or FP32x2 coalesced 8B); load p_c/p_n here to cut mainloop regs
    epilogue_lines: list[str] = []
    elem_bytes = 2 if norm_out == "bfloat16" else 4
    epilogue_lines.extend(
        [
            "    ld.param.u64 %rd_C, [p_c];",
            "    ld.param.u32 %r_N, [p_n];",
            "    mov.u32 %r_tid, %tid.x;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    shr.u32 %r_wm, %r_warp, 1;",
            "    and.b32 %r_wn, %r_warp, 1;",
            "    shr.u32 %r_gid, %r_lane, 2;",
            "    and.b32 %r_tig, %r_lane, 3;",
            "    shl.b32 %r_tmp, %r_wm, 4;",
            "    add.u32 %r_row0, %r_m_start, %r_tmp;",
            "    add.u32 %r_row0, %r_row0, %r_gid;",
            "    add.u32 %r_row1, %r_row0, 8;",
            "    shl.b32 %r_col_base, %r_wn, 6;",
            "    add.u32 %r_col_base, %r_col_base, %r_n_start;",
            "    shl.b32 %r_tmp, %r_tig, 1;",
            "    add.u32 %r_col_base, %r_col_base, %r_tmp;",
            "    mul.wide.u32 %rd_tmp, %r_row0, %r_N;",
            "    cvt.u64.u32 %rd_c0, %r_col_base;",
            "    add.u64 %rd_c0, %rd_c0, %rd_tmp;",
            f"    mul.lo.u64 %rd_c0, %rd_c0, {elem_bytes};",
            "    add.u64 %rd_c0, %rd_C, %rd_c0;",
            "    mul.wide.u32 %rd_tmp, %r_row1, %r_N;",
            "    cvt.u64.u32 %rd_c1, %r_col_base;",
            "    add.u64 %rd_c1, %rd_c1, %rd_tmp;",
            f"    mul.lo.u64 %rd_c1, %rd_c1, {elem_bytes};",
            "    add.u64 %rd_c1, %rd_C, %rd_c1;",
        ]
    )
    for j in range(8):
        byte_off = j * 8 * elem_bytes
        addr0 = f"[%rd_c0+{byte_off}]" if byte_off else "[%rd_c0]"
        addr1 = f"[%rd_c1+{byte_off}]" if byte_off else "[%rd_c1]"
        if norm_out == "bfloat16":
            epilogue_lines.append(f"    cvt.rn.bf16x2.f32 %r_pk, %out_{j}_1, %out_{j}_0;")
            epilogue_lines.append(f"    @%p_r0 st.global.b32 {addr0}, %r_pk;")
            epilogue_lines.append(f"    cvt.rn.bf16x2.f32 %r_pk, %out_{j}_3, %out_{j}_2;")
            epilogue_lines.append(f"    @%p_r1 st.global.b32 {addr1}, %r_pk;")
        else:
            epilogue_lines.append(f"    @%p_r0 st.global.v2.f32 {addr0}, {{%out_{j}_0, %out_{j}_1}};")
            epilogue_lines.append(f"    @%p_r1 st.global.v2.f32 {addr1}, {{%out_{j}_2, %out_{j}_3}};")
    epilogue = "\n".join(epilogue_lines)
    epilogue_extra_reg = "    .reg .b32 %r_pk;" if norm_out == "bfloat16" else ""

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_a,
    .param .u64 p_sa,
    .param .u64 p_b,
    .param .u64 p_sb,
    .param .u64 p_c,
{extra_params}
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_kb_num
)
.maxntid 256, 1, 1
{{
    // 2-stage double-buffered SMEM: 2 * (64x128 + 128x128) = 48 KiB exactly
    .shared .align 16 .b8 sA0[8192];
    .shared .align 16 .b8 sB0[16384];
    .shared .align 16 .b8 sA1[8192];
    .shared .align 16 .b8 sB1[16384];

    .reg .pred %p_inb, %p_has_next, %p_r0, %p_r1;
    .reg .u32 %r_nb, %r_mb, %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_M, %r_N, %r_K, %r_kbn, %r_m_start, %r_m_end, %r_m_last, %r_n_start;
    .reg .u32 %r_trow, %r_tchunk, %r_tc_bytes, %r_swz, %r_rg, %r_rg_safe, %r_sz;
    .reg .u32 %r_row_a_off, %r_swz_a, %r_row_b_off, %r_swz_b;
    .reg .u32 {smem_ssa_regs};
    .reg .u32 %r_kb, %r_kb_next, %r_kcol, %r_row0, %r_row1, %r_col_base, %r_tmp;
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %rb0, %rb1, %rb2, %rb3;
    .reg .u64 %rd_A, %rd_SA, %rd_B, %rd_SB, %rd_C;
    .reg .u64 %rd_src, %rd_tmp, %rd_kcol, %rd_sb_row, %rd_sa_row0, %rd_sa_row1, %rd_c0, %rd_c1;
    .reg .f32 %f_sb, %f_sa0, %f_sa1, %f_s0, %f_s1;
    .reg .f32 {in_regs};
    .reg .f32 {out_regs};
{epilogue_extra_reg}
{grouped_regs}

    mov.u32 %r_nb, %ctaid.x;
    mov.u32 %r_mb, %ctaid.y;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u64 %rd_A, [p_a];
    ld.param.u64 %rd_SA, [p_sa];
    ld.param.u64 %rd_B, [p_b];
    ld.param.u64 %rd_SB, [p_sb];
    ld.param.u32 %r_M, [p_m];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_K, [p_k];
    ld.param.u32 %r_kbn, [p_kb_num];

    shl.b32 %r_n_start, %r_nb, 7;
{tile_resolve}
    sub.u32 %r_m_last, %r_m_end, 1;

    // Precompute cp.async per-thread load coords & XOR-swizzled SMEM addresses for stages 0 & 1
    shr.u32 %r_trow, %r_tid, 3;
    and.b32 %r_tchunk, %r_tid, 7;
    shl.b32 %r_tc_bytes, %r_tchunk, 4;
{chr(10).join(smem_init_lines)}

    // Precompute ldmatrix.m8n8.x4 per-lane row offsets & base XOR-swizzle indices
    // A: a_row = warp_m*16 + (lane & 15), a_chunk0 = (lane >> 4)
    shl.b32 %r_tmp, %r_wm, 4;
    and.b32 %r_rg, %r_lane, 15;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_a_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_a, %r_lane, 4;
    xor.b32 %r_swz_a, %r_swz_a, %r_tmp;

    // B: b_row = warp_n*64 + ((lane >> 4) << 3) + (lane & 7), b_chunk0 = ((lane >> 3) & 1)
    shl.b32 %r_tmp, %r_wn, 6;
    shr.u32 %r_rg, %r_lane, 4;
    shl.b32 %r_rg, %r_rg, 3;
    add.u32 %r_tmp, %r_tmp, %r_rg;
    and.b32 %r_rg, %r_lane, 7;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_b_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_b, %r_lane, 3;
    and.b32 %r_swz_b, %r_swz_b, 1;
    xor.b32 %r_swz_b, %r_swz_b, %r_tmp;

    // Precompute scale_a row pointers & scale_b row pointer for this thread's two M rows
    shl.b32 %r_tmp, %r_wm, 4;
    add.u32 %r_row0, %r_m_start, %r_tmp;
    add.u32 %r_row0, %r_row0, %r_gid;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p_r0, %r_row0, %r_m_end;
    setp.lt.u32 %p_r1, %r_row1, %r_m_end;

    mul.wide.u32 %rd_tmp, %r_nb, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sb_row, %rd_SB, %rd_tmp;

    min.u32 %r_rg_safe, %r_row0, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_row0, %rd_SA, %rd_tmp;

    min.u32 %r_rg_safe, %r_row1, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_row1, %rd_SA, %rd_tmp;

{zero_outer}

    // 2-stage ping-pong cp.async mainloop over K_blocks = K / 128
    mov.u32 %r_kb, 0;
{load_s0_init}

K_LOOP_S0:
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_kbn;
    @!%p_has_next bra LAST_S0;

    // Prefetch stage 1 while waiting only for stage 0
{load_s1_next}
    cp.async.wait_group 1;
    bar.sync 0;
{comp_s0}
    bar.sync 0;

    // Advance to stage 1
    mov.u32 %r_kb, %r_kb_next;
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_kbn;
    @!%p_has_next bra LAST_S1;

    // Prefetch next stage 0 while waiting only for stage 1
{load_s0_next}
    cp.async.wait_group 1;
    bar.sync 0;
{comp_s1}
    bar.sync 0;
    mov.u32 %r_kb, %r_kb_next;
    bra K_LOOP_S0;

LAST_S0:
    cp.async.wait_group 0;
    bar.sync 0;
{comp_s0_last}
    bra EPILOGUE;

LAST_S1:
    cp.async.wait_group 0;
    bar.sync 0;
{comp_s1_last}

EPILOGUE:
{epilogue}

EARLY_EXIT:
    ret;
}}
"""


def _get_quant_1x128_kernel(target: str, in_dtype: str) -> NativeKernel:
    norm = dtype_name(in_dtype)
    kname = f"sleek_quant_fp8_1x128_{norm}"

    def _compile() -> bytes:
        ptx = quantize_fp8_1x128_ptx(target, in_dtype=norm)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("blockwise_fp8", ("q1x128", target, norm), kname, _compile)


def _get_quant_128x128_kernel(target: str, in_dtype: str) -> NativeKernel:
    norm = dtype_name(in_dtype)
    kname = f"sleek_quant_fp8_128x128_{norm}"

    def _compile() -> bytes:
        ptx = quantize_fp8_128x128_ptx(target, in_dtype=norm)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("blockwise_fp8", ("q128x128", target, norm), kname, _compile)


def fp8_blockwise_tcgen05_ptx(
    target: str = "sm_100f",
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    allow_racy: bool = False,
) -> str:
    """Emit pure-PTX 8.8 2-CTA ``tcgen05`` DeepSeek FP8 Blockwise GEMM PTX (SM100/SM103) for offline precompilation."""
    return tcgen05_blockwise_fp8_ptx(
        target,
        out_dtype=dtype_name(out_dtype),
        grouped=grouped,
        stages=stages,
        acc_stages=acc_stages,
        allow_racy=allow_racy,
    )


def _is_tcgen05_target(target: str) -> bool:
    return str(target).strip().startswith(("sm_100a", "sm_100f", "sm_103a", "sm_103f"))


def _select_blockwise_backend(
    backend: str,
    target: str,
    *,
    grouped: bool,
    m: int,
    num_experts: int = 1,
    fn_name: str,
) -> str:
    norm = str(backend).strip().lower()
    if norm not in ("auto", "tcgen05", "warp_mma"):
        raise ValueError(f"{fn_name}: backend must be 'auto', 'tcgen05', or 'warp_mma', got {backend!r}")
    if norm == "warp_mma":
        return "warp_mma"
    if norm == "tcgen05":
        if not _is_tcgen05_target(target):
            raise ValueError(
                f"{fn_name}: backend='tcgen05' requires sm_100* or sm_103* target, got {target!r}"
            )
        if grouped and num_experts > BLOCKWISE_MAX_EXPERTS:
            raise ValueError(
                f"{fn_name}: backend='tcgen05' grouped mode supports E <= {BLOCKWISE_MAX_EXPERTS}, got E={num_experts}"
            )
        return "tcgen05"
    # backend == "auto"
    if _is_tcgen05_target(target):
        if grouped:
            if m >= 1 and num_experts <= BLOCKWISE_MAX_EXPERTS:
                return "tcgen05"
        elif m >= 64:
            return "tcgen05"
    return "warp_mma"


def _max_2cta_clusters(smem_bytes: int) -> int:
    from . import _native

    try:
        c = int(_native.max_active_clusters(2, 1, 256, int(smem_bytes)))
        if c >= 1:
            return c
    except Exception:
        pass
    try:
        sms = int(_native.device_attribute(16))  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
        return max(1, sms // 2)
    except Exception:
        return 1


def _get_tcgen05_gemm_kernel(
    target: str,
    out_dtype: str,
    grouped: bool,
    *,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
) -> NativeKernel:
    norm = dtype_name(out_dtype)
    mode_tag = "grouped" if grouped else "dense"
    st = int(stages)
    ac = int(acc_stages)
    kname = tcgen05_blockwise_fp8_entry_name(out_dtype=norm, grouped=grouped)

    def _compile() -> bytes:
        ptx = fp8_blockwise_tcgen05_ptx(target, out_dtype=norm, grouped=grouped, stages=st, acc_stages=ac)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("blockwise_fp8_tcgen05", (mode_tag, target, norm, st, ac), kname, _compile)


def _get_gemm_kernel(target: str, out_dtype: str, grouped: bool) -> NativeKernel:
    norm = dtype_name(out_dtype)
    mode_tag = "grouped" if grouped else "dense"
    kname = f"sleek_fp8_blockwise_{mode_tag}_{norm}"

    def _compile() -> bytes:
        ptx = fp8_blockwise_gemm_ptx(target, out_dtype=norm, grouped=grouped)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("blockwise_fp8", (mode_tag, target, norm), kname, _compile)


# ---------------------------------------------------------------------------
# 3. Public Runtime Entry Points
# ---------------------------------------------------------------------------


def quantize_fp8_1x128(
    x: Any,
    *,
    out_fp8: Any = None,
    out_scale: Any = None,
    eps: float = _DEFAULT_EPS,
    target: str | None = None,
    stream: Any = None,
):
    """Quantize 2-D activation ``x: [M, K]`` (BF16/FP32) to row-wise ``1x128`` FP8 E4M3FN + FP32 scales.

    Returns ``(x_fp8: [M, K] float8_e4m3fn, scale_a: [M, K // 128] float32)``.
    Zero allocations when ``out_fp8`` and ``out_scale`` are pre-allocated (CUDAGraph-safe).
    """
    if len(x.shape) != 2:
        raise ValueError(f"quantize_fp8_1x128 expects 2-D tensor [M, K], got {tuple(x.shape)}")
    M, K = (int(v) for v in x.shape)
    if M <= 0 or K <= 0 or (K % 128) != 0:
        raise ValueError(f"quantize_fp8_1x128 requires M >= 1 and K > 0 divisible by 128, got {(M, K)}")
    eff_eps = float(eps)
    if not math.isfinite(eff_eps) or eff_eps <= 0.0:
        raise ValueError(f"quantize_fp8_1x128: eps must be finite and > 0, got {eps!r}")
    in_dt = _check_cuda_tensor("x", x, ("bfloat16", "float32"), "quantize_fp8_1x128")
    k_blocks = K // 128
    if k_blocks > 65535:
        raise ValueError(f"quantize_fp8_1x128: k_blocks={k_blocks} exceeds CUDA gridDim.y limit 65535")

    if out_fp8 is None:
        out_fp8 = alloc_like(x, (M, K), dtype="float8_e4m3fn")
    else:
        if tuple(out_fp8.shape) != (M, K):
            raise ValueError(f"quantize_fp8_1x128: out_fp8 shape {tuple(out_fp8.shape)} != {(M, K)}")
        _check_cuda_tensor("out_fp8", out_fp8, _FP8_VALID_DTYPES, "quantize_fp8_1x128")

    if out_scale is None:
        out_scale = alloc_like(x, (M, k_blocks), dtype="float32")
    else:
        if tuple(out_scale.shape) != (M, k_blocks):
            raise ValueError(f"quantize_fp8_1x128: out_scale shape {tuple(out_scale.shape)} != {(M, k_blocks)}")
        _check_cuda_tensor("out_scale", out_scale, ("float32",), "quantize_fp8_1x128")

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=x, stream=stream)
    nk = _get_quant_1x128_kernel(eff_target, in_dt)
    nk.launch(
        grid=(M, k_blocks, 1),
        block=(32, 1, 1),
        args=[x, out_fp8, out_scale, int(K), int(k_blocks), eff_eps],
        stream=eff_stream,
    )
    return out_fp8, out_scale


def quantize_fp8_128x128(
    w: Any,
    *,
    out_fp8: Any = None,
    out_scale: Any = None,
    eps: float = _DEFAULT_EPS,
    target: str | None = None,
    stream: Any = None,
):
    """Quantize weight ``w: [N, K]`` or ``[E, N, K]`` (BF16/FP32) to block-wise ``128x128`` FP8 E4M3FN + FP32 scales.

    Returns ``(w_fp8, scale_b)`` with ``scale_b`` shaped ``[N // 128, K // 128]`` (or ``[E, N // 128, K // 128]``).
    """
    ndim = len(w.shape)
    if ndim == 2:
        N, K = (int(v) for v in w.shape)
        E = 1
        scale_shape = (N // 128, K // 128)
    elif ndim == 3:
        E, N, K = (int(v) for v in w.shape)
        scale_shape = (E, N // 128, K // 128)
    else:
        raise ValueError(f"quantize_fp8_128x128 expects 2-D [N, K] or 3-D [E, N, K], got {tuple(w.shape)}")
    if E <= 0 or N <= 0 or K <= 0 or (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(
            f"quantize_fp8_128x128 requires positive E and N, K divisible by 128, got {tuple(w.shape)}"
        )
    eff_eps = float(eps)
    if not math.isfinite(eff_eps) or eff_eps <= 0.0:
        raise ValueError(f"quantize_fp8_128x128: eps must be finite and > 0, got {eps!r}")
    in_dt = _check_cuda_tensor("w", w, ("bfloat16", "float32"), "quantize_fp8_128x128")
    n_blocks_total = E * (N // 128)
    k_blocks = K // 128
    if n_blocks_total > 65535:
        raise ValueError(
            f"quantize_fp8_128x128: n_blocks_total={n_blocks_total} exceeds CUDA gridDim.y limit 65535"
        )

    if out_fp8 is None:
        out_fp8 = alloc_like(w, tuple(int(v) for v in w.shape), dtype="float8_e4m3fn")
    else:
        if tuple(out_fp8.shape) != tuple(int(v) for v in w.shape):
            raise ValueError(f"quantize_fp8_128x128: out_fp8 shape {tuple(out_fp8.shape)} != {tuple(w.shape)}")
        _check_cuda_tensor("out_fp8", out_fp8, _FP8_VALID_DTYPES, "quantize_fp8_128x128")

    if out_scale is None:
        out_scale = alloc_like(w, scale_shape, dtype="float32")
    else:
        if tuple(out_scale.shape) != scale_shape:
            raise ValueError(f"quantize_fp8_128x128: out_scale shape {tuple(out_scale.shape)} != {scale_shape}")
        _check_cuda_tensor("out_scale", out_scale, ("float32",), "quantize_fp8_128x128")

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=w, stream=stream)
    nk = _get_quant_128x128_kernel(eff_target, in_dt)
    nk.launch(
        grid=(k_blocks, n_blocks_total, 1),
        block=(256, 1, 1),
        args=[w, out_fp8, out_scale, int(K), int(k_blocks), eff_eps],
        stream=eff_stream,
    )
    return out_fp8, out_scale


def fp8_blockwise_gemm(
    a_fp8: Any,
    scale_a: Any,
    b_fp8: Any,
    scale_b: Any,
    *,
    out: Any = None,
    out_dtype: str = "bfloat16",
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Compute DeepSeek-V3 FP8 blockwise GEMM ``C = A @ B^T`` with ``1x128`` x ``128x128`` FP32 scales.

    Arguments:
      - ``a_fp8``: ``[M, K]`` (``float8_e4m3fn`` or ``uint8``)
      - ``scale_a``: ``[M, K // 128]`` (``float32``)
      - ``b_fp8``: ``[N, K]`` (``float8_e4m3fn`` or ``uint8``, K-major transposed weight)
      - ``scale_b``: ``[N // 128, K // 128]`` (``float32``)
      - ``out``: optional pre-allocated ``[M, N]`` output tensor (CUDAGraph-safe when supplied)
      - ``out_dtype``: ``"bfloat16"`` (default) or ``"float32"``
      - ``backend``: ``"auto"`` (default: 2-CTA ``tcgen05`` on ``sm_100*``/``sm_103*`` for ``M >= 64``,
        ``warp_mma`` on ``sm_120*``/``sm_121*`` or tiny ``M < 64``), ``"tcgen05"``, or ``"warp_mma"``.
    """
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"fp8_blockwise_gemm expects 2-D a_fp8 [M, K] and b_fp8 [N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = (int(v) for v in a_fp8.shape)
    N, Kb = (int(v) for v in b_fp8.shape)
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"fp8_blockwise_gemm shape mismatch: a={(M, K)}, b={(N, Kb)}")
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"fp8_blockwise_gemm requires N and K divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks = N // 128

    if tuple(int(v) for v in scale_a.shape) != (M, k_blocks):
        raise ValueError(f"fp8_blockwise_gemm: scale_a shape {tuple(scale_a.shape)} != {(M, k_blocks)}")
    if tuple(int(v) for v in scale_b.shape) != (n_blocks, k_blocks):
        raise ValueError(f"fp8_blockwise_gemm: scale_b shape {tuple(scale_b.shape)} != {(n_blocks, k_blocks)}")

    _check_cuda_tensor("a_fp8", a_fp8, _FP8_VALID_DTYPES, "fp8_blockwise_gemm")
    _check_cuda_tensor("scale_a", scale_a, ("float32",), "fp8_blockwise_gemm")
    _check_cuda_tensor("b_fp8", b_fp8, _FP8_VALID_DTYPES, "fp8_blockwise_gemm")
    _check_cuda_tensor("scale_b", scale_b, ("float32",), "fp8_blockwise_gemm")
    if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8.data_ptr()) % 16) != 0:
        raise ValueError("fp8_blockwise_gemm: a_fp8 and b_fp8 pointers must be 16-byte aligned")

    norm_out = dtype_name(out_dtype if out is None else out)
    if norm_out not in ("bfloat16", "float32"):
        raise TypeError(f"fp8_blockwise_gemm: out_dtype must be 'bfloat16' or 'float32', got {norm_out!r}")

    eff_target = str(resolve_target(target))
    eff_backend = _select_blockwise_backend(
        backend, eff_target, grouped=False, m=M, fn_name="fp8_blockwise_gemm"
    )

    if out is None:
        out = alloc_like(scale_a, (M, N), dtype=norm_out)
    else:
        if tuple(int(v) for v in out.shape) != (M, N):
            raise ValueError(f"fp8_blockwise_gemm: out shape {tuple(out.shape)} != {(M, N)}")
        _check_cuda_tensor("out", out, (norm_out,), "fp8_blockwise_gemm")
        if (int(out.data_ptr()) % 16) != 0:
            raise ValueError("fp8_blockwise_gemm: out pointer must be 16-byte aligned")

    eff_stream = resolve_stream(ref=a_fp8, stream=stream)
    if eff_backend == "tcgen05":
        tmap_a = encode_tma_2d_u8(a_fp8, box_m=128, box_n=128, swizzle="128b")
        tmap_b = encode_tma_2d_u8(b_fp8, box_m=64, box_n=128, swizzle="128b")
        if _capture.depth:
            _capture.keep(a_fp8, b_fp8)
        eff_ab = BLOCKWISE_DEFAULT_STAGES if ab_stages is None else int(ab_stages)
        eff_acc = BLOCKWISE_DEFAULT_ACC_STAGES if acc_stages is None else int(acc_stages)
        smem_bytes = tcgen05_blockwise_fp8_smem_bytes(stages=eff_ab, grouped=False)
        total_tiles = ((M + 255) // 256) * n_blocks
        n_clusters = max(1, min(total_tiles, _max_2cta_clusters(smem_bytes)))
        nk = _get_tcgen05_gemm_kernel(eff_target, norm_out, grouped=False, stages=eff_ab, acc_stages=eff_acc)
        nk.launch(
            grid=(n_clusters * 2, 1, 1),
            block=(256, 1, 1),
            args=[tmap_a, tmap_b, scale_a, scale_b, out, int(M), int(N), int(K), int(k_blocks)],
            smem=smem_bytes,
            cluster=(2, 1, 1),
            stream=eff_stream,
        )
        return out

    m_tiles = (M + 63) // 64
    if m_tiles > 65535:
        raise ValueError(f"fp8_blockwise_gemm: m_tiles={m_tiles} exceeds CUDA gridDim.y limit 65535")
    nk = _get_gemm_kernel(eff_target, norm_out, grouped=False)
    nk.launch(
        grid=(n_blocks, m_tiles, 1),
        block=(256, 1, 1),
        args=[a_fp8, scale_a, b_fp8, scale_b, out, int(M), int(N), int(K), int(k_blocks)],
        stream=eff_stream,
    )
    return out


def fp8_blockwise_grouped_gemm(
    a_fp8: Any,
    scale_a: Any,
    b_fp8_experts: Any,
    scale_b_experts: Any,
    expert_offsets: Any,
    *,
    out: Any = None,
    out_dtype: str = "bfloat16",
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Compute ragged MoE grouped FP8 blockwise GEMM over ``[E, N, K]`` experts with ``[E + 1]`` CSR offsets.

    Arguments:
      - ``a_fp8``: ``[M_total, K]`` (``float8_e4m3fn`` or ``uint8``) concatenated routed tokens.
      - ``scale_a``: ``[M_total, K // 128]`` (``float32``) per-token ``1x128`` activation scales.
      - ``b_fp8_experts``: ``[E, N, K]`` (``float8_e4m3fn`` or ``uint8``) stacked expert weights.
      - ``scale_b_experts``: ``[E, N // 128, K // 128]`` (``float32``) per-expert ``128x128`` scales.
      - ``expert_offsets``: ``[E + 1]`` (``int32``) monotonic CSR token offsets ``[0, m_0, ..., M_total]``.
      - ``out``: optional pre-allocated ``[M_total, N]`` output tensor (CUDAGraph-safe even as
        ``expert_offsets`` mutates in-place on GPU without host synchronization).
      - ``backend``: ``"auto"`` (default: 2-CTA ``tcgen05`` on ``sm_100*``/``sm_103*`` for ``M_total >= 1``,
        ``warp_mma`` on ``sm_120*``/``sm_121*``), ``"tcgen05"``, or ``"warp_mma"``.
    """
    if len(a_fp8.shape) != 2 or len(b_fp8_experts.shape) != 3:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm expects a_fp8 [M_total, K] and b_fp8_experts [E, N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8_experts.shape)}"
        )
    M_total, K = (int(v) for v in a_fp8.shape)
    E, N, Kb = (int(v) for v in b_fp8_experts.shape)
    if E <= 0 or N <= 0 or K <= 0 or K != Kb or M_total < 0:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm invalid shapes: a={(M_total, K)}, b={(E, N, Kb)}"
        )
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"fp8_blockwise_grouped_gemm requires N and K divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks = N // 128

    if tuple(int(v) for v in scale_a.shape) != (M_total, k_blocks):
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: scale_a shape {tuple(scale_a.shape)} != {(M_total, k_blocks)}"
        )
    if tuple(int(v) for v in scale_b_experts.shape) != (E, n_blocks, k_blocks):
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: scale_b_experts shape {tuple(scale_b_experts.shape)} != "
            f"{(E, n_blocks, k_blocks)}"
        )
    if len(expert_offsets.shape) != 1 or int(expert_offsets.shape[0]) != E + 1:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: expert_offsets must have shape ({E + 1},), "
            f"got {tuple(expert_offsets.shape)}"
        )

    _check_cuda_tensor("a_fp8", a_fp8, _FP8_VALID_DTYPES, "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("scale_a", scale_a, ("float32",), "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("b_fp8_experts", b_fp8_experts, _FP8_VALID_DTYPES, "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("scale_b_experts", scale_b_experts, ("float32",), "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("expert_offsets", expert_offsets, ("int32",), "fp8_blockwise_grouped_gemm")
    if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8_experts.data_ptr()) % 16) != 0:
        raise ValueError(
            "fp8_blockwise_grouped_gemm: a_fp8 and b_fp8_experts pointers must be 16-byte aligned"
        )

    norm_out = dtype_name(out_dtype if out is None else out)
    if norm_out not in ("bfloat16", "float32"):
        raise TypeError(
            f"fp8_blockwise_grouped_gemm: out_dtype must be 'bfloat16' or 'float32', got {norm_out!r}"
        )

    eff_target = str(resolve_target(target))
    eff_backend = _select_blockwise_backend(
        backend, eff_target, grouped=True, m=M_total, num_experts=E, fn_name="fp8_blockwise_grouped_gemm"
    )

    if out is None:
        out = alloc_like(scale_a, (M_total, N), dtype=norm_out)
    else:
        if tuple(int(v) for v in out.shape) != (M_total, N):
            raise ValueError(f"fp8_blockwise_grouped_gemm: out shape {tuple(out.shape)} != {(M_total, N)}")
        _check_cuda_tensor("out", out, (norm_out,), "fp8_blockwise_grouped_gemm")
        if M_total > 0 and (int(out.data_ptr()) % 16) != 0:
            raise ValueError("fp8_blockwise_grouped_gemm: out pointer must be 16-byte aligned")

    if M_total == 0:
        return out

    eff_stream = resolve_stream(ref=a_fp8, stream=stream)
    if eff_backend == "tcgen05":
        tmap_a = encode_tma_2d_u8(a_fp8, box_m=128, box_n=128, swizzle="128b")
        tmap_b = encode_tma_3d_u8(b_fp8_experts, box_d0=128, box_d1=64, box_d2=1, swizzle="128b")
        if _capture.depth:
            _capture.keep(a_fp8, b_fp8_experts)
        eff_ab = BLOCKWISE_DEFAULT_STAGES if ab_stages is None else int(ab_stages)
        eff_acc = BLOCKWISE_DEFAULT_ACC_STAGES if acc_stages is None else int(acc_stages)
        smem_bytes = tcgen05_blockwise_fp8_smem_bytes(stages=eff_ab, grouped=True)
        max_tiles = (((M_total + 255) // 256) + E) * n_blocks
        n_clusters = max(1, min(max_tiles, _max_2cta_clusters(smem_bytes)))
        nk = _get_tcgen05_gemm_kernel(eff_target, norm_out, grouped=True, stages=eff_ab, acc_stages=eff_acc)
        nk.launch(
            grid=(n_clusters * 2, 1, 1),
            block=(256, 1, 1),
            args=[
                tmap_a,
                tmap_b,
                scale_a,
                scale_b_experts,
                out,
                expert_offsets,
                int(E),
                int(M_total),
                int(N),
                int(K),
                int(k_blocks),
            ],
            smem=smem_bytes,
            cluster=(2, 1, 1),
            stream=eff_stream,
        )
        return out

    # Tight upper bound on total 64-row tiles across E experts (depends only on static M_total and E -> CUDAGraph-safe!)
    max_m_tiles = (M_total + 63) // 64 + E
    if max_m_tiles > 65535:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: max_m_tiles={max_m_tiles} exceeds CUDA gridDim.y limit 65535"
        )
    nk = _get_gemm_kernel(eff_target, norm_out, grouped=True)
    nk.launch(
        grid=(n_blocks, max_m_tiles, 1),
        block=(256, 1, 1),
        args=[
            a_fp8,
            scale_a,
            b_fp8_experts,
            scale_b_experts,
            out,
            expert_offsets,
            int(E),
            int(M_total),
            int(N),
            int(K),
            int(k_blocks),
        ],
        stream=eff_stream,
    )
    return out
