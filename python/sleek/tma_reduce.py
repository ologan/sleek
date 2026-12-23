# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Hardware TMA Reduce-Store (``cp.reduce.async.bulk.*.add``) & Scatter/dBias Reducers.

Implements reusable PTX 9.4/8.8 hardware TMA bulk-atomic reduction primitives verified with ``0 B``
local-memory stack spills and ``sleek_ptx.fence_lint == "pass"`` across ``sm_120a``, ``sm_100f``, and ``sm_103f``:

  - ``emit_ptx_tma_reduce_1d_f32(...)`` / ``emit_ptx_tma_reduce_1d_bf16(...)``:
    reusable 1-D ``cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.{f32,bf16}`` PTX emitters
    paired with ``fence.proxy.async.shared::cta``, ``cp.async.bulk.commit_group``, and
    ``cp.async.bulk.wait_group.read 0``.
  - ``emit_ptx_tma_reduce_2d_f32(...)``:
    reusable 2-D tiled ``cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group`` PTX emitter.
  - ``encode_tma_2d_f32(...)``:
    thread-safe cached 128-byte ``CUtensorMap`` descriptor builder via ``libcuda.so.1::cuTensorMapEncodeTiled``
    (zero ``cuda-python`` or PyTorch dependencies; safe for ``CUDAGraph`` capture).
  - ``tma_reduce_add_rows(src_tiles, dst, *, tile_indices=None, use_2d_tmap=False, ...)``:
    4 KiB-burst hardware TMA bulk-atomic reduction over ``[G, M, N]`` (or ``[G, N]``) into ``[M, N]`` (or ``[N]``)
    FP32, supporting split-K GEMM partial reductions, ``dBias`` reductions, and indexed scatter-add.
  - ``atomic_reduce_add_rows_baseline(...)``:
    apples-to-apples pure-PTX scalar ``red.global.add.f32`` baseline with ``0 B`` spills.
"""
from __future__ import annotations

from typing import Any

from . import _capture
from .ptx import (
    _TMAP_CACHE as _TMAP_CACHE,
    NativeKernel,
    compile_ptx_to_cubin,
    dtype_name,
    encode_tma_2d_f32,
    encode_tma_2d_u8,
    encode_tma_3d_u8,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "atomic_reduce_add_rows_baseline",
    "atomic_reduce_baseline_ptx",
    "emit_ptx_tma_reduce_1d_bf16",
    "emit_ptx_tma_reduce_1d_f32",
    "emit_ptx_tma_reduce_2d_f32",
    "encode_tma_2d_f32",
    "encode_tma_2d_u8",
    "encode_tma_3d_u8",
    "tma_reduce_1d_ptx",
    "tma_reduce_2d_ptx",
    "tma_reduce_add_rows",
]

_MAX_GRID_X = 2_147_483_647
_MAX_GRID_YZ = 65535


def _validate_grid(grid_x: int, grid_y: int, grid_z: int, fn_name: str) -> None:
    if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_YZ or grid_z > _MAX_GRID_YZ:
        raise ValueError(
            f"{fn_name}: launch grid ({grid_x}, {grid_y}, {grid_z}) exceeds CUDA limits "
            f"({_MAX_GRID_X}, {_MAX_GRID_YZ}, {_MAX_GRID_YZ})"
        )


# ---------------------------------------------------------------------------
# 1. Reusable PTX Emitter Helpers for Hardware TMA Reduce-Store
# ---------------------------------------------------------------------------


def emit_ptx_tma_reduce_1d_f32(
    dst_ptr_reg: str,
    smem_ptr_reg: str,
    nbytes: str | int,
    *,
    pred_reg: str | None = "%p_t0",
    noftz: bool = True,
    include_fence: bool = True,
    commit_and_wait: bool = True,
    indent: str = "    ",
) -> list[str]:
    """Emit 1-D hardware TMA bulk-atomic FP32 add from ``shared::cta`` to ``global``.

    Emits ``fence.proxy.async.shared::cta`` (making generic SMEM writes visible to the async TMA proxy),
    followed by ``cp.reduce.async.bulk.global.shared::cta.bulk_group.add{.noftz}.f32`` and optional
    ``cp.async.bulk.commit_group`` + ``cp.async.bulk.wait_group.read 0``.
    Note: ``noftz=True`` requires PTX ``.version 9.4`` (supported by ``ptxas 13.5`` on ``sm_120a``/``sm_100f``/``sm_103f``).
    """
    guard = f"@{pred_reg} " if pred_reg else ""
    ftz_mod = ".noftz" if noftz else ""
    lines: list[str] = []
    if include_fence:
        lines.append(f"{indent}fence.proxy.async.shared::cta;")
    lines.append(
        f"{indent}{guard}cp.reduce.async.bulk.global.shared::cta.bulk_group.add{ftz_mod}.f32 "
        f"[{dst_ptr_reg}], [{smem_ptr_reg}], {nbytes};"
    )
    if commit_and_wait:
        lines.append(f"{indent}{guard}cp.async.bulk.commit_group;")
        lines.append(f"{indent}{guard}cp.async.bulk.wait_group.read 0;")
    return lines


def emit_ptx_tma_reduce_1d_bf16(
    dst_ptr_reg: str,
    smem_ptr_reg: str,
    nbytes: str | int,
    *,
    pred_reg: str | None = "%p_t0",
    include_fence: bool = True,
    commit_and_wait: bool = True,
    indent: str = "    ",
) -> list[str]:
    """Emit 1-D hardware TMA bulk-atomic BF16 add (``.noftz.bf16``) from ``shared::cta`` to ``global``."""
    guard = f"@{pred_reg} " if pred_reg else ""
    lines: list[str] = []
    if include_fence:
        lines.append(f"{indent}fence.proxy.async.shared::cta;")
    lines.append(
        f"{indent}{guard}cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16 "
        f"[{dst_ptr_reg}], [{smem_ptr_reg}], {nbytes};"
    )
    if commit_and_wait:
        lines.append(f"{indent}{guard}cp.async.bulk.commit_group;")
        lines.append(f"{indent}{guard}cp.async.bulk.wait_group.read 0;")
    return lines


def emit_ptx_tma_reduce_2d_f32(
    tmap_reg: str,
    smem_ptr_reg: str,
    coord_x_reg: str,
    coord_y_reg: str,
    *,
    pred_reg: str | None = "%p_t0",
    include_fence: bool = True,
    commit_and_wait: bool = True,
    indent: str = "    ",
) -> list[str]:
    """Emit 2-D tiled hardware TMA tensor atomic FP32 add from ``shared::cta`` to ``global`` via ``CUtensorMap``."""
    guard = f"@{pred_reg} " if pred_reg else ""
    lines: list[str] = []
    if include_fence:
        lines.append(f"{indent}fence.proxy.async.shared::cta;")
    lines.append(
        f"{indent}{guard}cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group "
        f"[{tmap_reg}, {{{coord_x_reg}, {coord_y_reg}}}], [{smem_ptr_reg}];"
    )
    if commit_and_wait:
        lines.append(f"{indent}{guard}cp.async.bulk.commit_group;")
        lines.append(f"{indent}{guard}cp.async.bulk.wait_group.read 0;")
    return lines


# ---------------------------------------------------------------------------
# 2. Pure-PTX Zero-Spill 4 KiB-Burst TMA Reduce-Add Kernels (1-D, 2-D, Indexed) & Baseline
# ---------------------------------------------------------------------------


def tma_reduce_1d_ptx(
    target: str,
    *,
    tile_n: int = 1024,
    indexed: bool = False,
    noftz: bool = True,
    include_fence: bool = True,
) -> str:
    """Emit pure-PTX 9.4/8.8 zero-spill 1-D TMA bulk load + hardware TMA reduce-add kernel (``v4.f32``).

    With ``tile_n=1024`` (256 threads x 4 floats = 4 KiB per TMA burst), amortizes barrier/TMA issue
    latency over 4 KiB transactions. Passes ``sleek_ptx.fence_lint`` (``PASS`` when ``include_fence=True``;
    ``FAIL`` negative control when ``include_fence=False``).
    """
    if tile_n not in (256, 1024):
        raise ValueError(f"tma_reduce_1d_ptx: tile_n must be 256 or 1024, got {tile_n}")
    ptx_ver = "9.4" if noftz else "8.8"
    mode = "idx" if indexed else "dense"
    ftz_tag = "noftz" if noftz else "ftz"
    entry_name = f"sleek_tma_reduce_1d_{mode}_{ftz_tag}_tn{tile_n}"
    tile_bytes = tile_n * 4
    vec4 = tile_n == 1024
    lane_shift = 4 if vec4 else 2
    valid_check = "shr.u32 %r_vthreads, %r_valid, 2;" if vec4 else "mov.u32 %r_vthreads, %r_valid;"
    fence_line = "    fence.proxy.async.shared::cta;" if include_fence else ""
    tma_red_lines = "\n".join(
        emit_ptx_tma_reduce_1d_f32(
            "%rd_dst",
            "%r_sout",
            "%r_copy_bytes",
            pred_reg="%p_t0",
            noftz=noftz,
            include_fence=include_fence,
            commit_and_wait=True,
        )
    )

    if vec4:
        acc_regs = "    .reg .f32 %fa0, %fa1, %fa2, %fa3, %fv0, %fv1, %fv2, %fv3;"
        zero_acc = """    mov.f32 %fa0, 0f00000000;
    mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000;
    mov.f32 %fa3, 0f00000000;"""
        ld_accum = """    mov.f32 %fv0, 0f00000000;
    mov.f32 %fv1, 0f00000000;
    mov.f32 %fv2, 0f00000000;
    mov.f32 %fv3, 0f00000000;
    @%p_inb ld.shared.v4.f32 {%fv0, %fv1, %fv2, %fv3}, [%r_sin_t];
    add.f32 %fa0, %fa0, %fv0;
    add.f32 %fa1, %fa1, %fv1;
    add.f32 %fa2, %fa2, %fv2;
    add.f32 %fa3, %fa3, %fv3;"""
        st_acc = "    @%p_inb st.shared.v4.f32 [%r_sout_t], {%fa0, %fa1, %fa2, %fa3};"
        idx_copy = """    @%p_inb ld.shared.v4.f32 {%fv0, %fv1, %fv2, %fv3}, [%r_sin_t];
    @%p_inb st.shared.v4.f32 [%r_sout_t], {%fv0, %fv1, %fv2, %fv3};"""
    else:
        acc_regs = "    .reg .f32 %fa0, %fv0;"
        zero_acc = "    mov.f32 %fa0, 0f00000000;"
        ld_accum = """    mov.f32 %fv0, 0f00000000;
    @%p_inb ld.shared.f32 %fv0, [%r_sin_t];
    add.f32 %fa0, %fa0, %fv0;"""
        st_acc = "    @%p_inb st.shared.f32 [%r_sout_t], %fa0;"
        idx_copy = """    @%p_inb ld.shared.f32 %fv0, [%r_sin_t];
    @%p_inb st.shared.f32 [%r_sout_t], %fv0;"""

    if not indexed:
        return f"""
.version {ptx_ver}
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_row_map,
    .param .u32 p_g,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_g_chunk,
    .param .u32 p_m_dst
) {{
    .shared .align 128 .b8 s_in[{tile_bytes}];
    .shared .align 128 .b8 s_out[{tile_bytes}];
    .shared .align 8 .u64 mbar[1];

    .reg .pred %p_t0, %p_inb, %p_has_map, %p_skip, %p_oob, %p_done, %p_loop;
    .reg .s32 %s_drow;
    .reg .u32 %r_nt, %r_m, %r_gb, %r_tid, %r_G, %r_M, %r_N, %r_gc, %r_M_dst;
    .reg .u32 %r_nbase, %r_rem, %r_valid, %r_vthreads, %r_copy_bytes, %r_drow;
    .reg .u32 %r_g0, %r_g1, %r_g, %r_phase;
    .reg .u32 %r_sin, %r_sout, %r_mbar, %r_sin_t, %r_sout_t, %r_tmp;
    .reg .u64 %rd_src_base, %rd_dst_base, %rd_map, %rd_src, %rd_dst, %rd_gstride, %rd_m_off, %rd_tmp;
{acc_regs}

    mov.u32 %r_m, %ctaid.x;
    mov.u32 %r_nt, %ctaid.y;
    mov.u32 %r_gb, %ctaid.z;
    mov.u32 %r_tid, %tid.x;

    ld.param.u64 %rd_src_base, [p_src];
    ld.param.u64 %rd_dst_base, [p_dst];
    ld.param.u64 %rd_map, [p_row_map];
    ld.param.u32 %r_G, [p_g];
    ld.param.u32 %r_M, [p_m];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_gc, [p_g_chunk];
    ld.param.u32 %r_M_dst, [p_m_dst];

    mov.u32 %r_drow, %r_m;
    setp.ne.u64 %p_has_map, %rd_map, 0;
    @!%p_has_map bra HAVE_DROW;
    mul.wide.u32 %rd_tmp, %r_m, 4;
    add.u64 %rd_tmp, %rd_map, %rd_tmp;
    ld.global.s32 %s_drow, [%rd_tmp];
    setp.lt.s32 %p_skip, %s_drow, 0;
    @%p_skip bra EXIT;
    mov.b32 %r_drow, %s_drow;
HAVE_DROW:
    setp.ge.u32 %p_oob, %r_drow, %r_M_dst;
    @%p_oob bra EXIT;

    mul.lo.u32 %r_g0, %r_gb, %r_gc;
    setp.ge.u32 %p_skip, %r_g0, %r_G;
    @%p_skip bra EXIT;
    add.u32 %r_g1, %r_g0, %r_gc;
    min.u32 %r_g1, %r_g1, %r_G;

    mul.lo.u32 %r_nbase, %r_nt, {tile_n};
    sub.u32 %r_rem, %r_N, %r_nbase;
    min.u32 %r_valid, %r_rem, {tile_n};
    shl.b32 %r_copy_bytes, %r_valid, 2;
    {valid_check}

    setp.eq.u32 %p_t0, %r_tid, 0;
    setp.lt.u32 %p_inb, %r_tid, %r_vthreads;

    mov.u32 %r_sin, s_in;
    mov.u32 %r_sout, s_out;
    mov.u32 %r_mbar, mbar;
    shl.b32 %r_tmp, %r_tid, {lane_shift};
    add.u32 %r_sin_t, %r_sin, %r_tmp;
    add.u32 %r_sout_t, %r_sout, %r_tmp;

    @%p_t0 mbarrier.init.shared::cta.b64 [%r_mbar], 1;
    bar.sync 0;
{fence_line}

    mul.wide.u32 %rd_gstride, %r_M, %r_N;
    shl.b64 %rd_gstride, %rd_gstride, 2;
    mul.wide.u32 %rd_m_off, %r_m, %r_N;
    cvt.u64.u32 %rd_tmp, %r_nbase;
    add.u64 %rd_m_off, %rd_m_off, %rd_tmp;
    shl.b64 %rd_m_off, %rd_m_off, 2;

    cvt.u64.u32 %rd_tmp, %r_g0;
    mul.lo.u64 %rd_src, %rd_tmp, %rd_gstride;
    add.u64 %rd_src, %rd_src, %rd_m_off;
    add.u64 %rd_src, %rd_src_base, %rd_src;

{zero_acc}
    mov.u32 %r_g, %r_g0;
    mov.u32 %r_phase, 0;

G_LOOP:
    @%p_t0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_mbar], %r_copy_bytes;
    @%p_t0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r_sin], [%rd_src], %r_copy_bytes, [%r_mbar];
WAIT_LOAD:
    mbarrier.try_wait.parity.shared::cta.b64 %p_done, [%r_mbar], %r_phase;
    @!%p_done bra WAIT_LOAD;
    xor.b32 %r_phase, %r_phase, 1;

{ld_accum}
    bar.sync 0;
{fence_line}

    add.u64 %rd_src, %rd_src, %rd_gstride;
    add.u32 %r_g, %r_g, 1;
    setp.lt.u32 %p_loop, %r_g, %r_g1;
    @%p_loop bra G_LOOP;

{st_acc}
    bar.sync 0;

    mul.wide.u32 %rd_dst, %r_drow, %r_N;
    cvt.u64.u32 %rd_tmp, %r_nbase;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    shl.b64 %rd_dst, %rd_dst, 2;
    add.u64 %rd_dst, %rd_dst_base, %rd_dst;

{tma_red_lines}

EXIT:
    ret;
}}
"""

    return f"""
.version {ptx_ver}
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_indices,
    .param .u32 p_r,
    .param .u32 p_n,
    .param .u32 p_r_chunk,
    .param .u32 p_m_dst
) {{
    .shared .align 128 .b8 s_in[{tile_bytes}];
    .shared .align 128 .b8 s_out[{tile_bytes}];
    .shared .align 8 .u64 mbar[1];

    .reg .pred %p_t0, %p_inb, %p_skip, %p_oob, %p_done, %p_loop;
    .reg .s32 %s_drow;
    .reg .u32 %r_nt, %r_rb, %r_tid, %r_R, %r_N, %r_rc, %r_M_dst;
    .reg .u32 %r_nbase, %r_rem, %r_valid, %r_vthreads, %r_copy_bytes;
    .reg .u32 %r_r0, %r_r1, %r_r, %r_drow, %r_phase;
    .reg .u32 %r_sin, %r_sout, %r_mbar, %r_sin_t, %r_sout_t, %r_tmp;
    .reg .u64 %rd_src_base, %rd_dst_base, %rd_idx_base, %rd_src, %rd_dst, %rd_tmp;
{acc_regs}

    mov.u32 %r_rb, %ctaid.x;
    mov.u32 %r_nt, %ctaid.y;
    mov.u32 %r_tid, %tid.x;

    ld.param.u64 %rd_src_base, [p_src];
    ld.param.u64 %rd_dst_base, [p_dst];
    ld.param.u64 %rd_idx_base, [p_indices];
    ld.param.u32 %r_R, [p_r];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_rc, [p_r_chunk];
    ld.param.u32 %r_M_dst, [p_m_dst];

    mul.lo.u32 %r_r0, %r_rb, %r_rc;
    setp.ge.u32 %p_skip, %r_r0, %r_R;
    @%p_skip bra EXIT;
    add.u32 %r_r1, %r_r0, %r_rc;
    min.u32 %r_r1, %r_r1, %r_R;

    mul.lo.u32 %r_nbase, %r_nt, {tile_n};
    sub.u32 %r_rem, %r_N, %r_nbase;
    min.u32 %r_valid, %r_rem, {tile_n};
    shl.b32 %r_copy_bytes, %r_valid, 2;
    {valid_check}

    setp.eq.u32 %p_t0, %r_tid, 0;
    setp.lt.u32 %p_inb, %r_tid, %r_vthreads;

    mov.u32 %r_sin, s_in;
    mov.u32 %r_sout, s_out;
    mov.u32 %r_mbar, mbar;
    shl.b32 %r_tmp, %r_tid, {lane_shift};
    add.u32 %r_sin_t, %r_sin, %r_tmp;
    add.u32 %r_sout_t, %r_sout, %r_tmp;

    @%p_t0 mbarrier.init.shared::cta.b64 [%r_mbar], 1;
    bar.sync 0;
{fence_line}

    mov.u32 %r_r, %r_r0;
    mov.u32 %r_phase, 0;

R_LOOP:
    mul.wide.u32 %rd_tmp, %r_r, 4;
    add.u64 %rd_tmp, %rd_idx_base, %rd_tmp;
    ld.global.s32 %s_drow, [%rd_tmp];
    setp.lt.s32 %p_skip, %s_drow, 0;
    @%p_skip bra NEXT_R;
    mov.b32 %r_drow, %s_drow;
    setp.ge.u32 %p_oob, %r_drow, %r_M_dst;
    @%p_oob bra NEXT_R;

    mul.wide.u32 %rd_src, %r_r, %r_N;
    cvt.u64.u32 %rd_tmp, %r_nbase;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    shl.b64 %rd_src, %rd_src, 2;
    add.u64 %rd_src, %rd_src_base, %rd_src;

    @%p_t0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_mbar], %r_copy_bytes;
    @%p_t0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%r_sin], [%rd_src], %r_copy_bytes, [%r_mbar];
WAIT_LOAD:
    mbarrier.try_wait.parity.shared::cta.b64 %p_done, [%r_mbar], %r_phase;
    @!%p_done bra WAIT_LOAD;
    xor.b32 %r_phase, %r_phase, 1;

{idx_copy}
    bar.sync 0;

    mul.wide.u32 %rd_dst, %r_drow, %r_N;
    cvt.u64.u32 %rd_tmp, %r_nbase;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    shl.b64 %rd_dst, %rd_dst, 2;
    add.u64 %rd_dst, %rd_dst_base, %rd_dst;

{tma_red_lines}
    bar.sync 0;

NEXT_R:
    add.u32 %r_r, %r_r, 1;
    setp.lt.u32 %p_loop, %r_r, %r_r1;
    @%p_loop bra R_LOOP;

EXIT:
    ret;
}}
"""


def tma_reduce_2d_ptx(
    target: str,
    *,
    box_m: int = 8,
    box_n: int = 128,
    include_fence: bool = True,
) -> str:
    """Emit pure-PTX 8.8 zero-spill 2-D tiled TMA tensor reduce-add kernel (``box_m=8, box_n=128`` = 4 KiB).

    256 threads each accumulate 1 ``v4.f32`` (4 floats: ``row = tid >> 5``, ``col4 = tid & 31``) across
    ``g_chunk`` groups, then issue ONE hardware 4 KiB ``cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile``.
    Passes ``sleek_ptx.fence_lint`` (``PASS`` when ``include_fence=True``; ``FAIL`` when ``False``).
    """
    if box_m != 8 or box_n != 128:
        raise ValueError(f"tma_reduce_2d_ptx currently supports box_m=8, box_n=128, got {(box_m, box_n)}")
    entry_name = f"sleek_tma_reduce_2d_f32_bm{box_m}_bn{box_n}"
    tile_bytes = box_m * box_n * 4  # 4096 B
    row_stride_smem = box_n * 4  # 512 B
    fence_line = "    fence.proxy.async.shared::cta;" if include_fence else ""

    row_loads: list[str] = []
    for r in range(box_m):
        s_dst = f"%r_sin_{r}"
        row_loads.extend(
            [
                f"    add.u32 %r_mr, %r_mbase, {r};",
                "    min.u32 %r_mr, %r_mr, %r_mlast;",
                "    mul.wide.u32 %rd_tmp, %r_mr, %r_N;",
                "    add.u64 %rd_src, %rd_gbase, %rd_tmp;",
                "    cvt.u64.u32 %rd_tmp, %r_nbase;",
                "    add.u64 %rd_src, %rd_src, %rd_tmp;",
                "    shl.b64 %rd_src, %rd_src, 2;",
                "    add.u64 %rd_src, %rd_src_base, %rd_src;",
                f"    @%p_t0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [{s_dst}], [%rd_src], %r_row_bytes, [%r_mbar];",
            ]
        )
    s_in_regs = ", ".join(f"%r_sin_{r}" for r in range(box_m))
    s_in_init = "\n".join(
        f"    add.u32 %r_sin_{r}, %r_sin, {r * row_stride_smem};" if r else "    mov.u32 %r_sin_0, %r_sin;"
        for r in range(box_m)
    )
    tma_2d_lines = "\n".join(
        emit_ptx_tma_reduce_2d_f32(
            "%rd_tmap",
            "%r_sout",
            "%r_nbase",
            "%r_mbase",
            pred_reg="%p_t0",
            include_fence=include_fence,
            commit_and_wait=True,
        )
    )

    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_src,
    .param .align 64 .b8 p_tmap[128],
    .param .u32 p_g,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_g_chunk
) {{
    .shared .align 128 .b8 s_in[{tile_bytes}];
    .shared .align 128 .b8 s_out[{tile_bytes}];
    .shared .align 8 .u64 mbar[1];

    .reg .pred %p_t0, %p_inb_c, %p_inb_r, %p_skip, %p_done, %p_loop;
    .reg .u32 %r_nt, %r_mt, %r_gb, %r_tid, %r_G, %r_M, %r_N, %r_gc, %r_mlast;
    .reg .u32 %r_nbase, %r_mbase, %r_rem, %r_valid_n, %r_valid_v4, %r_row_bytes, %r_rb2, %r_rb4, %r_tot_bytes;
    .reg .u32 %r_g0, %r_g1, %r_g, %r_phase, %r_mr, %r_tr, %r_tc4;
    .reg .u32 %r_sin, %r_sout, %r_mbar, %r_sin_t, %r_sout_t, %r_tmp;
    .reg .u32 {s_in_regs};
    .reg .u64 %rd_src_base, %rd_tmap, %rd_gstride, %rd_gbase, %rd_src, %rd_tmp;
    .reg .f32 %fa0, %fa1, %fa2, %fa3, %fv0, %fv1, %fv2, %fv3;

    mov.u32 %r_mt, %ctaid.x;
    mov.u32 %r_nt, %ctaid.y;
    mov.u32 %r_gb, %ctaid.z;
    mov.u32 %r_tid, %tid.x;

    ld.param.u64 %rd_src_base, [p_src];
    cvta.param.u64 %rd_tmap, p_tmap;
    ld.param.u32 %r_G, [p_g];
    ld.param.u32 %r_M, [p_m];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_gc, [p_g_chunk];

    mul.lo.u32 %r_g0, %r_gb, %r_gc;
    setp.ge.u32 %p_skip, %r_g0, %r_G;
    @%p_skip bra EXIT;
    add.u32 %r_g1, %r_g0, %r_gc;
    min.u32 %r_g1, %r_g1, %r_G;

    sub.u32 %r_mlast, %r_M, 1;
    shl.b32 %r_nbase, %r_nt, 7;
    shl.b32 %r_mbase, %r_mt, 3;
    sub.u32 %r_rem, %r_N, %r_nbase;
    min.u32 %r_valid_n, %r_rem, 128;
    shr.u32 %r_valid_v4, %r_valid_n, 2;
    shl.b32 %r_row_bytes, %r_valid_n, 2;
    // Exact 8 * %r_row_bytes via additions so sleek-ptx _counts proves expect_tx == sum(deliver)
    add.u32 %r_rb2, %r_row_bytes, %r_row_bytes;
    add.u32 %r_rb4, %r_rb2, %r_rb2;
    add.u32 %r_tot_bytes, %r_rb4, %r_rb4;

    // 256 threads cover 8x128 tile via v4.f32: row = tid >> 5 (0..7), col_vec4 = tid & 31 (0..31)
    shr.u32 %r_tr, %r_tid, 5;
    and.b32 %r_tc4, %r_tid, 31;

    setp.eq.u32 %p_t0, %r_tid, 0;
    setp.lt.u32 %p_inb_c, %r_tc4, %r_valid_v4;
    add.u32 %r_tmp, %r_mbase, %r_tr;
    setp.lt.u32 %p_inb_r, %r_tmp, %r_M;
    and.pred %p_inb_r, %p_inb_r, %p_inb_c;

    mov.u32 %r_sin, s_in;
    mov.u32 %r_sout, s_out;
    mov.u32 %r_mbar, mbar;
{s_in_init}

    shl.b32 %r_tmp, %r_tid, 4;
    add.u32 %r_sin_t, %r_sin, %r_tmp;
    add.u32 %r_sout_t, %r_sout, %r_tmp;

    @%p_t0 mbarrier.init.shared::cta.b64 [%r_mbar], 1;
    bar.sync 0;
{fence_line}

    mul.wide.u32 %rd_gstride, %r_M, %r_N;
    cvt.u64.u32 %rd_tmp, %r_g0;
    mul.lo.u64 %rd_gbase, %rd_tmp, %rd_gstride;

    mov.f32 %fa0, 0f00000000;
    mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000;
    mov.f32 %fa3, 0f00000000;
    mov.u32 %r_g, %r_g0;
    mov.u32 %r_phase, 0;

G_LOOP:
    @%p_t0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [%r_mbar], %r_tot_bytes;
{chr(10).join(row_loads)}
WAIT_LOAD:
    mbarrier.try_wait.parity.shared::cta.b64 %p_done, [%r_mbar], %r_phase;
    @!%p_done bra WAIT_LOAD;
    xor.b32 %r_phase, %r_phase, 1;

    mov.f32 %fv0, 0f00000000;
    mov.f32 %fv1, 0f00000000;
    mov.f32 %fv2, 0f00000000;
    mov.f32 %fv3, 0f00000000;
    @%p_inb_r ld.shared.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%r_sin_t];
    add.f32 %fa0, %fa0, %fv0;
    add.f32 %fa1, %fa1, %fv1;
    add.f32 %fa2, %fa2, %fv2;
    add.f32 %fa3, %fa3, %fv3;
    bar.sync 0;
{fence_line}

    add.u64 %rd_gbase, %rd_gbase, %rd_gstride;
    add.u32 %r_g, %r_g, 1;
    setp.lt.u32 %p_loop, %r_g, %r_g1;
    @%p_loop bra G_LOOP;

    st.shared.v4.f32 [%r_sout_t], {{%fa0, %fa1, %fa2, %fa3}};
    bar.sync 0;

{tma_2d_lines}

EXIT:
    ret;
}}
"""


def atomic_reduce_baseline_ptx(target: str, *, indexed: bool = False) -> str:
    """Emit clean zero-spill scalar ``red.global.add.f32`` baseline kernel for head-to-head comparison."""
    mode = "idx" if indexed else "dense"
    entry_name = f"sleek_atomic_reduce_baseline_{mode}_f32"
    if not indexed:
        return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_row_map,
    .param .u32 p_g,
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_g_chunk,
    .param .u32 p_m_dst
) {{
    .reg .pred %p_has_map, %p_skip, %p_oob, %p_inb, %p_loop;
    .reg .s32 %s_drow;
    .reg .u32 %r_nt, %r_m, %r_gb, %r_tid, %r_col, %r_G, %r_M, %r_N, %r_gc, %r_M_dst, %r_drow;
    .reg .u32 %r_g0, %r_g1, %r_g;
    .reg .u64 %rd_src_base, %rd_dst_base, %rd_map, %rd_src, %rd_dst, %rd_gstride, %rd_tmp;
    .reg .f32 %f_acc, %f_val;

    mov.u32 %r_m, %ctaid.x;
    mov.u32 %r_nt, %ctaid.y;
    mov.u32 %r_gb, %ctaid.z;
    mov.u32 %r_tid, %tid.x;

    ld.param.u64 %rd_src_base, [p_src];
    ld.param.u64 %rd_dst_base, [p_dst];
    ld.param.u64 %rd_map, [p_row_map];
    ld.param.u32 %r_G, [p_g];
    ld.param.u32 %r_M, [p_m];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_gc, [p_g_chunk];
    ld.param.u32 %r_M_dst, [p_m_dst];

    shl.b32 %r_col, %r_nt, 8;
    add.u32 %r_col, %r_col, %r_tid;
    setp.lt.u32 %p_inb, %r_col, %r_N;
    @!%p_inb bra EXIT;

    mov.u32 %r_drow, %r_m;
    setp.ne.u64 %p_has_map, %rd_map, 0;
    @!%p_has_map bra HAVE_DROW;
    mul.wide.u32 %rd_tmp, %r_m, 4;
    add.u64 %rd_tmp, %rd_map, %rd_tmp;
    ld.global.s32 %s_drow, [%rd_tmp];
    setp.lt.s32 %p_skip, %s_drow, 0;
    @%p_skip bra EXIT;
    mov.b32 %r_drow, %s_drow;
HAVE_DROW:
    setp.ge.u32 %p_oob, %r_drow, %r_M_dst;
    @%p_oob bra EXIT;

    mul.lo.u32 %r_g0, %r_gb, %r_gc;
    setp.ge.u32 %p_skip, %r_g0, %r_G;
    @%p_skip bra EXIT;
    add.u32 %r_g1, %r_g0, %r_gc;
    min.u32 %r_g1, %r_g1, %r_G;

    mul.wide.u32 %rd_gstride, %r_M, %r_N;
    shl.b64 %rd_gstride, %rd_gstride, 2;
    cvt.u64.u32 %rd_tmp, %r_g0;
    mul.lo.u64 %rd_src, %rd_tmp, %rd_gstride;
    mul.wide.u32 %rd_tmp, %r_m, %r_N;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    mul.wide.u32 %rd_tmp, %r_col, 4;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    add.u64 %rd_src, %rd_src_base, %rd_src;

    mov.f32 %f_acc, 0f00000000;
    mov.u32 %r_g, %r_g0;
G_LOOP:
    ld.global.f32 %f_val, [%rd_src];
    add.f32 %f_acc, %f_acc, %f_val;
    add.u64 %rd_src, %rd_src, %rd_gstride;
    add.u32 %r_g, %r_g, 1;
    setp.lt.u32 %p_loop, %r_g, %r_g1;
    @%p_loop bra G_LOOP;

    mul.wide.u32 %rd_dst, %r_drow, %r_N;
    cvt.u64.u32 %rd_tmp, %r_col;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    shl.b64 %rd_dst, %rd_dst, 2;
    add.u64 %rd_dst, %rd_dst_base, %rd_dst;
    red.global.add.f32 [%rd_dst], %f_acc;
EXIT:
    ret;
}}
"""
    return f"""
.version 8.8
.target {target}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_indices,
    .param .u32 p_r,
    .param .u32 p_n,
    .param .u32 p_r_chunk,
    .param .u32 p_m_dst
) {{
    .reg .pred %p_inb, %p_skip, %p_oob, %p_loop;
    .reg .s32 %s_drow;
    .reg .u32 %r_nt, %r_rb, %r_tid, %r_col, %r_R, %r_N, %r_rc, %r_M_dst, %r_r0, %r_r1, %r_r, %r_drow;
    .reg .u64 %rd_src_base, %rd_dst_base, %rd_idx_base, %rd_src, %rd_dst, %rd_tmp;
    .reg .f32 %f_val;

    mov.u32 %r_rb, %ctaid.x;
    mov.u32 %r_nt, %ctaid.y;
    mov.u32 %r_tid, %tid.x;

    ld.param.u64 %rd_src_base, [p_src];
    ld.param.u64 %rd_dst_base, [p_dst];
    ld.param.u64 %rd_idx_base, [p_indices];
    ld.param.u32 %r_R, [p_r];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_rc, [p_r_chunk];
    ld.param.u32 %r_M_dst, [p_m_dst];

    shl.b32 %r_col, %r_nt, 8;
    add.u32 %r_col, %r_col, %r_tid;
    setp.lt.u32 %p_inb, %r_col, %r_N;
    @!%p_inb bra EXIT;

    mul.lo.u32 %r_r0, %r_rb, %r_rc;
    setp.ge.u32 %p_skip, %r_r0, %r_R;
    @%p_skip bra EXIT;
    add.u32 %r_r1, %r_r0, %r_rc;
    min.u32 %r_r1, %r_r1, %r_R;

    mov.u32 %r_r, %r_r0;
R_LOOP:
    mul.wide.u32 %rd_tmp, %r_r, 4;
    add.u64 %rd_tmp, %rd_idx_base, %rd_tmp;
    ld.global.s32 %s_drow, [%rd_tmp];
    setp.lt.s32 %p_skip, %s_drow, 0;
    @%p_skip bra NEXT_R;
    mov.b32 %r_drow, %s_drow;
    setp.ge.u32 %p_oob, %r_drow, %r_M_dst;
    @%p_oob bra NEXT_R;

    mul.wide.u32 %rd_src, %r_r, %r_N;
    cvt.u64.u32 %rd_tmp, %r_col;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    shl.b64 %rd_src, %rd_src, 2;
    add.u64 %rd_src, %rd_src_base, %rd_src;
    ld.global.f32 %f_val, [%rd_src];

    mul.wide.u32 %rd_dst, %r_drow, %r_N;
    cvt.u64.u32 %rd_tmp, %r_col;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    shl.b64 %rd_dst, %rd_dst, 2;
    add.u64 %rd_dst, %rd_dst_base, %rd_dst;
    red.global.add.f32 [%rd_dst], %f_val;
NEXT_R:
    add.u32 %r_r, %r_r, 1;
    setp.lt.u32 %p_loop, %r_r, %r_r1;
    @%p_loop bra R_LOOP;
EXIT:
    ret;
}}
"""


def _get_tma_1d_kernel(target: str, *, tile_n: int, indexed: bool, noftz: bool) -> NativeKernel:
    mode = "idx" if indexed else "dense"
    ftz_tag = "noftz" if noftz else "ftz"
    kname = f"sleek_tma_reduce_1d_{mode}_{ftz_tag}_tn{tile_n}"

    def _compile() -> bytes:
        ptx = tma_reduce_1d_ptx(target, tile_n=tile_n, indexed=indexed, noftz=noftz, include_fence=True)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("tma_reduce", ("1d", target, tile_n, indexed, noftz), kname, _compile)


def _get_tma_2d_kernel(target: str, *, box_m: int, box_n: int) -> NativeKernel:
    kname = f"sleek_tma_reduce_2d_f32_bm{box_m}_bn{box_n}"

    def _compile() -> bytes:
        ptx = tma_reduce_2d_ptx(target, box_m=box_m, box_n=box_n, include_fence=True)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("tma_reduce", ("2d", target, box_m, box_n), kname, _compile)


def _get_baseline_kernel(target: str, *, indexed: bool) -> NativeKernel:
    mode = "idx" if indexed else "dense"
    kname = f"sleek_atomic_reduce_baseline_{mode}_f32"

    def _compile() -> bytes:
        ptx = atomic_reduce_baseline_ptx(target, indexed=indexed)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("tma_reduce", ("baseline", target, indexed), kname, _compile)


# ---------------------------------------------------------------------------
# 3. Validation & Public Runtime Entry Points
# ---------------------------------------------------------------------------


def _check_cuda_f32_or_i32(name: str, t: Any, want_dt: str, fn_name: str) -> None:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    if dtype_name(t) != want_dt:
        raise TypeError(f"{fn_name}: {name} must be {want_dt}, got {dtype_name(t)}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def _parse_reduce_shapes(
    src_tiles: Any,
    dst: Any,
    tile_indices: Any,
    fn_name: str,
) -> tuple[str, int, int, int, int]:
    """Normalize ``src_tiles``/``dst``/``tile_indices`` into ``(mode, G_or_R, M, N, M_dst)``."""
    _check_cuda_f32_or_i32("src_tiles", src_tiles, "float32", fn_name)
    _check_cuda_f32_or_i32("dst", dst, "float32", fn_name)

    s_ndim = len(src_tiles.shape)
    d_ndim = len(dst.shape)
    if s_ndim == 3:
        G, M, N = (int(v) for v in src_tiles.shape)
    elif s_ndim == 2:
        G, N = (int(v) for v in src_tiles.shape)
        M = 1
    else:
        raise ValueError(f"{fn_name}: src_tiles must be 2-D [G, N] or 3-D [G, M, N], got {tuple(src_tiles.shape)}")

    if d_ndim == 2:
        M_dst, N_dst = (int(v) for v in dst.shape)
    elif d_ndim == 1:
        M_dst, N_dst = 1, int(dst.shape[0])
    else:
        raise ValueError(f"{fn_name}: dst must be 1-D [N] or 2-D [M_dst, N], got {tuple(dst.shape)}")

    if N != N_dst or N <= 0:
        raise ValueError(f"{fn_name}: feature dim mismatch src N={N} vs dst N={N_dst}")

    if tile_indices is None:
        if M != M_dst:
            raise ValueError(f"{fn_name}: dst rows M_dst={M_dst} != src rows M={M} when tile_indices is None")
        return ("dense", G, M, N, M_dst)

    _check_cuda_f32_or_i32("tile_indices", tile_indices, "int32", fn_name)
    idx_shape = tuple(int(v) for v in tile_indices.shape)
    if s_ndim == 2 and idx_shape == (G,):
        return ("indexed", G, 1, N, M_dst)
    if s_ndim == 3 and idx_shape == (G, M):
        return ("indexed", G * M, 1, N, M_dst)
    if s_ndim == 3 and idx_shape == (M,):
        return ("dense_rowmap", G, M, N, M_dst)
    raise ValueError(
        f"{fn_name}: incompatible tile_indices shape {idx_shape} for src_tiles={tuple(src_tiles.shape)}"
    )


def tma_reduce_add_rows(
    src_tiles: Any,
    dst: Any,
    *,
    tile_indices: Any = None,
    use_2d_tmap: bool = False,
    g_chunk: int | None = None,
    noftz: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """Hardware TMA bulk-atomic FP32 reduce-add from ``src_tiles`` into ``dst`` (accumulates in-place).

    Supports:
      - Dense reduction ``[G, M, N] -> [M, N]`` (split-K GEMM partials) or ``[G, N] -> [N]`` (``dBias``).
      - Indexed scatter-add with ``tile_indices`` shaped ``[G]`` (for ``[G, N]``), ``[G, M]`` (for ``[G, M, N]``),
        or ``[M]`` (for ``[G, M, N]``), skipping negative indices cleanly.
      - ``use_2d_tmap=True`` uses hardware 2-D tiled ``cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile``
        with cached ``cuTensorMapEncodeTiled`` descriptors (valid when ``tile_indices is None``).
      - Hardware 16-byte TMA alignment requires ``N % 4 == 0`` (and 16B-aligned device pointers).
      - Zero GPU allocations -> 100% ``CUDAGraph``-capturable.
    """
    mode, G_or_R, M, N, M_dst = _parse_reduce_shapes(src_tiles, dst, tile_indices, "tma_reduce_add_rows")
    if (N % 4) != 0:
        raise ValueError(
            f"tma_reduce_add_rows: hardware FP32 TMA reduce-store requires N divisible by 4 (16-byte alignment), got N={N}"
        )
    if (int(src_tiles.data_ptr()) % 16) != 0 or (int(dst.data_ptr()) % 16) != 0:
        raise ValueError("tma_reduce_add_rows: src_tiles and dst pointers must be 16-byte aligned")
    if use_2d_tmap and tile_indices is not None:
        raise ValueError("tma_reduce_add_rows: use_2d_tmap=True does not support per-row tile_indices")
    if G_or_R == 0 or M == 0 or M_dst == 0:
        return dst

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=dst, stream=stream)
    eff_chunk = max(1, int(g_chunk)) if g_chunk is not None else (4 if G_or_R >= 8 else 1)

    if use_2d_tmap:
        box_m, box_n = 8, 128
        if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_YZ:
            eff_chunk = (G_or_R + _MAX_GRID_YZ - 1) // _MAX_GRID_YZ
        grid_x = (M + box_m - 1) // box_m
        grid_y = (N + box_n - 1) // box_n
        grid_z = (G_or_R + eff_chunk - 1) // eff_chunk
        _validate_grid(grid_x, grid_y, grid_z, "tma_reduce_add_rows")
        tmap_bytes = encode_tma_2d_f32(dst, box_m=box_m, box_n=box_n, rows=M_dst, cols=N)
        nk = _get_tma_2d_kernel(eff_target, box_m=box_m, box_n=box_n)
        if _capture.depth:
            _capture.keep(dst)
        nk.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(256, 1, 1),
            args=[src_tiles, ("bytes", tmap_bytes), int(G_or_R), int(M), int(N), int(eff_chunk)],
            stream=eff_stream,
        )
        return dst

    tile_n = 1024
    if mode in ("dense", "dense_rowmap"):
        if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_YZ:
            eff_chunk = (G_or_R + _MAX_GRID_YZ - 1) // _MAX_GRID_YZ
        grid_x = M
        grid_y = (N + tile_n - 1) // tile_n
        grid_z = (G_or_R + eff_chunk - 1) // eff_chunk
        _validate_grid(grid_x, grid_y, grid_z, "tma_reduce_add_rows")
        nk = _get_tma_1d_kernel(eff_target, tile_n=tile_n, indexed=False, noftz=noftz)
        map_arg: Any = tile_indices if mode == "dense_rowmap" else ("u64", 0)
        nk.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(256, 1, 1),
            args=[src_tiles, dst, map_arg, int(G_or_R), int(M), int(N), int(eff_chunk), int(M_dst)],
            stream=eff_stream,
        )
        return dst

    if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_X:
        eff_chunk = (G_or_R + _MAX_GRID_X - 1) // _MAX_GRID_X
    grid_x = (G_or_R + eff_chunk - 1) // eff_chunk
    grid_y = (N + tile_n - 1) // tile_n
    _validate_grid(grid_x, grid_y, 1, "tma_reduce_add_rows")
    nk = _get_tma_1d_kernel(eff_target, tile_n=tile_n, indexed=True, noftz=noftz)
    nk.launch(
        grid=(grid_x, grid_y, 1),
        block=(256, 1, 1),
        args=[src_tiles, dst, tile_indices, int(G_or_R), int(N), int(eff_chunk), int(M_dst)],
        stream=eff_stream,
    )
    return dst


def atomic_reduce_add_rows_baseline(
    src_tiles: Any,
    dst: Any,
    *,
    tile_indices: Any = None,
    g_chunk: int | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Scalar ``red.global.add.f32`` baseline with identical API/chunking to ``tma_reduce_add_rows``."""
    mode, G_or_R, M, N, M_dst = _parse_reduce_shapes(
        src_tiles, dst, tile_indices, "atomic_reduce_add_rows_baseline"
    )
    if G_or_R == 0 or M == 0 or M_dst == 0:
        return dst

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=dst, stream=stream)
    eff_chunk = max(1, int(g_chunk)) if g_chunk is not None else (4 if G_or_R >= 8 else 1)
    grid_n = (N + 255) // 256

    if mode in ("dense", "dense_rowmap"):
        if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_YZ:
            eff_chunk = (G_or_R + _MAX_GRID_YZ - 1) // _MAX_GRID_YZ
        grid_x = M
        grid_y = grid_n
        grid_z = (G_or_R + eff_chunk - 1) // eff_chunk
        _validate_grid(grid_x, grid_y, grid_z, "atomic_reduce_add_rows_baseline")
        nk = _get_baseline_kernel(eff_target, indexed=False)
        map_arg: Any = tile_indices if mode == "dense_rowmap" else ("u64", 0)
        nk.launch(
            grid=(grid_x, grid_y, grid_z),
            block=(256, 1, 1),
            args=[src_tiles, dst, map_arg, int(G_or_R), int(M), int(N), int(eff_chunk), int(M_dst)],
            stream=eff_stream,
        )
        return dst

    if (G_or_R + eff_chunk - 1) // eff_chunk > _MAX_GRID_X:
        eff_chunk = (G_or_R + _MAX_GRID_X - 1) // _MAX_GRID_X
    grid_x = (G_or_R + eff_chunk - 1) // eff_chunk
    grid_y = grid_n
    _validate_grid(grid_x, grid_y, 1, "atomic_reduce_add_rows_baseline")
    nk = _get_baseline_kernel(eff_target, indexed=True)
    nk.launch(
        grid=(grid_x, grid_y, 1),
        block=(256, 1, 1),
        args=[src_tiles, dst, tile_indices, int(G_or_R), int(N), int(eff_chunk), int(M_dst)],
        stream=eff_stream,
    )
    return dst
