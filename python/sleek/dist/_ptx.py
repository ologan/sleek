# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX 8.8 Blackwell ``multimem`` kernel emitters and 0-B spill compilers for ``sleek.dist``."""
from __future__ import annotations

from ..ptx import (
    compile_ptx_to_cubin,
    dtype_name,
    emit_cta_reduce_sum_256,
    resolve_target,
)


def _normalize_multimem_dtype(dtype: str) -> str:
    norm = dtype_name(dtype)
    if norm not in ("bfloat16", "float32"):
        raise ValueError(f"multimem_all_reduce supports dtype='bfloat16' or 'float32', got {dtype!r}")
    return norm


def _validate_multimem_target(target: str) -> str:
    t = str(target).strip()
    if not t:
        raise ValueError("target must be a non-empty CUDA SM target string (e.g. 'sm_100f' or 'sm_103f')")
    return t


def _resolve_barrier_modes(
    *,
    with_barrier: bool | None,
    graph_barrier: bool,
    default_with_barrier: bool,
    caller: str,
) -> tuple[bool, bool]:
    gb = bool(graph_barrier)
    if with_barrier is None:
        wb = False if gb else default_with_barrier
    else:
        wb = bool(with_barrier)
    if wb and gb:
        raise ValueError(f"{caller}: with_barrier=True and graph_barrier=True are mutually exclusive")
    return wb, gb


def multimem_all_reduce_kernel_name(
    *,
    dtype: str = "bfloat16",
    with_barrier: bool | None = None,
    graph_barrier: bool = False,
) -> str:
    """Return the PTX entry-point symbol name for :func:`multimem_all_reduce_ptx`."""
    wb, gb = _resolve_barrier_modes(
        with_barrier=with_barrier,
        graph_barrier=graph_barrier,
        default_with_barrier=True,
        caller="multimem_all_reduce_kernel_name",
    )
    norm = _normalize_multimem_dtype(dtype)
    dt_tag = "bf16" if norm == "bfloat16" else "f32"
    if gb:
        return f"sleek_multimem_all_reduce_{dt_tag}_graph"
    sync_tag = "" if wb else "_nosync"
    return f"sleek_multimem_all_reduce_{dt_tag}{sync_tag}"


def multimem_all_reduce_rms_norm_kernel_name(
    *,
    with_barrier: bool = False,
    graph_barrier: bool = False,
) -> str:
    """Return the PTX entry-point symbol name for :func:`multimem_all_reduce_rms_norm_ptx`."""
    wb, gb = _resolve_barrier_modes(
        with_barrier=with_barrier,
        graph_barrier=graph_barrier,
        default_with_barrier=False,
        caller="multimem_all_reduce_rms_norm_kernel_name",
    )
    if gb:
        return "sleek_multimem_all_reduce_rms_norm_bf16_graph"
    return "sleek_multimem_all_reduce_rms_norm_bf16_sync" if wb else "sleek_multimem_all_reduce_rms_norm_bf16"


def _emit_sys_barrier(
    *,
    tag: str,
    slot_byte_offset: int,
    indent: str = "    ",
) -> list[str]:
    """Emit a grid-wide NVSwitch multicast arrive-and-wait system barrier (``multimem.red`` + ``ld.acquire``)."""
    off_expr = f"+{slot_byte_offset}" if slot_byte_offset else ""
    return [
        f"{indent}setp.ne.u32 %p_t0, %r_tid, 0;",
        f"{indent}@%p_t0 bra {tag}_JOIN;",
        f"{indent}fence.acq_rel.sys;",
        f"{indent}multimem.red.release.sys.global.add.u32 [%rd_sig_mc{off_expr}], 1;",
        f"{tag}_SPIN:",
        f"{indent}ld.acquire.sys.global.u32 %r_flg, [%rd_sig_loc{off_expr}];",
        f"{indent}setp.lt.u32 %p_wait, %r_flg, %r_exp;",
        f"{indent}@%p_wait bra {tag}_SPIN;",
        f"{tag}_JOIN:",
        f"{indent}bar.sync 0;",
    ]


def _emit_graph_barrier_entry(*, tag: str, indent: str = "    ") -> list[str]:
    """Emit a CUDAGraph-replayable per-CTA device-side epoch + entry multicast barrier.

    Each CTA ``b = %ctaid.x`` owns a local ``u32`` epoch counter at ``epoch_ptr + b * 4`` and a pair
    of multicast signal slots ``(entry_u32, exit_u32)`` at ``mc_sig_ptr + b * 8``. Signed modulo-2^32
    comparison ``(int32)(val - target) >= 0`` is wraparound-safe across unlimited graph replays.
    """
    return [
        f"{indent}mov.u32 %r_tgt, 0;",
        f"{indent}setp.ne.u32 %p_t0, %r_tid, 0;",
        f"{indent}@%p_t0 bra {tag}_JOIN;",
        f"{indent}mul.wide.u32 %rd_ep_off, %r_bid, 4;",
        f"{indent}add.u64 %rd_ep_addr, %rd_epoch, %rd_ep_off;",
        f"{indent}ld.global.u32 %r_ep, [%rd_ep_addr];",
        f"{indent}add.u32 %r_ep, %r_ep, 1;",
        f"{indent}st.global.u32 [%rd_ep_addr], %r_ep;",
        f"{indent}mul.lo.u32 %r_tgt, %r_ep, %r_world;",
        f"{indent}mov.b32 %s_tgt, %r_tgt;",
        f"{indent}mul.wide.u32 %rd_sig_off, %r_bid, 8;",
        f"{indent}add.u64 %rd_sig_mc_b, %rd_sig_mc, %rd_sig_off;",
        f"{indent}add.u64 %rd_sig_loc_b, %rd_sig_loc, %rd_sig_off;",
        f"{indent}fence.acq_rel.sys;",
        f"{indent}multimem.red.release.sys.global.add.u32 [%rd_sig_mc_b], 1;",
        f"{tag}_SPIN:",
        f"{indent}ld.acquire.sys.global.u32 %r_flg, [%rd_sig_loc_b];",
        f"{indent}mov.b32 %s_flg, %r_flg;",
        f"{indent}sub.s32 %s_diff, %s_flg, %s_tgt;",
        f"{indent}setp.lt.s32 %p_wait, %s_diff, 0;",
        f"{indent}@%p_wait bra {tag}_SPIN;",
        f"{tag}_JOIN:",
        f"{indent}bar.sync 0;",
    ]


def _emit_graph_barrier_exit(*, tag: str, indent: str = "    ") -> list[str]:
    """Emit the matching per-CTA exit multicast barrier (slot ``b * 8 + 4``) after all reads/writes."""
    return [
        f"{indent}bar.sync 0;",
        f"{indent}setp.ne.u32 %p_t0, %r_tid, 0;",
        f"{indent}@%p_t0 bra {tag}_JOIN;",
        f"{indent}mov.b32 %s_tgt, %r_tgt;",
        f"{indent}mul.wide.u32 %rd_sig_off, %r_bid, 8;",
        f"{indent}add.u64 %rd_sig_mc_b, %rd_sig_mc, %rd_sig_off;",
        f"{indent}add.u64 %rd_sig_loc_b, %rd_sig_loc, %rd_sig_off;",
        f"{indent}fence.acq_rel.sys;",
        f"{indent}multimem.red.release.sys.global.add.u32 [%rd_sig_mc_b+4], 1;",
        f"{tag}_SPIN:",
        f"{indent}ld.acquire.sys.global.u32 %r_flg, [%rd_sig_loc_b+4];",
        f"{indent}mov.b32 %s_flg, %r_flg;",
        f"{indent}sub.s32 %s_diff, %s_flg, %s_tgt;",
        f"{indent}setp.lt.s32 %p_wait, %s_diff, 0;",
        f"{indent}@%p_wait bra {tag}_SPIN;",
        f"{tag}_JOIN:",
        f"{indent}bar.sync 0;",
    ]


def multimem_all_reduce_ptx(
    target: str = "sm_100f",
    *,
    dtype: str = "bfloat16",
    with_barrier: bool | None = None,
    graph_barrier: bool = False,
) -> str:
    """Emit pure-PTX 8.8 rank-partitioned 1-shot NVSwitch ``multimem`` AllReduce kernel source.

    Parameter ABI (little-endian):
      - ``with_barrier=True``:  ``(mc_buf: u64, sig_mc: u64, sig_local: u64, n_elems: u32, rank: u32, world_size: u32, expected: u32)``
      - ``with_barrier=False``: ``(mc_buf: u64, n_elems: u32, rank: u32, world_size: u32)``
      - ``graph_barrier=True``: ``(mc_buf: u64, sig_mc: u64, sig_local: u64, epoch_ptr: u64, n_elems: u32, rank: u32, world_size: u32)``
    """
    wb, gb = _resolve_barrier_modes(
        with_barrier=with_barrier,
        graph_barrier=graph_barrier,
        default_with_barrier=True,
        caller="multimem_all_reduce_ptx",
    )
    t = _validate_multimem_target(target)
    norm = _normalize_multimem_dtype(dtype)
    kname = multimem_all_reduce_kernel_name(dtype=norm, with_barrier=wb, graph_barrier=gb)
    is_bf16 = norm == "bfloat16"

    params = ["    .param .u64 p_mc_buf,"]
    if wb or gb:
        params.extend(
            [
                "    .param .u64 p_sig_mc,",
                "    .param .u64 p_sig_loc,",
            ]
        )
    if gb:
        params.append("    .param .u64 p_epoch,")
    params.extend(
        [
            "    .param .u32 p_n_elems,",
            "    .param .u32 p_rank,",
            "    .param .u32 p_world_size" + ("," if wb else ""),
        ]
    )
    if wb:
        params.append("    .param .u32 p_expected")

    lines: list[str] = [
        ".version 8.8",
        f".target {t}",
        ".address_size 64",
        "",
        f".visible .entry {kname}(",
        *params,
        ") {",
        "    .reg .pred %p_loop, %p_tail, %p_r0, %p_t0, %p_wait;",
        "    .reg .u32 %r_tid, %r_ntid, %r_bid, %r_ncta, %r_gid, %r_gstride;",
        "    .reg .u32 %r_n, %r_rank, %r_world, %r_nvec, %r_tail, %r_exp, %r_flg;",
        "    .reg .u64 %rd_mc, %rd_sig_mc, %rd_sig_loc;",
        "    .reg .u64 %rd_nvec, %rd_world, %rd_r0, %rd_r1, %rd_start, %rd_end, %rd_idx, %rd_stride, %rd_off, %rd_addr;",
    ]
    if gb:
        lines.extend(
            [
                "    .reg .u32 %r_ep, %r_tgt;",
                "    .reg .s32 %s_flg, %s_tgt, %s_diff;",
                "    .reg .u64 %rd_epoch, %rd_ep_off, %rd_ep_addr, %rd_sig_off, %rd_sig_mc_b, %rd_sig_loc_b;",
            ]
        )
    if is_bf16:
        lines.append("    .reg .b32 %v<4>;")
    else:
        lines.append("    .reg .f32 %f<4>;")

    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_ntid, %ntid.x;",
            "    mov.u32 %r_bid, %ctaid.x;",
            "    mov.u32 %r_ncta, %nctaid.x;",
            "    ld.param.u64 %rd_mc, [p_mc_buf];",
            "    ld.param.u32 %r_n, [p_n_elems];",
            "    ld.param.u32 %r_rank, [p_rank];",
            "    ld.param.u32 %r_world, [p_world_size];",
        ]
    )
    if wb:
        lines.extend(
            [
                "    ld.param.u64 %rd_sig_mc, [p_sig_mc];",
                "    ld.param.u64 %rd_sig_loc, [p_sig_loc];",
                "    ld.param.u32 %r_exp, [p_expected];",
                "",
                "    // Entry system barrier: ensure all peers' inputs are visible before multimem.ld_reduce",
                *_emit_sys_barrier(tag="BAR_IN", slot_byte_offset=0),
            ]
        )
    elif gb:
        lines.extend(
            [
                "    ld.param.u64 %rd_sig_mc, [p_sig_mc];",
                "    ld.param.u64 %rd_sig_loc, [p_sig_loc];",
                "    ld.param.u64 %rd_epoch, [p_epoch];",
                "",
                "    // Device-side per-CTA epoch + entry system barrier (CUDAGraph-replayable)",
                *_emit_graph_barrier_entry(tag="GBAR_IN"),
            ]
        )

    vec_shift = 3 if is_bf16 else 2
    lines.extend(
        [
            "",
            f"    shr.u32 %r_nvec, %r_n, {vec_shift};",
            "    cvt.u64.u32 %rd_nvec, %r_nvec;",
            "    cvt.u64.u32 %rd_world, %r_world;",
            "    cvt.u64.u32 %rd_r0, %r_rank;",
            "    add.u64 %rd_r1, %rd_r0, 1;",
            "    mul.lo.u64 %rd_start, %rd_nvec, %rd_r0;",
            "    div.u64 %rd_start, %rd_start, %rd_world;",
            "    mul.lo.u64 %rd_end, %rd_nvec, %rd_r1;",
            "    div.u64 %rd_end, %rd_end, %rd_world;",
            "",
            "    mad.lo.u32 %r_gid, %r_bid, %r_ntid, %r_tid;",
            "    mul.lo.u32 %r_gstride, %r_ncta, %r_ntid;",
            "    cvt.u64.u32 %rd_idx, %r_gid;",
            "    add.u64 %rd_idx, %rd_idx, %rd_start;",
            "    cvt.u64.u32 %rd_stride, %r_gstride;",
            "",
            "VEC_LOOP:",
            "    setp.ge.u64 %p_loop, %rd_idx, %rd_end;",
            "    @%p_loop bra VEC_DONE;",
            "    shl.b64 %rd_off, %rd_idx, 4;",
            "    add.u64 %rd_addr, %rd_mc, %rd_off;",
        ]
    )
    if is_bf16:
        lines.extend(
            [
                "    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%v0, %v1, %v2, %v3}, [%rd_addr];",
                "    multimem.st.relaxed.sys.global.v4.bf16x2 [%rd_addr], {%v0, %v1, %v2, %v3};",
            ]
        )
    else:
        lines.extend(
            [
                "    multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {%f0, %f1, %f2, %f3}, [%rd_addr];",
                "    multimem.st.relaxed.sys.global.v4.f32 [%rd_addr], {%f0, %f1, %f2, %f3};",
            ]
        )
    lines.extend(
        [
            "    add.u64 %rd_idx, %rd_idx, %rd_stride;",
            "    bra VEC_LOOP;",
            "VEC_DONE:",
            "",
            "    // Tail elements (< 16 B) handled cleanly by rank 0",
            "    setp.ne.u32 %p_r0, %r_rank, 0;",
            "    @%p_r0 bra TAIL_DONE;",
        ]
    )
    if is_bf16:
        lines.extend(
            [
                "    and.b32 %r_tail, %r_n, 7;",
                "    shr.u32 %r_tail, %r_tail, 1;",
                "    setp.ge.u32 %p_tail, %r_gid, %r_tail;",
                "    @%p_tail bra TAIL_DONE;",
                "    shl.b64 %rd_off, %rd_nvec, 4;",
                "    mul.wide.u32 %rd_addr, %r_gid, 4;",
                "    add.u64 %rd_addr, %rd_addr, %rd_off;",
                "    add.u64 %rd_addr, %rd_mc, %rd_addr;",
                "    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.bf16x2 %v0, [%rd_addr];",
                "    multimem.st.relaxed.sys.global.bf16x2 [%rd_addr], %v0;",
            ]
        )
    else:
        lines.extend(
            [
                "    and.b32 %r_tail, %r_n, 3;",
                "    setp.ge.u32 %p_tail, %r_gid, %r_tail;",
                "    @%p_tail bra TAIL_DONE;",
                "    shl.b64 %rd_off, %rd_nvec, 4;",
                "    mul.wide.u32 %rd_addr, %r_gid, 4;",
                "    add.u64 %rd_addr, %rd_addr, %rd_off;",
                "    add.u64 %rd_addr, %rd_mc, %rd_addr;",
                "    multimem.ld_reduce.relaxed.sys.global.add.f32 %f0, [%rd_addr];",
                "    multimem.st.relaxed.sys.global.f32 [%rd_addr], %f0;",
            ]
        )
    lines.append("TAIL_DONE:")

    if wb:
        lines.extend(
            [
                "    bar.sync 0;",
                "    // Exit system barrier: ensure every peer's multicast stores have landed before return",
                *_emit_sys_barrier(tag="BAR_OUT", slot_byte_offset=4),
            ]
        )
    elif gb:
        lines.extend(
            [
                "    // Per-CTA exit system barrier: ensure every peer's multicast stores have landed before return",
                *_emit_graph_barrier_exit(tag="GBAR_OUT"),
            ]
        )
    lines.extend(["    ret;", "}"])
    return "\n".join(lines) + "\n"


def _emit_bf16x2_pair_add_ss(
    *,
    x_reg: str,
    r_reg: str,
    h_out_reg: str,
    use_res: bool,
    indent: str = "    ",
) -> list[str]:
    """Unpack BF16x2 ``x_reg`` (+ optional ``r_reg``), accumulate FP32 sum-of-squares into ``%ss``, pack ``h_out_reg``."""
    out = [
        f"{indent}mov.b32 {{%hx0, %hx1}}, {x_reg};",
        f"{indent}cvt.f32.bf16 %fx0, %hx0;",
        f"{indent}cvt.f32.bf16 %fx1, %hx1;",
    ]
    if use_res:
        out.extend(
            [
                f"{indent}mov.b32 {{%hr0, %hr1}}, {r_reg};",
                f"{indent}cvt.f32.bf16 %fr0, %hr0;",
                f"{indent}cvt.f32.bf16 %fr1, %hr1;",
                f"{indent}add.f32 %fx0, %fx0, %fr0;",
                f"{indent}add.f32 %fx1, %fx1, %fr1;",
                f"{indent}cvt.rn.bf16.f32 %hx0, %fx0;",
                f"{indent}cvt.rn.bf16.f32 %hx1, %fx1;",
                f"{indent}mov.b32 {h_out_reg}, {{%hx0, %hx1}};",
            ]
        )
    else:
        out.append(f"{indent}mov.b32 {h_out_reg}, {x_reg};")
    out.extend(
        [
            f"{indent}fma.rn.f32 %ss, %fx0, %fx0, %ss;",
            f"{indent}fma.rn.f32 %ss, %fx1, %fx1, %ss;",
        ]
    )
    return out


def _emit_bf16x2_pair_norm(
    *,
    h_reg: str,
    w_reg: str,
    y_reg: str,
    indent: str = "    ",
) -> list[str]:
    """Normalize BF16x2 ``h_reg`` by ``%rstd * w_reg`` in FP32 and pack BF16x2 into ``y_reg``."""
    return [
        f"{indent}mov.b32 {{%hx0, %hx1}}, {h_reg};",
        f"{indent}mov.b32 {{%hw0, %hw1}}, {w_reg};",
        f"{indent}cvt.f32.bf16 %fx0, %hx0;",
        f"{indent}cvt.f32.bf16 %fx1, %hx1;",
        f"{indent}cvt.f32.bf16 %fw0, %hw0;",
        f"{indent}cvt.f32.bf16 %fw1, %hw1;",
        f"{indent}mul.f32 %fx0, %fx0, %rstd;",
        f"{indent}mul.f32 %fx1, %fx1, %rstd;",
        f"{indent}mul.f32 %fx0, %fx0, %fw0;",
        f"{indent}mul.f32 %fx1, %fx1, %fw1;",
        f"{indent}cvt.rn.bf16.f32 %hx0, %fx0;",
        f"{indent}cvt.rn.bf16.f32 %hx1, %fx1;",
        f"{indent}mov.b32 {y_reg}, {{%hx0, %hx1}};",
    ]


def multimem_all_reduce_rms_norm_ptx(
    target: str = "sm_100f",
    *,
    with_barrier: bool = False,
    graph_barrier: bool = False,
) -> str:
    """Emit pure-PTX 8.8 1-shot fused ``NVLink AllReduce + Residual Add + RMSNorm`` kernel source.

    Parameter ABI (little-endian):
      - ``with_barrier=False``: ``(mc_x: u64, res: u64, w: u64, out: u64, res_out: u64, m: u32, d: u32, eps: f32)``
      - ``with_barrier=True``:  ``(mc_x: u64, res: u64, w: u64, out: u64, res_out: u64, sig_mc: u64, sig_loc: u64, m: u32, d: u32, eps: f32, expected: u32)``
      - ``graph_barrier=True``: ``(mc_x: u64, res: u64, w: u64, out: u64, res_out: u64, sig_mc: u64, sig_loc: u64, epoch_ptr: u64, m: u32, d: u32, eps: f32, world_size: u32)``
    """
    wb, gb = _resolve_barrier_modes(
        with_barrier=with_barrier,
        graph_barrier=graph_barrier,
        default_with_barrier=False,
        caller="multimem_all_reduce_rms_norm_ptx",
    )
    t = _validate_multimem_target(target)
    kname = multimem_all_reduce_rms_norm_kernel_name(with_barrier=wb, graph_barrier=gb)

    params = [
        "    .param .u64 p_mc_x,",
        "    .param .u64 p_res,",
        "    .param .u64 p_w,",
        "    .param .u64 p_out,",
        "    .param .u64 p_res_out,",
    ]
    if wb or gb:
        params.extend(
            [
                "    .param .u64 p_sig_mc,",
                "    .param .u64 p_sig_loc,",
            ]
        )
    if gb:
        params.append("    .param .u64 p_epoch,")
    params.extend(
        [
            "    .param .u32 p_m,",
            "    .param .u32 p_d,",
            "    .param .f32 p_eps" + ("," if (wb or gb) else ""),
        ]
    )
    if wb:
        params.append("    .param .u32 p_expected")
    elif gb:
        params.append("    .param .u32 p_world_size")

    lines: list[str] = [
        ".version 8.8",
        f".target {t}",
        ".address_size 64",
        "",
        ".extern .shared .align 16 .b8 sm_h[];",
        "",
        f".visible .entry {kname}(",
        *params,
        ") {",
        "    .shared .align 4 .f32 sm_red[8];",
        "    .reg .pred %p_row, %p_v, %p_has_res, %p_has_rout, %p_l0, %p_t0, %p_wait, %p_tail;",
        "    .reg .b16 %hx0, %hx1, %hr0, %hr1, %hw0, %hw1;",
        "    .reg .b32 %x<4>, %r<4>, %h<4>, %w<4>, %y<4>;",
        "    .reg .u32 %r_tid, %r_bid, %r_ncta, %lane, %warp, %m, %d, %d8, %tail, %row, %v, %r_exp, %r_flg;",
        "    .reg .u64 %rd_mcx, %rd_res, %rd_w, %rd_out, %rd_rout, %rd_sm_base;",
        "    .reg .u64 %rd_sig_mc, %rd_sig_loc;",
        "    .reg .u64 %rd_row_bytes, %rd_d_bytes, %rd_col, %rd_a, %rd_s, %tmp_rd0, %p_off;",
        "    .reg .f32 %eps, %ss, %sh, %fd, %mean_sq, %std, %rstd, %fx0, %fx1, %fr0, %fr1, %fw0, %fw1;",
    ]
    if gb:
        lines.extend(
            [
                "    .reg .u32 %r_world, %r_ep, %r_tgt;",
                "    .reg .s32 %s_flg, %s_tgt, %s_diff;",
                "    .reg .u64 %rd_epoch, %rd_ep_off, %rd_ep_addr, %rd_sig_off, %rd_sig_mc_b, %rd_sig_loc_b;",
            ]
        )
    lines.extend(
        [
            "",
            "    mov.u32 %r_tid, %tid.x;",
            "    mov.u32 %r_bid, %ctaid.x;",
            "    mov.u32 %r_ncta, %nctaid.x;",
            "    and.b32 %lane, %r_tid, 31;",
            "    shr.u32 %warp, %r_tid, 5;",
            "    ld.param.u64 %rd_mcx, [p_mc_x];",
            "    ld.param.u64 %rd_res, [p_res];",
            "    ld.param.u64 %rd_w, [p_w];",
            "    ld.param.u64 %rd_out, [p_out];",
            "    ld.param.u64 %rd_rout, [p_res_out];",
            "    ld.param.u32 %m, [p_m];",
            "    ld.param.u32 %d, [p_d];",
            "    ld.param.f32 %eps, [p_eps];",
            "    setp.ne.u64 %p_has_res, %rd_res, 0;",
            "    setp.ne.u64 %p_has_rout, %rd_rout, 0;",
            "    shr.u32 %d8, %d, 3;",
            "    and.b32 %tail, %d, 7;",
            "    shr.u32 %tail, %tail, 1;",
            "    mul.wide.u32 %rd_d_bytes, %d, 2;",
            "    mov.u64 %rd_sm_base, sm_h;",
            "    cvt.rn.f32.u32 %fd, %d;",
        ]
    )

    if wb:
        lines.extend(
            [
                "    ld.param.u64 %rd_sig_mc, [p_sig_mc];",
                "    ld.param.u64 %rd_sig_loc, [p_sig_loc];",
                "    ld.param.u32 %r_exp, [p_expected];",
                *_emit_sys_barrier(tag="BAR_RN_IN", slot_byte_offset=0),
            ]
        )
    elif gb:
        lines.extend(
            [
                "    ld.param.u64 %rd_sig_mc, [p_sig_mc];",
                "    ld.param.u64 %rd_sig_loc, [p_sig_loc];",
                "    ld.param.u64 %rd_epoch, [p_epoch];",
                "    ld.param.u32 %r_world, [p_world_size];",
                *_emit_graph_barrier_entry(tag="GBAR_RN_IN"),
            ]
        )

    lines.extend(
        [
            "",
            "    mov.u32 %row, %r_bid;",
            "ROW_LOOP:",
            "    setp.ge.u32 %p_row, %row, %m;",
            "    @%p_row bra ROW_DONE;",
            "    cvt.u64.u32 %rd_row_bytes, %row;",
            "    mul.lo.u64 %rd_row_bytes, %rd_row_bytes, %rd_d_bytes;",
            "    mov.f32 %ss, 0f00000000;",
            "",
            "    // Pass 1: 1-shot NVSwitch multimem.ld_reduce + optional residual + SMEM cache + sum-of-squares",
            "    mov.u32 %v, %r_tid;",
            "P1_VEC_LOOP:",
            "    setp.ge.u32 %p_v, %v, %d8;",
            "    @%p_v bra P1_VEC_DONE;",
            "    mul.wide.u32 %rd_col, %v, 16;",
            "    add.u64 %rd_a, %rd_mcx, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%x0, %x1, %x2, %x3}, [%rd_a];",
            "    @!%p_has_res bra P1_NO_RES;",
            "    add.u64 %rd_a, %rd_res, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%rd_a];",
        ]
    )
    for k in range(4):
        lines.extend(_emit_bf16x2_pair_add_ss(x_reg=f"%x{k}", r_reg=f"%r{k}", h_out_reg=f"%h{k}", use_res=True))
    lines.extend(
        [
            "    bra P1_STORE_H;",
            "P1_NO_RES:",
        ]
    )
    for k in range(4):
        lines.extend(_emit_bf16x2_pair_add_ss(x_reg=f"%x{k}", r_reg="%r0", h_out_reg=f"%h{k}", use_res=False))
    lines.extend(
        [
            "P1_STORE_H:",
            "    add.u64 %rd_s, %rd_sm_base, %rd_col;",
            "    st.shared.v4.b32 [%rd_s], {%h0, %h1, %h2, %h3};",
            "    @!%p_has_rout bra P1_NEXT_V;",
            "    add.u64 %rd_a, %rd_rout, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    st.global.v4.b32 [%rd_a], {%h0, %h1, %h2, %h3};",
            "P1_NEXT_V:",
            "    add.u32 %v, %v, 256;",
            "    bra P1_VEC_LOOP;",
            "P1_VEC_DONE:",
            "",
            "    // Pass 1 tail for even D not divisible by 8",
            "    setp.ge.u32 %p_tail, %r_tid, %tail;",
            "    @%p_tail bra P1_TAIL_DONE;",
            "    mul.wide.u32 %rd_col, %d8, 16;",
            "    mul.wide.u32 %tmp_rd0, %r_tid, 4;",
            "    add.u64 %rd_col, %rd_col, %tmp_rd0;",
            "    add.u64 %rd_a, %rd_mcx, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    multimem.ld_reduce.relaxed.sys.global.add.acc::f32.bf16x2 %x0, [%rd_a];",
            "    @!%p_has_res bra P1_T_NO_RES;",
            "    add.u64 %rd_a, %rd_res, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    ld.global.b32 %r0, [%rd_a];",
            *_emit_bf16x2_pair_add_ss(x_reg="%x0", r_reg="%r0", h_out_reg="%h0", use_res=True),
            "    bra P1_T_STORE;",
            "P1_T_NO_RES:",
            *_emit_bf16x2_pair_add_ss(x_reg="%x0", r_reg="%r0", h_out_reg="%h0", use_res=False),
            "P1_T_STORE:",
            "    add.u64 %rd_s, %rd_sm_base, %rd_col;",
            "    st.shared.b32 [%rd_s], %h0;",
            "    @!%p_has_rout bra P1_TAIL_DONE;",
            "    add.u64 %rd_a, %rd_rout, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    st.global.b32 [%rd_a], %h0;",
            "P1_TAIL_DONE:",
            "",
            "    // Bit-deterministic 256-thread CTA sum-of-squares reduction in FP32",
            *emit_cta_reduce_sum_256(
                "%ss",
                "sm_red",
                lane_reg="%lane",
                warp_reg="%warp",
                tmp_f32="%sh",
                tmp_u64="%tmp_rd0",
                ptr_u64="%p_off",
                pred_reg="%p_l0",
                label="AFTER_RN_CTA_RED",
            ),
            "    div.rn.f32 %mean_sq, %ss, %fd;",
            "    add.f32 %mean_sq, %mean_sq, %eps;",
            "    sqrt.rn.f32 %std, %mean_sq;",
            "    rcp.rn.f32 %rstd, %std;",
            "",
            "    // Pass 2: Normalize from on-chip SMEM + scale by weight + vectorized store",
            "    mov.u32 %v, %r_tid;",
            "P2_VEC_LOOP:",
            "    setp.ge.u32 %p_v, %v, %d8;",
            "    @%p_v bra P2_VEC_DONE;",
            "    mul.wide.u32 %rd_col, %v, 16;",
            "    add.u64 %rd_s, %rd_sm_base, %rd_col;",
            "    ld.shared.v4.b32 {%h0, %h1, %h2, %h3}, [%rd_s];",
            "    add.u64 %rd_a, %rd_w, %rd_col;",
            "    ld.global.v4.b32 {%w0, %w1, %w2, %w3}, [%rd_a];",
        ]
    )
    for k in range(4):
        lines.extend(_emit_bf16x2_pair_norm(h_reg=f"%h{k}", w_reg=f"%w{k}", y_reg=f"%y{k}"))
    lines.extend(
        [
            "    add.u64 %rd_a, %rd_out, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    st.global.v4.b32 [%rd_a], {%y0, %y1, %y2, %y3};",
            "    add.u32 %v, %v, 256;",
            "    bra P2_VEC_LOOP;",
            "P2_VEC_DONE:",
            "",
            "    setp.ge.u32 %p_tail, %r_tid, %tail;",
            "    @%p_tail bra P2_TAIL_DONE;",
            "    mul.wide.u32 %rd_col, %d8, 16;",
            "    mul.wide.u32 %tmp_rd0, %r_tid, 4;",
            "    add.u64 %rd_col, %rd_col, %tmp_rd0;",
            "    add.u64 %rd_s, %rd_sm_base, %rd_col;",
            "    ld.shared.b32 %h0, [%rd_s];",
            "    add.u64 %rd_a, %rd_w, %rd_col;",
            "    ld.global.b32 %w0, [%rd_a];",
            *_emit_bf16x2_pair_norm(h_reg="%h0", w_reg="%w0", y_reg="%y0"),
            "    add.u64 %rd_a, %rd_out, %rd_row_bytes;",
            "    add.u64 %rd_a, %rd_a, %rd_col;",
            "    st.global.b32 [%rd_a], %y0;",
            "P2_TAIL_DONE:",
            "    bar.sync 0;",
            "    add.u32 %row, %row, %r_ncta;",
            "    bra ROW_LOOP;",
            "ROW_DONE:",
        ]
    )
    if wb:
        lines.extend(
            [
                "    // Exit system barrier: ensure all peers finished multimem.ld_reduce before mc_x reuse",
                *_emit_sys_barrier(tag="BAR_RN_OUT", slot_byte_offset=4),
            ]
        )
    elif gb:
        lines.extend(
            [
                "    // Per-CTA exit system barrier: ensure all peers finished multimem.ld_reduce before mc_x reuse",
                *_emit_graph_barrier_exit(tag="GBAR_RN_OUT"),
            ]
        )
    lines.extend(["    ret;", "}"])
    return "\n".join(lines) + "\n"


def compile_multimem_all_reduce(
    target: str | None = None,
    *,
    dtype: str = "bfloat16",
    with_barrier: bool | None = None,
    graph_barrier: bool = False,
    lint: bool = True,
) -> tuple[bytes, dict[str, int], str]:
    """Compile :func:`multimem_all_reduce_ptx` via ``ptxas`` enforcing ``0 B`` spills.

    Returns ``(cubin_bytes, ptxas_stats, kernel_name)``.
    """
    wb, gb = _resolve_barrier_modes(
        with_barrier=with_barrier,
        graph_barrier=graph_barrier,
        default_with_barrier=True,
        caller="compile_multimem_all_reduce",
    )
    eff_target = resolve_target(target, fallback="sm_100f") or "sm_100f"
    ptx_src = multimem_all_reduce_ptx(eff_target, dtype=dtype, with_barrier=wb, graph_barrier=gb)
    cubin, stats = compile_ptx_to_cubin(ptx_src, target=eff_target, allow_spill=False, lint=lint)
    kname = multimem_all_reduce_kernel_name(dtype=dtype, with_barrier=wb, graph_barrier=gb)
    return cubin, stats, kname


def compile_multimem_all_reduce_graph(
    target: str | None = None,
    *,
    dtype: str = "bfloat16",
    lint: bool = True,
) -> tuple[bytes, dict[str, int], str]:
    """Compile the CUDAGraph-replayable (``graph_barrier=True``) ``multimem`` AllReduce kernel."""
    return compile_multimem_all_reduce(target, dtype=dtype, with_barrier=False, graph_barrier=True, lint=lint)


def compile_multimem_all_reduce_rms_norm(
    target: str | None = None,
    *,
    with_barrier: bool = False,
    graph_barrier: bool = False,
    lint: bool = True,
) -> tuple[bytes, dict[str, int], str]:
    """Compile :func:`multimem_all_reduce_rms_norm_ptx` via ``ptxas`` enforcing ``0 B`` spills.

    Returns ``(cubin_bytes, ptxas_stats, kernel_name)``.
    """
    wb, gb = _resolve_barrier_modes(
        with_barrier=with_barrier,
        graph_barrier=graph_barrier,
        default_with_barrier=False,
        caller="compile_multimem_all_reduce_rms_norm",
    )
    eff_target = resolve_target(target, fallback="sm_100f") or "sm_100f"
    ptx_src = multimem_all_reduce_rms_norm_ptx(eff_target, with_barrier=wb, graph_barrier=gb)
    cubin, stats = compile_ptx_to_cubin(ptx_src, target=eff_target, allow_spill=False, lint=lint)
    kname = multimem_all_reduce_rms_norm_kernel_name(with_barrier=wb, graph_barrier=gb)
    return cubin, stats, kname


def compile_multimem_all_reduce_rms_norm_graph(
    target: str | None = None,
    *,
    lint: bool = True,
) -> tuple[bytes, dict[str, int], str]:
    """Compile the CUDAGraph-replayable (``graph_barrier=True``) fused AllReduce + RMSNorm kernel."""
    return compile_multimem_all_reduce_rms_norm(target, with_barrier=False, graph_barrier=True, lint=lint)
