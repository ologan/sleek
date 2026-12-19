# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared Blackwell low-precision D=64 attention CuTe codegen helpers (Layer 5).

Shared by both ``emit/sm10x/attn_lowp/`` (``tcgen05``) and ``emit/sm12x/attn_lowp.py``
(warp ``mma.sync``) so the 2-D strided head-tile G2S loaders stay in one place.
"""
from __future__ import annotations


def emit_load_tile_2d_body(
    w,
    *,
    kind: str,
    tid_var: str = "ltid",
    rows_from_dest: bool = False,
    const_do_scale: bool = False,
) -> None:
    """Emit the 128-thread 2-D strided ``(B*T, H*64)`` -> SMEM tile loader body.

    Parameters
    ----------
    kind:
        - ``"cp"``: async ``cp.async`` G2S copy of Float16 tiles (zero-pads OOB rows)
        - ``"reg_scale"``: register load -> FP32 scale -> Float16 SMEM store
        - ``"raw"``: raw 16-bit (BF16/FP16) register load -> SMEM store
    tid_var:
        Local thread index variable name (``"ltid"`` on sm10x, ``"tid"`` on sm12x).
    rows_from_dest:
        If True, emit ``tid, _, _ = cute.arch.thread_idx()`` and ``rows = cute.size(destination.shape[0])``.
    const_do_scale:
        For ``kind="reg_scale"``, wrap the ``* factor`` in ``if cutlass.const_expr(do_scale):``.
    """
    if rows_from_dest:
        w(f"{tid_var}, _, _ = cute.arch.thread_idx()")
        w("rows = cute.size(destination.shape[0])")
    w("n_it = rows // 16")
    w("src_base = source.iterator.toint()")
    w("col_off = head * Int32(64)")
    w(f"c_idx = {tid_var} & Int32(7)")
    w("cc = c_idx << Int32(3)")
    w(f"r0 = {tid_var} >> Int32(3)")
    w("batch_base = batch * seq")
    w("for it in cutlass.range_constexpr(n_it):")
    with w.block():
        w("rr = r0 + Int32(it * 16)")
        w("s_v = cute.local_tile(destination[rr, None], (8,), (c_idx,))")
        if kind != "cp":
            w("raw = cute.make_rmem_tensor((8,), source.element_type)")
        w("pos = block * Int32(rows) + rr")
        w("if pos < seq:")
        with w.block():
            w("if cutlass.const_expr(fixed_stride > 0):")
            with w.block():
                w("elem_off = Int64((batch_base + pos) * Int32(fixed_stride) + col_off + cc)")
            w("else:")
            with w.block():
                w("elem_off = Int64(batch_base + pos) * Int64(source.stride[0]) + Int64(col_off + cc)")
            elem_ty = "Float16" if kind == "cp" else "source.element_type"
            w(f"g_p = cute.make_ptr({elem_ty}, src_base + elem_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
            w("g_v = cute.make_tensor(g_p, cute.make_layout((8,)))")
            if kind == "cp":
                w("cute.copy(atom_g2s, g_v, s_v)")
            else:
                w("cute.autovec_copy(g_v, raw)")
        w("else:")
        with w.block():
            if kind == "cp":
                w("s_v.fill(Float16(0.0))")
            else:
                w("raw.fill(0)")
        if kind == "reg_scale":
            w("values = cute.make_rmem_tensor((8,), Float32)")
            if const_do_scale:
                w("if cutlass.const_expr(do_scale):")
                with w.block():
                    w("values.store(raw.load().to(Float32) * factor)")
                w("else:")
                with w.block():
                    w("values.store(raw.load().to(Float32))")
            else:
                w("values.store(raw.load().to(Float32) * factor)")
            w("half = cute.make_rmem_tensor((8,), Float16)")
            w("half.store(values.load().to(Float16))")
            w("cute.autovec_copy(half, s_v)")
        elif kind == "raw":
            w("cute.autovec_copy(raw, s_v)")


def emit_lowp_mx_static_views(w, *, spec: dict, ft: int, fo: int, fqkv: int) -> None:
    """Emit static MX8 FP8 output tensor views shared by sm10x and sm12x low-precision attention."""
    if spec.get("has_mx_row"):
        w(f"mx_qr_v = cute.make_tensor(cute.make_ptr(cutlass.Float8E4M3FN, mx_qr.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")
    if spec.get("has_mx"):
        w(f"mx_qr_v = cute.make_tensor(cute.make_ptr(cutlass.Float8E4M3FN, mx_qr.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fqkv}), stride=({fqkv}, 1)))")
        w(f"mx_qc_v = cute.make_tensor(cute.make_ptr(cutlass.Float8E4M3FN, mx_qc.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fqkv}), stride=({fqkv}, 1)))")
    if spec.get("has_o_col"):
        w(f"o_qc_v = cute.make_tensor(cute.make_ptr(cutlass.Float8E4M3FN, o_qc.iterator.toint(), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((batch_size * {ft}, {fo}), stride=({fo}, 1)))")


def emit_lowp_dynamic_views(
    w,
    *,
    mode: str,
    spec: dict,
    has_bounds: bool,
    include_dq: bool = False,
) -> None:
    """Emit dynamic fallback view aliases shared by sm10x and sm12x low-precision attention."""
    w("lse_v = lse")
    if mode != "forward":
        w("delta_v = delta")
    if has_bounds:
        w("bounds_v = bounds")
    if spec.get("has_qk_rstd"):
        w("qk_rstd_v = qk_rstd")
    if spec.get("has_rope"):
        w("cos_v, sin_v = cos, sin")
    if mode == "forward":
        w("out_v = out")
    if include_dq and mode == "dq_saved" and spec.get("has_dq"):
        w("dq_v = dq")
    if mode == "dkdv" and spec.get("has_dkdv"):
        w("dk_v, dv_v = dk, dv")
    if spec.get("has_mx_row"):
        w("mx_qr_v = mx_qr")
    if spec.get("has_mx"):
        w("mx_qr_v, mx_qc_v = mx_qr, mx_qc")
    if spec.get("has_o_col"):
        w("o_qc_v = o_qc")


__all__ = [
    "emit_load_tile_2d_body",
    "emit_lowp_dynamic_views",
    "emit_lowp_mx_static_views",
]
