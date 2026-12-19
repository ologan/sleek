# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-5 Blackwell PTX float arithmetic and row-softmax CuTe codegen helpers.

Pure Python (standard library only); separated from Layer-3 ``softmax_order`` so
the ``SoftmaxOrder`` data model stays free of emitter codegen.
"""
from __future__ import annotations

from ..softmax_order import (
    EX2_EMU_CLAMP01_HEX,
    EX2_EMU_COEFFS_HEX,
    EX2_EMU_DEG3_01_COEFFS_HEX,
    EX2_EMU_DEG3_COEFFS_HEX,
    EX2_EMU_FLOOR01_BIAS_HEX,
    EX2_EMU_FLOOR_HEX,
    EX2_EMU_MAGIC_BIAS_HEX,
    LN2_F32,
    LOG2_E_F32,
    RESCALE_SKIP_DELTA,
    THRESHOLD_RESCALE_DELTA,
    SoftmaxOrder,
    is_ex2_emu_col,
)

# ---------------------------------------------------------------------------
# Explicit PTX round-to-nearest-even float emitters (blocks silent ptxas FMA)
# ---------------------------------------------------------------------------
def emit_ex2_emu_f32x2_fast_helper(w, *, float_type: str = "cutlass.Float32", se: str = ", has_side_effects=False") -> None:
    """Emit the clean-room ``[0, 1)`` FMA-emulated ``_ex2_emu_f32x2_fast`` inline-PTX helper.

    Shared by forward ring attention (``emit/softmax_helpers.py``) and backward attention
    (``emit/sm10x/attn_bwd/ptx.py``) for MUFU/FMA checkerboard offloading.
    """
    def _pack64_01(h32: str) -> str:
        raw = h32[2:].lower().zfill(8)
        return f"0x{raw}{raw}"

    d0_64, d1_64, d2_64, d3_64 = (_pack64_01(h) for h in EX2_EMU_DEG3_01_COEFFS_HEX)
    mb_64 = _pack64_01(EX2_EMU_FLOOR01_BIAS_HEX)
    cl_hex = "0f" + EX2_EMU_CLAMP01_HEX[2:].upper()
    ptx_emu_fast = (
        "{ .reg .f32 fa, fb; "
        ".reg .b64 x2, mb2, z2, nf2, fr2, p2, c3_2, c2_2, c1_2, c0_2; "
        ".reg .u32 z0, z1, s0, s1, p0, p1, r0, r1; "
        f"max.NaN.f32 fa, {{$r0}}, {cl_hex}; "
        f"max.NaN.f32 fb, {{$r1}}, {cl_hex}; "
        "mov.b64 x2, {fa, fb}; "
        f"mov.b64 mb2, {mb_64}; "
        "add.rm.ftz.f32x2 z2, x2, mb2; "
        "sub.rn.ftz.f32x2 nf2, z2, mb2; "
        "sub.rn.ftz.f32x2 fr2, x2, nf2; "
        f"mov.b64 c3_2, {d3_64}; "
        f"mov.b64 c2_2, {d2_64}; "
        f"mov.b64 c1_2, {d1_64}; "
        f"mov.b64 c0_2, {d0_64}; "
        "fma.rn.ftz.f32x2 p2, c3_2, fr2, c2_2; "
        "fma.rn.ftz.f32x2 p2, p2, fr2, c1_2; "
        "fma.rn.ftz.f32x2 p2, p2, fr2, c0_2; "
        "mov.b64 {z0, z1}, z2; "
        "mov.b64 {p0, p1}, p2; "
        "shl.b32 s0, z0, 23; "
        "shl.b32 s1, z1, 23; "
        "add.s32 r0, p0, s0; "
        "add.s32 r1, p1, s1; "
        "mov.b32 {$w0}, r0; "
        "mov.b32 {$w1}, r1; }"
    )
    w("@cute.jit")
    w(f"def _ex2_emu_f32x2_fast(a0: {float_type}, a1: {float_type}):")
    with w.block():
        w(f"return cute.arch.inline_ptx({ptx_emu_fast!r}, write_only_types=[{float_type}, {float_type}], read_only_args=[a0, a1]{se})")
    w("")


def emit_softmax_max_rescale_body(
    w,
    order: SoftmaxOrder,
    *,
    scale_in_exp: bool,
    fused_fma: bool,
    return_neg_m_scaled: bool = True,
) -> None:
    """Emit the shared online-softmax max-update, rescale-skip, and ``rho`` computation body."""
    w("has_valid = tile_max > -F32.inf")
    if order.rescale == "threshold":
        thresh = float(THRESHOLD_RESCALE_DELTA)
        w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (tile_max > _add_rn(m_cur, F32({thresh!r}))))")
        w("new_max = cute.arch.fmax(m_cur, tile_max) if should_advance else m_cur")
    elif order.rescale == "rescale_skip":
        delta = float(RESCALE_SKIP_DELTA)
        if fused_fma:
            w("neg_m_prev_s = _mul_rn(-m_cur, log2_scale)")
            w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (_fma_rn(tile_max, log2_scale, neg_m_prev_s) > F32({delta!r})))")
        elif scale_in_exp:
            w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (_mul_rn(_sub_rn(tile_max, m_cur), log2_scale) > F32({delta!r})))")
        else:
            w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (tile_max > _add_rn(m_cur, F32({delta!r}))))")
        w("new_max = cute.arch.fmax(m_cur, tile_max) if should_advance else m_cur")
    else:
        w("new_max = cute.arch.fmax(m_cur, tile_max)")
    w("eff_max = new_max if has_valid else F32(0.0)")
    if fused_fma:
        w("neg_m_scaled = _mul_rn(-eff_max, log2_scale)")
        w("rho_raw = _ex2_hw(_fma_rn(m_cur, log2_scale, neg_m_scaled))")
    elif scale_in_exp:
        if return_neg_m_scaled:
            w("neg_m_scaled = F32(0.0)")
        w("rho_raw = _ex2_hw(_mul_rn(_sub_rn(m_cur, eff_max), log2_scale))")
    else:
        if return_neg_m_scaled:
            w("neg_m_scaled = F32(0.0)")
        w("rho_raw = _ex2_hw(_sub_rn(m_cur, eff_max))")
    w("rho = rho_raw if has_valid else F32(1.0)")
    w("m_next = new_max if has_valid else m_cur")
    if order.rescale in ("skip_unit", "threshold", "rescale_skip"):
        w("do_rescale = has_valid and (rho != F32(1.0))")
    else:
        w("do_rescale = has_valid")
    if return_neg_m_scaled:
        w("return m_next, eff_max, neg_m_scaled, rho, has_valid, do_rescale")
    else:
        w("return m_next, eff_max, rho, has_valid, do_rescale")


def ptx_add_rn(a: str, b: str) -> str:
    return f"cute.arch.inline_ptx('add.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[{a}, {b}])"


def ptx_sub_rn(a: str, b: str) -> str:
    return f"cute.arch.inline_ptx('sub.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[{a}, {b}])"


def ptx_mul_rn(a: str, b: str) -> str:
    return f"cute.arch.inline_ptx('mul.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[{a}, {b}])"


def ptx_fma_rn(a: str, b: str, c: str) -> str:
    return f"cute.arch.inline_ptx('fma.rn.f32 {{$w0}}, {{$r0}}, {{$r1}}, {{$r2}};', write_only_types=[cutlass.Float32], read_only_args=[{a}, {b}, {c}])"


def ptx_rcp_rn(a: str) -> str:
    return f"cute.arch.inline_ptx('rcp.rn.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[{a}])"


def ptx_div_rn(a: str, b: str) -> str:
    return f"cute.arch.inline_ptx('div.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[{a}, {b}])"


def ptx_ex2_approx_ftz(a: str) -> str:
    return f"cute.arch.inline_ptx('ex2.approx.ftz.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[{a}])"


def ptx_lg2_approx_ftz(a: str) -> str:
    return f"cute.arch.inline_ptx('lg2.approx.ftz.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[{a}])"


def emit_ptx_float_helpers(
    w,
    *,
    pure: bool = False,
    emit_ex2_emu: bool = False,
    emit_ex2_emu_f32x2: bool = False,
    emit_ex2_emu_f32x2_fast: bool = False,
    emit_v5_helpers: bool = False,
    emit_tanh: bool = False,
) -> None:
    """Emit tiny ``@cute.jit`` wrappers around explicit PTX ``.rn`` / ``.approx.ftz`` ops.

    When ``pure=True``, passes ``has_side_effects=False`` to ``cute.arch.inline_ptx``
    so LLVM/ptxas can schedule SFU/FPU pipelines without volatile barriers or redundant ``mov.f32``
    wrappers while preserving exact IEEE ``.rn`` / ``.approx.ftz`` PTX instructions.
    When ``emit_ex2_emu=True``, also emits ``_ex2_emu`` (zero-XU degree-4 FMA exp2 polynomial).
    """
    se = ", has_side_effects=False" if pure else ""
    w("@cute.jit")
    w("def _add_rn(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('add.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[a, b]{se})")
    w("")
    w("@cute.jit")
    w("def _sub_rn(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('sub.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[a, b]{se})")
    w("")
    w("@cute.jit")
    w("def _mul_rn(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('mul.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[a, b]{se})")
    w("")
    w("@cute.jit")
    w("def _fma_rn(a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('fma.rn.f32 {{$w0}}, {{$r0}}, {{$r1}}, {{$r2}};', write_only_types=[cutlass.Float32], read_only_args=[a, b, c]{se})")
    w("")
    w("@cute.jit")
    w("def _rcp_rn(a: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('rcp.rn.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[a]{se})")
    w("")
    w("@cute.jit")
    w("def _div_rn(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('div.rn.f32 {{$w0}}, {{$r0}}, {{$r1}};', write_only_types=[cutlass.Float32], read_only_args=[a, b]{se})")
    w("")
    w("@cute.jit")
    w("def _ex2_hw(a: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('ex2.approx.ftz.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[a]{se})")
    w("")
    w("@cute.jit")
    w("def _lg2_hw(a: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('lg2.approx.ftz.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[a]{se})")
    w("")
    if emit_tanh:
        w("@cute.jit")
        w("def _tanh_approx(a: cutlass.Float32) -> cutlass.Float32:")
        with w.block():
            w(f"return cute.arch.inline_ptx('tanh.approx.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[a]{se})")
        w("")
    if pure:
        w("@cute.jit")
        w("def _cvt_bf16x2(lo: cutlass.Float32, hi: cutlass.Float32) -> cutlass.Uint32:")
        with w.block():
            # PTX ISA: cvt.rn.bf16x2.f32 d, a, b -> d[31:16] = bf16(a), d[15:0] = bf16(b)
            w("return cute.arch.inline_ptx('cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};', write_only_types=[cutlass.Uint32], read_only_args=[lo, hi], has_side_effects=False)")
        w("")
    if emit_ex2_emu:
        c0h, c1h, c2h, c3h, c4h = ("0f" + h[2:].upper() for h in EX2_EMU_COEFFS_HEX)
        m_hex = "0f" + EX2_EMU_MAGIC_BIAS_HEX[2:].upper()
        fl_hex = "0f" + EX2_EMU_FLOOR_HEX[2:].upper()
        ptx_emu = (
            "{ .reg .pred p_uf; .reg .f32 z, nf, f, p, sc, r; .reg .u32 zu, su; "
            f"setp.lt.f32 p_uf, {{$r0}}, {fl_hex}; "
            f"add.rn.f32 z, {{$r0}}, {m_hex}; "
            f"sub.rn.f32 nf, z, {m_hex}; "
            "sub.rn.f32 f, {$r0}, nf; "
            f"fma.rn.f32 p, {c4h}, f, {c3h}; "
            f"fma.rn.f32 p, p, f, {c2h}; "
            f"fma.rn.f32 p, p, f, {c1h}; "
            f"fma.rn.f32 p, p, f, {c0h}; "
            "mov.b32 zu, z; "
            "shl.b32 su, zu, 23; "
            "mov.b32 sc, su; "
            "mul.rn.f32 r, p, sc; "
            "selp.f32 {$w0}, 0f00000000, r, p_uf; }"
        )
        w("@cute.jit")
        w("def _ex2_emu(a: cutlass.Float32) -> cutlass.Float32:")
        with w.block():
            w(f"return cute.arch.inline_ptx({ptx_emu!r}, write_only_types=[cutlass.Float32], read_only_args=[a]{se})")
        w("")
    if emit_ex2_emu_f32x2:
        def _pack64(h32: str) -> str:
            raw = h32[2:].lower().zfill(8)
            return f"0x{raw}{raw}"

        d0_64, d1_64, d2_64, d3_64 = (_pack64(h) for h in EX2_EMU_DEG3_COEFFS_HEX)
        mb_64 = _pack64(EX2_EMU_MAGIC_BIAS_HEX)
        fl_hex = "0f" + EX2_EMU_FLOOR_HEX[2:].upper()
        ptx_emu2 = (
            "{ .reg .b64 x2, mb2, z2, nf2, f2, p2, sc2, r2; "
            ".reg .b64 c3_2, c2_2, c1_2, c0_2; "
            ".reg .f32 r0, r1; .reg .u32 z0, z1, s0, s1; .reg .pred uf0, uf1; "
            "mov.b64 x2, {{$r0}, {$r1}}; "
            f"mov.b64 mb2, {mb_64}; "
            "add.rn.ftz.f32x2 z2, x2, mb2; "
            "sub.rn.ftz.f32x2 nf2, z2, mb2; "
            "sub.rn.ftz.f32x2 f2, x2, nf2; "
            f"mov.b64 c3_2, {d3_64}; "
            f"mov.b64 c2_2, {d2_64}; "
            f"mov.b64 c1_2, {d1_64}; "
            f"mov.b64 c0_2, {d0_64}; "
            "fma.rn.ftz.f32x2 p2, c3_2, f2, c2_2; "
            "fma.rn.ftz.f32x2 p2, p2, f2, c1_2; "
            "fma.rn.ftz.f32x2 p2, p2, f2, c0_2; "
            "mov.b64 {z0, z1}, z2; "
            "shl.b32 s0, z0, 23; "
            "shl.b32 s1, z1, 23; "
            "mov.b64 sc2, {s0, s1}; "
            "mul.rn.ftz.f32x2 r2, p2, sc2; "
            "mov.b64 {r0, r1}, r2; "
            f"setp.lt.f32 uf0, {{$r0}}, {fl_hex}; "
            f"setp.lt.f32 uf1, {{$r1}}, {fl_hex}; "
            "selp.f32 {$w0}, 0f00000000, r0, uf0; "
            "selp.f32 {$w1}, 0f00000000, r1, uf1; }"
        )
        w("@cute.jit")
        w("def _ex2_emu_f32x2(a0: cutlass.Float32, a1: cutlass.Float32):")
        with w.block():
            w(f"return cute.arch.inline_ptx({ptx_emu2!r}, write_only_types=[cutlass.Float32, cutlass.Float32], read_only_args=[a0, a1]{se})")
        w("")
    if emit_ex2_emu_f32x2_fast:
        emit_ex2_emu_f32x2_fast_helper(w, float_type="cutlass.Float32", se=se)
    if emit_v5_helpers:
        w("@cute.jit")
        w("def _fmax3(a: cutlass.Float32, b: cutlass.Float32, c: cutlass.Float32) -> cutlass.Float32:")
        with w.block():
            w(f"return cute.arch.inline_ptx('max.f32 {{$w0}}, {{$r0}}, {{$r1}}, {{$r2}};', write_only_types=[cutlass.Float32], read_only_args=[a, b, c]{se})")
        w("")
        w("@cute.jit")
        w("def _rcp_approx_ftz(a: cutlass.Float32) -> cutlass.Float32:")
        with w.block():
            w(f"return cute.arch.inline_ptx('rcp.approx.ftz.f32 {{$w0}}, {{$r0}};', write_only_types=[cutlass.Float32], read_only_args=[a]{se})")
        w("")
        w("@cute.jit")
        w("def _bar_arrive_64(bar_id: cutlass.Int32):")
        with w.block():
            w("cute.arch.inline_ptx('bar.arrive {$r0}, 64;', read_only_args=[bar_id])")
        w("")
        w("@cute.jit")
        w("def _bar_sync_64(bar_id: cutlass.Int32):")
        with w.block():
            w("cute.arch.inline_ptx('bar.sync {$r0}, 64;', read_only_args=[bar_id])")
        w("")


def emit_single_thread_row_softmax(w, order: SoftmaxOrder, *, v2: bool = False, fused_bf16: bool = False, compact_b128: bool = False, inplace_gather: bool = False) -> None:
    """Emit single-thread (zero warp primitive) row-softmax helpers obeying ``order`` exactly.

    Shared verbatim between:
      1. The desk ``sm_120a`` row-softmax harness (verified bit-for-bit
         against ``softmax_replay.py``).
      2. The SM100/SM103 ``tcgen05`` attention emitter.

    When ``v2=True``:
      - 4-way tree ``fmax`` (IEEE-exact, 4x lower latency).
      - Branchless ``ex2.approx.ftz.f32`` loop relying on exact ``ex2(-inf) == +0.0``.
    When ``fused_bf16=True`` (requires ``v2=True`` and ``pure=True`` float helpers):
      - Splits block softmax into ``_row_softmax_max_rho`` (enabling early ``rho`` commit
        before ``ex2``) and ``_row_softmax_exp_sum_pack_bf16`` (fused 8-element loop using
        packed ``sub_packed_f32x2``/``mul_packed_f32x2`` with ``rnd='rn'``, exact declared
        reduction order, and in-place ``cvt.rn.bf16x2.f32`` packing into ``row_p_u32``).
    When ``compact_b128=True`` (with ``v2=True, fused_bf16=True`` and ``order.block >= 128``):
      - Emits compact 32-element chunk helpers that reduce I-cache pressure while keeping 0 B stack.
    """
    if v2:
        _emit_ptx_row_softmax(w, order, fused_bf16=fused_bf16, compact_b128=compact_b128, inplace_gather=inplace_gather)
        return
    bc = order.block
    n_groups = bc // 8
    use_fma_denom = "denom_update" in order.fma_sites
    scale_in_exp = order.scale == "exponent"

    w("@cute.jit")
    w("def _row_softmax_block(row_s: cute.Tensor, row_p: cute.Tensor, m_cur: cutlass.Float32, d_cur: cutlass.Float32, log2_scale: cutlass.Float32):")
    with w.block():
        w("F32 = cutlass.Float32")
        # 1. Row max across all `bc` lanes (order-independent for IEEE fmax with finite/-inf)
        w("tile_max = F32(-F32.inf)")
        w(f"for c in cutlass.range_constexpr({bc}):")
        with w.block():
            w("tile_max = cute.arch.fmax(tile_max, row_s[c])")
        w("has_valid = tile_max > -F32.inf")
        if order.rescale == "threshold":
            # Only advance maximum when first valid block or tile_max > m_cur + threshold
            thresh = float(THRESHOLD_RESCALE_DELTA)
            w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (tile_max > _add_rn(m_cur, F32({thresh!r}))))")
            w("new_max = cute.arch.fmax(m_cur, tile_max) if should_advance else m_cur")
        elif order.rescale == "rescale_skip":
            delta = float(RESCALE_SKIP_DELTA)
            if scale_in_exp:
                w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (_mul_rn(_sub_rn(tile_max, m_cur), log2_scale) > F32({delta!r})))")
            else:
                w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (tile_max > _add_rn(m_cur, F32({delta!r}))))")
            w("new_max = cute.arch.fmax(m_cur, tile_max) if should_advance else m_cur")
        else:
            w("new_max = cute.arch.fmax(m_cur, tile_max)")
        w("eff_max = new_max if has_valid else F32(0.0)")
        if scale_in_exp:
            w("rho = _ex2_hw(_mul_rn(_sub_rn(m_cur, eff_max), log2_scale)) if has_valid else F32(1.0)")
        else:
            w("rho = _ex2_hw(_sub_rn(m_cur, eff_max)) if has_valid else F32(1.0)")
        # 2. Compute u[c] = exp2(...)
        if order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25"):
            w(f"for c in cutlass.range_constexpr(0, {bc}, 2):")
            with w.block():
                if scale_in_exp:
                    w("a0 = _mul_rn(_sub_rn(row_s[c], eff_max), log2_scale)")
                    w("a1 = _mul_rn(_sub_rn(row_s[c + 1], eff_max), log2_scale)")
                else:
                    w("a0 = _sub_rn(row_s[c], eff_max)")
                    w("a1 = _sub_rn(row_s[c + 1], eff_max)")
                if order.exp == "fma_emu_f32x2":
                    n_ch = max(1, bc // 32)
                    if n_ch >= 4:
                        cond = f"(1 <= (c // 32) <= {n_ch - 2}) and ((c & 7) == 0)"
                    else:
                        cond = "((c // 32) == 0) and ((c & 7) == 0)"
                else:
                    cond = "(c & 7) == 0"
                w(f"if cutlass.const_expr({cond}):")
                with w.block():
                    w("e0, e1 = _ex2_emu_f32x2(a0, a1)")
                    w("row_p[c] = e0 if has_valid else F32(0.0)")
                    w("row_p[c + 1] = e1 if has_valid else F32(0.0)")
                w("else:")
                with w.block():
                    w("row_p[c] = _ex2_hw(a0) if has_valid else F32(0.0)")
                    w("row_p[c + 1] = _ex2_hw(a1) if has_valid else F32(0.0)")
        else:
            w(f"for c in cutlass.range_constexpr({bc}):")
            with w.block():
                if scale_in_exp:
                    w("arg = _mul_rn(_sub_rn(row_s[c], eff_max), log2_scale)")
                else:
                    w("arg = _sub_rn(row_s[c], eff_max)")
                if order.exp == "hardware":
                    w("row_p[c] = _ex2_hw(arg) if has_valid else F32(0.0)")
                elif order.exp == "fma_emu_4":
                    w("if cutlass.const_expr((c & 3) == 0):")
                    with w.block():
                        w("row_p[c] = _ex2_emu(arg) if has_valid else F32(0.0)")
                    w("else:")
                    with w.block():
                        w("row_p[c] = _ex2_hw(arg) if has_valid else F32(0.0)")
                else:
                    w("if cutlass.const_expr((c & 15) in (0, 3, 6, 9, 12)):")
                    with w.block():
                        w("row_p[c] = _ex2_emu(arg) if has_valid else F32(0.0)")
                    w("else:")
                    with w.block():
                        w("row_p[c] = _ex2_hw(arg) if has_valid else F32(0.0)")
        # 3. Row sum in declared SoftmaxOrder.row_sum order
        if order.row_sum == "thread_chain+quad":
            w("q0 = F32(0.0)")
            w("q1 = F32(0.0)")
            w("q2 = F32(0.0)")
            w("q3 = F32(0.0)")
            w(f"for g in cutlass.range_constexpr({n_groups}):")
            with w.block():
                w("q0 = _add_rn(_add_rn(q0, row_p[g * 8 + 0]), row_p[g * 8 + 1])")
                w("q1 = _add_rn(_add_rn(q1, row_p[g * 8 + 2]), row_p[g * 8 + 3])")
                w("q2 = _add_rn(_add_rn(q2, row_p[g * 8 + 4]), row_p[g * 8 + 5])")
                w("q3 = _add_rn(_add_rn(q3, row_p[g * 8 + 6]), row_p[g * 8 + 7])")
            w("tile_sum = _add_rn(_add_rn(q0, q2), _add_rn(q1, q3))")
        else:
            # "linear": plain left-to-right chain 0..bc-1
            w("tile_sum = F32(0.0)")
            w(f"for c in cutlass.range_constexpr({bc}):")
            with w.block():
                w("tile_sum = _add_rn(tile_sum, row_p[c])")
        # 4. Update running (m, d) with declared fma_sites
        if use_fma_denom:
            w("d_upd = _fma_rn(rho, d_cur, tile_sum)")
        else:
            w("d_upd = _add_rn(_mul_rn(rho, d_cur), tile_sum)")
        w("m_next = new_max if has_valid else m_cur")
        w("d_next = d_upd if has_valid else d_cur")
        if order.rescale == "skip_unit":
            w("do_rescale = has_valid and (rho != F32(1.0))")
        elif order.rescale in ("threshold", "rescale_skip"):
            w("do_rescale = has_valid and (rho != F32(1.0))")
        else:
            w("do_rescale = has_valid")
        w("return m_next, d_next, rho, do_rescale")
    w("")

    w("@cute.jit")
    w("def _row_softmax_finish_lse(m_cur: cutlass.Float32, d_cur: cutlass.Float32, log2_scale: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w("F32 = cutlass.Float32")
        w("out = F32(-F32.inf)")
        w("if d_cur > F32(0.0):")
        with w.block():
            if scale_in_exp:
                w(f"out = _mul_rn(_add_rn(_mul_rn(m_cur, log2_scale), _lg2_hw(d_cur)), F32({LN2_F32!r}))")
            else:
                w(f"out = _mul_rn(_add_rn(m_cur, _lg2_hw(d_cur)), F32({LN2_F32!r}))")
        w("return out")
    w("")

    w("@cute.jit")
    w("def _row_softmax_finish_o(o_reg: cute.Tensor, d_cur: cutlass.Float32, head_dim: cutlass.Constexpr):")
    with w.block():
        w("F32 = cutlass.Float32")
        w("if d_cur > F32(0.0):")
        with w.block():
            if order.finish == "rcp_rn_mul":
                w("inv_d = _rcp_rn(d_cur)")
                w("for d in cutlass.range_constexpr(head_dim):")
                with w.block():
                    w("o_reg[d] = _mul_rn(o_reg[d], inv_d)")
            else:
                w("for d in cutlass.range_constexpr(head_dim):")
                with w.block():
                    w("o_reg[d] = _div_rn(o_reg[d], d_cur)")
    w("")


def _emit_ptx_row_softmax(w, order: SoftmaxOrder, *, fused_bf16: bool = False, compact_b128: bool = False, inplace_gather: bool = False) -> None:
    """Bit-exact branchless pure-PTX single-thread row-softmax codegen.

    Preserves every IEEE-754 operation and rounding point of ``order`` (0 bit diffs vs v1):
      - Pure ``has_side_effects=False`` PTX helpers (0 volatile scheduling barriers, 0 ``mov.f32``).
      - 4-way tree ``fmax`` (IEEE-exact for finite / -inf, 4x shorter latency chain).
      - Completely branchless ``ex2.approx.ftz.f32`` loop: relies on exact hardware
        ``ex2(-inf) == +0.0`` (0x00000000) when ``has_valid == False`` and ``eff_max == 0.0``,
        eliminating ALL 128 conditional branches and basic-block splits of v1!
      - 4 independent quad-chain accumulators ``(q0, q1, q2, q3)`` for full ILP.
      - When ``fused_bf16=True``, emits split ``_row_softmax_max_rho`` +
        ``_row_softmax_exp_sum_pack_bf16`` with packed ``f32x2`` arithmetic and in-place
        ``cvt.rn.bf16x2.f32`` packing directly into ``row_p_u32`` (aliased over ``row_s``).
    """
    bc = order.block
    n_groups = bc // 8
    use_fma_denom = "denom_update" in order.fma_sites
    scale_in_exp = order.scale == "exponent"

    if fused_bf16:
        w("@cute.jit")
        w("def _row_softmax_max_rho(row_s: cute.Tensor, m_cur: cutlass.Float32, log2_scale: cutlass.Float32):")
        with w.block():
            w("F32 = cutlass.Float32")
            w("m0 = F32(-F32.inf)")
            w("m1 = F32(-F32.inf)")
            w("m2 = F32(-F32.inf)")
            w("m3 = F32(-F32.inf)")
            w(f"for c in cutlass.range_constexpr(0, {bc}, 4):")
            with w.block():
                w("m0 = cute.arch.fmax(m0, row_s[c + 0])")
                w("m1 = cute.arch.fmax(m1, row_s[c + 1])")
                w("m2 = cute.arch.fmax(m2, row_s[c + 2])")
                w("m3 = cute.arch.fmax(m3, row_s[c + 3])")
            w("tile_max = cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))")
            emit_softmax_max_rescale_body(w, order, scale_in_exp=scale_in_exp, fused_fma=False, return_neg_m_scaled=False)
        w("")

        w("@cute.jit")
        if order.row_sum == "thread_chain+quad":
            w("def _row_softmax_exp_sum_pack_chunk32(row_s: cute.Tensor, row_p_u32: cute.Tensor, eff_max: cutlass.Float32, q0: cutlass.Float32, q1: cutlass.Float32, q2: cutlass.Float32, q3: cutlass.Float32, log2_scale: cutlass.Float32, s_base: cutlass.Constexpr, p_base: cutlass.Constexpr):")
        else:
            w("def _row_softmax_exp_sum_pack_chunk32(row_s: cute.Tensor, row_p_u32: cute.Tensor, eff_max: cutlass.Float32, tile_sum: cutlass.Float32, log2_scale: cutlass.Float32, s_base: cutlass.Constexpr, p_base: cutlass.Constexpr):")
        with w.block():
            w("em_pair = (eff_max, eff_max)")
            if scale_in_exp:
                w("ls_pair = (log2_scale, log2_scale)")
            if order.exp == "hardware":
                w("for g in cutlass.range_constexpr(4):")
                with w.block():
                    for pair_idx in range(4):
                        c0 = pair_idx * 2
                        c1 = pair_idx * 2 + 1
                        w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[s_base + g * 8 + {c0}], row_s[s_base + g * 8 + {c1}]), em_pair, rnd='rn')")
                        if scale_in_exp:
                            w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                        w("e0 = _ex2_hw(a0)")
                        w("e1 = _ex2_hw(a1)")
                        if order.row_sum == "thread_chain+quad":
                            w(f"q{pair_idx} = _add_rn(_add_rn(q{pair_idx}, e0), e1)")
                        else:
                            w("tile_sum = _add_rn(tile_sum, e0)")
                            w("tile_sum = _add_rn(tile_sum, e1)")
                        w(f"row_p_u32[p_base + g * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
            elif order.exp == "fma_emu_4":
                w("for g in cutlass.range_constexpr(4):")
                with w.block():
                    for pair_idx in range(4):
                        c0 = pair_idx * 2
                        c1 = pair_idx * 2 + 1
                        w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[s_base + g * 8 + {c0}], row_s[s_base + g * 8 + {c1}]), em_pair, rnd='rn')")
                        if scale_in_exp:
                            w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                        fn0 = "_ex2_emu" if is_ex2_emu_col(order.exp, c0) else "_ex2_hw"
                        fn1 = "_ex2_emu" if is_ex2_emu_col(order.exp, c1) else "_ex2_hw"
                        w(f"e0 = {fn0}(a0)")
                        w(f"e1 = {fn1}(a1)")
                        if order.row_sum == "thread_chain+quad":
                            w(f"q{pair_idx} = _add_rn(_add_rn(q{pair_idx}, e0), e1)")
                        else:
                            w("tile_sum = _add_rn(tile_sum, e0)")
                            w("tile_sum = _add_rn(tile_sum, e1)")
                        w(f"row_p_u32[p_base + g * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
            elif order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25"):
                w("for g in cutlass.range_constexpr(4):")
                with w.block():
                    for pair_idx in range(4):
                        c0 = pair_idx * 2
                        c1 = pair_idx * 2 + 1
                        w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[s_base + g * 8 + {c0}], row_s[s_base + g * 8 + {c1}]), em_pair, rnd='rn')")
                        if scale_in_exp:
                            w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                        if pair_idx == 0:
                            w("e0, e1 = _ex2_emu_f32x2(a0, a1)")
                        else:
                            w("e0 = _ex2_hw(a0)")
                            w("e1 = _ex2_hw(a1)")
                        if order.row_sum == "thread_chain+quad":
                            w(f"q{pair_idx} = _add_rn(_add_rn(q{pair_idx}, e0), e1)")
                        else:
                            w("tile_sum = _add_rn(tile_sum, e0)")
                            w("tile_sum = _add_rn(tile_sum, e1)")
                        w(f"row_p_u32[p_base + g * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
            else:
                w("for g_hi in cutlass.range_constexpr(2):")
                with w.block():
                    for g_lo in range(2):
                        g_expr = f"(g_hi * 2 + {g_lo})"
                        for pair_idx in range(4):
                            c0 = pair_idx * 2
                            c1 = pair_idx * 2 + 1
                            w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[s_base + {g_expr} * 8 + {c0}], row_s[s_base + {g_expr} * 8 + {c1}]), em_pair, rnd='rn')")
                            if scale_in_exp:
                                w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                            fn0 = "_ex2_emu" if is_ex2_emu_col(order.exp, g_lo * 8 + c0) else "_ex2_hw"
                            fn1 = "_ex2_emu" if is_ex2_emu_col(order.exp, g_lo * 8 + c1) else "_ex2_hw"
                            w(f"e0 = {fn0}(a0)")
                            w(f"e1 = {fn1}(a1)")
                            if order.row_sum == "thread_chain+quad":
                                w(f"q{pair_idx} = _add_rn(_add_rn(q{pair_idx}, e0), e1)")
                            else:
                                w("tile_sum = _add_rn(tile_sum, e0)")
                                w("tile_sum = _add_rn(tile_sum, e1)")
                            w(f"row_p_u32[p_base + {g_expr} * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
            if order.row_sum == "thread_chain+quad":
                w("return q0, q1, q2, q3")
            else:
                w("return tile_sum")
        w("")

        if order.exp == "fma_emu_f32x2":
            w("@cute.jit")
            if order.row_sum == "thread_chain+quad":
                w("def _row_softmax_exp_sum_pack_chunk32_hw(row_s: cute.Tensor, row_p_u32: cute.Tensor, eff_max: cutlass.Float32, q0: cutlass.Float32, q1: cutlass.Float32, q2: cutlass.Float32, q3: cutlass.Float32, log2_scale: cutlass.Float32, s_base: cutlass.Constexpr, p_base: cutlass.Constexpr):")
            else:
                w("def _row_softmax_exp_sum_pack_chunk32_hw(row_s: cute.Tensor, row_p_u32: cute.Tensor, eff_max: cutlass.Float32, tile_sum: cutlass.Float32, log2_scale: cutlass.Float32, s_base: cutlass.Constexpr, p_base: cutlass.Constexpr):")
            with w.block():
                w("em_pair = (eff_max, eff_max)")
                if scale_in_exp:
                    w("ls_pair = (log2_scale, log2_scale)")
                w("for g in cutlass.range_constexpr(4):")
                with w.block():
                    for pair_idx in range(4):
                        c0 = pair_idx * 2
                        c1 = pair_idx * 2 + 1
                        w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[s_base + g * 8 + {c0}], row_s[s_base + g * 8 + {c1}]), em_pair, rnd='rn')")
                        if scale_in_exp:
                            w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                        w("e0 = _ex2_hw(a0)")
                        w("e1 = _ex2_hw(a1)")
                        if order.row_sum == "thread_chain+quad":
                            w(f"q{pair_idx} = _add_rn(_add_rn(q{pair_idx}, e0), e1)")
                        else:
                            w("tile_sum = _add_rn(tile_sum, e0)")
                            w("tile_sum = _add_rn(tile_sum, e1)")
                        w(f"row_p_u32[p_base + g * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
                if order.row_sum == "thread_chain+quad":
                    w("return q0, q1, q2, q3")
                else:
                    w("return tile_sum")
            w("")

        w("@cute.jit")
        if order.row_sum == "thread_chain+quad":
            w("def _row_softmax_finish_denom(q0: cutlass.Float32, q1: cutlass.Float32, q2: cutlass.Float32, q3: cutlass.Float32, rho: cutlass.Float32, d_cur: cutlass.Float32, has_valid: cutlass.Boolean) -> cutlass.Float32:")
        else:
            w("def _row_softmax_finish_denom(tile_sum: cutlass.Float32, rho: cutlass.Float32, d_cur: cutlass.Float32, has_valid: cutlass.Boolean) -> cutlass.Float32:")
        with w.block():
            if order.row_sum == "thread_chain+quad":
                w("tile_sum = _add_rn(_add_rn(q0, q2), _add_rn(q1, q3))")
            if use_fma_denom:
                w("d_upd = _fma_rn(rho, d_cur, tile_sum)")
            else:
                w("d_upd = _add_rn(_mul_rn(rho, d_cur), tile_sum)")
            w("return d_upd if has_valid else d_cur")
        w("")

        if compact_b128 and bc >= 128:
            # Zero-spill static-indexed 32-element chunk gather from rmem row_s into a 32-float buffer:
            # lets callers roll `for ch in range(0, BS // 32, 1, unroll=1):` with ONE copy of exp2/sum/pack
            # and ZERO local-memory stack spills (GPU registers cannot be dynamically indexed).
            n_chunks = bc // 32
            w("@cute.jit")
            w("def _row_softmax_gather_chunk32(row_s: cute.Tensor, chunk_s: cute.Tensor, ch: cutlass.Int32):")
            with w.block():
                w("I32 = cutlass.Int32")
                for ci in range(n_chunks):
                    kw = "if" if ci == 0 else ("elif" if ci < n_chunks - 1 else "else")
                    if kw == "else":
                        w("else:")
                    else:
                        w(f"{kw} ch == I32({ci}):")
                    with w.block():
                        w("for i in cutlass.range_constexpr(32):")
                        with w.block():
                            w(f"chunk_s[i] = row_s[{ci * 32} + i]")
            w("")
            if order.exp != "hardware" or inplace_gather:
                # In-place 32-element gather into row_s[0..31] eliminates the separate 32-float chunk_s
                # register buffer (saving 32 regs so FMA-emulated / v4 unified softmax schedules with 0 B stack/spills!).
                w("@cute.jit")
                w("def _row_softmax_gather_chunk32_inplace(row_s: cute.Tensor, ch: cutlass.Int32):")
                with w.block():
                    w("I32 = cutlass.Int32")
                    for ci in range(1, n_chunks):
                        kw = "if" if ci == 1 else "elif"
                        w(f"{kw} ch == I32({ci}):")
                        with w.block():
                            w("for i in cutlass.range_constexpr(32):")
                            with w.block():
                                w(f"row_s[i] = row_s[{ci * 32} + i]")
                w("")

        w("@cute.jit")
        w("def _row_softmax_exp_sum_pack_bf16(row_s: cute.Tensor, row_p_u32: cute.Tensor, eff_max: cutlass.Float32, rho: cutlass.Float32, d_cur: cutlass.Float32, has_valid: cutlass.Boolean, log2_scale: cutlass.Float32) -> cutlass.Float32:")
        with w.block():
            w("F32 = cutlass.Float32")
            if compact_b128 and bc >= 128:
                w("I32 = cutlass.Int32")
                w("chunk_s = cute.make_rmem_tensor((32,), F32)")
                w("chunk_p_u32 = cute.make_tensor(cute.recast_ptr(chunk_s.iterator, dtype=cutlass.Uint32), cute.make_layout((16,)))")
                if order.row_sum == "thread_chain+quad":
                    w("q0 = F32(0.0)")
                    w("q1 = F32(0.0)")
                    w("q2 = F32(0.0)")
                    w("q3 = F32(0.0)")
                else:
                    w("tile_sum = F32(0.0)")
                w(f"for ch in range(0, {bc // 32}, 1, unroll=1):")
                with w.block():
                    w("_row_softmax_gather_chunk32(row_s, chunk_s, ch)")
                    if order.exp == "fma_emu_f32x2":
                        n_ch = bc // 32
                        w(f"if (ch >= I32(1)) and (ch <= I32({n_ch - 2})):")
                        with w.block():
                            if order.row_sum == "thread_chain+quad":
                                w("q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32(chunk_s, chunk_p_u32, eff_max, q0, q1, q2, q3, log2_scale, 0, 0)")
                            else:
                                w("tile_sum = _row_softmax_exp_sum_pack_chunk32(chunk_s, chunk_p_u32, eff_max, tile_sum, log2_scale, 0, 0)")
                        w("else:")
                        with w.block():
                            if order.row_sum == "thread_chain+quad":
                                w("q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32_hw(chunk_s, chunk_p_u32, eff_max, q0, q1, q2, q3, log2_scale, 0, 0)")
                            else:
                                w("tile_sum = _row_softmax_exp_sum_pack_chunk32_hw(chunk_s, chunk_p_u32, eff_max, tile_sum, log2_scale, 0, 0)")
                    elif order.row_sum == "thread_chain+quad":
                        w("q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32(chunk_s, chunk_p_u32, eff_max, q0, q1, q2, q3, log2_scale, 0, 0)")
                    else:
                        w("tile_sum = _row_softmax_exp_sum_pack_chunk32(chunk_s, chunk_p_u32, eff_max, tile_sum, log2_scale, 0, 0)")
                    for ci in range(bc // 32):
                        kw = "if" if ci == 0 else ("elif" if ci < (bc // 32) - 1 else "else")
                        if kw == "else":
                            w("else:")
                        else:
                            w(f"{kw} ch == I32({ci}):")
                        with w.block():
                            w("for j in cutlass.range_constexpr(16):")
                            with w.block():
                                w(f"row_p_u32[{ci * 16} + j] = chunk_p_u32[j]")
                if order.row_sum == "thread_chain+quad":
                    w("return _row_softmax_finish_denom(q0, q1, q2, q3, rho, d_cur, has_valid)")
                else:
                    w("return _row_softmax_finish_denom(tile_sum, rho, d_cur, has_valid)")
            elif order.row_sum == "thread_chain+quad":
                w("q0 = F32(0.0)")
                w("q1 = F32(0.0)")
                w("q2 = F32(0.0)")
                w("q3 = F32(0.0)")
                if order.exp == "fma_emu_f32x2":
                    n_ch = bc // 32
                    for ch_i in range(n_ch):
                        use_emu = (1 <= ch_i <= n_ch - 2) if n_ch >= 4 else (ch_i == 0)
                        fn_ch = "_row_softmax_exp_sum_pack_chunk32" if use_emu else "_row_softmax_exp_sum_pack_chunk32_hw"
                        w(f"q0, q1, q2, q3 = {fn_ch}(row_s, row_p_u32, eff_max, q0, q1, q2, q3, log2_scale, {ch_i * 32}, {ch_i * 16})")
                else:
                    w(f"for ch in cutlass.range_constexpr({bc // 32}):")
                    with w.block():
                        w("q0, q1, q2, q3 = _row_softmax_exp_sum_pack_chunk32(row_s, row_p_u32, eff_max, q0, q1, q2, q3, log2_scale, ch * 32, ch * 16)")
                w("return _row_softmax_finish_denom(q0, q1, q2, q3, rho, d_cur, has_valid)")
            else:
                w("tile_sum = F32(0.0)")
                if order.exp == "fma_emu_f32x2":
                    n_ch = bc // 32
                    for ch_i in range(n_ch):
                        use_emu = (1 <= ch_i <= n_ch - 2) if n_ch >= 4 else (ch_i == 0)
                        fn_ch = "_row_softmax_exp_sum_pack_chunk32" if use_emu else "_row_softmax_exp_sum_pack_chunk32_hw"
                        w(f"tile_sum = {fn_ch}(row_s, row_p_u32, eff_max, tile_sum, log2_scale, {ch_i * 32}, {ch_i * 16})")
                else:
                    w(f"for ch in cutlass.range_constexpr({bc // 32}):")
                    with w.block():
                        w("tile_sum = _row_softmax_exp_sum_pack_chunk32(row_s, row_p_u32, eff_max, tile_sum, log2_scale, ch * 32, ch * 16)")
                w("return _row_softmax_finish_denom(tile_sum, rho, d_cur, has_valid)")
        w("")
    else:
        w("@cute.jit")
        w("def _row_softmax_block(row_s: cute.Tensor, row_p: cute.Tensor, m_cur: cutlass.Float32, d_cur: cutlass.Float32, log2_scale: cutlass.Float32):")
        with w.block():
            w("F32 = cutlass.Float32")
            # 1. 4-way tree fmax (exact, 4x shorter latency chain)
            w("m0 = F32(-F32.inf)")
            w("m1 = F32(-F32.inf)")
            w("m2 = F32(-F32.inf)")
            w("m3 = F32(-F32.inf)")
            w(f"for c in cutlass.range_constexpr(0, {bc}, 4):")
            with w.block():
                w("m0 = cute.arch.fmax(m0, row_s[c + 0])")
                w("m1 = cute.arch.fmax(m1, row_s[c + 1])")
                w("m2 = cute.arch.fmax(m2, row_s[c + 2])")
                w("m3 = cute.arch.fmax(m3, row_s[c + 3])")
            w("tile_max = cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))")
            w("has_valid = tile_max > -F32.inf")
            if order.rescale == "threshold":
                thresh = float(THRESHOLD_RESCALE_DELTA)
                w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (tile_max > _add_rn(m_cur, F32({thresh!r}))))")
                w("new_max = cute.arch.fmax(m_cur, tile_max) if should_advance else m_cur")
            elif order.rescale == "rescale_skip":
                delta = float(RESCALE_SKIP_DELTA)
                if scale_in_exp:
                    w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (_mul_rn(_sub_rn(tile_max, m_cur), log2_scale) > F32({delta!r})))")
                else:
                    w(f"should_advance = has_valid and ((m_cur == -F32.inf) or (tile_max > _add_rn(m_cur, F32({delta!r}))))")
                w("new_max = cute.arch.fmax(m_cur, tile_max) if should_advance else m_cur")
            else:
                w("new_max = cute.arch.fmax(m_cur, tile_max)")
            w("eff_max = new_max if has_valid else F32(0.0)")
            if scale_in_exp:
                w("rho_raw = _ex2_hw(_mul_rn(_sub_rn(m_cur, eff_max), log2_scale))")
            else:
                w("rho_raw = _ex2_hw(_sub_rn(m_cur, eff_max))")
            w("rho = rho_raw if has_valid else F32(1.0)")
            # 2. Branchless exp2: when not has_valid, every row_s[c] == -inf, eff_max == 0.0 -> ex2(-inf) == +0.0 exact!
            if order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25"):
                w(f"for c in cutlass.range_constexpr(0, {bc}, 2):")
                with w.block():
                    if scale_in_exp:
                        w("a0 = _mul_rn(_sub_rn(row_s[c], eff_max), log2_scale)")
                        w("a1 = _mul_rn(_sub_rn(row_s[c + 1], eff_max), log2_scale)")
                    else:
                        w("a0 = _sub_rn(row_s[c], eff_max)")
                        w("a1 = _sub_rn(row_s[c + 1], eff_max)")
                    if order.exp == "fma_emu_f32x2":
                        n_ch = max(1, bc // 32)
                        if n_ch >= 4:
                            cond = f"(1 <= (c // 32) <= {n_ch - 2}) and ((c & 7) == 0)"
                        else:
                            cond = "((c // 32) == 0) and ((c & 7) == 0)"
                    else:
                        cond = "(c & 7) == 0"
                    w(f"if cutlass.const_expr({cond}):")
                    with w.block():
                        w("e0, e1 = _ex2_emu_f32x2(a0, a1)")
                        w("row_p[c] = e0")
                        w("row_p[c + 1] = e1")
                    w("else:")
                    with w.block():
                        w("row_p[c] = _ex2_hw(a0)")
                        w("row_p[c + 1] = _ex2_hw(a1)")
            else:
                w(f"for c in cutlass.range_constexpr({bc}):")
                with w.block():
                    if scale_in_exp:
                        w("arg = _mul_rn(_sub_rn(row_s[c], eff_max), log2_scale)")
                    else:
                        w("arg = _sub_rn(row_s[c], eff_max)")
                    if order.exp == "hardware":
                        w("row_p[c] = _ex2_hw(arg)")
                    elif order.exp == "fma_emu_4":
                        w("if cutlass.const_expr((c & 3) == 0):")
                        with w.block():
                            w("row_p[c] = _ex2_emu(arg)")
                        w("else:")
                        with w.block():
                            w("row_p[c] = _ex2_hw(arg)")
                    else:
                        w("if cutlass.const_expr((c & 15) in (0, 3, 6, 9, 12)):")
                        with w.block():
                            w("row_p[c] = _ex2_emu(arg)")
                        w("else:")
                        with w.block():
                            w("row_p[c] = _ex2_hw(arg)")
            # 3. Row sum in exact declared order
            if order.row_sum == "thread_chain+quad":
                w("q0 = F32(0.0)")
                w("q1 = F32(0.0)")
                w("q2 = F32(0.0)")
                w("q3 = F32(0.0)")
                w(f"for g in cutlass.range_constexpr({n_groups}):")
                with w.block():
                    w("q0 = _add_rn(_add_rn(q0, row_p[g * 8 + 0]), row_p[g * 8 + 1])")
                    w("q1 = _add_rn(_add_rn(q1, row_p[g * 8 + 2]), row_p[g * 8 + 3])")
                    w("q2 = _add_rn(_add_rn(q2, row_p[g * 8 + 4]), row_p[g * 8 + 5])")
                    w("q3 = _add_rn(_add_rn(q3, row_p[g * 8 + 6]), row_p[g * 8 + 7])")
                w("tile_sum = _add_rn(_add_rn(q0, q2), _add_rn(q1, q3))")
            else:
                w("tile_sum = F32(0.0)")
                w(f"for c in cutlass.range_constexpr({bc}):")
                with w.block():
                    w("tile_sum = _add_rn(tile_sum, row_p[c])")
            # 4. Update running (m, d)
            if use_fma_denom:
                w("d_upd = _fma_rn(rho, d_cur, tile_sum)")
            else:
                w("d_upd = _add_rn(_mul_rn(rho, d_cur), tile_sum)")
            w("m_next = new_max if has_valid else m_cur")
            w("d_next = d_upd if has_valid else d_cur")
            if order.rescale in ("skip_unit", "threshold", "rescale_skip"):
                w("do_rescale = has_valid and (rho != F32(1.0))")
            else:
                w("do_rescale = has_valid")
            w("return m_next, d_next, rho, do_rescale")
        w("")

    w("@cute.jit")
    w("def _row_softmax_finish_lse(m_cur: cutlass.Float32, d_cur: cutlass.Float32, log2_scale: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w("F32 = cutlass.Float32")
        w("out = F32(-F32.inf)")
        w("if d_cur > F32(0.0):")
        with w.block():
            if scale_in_exp:
                w(f"out = _mul_rn(_add_rn(_mul_rn(m_cur, log2_scale), _lg2_hw(d_cur)), F32({LN2_F32!r}))")
            else:
                w(f"out = _mul_rn(_add_rn(m_cur, _lg2_hw(d_cur)), F32({LN2_F32!r}))")
        w("return out")
    w("")

    w("@cute.jit")
    w("def _row_softmax_finish_o(o_reg: cute.Tensor, d_cur: cutlass.Float32, head_dim: cutlass.Constexpr):")
    with w.block():
        w("F32 = cutlass.Float32")
        w("if d_cur > F32(0.0):")
        with w.block():
            if order.finish == "rcp_rn_mul":
                w("inv_d = _rcp_rn(d_cur)")
                w("for d in cutlass.range_constexpr(head_dim):")
                with w.block():
                    w("o_reg[d] = _mul_rn(o_reg[d], inv_d)")
            else:
                w("for d in cutlass.range_constexpr(head_dim):")
                with w.block():
                    w("o_reg[d] = _div_rn(o_reg[d], d_cur)")
    w("")


def emit_ring_row_softmax_helpers(
    w,
    order: SoftmaxOrder,
    *,
    emit_all_emu: bool = False,
    override_log2_scores: bool = False,
) -> None:
    """Emit FA4-inspired v5 register-resident 4x32 softmax helpers with deferred row_sum.

    Technique credit: FA4 SM100 forward unrolled 4x32 register-resident softmax, 3-input fmax,
    split P commit (cols 0..95 before 96..127), and deferred row_sum overlapped behind PV MMA.

    - In bit-exact default (``order.scale == 'scores'``, ``order.row_sum == 'thread_chain+quad'``):
      stores ``p_f32`` in-place in ``row_s[0..BS-1]`` (0 extra regs) and runs the exact declared
      ``thread_chain+quad`` row_sum AFTER P commit (0 bit diffs vs ``r32_exact`` / ``sm_120a``).
    - Under opt-in ``OPT_CONTRACT('attn_fast_softmax')`` (``order.scale == 'fused_fma'``,
      ``order.row_sum == 'f32x2_quad'``): runs raw unscaled ``row_max`` via ``_fmax3``, fused
      ``fma.rn.f32x2(s, log2_scale, -m * log2_scale)``, and packed ``f32x2_quad`` row_sum (64 FADD2).
    """
    bc = order.block
    n_groups = bc // 8
    use_fma_denom = "denom_update" in order.fma_sites
    scale_in_exp = False if override_log2_scores else (order.scale == "exponent")
    fused_fma = False if override_log2_scores else (order.scale == "fused_fma")
    emu_fn = (
        "_ex2_emu_f32x2_fast"
        if order.exp == "fma_emu_f32x2_fast"
        else ("_ex2_emu_f32x2" if order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25") else "_ex2_emu")
    )

    # 1. Row max (4-way _fmax3) + rho + neg_m_scaled
    w("@cute.jit")
    w("def _v5_row_max_rho(row_s: cute.Tensor, m_cur: cutlass.Float32, log2_scale: cutlass.Float32):")
    with w.block():
        w("F32 = cutlass.Float32")
        w("m0 = row_s[0]")
        w("m1 = row_s[1]")
        w("m2 = row_s[2]")
        w("m3 = row_s[3]")
        w("m0 = cute.arch.fmax(m0, row_s[4])")
        w("m1 = cute.arch.fmax(m1, row_s[5])")
        w("m2 = cute.arch.fmax(m2, row_s[6])")
        w("m3 = cute.arch.fmax(m3, row_s[7])")
        w(f"for c in cutlass.range_constexpr(8, {bc}, 8):")
        with w.block():
            w("m0 = _fmax3(m0, row_s[c + 0], row_s[c + 4])")
            w("m1 = _fmax3(m1, row_s[c + 1], row_s[c + 5])")
            w("m2 = _fmax3(m2, row_s[c + 2], row_s[c + 6])")
            w("m3 = _fmax3(m3, row_s[c + 3], row_s[c + 7])")
        w("tile_max = _fmax3(m0, m1, cute.arch.fmax(m2, m3))")
        emit_softmax_max_rescale_body(w, order, scale_in_exp=scale_in_exp, fused_fma=fused_fma, return_neg_m_scaled=True)
    w("")

    # 2. In-place 32-element exp2 + BF16x2 pack (writes p_f32 back into row_s[s_base..s_base+31], 0 extra regs!)
    def _emit_chunk_fn(fn_name: str, use_emu_here: bool) -> None:
        w("@cute.jit")
        w(f"def {fn_name}(row_s: cute.Tensor, row_p_ch_u32: cute.Tensor, eff_max: cutlass.Float32, neg_m_scaled: cutlass.Float32, log2_scale: cutlass.Float32, s_base: cutlass.Constexpr):")
        with w.block():
            if fused_fma:
                w("ls_pair = (log2_scale, log2_scale)")
                w("nm_pair = (neg_m_scaled, neg_m_scaled)")
            else:
                w("em_pair = (eff_max, eff_max)")
                if scale_in_exp:
                    w("ls_pair = (log2_scale, log2_scale)")
            if use_emu_here and order.exp == "fma_emu_3":
                w("for g_hi in cutlass.range_constexpr(2):")
                with w.block():
                    for g_lo in range(2):
                        g_expr = f"(g_hi * 2 + {g_lo})"
                        for pair_idx in range(4):
                            c0 = pair_idx * 2
                            c1 = pair_idx * 2 + 1
                            idx0 = f"s_base + {g_expr} * 8 + {c0}"
                            idx1 = f"s_base + {g_expr} * 8 + {c1}"
                            if fused_fma:
                                w(f"a0, a1 = cute.arch.fma_packed_f32x2((row_s[{idx0}], row_s[{idx1}]), ls_pair, nm_pair, rnd='rn')")
                            else:
                                w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[{idx0}], row_s[{idx1}]), em_pair, rnd='rn')")
                                if scale_in_exp:
                                    w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                            fn0 = "_ex2_emu" if is_ex2_emu_col(order.exp, g_lo * 8 + c0) else "_ex2_hw"
                            fn1 = "_ex2_emu" if is_ex2_emu_col(order.exp, g_lo * 8 + c1) else "_ex2_hw"
                            w(f"e0 = {fn0}(a0)")
                            w(f"e1 = {fn1}(a1)")
                            w(f"row_s[{idx0}] = e0")
                            w(f"row_s[{idx1}] = e1")
                            w(f"row_p_ch_u32[{g_expr} * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
            else:
                w("for g in cutlass.range_constexpr(4):")
                with w.block():
                    for pair_idx in range(4):
                        c0 = pair_idx * 2
                        c1 = pair_idx * 2 + 1
                        idx0 = f"s_base + g * 8 + {c0}"
                        idx1 = f"s_base + g * 8 + {c1}"
                        if fused_fma:
                            w(f"a0, a1 = cute.arch.fma_packed_f32x2((row_s[{idx0}], row_s[{idx1}]), ls_pair, nm_pair, rnd='rn')")
                        else:
                            w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[{idx0}], row_s[{idx1}]), em_pair, rnd='rn')")
                            if scale_in_exp:
                                w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                        if use_emu_here and order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25", "fma_emu_f32x2_fast") and pair_idx == 0:
                            w(f"e0, e1 = {emu_fn}(a0, a1)")
                        elif use_emu_here and order.exp == "fma_emu_4":
                            fn0 = "_ex2_emu" if is_ex2_emu_col(order.exp, c0) else "_ex2_hw"
                            fn1 = "_ex2_emu" if is_ex2_emu_col(order.exp, c1) else "_ex2_hw"
                            w(f"e0 = {fn0}(a0)")
                            w(f"e1 = {fn1}(a1)")
                        else:
                            w("e0 = _ex2_hw(a0)")
                            w("e1 = _ex2_hw(a1)")
                        w(f"row_s[{idx0}] = e0")
                        w(f"row_s[{idx1}] = e1")
                        w(f"row_p_ch_u32[g * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
        w("")

    _emit_chunk_fn("_v5_exp_pack_chunk32_hw", False)
    if order.exp != "hardware":
        _emit_chunk_fn("_v5_exp_pack_chunk32_emu", True)
    if emit_all_emu and order.exp in ("fma_emu_f32x2", "fma_emu_f32x2_25", "fma_emu_f32x2_fast"):
        w("@cute.jit")
        w("def _v5_exp_pack_chunk32_all_emu(row_s: cute.Tensor, row_p_ch_u32: cute.Tensor, eff_max: cutlass.Float32, neg_m_scaled: cutlass.Float32, log2_scale: cutlass.Float32, s_base: cutlass.Constexpr):")
        with w.block():
            if fused_fma:
                w("ls_pair = (log2_scale, log2_scale)")
                w("nm_pair = (neg_m_scaled, neg_m_scaled)")
            else:
                w("em_pair = (eff_max, eff_max)")
                if scale_in_exp:
                    w("ls_pair = (log2_scale, log2_scale)")
            w("for g in cutlass.range_constexpr(4):")
            with w.block():
                for pair_idx in range(4):
                    c0 = pair_idx * 2
                    c1 = pair_idx * 2 + 1
                    idx0 = f"s_base + g * 8 + {c0}"
                    idx1 = f"s_base + g * 8 + {c1}"
                    if fused_fma:
                        w(f"a0, a1 = cute.arch.fma_packed_f32x2((row_s[{idx0}], row_s[{idx1}]), ls_pair, nm_pair, rnd='rn')")
                    else:
                        w(f"a0, a1 = cute.arch.sub_packed_f32x2((row_s[{idx0}], row_s[{idx1}]), em_pair, rnd='rn')")
                        if scale_in_exp:
                            w("a0, a1 = cute.arch.mul_packed_f32x2((a0, a1), ls_pair, rnd='rn')")
                    if pair_idx in (0, 2):
                        w(f"e0, e1 = {emu_fn}(a0, a1)")
                    else:
                        w("e0 = _ex2_hw(a0)")
                        w("e1 = _ex2_hw(a1)")
                    w(f"row_s[{idx0}] = e0")
                    w(f"row_s[{idx1}] = e1")
                    w(f"row_p_ch_u32[g * 4 + {pair_idx}] = _cvt_bf16x2(e0, e1)")
        w("")

    # 3. Deferred row_sum + denom update (executed AFTER P[0..95] and P[96..127] commits, behind PV MMA!)
    w("@cute.jit")
    w("def _v5_deferred_row_sum_denom(row_s: cute.Tensor, rho: cutlass.Float32, d_cur: cutlass.Float32, has_valid: cutlass.Boolean) -> cutlass.Float32:")
    with w.block():
        w("F32 = cutlass.Float32")
        if order.row_sum == "f32x2_quad":
            # Packed f32x2 4-way quad reduction: 64 FADD2 instructions for BS=128
            w("a0, a1 = row_s[0], row_s[1]")
            w("b0, b1 = row_s[2], row_s[3]")
            w("c0, c1 = row_s[4], row_s[5]")
            w("d0, d1 = row_s[6], row_s[7]")
            w(f"for g in cutlass.range_constexpr(1, {n_groups}):")
            with w.block():
                w("a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (row_s[g * 8 + 0], row_s[g * 8 + 1]), rnd='rn')")
                w("b0, b1 = cute.arch.add_packed_f32x2((b0, b1), (row_s[g * 8 + 2], row_s[g * 8 + 3]), rnd='rn')")
                w("c0, c1 = cute.arch.add_packed_f32x2((c0, c1), (row_s[g * 8 + 4], row_s[g * 8 + 5]), rnd='rn')")
                w("d0, d1 = cute.arch.add_packed_f32x2((d0, d1), (row_s[g * 8 + 6], row_s[g * 8 + 7]), rnd='rn')")
            w("a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (c0, c1), rnd='rn')")
            w("b0, b1 = cute.arch.add_packed_f32x2((b0, b1), (d0, d1), rnd='rn')")
            w("a0, a1 = cute.arch.add_packed_f32x2((a0, a1), (b0, b1), rnd='rn')")
            w("tile_sum = _add_rn(a0, a1)")
        elif order.row_sum == "thread_chain+quad":
            # Exact bit-identical thread_chain+quad matching r32_exact & sm_120a
            w("q0 = F32(0.0)")
            w("q1 = F32(0.0)")
            w("q2 = F32(0.0)")
            w("q3 = F32(0.0)")
            w(f"for g in cutlass.range_constexpr({n_groups}):")
            with w.block():
                w("q0 = _add_rn(_add_rn(q0, row_s[g * 8 + 0]), row_s[g * 8 + 1])")
                w("q1 = _add_rn(_add_rn(q1, row_s[g * 8 + 2]), row_s[g * 8 + 3])")
                w("q2 = _add_rn(_add_rn(q2, row_s[g * 8 + 4]), row_s[g * 8 + 5])")
                w("q3 = _add_rn(_add_rn(q3, row_s[g * 8 + 6]), row_s[g * 8 + 7])")
            w("tile_sum = _add_rn(_add_rn(q0, q2), _add_rn(q1, q3))")
        else:
            w("tile_sum = F32(0.0)")
            w(f"for c in cutlass.range_constexpr({bc}):")
            with w.block():
                w("tile_sum = _add_rn(tile_sum, row_s[c])")
        if use_fma_denom:
            w("d_upd = _fma_rn(rho, d_cur, tile_sum)")
        else:
            w("d_upd = _add_rn(_mul_rn(rho, d_cur), tile_sum)")
        w("return d_upd if has_valid else d_cur")
    w("")

    # 4. Final LSE
    w("@cute.jit")
    w("def _v5_finish_lse(m_cur: cutlass.Float32, d_cur: cutlass.Float32, log2_scale: cutlass.Float32) -> cutlass.Float32:")
    with w.block():
        w("F32 = cutlass.Float32")
        w("out = F32(-F32.inf)")
        w("if d_cur > F32(0.0):")
        with w.block():
            if scale_in_exp or fused_fma:
                w(f"out = _mul_rn(_add_rn(_mul_rn(m_cur, log2_scale), _lg2_hw(d_cur)), F32({LN2_F32!r}))")
            else:
                w(f"out = _mul_rn(_add_rn(m_cur, _lg2_hw(d_cur)), F32({LN2_F32!r}))")
        w("return out")
    w("")
