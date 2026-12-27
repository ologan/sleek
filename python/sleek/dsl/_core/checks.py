# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Checks run before any DSL import.  Each error names the user's line and the fix.

Covered: dtypes (no implicit conversion; 16/8-bit floats compute in FP32 and round once -- the
expression layer raises those while tracing), register tiles not crossing roles, layout
conversions (listing the legal ones and their cost class), architecture requirements per operation,
the shared-memory budget (in plan.make_plan) and emitter rules 2 (arrival units) and 5 (barrier
before shared-memory reuse inside a multi-warp task).  Pure Python.
"""
from __future__ import annotations

from .base import CONVERSIONS, MMA_OPS, EmitError, dt

# The checks below guard the internal form (ir.py).  The lowering from the program surface
# (lang.py) never builds what most of them refuse; for those the fix is to report the program.
INTERNAL_FIX = ("internal form: the lowering from the program surface does not build this -- a generator bug; report it "
                "with explain(p)")


def _conversions_from(src):
    rows = [f"{a} -> {b}: {how} ({cost})" for (a, b), (how, cost) in CONVERSIONS.items() if a == src]
    return "; ".join(rows) or "none"


def require_target_feature(tgt, feature: str, where, hint: str | None = None, *, op_name: str | None = None) -> None:
    """Unified target-feature guard for every DSL family."""
    if not tgt.has(feature):
        who = op_name or feature
        default_hint = "drop the mma_op pin or choose a target supporting this instruction"
        raise EmitError("E-ARCH", f"{who} needs '{feature}', which {tgt.arch} does not have",
                        where, hint or default_hint)


def check_program(prog, tgt):
    if not prog.mmas or not prog.channels or not prog.epilogues or not prog.sinks:
        raise EmitError("E-SHAPE", "a program needs a channel, an MMA, an epilogue and a sink "
                        "(a store or a quantiser)", prog.where,
                        INTERNAL_FIX)
    mma = prog.mmas[0]
    # --- architecture requirements per operation
    if mma.op not in MMA_OPS:
        raise EmitError("E-MMA-OP", f"unknown MMA op {mma.op!r}", mma.where,
                        f"one of {sorted(MMA_OPS)}")
    ab_types, acc_t, _, feature = MMA_OPS[mma.op]
    require_target_feature(
        tgt, feature, mma.where,
        hint="drop the mma_op pin: the op follows from the operand types",
        op_name=mma.op,
    )
    # --- dtypes: operands and accumulator
    da, db = mma.a.tensor.dtype, mma.b.tensor.dtype
    mixed_ok = mma.op in ("MmaMXF8F6F4Op", "tcgen05.MmaMXF8F6F4Op")
    if da != db and not mixed_ok:
        raise EmitError("E-DTYPE", f"MMA operands are {da} and {db}: no implicit conversion",
                        mma.where, "give both operands the same dtype")
    if da not in ab_types or db not in ab_types:
        bad = da if da not in ab_types else db
        raise EmitError("E-DTYPE", f"{mma.op} takes {sorted(str(t) for t in ab_types)}, not {bad}",
                        mma.where, "drop the mma_op pin: the op follows from the operand types")
    if mma.acc.dtype != acc_t:
        raise EmitError("E-DTYPE", f"{mma.op} accumulates in {acc_t}, not {mma.acc.dtype}",
                        mma.where, INTERNAL_FIX)
    if (da in (dt.e4m3, dt.e5m2) or db in (dt.e4m3, dt.e5m2)) and not any(t.tensor.dtype == dt.e8m0 for t in mma.channel.tiles):
        raise EmitError("E-SCALES", f"{mma.op} on {da}/{db} operands needs E8M0 scale tiles in the "
                        "operand channel", mma.channel.where,
                        INTERNAL_FIX)
    if feature == "warp_mma_blockscaled" or mma.op in (
        "tcgen05.MmaMXF8F6F4Op",
        "tcgen05.MmaMXF4Op",
        "tcgen05.MmaMXF4NVF4Op",
        "tcgen05.SM103MmaMXF4NVF4Op",
    ):
        if len(mma.scales) != 2:
            raise EmitError("E-SCALES", f"{mma.op} needs its scale tiles: scales=(SFA tile, SFB tile)",
                            mma.where, INTERNAL_FIX)
        for st, op_t, ref in ((mma.scales[0], mma.a, "SFA"), (mma.scales[1], mma.b, "SFB")):
            if st.tensor.kind != "scale" or st.tensor.of is not op_t.tensor:
                raise EmitError("E-SCALES", f"{ref} must be the scales of {op_t.tensor.name}, not "
                                f"{st.tensor.name}", st.where,
                                INTERNAL_FIX)
            if st.block != op_t.block or st not in mma.channel.tiles:
                raise EmitError("E-SCALES", f"{ref} tile {st.block} must match its operand tile "
                                f"{op_t.block} and live in channel {mma.channel.name!r}", st.where,
                                INTERNAL_FIX)
    elif mma.scales:
        raise EmitError("E-SCALES", f"{mma.op} takes no scale tiles", mma.where, INTERNAL_FIX)
    # --- chained two-product fusion requires tcgen05/TMEM
    if getattr(prog, "chain", None) is not None:
        require_target_feature(
            tgt, "tcgen05", prog.chain.where,
            hint="chained two-product fusion (OperandSource.TMEM) requires sm_100a / sm_103a / sm_100f",
            op_name="chained two-product fusion",
        )
    # --- shapes and majors
    A, B = mma.a.tensor, mma.b.tensor
    if A.dims[1] != B.dims[1]:
        raise EmitError("E-EXTENT", f"reduction extents differ: {A.name}{A.dims} and {B.name}{B.dims}",
                        mma.where, INTERNAL_FIX)
    mn = (A.dims[0], A.dims[1]) if getattr(prog, "chain", None) is not None else (A.dims[0], B.dims[0])
    for snk in prog.sinks:
        out = snk.out if snk.kind == "store" else snk.codes
        if out.dims != mn:
            raise EmitError("E-EXTENT", f"output {out.name}{out.dims} is not {mn}", snk.where,
                            INTERNAL_FIX)
    out = (prog.sinks[0].out if prog.sinks[0].kind == "store" else prog.sinks[0].codes)
    for t, ref in ((mma.a, "A"), (mma.b, "B")):
        if t.tensor.major != t.tensor.dims[1] and not (t.tensor.dtype.width == 16 or
                                                       t.tensor.dtype.width == 8 and mma.scales
                                                       and mma.op in ("MmaMXF8Op", "tcgen05.MmaMXF8F6F4Op")):
            raise EmitError("E-LAYOUT", f"operand {ref} ({t.tensor.name}) is {t.tensor.major}-major; "
                            "only a 16-bit operand may be: the TMA stage layout takes K-major 8-bit operands",
                            t.tensor.where, INTERNAL_FIX)
        want = ("bM", "bK") if ref == "A" else ("bN", "bK")
        if t.block != want:
            raise EmitError("E-TILE", f"operand {ref} tile is {t.block}, not {want}", t.where,
                            INTERNAL_FIX)
        if t not in mma.channel.tiles:
            raise EmitError("E-ROLE", f"operand {ref} is not a tile of channel "
                            f"{mma.channel.name!r}: the MMA reads only from its channel",
                            t.where, INTERNAL_FIX)
    # --- channels: level 3 has one load role and one compute role
    for ch in prog.channels:
        if (ch.producer, ch.consumer) != ("load", "compute"):
            raise EmitError("E-ROLE", f"channel {ch.name!r} flows {ch.producer} -> {ch.consumer}; "
                            "level 3 has load -> compute only", ch.where,
                            INTERNAL_FIX)
        if ch.fill != "tma":
            raise EmitError("E-FILL", f"channel {ch.name!r} filled by {ch.fill!r}", ch.where,
                            INTERNAL_FIX)
        if ch.drain != "ldmatrix":
            raise EmitError("E-LAYOUT", f"channel {ch.name!r} drains by {ch.drain!r}, but its tiles "
                            "feed an MMA, whose operand layout needs a staged-tile conversion",
                            ch.where, INTERNAL_FIX)
    # --- register tiles do not cross roles
    if mma.acc.owner != "compute":
        raise EmitError("E-ROLE", f"the accumulator is owned by {mma.acc.owner!r}", mma.where,
                        INTERNAL_FIX)
    for st in prog.stores:
        if st.role != mma.acc.owner:
            raise EmitError("E-ROLE", f"store in role {st.role!r} reads the accumulator, a register "
                            f"tile of role {mma.acc.owner!r}: register tiles do not cross roles",
                            st.where, INTERNAL_FIX)
        if st.via != "tma":
            raise EmitError("E-STORE", f"store via {st.via!r}", st.where, INTERNAL_FIX)
        if st.layout_from != "mma_accumulator":
            raise EmitError("E-LAYOUT", f"store from layout {st.layout_from!r}: the epilogue stages "
                            "the MMA accumulator", st.where,
                            INTERNAL_FIX)
        if st.out.dtype not in (dt.bf16, dt.f16, dt.f32):
            raise EmitError("E-DTYPE", f"output {st.out.name} is {st.out.dtype}; a dense store writes BF16, F16 "
                            "(one rounding) or FP32 (no rounding)", st.out.where,
                            f"declare it BF16, F16 or F32: BF16(value), F16(value) or F32(value)")
    # --- quantisers
    for q in prog.quantizes():
        if q.role != mma.acc.owner:
            raise EmitError("E-ROLE", f"quantiser in role {q.role!r} reads the accumulator, a "
                            f"register tile of role {mma.acc.owner!r}", q.where,
                            INTERNAL_FIX)
        if q.codes.dtype not in (dt.e4m3, dt.e5m2, dt.e2m1) or q.codes.role != "output":
            raise EmitError("E-QUANT-DTYPE", f"quantiser codes {q.codes.name} are {q.codes.dtype}; "
                            "the images here are E4M3 / E5M2 (MXFP8) or E2M1 (MXFP4 / NVFP4)", q.where,
                            INTERNAL_FIX)
        if q.scales.kind != "scale" or q.scales.of is not q.codes or q.scales.role != "output":
            raise EmitError("E-QUANT-SCALES", f"{q.scales.name} must be the scale output of "
                            f"{q.codes.name}", q.where,
                            INTERNAL_FIX)
        sf_layout = getattr(q.scales, "sf_layout", "cutlass_128x4")
        is_nvfp4_vec16 = (q.codes.dtype == dt.e2m1 and q.scales.dtype == dt.e4m3 and q.scales.vec == 16)
        ok_sf_layouts = ("cutlass_128x4", "sm103_8x4x4") if is_nvfp4_vec16 else ("cutlass_128x4",)
        if sf_layout not in ok_sf_layouts:
            ok_lbl = " or ".join(repr(x) for x in ok_sf_layouts)
            raise EmitError("E-QUANT-SCALES", f"quantiser scales {q.scales.name} have layout {sf_layout!r}; "
                            f"GEMM epilogue quantisers support {ok_lbl} scales only", q.scales.where,
                            f"use {ok_lbl} scales (drop .flat()) for GEMM epilogue outputs")
        ok_vec = (16,) if q.scales.dtype == dt.e4m3 else (32,)
        if q.scales.along not in q.codes.dims or q.scales.vec not in ok_vec:
            raise EmitError("E-QUANT-SCALES", f"scales along {q.scales.along!r} every "
                            f"{q.scales.vec}: blocks run along a dimension of {q.codes.name}"
                            f"{q.codes.dims}, {ok_vec[0]} elements each", q.scales.where,
                            INTERNAL_FIX)
        pair_mode = getattr(q, "pair_mode", "")
        if pair_mode not in ("", "compact") or (
            pair_mode == "compact"
            and (
                q.codes.dtype.width != 8
                or q.scales.along != q.codes.dims[1]
                or q.codes.major != q.codes.dims[1]
            )
        ):
            raise EmitError(
                "E-QUANT-VIA",
                f"quantiser {q.codes.name} ({q.codes.dtype}, major={q.codes.major!r}, "
                f"scales along {q.scales.along!r}, pair_mode={pair_mode!r}): "
                "block-scaled .compact_pairs requires 8-bit row-major codes blocked along "
                f"{q.codes.dims[1]!r} and .paired is unsupported",
                q.where,
                "use MX8.compact_pairs / MX8_E5M2.compact_pairs (row-major, blocked along columns), "
                "or omit .paired/.compact_pairs",
            )
        if q.codes.dtype.width == 4 and (q.codes.major != q.codes.dims[1] or q.scales.along != q.codes.dims[1]):
            raise EmitError(
                "E-QUANT-VIA",
                f"4-bit quantiser {q.codes.name} (major={q.codes.major!r}, scales along {q.scales.along!r}): "
                f"FP4 GEMM epilogue outputs require row-major codes and blocks along {q.codes.dims[1]!r} "
                f"(one thread stores a whole {q.scales.vec}-code block, {q.scales.vec // 2} bytes; "
                "non-contiguous stores would race on shared 4-bit bytes or write out of bounds)",
                q.where,
                f"declare {q.codes.name} contiguous and blocked along {q.codes.dims[1]}",
            )
        if q.round_to is not None and q.round_to != dt.bf16:
            raise EmitError("E-QUANT-ROUND", f"quantising a {q.round_to} value", q.where,
                            "round_to(x, dt.bf16), or store the float32 value")
    # --- the epilogues
    for e in prog.epilogues:
        if e.acc is not mma.acc:
            raise EmitError("E-ROLE", "the epilogue does not read this MMA's accumulator", e.where,
                            INTERNAL_FIX)
        for k, g in e.extra_inputs.items():
            if g.role == "scalar_in":        # a run-time scalar has no shape
                continue
            vector = len(g.dims) == 1 and len(out.dims) == 2 and not out.batch and g.dims[0] in out.dims
            if g.dims != out.dims and not vector:                    # L2: a plain product's row / column vector
                raise EmitError("E-EXTENT", f"epilogue input {k}={g.name}{g.dims} is not shaped like "
                                f"the output {out.dims}", e.where, INTERNAL_FIX)
    # --- taps
    for t in prog.taps:              # any named value, stored or not, at its own precision
        if t.reduce != "absmax":
            raise EmitError("E-TAP", f"tap reduce {t.reduce!r}", t.where, "reduce='absmax'")
        if t.into.role != "scalar_out" or t.into.dtype != dt.f32:
            raise EmitError("E-TAP", f"tap target {t.into.name} must be a float32 scalar output",
                            t.where, "p.scalar_output(name, dt.f32)")
        if t.via == "redux" and not tgt.has("redux_f32"):
            raise EmitError("E-ARCH", f"float redux.sync (max) is not supported on {tgt.arch} "
                            "(NVVM: 'unsupported operation', [ev:redux-f32])", t.where,
                            "drop the tap via pin (the shfl.sync butterfly is the default)")
