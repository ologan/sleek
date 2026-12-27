# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GEMM epilogue MX8/FP4 block-scaled quantiser lowerings (``QFmt``, ``QuantL``)."""
from __future__ import annotations

from ... import expr as _expr
from ...base import DType, EmitError, dt
from ._base import SinkL, _body_begin, _body_end, _field, short


class QFmt:
    """What a quantising store's format supplies to the quantiser's composition -- block
    reduction (the quantiser's, by ``via``), scale expression, code expression, scale layout (the 128 x 4
    blocked layout).  The rules are docs/FORMATS.md's; the interpreter's instance is sleek/dsl/_oracle/formats.py's FORMATS."""

    EMAX = {"Float8E4M3FN": 448, "Float8E5M2": 57344, "Float4E2M1FN": 6}

    def __init__(self, codes, scales, rule: str = "", norm_const: str = "", norm_const_var: str = ""):
        self.elem, self.scale, self.vec = codes.vtype.dtype.cutlass, scales.vtype.dtype.cutlass, scales.vtype.vec
        sf_layout = getattr(scales, "sf_layout", "cutlass_128x4")
        is_nvfp4_vec16 = (self.elem == "Float4E2M1FN" and self.scale == "Float8E4M3FN" and self.vec == 16)
        ok_sf_layouts = ("cutlass_128x4", "sm103_8x4x4") if is_nvfp4_vec16 else ("cutlass_128x4",)
        if sf_layout not in ok_sf_layouts:
            ok_lbl = " or ".join(repr(x) for x in ok_sf_layouts)
            raise EmitError(
                "E-QUANT-SCALES",
                f"QFmt does not support scale layout {sf_layout!r} ({ok_lbl} only)",
                None,
                f"use {ok_lbl} scales for GEMM epilogue quantisers",
            )
        self.emax = self.EMAX[self.elem]
        self.bits = codes.vtype.dtype.width
        self.row = scales.along == codes.vtype.shape[1]
        self.rcp = f"rcp{self.emax}"
        # The block maximum propagates NaN (FMNMX.NaN) for E4M3/E2M1, so a block holding an Inf or a NaN has maximum
        # Inf or NaN and scale byte 255 (cvt.rp.ue8m0: [ev:mx-nonfinite-block]). For E5M2, block max is NaN-quiet
        # (nan=False) and scale byte 255 uses +FLT_MAX rescale.
        self.nan = self.elem == "Float8E4M3FN"
        self.is_e5m2 = self.elem == "Float8E5M2"
        self.is_nvfp4 = self.scale == "Float8E4M3FN"
        self.rule = rule or ("nv" if self.is_nvfp4 else "mx")
        self.norm_const = norm_const or ""
        self.norm_const_var = norm_const_var or ""
        if self.norm_const and not (self.is_nvfp4 and self.rule == "nv_rne"):
            raise EmitError(
                "E-TYPE",
                f"norm_const={self.norm_const!r} is only valid with NVFP4_RNE (rule='nv_rne', got rule={self.rule!r})",
                None,
                "use NVFP4_RNE(..., norm_const=...)",
            )
        self.is_nv_rne = self.is_nvfp4 and self.rule == "nv_rne"
        self.max_kw = ", nan=False" if self.is_e5m2 else ", nan=True"

    def constants(self, w):
        w(f"{self.rcp} = cutlass.Float32(1.0 / {float(self.emax)})")

    def scale_and_rescale(self, w, ind=""):
        """``b`` (the scale byte, Uint32) and ``rescale`` (the FP32 multiplier of the elements) from the
        block's maximum ``a``: E8M0 = cvt.rp.ue8m0(fl32(a * fl32(1/emax))); rescale = 2^(127 - e),
        or NVFP4 UE4M3 (round-up E4M3 scale + 1.0/fp32(s), 0x7F NaN on non-finite, 0x00 on all-zero)."""
        if self.is_nv_rne:
            if self.norm_const:
                nc = self.norm_const_var or f"s_dv_{self.norm_const}"
                w(f"{ind}_q_nc_fin = ({nc}.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)) < cutlass.Uint32(0x7F800000)")
                w(f"{ind}_q_nc_ge0 = _q_nc_fin & ({nc} >= cutlass.Float32(0.0))")
                w(f"{ind}_q_nc_pos = _q_nc_fin & ({nc} > cutlass.Float32(0.0))")
                w(f"{ind}_q_p = (a * {self.rcp}) * {nc}")
                w(f"{ind}_q_s0 = cutlass.Float8E4M3FN(_q_p)")
                w(f"{ind}_q_s_dec = cutlass.Float32(_q_s0)")
                w(f"{ind}_q_su = cutlass.Uint32(_q_s0.bitcast(cutlass.Uint8)) & cutlass.Uint32(0x7F)")
                w(f"{ind}_q_p_ge0 = _q_nc_ge0 & (_q_p >= cutlass.Float32(0.0))")
                w(f"{ind}_q_s_pos = _q_nc_pos & (_q_s_dec > cutlass.Float32(0.0))")
                w(f"{ind}_q_safe_s = cutlass.select_(_q_s_pos, _q_s_dec, cutlass.Float32(1.0))")
                w(f"{ind}_q_r_raw = {nc} / _q_safe_s")
            else:
                w(f"{ind}_q_p = a * {self.rcp}")
                w(f"{ind}_q_s0 = cutlass.Float8E4M3FN(_q_p)")
                w(f"{ind}_q_s_dec = cutlass.Float32(_q_s0)")
                w(f"{ind}_q_su = cutlass.Uint32(_q_s0.bitcast(cutlass.Uint8)) & cutlass.Uint32(0x7F)")
                w(f"{ind}_q_p_ge0 = _q_p >= cutlass.Float32(0.0)")
                w(f"{ind}_q_s_pos = _q_s_dec > cutlass.Float32(0.0)")
                w(f"{ind}_q_safe_s = cutlass.select_(_q_s_pos, _q_s_dec, cutlass.Float32(1.0))")
                w(f"{ind}_q_r_raw = cutlass.Float32(1.0) / _q_safe_s")
            w(f"{ind}_q_r_fin = (_q_r_raw.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)) < cutlass.Uint32(0x7F800000)")
            w(f"{ind}_q_ok_scale = _q_s_pos & _q_r_fin")
            w(f"{ind}_q_b_valid = cutlass.select_(_q_s_pos, _q_r_fin, _q_p_ge0)")
            w(f"{ind}b = cutlass.select_(_q_b_valid, _q_su, cutlass.Uint32(0x7F))")
            w(f"{ind}bad_or_zero = cutlass.select_(_q_ok_scale, cutlass.Boolean(False), cutlass.Boolean(True))")
            w(f"{ind}rescale = cutlass.select_(_q_ok_scale, _q_r_raw, cutlass.Float32(0.0))")
            return
        if self.is_nvfp4:
            w(f"{ind}p = a * {self.rcp}")
            w(f"{ind}s0 = cutlass.Float8E4M3FN(p)")
            w(f"{ind}su = cutlass.Uint32(s0.bitcast(cutlass.Uint8))")
            w(f"{ind}bump = cutlass.select_((cutlass.Float32(s0) < p) & (su < cutlass.Uint32(0x7E)), cutlass.Uint32(1), cutlass.Uint32(0))")
            w(f"{ind}su = su + bump")
            w(f"{ind}is_fin = (p.bitcast(cutlass.Uint32) & cutlass.Uint32(0x7FFFFFFF)) < cutlass.Uint32(0x7F800000)")
            w(f"{ind}b = cutlass.select_(is_fin, su, cutlass.Uint32(0x7F))")
            w(f"{ind}bad_or_zero = (b == cutlass.Uint32(0)) | (b == cutlass.Uint32(0x7F))")
            w(f"{ind}s_dec = cutlass.Float32(cutlass.Uint8(b).bitcast(cutlass.Float8E4M3FN))")
            w(f"{ind}rescale = cutlass.select_(bad_or_zero, cutlass.Float32(0.0), cutlass.Float32(1.0) / s_dec)")
            return
        w(f"{ind}b = cutlass.Uint32(cutlass.Float8E8M0FNU(a * {self.rcp}).bitcast(cutlass.Uint8))")
        if self.nan:                    # scale byte 255: the rescale is a quiet NaN, so every code is the E4M3 NaN
            w(f"{ind}rescale = cutlass.select_(b == cutlass.Uint32(255), cutlass.Uint32(0x7FC00000),")
            w(f"{ind}                          (cutlass.Uint32(254) - b) << 23).bitcast(cutlass.Float32)")
        elif self.is_e5m2:              # E5M2 saturating rule: scale byte 255 -> +FLT_MAX rescale
            w(f"{ind}rescale = cutlass.select_(b == cutlass.Uint32(255), cutlass.Uint32(0x7F7FFFFF),")
            w(f"{ind}                          (cutlass.Uint32(254) - b) << 23).bitcast(cutlass.Float32)")
        else:
            w(f"{ind}rescale = ((cutlass.Uint32(254) - b) << 23).bitcast(cutlass.Float32)")

    def codes(self, w, rf, rq, n, ind=""):
        """``rq`` (``n`` codes) from the FP32 values ``rf`` of one block under ``b`` and ``rescale``.  E2M1: a block
        whose byte is 255 (MXFP4) or 0 / 0x7F (NVFP4) gets every code 0, by an explicit select on the FP32 value."""
        if self.nan or self.is_e5m2:
            w(f"{ind}{rq}.store(({rf}.load() * rescale).to(cutlass.{self.elem}))")
            return
        if self.is_nvfp4:
            w(f"{ind}zero_out = bad_or_zero  # all-zero or non-finite NVFP4 block: every code +0")
            w(f"{ind}for e in cutlass.range_constexpr({n}):")
            w(f"{ind}    {rf}[e] = cutlass.select_(zero_out, cutlass.Float32(0.0), {rf}[e] * rescale)")
            w(f"{ind}{rq}.store({rf}.load().to(cutlass.{self.elem}))")
            return
        w(f"{ind}nonfinite = b == cutlass.Uint32(255)  # a block holding an Inf or NaN: every code 0 (E2M1 has no NaN)")
        w(f"{ind}for e in cutlass.range_constexpr({n}):")
        w(f"{ind}    {rf}[e] = cutlass.select_(nonfinite, cutlass.Float32(0.0), {rf}[e] * rescale)")
        w(f"{ind}{rq}.store({rf}.load().to(cutlass.{self.elem}))")


class QuantL(SinkL):
    """MX image of an epilogue value: v = round_to(epilogue(acc)); per 32-element block
    e = cvt.rp.ue8m0(amax * fl32(1/emax)), codes = cvt.rn.satfinite.{e4m3, e2m1}(v * 2^-(e-127)) (emax 448 for E4M3
    codes, 6 for E2M1).  A block holding an Inf or NaN (its NaN-propagating maximum is Inf or NaN) gets e = 255 (E8M0's
    NaN) and every code the E4M3 NaN 0x7F, or 0 for E2M1 (docs/dsl/FORMATS.md §3, §4).

    via="shuffle": accumulator coordinates of the tiled MMA (4, 2, 1) with the example's permutation --
    thread (warp w, lane l) value i = v0 + 2 v1 + 4 mi + 8 ni0 + 16 j holds
        m = 16 (w % 4) + 8 v1 + l // 4 + 64 mi,   n = 16 (w // 4) + 8 ni0 + 32 j + 2 (l % 4) + v0,
    so a 32x32 block spans two warps in either orientation (the plan refuses other atom layouts).
    via="smem": V_ROWS rows of BF16 at a time (one 32-element block per epilogue thread); which pass
    each accumulator value belongs to is computed at trace time from the tiled MMA (band_map)."""

    def __init__(self, q, codes_gv, scales_gv, epi, plan, where=None, vname="smem_v"):
        self.q, self.epi, self.plan, self.vname = q, epi, plan, vname
        self.where = where
        self.c, self.s = q.out_codes, q.out_scales
        self.row = scales_gv.along == codes_gv.vtype.shape[1]
        self.via = plan[f"sink.{self.c}.via"]
        self.shuffle = self.via == "shuffle"
        self.atom = tuple(plan["atom_layout"])
        self.alias_xch = self.shuffle and self.atom == (2, 2, 1)
        self.cls = f"Quant{self.c.upper()}"
        self.body = f"Quant{self.c.upper()}Body"
        self.var = f"quant_{self.c}"
        self.round = q.round_to.cutlass if q.round_to is not None else None
        self.fmt = QFmt(codes_gv, scales_gv, rule=q.rule, norm_const=q.norm_const)  # the format's expressions
        if self.shuffle:
            self.xch = plan[f"sink.{self.c}.xch_floats"]
        else:
            self.vrows, self.vpitch = plan[f"sink.{self.c}.v_rows"], plan[f"sink.{self.c}.v_pitch"]

    def constants(self, w):
        if self.shuffle:
            w(f"XCH_FLOATS = {self.xch}  # partial maxima exchanged between neighbouring warps")
        else:
            w(f"V_ROWS, V_PITCH = {self.vrows}, {self.vpitch}  # BF16 staging rows per pass (one 32-element "
              "block per epilogue thread), padded by one 16-byte vector")

    def fields(self):
        vf = ["vals"]
        if self.shuffle:
            return ["out", "tma_atom_q", "mQt", "mQ", "mSFD", "tiled_mma", "sq_layout"] + vf + ["sQ", "sX"]
        return ["out", "mQ", "mSFD", "tiled_mma"] + vf + ["sV"]

    def init_params(self):
        vf = ["vals"]
        if self.shuffle:
            return ["out", "tma_atom_q", "mQt", "mQ", "mSFD", "tiled_mma", "sq_layout"] + vf
        return ["out", "mQ", "mSFD", "tiled_mma"] + vf

    def ctor_args(self):
        c, s = self.c, self.s
        vf = ["vals"]
        if self.shuffle:
            return ["out", f"tma_atom_{c}", f"m{c.upper()}_tma", f"m{c.upper()}", f"m{s.upper()}", "tiled_mma",
                    f"{c}_smem_layout"] + vf
        return ["out", f"m{c.upper()}", f"m{s.upper()}", "tiled_mma"] + vf

    def smem(self):
        if self.shuffle:
            if self.alias_xch:
                return [("smem_q", f"cutlass.{self.fmt.elem}", "cute.cosize(sq_layout)", 1024)]
            return [(f"smem_{self.c}", f"cutlass.{self.fmt.elem}", "cute.cosize(sq_layout)", 1024),
                    ("smem_xch", "cutlass.Float32", "XCH_FLOATS", 16)]
        stage_t = "cutlass.Float32" if self.round is None else "cutlass.BFloat16"
        return [(self.vname, stage_t, "V_ROWS * V_PITCH", 128)]

    def body_class(self, w):
        w.tag(f"quantize {self.c}", self.where)
        _body_begin(w, self.body)
        w(f"class {self.body}:")
        with w.block():
            code_lbl = "E4M3" if self.fmt.nan else ("E5M2" if self.fmt.is_e5m2 else "E2M1")
            w(f'"""MX image of {self.c}: {code_lbl} codes and E8M0 scales, '
              f'{"rows" if self.row else "columns"} of 32, block maxima via {self.via}."""')
            w("")
            w("@cute.jit")
            if self.shuffle and self.alias_xch:
                w("def views(self, pq):")
                with w.block():
                    w("self.sQ = cute.make_tensor(cute.recast_ptr(pq, self.sq_layout.inner),")
                    w("                           self.sq_layout.outer)")
                    w("self.sX = cute.make_tensor(cute.recast_ptr(pq, dtype=cutlass.Float32),")
                    w("                           cute.make_layout(XCH_FLOATS))")
            elif self.shuffle:
                w("def views(self, pq, px):")
                with w.block():
                    w("self.sQ = cute.make_tensor(cute.recast_ptr(pq, self.sq_layout.inner),")
                    w("                           self.sq_layout.outer)")
                    w("self.sX = cute.make_tensor(px, cute.make_layout(XCH_FLOATS))")
            else:
                w("def views(self, pv):")
                with w.block():
                    w("# rows m, m + V_ROWS, ... of the tile share one staging row (one pass at a time)")
                    w("self.sV = cute.make_tensor(")
                    w("    pv, cute.make_layout(((V_ROWS, bM // V_ROWS), bN), stride=((V_PITCH, 0), 1)))")
            w("")
            w("@cute.jit")
            w("def quantize_body(self, tidx, warp_idx, tm, tn, tl):")
            with w.block():
                w('"""One tile: ``tidx`` / ``warp_idx`` are the thread / warp in its math group."""')
                self._quantize_body(w)
            if self.shuffle:
                w("")
                w("@cute.jit")
                w("def quant_tail_body(self, warp_idx):")
                with w.block():
                    w("if warp_idx == 0:")
                    with w.block():
                        w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
        _body_end(w, self.body)
        w("")

    def _quantize_body(self, w):
        w("sync = pipeline.NamedBarrier(barrier_id=3, num_threads=EPI_THREADS)")
        w("m_dim = cute.size(self.mQ, mode=[0])")
        w("n_dim = cute.size(self.mQ, mode=[1])")
        self.fmt.constants(w)
        if self.fmt.norm_const:
            w(f"s_dv_{self.fmt.norm_const} = self.vals.p_{self.fmt.norm_const}[cutlass.Int32(0)]")
        w(f"acc = self.vals.v{self.epi.i}  # v = {self.q.round_to}(epilogue {self.epi.i}), the tile's value node")
        if self.shuffle:
            self._shuffle(w)
        else:
            self._smem(w)

    def _shuffle(self, w):
        R = "cutlass.range_constexpr"
        am = self.atom[0]
        mi_n = 2 if am == 4 else 4
        m_step = 64 if am == 4 else 32
        ni0_step = 4 * mi_n
        j_step = 8 * mi_n
        av = lambda idx: f"acc[{idx}]"
        w("lane = tidx % 32")
        w("lr = lane // 4")
        w("lc = lane % 4")
        w(f"wm = warp_idx % {am}")
        w(f"wn = warp_idx // {am}")
        if self.alias_xch:
            w(f"rQ = cute.make_rmem_tensor(acc.shape, cutlass.{self.fmt.elem})")
        if self.row:
            w(f"# {2 * mi_n * 4} row blocks (v1, mi, j) per thread: 4 values here, 4 lanes, 2 warps")
            if self.alias_xch:
                w("if warp_idx == 0:")
                w("    cute.arch.cp_async_bulk_wait_group(0, read=True)  # last tile/quantiser's codes read")
                w("sync.arrive_and_wait()")
                w(f"for v1 in {R}(2):")
                w(f"    for mi in {R}({mi_n}):")
                w(f"        for j in {R}(4):")
                w("            a = cutlass.Float32(0.0)")
                w(f"            for ni0 in {R}(2):")
                w(f"                for v0 in {R}(2):")
                w("                    a = cute.arch.fmax(")
                w(f"                        a, {av(f'v0 + 2 * v1 + 4 * mi + {ni0_step} * ni0 + {j_step} * j')}, abs=True{self.fmt.max_kw})")
                w(f"            a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=1), abs=True{self.fmt.max_kw})")
                w(f"            a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=2), abs=True{self.fmt.max_kw})")
                w("            if lc == 0:")
                w(f"                m = 16 * wm + 8 * v1 + lr + {m_step} * mi")
                w("                self.sX[(wn * bM + m) * 4 + j] = a")
            else:
                w("part = []")
                w(f"for v1 in {R}(2):")
                w(f"    for mi in {R}({mi_n}):")
                w(f"        for j in {R}(4):")
                w("            a = cutlass.Float32(0.0)")
                w(f"            for ni0 in {R}(2):")
                w(f"                for v0 in {R}(2):")
                w("                    a = cute.arch.fmax(")
                w(f"                        a, {av(f'v0 + 2 * v1 + 4 * mi + {ni0_step} * ni0 + {j_step} * j')}, abs=True{self.fmt.max_kw})")
                w(f"            a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=1), abs=True{self.fmt.max_kw})")
                w(f"            a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=2), abs=True{self.fmt.max_kw})")
                w("            part.append(a)")
                w("if lc == 0:")
                w(f"    for v1 in {R}(2):")
                w(f"        for mi in {R}({mi_n}):")
                w(f"            for j in {R}(4):")
                w(f"                m = 16 * wm + 8 * v1 + lr + {m_step} * mi")
                w(f"                self.sX[(wn * bM + m) * 4 + j] = part[(v1 * {mi_n} + mi) * 4 + j]")
                w("if warp_idx == 0:")
                w("    cute.arch.cp_async_bulk_wait_group(0, read=True)  # last tile's codes read")
            w("sync.arrive_and_wait()")
            w("words = []")
            w(f"for v1 in {R}(2):")
            w(f"    for mi in {R}({mi_n}):")
            w("        w = cutlass.Uint32(0)")
            w(f"        for j in {R}(4):")
            w(f"            m = 16 * wm + 8 * v1 + lr + {m_step} * mi")
            if self.alias_xch:
                w("            a = cute.arch.fmax(self.sX[(wn * bM + m) * 4 + j],")
                w(f"                               self.sX[((1 - wn) * bM + m) * 4 + j], abs=True{self.fmt.max_kw})")
            else:
                w(f"            a = cute.arch.fmax(part[(v1 * {mi_n} + mi) * 4 + j],")
                w(f"                               self.sX[((1 - wn) * bM + m) * 4 + j], abs=True{self.fmt.max_kw})")
            w(f"            a = cute.arch.fmax(a, -a{self.fmt.max_kw})")
            self.fmt.scale_and_rescale(w, "            ")
            if self.alias_xch:
                w("            r_blk = cute.make_rmem_tensor(cute.make_layout(4), cutlass.Float32)")
                w(f"            base = 2 * v1 + 4 * mi + {j_step} * j")
                w(f"            r_blk[0] = {av('base')} * rescale")
                w(f"            r_blk[1] = {av('base + 1')} * rescale")
                w(f"            r_blk[2] = {av(f'base + {ni0_step}')} * rescale")
                w(f"            r_blk[3] = {av(f'base + {ni0_step} + 1')} * rescale")
                w(f"            q_blk = r_blk.load().to(cutlass.{self.fmt.elem})")
                w("            rQ[base] = q_blk[0]")
                w("            rQ[base + 1] = q_blk[1]")
                w(f"            rQ[base + {ni0_step}] = q_blk[2]")
                w(f"            rQ[base + {ni0_step} + 1] = q_blk[3]")
            else:
                w(f"            for ni0 in {R}(2):")
                w(f"                for v0 in {R}(2):")
                w(f"                    i = v0 + 2 * v1 + 4 * mi + {ni0_step} * ni0 + {j_step} * j")
                w("                    acc[i] = acc[i] * rescale")
            w("            w = w | (b << (8 * j))")
            w("        words.append(w)")
            w("if wn == 0:")
            w("    if lc == 0:")
            w("        # a row's 4 blocks of this tile are 4 consecutive bytes of the 512 B atom")
            w("        sfd32 = cute.make_tensor(cute.recast_ptr(self.mSFD.iterator, dtype=cutlass.Uint32),")
            w("                                 cute.make_layout(cute.size(self.mSFD) // 4))")
            w("        atom = (tm * ((n_dim + 127) // 128) + tn) * 128  # ceil(groups / 4) atoms per row")
            w(f"        for v1 in {R}(2):")
            w(f"            for mi in {R}({mi_n}):")
            w(f"                m = 16 * wm + 8 * v1 + lr + {m_step} * mi")
            w(f"                sfd32[atom + (m % 32) * 4 + (m // 32) % 4] = words[v1 * {mi_n} + mi]")
        else:
            w(f"# {mi_n * 16} column blocks (mi, j, ni0, v0) per thread: 2 values here, 8 lanes, 2 warps")
            if self.alias_xch:
                w("if warp_idx == 0:")
                w("    cute.arch.cp_async_bulk_wait_group(0, read=True)  # last tile/quantiser's codes read")
                w("sync.arrive_and_wait()")
                w(f"for mi in {R}({mi_n}):")
                w(f"    for j in {R}(4):")
                w(f"        for ni0 in {R}(2):")
                w(f"            for v0 in {R}(2):")
                w("                a = cutlass.Float32(0.0)")
                w(f"                for v1 in {R}(2):")
                w("                    a = cute.arch.fmax(")
                w(f"                        a, {av(f'v0 + 2 * v1 + 4 * mi + {ni0_step} * ni0 + {j_step} * j')}, abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=4), abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=8), abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=16), abs=True{self.fmt.max_kw})")
                w("                if lr == 0:")
                w("                    n = 16 * wn + 8 * ni0 + 32 * j + 2 * lc + v0")
                w(f"                    self.sX[(wm * {mi_n} + mi) * bN + n] = a")
            else:
                w("part = []")
                w(f"for mi in {R}({mi_n}):")
                w(f"    for j in {R}(4):")
                w(f"        for ni0 in {R}(2):")
                w(f"            for v0 in {R}(2):")
                w("                a = cutlass.Float32(0.0)")
                w(f"                for v1 in {R}(2):")
                w("                    a = cute.arch.fmax(")
                w(f"                        a, {av(f'v0 + 2 * v1 + 4 * mi + {ni0_step} * ni0 + {j_step} * j')}, abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=4), abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=8), abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=16), abs=True{self.fmt.max_kw})")
                w("                part.append(a)")
                w("if lr == 0:")
                w(f"    for mi in {R}({mi_n}):")
                w(f"        for j in {R}(4):")
                w(f"            for ni0 in {R}(2):")
                w(f"                for v0 in {R}(2):")
                w("                    n = 16 * wn + 8 * ni0 + 32 * j + 2 * lc + v0")
                w(f"                    self.sX[(wm * {mi_n} + mi) * bN + n] = part[((mi * 4 + j) * 2 + ni0) * 2 + v0]")
                w("if warp_idx == 0:")
                w("    cute.arch.cp_async_bulk_wait_group(0, read=True)  # last tile's codes read")
            w("sync.arrive_and_wait()")
            if am == 2:
                w("words = []")
                w(f"for j in {R}(4):")
                w(f"    for ni0 in {R}(2):")
                w(f"        for v0 in {R}(2):")
                w("            n = 16 * wn + 8 * ni0 + 32 * j + 2 * lc + v0")
                w("            w = cutlass.Uint32(0)")
                w(f"            for mi in {R}(4):")
                w("                a = cute.arch.fmax(self.sX[(wm * 4 + mi) * bN + n],")
                w(f"                                   self.sX[((1 - wm) * 4 + mi) * bN + n], abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, -a{self.fmt.max_kw})")
                self.fmt.scale_and_rescale(w, "                ")
                w("                r_blk = cute.make_rmem_tensor(cute.make_layout(2), cutlass.Float32)")
                w(f"                base = v0 + 4 * mi + {ni0_step} * ni0 + {j_step} * j")
                w(f"                r_blk[0] = {av('base')} * rescale")
                w(f"                r_blk[1] = {av('base + 2')} * rescale")
                w(f"                q_blk = r_blk.load().to(cutlass.{self.fmt.elem})")
                w("                rQ[base] = q_blk[0]")
                w("                rQ[base + 2] = q_blk[1]")
                w("                w = w | (b << (8 * mi))")
                w("            words.append(w)")
                w("if wm == 0:")
                w("    if lr == 0:")
                w("        sfd32 = cute.make_tensor(cute.recast_ptr(self.mSFD.iterator, dtype=cutlass.Uint32),")
                w("                                 cute.make_layout(cute.size(self.mSFD) // 4))")
                w("        atom = (tn * ((m_dim + 127) // 128) + tm) * 128  # ceil(groups / 4) atoms per col")
                w(f"        for j in {R}(4):")
                w(f"            for ni0 in {R}(2):")
                w(f"                for v0 in {R}(2):")
                w("                    n32 = 16 * wn + 8 * ni0 + 2 * lc + v0")
                w("                    sfd32[atom + n32 * 4 + j] = words[(j * 2 + ni0) * 2 + v0]")
            else:
                w("sbytes = []")
                w(f"for mi in {R}(2):")
                w(f"    for j in {R}(4):")
                w(f"        for ni0 in {R}(2):")
                w(f"            for v0 in {R}(2):")
                w("                n = 16 * wn + 8 * ni0 + 32 * j + 2 * lc + v0")
                w("                a = cute.arch.fmax(part[((mi * 4 + j) * 2 + ni0) * 2 + v0],")
                w(f"                                   self.sX[((wm ^ 1) * 2 + mi) * bN + n], abs=True{self.fmt.max_kw})")
                w(f"                a = cute.arch.fmax(a, -a{self.fmt.max_kw})")
                self.fmt.scale_and_rescale(w, "                ")
                w(f"                for v1 in {R}(2):")
                w("                    i = v0 + 2 * v1 + 4 * mi + 8 * ni0 + 16 * j")
                w("                    acc[i] = acc[i] * rescale")
                w("                sbytes.append(b)")
                w("if wm % 2 == 0:")
                w("    if lr == 0:")
                w("        atom = (tn * ((m_dim + 127) // 128) + tm) * 512  # ceil(groups / 4) atoms per row")
                w(f"        for mi in {R}(2):")
                w(f"            for j in {R}(4):")
                w(f"                for ni0 in {R}(2):")
                w(f"                    for v0 in {R}(2):")
                w("                        n32 = 16 * wn + 8 * ni0 + 2 * lc + v0")
                w("                        self.mSFD[atom + n32 * 16 + j * 4 + wm // 2 + 2 * mi] = cutlass.Uint8(")
                w("                            sbytes[((mi * 4 + j) * 2 + ni0) * 2 + v0])")
        w("# codes: accumulator layout -> swizzled smem tile -> one TMA store per tile")
        if self.alias_xch:
            w("sync.arrive_and_wait()  # sX reads done before sQ writes")
        else:
            w(f"rQ = cute.make_rmem_tensor(acc.shape, cutlass.{self.fmt.elem})")
            w(f"rQ.store(acc.load().to(cutlass.{self.fmt.elem}))")
        w("thr_mma = self.tiled_mma.get_slice(tidx)")
        w("tCsQ = thr_mma.partition_C(self.sQ[(None, None, 0)])")
        w("cute.autovec_copy(rQ, tCsQ)")
        w("cute.arch.fence_view_async_shared()")
        w("sync.arrive_and_wait()")
        w("if warp_idx == 0:")
        w("    gQ = cute.local_tile(self.mQt, (bM, bN), (None, None, None))[(None, None, tm, tn, tl)]")
        w("    bSG_sQ, bSG_gQ = cute.nvgpu.cpasync.tma_partition(")
        w("        self.tma_atom_q, 0, cute.make_layout(1),")
        w("        cute.group_modes(self.sQ, 0, 2), cute.zipped_divide(gQ, (bM, bN)))")
        w("    cute.copy(self.tma_atom_q, bSG_sQ[(None, 0)], bSG_gQ[(None, (0, 0))])")
        w("    cute.arch.cp_async_bulk_commit_group()")

    def _smem(self, w):
        R = "cutlass.range_constexpr"
        vec = self.fmt.vec
        direct_f32 = self.round is None
        w(f"# smem round trip: V_ROWS rows at a time, one thread per {vec}-element block")
        w("thr_mma = self.tiled_mma.get_slice(tidx)")
        w("tCsV = thr_mma.partition_C(self.sV)")
        w("sVh = cute.make_tensor(self.sV.iterator, cute.make_layout((V_ROWS, bN), stride=(V_PITCH, 1)))")
        w("bands = band_map(self.tiled_mma, cute.size(acc), V_ROWS)  # trace time: value -> pass")
        w(f"for h in {R}(bM // V_ROWS):")
        with w.block():
            w(f"for i in {R}(cute.size(acc)):")
            w("    if cutlass.const_expr(bands[i] == h):")
            if direct_f32:
                w("        tCsV[i] = acc[i]")
            else:
                w("        tCsV[i] = acc[i].to(cutlass.BFloat16)")
            w("sync.arrive_and_wait()")
            if vec == 16:
                if not self.row:
                    raise EmitError(
                        "E-QUANT-VIA",
                        f"4-bit quantiser {self.c}: vec=16 column-blocked quantisation is not built",
                        self.where,
                        "declare blocks along the row-major column dimension",
                    )
                w("r = tidx % V_ROWS")
                w("jb0 = (tidx // V_ROWS) * 2")
                w(f"for sub in {R}(2):")
                with w.block():
                    w("jb = jb0 + sub")
                    if direct_f32:
                        w(f"rf = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.Float32)")
                        w(f"src = cute.make_tensor(self.sV.iterator + cute.assume(r * V_PITCH + {vec} * jb, divby=4),")
                        w(f"                       cute.make_layout({vec}))")
                        w("cute.autovec_copy(src, rf)")
                    else:
                        w(f"rv = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.BFloat16)")
                        w(f"src = cute.make_tensor(self.sV.iterator + cute.assume(r * V_PITCH + {vec} * jb, divby=8),")
                        w(f"                       cute.make_layout({vec}))")
                        w("cute.autovec_copy(src, rv)")
                        w(f"rf = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.Float32)")
                        w("rf.store(rv.load().to(cutlass.Float32))")
                    w("a = cutlass.Float32(0.0)")
                    w(f"for e in {R}({vec}):")
                    w(f"    a = cute.arch.fmax(a, rf[e], abs=True{self.fmt.max_kw})")
                    w(f"a = cute.arch.fmax(a, -a{self.fmt.max_kw})")
                    self.fmt.scale_and_rescale(w, "")
                    w(f"rq = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.{self.fmt.elem})")
                    self.fmt.codes(w, "rf", "rq", vec)
                    w("row = tm * bM + V_ROWS * h + r")
                    w(f"col0 = tn * bN + {vec} * jb")
                    w("if row < m_dim and col0 < n_dim:")
                    with w.block():
                        divby = min(vec, 128 // self.fmt.bits)
                        w("dst = cute.make_tensor(")
                        w(f"    self.mQ.iterator + cute.assume(row * n_dim + col0, divby={divby}),")
                        w(f"    cute.make_layout({vec}))")
                        w("cute.autovec_copy(rq, dst)")
                        w("rt = V_ROWS * h + r")
                        w("self.mSFD[(tm * ((n_dim + 63) // 64) + tn * 2 + (jb // 4)) * 512 + (rt % 32) * 16")
                        w("          + (rt // 32) * 4 + (jb % 4)] = cutlass.Uint8(b)")
                w("sync.arrive_and_wait()  # the next pass (or tile) reuses sV")
                return
            if direct_f32:
                w(f"rf = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.Float32)")
                if self.row:
                    w("r = tidx % V_ROWS")
                    w("jb = tidx // V_ROWS")
                    w(f"src = cute.make_tensor(self.sV.iterator + cute.assume(r * V_PITCH + {vec} * jb, divby=4),")
                    w(f"                       cute.make_layout({vec}))")
                    w("cute.autovec_copy(src, rf)")
                else:
                    w("c = tidx % bN")
                    w("g = tidx // bN")
                    w(f"for e in {R}({vec}):")
                    w(f"    rf[e] = sVh[({vec} * g + e, c)]")
            else:
                w(f"rv = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.BFloat16)")
                if self.row:
                    w("r = tidx % V_ROWS")
                    w("jb = tidx // V_ROWS")
                    w(f"src = cute.make_tensor(self.sV.iterator + cute.assume(r * V_PITCH + {vec} * jb, divby=8),")
                    w(f"                       cute.make_layout({vec}))")
                    w("cute.autovec_copy(src, rv)")
                else:
                    w("c = tidx % bN")
                    w("g = tidx // bN")
                    w(f"for e in {R}({vec}):")
                    w(f"    rv[e] = sVh[({vec} * g + e, c)]")
                w(f"rf = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.Float32)")
                w("rf.store(rv.load().to(cutlass.Float32))")
            w("a = cutlass.Float32(0.0)")
            w(f"for e in {R}({vec}):")
            w(f"    a = cute.arch.fmax(a, rf[e], abs=True{self.fmt.max_kw})")
            w(f"a = cute.arch.fmax(a, -a{self.fmt.max_kw})")
            self.fmt.scale_and_rescale(w, "")
            w(f"rq = cute.make_rmem_tensor(cute.make_layout({vec}), cutlass.{self.fmt.elem})")
            self.fmt.codes(w, "rf", "rq", vec)
            if self.row:
                w("row = tm * bM + V_ROWS * h + r")
                w(f"col0 = tn * bN + {vec} * jb")
                w("if row < m_dim and col0 < n_dim:")
                with w.block():
                    divby = min(vec, 128 // self.fmt.bits)
                    w("dst = cute.make_tensor(")
                    w(f"    self.mQ.iterator + cute.assume(row * n_dim + col0, divby={divby}),")
                    w(f"    cute.make_layout({vec}))")
                    w("cute.autovec_copy(rq, dst)")
                    w("self.mSFD[(tm * ((n_dim + 127) // 128) + tn) * 512 + (r % 32) * 16")
                    w("          + (V_ROWS // 32 * h + r // 32) * 4 + jb] = cutlass.Uint8(b)")
            else:
                w(f"row0 = tm * bM + V_ROWS * h + {vec} * g")
                w("col = tn * bN + c")
                w("if row0 < m_dim and col < n_dim:")
                with w.block():
                    w(f"for e in {R}({vec}):")
                    w("    self.mQ[(row0 + e, col, 0)] = rq[e]")
                    w("self.mSFD[(tn * ((m_dim + 127) // 128) + tm) * 512 + (c % 32) * 16 + (c // 32) * 4")
                    w("          + V_ROWS // 32 * h + g] = cutlass.Uint8(b)")
            w("sync.arrive_and_wait()  # the next pass (or tile) reuses sV")

    def kernel_tensor_params(self):
        c, s = self.c, self.s
        if self.shuffle:
            return [(f"tma_atom_{c}", "cute.CopyAtom"), (f"m{c.upper()}_tma", "cute.Tensor"),
                    (f"m{c.upper()}", "cute.Tensor"), (f"m{s.upper()}", "cute.Tensor")]
        return [(f"m{c.upper()}", "cute.Tensor"), (f"m{s.upper()}", "cute.Tensor")]

    def kernel_layout_params(self):
        return [(f"{self.c}_smem_layout", "cute.ComposedLayout")] if self.shuffle else []

    def kernel_args(self):
        c, s = self.c, self.s
        a = {f"m{c.upper()}": c, f"m{s.upper()}": s}
        if self.shuffle:
            a.update({f"tma_atom_{c}": f"tma_atom_{c}", f"m{c.upper()}_tma": f"tma_tensor_{c}",
                      f"{c}_smem_layout": f"{c}_smem_layout"})
        return a

    def prefetch(self):
        return [f"tma_atom_{self.c}"] if self.shuffle else []

    def acc_shape_tensor(self):
        return f"m{self.c.upper()}"

    def host_atoms(self, w):
        if not self.shuffle:
            return
        c = self.c
        w(f"{c}_layout = utils.LayoutEnum.from_tensor({c})")
        w(f"{c}_atom = cute.nvgpu.warpgroup.make_smem_layout_atom(")
        w(f"    sm90_utils.get_smem_layout_atom({c}_layout, {c}.element_type, bN), {c}.element_type)")
        w(f"{c}_smem_layout = cute.tile_to_shape({c}_atom, (bM, bN, 1), order=(0, 1, 2))")
        w(f"tma_atom_{c}, tma_tensor_{c} = cute.nvgpu.cpasync.make_tiled_tma_atom(")
        w(f"    cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), {c}, cute.slice_({c}_smem_layout, (None, None, 0)),")
        w("    (bM, bN))")

    def tile_call(self, frame):
        return f"{self.var}.quantize_body({frame['tidx']}, {frame['warp']}, tm, tn, tl)"


