# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GEMM epilogue block-reduction and pick lowerings (``BlockRedL``, ``PickL``)."""
from __future__ import annotations

from ... import expr as _expr
from ...base import DType, EmitError, dt
from ._base import SinkL, _body_begin, _body_end, _field, short


class BlockRedL(SinkL):
    """L2 (notes/l2/epilogue-reductions.md): per row of the tile, the sum or maximum of an epilogue value over the tile's
    bN columns (one block), stored as one FP32 per row and tile into ``out`` (M x N / bN, contiguous along the blocks).
    The order is the plan's ``sink.<o>.order`` ("warp_runs", 2, run), the interpreter's ``block_reduce``: each thread folds
    its own columns of the row in increasing order (the fragment's N atoms in order, each atom's two columns in order)
    from +0.0 (max: -inf); the four lanes of the row by butterfly, offset 2 then 1 ((t0 + t2) + (t1 + t3)); the warp
    along N that holds the second run of columns hands its partial to the first through shared memory, which adds it
    last (warp 0 + warp 1) and stores the rows below M."""

    def __init__(self, b, epi, plan, vals, where=None):
        self.b, self.epi, self.vals = b, epi, vals
        self.o = b.out
        self.op_name = b.reduce_op
        self.where = where
        self.order = tuple(plan[f"sink.{self.o}.order"])
        self.body = f"Blocks{self.o.upper()}Body"
        self.var = f"blocks_{self.o}"
        self.lse = self.op_name == "lse"
        if self.lse:
            self.fold = tuple(plan[f"sink.{self.o}.fold"])
            self.slots = plan[f"sink.{self.o}.slots"]
            self.atom_m = tuple(plan["atom_layout"])[0]
            self.tile = tuple(plan["tile_mnk"])

    def constants(self, w):
        w(f"BLK_RUN_{self.o.upper()} = {self.order[2]}  # sink {self.o}: the columns' runs per warp along N ({self.order})")

    def fields(self):
        return ["vals", "mR", "tiled_mma", "sX"]

    def init_params(self):
        return ["vals", "mR", "tiled_mma"]

    def ctor_args(self):
        return ["vals", f"mR_{self.o}", "tiled_mma"]

    def smem(self):
        return [(f"smem_blk_{self.o}", "cutlass.Float32", "bM * 2" if self.lse else "bM", 16)]

    def kernel_tensor_params(self):
        return [(f"mR_{self.o}", "cute.Tensor")]

    def kernel_args(self):
        return {f"mR_{self.o}": self.o}

    def _lse_body(self, w):
        """reference OnlineLSEReduce, operation for operation: per 64-row stripe and row slot, the
        two-pass fold of each subtile's elements (max first, then one rescale and one exp per element, fast exp); the swap
        shuffle over the four lanes of a row (lane g ends owning slot g); warp 0 merges warp 1's pair from shared memory
        (its own first) and stores log(s) + m (fast log)."""
        o, R = self.o, "cutlass.range_constexpr"
        _, sub, stripe = self.fold
        W, run = self.order[1], self.order[2]
        aps = sub // (8 * W)                      # a thread's N atoms per subtile
        nsub = self.tile[1] // sub
        sa = stripe // (self.atom_m * 16)         # a warp's M atoms per stripe
        if sa != 2:
            raise EmitError("E-SHAPE", f"block logsumexp {o}: {sa} M atoms per warp in a {stripe}-row stripe; the swap shuffle "
                            "is built for the four row slots of two atoms", self.where, "atom_layout (2, 2, 1)")
        slots = tuple(self.slots)
        if sorted(slots) != [0, 1, 2, 3]:
            raise EmitError("E-PLAN", f"sink.{o}.slots = {slots!r}: a permutation of 0..3 (the slot of row v1 + 2 fm)",
                            self.where, "(0, 1, 2, 3)")
        inv = [slots.index(k) for k in range(4)]          # slot k -> row index v1 + 2 fm
        w(f"acc = self.vals.v{self.epi.i}  # the value node's FP32 registers")
        w("sync = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI_THREADS)")
        w("thr_mma = self.tiled_mma.get_slice(tidx)")
        w("cC = thr_mma.partition_C(cute.make_identity_tensor((bM, bN)))  # (row, column) in the tile")
        w("m_dim = cute.size(self.mR, mode=[0])")
        w("lane = tidx % 32")
        w("g = lane % 4  # the lane among the row's four")
        w(f"wn = (cC[0][1] // BLK_RUN_{o.upper()}) % 2  # the warp along N: which runs of columns it holds")
        w("MM = cute.size(acc, mode=[1])")
        w("NEG = cutlass.Float32(float(\"-inf\"))")
        w(f"for st in {R}(MM // {sa}):")
        with w.block():
            w(f"# stripe st: rows of atoms {sa} st .. {sa} st + {sa - 1}; slot k holds row v1 + 2 fm = {tuple(inv)}[k]")
            w("ml = []")
            w("sl = []")
            w("rows = []")
            w(f"for k in {R}(4):")
            with w.block():
                w(f"fm = {sa} * st + {tuple(i // 2 for i in inv)}[k]")
                w(f"v1 = {tuple(i % 2 for i in inv)}[k]")
                w("rows.append(cC[2 * v1 + 4 * fm][0])")
                w("m = NEG")
                w("s = cutlass.Float32(0.0)")
                w(f"for sb in {R}({nsub}):")
                with w.block():
                    w(f"vmax = acc[2 * v1 + 4 * fm + 4 * MM * (sb * {aps})]")
                    w(f"for e in {R}(1, {2 * aps}):")
                    with w.block():
                        w(f"vmax = cute.arch.fmax(vmax, acc[e % 2 + 2 * v1 + 4 * fm + 4 * MM * (sb * {aps} + e // 2)])")
                    w("m_new = cute.arch.fmax(m, vmax)")
                    w("m_sub = cutlass.Float32(cutlass.select_(m_new == NEG, cutlass.Float32(0.0), m_new))")
                    w("s = s * cute.math.exp(m - m_sub, fastmath=True)")
                    w(f"for e in {R}({2 * aps}):")
                    with w.block():
                        w(f"s = s + cute.math.exp(acc[e % 2 + 2 * v1 + 4 * fm + 4 * MM * (sb * {aps} + e // 2)] - m_sub, "
                          "fastmath=True)")
                    w("m = m_new")
                w("ml.append(m)")
                w("sl.append(s)")
            w("# the lane merge: butterfly swap shuffle; lane g ends owning slot g at position 0")
            w(f"for logh in {R}(1, -1, -1):")
            with w.block():
                w("h = 1 << logh")
                w(f"for r in {R}(h):")
                with w.block():
                    w("sw = (g & h) == 0")
                    w("lm, um, ls, us = ml[r], ml[r + h], sl[r], sl[r + h]")
                    w("ml[r] = cutlass.Float32(cutlass.select_(sw, um, lm))")
                    w("ml[r + h] = cutlass.Float32(cutlass.select_(sw, lm, um))")
                    w("sl[r] = cutlass.Float32(cutlass.select_(sw, us, ls))")
                    w("sl[r + h] = cutlass.Float32(cutlass.select_(sw, ls, us))")
                    w("om = cute.arch.shuffle_sync_bfly(ml[r], offset=h)")
                    w("os_ = cute.arch.shuffle_sync_bfly(sl[r], offset=h)")
                    w("ml[r], sl[r] = self.merge(ml[r + h], sl[r + h], om, os_)")
            w("row = rows[0]")
            w(f"for k in {R}(1, 4):")
            with w.block():
                w("row = cutlass.Int32(cutlass.select_(g == k, rows[k], row))")
            w("if wn == 1:")
            with w.block():
                w("self.sX[(row, 0)] = ml[0]")
                w("self.sX[(row, 1)] = sl[0]")
            w("part.append((row, ml[0], sl[0]))")
        w("sync.arrive_and_wait()")
        w("if wn == 0:")
        with w.block():
            w(f"for st in {R}(MM // {sa}):")
            with w.block():
                w("row, m0, s0 = part[st]")
                w("mf, sf = self.merge(m0, s0, self.sX[(row, 0)], self.sX[(row, 1)])  # warp 0's own first")
                w("if tm * bM + row < m_dim:")
                with w.block():
                    w("self.mR[(tm * bM + row, tn, tl)] = cute.math.log(sf, fastmath=True) + mf")
        w("sync.arrive_and_wait()  # the buffer is free for the next tile")

    def _plain_body(self, w):
        """The sum or max: per-thread fold, lane butterfly, warp 1 -> warp 0 through shared memory."""
        o, R = self.o, "cutlass.range_constexpr"
        sum_ = self.op_name == "sum"
        comb = (lambda x, y: f"{x} + {y}") if sum_ else (lambda x, y: f"cute.arch.fmax({x}, {y})")
        w(f"acc = self.vals.v{self.epi.i}  # the value node's FP32 registers")
        w("sync = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI_THREADS)")
        w("thr_mma = self.tiled_mma.get_slice(tidx)")
        w("cC = thr_mma.partition_C(cute.make_identity_tensor((bM, bN)))  # (row, column) in the tile")
        w("m_dim = cute.size(self.mR, mode=[0])")
        w("lane = tidx % 32")
        w(f"wn = (cC[0][1] // BLK_RUN_{o.upper()}) % 2  # the warp along N: which runs of columns it holds")
        w("MM = cute.size(acc, mode=[1])")
        w("part = []")
        w(f"for fm in {R}(MM):")
        with w.block():
            w(f"for v1 in {R}(2):")
            with w.block():
                w("# this thread's columns of the row in increasing order: the N atoms, each atom's two columns")
                w("a = cutlass.Float32(0.0)" if sum_ else "a = cutlass.Float32(float(\"-inf\"))")
                w(f"for fn in {R}(cute.size(acc, mode=[2])):")
                with w.block():
                    w(f"for v0 in {R}(2):")
                    with w.block():
                        w(f"a = {comb('a', 'acc[v0 + 2 * v1 + 4 * fm + 4 * MM * fn]')}")
                w(f"a = {comb('a', 'cute.arch.shuffle_sync_bfly(a, offset=2)')}  # lanes: (t0 + t2), (t1 + t3)")
                w(f"a = {comb('a', 'cute.arch.shuffle_sync_bfly(a, offset=1)')}  # then their sum")
                w("part.append(a)")
        w("if wn == 1 and lane % 4 == 0:")
        with w.block():
            w(f"for fm in {R}(MM):")
            with w.block():
                w(f"for v1 in {R}(2):")
                with w.block():
                    w("self.sX[cC[2 * v1 + 4 * fm][0]] = part[fm * 2 + v1]")
        w("sync.arrive_and_wait()")
        w("if wn == 0 and lane % 4 == 0:")
        with w.block():
            w(f"for fm in {R}(MM):")
            with w.block():
                w(f"for v1 in {R}(2):")
                with w.block():
                    w("r = cC[2 * v1 + 4 * fm][0]")
                    w("if tm * bM + r < m_dim:")
                    with w.block():
                        w(f"self.mR[(tm * bM + r, tn, tl)] = {comb('part[fm * 2 + v1]', 'self.sX[r]')}  # warp 0 + warp 1")
        w("sync.arrive_and_wait()  # the buffer is free for the next tile")

    def body_class(self, w):
        o = self.o
        w.tag(f"block {self.op_name} {o}", self.where)
        _body_begin(w, self.body)
        w(f"class {self.body}:")
        with w.block():
            w(f'"""{o}: per row and tile, the {self.op_name} of value {self.epi.i} over the tile columns (one FP32 per row and tile)."""')
            w("")
            w("@cute.jit")
            w("def views(self, px):")
            with w.block():
                if self.lse:
                    w("self.sX = cute.make_tensor(px, cute.make_layout((bM, 2)))  # warp 1's (max, sum) per row")
                else:
                    w("self.sX = cute.make_tensor(px, cute.make_layout(bM))  # the second warp along N's partial per row")
            w("")
            if self.lse:
                w("@cute.jit")
                w("def merge(self, m, s, om, os):")
                with w.block():
                    w('"""Merge two online LSE (max, sum) partials, guarding against an empty -inf slot."""')
                    w("m_new = cute.arch.fmax(m, om)")
                    w("m_sub = cutlass.Float32(cutlass.select_(m_new == cutlass.Float32(float(\"-inf\")), cutlass.Float32(0.0), m_new))")
                    w("s_new = s * cute.math.exp(m - m_sub, fastmath=True) + os * cute.math.exp(om - m_sub, fastmath=True)")
                    w("return m_new, s_new")
                w("")
            w("@cute.jit")
            w("def block_body(self, tidx, warp_idx, tm, tn, tl):")
            with w.block():
                w('"""One tile: ``tidx`` / ``warp_idx`` are the thread / warp in its math group."""')
                if self.lse:
                    w("part = []")
                    self._lse_body(w)
                else:
                    self._plain_body(w)
        _body_end(w, self.body)
        w("")

    def tile_call(self, frame):
        return f"{self.var}.block_body({frame['tidx']}, {frame['warp']}, tm, tn, tl)"


class PickL(SinkL):
    """L2: per row of the tile, the epilogue value at the column the row's index names: each thread
    reads its rows' indices, and the thread holding the matching element stores it unless it
    is -inf; rows at or past M are not read or written. No fold, no exchange, no barrier. The plan's extents give whole
    tiles along N, so an index at or past N matches no element."""

    def __init__(self, k, epi, plan, vals, where=None):
        self.k, self.epi, self.vals = k, epi, vals
        self.o, self.i = k.out, k.index
        self.where = where
        self.body = f"Pick{self.o.upper()}Body"
        self.var = f"pick_{self.o}"

    def fields(self):
        return ["vals", "mP", "mI", "tiled_mma"]

    def init_params(self):
        return ["vals", "mP", "mI", "tiled_mma"]

    def ctor_args(self):
        return ["vals", f"mP_{self.o}", f"mI_{self.o}", "tiled_mma"]

    def kernel_tensor_params(self):
        return [(f"mP_{self.o}", "cute.Tensor"), (f"mI_{self.o}", "cute.Tensor")]

    def kernel_args(self):
        return {f"mP_{self.o}": self.o, f"mI_{self.o}": self.i}

    def body_class(self, w):
        o, R = self.o, "cutlass.range_constexpr"
        w.tag(f"pick {o}", self.where)
        _body_begin(w, self.body)
        w(f"class {self.body}:")
        with w.block():
            w(f'"""{o}: per row, value {self.epi.i} at the column {self.i} names (one FP32 per row)."""')
            w("")
            w("@cute.jit")
            w("def pick_body(self, tidx, warp_idx, tm, tn, tl):")
            with w.block():
                w('"""One tile: ``tidx`` / ``warp_idx`` are the thread / warp in its math group."""')
                w(f"acc = self.vals.v{self.epi.i}  # the value node's FP32 registers")
                w("thr_mma = self.tiled_mma.get_slice(tidx)")
                w("cC = thr_mma.partition_C(cute.make_identity_tensor((bM, bN)))  # (row, column) in the tile")
                w("m_dim = cute.size(self.mP, mode=[0])")
                w("MM = cute.size(acc, mode=[1])")
                w("NN = cute.size(acc, mode=[2])")
                w("NEG = cutlass.Float32(float(\"-inf\"))")
                w(f"for fm in {R}(MM):")
                with w.block():
                    w(f"for v1 in {R}(2):")
                    with w.block():
                        w("rg = tm * bM + cC[2 * v1 + 4 * fm][0]  # the row")
                        w("if rg < m_dim:")
                        with w.block():
                            w("t = cutlass.Int32(self.mI[(rg, tl)])  # the row's index, read as Int32")
                            w(f"for fn in {R}(NN):")
                            with w.block():
                                w(f"for v0 in {R}(2):")
                                with w.block():
                                    w("e = v0 + 2 * v1 + 4 * fm + 4 * MM * fn")
                                    w("if tn * bN + cC[e][1] == t:")
                                    with w.block():
                                        w("val = acc[e]")
                                        w("if val != NEG:  # skip empty -inf sentinel")
                                        with w.block():
                                            w("self.mP[(rg, tl)] = val")
        _body_end(w, self.body)
        w("")

    def tile_call(self, frame):
        return f"{self.var}.pick_body({frame['tidx']}, {frame['warp']}, tm, tn, tl)"


class ColBlockRedL(SinkL):
    """Column-wise tile sum over ``bM`` rows (``ex.sum(ex.col_blocks(x, bM), axis=0)`` -> ``[M // bM, N]``)."""

    def __init__(self, cb, epi, plan, vals, where=None):
        self.cb, self.epi, self.vals = cb, epi, vals
        self.o = cb.out
        self.m_warps = int(plan["atom_layout"][0])
        self.where = where
        self.body = f"ColBlocks{self.o.upper()}Body"
        self.var = f"cblocks_{self.o}"

    def fields(self):
        return ["vals", "mCR", "tiled_mma", "sX"]

    def init_params(self):
        return ["vals", "mCR", "tiled_mma"]

    def ctor_args(self):
        return ["vals", f"mCR_{self.o}", "tiled_mma"]

    def smem(self):
        return [(f"smem_cblk_{self.o}", "cutlass.Float32", f"bN * {self.m_warps}", 16)]

    def kernel_tensor_params(self):
        return [(f"mCR_{self.o}", "cute.Tensor")]

    def kernel_args(self):
        return {f"mCR_{self.o}": self.o}

    def body_class(self, w):
        R = "cutlass.range_constexpr"
        mw = self.m_warps
        w.tag(f"col_block sum {self.o}", self.where)
        _body_begin(w, self.body)
        w(f"class {self.body}:")
        with w.block():
            w(f'"""{self.o}: per row-tile and column, sum of value {self.epi.i} over the tile rows."""')
            w("")
            w("@cute.jit")
            w("def views(self, px):")
            with w.block():
                w(f"self.sX = cute.make_tensor(px, cute.make_layout(({mw}, bN)))  # per-M-warp partial per column")
            w("")
            w("@cute.jit")
            w("def colblock_body(self, tidx, warp_idx, tm, tn, tl):")
            with w.block():
                w(f"acc = self.vals.v{self.epi.i}")
                w("sync = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI_THREADS)")
                w("thr_mma = self.tiled_mma.get_slice(tidx)")
                w("cC = thr_mma.partition_C(cute.make_identity_tensor((bM, bN)))")
                w("m_tiles_out = cute.size(self.mCR, mode=[0])")
                w("n_dim = cute.size(self.mCR, mode=[1])")
                w("lane = tidx % 32")
                w("MM = cute.size(acc, mode=[1])")
                w("NN = cute.size(acc, mode=[2])")
                w(f"wm = cC[0][0] // 16  # M-warp index in 0..{mw - 1}")
                w(f"for fn in {R}(NN):")
                with w.block():
                    w(f"for v0 in {R}(2):")
                    with w.block():
                        w("a = cutlass.Float32(0.0)")
                        w(f"for fm in {R}(MM):")
                        with w.block():
                            w(f"for v1 in {R}(2):")
                            with w.block():
                                w("a = a + acc[v0 + 2 * v1 + 4 * fm + 4 * MM * fn]")
                        w("a = a + cute.arch.shuffle_sync_bfly(a, offset=16)")
                        w("a = a + cute.arch.shuffle_sync_bfly(a, offset=8)")
                        w("a = a + cute.arch.shuffle_sync_bfly(a, offset=4)")
                        w("if lane < 4:")
                        with w.block():
                            w("col_loc = cC[v0 + 4 * MM * fn][1]")
                            w("self.sX[(wm, col_loc)] = a")
                w("sync.arrive_and_wait()")
                w("if wm == 0 and lane < 4:")
                with w.block():
                    w(f"for fn in {R}(NN):")
                    with w.block():
                        w(f"for v0 in {R}(2):")
                        with w.block():
                            w("col_loc = cC[v0 + 4 * MM * fn][1]")
                            w("cg = tn * bN + col_loc")
                            w("if tm < m_tiles_out and cg < n_dim:")
                            with w.block():
                                w("tot = cutlass.Float32(0.0)")
                                w(f"for wi in {R}({mw}):")
                                with w.block():
                                    w("tot = tot + self.sX[(wi, col_loc)]")
                                w("self.mCR[(tm, cg, tl)] = tot")
                w("sync.arrive_and_wait()")
        _body_end(w, self.body)
        w("")

    def tile_call(self, frame):
        return f"{self.var}.colblock_body({frame['tidx']}, {frame['warp']}, tm, tn, tl)"


class PairStoreL(SinkL):
    """Vectorized mini-tile staged store of a ``compact`` (2N -> N) or ``expand`` (N -> 2N) paired GEMM output on SM120."""

    def __init__(self, st, out_gv, epi, plan, vals, where=None):
        self.st, self.out_gv, self.epi, self.vals = st, out_gv, epi, vals
        self.o = st.dest
        self.pair_mode = st.pair_mode
        self.out_dtype = out_gv.vtype.dtype
        self.out_width = out_gv.vtype.dtype.width
        self.v_elems = max(1, 128 // self.out_width)
        self.row_major = (out_gv.vtype.major == out_gv.vtype.shape[1])
        self.tile_rows = 16 if self.pair_mode == "compact" else 8
        self.where = where
        self.body = f"PairStore{self.o.upper()}Body"
        self.var = f"pstore_{self.o}"

    def fields(self):
        return ["vals", "mOut", "tiled_mma", "sP"]

    def init_params(self):
        return ["vals", "mOut", "tiled_mma"]

    def ctor_args(self):
        return ["vals", f"mP_{self.o}", "tiled_mma"]

    def smem(self):
        cols = "bN // 2" if self.pair_mode == "compact" else "bN * 2"
        return [(f"smem_ps_{self.o}", f"cutlass.{self.out_dtype.cutlass}",
                 f"{self.tile_rows} * (({cols}) + {self.v_elems})", 128)]

    def kernel_tensor_params(self):
        return [(f"mP_{self.o}", "cute.Tensor")]

    def kernel_args(self):
        return {f"mP_{self.o}": self.o}

    def acc_shape_tensor(self):
        return f"cute.make_identity_tensor((cute.size(mP_{self.o}, mode=[0]), cute.size(mP_{self.o}, mode=[1]) * 2 if {self.pair_mode == 'compact'} else cute.size(mP_{self.o}, mode=[1]) // 2, cute.size(mP_{self.o}, mode=[2])))"

    def body_class(self, w):
        R = "cutlass.range_constexpr"
        dt_c = self.out_dtype.cutlass
        tr = self.tile_rows
        ve = self.v_elems
        cols = "bN // 2" if self.pair_mode == "compact" else "bN * 2"
        w.tag(f"pair store {self.o} ({self.pair_mode})", self.where)
        _body_begin(w, self.body)
        w(f"class {self.body}:")
        with w.block():
            w("@cute.jit")
            w("def views(self, ps):")
            with w.block():
                w(f"self.sP = cute.make_tensor(ps, cute.make_layout(({tr}, {cols}), stride=(({cols}) + {ve}, 1)))")
            w("")
            w("@cute.jit")
            w("def store_body(self, tidx, warp_idx, tm, tn, tl):")
            with w.block():
                w(f"val = self.vals.v{self.epi.i}")
                w("sync = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI_THREADS)")
                w("thr_mma = self.tiled_mma.get_slice(tidx)")
                w("cC = thr_mma.partition_C(cute.make_identity_tensor((bM, bN)))")
                w("m_dim = cute.size(self.mOut, mode=[0])")
                w("n_out = cute.size(self.mOut, mode=[1])")
                w("MM = cute.size(val, mode=[1])")
                w("NN = cute.size(val, mode=[2])")
                w(f"for p in {R}(bM // {tr}):")
                with w.block():
                    w(f"r_lo = p * {tr}")
                    w(f"r_hi = r_lo + {tr}")
                    w(f"for fm in {R}(MM):")
                    with w.block():
                        if self.pair_mode == "compact":
                            w(f"for v1 in {R}(2):")
                            with w.block():
                                w("rl = cC[2 * v1 + 4 * fm][0]")
                                w("if rl >= r_lo and rl < r_hi:")
                                with w.block():
                                    w(f"for fn in {R}(NN):")
                                    with w.block():
                                        w("cl = cC[4 * MM * fn][1] // 2")
                                        w(f"self.sP[(rl - r_lo, cl)] = val[(v1, fm, fn)].to(cutlass.{dt_c})")
                        else:
                            w(f"for v1 in {R}(2):")
                            with w.block():
                                w("rl = cC[2 * v1 + 4 * fm][0]")
                                w("if rl >= r_lo and rl < r_hi:")
                                with w.block():
                                    w(f"for fn in {R}(NN):")
                                    with w.block():
                                        w(f"for v0 in {R}(2):")
                                        with w.block():
                                            w("e_idx = v0 + 2 * v1")
                                            w("cl = cC[e_idx + 4 * fm + 4 * MM * fn][1] * 2")
                                            w(f"self.sP[(rl - r_lo, cl)] = val[(2 * e_idx, fm, fn)].to(cutlass.{dt_c})")
                                            w(f"self.sP[(rl - r_lo, cl + 1)] = val[(2 * e_idx + 1, fm, fn)].to(cutlass.{dt_c})")
                    w("sync.arrive_and_wait()")
                    w(f"for _vi in {R}(({tr} * (({cols}) // {ve}) + EPI_THREADS - 1) // EPI_THREADS):")
                    with w.block():
                        w("vid = tidx + _vi * EPI_THREADS")
                        w(f"if vid < {tr} * (({cols}) // {ve}):")
                        with w.block():
                            w(f"r_loc = vid // (({cols}) // {ve})")
                            w(f"c_loc = (vid % (({cols}) // {ve})) * {ve}")
                            w("rg = tm * bM + r_lo + r_loc")
                            w(f"cg = tn * ({cols}) + c_loc")
                            if self.row_major:
                                w(f"if rg < m_dim and cg + {ve} <= n_out:")
                                with w.block():
                                    w(f"r_vec = cute.make_rmem_tensor(cute.make_layout({ve}), cutlass.{dt_c})")
                                    w(f"for _k in {R}({ve}):")
                                    with w.block():
                                        w("r_vec[_k] = self.sP[(r_loc, c_loc + _k)]")
                                    w("off = (tl * m_dim + rg) * n_out + cg")
                                    w(f"dst = cute.make_tensor(self.mOut.iterator + cute.assume(off, divby={ve}), cute.make_layout({ve}))")
                                    w("cute.autovec_copy(r_vec, dst)")
                                w("else:")
                                with w.block():
                                    w("if rg < m_dim and cg < n_out:")
                                    with w.block():
                                        w(f"for _k in {R}({ve}):")
                                        with w.block():
                                            w("if cg + _k < n_out:")
                                            with w.block():
                                                w("self.mOut[(rg, cg + _k, tl)] = self.sP[(r_loc, c_loc + _k)]")
                            else:
                                w("if rg < m_dim and cg < n_out:")
                                with w.block():
                                    w(f"for _k in {R}({ve}):")
                                    with w.block():
                                        w("if cg + _k < n_out:")
                                        with w.block():
                                            w("self.mOut[(rg, cg + _k, tl)] = self.sP[(r_loc, c_loc + _k)]")
                    w("sync.arrive_and_wait()")
        _body_end(w, self.body)
        w("")

    def tile_call(self, frame):
        return f"{self.var}.store_body({frame['tidx']}, {frame['warp']}, tm, tn, tl)"


class PairQuantL(SinkL):
    """Low-SMEM (2 KiB) warp-shuffle + vectorized ``MX8.compact_pairs`` (2N -> N) quantiser on SM120."""

    def __init__(self, q, codes_gv, scales_gv, epi, plan, vals, where=None):
        from ._quant import QFmt
        self.q, self.epi, self.vals = q, epi, vals
        self.c, self.s = q.out_codes, q.out_scales
        self.fmt = QFmt(codes_gv, scales_gv, rule=q.rule, norm_const=q.norm_const)
        self.pair_mode = q.pair_mode
        self.atom = tuple(plan["atom_layout"])
        self.tile_n = int(plan["tile_mnk"][1])
        self.row_major = (codes_gv.vtype.major == codes_gv.vtype.shape[1])
        if q.pair_mode != "compact" or self.fmt.bits != 8 or not self.fmt.row or not self.row_major:
            raise EmitError(
                "E-QUANT-VIA",
                f"PairQuantL {self.c}: requires pair_mode='compact', 8-bit row-major codes, and row-blocked scales, "
                f"got pair_mode={q.pair_mode!r}, bits={self.fmt.bits}, row={self.fmt.row}, row_major={self.row_major}",
                where,
                "use MX8.compact_pairs or MX8_E5M2.compact_pairs (row-major, blocked along columns)",
            )
        self.fast_shuffle = (
            self.atom in ((2, 2, 1), (4, 2, 1))
            and self.tile_n == 128
            and self.fmt.vec == 32
            and self.fmt.bits == 8
            and (self.fmt.nan or self.fmt.is_e5m2)
        )
        self.where = where
        self.body = f"PairQuant{self.c.upper()}Body"
        self.var = f"pquant_{self.c}"

    def fields(self):
        if self.fast_shuffle:
            return ["vals", "mQ", "mSF", "tiled_mma", "sX", "sQ"]
        return ["vals", "mQ", "mSF", "tiled_mma", "sV"]

    def init_params(self):
        return ["vals", "mQ", "mSF", "tiled_mma"]

    def ctor_args(self):
        return ["vals", f"mQ_{self.c}", f"mSF_{self.s}", "tiled_mma"]

    def smem(self):
        if self.fast_shuffle:
            return [(f"smem_pq_{self.c}", "cutlass.Float32", "bM * (bN // 64) * 2", 16)]
        return [(f"smem_pq_{self.c}", "cutlass.Float32", "bM * (bN // 2)", 16)]

    def kernel_tensor_params(self):
        return [(f"mQ_{self.c}", "cute.Tensor"), (f"mSF_{self.s}", "cute.Tensor")]

    def kernel_args(self):
        return {f"mQ_{self.c}": self.c, f"mSF_{self.s}": self.s}

    def acc_shape_tensor(self):
        return f"cute.make_identity_tensor((cute.size(mQ_{self.c}, mode=[0]), cute.size(mQ_{self.c}, mode=[1]) * 2, cute.size(mQ_{self.c}, mode=[2])))"

    def body_class(self, w):
        R = "cutlass.range_constexpr"
        fmt = self.fmt
        w.tag(f"pair quant {self.c}", self.where)
        _body_begin(w, self.body)
        w(f"class {self.body}:")
        with w.block():
            if self.fast_shuffle:
                am = self.atom[0]
                mi_n = 2 if am == 4 else 4
                m_step = 64 if am == 4 else 32
                w("@cute.jit")
                w("def views(self, pv):")
                with w.block():
                    w("self.sX = cute.make_tensor(pv, cute.make_layout((2, bM, bN // 64)))")
                    w(f"self.sQ = cute.make_tensor(cute.recast_ptr(pv, dtype=cutlass.{fmt.elem}), cute.make_layout((32, bN // 2)))")
                w("")
                w("@cute.jit")
                w("def quant_body(self, tidx, warp_idx, tm, tn, tl):")
                with w.block():
                    w(f"val = self.vals.v{self.epi.i}")
                    w("sync = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI_THREADS)")
                    w("m_dim = cute.size(self.mQ, mode=[0])")
                    w("n_half = cute.size(self.mQ, mode=[1])")
                    w("lane = tidx % 32")
                    w("lr = lane // 4")
                    w("lc = lane % 4")
                    w(f"wm = warp_idx % {am}")
                    w(f"wn = warp_idx // {am}")
                    fmt.constants(w)
                    w("# Step 1: warp-shuffle block amax (4 lanes x 2 warps = 32 compact cols), 2 KiB sX")
                    w(f"for v1 in {R}(2):")
                    with w.block():
                        w(f"for mi in {R}({mi_n}):")
                        with w.block():
                            w(f"m = 16 * wm + 8 * v1 + lr + {m_step} * mi")
                            w(f"for blk in {R}(2):")
                            with w.block():
                                w("a = cutlass.Float32(0.0)")
                                w(f"for js in {R}(2):")
                                with w.block():
                                    w(f"for ni0 in {R}(2):")
                                    with w.block():
                                        w("fn = ni0 + 2 * (2 * blk + js)")
                                        w(f"a = cute.arch.fmax(a, val[(v1, mi, fn)].to(cutlass.Float32), abs=True{fmt.max_kw})")
                                w(f"a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=1), abs=True{fmt.max_kw})")
                                w(f"a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, offset=2), abs=True{fmt.max_kw})")
                                w("if lc == 0:")
                                with w.block():
                                    w("self.sX[(wn, m, blk)] = a")
                    w("sync.arrive_and_wait()")
                    w("# Step 2: merge warp pair maxima, emit E8M0 scales, quantize codes in registers")
                    w(f"rQ = cute.make_rmem_tensor((2, {mi_n}, 8), cutlass.{fmt.elem})")
                    w(f"for v1 in {R}(2):")
                    with w.block():
                        w(f"for mi in {R}({mi_n}):")
                        with w.block():
                            w(f"m = 16 * wm + 8 * v1 + lr + {m_step} * mi")
                            w(f"for blk in {R}(2):")
                            with w.block():
                                w(f"a = cute.arch.fmax(self.sX[(0, m, blk)], self.sX[(1, m, blk)], abs=True{fmt.max_kw})")
                                w(f"a = cute.arch.fmax(a, -a{fmt.max_kw})")
                                fmt.scale_and_rescale(w)
                                w(f"for js in {R}(2):")
                                with w.block():
                                    w(f"for ni0 in {R}(2):")
                                    with w.block():
                                        w("fn = ni0 + 2 * (2 * blk + js)")
                                        w(f"rQ[(v1, mi, fn)] = (val[(v1, mi, fn)].to(cutlass.Float32) * rescale).to(cutlass.{fmt.elem})")
                                w("if wn == 0 and lc == 0:")
                                with w.block():
                                    w("rg_s = tm * bM + m")
                                    w("if rg_s < m_dim and tn * (bN // 2) + blk * 32 < n_half:")
                                    with w.block():
                                        w("blk_n = tn * ((bN // 2) // 32) + blk")
                                        w("b_pfx = tl * ((m_dim + 127) // 128) * ((n_half + 127) // 128) * 512")
                                        w("sfd_idx = b_pfx + (tm * ((n_half + 127) // 128) + (blk_n // 4)) * 512 + (m % 32) * 16 + (m // 32) * 4 + (blk_n % 4)")
                                        w("self.mSF[sfd_idx] = cutlass.Uint8(b)")
                    w("sync.arrive_and_wait()")
                    w("# Step 3: alias sQ onto the same 2 KiB buffer (32x64 E4M3), 4 passes of coalesced 128-bit stores")
                    w(f"for p in {R}(bM // 32):")
                    with w.block():
                        w("r_lo = p * 32")
                        w("r_hi = r_lo + 32")
                        w(f"for mi in {R}({mi_n}):")
                        with w.block():
                            w(f"for v1 in {R}(2):")
                            with w.block():
                                w(f"m = 16 * wm + 8 * v1 + lr + {m_step} * mi")
                                w("if m >= r_lo and m < r_hi:")
                                with w.block():
                                    w(f"for j in {R}(4):")
                                    with w.block():
                                        w(f"for ni0 in {R}(2):")
                                        with w.block():
                                            w("c_loc = 8 * wn + 4 * ni0 + 16 * j + lc")
                                            w("self.sQ[(m - r_lo, c_loc)] = rQ[(v1, mi, ni0 + 2 * j)]")
                        w("sync.arrive_and_wait()")
                        w(f"for _vi in {R}((32 * ((bN // 2) // 16) + EPI_THREADS - 1) // EPI_THREADS):")
                        with w.block():
                            w("vid = tidx + _vi * EPI_THREADS")
                            w("if vid < 32 * ((bN // 2) // 16):")
                            with w.block():
                                w("r_loc = vid // ((bN // 2) // 16)")
                                w("c_loc = (vid % ((bN // 2) // 16)) * 16")
                                w("rg = tm * bM + r_lo + r_loc")
                                w("cg = tn * (bN // 2) + c_loc")
                                if self.row_major:
                                    w("if rg < m_dim and cg + 16 <= n_half:")
                                    with w.block():
                                        w(f"r_vec = cute.make_rmem_tensor(cute.make_layout(16), cutlass.{fmt.elem})")
                                        w(f"for _k in {R}(16):")
                                        with w.block():
                                            w("r_vec[_k] = self.sQ[(r_loc, c_loc + _k)]")
                                        w("off = (tl * m_dim + rg) * n_half + cg")
                                        w("dst = cute.make_tensor(self.mQ.iterator + cute.assume(off, divby=16), cute.make_layout(16))")
                                        w("cute.autovec_copy(r_vec, dst)")
                                    w("else:")
                                    with w.block():
                                        w("if rg < m_dim and cg < n_half:")
                                        with w.block():
                                            w(f"for _k in {R}(16):")
                                            with w.block():
                                                w("if cg + _k < n_half:")
                                                with w.block():
                                                    w("self.mQ[(rg, cg + _k, tl)] = self.sQ[(r_loc, c_loc + _k)]")
                                else:
                                    w("if rg < m_dim and cg < n_half:")
                                    with w.block():
                                        w(f"for _k in {R}(16):")
                                        with w.block():
                                            w("if cg + _k < n_half:")
                                            with w.block():
                                                w("self.mQ[(rg, cg + _k, tl)] = self.sQ[(r_loc, c_loc + _k)]")
                        w("sync.arrive_and_wait()")
            else:
                w("@cute.jit")
                w("def views(self, pv):")
                with w.block():
                    w("self.sV = cute.make_tensor(pv, cute.make_layout((bM, bN // 2)))")
                w("")
                w("@cute.jit")
                w("def quant_body(self, tidx, warp_idx, tm, tn, tl):")
                with w.block():
                    w(f"val = self.vals.v{self.epi.i}")
                    w("sync = pipeline.NamedBarrier(barrier_id=5, num_threads=EPI_THREADS)")
                    w("thr_mma = self.tiled_mma.get_slice(tidx)")
                    w("cC = thr_mma.partition_C(cute.make_identity_tensor((bM, bN)))")
                    w("m_dim = cute.size(self.mQ, mode=[0])")
                    w("n_half = cute.size(self.mQ, mode=[1])")
                    w("MM = cute.size(val, mode=[1])")
                    w("NN = cute.size(val, mode=[2])")
                    w(f"for fm in {R}(MM):")
                    with w.block():
                        w(f"for fn in {R}(NN):")
                        with w.block():
                            w(f"for v1 in {R}(2):")
                            with w.block():
                                w("rl = cC[2 * v1 + 4 * fm][0]")
                                w("cl = cC[4 * MM * fn][1] // 2")
                                w("self.sV[(rl, cl)] = val[(v1, fm, fn)].to(cutlass.Float32)")
                    w("sync.arrive_and_wait()")
                    fmt.constants(w)
                    w("row_g = tm * bM + tidx")
                    w(f"for blk in {R}((bN // 2) // 32):")
                    with w.block():
                        w("rf = cute.make_rmem_tensor(cute.make_layout(32), cutlass.Float32)")
                        w(f"for _e in {R}(32):")
                        with w.block():
                            w("rf[_e] = self.sV[(tidx, blk * 32 + _e)]")
                        w("a = cutlass.Float32(0.0)")
                        w(f"for _e in {R}(32):")
                        with w.block():
                            w(f"a = cute.arch.fmax(a, rf[_e], abs=True{fmt.max_kw})")
                        w(f"a = cute.arch.fmax(a, -a{fmt.max_kw})")
                        fmt.scale_and_rescale(w)
                        w(f"rq = cute.make_rmem_tensor(cute.make_layout(32), cutlass.{fmt.elem})")
                        fmt.codes(w, "rf", "rq", 32)
                        w("col0 = tn * (bN // 2) + blk * 32")
                        w("if row_g < m_dim and col0 < n_half:")
                        with w.block():
                            w(f"for _e in {R}(32):")
                            with w.block():
                                w("self.mQ[(row_g, col0 + _e, tl)] = rq[_e]")
                            w("blk_n = tn * ((bN // 2) // 32) + blk")
                            w("sfd_idx = (tm * ((n_half + 127) // 128) + (blk_n // 4)) * 512 + (tidx % 32) * 16 + (tidx // 32) * 4 + (blk_n % 4)")
                            w("self.mSF[sfd_idx] = cutlass.Uint8(b)")
                    w("sync.arrive_and_wait()")
        _body_end(w, self.body)
        w("")

    def tile_call(self, frame):
        return f"{self.var}.quant_body({frame['tidx']}, {frame['warp']}, tm, tn, tl)"


