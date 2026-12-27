# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GEMM epilogue, value, store, quantiser, block-reduction, and pick lowerings extracted from ``emitter.py``."""
from __future__ import annotations

import re

from ... import expr as _expr
from ...base import DType, EmitError, dt


def short(d: DType):
    """The dt attribute name of a dtype (bf16, e4m3, e8m0, ...)."""
    return {v: k for k, v in vars(dt).items() if isinstance(v, DType)}[d]


def _field(w, name, constexpr=False):
    w(f"{name}: {'cutlass.Constexpr' if constexpr else 'Any'} = field(init=False, default=None)")


def _body_begin(w, name):
    w(f"# @body {name} begin")


def _body_end(w, name):
    w(f"# @body {name} end")


class EpiL:
    """One traced epilogue expression -> a module-level FP32 function ``epi_value_<i>``.  Its arguments: the
    accumulator, the tensor inputs, then the run-time scalars it reads, each by its name. ``contract``: the
    plan's epilogue.<i>.contract, or None (no such addition)."""

    def __init__(self, i, e, slot_names=(), contract=None, pre_map=None):
        self.i, self.e, self.contract = i, e, contract
        self.fn = f"epi_value_{i}"
        self.inputs = [(nm, g) for nm, g in e.extra_inputs.items() if g.role != "scalar_in"]
        self.scalars = [nm for nm, g in e.extra_inputs.items() if g.role == "scalar_in"]
        self.slot_names = list(slot_names)
        self.prepass = []
        if pre_map and e.root is not None:
            seen = set()
            for nd in _expr.nodes_of(e.root):
                if nd.op == "spread":
                    key = _expr.canonical(nd.args[0])
                    if key not in seen:
                        seen.add(key)
                        self.prepass.append((pre_map[key]["idx"], key))

    def module(self, w):
        names = {"acc": "acc_vec"}
        paired_inputs = []
        for nm, gv in self.inputs:
            if getattr(gv, "pair_mode", "") == "expand":
                names[f"{nm}_even"] = f"{nm}_even_vec"
                names[f"{nm}_odd"] = f"{nm}_odd_vec"
                paired_inputs.append(nm)
            else:
                names[nm] = f"{nm}_vec"
        for idx, key in self.prepass:
            names[f"%pre:{key}"] = f"pre_{idx}_vec"
        for slot, nm in enumerate(self.slot_names):
            names[f"%param{slot}"] = f"s_{nm}"
        w.tag(f"epilogue {self.i}", self.e.where)
        _body_begin(w, self.fn)
        w("@cute.jit")
        params = [v for k, v in names.items() if not k.startswith('%') or k.startswith('%pre:') or v[2:] in self.scalars]
        w(f"def {self.fn}({', '.join(params)}):")
        with w.block():
            root0 = self.e.root
            while root0.op in ("round", "cast"):
                root0 = root0.args[0]
            if root0.op == "pack_pairs":
                self._pack_pairs_body(w, names)
            elif any(nd.op in ("interleave", "even", "odd") and not (nd.op in ("even", "odd") and nd.args[0].kind == "paired")
                     for nd in _expr.nodes_of(self.e.root)):
                self._pair_loop(w, names)
            else:
                lines, res = _expr.emit_tensorssa_lines(self.e.root, names, contract=self.contract)   # each node once
                for ln in lines:
                    w(ln)
                w(f"return {res}")
        _body_end(w, self.fn)
        w("")

    def _pack_pairs_body(self, w, names):
        """R29b CODA: dimension-expanding ex.pack_pairs(u, v) -> interleaved 2N register tensor."""
        root, above = self.e.root, []
        while root.op in ("round", "cast"):
            above.append(root)
            root = root.args[0]
        memo = {}
        lines_u, u = _expr.emit_tensorssa_lines(root.args[0], names, memo=memo, prefix="u", contract=self.contract)
        lines_v, v = _expr.emit_tensorssa_lines(root.args[1], names, memo=memo, prefix="v", contract=self.contract)
        for ln in lines_u + lines_v:
            w(ln)
        w("r_u = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)")
        w("r_v = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)")
        w(f"r_u.store({u}.to(cutlass.Float32))")
        w(f"r_v.store({v}.to(cutlass.Float32))")
        w("p_out = cute.make_rmem_tensor(cute.make_layout(cute.size(acc_vec.shape) * 2), cutlass.Float32)")
        w("for _i in cutlass.range_constexpr(cute.size(acc_vec.shape)):")
        with w.block():
            w("p_out[2 * _i] = r_u[_i]")
            w("p_out[2 * _i + 1] = r_v[_i]")
        res = "p_out.load()"
        for nd in reversed(above):
            res = f"{res}.to(cutlass.{nd.attr})"
        w(f"return {res}")

    def _pair_loop(self, w, names):
        """L2 step 3a / R29b CODA: pair loop over columns (2j, 2j + 1).
        - ``ex.interleave(u, v)``: dimension-preserving (2 -> 2) output of shape ``acc_vec.shape``.
        - ``kind == "pair"`` (``BF16.compact_pairs(y)`` / ``MX8.compact_pairs(y)``): dimension-reducing
          (2 -> 1) compact output of shape ``(cute.size(acc_vec.shape) // 2,)``.
        """
        root, above = self.e.root, []
        while root.op in ("round", "cast"):
            above.append(root)
            root = root.args[0]
        is_compact = (root.op != "interleave" and root.kind == "pair")
        if root.op != "interleave" and not is_compact:
            raise EmitError("E-EXPR-PAIR", f"a value on the pair grid used under {root.op}: L2 step 3a stores "
                            "ex.interleave(u, v) as it is (a rounding of it aside)", self.e.where, "return {...: F16(ex.interleave(u, v))}")
        regs = {}
        for key, var in names.items():
            if key.startswith("%") and not key.startswith("%pre:"):
                continue
            r = f"p_{var}"
            w(f"{r} = cute.make_rmem_tensor({var}.shape, {var}.dtype)")
            w(f"{r}.store({var})")
            regs[key] = r
        if is_compact:
            w("p_out = cute.make_rmem_tensor(cute.make_layout(cute.size(acc_vec.shape) // 2), cutlass.Float32)")
            w("for i in cutlass.range_constexpr(cute.size(acc_vec.shape) // 2):")
            with w.block():
                pn = dict(names, **regs)
                memo = {}
                lines_u, u = _expr.emit_tensorssa_lines(root, pn, memo=memo, prefix="p", contract=self.contract,
                                                        pair="2 * i")
                for ln in lines_u:
                    w(ln)
                w(f"p_out[i] = {u}")
        else:
            w("p_out = cute.make_rmem_tensor(acc_vec.shape, cutlass.Float32)")
            w("for i in cutlass.range_constexpr(cute.size(acc_vec.shape) // 2):")
            with w.block():
                pn = dict(names, **regs)
                memo = {}                                  # one memo: a value both halves use is computed once per pair
                lines_u, u = _expr.emit_tensorssa_lines(root.args[0], pn, memo=memo, prefix="u", contract=self.contract,
                                                        pair="2 * i")
                lines_v, v = _expr.emit_tensorssa_lines(root.args[1], pn, memo=memo, prefix="v", contract=self.contract,
                                                        pair="2 * i")
                for ln in lines_u + lines_v:
                    w(ln)
                w(f"p_out[2 * i] = {u}")
                w(f"p_out[2 * i + 1] = {v}")
        res = "p_out.load()"
        for nd in reversed(above):
            res = f"{res}.to(cutlass.{nd.attr})"
        w(f"return {res}")


class TapL:
    def __init__(self, t, where=None):
        self.t = t
        if hasattr(t, "dest"):
            self.o = t.dest
            self.source = t.source
            self.where = where
        else:
            self.o = t.into.name if hasattr(t.into, "name") else str(t.into)
            self.source = getattr(t, "source", None)
            self.where = where if where is not None else t.where

    def module(self, w):
        w.tag(f"tap {self.o}", self.where)
        _body_begin(w, f"tap_{self.o}")
        w("@cute.jit")
        w(f"def tap_update_{self.o}(m, vec):")
        with w.block():
            w("hi = vec.reduce(cute.ReductionOp.MAX, cutlass.Float32(0.0), 0)")
            w("lo = vec.reduce(cute.ReductionOp.MIN, cutlass.Float32(0.0), 0)")
            w("return cute.arch.fmax(m, cute.arch.fmax(hi, -lo))")
        w("")
        w("@cute.jit")
        w(f"def tap_flush_{self.o}(m, t):")
        with w.block():
            w("w = cute.arch.warp_reduction_max(m)  # shuffles: float redux.sync is unsupported here")
            w("if cute.arch.lane_idx() == 0:")
            with w.block():
                w("cute.arch.atomic_fmax(t.iterator, w, sign_bit=False)")
        _body_end(w, f"tap_{self.o}")
        w("")


class SinkL:
    """Common interface of the epilogue sinks; the skeletons walk them in program order."""
    var = cls = body = ""

    def body_class(self, w):
        raise NotImplementedError

    def constants(self, w):
        pass

    def fields(self):
        return []

    def init_params(self):
        return []

    def ctor_args(self):
        return []

    def smem(self):
        """(allocation name, dtype expression, count expression, alignment) of each smem buffer."""
        return []

    def kernel_tensor_params(self):
        return []

    def kernel_layout_params(self):
        return []

    def kernel_constexpr_params(self):
        return []

    def kernel_args(self):
        return {}

    def prefetch(self):
        return []

    def host(self, w):
        pass

    def host_atoms(self, w):
        pass

    # a sink with its own TMA channels (the value node's input channels)
    def bars(self):
        return []

    def kernel_setup(self, w):
        pass

    def kernel_bind(self, w):
        pass

    def channel_bodies(self, w):
        pass

    def tile_call(self, frame):
        """Body call for one tile; ``frame`` names the thread and warp in the group (and state)."""
        raise NotImplementedError


class StoreL(SinkL):
    """Store of an epilogue value: C staging in smem, stmatrix, TMA store (the references' epilogue).
    The value comes from the value node (its inputs and taps are the value node's)."""

    def __init__(self, st, out_gv, epi, plan, vals, where=None):
        self.st, self.out_gv, self.epi, self.vals = st, out_gv, epi, vals
        self.o = st.dest
        self.out_dtype = out_gv.vtype.dtype
        self.mirror_of = out_gv.mirror_of
        self.where = where
        self.cls = f"Stage{self.o.upper()}"
        self.body = f"Stage{self.o.upper()}Body"
        self.var = f"stage_{self.o}"
        self.plan = plan
        self.atom = tuple(plan[f"sink.{self.o}.store_atom"])
        self.epi_stage = plan[f"sink.{self.o}.epi_stage"]
        self.epi_tile = tuple(plan[f"sink.{self.o}.epi_tile"])
        self.acc_f16 = plan.get("mma.acc_dtype", "f32") == "f16"

    def constants(self, w):
        w(f"{self.o.upper()}_EPI_STAGES = {self.epi_stage}")
        w(f"{self.o.upper()}_EPI_TILE = {self.epi_tile}")

    def _valf(self):
        return ["vals"] if self.vals.needs_binding(self.epi) else []

    def fields(self):
        return (["out", "tma_atom_c", "mC_mnl"] + self._valf()
                + ["tiled_mma", "epi_layout_staged", "c_dtype", "acc_dtype", "c_layout", "epi_tile", "sC",
                   "epi_buffer", "store_pipe"])

    def init_params(self):
        return (["out", "tma_atom_c", "mC_mnl"] + self._valf()
                + ["tiled_mma", "epi_layout_staged", "c_dtype", "acc_dtype", "c_layout", "epi_tile"])

    def ctor_args(self):
        """Kernel-scope expressions for init_params, in order."""
        o = self.o
        return (["out", f"tma_atom_{o}", f"m{o.upper()}_mnl"] + self._valf()
                + ["tiled_mma", f"{o}_epi_layout_staged", f"{o}_dtype", "acc_dtype", f"{o}_layout",
                   f"{o}_epi_tile"])

    def smem(self):
        return [(f"smem_{self.o}", "c_dtype", "cute.cosize(epi_layout_staged)", 1024)]

    def body_class(self, w):
        o = self.o
        w.tag(f"store {o}", self.where)
        _body_begin(w, self.body)
        w(f"class {self.body}:")
        with w.block():
            w(f'"""{o}: staging in shared memory and the epilogue that fills and drains it."""')
            w("")
            w("@cute.jit")
            w("def views(self, pc):")
            with w.block():
                w("self.sC = cute.make_tensor(")
                w("    cute.recast_ptr(pc, self.epi_layout_staged.inner), self.epi_layout_staged.outer)")
                w("self.store_pipe = pipeline.PipelineTmaStore.create(")
                w(f"    num_stages={o.upper()}_EPI_STAGES,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, EPI_THREADS),")
                w(")")
            w("")
            w("@cute.jit")
            w("def epilogue_body(self, tidx, warp_idx, tm, tn, tl, epi_buffer):")
            with w.block():
                w('"""One tile: ``tidx`` / ``warp_idx`` are the thread / warp in its math group; returns the')
                w('next staging buffer."""')
                self._epilogue_body(w)
        _body_end(w, self.body)
        w("")

    def _epilogue_body(self, w):
        O = self.o.upper()
        helper, nmat = self.atom
        w("gC_mnl = cute.local_tile(self.mC_mnl, (bM, bN), (None, None, None))")
        w("gC_slice = gC_mnl[(None, None, tm, tn, tl)]")
        w("sync = pipeline.NamedBarrier(barrier_id=2, num_threads=EPI_THREADS)")
        w("")
        if self.out_dtype.width == 32:
            # FP32 outputs, as reference epilogue (copy_utils.get_smem_store_atom, epilog_smem_copy_atom): the
            # fragment layout comes from the 16-bit StMatrix atom (its element type only names that layout), the store
            # is a 64-bit universal copy (two adjacent FP32 values of a thread), no StMatrix
            w("copy_atom_r2s = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.c_dtype, "
              "num_bits_per_copy=(1 if self.c_layout.is_m_major_c() else 2) * 32)")
            w("copy_atom_C = cute.make_copy_atom(")
            w(f"    cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), {nmat}), cutlass.Float16)")
        else:
            w(f"copy_atom_r2s = {helper}_utils.{helper}_get_smem_store_op(")
            w("    self.c_layout, elem_ty_d=self.c_dtype, elem_ty_acc=self.acc_dtype)")
            w("copy_atom_C = cute.make_copy_atom(")
            w(f"    cute.nvgpu.warp.StMatrix8x8x16bOp(self.c_layout.is_m_major_c(), {nmat}), self.c_dtype)")
        w("tiled_copy_C_atom = cute.make_tiled_copy_C_atom(copy_atom_C, self.tiled_mma)")
        w("tiled_copy_r2s = cute.make_tiled_copy_S(copy_atom_r2s, tiled_copy_C_atom)")
        w("thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)")
        w("tRS_sD = thr_copy_r2s.partition_D(self.sC)")
        src = self.vals.source(self.epi)
        direct_f16_acc = self.acc_f16 and src == "self.out.acc" and self.out_dtype == dt.f16
        upcast_f16_acc = self.acc_f16 and src == "self.out.acc" and self.out_dtype != dt.f16
        w(f"tRS_rAcc = tiled_copy_r2s.retile({src})" + ("  # the value node's registers" if src != "self.out.acc"
                                                        else ""))
        w("rD_shape = cute.shape(thr_copy_r2s.partition_S(self.sC))")
        w("tRS_rD = cute.make_rmem_tensor(cute.make_layout(rD_shape[:3]).shape, self.c_dtype)")
        w("")
        w("bSG_sD, bSG_gD = cute.nvgpu.cpasync.tma_partition(")
        w("    self.tma_atom_c, 0, cute.make_layout(1),")
        w("    cute.group_modes(self.sC, 0, 2), cute.zipped_divide(gC_slice, self.epi_tile))")
        w("epi_rest_m = bSG_gD.shape[1][0]")
        w("epi_rest_n = bSG_gD.shape[1][1]")
        w("mma_tile_m = bM // cute.size(tRS_rAcc, mode=[1])")
        w("mma_tile_n = bN // cute.size(tRS_rAcc, mode=[2])")
        w("mma_m_per_epi_m = self.epi_tile[0] // mma_tile_m")
        w("mma_n_per_epi_n = self.epi_tile[1] // mma_tile_n")
        w("")
        w("for epi_m in cutlass.range_constexpr(epi_rest_m):")
        with w.block():
            w("for epi_n in cutlass.range_constexpr(epi_rest_n):")
            with w.block():
                w("for mma_n_in_epi in cutlass.range_constexpr(mma_n_per_epi_n):")
                with w.block():
                    w("for mma_m_in_epi in cutlass.range_constexpr(mma_m_per_epi_m):")
                    with w.block():
                        w("mma_m = epi_m * mma_m_per_epi_m + mma_m_in_epi")
                        w("mma_n = epi_n * mma_n_per_epi_n + mma_n_in_epi")
                        w("rD_slice = tRS_rD[(None, mma_m_in_epi, mma_n_in_epi)]")
                        if direct_f16_acc:
                            w("rD_slice.store(tRS_rAcc[(None, mma_m, mma_n)].load())", node=f"value {self.epi.i}")
                        elif upcast_f16_acc:
                            w("acc_vec = tRS_rAcc[(None, mma_m, mma_n)].load().to(cutlass.Float32)", node=f"value {self.epi.i}")
                            w("for e in cutlass.range_constexpr(cute.size(rD_slice)):")
                            with w.block():
                                if self.out_dtype == dt.f32:
                                    w("rD_slice[e] = acc_vec[e]", node="store rounding (once)")
                                else:
                                    w("rD_slice[e] = acc_vec[e].to(self.c_dtype)", node="store rounding (once)")
                        else:
                            w("acc_vec = tRS_rAcc[(None, mma_m, mma_n)].load()", node=f"value {self.epi.i}")
                            w("for e in cutlass.range_constexpr(cute.size(rD_slice)):")
                            with w.block():
                                w("rD_slice[e] = acc_vec[e].to(self.c_dtype)", node="store rounding (once)")
                w("cute.copy(tiled_copy_r2s, tRS_rD, tRS_sD[(None, None, None, epi_buffer)])")
                w("cute.arch.fence_view_async_shared()")
                w("sync.arrive_and_wait()")
                w("if warp_idx == 0:")
                with w.block():
                    w("cute.copy(self.tma_atom_c, bSG_sD[(None, epi_buffer)],")
                    w("          bSG_gD[(None, (epi_m, epi_n))])")
                    w("self.store_pipe.producer_commit()")
                    w("self.store_pipe.producer_acquire()")
                w("sync.arrive_and_wait()")
                w(f"epi_buffer = (epi_buffer + 1) % {O}_EPI_STAGES")
        w("if warp_idx == 0:")
        with w.block():
            w("self.store_pipe.producer_tail()")
        w("sync.arrive_and_wait()")
        w("return epi_buffer")

    def kernel_tensor_params(self):
        o = self.o
        return [(f"tma_atom_{o}", "cute.CopyAtom"), (f"m{o.upper()}_mnl", "cute.Tensor")]

    def kernel_layout_params(self):
        return [(f"{self.o}_epi_layout_staged", "cute.ComposedLayout")]

    def kernel_constexpr_params(self):
        return [f"{self.o}_dtype", f"{self.o}_layout", f"{self.o}_epi_tile"]

    def kernel_args(self):
        o = self.o
        return {f"tma_atom_{o}": f"tma_atom_{o}", f"m{o.upper()}_mnl": f"tma_tensor_{o}",
                f"{o}_epi_layout_staged": f"{o}_epi_layout_staged",
                f"{o}_dtype": f"{o}_dtype", f"{o}_layout": f"{o}_layout", f"{o}_epi_tile": f"{o.upper()}_EPI_TILE"}

    def prefetch(self):
        return [f"tma_atom_{self.o}"]

    def acc_shape_tensor(self):
        return f"m{self.o.upper()}_mnl"

    def host(self, w):
        o, O = self.o, self.o.upper()
        src = self.mirror_of
        if src is not None:         # the symmetric schedule's mirror: the output's transposed view, same memory
            w(f"{o} = cute.make_tensor({src}.iterator, cute.make_layout({src}.layout.shape, "
              f"stride=({src}.layout.stride[1], {src}.layout.stride[0], {src}.layout.stride[2])))"
              "  # D.mT: the mirrored tile is written here")
        w(f"{o}_dtype = {o}.element_type")
        w(f"{o}_layout = utils.LayoutEnum.from_tensor({o})")
        w(f"{o}_epi_layout_staged = sm90_utils.make_smem_layout_epi({o}_dtype, {o}_layout, "
          f"{O}_EPI_TILE, {O}_EPI_STAGES)")

    def host_atoms(self, w):
        o, O = self.o, self.o.upper()
        w(f"tma_atom_{o}, tma_tensor_{o} = cute.nvgpu.cpasync.make_tiled_tma_atom(")
        w(f"    cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp(), {o},")
        w(f"    cute.select({o}_epi_layout_staged, mode=[0, 1]), {O}_EPI_TILE)")

    def tile_call(self, frame):
        st = frame["state"]
        call = f"{st} = {self.var}.epilogue_body({frame['tidx']}, {frame['warp']}, tm, tn, tl, {st})"
        if self.mirror_of is not None:     # not on the diagonal: the tile is its own mirror
            return "if tm != tn:\n    " + call
        return call


