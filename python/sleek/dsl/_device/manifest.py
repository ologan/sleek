# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The manifest written beside each exported object: what a host needs to call it safely.

The format is specified in docs/MANIFEST.md (``MANIFEST_SCHEMA``); tests/test_manifest.py checks a
manifest against that specification.  ``describe()`` is pure (no ``cutlass``): it reads the program, the
plan and the compile's metadata; ``write()`` adds the PTX fingerprint, the lint and the baseline status.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os

MANIFEST_SCHEMA = 8      # single canonical manifest schema

_C_TYPE = {"bfloat16": "bf16", "float16": "f16", "float32": "f32", "float8_e4m3fn": "e4m3", "int32": "i32", "uint32": "u32",
           "uint8": "u8", "int64": "i64", "float4_e2m1fn": "e2m1", "float8_e8m0fnu": "ue8m0"}


def _dtype_name(d):
    return getattr(d, "name", str(d))


@dataclass(frozen=True)
class HostArg:
    """Host argument descriptor derived purely from ``ProgramGraph``."""

    name: str
    dtype: object
    dims: tuple[str, ...]
    major: str
    role: str
    kind: str = "data"
    vec: int = 0
    along: str = ""
    sf_layout: str = "cutlass_128x4"
    batch: str = ""
    of: HostArg | None = None
    pair_mode: str = ""


@dataclass(frozen=True)
class ProgramABI:
    """Host ABI, family classification and dimension metadata derived purely from ``ProgramGraph``."""

    is_gemm: bool
    family: str | None
    dim_names: dict[str, str]
    size_hints: dict[str, int]
    slot_map: tuple[tuple[str, str], ...]
    args: tuple[HostArg, ...]
    batch: bool
    channel_name: str | None = None


def program_abi(prog) -> ProgramABI:
    """Compute host ABI metadata directly from ``ProgramGraph`` without lowering to ``ir.Program``."""
    from .._core.base import EmitError, dt
    from .._core.graph.lower import ModelOpBinding, PrefillAttnMatch
    from .._core.graph.nodes import AttentionOp, ModelMacroOp, ProductOp
    from .._core.graph.program import ProgramGraph
    from .._core.lfam import registry as _fam_reg
    from .._core.selection import select_kernel

    g = prog if isinstance(prog, ProgramGraph) else prog.graph

    # 1. Primary typed opaque AttentionOp / ModelMacroOp graphs
    if len(g.ops) == 1 and isinstance(g.ops[0], (AttentionOp, ModelMacroOp)):
        op = g.ops[0]
        fam = "attention" if isinstance(op, AttentionOp) else "model_ops"
        dim_typ = g.dim_typ_map()
        dim_names: dict[str, str] = {}
        size_hints: dict[str, int] = {}

        def _add_dim(nm: str, typ: int | None = None):
            eff = typ if typ is not None else dim_typ.get(nm)
            dim_names.setdefault(nm, nm)
            if eff is not None:
                size_hints[nm] = eff

        args: list[HostArg] = []

        def _add_td(td):
            if td.kind == "scalar":
                args.append(HostArg(td.name, td.dtype, (), "", "scalar_in", "data"))
                return
            for dm in td.dims:
                _add_dim(dm)
            role = "input" if td.role == "input" else "output"
            args.append(HostArg(td.name, td.dtype, tuple(td.dims), td.contiguous or td.dims[-1], role, "data"))

        _add_dim("R")
        _add_dim("C")
        decls_by_name = {td.name: td for td in g.decls}
        if isinstance(op, AttentionOp) and op.is_lowp:
            abi_order = [
                "q", "k", "v", "out", "lse", "do", "delta", "dq", "dk", "dv",
                "cos", "sin", "mx_qr", "mx_sfr", "mx_qc", "mx_sfc", "o_qc", "o_sc",
                "dv_gain", "qk_rstd", "bounds",
                "batch_size", "t_len", "h_q", "scale", "grad_factor", "window",
            ]
            seen = set()
            for nm in abi_order:
                if nm in decls_by_name:
                    _add_td(decls_by_name[nm])
                    seen.add(nm)
            for td in g.decls:
                if td.name not in seen:
                    _add_td(td)
        else:
            for td in g.decls:
                if td.role == "input" and td.kind != "scalar":
                    _add_td(td)
            for td in g.decls:
                if td.role == "output":
                    _add_td(td)
            for td in g.decls:
                if td.kind == "scalar":
                    _add_td(td)
        return ProgramABI(
            is_gemm=False,
            family=fam,
            dim_names=dim_names,
            size_hints=size_hints,
            slot_map=(),
            args=tuple(args),
            batch=bool(g.batch),
        )

    # 2. Data-flow prefill attention / data-flow model_ops matched by selection
    is_pre_mapped = any(
        isinstance(op, ProductOp)
        and not op.gqa
        and any(x in g.values and g.values[x].role == "value" for x in (op.a, op.b))
        for op in g.ops
    )
    binding = None
    if is_pre_mapped or (not g.has_product and any(isinstance(op, ProductOp) for op in g.ops)):
        sel_rule = select_kernel(g, g.target)
        if isinstance(sel_rule.binding, (PrefillAttnMatch, ModelOpBinding)):
            binding = sel_rule.binding
    elif g.has_product or g.family in ("map", "row"):
        try:
            sel_rule = select_kernel(g, g.target)
        except EmitError:
            sel_rule = None
        if sel_rule is not None and isinstance(sel_rule.binding, ModelOpBinding):
            binding = sel_rule.binding

    if isinstance(binding, PrefillAttnMatch):
        sm = dict(binding.slot_map)

        def _sp(canon: str) -> str:
            return sm.get(canon, canon)

        dim_names = {"R": "R", "C": "C"}
        args = []

        def _add_pt(nm: str, dtype, dims_t: tuple[str, ...], role: str):
            for dm in dims_t:
                dim_names.setdefault(dm, dm)
            args.append(HostArg(nm, dtype, dims_t, dims_t[-1], role, "data"))

        def _add_ps(nm: str, dtype):
            args.append(HostArg(nm, dtype, (), "", "scalar_in", "data"))

        q_decl = next((d for d in g.decls if d.name == _sp("q")), None)
        qkv_dt = q_decl.dtype if q_decl is not None else dt.bf16
        if binding.batched:
            _add_pt(_sp("q"), qkv_dt, ("BHT", "D"), "input")
            _add_pt(_sp("k"), qkv_dt, ("BHKV", "D"), "input")
            _add_pt(_sp("v"), qkv_dt, ("BHKV", "D"), "input")
            _add_pt(_sp("o"), qkv_dt, ("BHT", "D"), "output")
        else:
            _add_pt(_sp("q"), qkv_dt, ("R", "HQD"), "input")
            _add_pt(_sp("k"), qkv_dt, ("TKV", "HKVD"), "input")
            _add_pt(_sp("v"), qkv_dt, ("TKV", "HKVD"), "input")
            _add_pt(_sp("o"), qkv_dt, ("R", "HQD"), "output")
        if binding.is_tc:
            if binding.batched:
                _add_pt(_sp("lse"), dt.f32, ("BH", "T"), "output")
            else:
                _add_pt(_sp("lse"), dt.f32, ("R", "HQ"), "output")
            if binding.has_block_mask:
                _add_pt("kv_num_blocks", dt.i32, ("BMQ",), "input")
                _add_pt("kv_indices", dt.i32, ("BMQ", "MKV"), "input")
            if binding.has_doc_mask:
                _add_pt("doc_id", dt.i32, ("BDOC", "TDOC"), "input")
            if binding.has_key_mask:
                _add_pt("key_mask", dt.u8, ("BKM", "TKM"), "input")
            if binding.has_head_bias:
                _add_pt("head_bias", dt.f32, ("HQ",), "input")
            if binding.has_score_bias:
                _add_pt("score_bias", dt.f32, ("SB_LEN",), "input")
            for sn, sdt in (
                ("t_len", dt.i32), ("tkv", dt.i32), ("h_q", dt.i32), ("h_kv", dt.i32),
                (_sp("q_offset"), dt.i32), (_sp("window"), dt.i32), (_sp("scale"), dt.f32),
            ):
                _add_ps(sn, sdt)
            if binding.batched:
                _add_ps("batch_size", dt.i32)
            if binding.has_block_mask:
                _add_ps("bm_b_stride", dt.i32)
                _add_ps("bm_h_stride", dt.i32)
                _add_ps("n_q_blocks", dt.i32)
            if binding.has_score_bias:
                _add_ps("sb_b_div", dt.i32)
                _add_ps("sb_b_stride", dt.i32)
                _add_ps("sb_h_stride", dt.i32)
                _add_ps("sb_q_stride", dt.i32)
        else:
            for sn, sdt in (
                ("t_len", dt.i32), ("tkv", dt.i32), ("h_q", dt.i32), ("h_kv", dt.i32),
                ("head_dim", dt.i32), (_sp("q_offset"), dt.i32), (_sp("scale"), dt.f32),
            ):
                _add_ps(sn, sdt)
        return ProgramABI(
            is_gemm=False,
            family="attention",
            dim_names=dim_names,
            size_hints={},
            slot_map=binding.slot_map,
            args=tuple(args),
            batch=bool(g.batch),
        )

    if isinstance(binding, ModelOpBinding):
        sm = dict(binding.slot_map)

        def _sm(canon: str) -> str:
            return sm.get(canon, canon)

        dim_typ = g.dim_typ_map()
        dim_names = {}
        size_hints = {}

        def _add_mdim(nm: str, typ: int | None = None):
            eff = typ if typ is not None else dim_typ.get(nm)
            dim_names.setdefault(nm, nm)
            if eff is not None:
                size_hints[nm] = eff

        args = []

        def _add_mt(nm: str, dtype, dims_t: tuple[str, ...], role: str):
            for dm in dims_t:
                _add_mdim(dm)
            args.append(HostArg(nm, dtype, dims_t, dims_t[-1], role, "data"))

        def _add_ms(nm: str, dtype):
            args.append(HostArg(nm, dtype, (), "", "scalar_in", "data"))

        _add_mdim("R")
        _add_mdim("C")
        op_name = binding.op_name
        if op_name == "embed_gather":
            _add_mt(_sm("tokens"), dt.i32, ("R",), "input")
            _add_mt(_sm("table"), dt.bf16, ("V", "C"), "input")
            _add_mt(_sm("out"), dt.bf16, ("R", "C"), "output")
            _add_ms("t_len", dt.i32)
            _add_ms("cols", dt.i32)
        elif op_name == "rms_norm":
            _add_mt(_sm("x"), dt.bf16, ("R", "C"), "input")
            _add_mt(_sm("weight"), dt.bf16, ("C",), "input")
            _add_mt(_sm("out"), dt.bf16, ("R", "C"), "output")
            _add_ms("t_len", dt.i32)
            _add_ms("cols", dt.i32)
            _add_ms(_sm("eps"), dt.f32)
        elif op_name == "swiglu":
            _add_mt(_sm("gate"), dt.bf16, ("R", "C"), "input")
            _add_mt(_sm("up"), dt.bf16, ("R", "C"), "input")
            _add_mt(_sm("out"), dt.bf16, ("R", "C"), "output")
            _add_ms("t_len", dt.i32)
            _add_ms("cols", dt.i32)
        elif op_name == "residual_add":
            _add_mt(_sm("a"), dt.bf16, ("R", "C"), "input")
            _add_mt(_sm("b"), dt.bf16, ("R", "C"), "input")
            _add_mt(_sm("out"), dt.bf16, ("R", "C"), "output")
            _add_ms("t_len", dt.i32)
            _add_ms("cols", dt.i32)
        elif op_name == "bf16_gemv":
            _add_mt(_sm("x"), dt.bf16, ("R1", "K"), "input")
            _add_mt(_sm("w"), dt.bf16, ("N", "K"), "input")
            _add_mt(_sm("y"), dt.bf16, ("R1", "N"), "output")
            _add_ms("n_dim", dt.i32)
            _add_ms("k_dim", dt.i32)
        elif op_name == "rms_gemv":
            _add_mt(_sm("x"), dt.bf16, ("R1", "K"), "input")
            _add_mt(_sm("rms_w"), dt.bf16, ("K",), "input")
            _add_mt(_sm("w"), dt.bf16, ("N", "K"), "input")
            _add_mt(_sm("y"), dt.bf16, ("R1", "N"), "output")
            _add_ms("n_dim", dt.i32)
            _add_ms("k_dim", dt.i32)
            _add_ms(_sm("eps"), dt.f32)
        elif op_name == "rms_swiglu_gemv":
            _add_mt(_sm("x"), dt.bf16, ("R1", "K"), "input")
            _add_mt(_sm("rms_w"), dt.bf16, ("K",), "input")
            _add_mt(_sm("w_gu"), dt.bf16, ("N2", "K"), "input")
            _add_mt(_sm("y"), dt.bf16, ("R1", "N"), "output")
            _add_ms("inter_dim", dt.i32)
            _add_ms("k_dim", dt.i32)
            _add_ms(_sm("eps"), dt.f32)
        elif op_name == "gemv_residual":
            _add_mt(_sm("x"), dt.bf16, ("R1", "K"), "input")
            _add_mt(_sm("w"), dt.bf16, ("N", "K"), "input")
            _add_mt(_sm("residual"), dt.bf16, ("R1", "N"), "input")
            _add_mt(_sm("y"), dt.bf16, ("R1", "N"), "output")
            _add_ms("n_dim", dt.i32)
            _add_ms("k_dim", dt.i32)
        else:
            raise EmitError("E-FAMILY", f"unsupported data-flow model_op {op_name!r}", g.where, "a supported model_ops primitive")
        return ProgramABI(
            is_gemm=False,
            family="model_ops",
            dim_names=dim_names,
            size_hints=size_hints,
            slot_map=binding.slot_map,
            args=tuple(args),
            batch=bool(g.batch),
        )

    # 3 & 4. Standard GEMM or general free/family graph
    dnames_raw = dict(g.dim_names)
    dim_names = {k: dnames_raw[k] for k, _ in g.dims}
    size_hints = dict(g.size_hints)
    raw: dict[str, HostArg] = {}
    for vid, gv in g.values.items():
        if gv.role == "value":
            continue
        raw[vid] = HostArg(
            name=gv.vid,
            dtype=gv.vtype.dtype,
            dims=tuple(gv.vtype.shape),
            major="" if gv.vtype.major is None else gv.vtype.major,
            role=gv.role,
            kind=gv.kind,
            vec=gv.vtype.vec,
            along=gv.along,
            sf_layout=gv.sf_layout,
            batch=gv.batch,
            pair_mode=gv.pair_mode,
        )
    by_name: dict[str, HostArg] = {}
    for vid, ha in raw.items():
        gv = g.values[vid]
        if gv.of is not None:
            by_name[vid] = HostArg(
                name=ha.name,
                dtype=ha.dtype,
                dims=ha.dims,
                major=ha.major,
                role=ha.role,
                kind=ha.kind,
                vec=ha.vec,
                along=ha.along,
                sf_layout=ha.sf_layout,
                batch=ha.batch,
                of=raw[gv.of],
            )
        else:
            by_name[vid] = ha
    args = [by_name[nm] for nm in g.ir_input_order]
    from .._core.selection import match_gemv_dataflow
    if g.has_product and match_gemv_dataflow(g) is not None:
        return ProgramABI(
            is_gemm=False,
            family="gemv",
            dim_names=dim_names,
            size_hints=size_hints,
            slot_map=(),
            args=tuple(args),
            batch=False,
        )
    if g.has_product:
        ch_name = next((op.channel_name for op in g.ops if isinstance(op, ProductOp)), None)
        return ProgramABI(
            is_gemm=True,
            family="gemm",
            dim_names=dim_names,
            size_hints=size_hints,
            slot_map=(),
            args=tuple(args),
            batch=bool(g.batch),
            channel_name=ch_name,
        )
    spec = _fam_reg.get(g.family) if g.family is not None else None
    if spec is not None and spec.state_workspace:
        wk = f"{g.family}.watchdog"
        if g.pins.get(wk) and "state_err" not in by_name:
            dim_names["E"] = "E"
            err_arg = HostArg("state_err", dt.i32, ("E",), "E", "output", "data")
            ins_at = len(args)
            while ins_at > 0 and args[ins_at - 1].role == "scalar_in":
                ins_at -= 1
            args.insert(ins_at, err_arg)
    return ProgramABI(
        is_gemm=False,
        family=g.family,
        dim_names=dim_names,
        size_hints=size_hints,
        slot_map=(),
        args=tuple(args),
        batch=bool(g.batch),
    )


def _argument(i, g, dims_of, free=False, batch=None):
    """One host argument descriptor as the manifest states it."""
    a = {"index": i, "name": g.name, "role": {"input": "input", "output": "output", "scalar_in": "input",
                                             "scalar_out": "output"}[g.role]}
    if g.role == "scalar_in" and g.kind == "dscalar":         # W1/W2: one float32 or int32 in device memory, read by the kernel
        dn = _dtype_name(g.dtype)
        a.update(kind="device_scalar", dtype=dn, storage=f"one {dn} in device memory, 4-byte aligned; the kernel "
                 "reads it when it runs (so a captured graph sees the value written before each replay)")
        return a
    if g.role == "scalar_in":                                # a run-time scalar
        dn = _dtype_name(g.dtype)
        st = {"float32": "a float32 passed by value (a C float)",
              "int32": "an int32 passed by value (a C int32_t)",
              "uint32": "a uint32 passed by value (a C uint32_t)",
              "int64": "an int64 passed by value (a C int64_t)"}[dn]
        a.update(kind="number", dtype=dn, storage=st)
        return a
    if g.role == "scalar_out":
        a.update(kind="scalar", dtype=_dtype_name(g.dtype), storage="one float32 in device memory; the "
                 "kernel only raises it (atomic max): the caller zeroes it before the launch")
        return a
    names = [dims_of(d) for d in g.dims]
    if g.kind == "scale":
        rows = names[0] if g.along == g.dims[1] else names[1]          # the dim the blocks do not run along
        blocked = names[1] if g.along == g.dims[1] else names[0]
        if getattr(g, "sf_layout", "cutlass_128x4") == "flat_2d":
            a.update(kind="scales", dtype=_dtype_name(g.dtype), scales=g.of.name, vec=g.vec, along=dims_of(g.along),
                     layout="flat_2d",
                     bytes=f"{rows} * ({blocked} // {g.vec})",
                     storage="a contiguous byte buffer of [rows, blocks] flat row-major scales; "
                             "C struct {data, dynamic_shapes[1]}")
        else:
            a.update(kind="scales", dtype=_dtype_name(g.dtype), scales=g.of.name, vec=g.vec, along=dims_of(g.along),
                     layout="cutlass_128x4_blocked",
                     bytes=f"ceil({rows} / 128) * ceil({blocked} / {4 * g.vec}) * 512",
                     storage="a flat byte buffer in the 128 x 4 blocked layout (docs/FORMATS.md); "
                             "C struct {data, dynamic_shapes[1]}")
        if getattr(g.of, "pair_mode", ""):
            a["pair_mode"] = g.of.pair_mode
        if batch and getattr(g, "batch", ""):                   # L images back to back
            a.update(batch=batch, bytes=f"{batch} * " + a["bytes"],
                     storage="a flat byte buffer: the batch's images of the 128 x 4 blocked layout back to back "
                             "(docs/FORMATS.md); C struct {data, dynamic_shapes[1]}")
        return a
    if g.kind == "blocks":                                     # L2: one FP32 per row and block of g.vec columns
        a.update(kind="blocks", dtype="float32", dims=names, block=g.vec, contiguous=dims_of(g.major), element_bits=32,
                 shape=f"({names[0]}, {names[1]} / {g.vec})",
                 storage=f"float32 ({names[0]}, {names[1]} / {g.vec}), contiguous along the blocks; C struct {{data, "
                         f"dynamic_shapes[3] = ({names[0]}, {names[1]} / {g.vec}, 1), dynamic_strides[2]}}")
        return a
    if g.kind == "col_blocks":                                 # R29b CODA: one FP32 per row-block of g.vec rows and column
        tail = (
            f"dynamic_shapes[2] = ({names[0]} / {g.vec}, {names[1]}), dynamic_strides[1]"
            if free else f"dynamic_shapes[3] = ({names[0]} / {g.vec}, {names[1]}, 1), dynamic_strides[2]"
        )
        a.update(kind="col_blocks", dtype="float32", dims=names, block=g.vec, contiguous=dims_of(g.major), element_bits=32,
                 shape=f"({names[0]} / {g.vec}, {names[1]})",
                 storage=f"float32 ({names[0]} / {g.vec}, {names[1]}), contiguous along {names[1]}; C struct {{data, {tail}}}")
        return a
    width = g.dtype.width
    a.update(kind="data", dtype=_dtype_name(g.dtype), dims=names, contiguous=dims_of(g.major),
             element_bits=width,
             storage=("packed: two E2M1 codes per byte, element 2j in bits 3:0 and 2j + 1 in bits 7:4 of byte j "
                      "along the contiguous dim; the package allocates one byte per element and the kernel uses "
                      "the first half" if width == 4 else f"{width // 8} byte(s) per element")
             + (f"; C struct {{data, dynamic_shapes[2] = ({names[0]}, 1), dynamic_strides[1]}}: a vector (L2), 1-D on the host"
                if not free and len(names) == 1 else
                f"; C struct {{data, dynamic_shapes[3] = ({names[0]}, {names[1]}, 1), dynamic_strides[2]}}"
                if not free else
                f"; C struct {{data, dynamic_shapes[3] = ({names[0]}, {names[1]}, {names[2]}), dynamic_strides[2]}}"
                if len(names) == 3 else
                f"; C struct {{data, dynamic_shapes[2] = ({names[0]}, {names[1]}), dynamic_strides[1]}}"
                if len(names) == 2 else f"; C struct {{data, dynamic_shapes[1] = ({names[0]},)}}, stride 1"))
    if batch and getattr(g, "batch", "") and free:             # batched rows: the host tensor is (L, rows[, cols]) as it is
        a.update(batch=batch, storage=f"{width // 8} byte(s) per element; the host tensor is ({batch}, {', '.join(names)}), the batch the "
                 f"slowest dim; C struct {{data, dynamic_shapes[{1 + len(names)}], dynamic_strides[{len(names) if len(names) == 1 else 2}]}}")
        if len(names) == 1:
            a["contiguous"] = batch                              # (L, rows): the batch entries of one row are adjacent
    elif batch and getattr(g, "batch", ""):                    # the host tensor is (L, rows, cols)
        a.update(batch=batch, storage=a["storage"].replace(", 1)", f", {batch})")
                 + f"; the host tensor is ({batch}, {names[0]}, {names[1]}), the batch the slowest dim")
    if getattr(g, "pair_mode", ""):
        a["pair_mode"] = g.pair_mode
    return a


def describe(prog, meta):
    """The manifest's program-level part: from the core program, its plan and the compile's metadata
    (``compile.compile_module``'s meta.json)."""
    from .._core.graph.program import ProgramGraph
    from .._core.plan.core import make_plan
    g = prog if isinstance(prog, ProgramGraph) else prog.graph
    plan = make_plan(prog)
    abi = program_abi(g)
    gemm = {v: k for k, v in abi.dim_names.items()}

    def dims_of(d):                                     # internal dims are GEMM dims; name them as the program
        return abi.dim_names.get(d, d)
    free = not abi.is_gemm           # non-GEMM (map/row/reduce/model_ops/attention)
    sb = 0
    if free:
        from .._core.emit.families import row_stride_bytes
        sb = row_stride_bytes(plan)
    sym = bool(g.symmetric or plan.get("tile_domain") == "symmetric")
    bname = dims_of("L") if abi.batch else None
    args = [_argument(i, arg, dims_of, free, bname) for i, arg in enumerate(abi.args)]
    for a, arg in zip(args, abi.args):    # the row-stride alignment the compile declared (vector copies)
        small_row = free and len(arg.dims) == 2 and arg.dims[-1].startswith(("Q", "K"))
        if sb and a["kind"] == "data" and len(a["dims"]) == 2 and not small_row:     # (packed row tables are element-addressed)
            a["stride_bytes"] = sb
        if plan.get("family") == "histogram" and arg.role == "input" and a["kind"] == "data":
            a["align"] = arg.dtype.width // 8
        elif plan.get("family") == "reduction" and arg.role == "output" and a["kind"] == "data" and len(a["dims"]) == 1:
            a["align"] = arg.dtype.width // 8
        elif small_row and a["kind"] == "data":
            a["align"] = 4
        elif plan.get("family") == "segmented_radix_sort" and arg.name in ("seg_beg", "seg_end"):
            a["align"] = 4
        elif plan.get("family") == "map" and (plan.get("elems_per_thread") == 1 or plan.get("map.tail")) and a["kind"] == "data":
            a["align"] = arg.dtype.width // 8
        elif plan.get("family") == "rope" and a["kind"] == "data":
            a["align"] = 4
        elif plan.get("family") in ("batched_transpose", "health_scan", "health_merge", "muon_arena", "anvil_bank", "dion_bank", "attention", "model_ops", "gemv") and a["kind"] == "data":
            a["align"] = arg.dtype.width // 8
        elif plan.get("family") == "windowed_pointer" and a["kind"] == "data":
            a["align"] = 16 if arg.name in ("qk", "dnorm", "part", "sink") else arg.dtype.width // 8
        elif plan.get("colred.partial") == "cols" and plan.get("reduce.vec") == 1 and a["kind"] == "data":
            a["align"] = arg.dtype.width // 8
        elif plan.get("family") == "row" and a["kind"] == "data" and (
            arg.dims == ("R",) or (plan.get("row.threads") and plan.get("row.cols") is None)
        ):
            a["align"] = arg.dtype.width // 8
    launch = []
    if (not free or plan.get("family") in ("grouped_gemm", "histogram")) and meta.get("mac") == "launch":
        ts = plan.get("tile_schedule")
        mac_entry: dict[str, object] = {
            "name": "max_active_clusters",
            "type": "int32",
            "value": "the device's SM count (the persistent grid is min(tiles, this))"
            if ts == "static" else
            "the device's SM count; unused: under tile_schedule clc the grid is every tile"
            if ts == "clc" else
            "the device's SM count; unused: under tile_schedule direct the grid is 1 CTA/tile (coop) or 2 tiles/CTA (pingpong)"
            if ts is not None else
            "the device's SM count (persistent grid cap; never compiled in)",
        }
        cshape = plan.get("tcgen05.cluster_shape_mn")
        if cshape is not None and len(cshape) == 2 and (int(cshape[0]) * int(cshape[1]) > 1):
            mac_entry["cluster_shape"] = [int(cshape[0]), int(cshape[1])]
        elif int(plan.get("grouped_gemm.cta_group", 1)) == 2:
            mac_entry["cluster_shape"] = [2, 1]
        launch.append(mac_entry)
    if meta.get("raster") == "launch":
        launch.append({"name": "raster_m", "type": "int32", "value": "1 sweeps M fastest, 0 N fastest"})
    launch.append({"name": "stream", "type": "cudaStream_t", "value": "the stream to launch on"})
    pairs = [{"output": o_nm, "input": i_nm,
              "why": "the output is stored over the input's tile (C = A . B + C): one tensor passed twice, overlapping no other "
                     "argument"} for o_nm, i_nm in g.inplace]
    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "program": prog.name,
        "family": plan.get("family", "gemm"),
        "program_hash": plan["program.core"],
        "plan_hash": plan.hash(),
        "numeric_hash": plan.numeric_hash(),
        "target": plan["target"],
        "card": plan["card"],
        "dsl": _dsl_version(),
        "object": {"file": meta["obj"], "header": meta["header"], "symbol_prefix": meta["prefix"],
                   "wrapper": f"cute_dsl_{meta['prefix']}_wrapper",
                   "load": f"{meta['prefix']}_Kernel_Module_Load"},
        "arguments": args,
        **({"in_place": pairs} if pairs else {}),
        **({"contracts": list(plan["contracts"])} if plan.get("contracts") else {}),
        "launch_arguments": launch,
        "extents": [{"dim": r[1], "gemm_dim": r[0], "multiple": r[2], "why": r[3],
                     **({"equal": r[4]} if len(r) > 4 and r[4] is not None else {}),
                     **(r[5] if len(r) > 5 else {}),
                     **({"same_as": dims_of("M")} if sym and r[0] == "N" else {})}
                    for r in plan["extents"]],
        "dims": {d: gemm.get(d, d) for d in gemm},
        "shared_memory_bytes": sum(plan.get("smem_bytes", ())),
        "threads": plan["threads"],
        "graph_safe": "designed for capture in a CUDA graph: no allocation, no host read, no host "
                      "synchronisation inside the launch (the launch arguments above are all it reads); "
                      "not yet tested inside a captured graph (docs/LIMITS.md 2.8)",
    }


def _dsl_version():
    try:
        from importlib.metadata import version
        return {"distribution": "nvidia-cutlass-dsl", "version": version("nvidia-cutlass-dsl")}
    except Exception:  # noqa: BLE001 -- the manifest records what it can
        return {"distribution": "nvidia-cutlass-dsl", "version": "unknown"}


def baseline_status(name, fp, target="sm_120a"):
    """How this build's PTX compares with the checked-in C5 record, and the check that verified it."""
    from .._core.paths import BASELINES
    if fp is None:
        return {"status": "not built"}
    for path in (os.path.join(BASELINES, target, name + ".json"), os.path.join(BASELINES, name + ".json")):
        if os.path.exists(path):
            b = json.load(open(path))
            same = (b["bag"], b["norm"]) == (fp["bag"], fp["norm"])
            return {"status": "equal" if same else "different", "check": b["verified"]["check"],
                    "verified": b["verified"]["date"]}
    return {"status": "no baseline"}


def write(prog, meta, fp, out):
    m = describe(prog, meta)
    m["ptx"] = None if fp is None else {"bag": fp["bag"], "norm": fp["norm"]}
    m["lint"] = None if fp is None else {"kernel": fp["lint"], "unfenced_control": fp["control_lint"],
                                         "releases": fp["releases"], "fenced": fp["fenced"],
                                         "async_free": fp.get("async_free"),
                                         "pdl_wait_count": int(fp.get("pdl_wait_count", 0) or 0),
                                         "pdl_launch_count": int(fp.get("pdl_launch_count", 0) or 0),
                                         "pdl_lint": str(fp.get("pdl_lint", "inactive") or "inactive")}
    m["baseline"] = baseline_status(prog.name, fp, target=m.get("target") or "sm_120a")
    json.dump(m, open(os.path.join(out, prog.name + ".manifest.json"), "w"), indent=1)
    return m
