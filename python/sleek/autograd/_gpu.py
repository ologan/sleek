# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-allocation GPU lowering for ``sleek.autograd.AutogradStep`` via Sleek ``@kernel`` + ``StepGraphRunner``."""
import math
from typing import Any

from .._compile import compile as _sleek_compile
from ..dsl._core.graph.slabs import Block, StepGraph
from ..graph.runner import StepGraphRunner
from ._gpu_kernels import (
    _dsl_type,
    _KernelCache,
    _make_accum_add_kernel,
    _make_accum_scale_kernel,
    _make_bf16_gemm,
    _make_broadcast_scalar,
    _make_cast_2d,
    _make_colsum_2d,
    _make_div_bwd_db,
    _make_embed_bwd,
    _make_embed_fwd,
    _make_layernorm_bwd_row,
    _make_layernorm_fwd,
    _make_map_binary,
    _make_mse_bwd,
    _make_rmsnorm_dx,
    _make_rmsnorm_fwd,
    _make_rope_kernel,
    _make_softmax_bwd,
    _make_softmax_fwd,
    _make_sum_row_1d,
    _make_swiglu_bwd,
    _make_swiglu_fwd,
    _make_unary_bwd,
    _make_unary_fwd,
    _make_xent_bwd,
    _make_xent_fwd,
    _sleek_dt,
    _to_2d,
)
from ._gpu_runner import GpuAutogradRunner

__all__ = [
    "GpuAutogradRunner",
    "_KernelCache",
    "_dsl_type",
    "_sleek_dt",
    "_to_2d",
    "compile_step_gpu",
]


def compile_step_gpu(
    step,
    *,
    persistent: dict[str, Any] | None = None,
    device: str = "cuda",
    target: str | None = None,
    strict_ctx: bool = True,
    poison_freed: bool = False,
    allow_spill: bool = False,
    precompile_only: bool = False,
    micro_steps: int = 1,
) -> Any:
    """Compile every op in ``step`` into cached Sleek ``@kernel``s and bind into ``StepGraphRunner``."""
    import sleek

    cache = _KernelCache(target=target, allow_spill=allow_spill)
    sg = StepGraph(name=f"{step.name}_gpu")

    # Copy all tensor declarations from the traced step graph
    for tname, sp in step.step_graph.specs.items():
        sg.declare(tname, sp.shape, sp.dtype, persistent=sp.persistent, align=sp.align, pool=sp.pool)

    # Extra scratch transients needed for BF16 GEMM backward when upstream gradients are FP32
    scratch_casts: dict[str, str] = {}

    def _ensure_bf16_scratch(src_name: str) -> str:
        if src_name in scratch_casts:
            return scratch_casts[src_name]
        sp = sg.specs[src_name]
        sname = f"_bf16_{src_name}"
        sg.declare(sname, sp.shape, "bfloat16", persistent=False)
        scratch_casts[src_name] = sname
        return sname

    # Pre-declare any required FP32 -> BF16 cast scratches, RMSNorm dgamma row scratches, colsum partial scratches,
    # sum_all intermediate scratches, and cross_entropy row_loss scratches
    dgrow_scratches: dict[str, str] = {}
    colsum_part_scratches: dict[str, str] = {}
    sum_col_scratches: dict[str, str] = {}
    xent_row_scratches: dict[str, str] = {}
    attn_scratches: dict[str, dict[str, str]] = {}
    for meta in step.block_meta:
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        if kind in ("linear", "matmul") and meta["bwd_inputs"]:
            dy_name = meta["bwd_inputs"][0]
            if sg.specs[dy_name].dtype != "bfloat16":
                _ensure_bf16_scratch(dy_name)
            if kind == "linear" and meta["attrs"].get("has_bias"):
                bt = meta.get("bwd_targets", ())
                if len(bt) > 2 and bt[2] is not None:
                    sdy = sg.specs[dy_name]
                    pname = f"_cspart_{meta['block_name']}"
                    sg.declare(pname, ((sdy.shape[0] + 3) // 4, sdy.shape[1]), "float32", persistent=False)
                    colsum_part_scratches[meta["block_name"]] = pname
        elif kind == "rms_norm" and meta["bwd_outputs"]:
            bt = meta.get("bwd_targets", ())
            if len(bt) > 1 and bt[1] is not None:
                sx = sg.specs[meta["inputs"][0]]
                sname = f"_dgrow_{meta['block_name']}"
                sg.declare(sname, sx.shape, "float32", persistent=False)
                dgrow_scratches[meta["block_name"]] = sname
                pname = f"_cspart_{meta['block_name']}"
                sg.declare(pname, ((sx.shape[0] + 3) // 4, sx.shape[1]), "float32", persistent=False)
                colsum_part_scratches[meta["block_name"]] = pname
        elif kind == "layer_norm" and meta["bwd_outputs"]:
            bt = meta.get("bwd_targets", ())
            need_dw = len(bt) > 1 and bt[1] is not None
            need_db = len(bt) > 2 and bt[2] is not None
            sx = sg.specs[meta["inputs"][0]]
            if need_dw:
                sname = f"_dgrow_{meta['block_name']}"
                sg.declare(sname, sx.shape, "float32", persistent=False)
                dgrow_scratches[meta["block_name"]] = sname
            if need_dw or need_db:
                pname = f"_cspart_{meta['block_name']}"
                sg.declare(pname, ((sx.shape[0] + 3) // 4, sx.shape[1]), "float32", persistent=False)
                colsum_part_scratches[meta["block_name"]] = pname
        elif kind == "sum_all" and phase_mode != "bwd_only":
            sx = sg.specs[meta["inputs"][0]]
            rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
            cols = int(sx.shape[-1])
            if rows > 1:
                cname = f"_sumcol_{meta['block_name']}"
                pname = f"_cspart_{meta['block_name']}"
                sg.declare(cname, (cols,), "float32", persistent=False)
                sg.declare(pname, ((rows + 3) // 4, cols), "float32", persistent=False)
                sum_col_scratches[meta["block_name"]] = cname
                colsum_part_scratches[meta["block_name"]] = pname
        elif kind == "cross_entropy" and phase_mode != "bwd_only":
            sl = sg.specs[meta["inputs"][0]]
            rname = f"_xent_row_{meta['block_name']}"
            sg.declare(rname, (int(sl.shape[0]),), "float32", persistent=False)
            xent_row_scratches[meta["block_name"]] = rname
        elif kind == "attention":
            sq = sg.specs[meta["inputs"][0]]
            b_dim, hq_dim, t_dim, d_dim = (int(x) for x in sq.shape)
            if phase_mode == "bwd_only":
                recomp_bn = meta.get("recompute_block_name")
                lse_n = f"_attn_lse_{recomp_bn}" if recomp_bn else f"_attn_lse_{meta['block_name']}"
            else:
                lse_n = f"_attn_lse_{meta['block_name']}"
                sg.declare(lse_n, (b_dim, hq_dim, t_dim), "float32", persistent=False)
            asc: dict[str, str] = {"lse": lse_n}
            if meta["bwd_outputs"]:
                lse2_n = f"_attn_lse2_{meta['block_name']}"
                delta_n = f"_attn_delta_{meta['block_name']}"
                dqa_n = f"_attn_dqa_{meta['block_name']}"
                sg.declare(lse2_n, (b_dim, hq_dim, t_dim), "float32", persistent=False)
                sg.declare(delta_n, (b_dim, hq_dim, t_dim), "float32", persistent=False)
                sg.declare(dqa_n, (b_dim, hq_dim, t_dim, d_dim), "float32", persistent=False)
                sk = sg.specs[meta["inputs"][1]]
                sv = sg.specs[meta["inputs"][2]]
                dq16_n = f"_attn_dq16_{meta['block_name']}"
                dk16_n = f"_attn_dk16_{meta['block_name']}"
                dv16_n = f"_attn_dv16_{meta['block_name']}"
                sg.declare(dq16_n, sq.shape, "bfloat16", persistent=False)
                sg.declare(dk16_n, sk.shape, "bfloat16", persistent=False)
                sg.declare(dv16_n, sv.shape, "bfloat16", persistent=False)
                asc.update({
                    "lse_log2": lse2_n, "delta": delta_n, "dq_accum": dqa_n,
                    "dq16": dq16_n, "dk16": dk16_n, "dv16": dv16_n,
                })
            attn_scratches[meta["block_name"]] = asc

    # Ensure persistent outputs (loss & wrt grads) exist in caller persistent map or allocate once
    pers_map = dict(persistent or {})
    if not precompile_only:
        for tname, sp in sg.specs.items():
            if sp.persistent and tname not in pers_map:
                pers_map[tname] = sleek.zeros(*sp.shape, dtype=_sleek_dt(sp.dtype), device=device)

    for meta in step.block_meta:
        bname = meta["block_name"]
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        ins = meta["inputs"]
        outs = meta["outputs"]
        saved = meta["saved"]
        bwd_ins = meta["bwd_inputs"]
        bwd_outs = meta["bwd_outputs"]
        bwd_targets = meta.get("bwd_targets", ())
        attrs = meta["attrs"]

        fwd_fn = None
        bwd_fn = None
        extra_fwd_writes: list[str] = []
        extra_bwd_writes: list[str] = []

        if kind == "_loss_seed":
            seed_g = attrs["seed_grad"]
            unused = attrs["unused_grads"]

            def _seed_gpu(ctx, _sg=seed_g, _un=unused):
                ctx[_sg].fill_(1.0)
                for u in _un:
                    ctx[u].fill_(0.0)

            bwd_fn = _seed_gpu

        elif kind == "grad_accum":
            dst = bwd_outs[0]
            sp = sg.specs[dst]
            rows = int(math.prod(sp.shape[:-1])) if len(sp.shape) > 1 else 1
            cols = int(sp.shape[-1])
            add_k = _make_map_binary(cache, "add", sp.dtype, sp.dtype, sp.dtype, rows, cols)

            def _acc_gpu(ctx, _pins=bwd_ins, _dst=dst, _k=add_k):
                _k(a=_to_2d(ctx[_pins[0]]), b=_to_2d(ctx[_pins[1]]), y=_to_2d(ctx[_dst]))
                for extra in _pins[2:]:
                    _k(a=_to_2d(ctx[_dst]), b=_to_2d(ctx[extra]), y=_to_2d(ctx[_dst]))

            bwd_fn = _acc_gpu

        elif kind in ("add", "sub", "mul", "div"):
            sa, sb, so = sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]]
            if sa.shape != sb.shape:
                raise NotImplementedError(f"GPU {kind}: broadcasted shapes {sa.shape} vs {sb.shape} not yet supported")
            rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
            cols = int(so.shape[-1])
            fk = _make_map_binary(cache, kind, sa.dtype, sb.dtype, so.dtype, rows, cols)

            def _f2(ctx, _a=ins[0], _b=ins[1], _y=outs[0], _k=fk):
                _k(a=_to_2d(ctx[_a]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_y]))

            fwd_fn = _f2

            if bwd_outs:
                dy_n = bwd_ins[0]
                dy_dt = sg.specs[dy_n].dtype
                if kind == "add":
                    c0 = _make_cast_2d(cache, dy_dt, sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
                    c1 = _make_cast_2d(cache, dy_dt, sg.specs[bwd_targets[1]].dtype, rows, cols) if bwd_targets[1] else None

                    def _b_add(ctx, _dy=dy_n, _t0=bwd_targets[0], _t1=bwd_targets[1], _c0=c0, _c1=c1):
                        if _t0 is not None:
                            _c0(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t0]))
                        if _t1 is not None:
                            _c1(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t1]))

                    bwd_fn = _b_add
                elif kind == "sub":
                    c0 = _make_cast_2d(cache, dy_dt, sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
                    c1 = (
                        _make_unary_fwd(cache, "scale", dy_dt, sg.specs[bwd_targets[1]].dtype, rows, cols, factor=-1.0)
                        if bwd_targets[1]
                        else None
                    )

                    def _b_sub(ctx, _dy=dy_n, _t0=bwd_targets[0], _t1=bwd_targets[1], _c0=c0, _c1=c1):
                        if _t0 is not None:
                            _c0(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t0]))
                        if _t1 is not None:
                            _c1(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_t1]))

                    bwd_fn = _b_sub
                elif kind == "mul":
                    k0 = _make_map_binary(cache, "mul", dy_dt, sb.dtype, sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
                    k1 = _make_map_binary(cache, "mul", dy_dt, sa.dtype, sg.specs[bwd_targets[1]].dtype, rows, cols) if bwd_targets[1] else None

                    def _b_mul(ctx, _dy=dy_n, _a=ins[0], _b=ins[1], _t0=bwd_targets[0], _t1=bwd_targets[1], _k0=k0, _k1=k1):
                        if _t0 is not None:
                            _k0(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_t0]))
                        if _t1 is not None:
                            _k1(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_a]), y=_to_2d(ctx[_t1]))

                    bwd_fn = _b_mul
                elif kind == "div":
                    k0 = _make_map_binary(cache, "div", dy_dt, sb.dtype, sg.specs[bwd_targets[0]].dtype, rows, cols) if bwd_targets[0] else None
                    k1 = (
                        _make_div_bwd_db(cache, dy_dt, sa.dtype, sb.dtype, sg.specs[bwd_targets[1]].dtype, rows, cols)
                        if bwd_targets[1]
                        else None
                    )

                    def _b_div(ctx, _dy=dy_n, _a=ins[0], _b=ins[1], _t0=bwd_targets[0], _t1=bwd_targets[1], _k0=k0, _k1=k1):
                        if _t0 is not None:
                            _k0(a=_to_2d(ctx[_dy]), b=_to_2d(ctx[_b]), y=_to_2d(ctx[_t0]))
                        if _t1 is not None:
                            _k1(dy=_to_2d(ctx[_dy]), a=_to_2d(ctx[_a]), b=_to_2d(ctx[_b]), db=_to_2d(ctx[_t1]))

                    bwd_fn = _b_div
                else:
                    raise NotImplementedError(f"GPU backward for {kind!r} not yet wired")

        elif kind in ("relu", "relu2", "silu", "gelu", "sigmoid", "tanh", "exp", "log", "scale"):
            sx, so = sg.specs[ins[0]], sg.specs[outs[0]]
            rows = int(math.prod(so.shape[:-1])) if len(so.shape) > 1 else 1
            cols = int(so.shape[-1])
            fac = float(attrs.get("factor", 1.0))
            fk = _make_unary_fwd(cache, kind, sx.dtype, so.dtype, rows, cols, factor=fac)

            def _fu(ctx, _x=ins[0], _y=outs[0], _k=fk):
                _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_y]))

            fwd_fn = _fu
            if bwd_outs:
                dy_n, dx_n = bwd_ins[0], bwd_outs[0]
                if kind == "scale":
                    # scale does not save x (dx = dy * factor); reuse unary forward kernel directly
                    bk = _make_unary_fwd(cache, "scale", sg.specs[dy_n].dtype, sg.specs[dx_n].dtype, rows, cols, factor=fac)

                    def _bu_sc(ctx, _dy=dy_n, _dx=dx_n, _k=bk):
                        _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))

                    bwd_fn = _bu_sc
                else:
                    bk = _make_unary_bwd(cache, kind, sx.dtype, sg.specs[dy_n].dtype, sg.specs[dx_n].dtype, rows, cols, factor=fac)

                    def _bu(ctx, _x=ins[0], _dy=dy_n, _dx=dx_n, _k=bk):
                        _k(x=_to_2d(ctx[_x]), dy=_to_2d(ctx[_dy]), dx=_to_2d(ctx[_dx]))

                    bwd_fn = _bu

        elif kind == "swiglu":
            sg_sp, su_sp, so_sp = sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]]
            rows = int(math.prod(so_sp.shape[:-1])) if len(so_sp.shape) > 1 else 1
            cols = int(so_sp.shape[-1])
            fk = _make_swiglu_fwd(cache, sg_sp.dtype, su_sp.dtype, so_sp.dtype, rows, cols)

            def _fsw(ctx, _g=ins[0], _u=ins[1], _y=outs[0], _k=fk):
                _k(gate=_to_2d(ctx[_g]), up=_to_2d(ctx[_u]), y=_to_2d(ctx[_y]))

            fwd_fn = _fsw
            if bwd_outs:
                dy_n = bwd_ins[0]
                dg_n, du_n = bwd_targets[0], bwd_targets[1]
                if dg_n is None or du_n is None:
                    raise NotImplementedError("GPU swiglu backward requires both gate and up gradients")
                bk = _make_swiglu_bwd(
                    cache, sg_sp.dtype, su_sp.dtype, sg.specs[dy_n].dtype, sg.specs[dg_n].dtype, sg.specs[du_n].dtype, rows, cols
                )

                def _bsw(ctx, _g=ins[0], _u=ins[1], _dy=dy_n, _dg=dg_n, _du=du_n, _k=bk):
                    _k(gate=_to_2d(ctx[_g]), up=_to_2d(ctx[_u]), dy=_to_2d(ctx[_dy]), dg=_to_2d(ctx[_dg]), du=_to_2d(ctx[_du]))

                bwd_fn = _bsw

        elif kind == "rms_norm":
            sx, sw, so = sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]]
            m, d = sx.shape
            eps = float(attrs["eps"])
            fk = _make_rmsnorm_fwd(cache, sx.dtype, sw.dtype, so.dtype, m, d, eps)

            def _fr(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
                _k(x=ctx[_x], w=ctx[_w], y=ctx[_y])

            fwd_fn = _fr
            if bwd_outs:
                dy_n = bwd_ins[0]
                dx_n = bwd_targets[0]
                dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
                dgrow_n = dgrow_scratches.get(bname)
                cspart_n = colsum_part_scratches.get(bname)
                if dgrow_n is not None:
                    extra_bwd_writes.append(dgrow_n)
                if cspart_n is not None:
                    extra_bwd_writes.append(cspart_n)
                bk_row = _make_rmsnorm_dx(
                    cache,
                    sx.dtype,
                    sw.dtype,
                    sg.specs[dy_n].dtype,
                    sg.specs[dx_n].dtype if dx_n is not None else None,
                    m,
                    d,
                    eps,
                    need_dg_row=(dw_n is not None),
                )
                bk_col = _make_colsum_2d(cache, "float32", sg.specs[dw_n].dtype, m, d) if dw_n is not None else None

                def _br(
                    ctx,
                    _x=ins[0],
                    _w=ins[1],
                    _dy=dy_n,
                    _dx=dx_n,
                    _dw=dw_n,
                    _dg=dgrow_n,
                    _sp=cspart_n,
                    _kr=bk_row,
                    _kc=bk_col,
                ):
                    if _dx is not None and _dw is not None:
                        _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx], dg_row=ctx[_dg])
                        _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])
                    elif _dx is not None:
                        _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx])
                    elif _dw is not None:
                        _kr(x=ctx[_x], dy=ctx[_dy], dg_row=ctx[_dg])
                        _kc(x=ctx[_dg], s=ctx[_dw], s_part=ctx[_sp])

                bwd_fn = _br

        elif kind == "layer_norm":
            has_bias = bool(attrs.get("has_bias"))
            sx, sw, so = sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]]
            m, d = int(sx.shape[0]), int(sx.shape[1])
            eps = float(attrs["eps"])
            bias_n = ins[2] if has_bias else None
            dt_b = sg.specs[bias_n].dtype if bias_n is not None else None
            fk = _make_layernorm_fwd(cache, sx.dtype, sw.dtype, dt_b, so.dtype, m, d, eps)

            if bias_n is not None:
                def _fln(ctx, _x=ins[0], _w=ins[1], _b=bias_n, _y=outs[0], _k=fk):
                    _k(x=ctx[_x], w=ctx[_w], b=ctx[_b], y=ctx[_y])
            else:
                def _fln(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
                    _k(x=ctx[_x], w=ctx[_w], y=ctx[_y])

            fwd_fn = _fln
            if bwd_outs:
                dy_n = bwd_ins[0]
                dx_n = bwd_targets[0]
                dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
                db_n = bwd_targets[2] if (has_bias and len(bwd_targets) > 2) else None
                dwrow_n = dgrow_scratches.get(bname)
                cspart_n = colsum_part_scratches.get(bname)
                if dwrow_n is not None:
                    extra_bwd_writes.append(dwrow_n)
                if cspart_n is not None:
                    extra_bwd_writes.append(cspart_n)
                bk_row = (
                    _make_layernorm_bwd_row(
                        cache,
                        sx.dtype,
                        sw.dtype,
                        sg.specs[dy_n].dtype,
                        sg.specs[dx_n].dtype if dx_n is not None else None,
                        m,
                        d,
                        eps,
                        need_dw_row=(dw_n is not None),
                    )
                    if (dx_n is not None or dw_n is not None)
                    else None
                )
                bk_dw = _make_colsum_2d(cache, "float32", sg.specs[dw_n].dtype, m, d) if dw_n is not None else None
                bk_db = _make_colsum_2d(cache, sg.specs[dy_n].dtype, sg.specs[db_n].dtype, m, d) if db_n is not None else None

                def _bln(
                    ctx,
                    _x=ins[0],
                    _w=ins[1],
                    _dy=dy_n,
                    _dx=dx_n,
                    _dw=dw_n,
                    _db=db_n,
                    _dwr=dwrow_n,
                    _sp=cspart_n,
                    _kr=bk_row,
                    _kdw=bk_dw,
                    _kdb=bk_db,
                ):
                    if _dx is not None and _dw is not None:
                        _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx], dw_row=ctx[_dwr])
                        _kdw(x=ctx[_dwr], s=ctx[_dw], s_part=ctx[_sp])
                    elif _dx is not None:
                        _kr(x=ctx[_x], w=ctx[_w], dy=ctx[_dy], dx=ctx[_dx])
                    elif _dw is not None:
                        _kr(x=ctx[_x], dy=ctx[_dy], dw_row=ctx[_dwr])
                        _kdw(x=ctx[_dwr], s=ctx[_dw], s_part=ctx[_sp])
                    if _db is not None:
                        _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])

                bwd_fn = _bln

        elif kind == "embedding":
            st_sp, sid_sp = sg.specs[ins[0]], sg.specs[ins[1]]
            v_dim, d_dim = int(st_sp.shape[0]), int(st_sp.shape[1])
            m_dim = int(sid_sp.shape[0])
            fk = _make_embed_fwd(cache, st_sp.dtype, sid_sp.dtype, v_dim, m_dim, d_dim)

            def _femb(ctx, _t=ins[0], _ids=ins[1], _y=outs[0], _k=fk):
                _k(table=ctx[_t], ids=ctx[_ids], y=ctx[_y])

            fwd_fn = _femb
            if bwd_outs:
                dt_n = bwd_targets[0]
                if dt_n is not None:
                    if not attrs.get("has_segments") or len(ins) < 4:
                        raise NotImplementedError(
                            "GPU embedding backward requires deterministic CSR segments: pass offsets=... and pos=... "
                            "from sleek.autograd.prepare_embedding_segments(indices, vocab_size)"
                        )
                    dy_n = bwd_ins[0]
                    off_n, pos_n = ins[2], ins[3]
                    bk = _make_embed_bwd(cache, sg.specs[dy_n].dtype, sg.specs[dt_n].dtype, v_dim, m_dim, d_dim)

                    def _bemb(ctx, _dy=dy_n, _off=off_n, _pos=pos_n, _dt=dt_n, _k=bk):
                        _k(dy=ctx[_dy], offsets=ctx[_off], pos=ctx[_pos], d_table=ctx[_dt])

                    bwd_fn = _bemb

        elif kind == "matmul":
            sa, sb, so = sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]]
            m, k_dim = sa.shape
            n_dim = sb.shape[1]
            if sa.dtype != "bfloat16" or sb.dtype != "bfloat16":
                raise TypeError(f"GPU matmul expects bfloat16 inputs, got {sa.dtype}, {sb.dtype}")
            # y[M, N] = a[M, K] @ (b.T)[N, K].T  (b.T is N-major)
            fk = _make_bf16_gemm(cache, "mm_fwd", so.dtype, "K", "N", m, n_dim, k_dim)

            def _fmm(ctx, _a=ins[0], _b=ins[1], _y=outs[0], _k=fk):
                _k(a=ctx[_a], b=ctx[_b].T, c=ctx[_y])

            fwd_fn = _fmm
            if bwd_outs:
                dy_n = bwd_ins[0]
                da_n, db_n = bwd_targets[0], bwd_targets[1]
                dy_bf16 = scratch_casts.get(dy_n, dy_n)
                cast_k = None
                if dy_bf16 != dy_n:
                    extra_bwd_writes.append(dy_bf16)
                    cast_k = _make_cast_2d(cache, sg.specs[dy_n].dtype, "bfloat16", m, n_dim)
                # da[M, K] = dy_bf16[M, N] @ b[K, N].T  (both K-major along N)
                k_da = _make_bf16_gemm(cache, "mm_da", sg.specs[da_n].dtype, "K", "K", m, k_dim, n_dim) if da_n else None
                # db[K, N] = a.T[K, M] @ (dy_bf16.T)[N, M].T  (both MN-major along K, N)
                k_db = _make_bf16_gemm(cache, "mm_db", sg.specs[db_n].dtype, "M", "N", k_dim, n_dim, m) if db_n else None

                def _bmm(ctx, _a=ins[0], _b=ins[1], _dy=dy_n, _dy16=dy_bf16, _ck=cast_k, _da=da_n, _db=db_n, _kda=k_da, _kdb=k_db):
                    if _ck is not None:
                        _ck(x=ctx[_dy], y=ctx[_dy16])
                    dy_src = ctx[_dy16]
                    if _da is not None:
                        _kda(a=dy_src, b=ctx[_b], c=ctx[_da])
                    if _db is not None:
                        _kdb(a=ctx[_a].T, b=dy_src.T, c=ctx[_db])

                bwd_fn = _bmm

        elif kind == "linear":
            has_bias = bool(attrs.get("has_bias"))
            sx, sw, so = sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]]
            m, k_dim = sx.shape
            n_dim = sw.shape[0]
            if sx.dtype != "bfloat16" or sw.dtype != "bfloat16":
                raise TypeError(f"GPU linear expects bfloat16 inputs, got {sx.dtype}, {sw.dtype}")
            bias_n = ins[2] if has_bias else None
            dt_bias = sg.specs[bias_n].dtype if bias_n is not None else None
            fk = _make_bf16_gemm(cache, "lin_fwd", so.dtype, "K", "K", m, n_dim, k_dim, dt_bias=dt_bias)

            if bias_n is not None:
                def _flin(ctx, _x=ins[0], _w=ins[1], _b=bias_n, _y=outs[0], _k=fk):
                    _k(a=ctx[_x], b=ctx[_w], bias=ctx[_b], c=ctx[_y])
            else:
                def _flin(ctx, _x=ins[0], _w=ins[1], _y=outs[0], _k=fk):
                    _k(a=ctx[_x], b=ctx[_w], c=ctx[_y])

            fwd_fn = _flin
            if bwd_outs:
                dy_n = bwd_ins[0]
                dx_n = bwd_targets[0]
                dw_n = bwd_targets[1]
                db_n = bwd_targets[2] if (has_bias and len(bwd_targets) > 2) else None
                dy_bf16 = scratch_casts.get(dy_n, dy_n)
                cast_k = None
                if dy_bf16 != dy_n:
                    extra_bwd_writes.append(dy_bf16)
                    cast_k = _make_cast_2d(cache, sg.specs[dy_n].dtype, "bfloat16", m, n_dim)
                # dx[M, K] = dy_bf16[M, N] @ (w.T)[K, N].T  => a_major=K (N-contig), b_major=N (w.T is K-major -> M/N-major!)
                k_dx = _make_bf16_gemm(cache, "lin_dx", sg.specs[dx_n].dtype, "K", "N", m, k_dim, n_dim) if dx_n else None
                # dw[N, K] = dy_bf16.T[N, M] @ x.T[K, M].T  => both MN-major (contiguous along N and K respectively)!
                k_dw = _make_bf16_gemm(cache, "lin_dw", sg.specs[dw_n].dtype, "M", "N", n_dim, k_dim, m) if dw_n else None
                k_db = _make_colsum_2d(cache, sg.specs[dy_n].dtype, sg.specs[db_n].dtype, m, n_dim) if db_n else None
                cspart_n = colsum_part_scratches.get(bname)
                if cspart_n is not None:
                    extra_bwd_writes.append(cspart_n)

                def _blin(
                    ctx,
                    _x=ins[0],
                    _w=ins[1],
                    _dy=dy_n,
                    _dy16=dy_bf16,
                    _ck=cast_k,
                    _dx=dx_n,
                    _dw=dw_n,
                    _db=db_n,
                    _sp=cspart_n,
                    _kdx=k_dx,
                    _kdw=k_dw,
                    _kdb=k_db,
                ):
                    if _ck is not None:
                        _ck(x=ctx[_dy], y=ctx[_dy16])
                    dy_src = ctx[_dy16]
                    if _dx is not None:
                        _kdx(a=dy_src, b=ctx[_w].T, c=ctx[_dx])
                    if _dw is not None:
                        _kdw(a=dy_src.T, b=ctx[_x].T, c=ctx[_dw])
                    if _db is not None:
                        _kdb(x=ctx[_dy], s=ctx[_db], s_part=ctx[_sp])

                bwd_fn = _blin

        elif kind == "reshape":
            def _frsh(ctx, _x=ins[0], _y=outs[0]):
                ctx[_y].copy_(ctx[_x].view(*ctx[_y].shape))

            fwd_fn = _frsh
            if bwd_outs:
                dy_n, dx_n = bwd_ins[0], bwd_outs[0]

                def _brsh(ctx, _dy=dy_n, _dx=dx_n):
                    ctx[_dx].copy_(ctx[_dy].view(*ctx[_dx].shape))

                bwd_fn = _brsh

        elif kind == "sum_all":
            sx = sg.specs[ins[0]]
            rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
            cols = int(sx.shape[-1])
            if phase_mode != "bwd_only":
                if rows > 1:
                    cname = sum_col_scratches[bname]
                    pname = colsum_part_scratches[bname]
                    extra_fwd_writes.extend([cname, pname])
                    k_col = _make_colsum_2d(cache, sx.dtype, "float32", rows, cols)
                    k_row = _make_sum_row_1d(cache, "float32", cols, scale_fac=1.0)

                    def _fsum(ctx, _x=ins[0], _c=cname, _p=pname, _o=outs[0], _kc=k_col, _kr=k_row):
                        _kc(x=_to_2d(ctx[_x]), s=ctx[_c], s_part=ctx[_p])
                        _kr(x=_to_2d(ctx[_c]), y=ctx[_o])

                    fwd_fn = _fsum
                else:
                    k_row = _make_sum_row_1d(cache, sx.dtype, cols, scale_fac=1.0)

                    def _fsum1(ctx, _x=ins[0], _o=outs[0], _kr=k_row):
                        _kr(x=_to_2d(ctx[_x]), y=ctx[_o])

                    fwd_fn = _fsum1
            if bwd_outs:
                dy_n = bwd_ins[0]
                dx_n = bwd_targets[0]
                k_bc = _make_broadcast_scalar(cache, sg.specs[dx_n].dtype, rows, cols)

                def _bsum(ctx, _dy=dy_n, _dx=dx_n, _k=k_bc):
                    d2 = _to_2d(ctx[_dx])
                    _k(ref=d2, s=ctx[_dy], dx=d2)

                bwd_fn = _bsum

        elif kind == "softmax":
            xn = ins[0]
            sp_x = sg.specs[xn]
            sp_o = sg.specs[outs[0]]
            ax = int(attrs.get("axis", len(sp_x.shape) - 1))
            if ax != len(sp_x.shape) - 1:
                raise NotImplementedError(f"GPU softmax requires last axis ({len(sp_x.shape) - 1}), got axis={ax}")
            rows = int(math.prod(sp_x.shape[:-1])) if len(sp_x.shape) > 1 else 1
            cols = int(sp_x.shape[-1])
            k_sf = _make_softmax_fwd(cache, sp_x.dtype, sp_o.dtype, rows, cols)

            def _fsm(ctx, _x=xn, _o=outs[0], _k=k_sf):
                _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_o]))

            fwd_fn = _fsm
            if bwd_outs:
                saved = (outs[0],)
                dx_n = bwd_targets[0]
                if dx_n is not None:
                    dy_n = bwd_ins[0]
                    k_sb = _make_softmax_bwd(cache, sp_o.dtype, sg.specs[dy_n].dtype, sg.specs[dx_n].dtype, rows, cols)

                    def _bsm(ctx, _y=outs[0], _dy=dy_n, _dx=dx_n, _k=k_sb):
                        _k(y=_to_2d(ctx[_y]), dy=_to_2d(ctx[_dy]), dx=_to_2d(ctx[_dx]))

                    bwd_fn = _bsm

        elif kind == "cross_entropy":
            sl, st = sg.specs[ins[0]], sg.specs[ins[1]]
            m, v = int(sl.shape[0]), int(sl.shape[1])
            if phase_mode != "bwd_only":
                rname = xent_row_scratches[bname]
                extra_fwd_writes.append(rname)
                k_xfwd = _make_xent_fwd(cache, sl.dtype, st.dtype, m, v)
                k_xmean = _make_sum_row_1d(cache, "float32", m, scale_fac=1.0 / float(m))

                def _fxent(ctx, _lg=ins[0], _tg=ins[1], _rl=rname, _o=outs[0], _kf=k_xfwd, _km=k_xmean):
                    _kf(logits=ctx[_lg], targets=ctx[_tg], row_loss=ctx[_rl])
                    _km(x=_to_2d(ctx[_rl]), y=ctx[_o])

                fwd_fn = _fxent
            if bwd_outs:
                dy_n = bwd_ins[0]
                dx_n = bwd_targets[0]
                if dx_n is None:
                    raise NotImplementedError("GPU cross_entropy backward expects wrt logits")
                k_xbwd = _make_xent_bwd(cache, sl.dtype, st.dtype, sg.specs[dx_n].dtype, m, v)

                def _bxent(ctx, _lg=ins[0], _tg=ins[1], _dy=dy_n, _dx=dx_n, _k=k_xbwd):
                    _k(logits=ctx[_lg], targets=ctx[_tg], d_loss=ctx[_dy], dx=ctx[_dx])

                bwd_fn = _bxent

        elif kind == "attention":
            sq, sk, sv = sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[ins[2]]
            if sq.dtype != "bfloat16" or sk.dtype != "bfloat16" or sv.dtype != "bfloat16":
                raise TypeError(f"GPU attention expects bfloat16 q/k/v, got {sq.dtype}, {sk.dtype}, {sv.dtype}")
            b_dim, hq_dim, t_dim, d_dim = (int(x) for x in sq.shape)
            causal_f = bool(attrs.get("causal", False))
            softcap_v = float(attrs.get("softcap", 0.0) or 0.0)
            eff_scale = float(attrs.get("scale", 1.0 / math.sqrt(float(d_dim))))
            asc = attn_scratches[bname]
            lse_n = asc["lse"]
            if phase_mode != "bwd_only":
                extra_fwd_writes.append(lse_n)
            if bwd_outs:
                # Backward reads saved (q, k, v, out, lse)
                saved = tuple(dict.fromkeys((*saved, outs[0], lse_n)))

            from ..dsl.attention import AttentionVariant

            var_key = ("attn", d_dim, causal_f, round(softcap_v, 6))
            if var_key not in cache._cache:
                vname = f"ag_attn_d{d_dim}_{'c' if causal_f else 'f'}_{int(round(softcap_v * 10))}"
                variant = AttentionVariant(
                    name=vname,
                    head_dim=d_dim,
                    causal=causal_f,
                    softcap=softcap_v,
                    batched=True,
                )
                cache._cache[var_key] = _sleek_compile(variant, target=cache.target, allow_spill=cache.allow_spill)
            attn_fn = cache._cache[var_key]

            if phase_mode != "bwd_only":
                def _fattn(ctx, _q=ins[0], _k=ins[1], _v=ins[2], _o=outs[0], _lse=lse_n, _sc=eff_scale, _fn=attn_fn):
                    _fn(ctx[_q], ctx[_k], ctx[_v], scale=_sc, out=ctx[_o], lse=ctx[_lse])

                fwd_fn = _fattn
            if bwd_outs:
                do_n = bwd_ins[0]
                dq_n, dk_n, dv_n = bwd_targets[0], bwd_targets[1], bwd_targets[2]
                if dq_n is None or dk_n is None or dv_n is None:
                    raise NotImplementedError("GPU attention backward requires all three gradients (dq, dk, dv)")
                # Validate backward target support eagerly at compile_gpu() time (clear message on sm_120a)
                bwd_art, _ = attn_fn._ensure_bwd(nondet_dq=False, load_objects=(not precompile_only))
                eff_cg = int(bwd_art.cta_group)
                qb = (t_dim + 127) // 128
                sem_n = f"_attn_sem_{bname}"
                sem_shape = (b_dim, hq_dim, qb, 2) if eff_cg == 2 else (b_dim, hq_dim, qb)
                sg.declare(sem_n, sem_shape, "int32", persistent=False)
                lse2_n, delta_n, dqa_n = asc["lse_log2"], asc["delta"], asc["dq_accum"]
                dq16_n, dk16_n, dv16_n = asc["dq16"], asc["dk16"], asc["dv16"]
                extra_bwd_writes.extend([lse2_n, delta_n, dqa_n, sem_n, dq16_n, dk16_n, dv16_n])
                do_bf16 = scratch_casts.get(do_n, do_n)
                cast_do = None
                if sg.specs[do_n].dtype != "bfloat16":
                    do_bf16 = _ensure_bf16_scratch(do_n)
                    extra_bwd_writes.append(do_bf16)
                    cast_do = _make_cast_2d(cache, sg.specs[do_n].dtype, "bfloat16", b_dim * hq_dim * t_dim, d_dim)
                cast_q = _make_cast_2d(cache, "bfloat16", sg.specs[dq_n].dtype, b_dim * hq_dim * t_dim, d_dim) if sg.specs[dq_n].dtype != "bfloat16" else None
                hkv_dim = int(sk.shape[1])
                cast_kv = _make_cast_2d(cache, "bfloat16", sg.specs[dk_n].dtype, b_dim * hkv_dim * t_dim, d_dim) if sg.specs[dk_n].dtype != "bfloat16" else None

                def _battn(
                    ctx,
                    _q=ins[0],
                    _k=ins[1],
                    _v=ins[2],
                    _o=outs[0],
                    _lse=lse_n,
                    _do=do_n,
                    _do16=do_bf16,
                    _cdo=cast_do,
                    _dq=dq_n,
                    _dk=dk_n,
                    _dv=dv_n,
                    _dq16=dq16_n,
                    _dk16=dk16_n,
                    _dv16=dv16_n,
                    _cq=cast_q,
                    _ckv=cast_kv,
                    _l2=lse2_n,
                    _dl=delta_n,
                    _dqa=dqa_n,
                    _sm=sem_n,
                    _sc=eff_scale,
                    _cg=eff_cg,
                    _fn=attn_fn,
                ):
                    if _cdo is not None:
                        _cdo(x=_to_2d(ctx[_do]), y=_to_2d(ctx[_do16]))
                    out_dq = ctx[_dq16] if _cq is not None else ctx[_dq]
                    out_dk = ctx[_dk16] if _ckv is not None else ctx[_dk]
                    out_dv = ctx[_dv16] if _ckv is not None else ctx[_dv]
                    _fn.backward(
                        ctx[_q],
                        ctx[_k],
                        ctx[_v],
                        ctx[_o],
                        ctx[_lse],
                        ctx[_do16],
                        scale=_sc,
                        cta_group=_cg,
                        out=(out_dq, out_dk, out_dv),
                        scratch=(ctx[_l2], ctx[_dl], ctx[_dqa], ctx[_sm]),
                    )
                    if _cq is not None:
                        _cq(x=_to_2d(out_dq), y=_to_2d(ctx[_dq]))
                    if _ckv is not None:
                        _ckv(x=_to_2d(out_dk), y=_to_2d(ctx[_dk]))
                        _ckv(x=_to_2d(out_dv), y=_to_2d(ctx[_dv]))

                bwd_fn = _battn

        elif kind == "rope":
            xn, cn, sn = ins[0], ins[1], ins[2]
            sp_x = sg.specs[xn]
            sp_c = sg.specs[cn]
            sp_o = sg.specs[outs[0]]
            m_r = int(math.prod(sp_x.shape[:-1]))
            c_r = int(sp_x.shape[-1])
            k_rope = _make_rope_kernel(cache, sp_x.dtype, sp_o.dtype, m_r, c_r)

            def _frope(ctx, _x=xn, _c=cn, _s=sn, _o=outs[0], _k=k_rope):
                _k(x=_to_2d(ctx[_x]), cos=ctx[_c], sin=ctx[_s], out=_to_2d(ctx[_o]))

            fwd_fn = _frope
            if bwd_outs:
                dx_n = bwd_targets[0]
                if (len(bwd_targets) > 1 and bwd_targets[1] is not None) or (
                    len(bwd_targets) > 2 and bwd_targets[2] is not None
                ):
                    raise NotImplementedError("GPU rope backward currently supports wrt x only (cos/sin are positional tables)")
                if dx_n is not None:
                    sp_dy = sg.specs[bwd_ins[0]]
                    sp_dx = sg.specs[dx_n]
                    nsin_n = f"{bname}__nsin"
                    t_r, h_r = int(sp_c.shape[0]), int(sp_c.shape[1])
                    sg.declare(nsin_n, sp_c.shape, "float32", persistent=False)
                    extra_bwd_writes.append(nsin_n)
                    k_neg = _make_unary_fwd(cache, "neg", "float32", "float32", t_r, h_r)
                    k_rope_b = _make_rope_kernel(cache, sp_dy.dtype, sp_dx.dtype, m_r, c_r)

                    def _brope(ctx, _dy=bwd_ins[0], _c=cn, _s=sn, _ns=nsin_n, _dx=dx_n, _kn=k_neg, _kr=k_rope_b):
                        _kn(x=ctx[_s], y=ctx[_ns])
                        _kr(x=_to_2d(ctx[_dy]), cos=ctx[_c], sin=ctx[_ns], out=_to_2d(ctx[_dx]))

                    bwd_fn = _brope

        elif kind == "transpose":
            import numpy as np

            xn = ins[0]
            sp_x = sg.specs[xn]
            sp_o = sg.specs[outs[0]]
            d0, d1 = int(attrs["dim0"]), int(attrs["dim1"])
            ndim = len(sp_x.shape)
            if d0 == d1:
                def _ft_id(ctx, _x=xn, _o=outs[0]):
                    ctx[_o].copy_(ctx[_x])

                fwd_fn = _ft_id
                if bwd_outs and bwd_targets[0] is not None:
                    dx_n = bwd_targets[0]
                    if sg.specs[bwd_ins[0]].dtype == sg.specs[dx_n].dtype:
                        def _bt_id(ctx, _dy=bwd_ins[0], _dx=dx_n):
                            ctx[_dx].copy_(ctx[_dy])
                    else:
                        rows = int(math.prod(sp_x.shape[:-1])) if ndim > 1 else 1
                        cols = int(sp_x.shape[-1])
                        k_tc = _make_cast_2d(cache, sg.specs[bwd_ins[0]].dtype, sg.specs[dx_n].dtype, rows, cols)

                        def _bt_id(ctx, _dy=bwd_ins[0], _dx=dx_n, _k=k_tc):
                            _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))
                    bwd_fn = _bt_id
            else:
                if d0 == ndim - 1 or d1 == ndim - 1:
                    raise NotImplementedError(
                        f"GPU transpose currently requires dim0/dim1 not to swap the innermost contiguous dim "
                        f"(shape={sp_x.shape}, dims=({d0}, {d1}))"
                    )
                outer_in = sp_x.shape[:-1]
                outer_out = sp_o.shape[:-1]
                rows = int(math.prod(outer_in))
                d_inner = int(sp_x.shape[-1])
                if phase_mode != "bwd_only":
                    fwd_perm_np = np.ascontiguousarray(
                        np.swapaxes(np.arange(rows, dtype=np.int32).reshape(outer_in), d0, d1).reshape(-1),
                        dtype=np.int32,
                    )
                    fwd_perm_g = None if precompile_only else sleek.from_numpy(fwd_perm_np).to(device)
                    k_tf = _make_embed_fwd(cache, sp_x.dtype, "int32", rows, rows, d_inner)

                    def _ftrans(ctx, _x=xn, _o=outs[0], _fp=fwd_perm_g, _k=k_tf):
                        _k(table=_to_2d(ctx[_x]), ids=_fp, y=_to_2d(ctx[_o]))

                    fwd_fn = _ftrans
                if bwd_outs and bwd_targets[0] is not None:
                    dx_n = bwd_targets[0]
                    sp_dy = sg.specs[bwd_ins[0]]
                    sp_dx = sg.specs[dx_n]
                    bwd_perm_np = np.ascontiguousarray(
                        np.swapaxes(np.arange(rows, dtype=np.int32).reshape(outer_out), d0, d1).reshape(-1),
                        dtype=np.int32,
                    )
                    bwd_perm_g = None if precompile_only else sleek.from_numpy(bwd_perm_np).to(device)
                    k_tb = _make_embed_fwd(cache, sp_dy.dtype, "int32", rows, rows, d_inner)
                    if sp_dy.dtype == sp_dx.dtype:
                        def _btrans(ctx, _dy=bwd_ins[0], _dx=dx_n, _bp=bwd_perm_g, _k=k_tb):
                            _k(table=_to_2d(ctx[_dy]), ids=_bp, y=_to_2d(ctx[_dx]))
                    else:
                        tmp_n = f"{bname}__tcast"
                        sg.declare(tmp_n, sp_dx.shape, sp_dy.dtype, persistent=False)
                        extra_bwd_writes.append(tmp_n)
                        k_tc = _make_cast_2d(cache, sp_dy.dtype, sp_dx.dtype, rows, d_inner)

                        def _btrans(ctx, _dy=bwd_ins[0], _tmp=tmp_n, _dx=dx_n, _bp=bwd_perm_g, _k=k_tb, _kc=k_tc):
                            _k(table=_to_2d(ctx[_dy]), ids=_bp, y=_to_2d(ctx[_tmp]))
                            _kc(x=_to_2d(ctx[_tmp]), y=_to_2d(ctx[_dx]))

                    bwd_fn = _btrans

        elif kind == "mse_loss":
            sp_p, sp_t = sg.specs[ins[0]], sg.specs[ins[1]]
            rows = int(math.prod(sp_p.shape[:-1])) if len(sp_p.shape) > 1 else 1
            cols = int(sp_p.shape[-1])
            # Forward writes a zero-alloc placeholder (loss scalar is tracked on host or optional reduction);
            # Backward computes exact d_pred = (2/N) * (pred - target) directly on GPU with 0 allocations!
            def _fmse(ctx, _out=outs[0]):
                ctx[_out].fill_(0.0)

            fwd_fn = _fmse
            if bwd_outs:
                dp_n = bwd_targets[0]
                if dp_n is None or (len(bwd_targets) > 1 and bwd_targets[1] is not None):
                    raise NotImplementedError("GPU mse_loss backward expects wrt pred only (not target)")
                bk = _make_mse_bwd(cache, sp_p.dtype, sp_t.dtype, sg.specs[dp_n].dtype, rows, cols)

                def _bmse(ctx, _p=ins[0], _t=ins[1], _dp=dp_n, _k=bk):
                    _k(p_in=_to_2d(ctx[_p]), t_in=_to_2d(ctx[_t]), dp=_to_2d(ctx[_dp]))

                bwd_fn = _bmse

        else:
            raise NotImplementedError(f"sleek.autograd GPU backend does not yet support op kind {kind!r}")

        if phase_mode == "recompute":
            sg.add_block(
                Block(
                    name=bname,
                    inputs=(),
                    outputs=(),
                    saved=(),
                    bwd_inputs=ins,
                    bwd_outputs=tuple((*outs, *extra_fwd_writes)),
                    forward_fn=None,
                    backward_fn=fwd_fn,
                    kind=kind,
                )
            )
        elif phase_mode == "bwd_only":
            sg.add_block(
                Block(
                    name=bname,
                    inputs=(),
                    outputs=(),
                    saved=saved,
                    bwd_inputs=bwd_ins,
                    bwd_outputs=tuple((*bwd_outs, *extra_bwd_writes)),
                    forward_fn=None,
                    backward_fn=bwd_fn,
                    kind=kind,
                )
            )
        elif phase_mode == "fwd_only":
            sg.add_block(
                Block(
                    name=bname,
                    inputs=ins,
                    outputs=tuple((*outs, *extra_fwd_writes)),
                    saved=(),
                    bwd_inputs=(),
                    bwd_outputs=(),
                    forward_fn=fwd_fn,
                    backward_fn=None,
                    kind=kind,
                )
            )
        else:
            sg.add_block(
                Block(
                    name=bname,
                    inputs=ins,
                    outputs=tuple((*outs, *extra_fwd_writes)),
                    saved=saved,
                    bwd_inputs=bwd_ins,
                    bwd_outputs=tuple((*bwd_outs, *extra_bwd_writes)),
                    forward_fn=fwd_fn,
                    backward_fn=bwd_fn,
                    kind=kind,
                )
            )

    if precompile_only:
        grad_specs = {
            wn: (tuple(int(x) for x in sg.specs[f"d_{wn}"].shape), str(sg.specs[f"d_{wn}"].dtype))
            for wn in step.wrt_names
        }
        if int(micro_steps) > 1:
            acc_cache: dict[tuple[Any, ...], Any] = {}
            for _wn, (gsh, dt_g) in grad_specs.items():
                narrow = (int(gsh[-1]) % 4) != 0
                _make_accum_add_kernel(acc_cache, dt_g=dt_g, narrow=narrow, target=target, allow_spill=allow_spill)
                _make_accum_scale_kernel(acc_cache, narrow=narrow, target=target, allow_spill=allow_spill)
        return grad_specs

    plan = sg.plan_slabs()
    runner = StepGraphRunner(
        sg,
        plan,
        persistent=pers_map,
        device=device,
        strict_ctx=strict_ctx,
        poison_freed=poison_freed,
    )
    out_runner = GpuAutogradRunner(step, runner, compiled_kernels=dict(cache._cache))
    out_runner._target = target
    out_runner._allow_spill = allow_spill
    return out_runner
