# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-allocation GPU lowering for ``sleek.autograd.AutogradStep`` via Sleek ``@kernel`` + ``StepGraphRunner``."""
from __future__ import annotations

import math
from typing import Any

from .._dtype import by_name as _dtype_by_name
from ..dsl._core.graph.slabs import Block, StepGraph
from ..graph.runner import StepGraphRunner
from ._fast_norms import FAST_NORM_MAX_CTAS
from ._gpu_kernels import (
    _dsl_type,
    _KernelCache,
    _make_accum_add_kernel,
    _make_accum_scale_kernel,
    _sleek_dt,
    _to_2d,
)
from ._gpu_lower import _can_use_fast_rmsnorm_bwd, _GpuLowerState, lower_op_to_gpu
from ._gpu_runner import GpuAutogradRunner

__all__ = [
    "GpuAutogradRunner",
    "_KernelCache",
    "_dsl_type",
    "_sleek_dt",
    "_to_2d",
    "compile_step_gpu",
]


def _predeclare_scratches(st: _GpuLowerState, block_meta: tuple[dict[str, Any], ...]) -> None:
    """Declare auxiliary transient scratches (FP32->BF16 casts, norm stats/colsum, xent row/lse, attention LSE/dQ)."""
    sg = st.sg
    recomp_consumers: set[str] = {
        m["recompute_block_name"]
        for m in block_meta
        if m.get("phase_mode") == "bwd_only" and m.get("recompute_block_name") and m.get("bwd_outputs")
    }
    for meta in block_meta:
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        bname = meta["block_name"]
        if kind in ("linear", "matmul") and meta["bwd_inputs"]:
            dy_name = meta["bwd_inputs"][0]
            if sg.specs[dy_name].dtype != "bfloat16":
                st.ensure_bf16_scratch(dy_name)
            if kind == "linear" and meta["attrs"].get("has_bias"):
                bt = meta.get("bwd_targets", ())
                if len(bt) > 2 and bt[2] is not None:
                    sdy = sg.specs[dy_name]
                    pname = f"_cspart_{bname}"
                    sg.declare(pname, ((sdy.shape[0] + 3) // 4, sdy.shape[1]), "float32", persistent=False)
                    st.colsum_part_scratches[bname] = pname
        elif kind in ("rms_norm", "add_rms_norm"):
            sx = sg.specs[meta["inputs"][0]]
            m_dim = int(sx.shape[0])
            if phase_mode == "both" and meta["bwd_outputs"]:
                rname = f"_rms_rstd_{bname}"
                sg.declare(rname, (m_dim,), "float32", persistent=False)
                st.rms_rstd_scratches[bname] = rname
            elif phase_mode == "recompute" and bname in recomp_consumers:
                rname = f"_rms_rstd_{bname}"
                sg.declare(rname, (m_dim,), "float32", persistent=False)
                st.rms_rstd_scratches[bname] = rname
            elif phase_mode == "bwd_only" and meta["bwd_outputs"]:
                recomp_bn = meta.get("recompute_block_name")
                if recomp_bn and recomp_bn in recomp_consumers:
                    st.rms_rstd_scratches[bname] = f"_rms_rstd_{recomp_bn}"
            if meta["bwd_outputs"]:
                bt = meta.get("bwd_targets", ())
                dw_idx = 2 if kind == "add_rms_norm" else 1
                if len(bt) > dw_idx and bt[dw_idx] is not None:
                    has_rstd = bname in st.rms_rstd_scratches
                    if _can_use_fast_rmsnorm_bwd(sg, meta, has_rstd):
                        gx = min(m_dim, FAST_NORM_MAX_CTAS)
                        dpname = f"_dwpart_{bname}"
                        sg.declare(dpname, (gx, int(sx.shape[1])), "float32", persistent=False)
                        st.dwpart_scratches[bname] = dpname
                    else:
                        sname = f"_dgrow_{bname}"
                        sg.declare(sname, sx.shape, "float32", persistent=False)
                        st.dgrow_scratches[bname] = sname
                        pname = f"_cspart_{bname}"
                        sg.declare(pname, ((sx.shape[0] + 3) // 4, sx.shape[1]), "float32", persistent=False)
                        st.colsum_part_scratches[bname] = pname
        elif kind == "layer_norm":
            sx = sg.specs[meta["inputs"][0]]
            m_dim = int(sx.shape[0])
            if phase_mode == "both" and meta["bwd_outputs"]:
                mn_n, rs_n = f"_ln_mean_{bname}", f"_ln_rstd_{bname}"
                sg.declare(mn_n, (m_dim,), "float32", persistent=False)
                sg.declare(rs_n, (m_dim,), "float32", persistent=False)
                st.ln_stats_scratches[bname] = (mn_n, rs_n)
            elif phase_mode == "recompute" and bname in recomp_consumers:
                mn_n, rs_n = f"_ln_mean_{bname}", f"_ln_rstd_{bname}"
                sg.declare(mn_n, (m_dim,), "float32", persistent=False)
                sg.declare(rs_n, (m_dim,), "float32", persistent=False)
                st.ln_stats_scratches[bname] = (mn_n, rs_n)
            elif phase_mode == "bwd_only" and meta["bwd_outputs"]:
                recomp_bn = meta.get("recompute_block_name")
                if recomp_bn and recomp_bn in recomp_consumers:
                    st.ln_stats_scratches[bname] = (f"_ln_mean_{recomp_bn}", f"_ln_rstd_{recomp_bn}")
            if meta["bwd_outputs"]:
                bt = meta.get("bwd_targets", ())
                need_dw = len(bt) > 1 and bt[1] is not None
                need_db = len(bt) > 2 and bt[2] is not None
                if need_dw:
                    sname = f"_dgrow_{bname}"
                    sg.declare(sname, sx.shape, "float32", persistent=False)
                    st.dgrow_scratches[bname] = sname
                if need_dw or need_db:
                    pname = f"_cspart_{bname}"
                    sg.declare(pname, ((sx.shape[0] + 3) // 4, sx.shape[1]), "float32", persistent=False)
                    st.colsum_part_scratches[bname] = pname
        elif kind == "sum_all" and phase_mode != "bwd_only":
            sx = sg.specs[meta["inputs"][0]]
            rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
            cols = int(sx.shape[-1])
            if rows > 1:
                cname = f"_sumcol_{bname}"
                pname = f"_cspart_{bname}"
                sg.declare(cname, (cols,), "float32", persistent=False)
                sg.declare(pname, ((rows + 3) // 4, cols), "float32", persistent=False)
                st.sum_col_scratches[bname] = cname
                st.colsum_part_scratches[bname] = pname
        elif kind == "cross_entropy":
            sl = sg.specs[meta["inputs"][0]]
            m_dim = int(sl.shape[0])
            if phase_mode != "bwd_only":
                rname = f"_xent_row_{bname}"
                sg.declare(rname, (m_dim,), "float32", persistent=False)
                st.xent_row_scratches[bname] = rname
            if phase_mode == "both" and meta["bwd_outputs"]:
                lname = f"_xent_lse_{bname}"
                sg.declare(lname, (m_dim,), "float32", persistent=False)
                st.xent_lse_scratches[bname] = lname
            elif phase_mode == "recompute" and bname in recomp_consumers:
                lname = f"_xent_lse_{bname}"
                sg.declare(lname, (m_dim,), "float32", persistent=False)
                st.xent_lse_scratches[bname] = lname
            elif phase_mode == "bwd_only" and meta["bwd_outputs"]:
                recomp_bn = meta.get("recompute_block_name")
                if recomp_bn and recomp_bn in recomp_consumers:
                    st.xent_lse_scratches[bname] = f"_xent_lse_{recomp_bn}"
        elif kind == "attention":
            sq = sg.specs[meta["inputs"][0]]
            b_dim, hq_dim, t_dim, d_dim = (int(x) for x in sq.shape)
            if phase_mode == "bwd_only":
                recomp_bn = meta.get("recompute_block_name")
                lse_n = (
                    f"_attn_lse_{recomp_bn}"
                    if recomp_bn
                    else f"_attn_lse_{meta.get('fwd_block_name', bname)}"
                )
            else:
                lse_n = f"_attn_lse_{bname}"
                sg.declare(lse_n, (b_dim, hq_dim, t_dim), "float32", persistent=False)
            asc: dict[str, str] = {"lse": lse_n}
            if meta["bwd_outputs"]:
                lse2_n = f"_attn_lse2_{bname}"
                delta_n = f"_attn_delta_{bname}"
                dqa_n = f"_attn_dqa_{bname}"
                sk = sg.specs[meta["inputs"][1]]
                hkv_dim = int(sk.shape[1])
                sg.declare(lse2_n, (b_dim, hq_dim, t_dim), "float32", persistent=False)
                sg.declare(delta_n, (b_dim, hq_dim, t_dim), "float32", persistent=False)
                sg.declare(dqa_n, (b_dim, hq_dim, t_dim, d_dim), "float32", persistent=False)
                asc.update({
                    "lse_log2": lse2_n,
                    "delta": delta_n,
                    "dq_accum": dqa_n,
                })
                bt = meta.get("bwd_targets", ())
                dq_t = bt[0] if len(bt) > 0 else None
                dk_t = bt[1] if len(bt) > 1 else None
                dv_t = bt[2] if len(bt) > 2 else None
                if dq_t is not None and sg.specs[dq_t].dtype != "bfloat16":
                    dq16_n = f"_attn_dq16_{bname}"
                    sg.declare(dq16_n, (b_dim, hq_dim, t_dim, d_dim), "bfloat16", persistent=False)
                    asc["dq16"] = dq16_n
                if dk_t is not None and sg.specs[dk_t].dtype != "bfloat16":
                    dk16_n = f"_attn_dk16_{bname}"
                    sg.declare(dk16_n, (b_dim, hkv_dim, t_dim, d_dim), "bfloat16", persistent=False)
                    asc["dk16"] = dk16_n
                if dv_t is not None and sg.specs[dv_t].dtype != "bfloat16":
                    dv16_n = f"_attn_dv16_{bname}"
                    sg.declare(dv16_n, (b_dim, hkv_dim, t_dim, d_dim), "bfloat16", persistent=False)
                    asc["dv16"] = dv16_n
            st.attn_scratches[bname] = asc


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
    locality_domain: int | None = None,
) -> Any:
    """Compile every op in ``step`` into cached Sleek ``@kernel``s and bind into ``StepGraphRunner``."""
    import sleek

    cache = _KernelCache(target=target, allow_spill=allow_spill)
    sg = StepGraph(name=f"{step.name}_gpu")

    for tname, sp in step.step_graph.specs.items():
        sg.declare(tname, sp.shape, sp.dtype, persistent=sp.persistent, align=sp.align, pool=sp.pool)

    st = _GpuLowerState(sg=sg, cache=cache, device=device, precompile_only=precompile_only)
    _predeclare_scratches(st, step.block_meta)

    pers_map = dict(persistent or {})
    if not precompile_only:
        for tname, sp in sg.specs.items():
            if sp.persistent and tname not in pers_map:
                pers_map[tname] = sleek.zeros(
                    *sp.shape,
                    dtype=_sleek_dt(sp.dtype),
                    device=device,
                    locality_domain=locality_domain,
                )

    for meta in step.block_meta:
        bname = meta["block_name"]
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        ins, outs = meta["inputs"], meta["outputs"]
        bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
        reg_name = meta.get("region")

        fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes = lower_op_to_gpu(st, meta)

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
                    region=reg_name,
                    is_recompute=True,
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
                    region=reg_name,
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
                    region=reg_name,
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
                    region=reg_name,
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
    if locality_domain is not None and plan.planned_transient_bytes > 0:
        runner = StepGraphRunner(
            sg,
            plan,
            persistent=None,
            device=device,
            materialize_slabs=False,
            strict_ctx=strict_ctx,
            poison_freed=poison_freed,
        )

        def _view(slab, off, shape, dt_name):
            td = _dtype_by_name(dt_name)
            nbytes = math.prod(shape) * td.itemsize
            return slab[off : off + nbytes].view(td).view(*shape)

        runner.slabs, runner.views = sg.allocate_views(
            plan,
            alloc_u8=lambda n: sleek.zeros(n, dtype=sleek.uint8, device=device, locality_domain=locality_domain),
            view_fn=_view,
        )
        runner.ctx = dict(runner.views)
        runner.ctx.update(pers_map)
    else:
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
    out_runner._locality_domain = locality_domain
    return out_runner
