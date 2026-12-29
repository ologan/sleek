# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-allocation GPU lowering for ``sleek.autograd.AutogradStep`` via Sleek ``@kernel`` + ``StepGraphRunner``."""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .. import _cpu_budget
from .._dtype import by_name as _dtype_by_name
from ..dsl._core.graph.slabs import Block, SlabPlan, StepGraph
from ..graph.runner import StepGraphRunner
from ..ptx import compile_ptx_batch, resolve_target
from ._fast_norms import fast_colsum_gx, fast_norm_max_ctas, mx8_scale_buffer_bytes
from ._gpu_kernels import (
    _dsl_type,
    _KernelCache,
    _make_accum_add_kernel,
    _make_accum_scale_kernel,
    _make_dual_quantize,
    _make_qcols,
    _make_qrows,
    _sleek_dt,
    _to_2d,
)
from ._gpu_runner import GpuAutogradRunner
from ._lower import (
    _bwd_gid_of,
    _can_use_fast_geglu_fwd_mx8,
    _can_use_fast_geglu_packed_fwd_mx8,
    _can_use_fast_gelu_tanh_fwd_mx8,
    _can_use_fast_layernorm_bwd,
    _can_use_fast_layernorm_fwd_mx8,
    _can_use_fast_rmsnorm_bwd,
    _can_use_fast_rmsnorm_fwd_mx8,
    _can_use_fast_swiglu_fwd_mx8,
    _can_use_fast_swiglu_packed_fwd_mx8,
    _choose_dw_split_k,
    _CompileQueue,
    _dw_splitk_tile_config,
    _GpuLowerState,
    _plan_noop,
    _recomp_gid_of,
    describe_op_gpu_io,
    emit_hoisted_nvfp4_weight_blocks,
    lower_op_to_gpu,
    predeclare_moe_scratches,
    predeclare_nvfp4_scratches,
)
from ._sr_cute import (
    _target_supports_pdl,
    compile_loss_accum_f32_cubin,
    compile_mt_grad_accum_f32_cubin,
    compile_mt_grad_scale_f32_cubin,
    generate_loss_accum_f32_ptx,
    generate_mt_grad_accum_f32_ptx,
    generate_mt_grad_scale_f32_ptx,
)

__all__ = [
    "GpuAutogradRunner",
    "_KernelCache",
    "_dsl_type",
    "_sleek_dt",
    "_to_2d",
    "compile_step_gpu",
    "plan_step_gpu_slabs",
]


def _ensure_lowp_scratch(st: _GpuLowerState, src_name: str, target_dt: str) -> str:
    """Declare (or reuse) a transient BF16 or FP16 cast scratch for ``src_name``."""
    if target_dt == "bfloat16":
        return st.ensure_bf16_scratch(src_name)
    if target_dt == "float16":
        key = f"f16:{src_name}"
        if key not in st.scratch_casts:
            sp = st.sg.specs[src_name]
            cname = f"_f16_{src_name}"
            st.sg.declare(cname, sp.shape, "float16", persistent=False)
            st.scratch_casts[key] = cname
        return st.scratch_casts[key]
    raise TypeError(f"unsupported low-precision scratch dtype: {target_dt!r}")


def _predeclare_scratches(st: _GpuLowerState, block_meta: tuple[dict[str, Any], ...]) -> None:
    """Declare auxiliary transient scratches (FP32->BF16 casts, MX8 codes/scales, Split-K partials, norms, xent, attn)."""
    sg = st.sg
    recomp_consumers: set[str] = {
        m["recompute_block_name"]
        for m in block_meta
        if m.get("phase_mode") == "bwd_only" and m.get("recompute_block_name") and m.get("bwd_outputs")
    }
    all_fwd_outputs: set[str] = {
        o for m in block_meta if m.get("phase_mode", "both") != "bwd_only" for o in m.get("outputs", ())
    }

    # Index fusible [Add+]RMSNorm and [Add+]LayerNorm producers by (phase_group, output_y_name) for fused BF16 + Row-MX8 lowering.
    fusible_norms: dict[tuple[Any, ...], str] = {}
    for meta in block_meta:
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        if kind not in ("rms_norm", "add_rms_norm", "layer_norm", "add_layer_norm") or phase_mode == "bwd_only":
            continue
        bname = meta["block_name"]
        ins, outs = meta["inputs"], meta["outputs"]
        if kind == "rms_norm":
            ok_mx8 = _can_use_fast_rmsnorm_fwd_mx8(sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]])
        elif kind == "add_rms_norm":
            ok_mx8 = _can_use_fast_rmsnorm_fwd_mx8(
                sg.specs[ins[0]],
                sg.specs[ins[2]],
                sg.specs[outs[0]],
                sr=sg.specs[ins[1]],
                sh=sg.specs[outs[1]],
            )
        elif kind == "layer_norm":
            sb = sg.specs[ins[2]] if (meta["attrs"].get("has_bias") and len(ins) > 2) else None
            ok_mx8 = _can_use_fast_layernorm_fwd_mx8(sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]], sb=sb)
        else:
            sb = sg.specs[ins[3]] if (meta["attrs"].get("has_bias") and len(ins) > 3) else None
            ok_mx8 = _can_use_fast_layernorm_fwd_mx8(
                sg.specs[ins[0]],
                sg.specs[ins[2]],
                sg.specs[outs[0]],
                sb=sb,
                sr=sg.specs[ins[1]],
                sh=sg.specs[outs[1]],
            )
        if not ok_mx8:
            continue
        if phase_mode == "recompute":
            fusible_norms[("rc", _recomp_gid_of(bname), outs[0])] = bname
        else:
            fusible_norms[("fwd", outs[0])] = bname

    # Index fusible gelu(approximate="tanh") producers by (phase_group, output_y_name) for fused BF16 + Row-MX8.
    fusible_gelus: dict[tuple[Any, ...], str] = {}
    for meta in block_meta:
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        if kind != "gelu" or phase_mode == "bwd_only":
            continue
        if str((meta.get("attrs") or {}).get("approximate", "tanh")) != "tanh":
            continue
        bname = meta["block_name"]
        ins, outs = meta["inputs"], meta["outputs"]
        if not _can_use_fast_gelu_tanh_fwd_mx8(sg.specs[ins[0]], sg.specs[outs[0]]):
            continue
        if phase_mode == "recompute":
            fusible_gelus[("rc", _recomp_gid_of(bname), outs[0])] = bname
        else:
            fusible_gelus[("fwd", outs[0])] = bname

    # Index fusible swiglu(g, u) and swiglu_packed(gate_up) producers by (phase_group, output_y_name) for fused BF16 + Row-MX8.
    fusible_swiglus: dict[tuple[Any, ...], str] = {}
    for meta in block_meta:
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        if kind not in ("swiglu", "swiglu_packed") or phase_mode == "bwd_only":
            continue
        bname = meta["block_name"]
        ins, outs = meta["inputs"], meta["outputs"]
        if kind == "swiglu":
            ok_sw = _can_use_fast_swiglu_fwd_mx8(sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]])
        else:
            ok_sw = _can_use_fast_swiglu_packed_fwd_mx8(sg.specs[ins[0]], sg.specs[outs[0]])
        if not ok_sw:
            continue
        if phase_mode == "recompute":
            fusible_swiglus[("rc", _recomp_gid_of(bname), outs[0])] = bname
        else:
            fusible_swiglus[("fwd", outs[0])] = bname

    # Index fusible geglu(g, u) and geglu_packed(gate_up) producers by (phase_group, output_y_name) for fused BF16 + Row-MX8.
    fusible_geglus: dict[tuple[Any, ...], str] = {}
    for meta in block_meta:
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        if kind not in ("geglu", "geglu_packed") or phase_mode == "bwd_only":
            continue
        bname = meta["block_name"]
        ins, outs = meta["inputs"], meta["outputs"]
        if kind == "geglu":
            ok_ge = _can_use_fast_geglu_fwd_mx8(sg.specs[ins[0]], sg.specs[ins[1]], sg.specs[outs[0]])
        else:
            ok_ge = _can_use_fast_geglu_packed_fwd_mx8(sg.specs[ins[0]], sg.specs[outs[0]])
        if not ok_ge:
            continue
        if phase_mode == "recompute":
            fusible_geglus[("rc", _recomp_gid_of(bname), outs[0])] = bname
        else:
            fusible_geglus[("fwd", outs[0])] = bname

    predeclare_moe_scratches(st, block_meta)
    predeclare_nvfp4_scratches(st, block_meta)

    # Collect MXFP8 weight hoisting and shared-input forward/backward consumer groups.
    hoist_needs: dict[str, list[bool]] = {}  # w_name -> [need_fwd, need_dx]
    fwd_x_groups: dict[tuple[Any, ...], list[tuple[str, int, int]]] = {}
    bwd_x_groups: dict[tuple[Any, ...], list[tuple[str, int, int]]] = {}

    for meta in block_meta:
        kind = meta["kind"]
        phase_mode = meta.get("phase_mode", "both")
        bname = meta["block_name"]
        if kind in ("linear", "mxfp8_linear", "matmul"):
            if meta["bwd_inputs"]:
                dy_name = meta["bwd_inputs"][0]
                sdy = sg.specs[dy_name]
                sx_in = sg.specs[meta["inputs"][0]]
                target_dt = sx_in.dtype if sx_in.dtype in ("bfloat16", "float16") else "bfloat16"
                if kind == "mxfp8_linear":
                    # Native BF16 and FP16 inputs quantize directly to MXFP8 with zero extra cast.
                    if sdy.dtype not in ("bfloat16", "float16"):
                        _ensure_lowp_scratch(st, dy_name, target_dt)
                elif sdy.dtype != target_dt:
                    _ensure_lowp_scratch(st, dy_name, target_dt)
                if kind in ("linear", "mxfp8_linear") and meta["attrs"].get("has_bias"):
                    bt = meta.get("bwd_targets", ())
                    if len(bt) > 2 and bt[2] is not None:
                        sdb = sg.specs[bt[2]]
                        dy_m, dy_n = int(sdy.shape[0]), int(sdy.shape[1])
                        dx_t = bt[0] if len(bt) > 0 else None
                        dw_t = bt[1] if len(bt) > 1 else None
                        fuse_dualq_cs = (
                            kind == "mxfp8_linear"
                            and dx_t is not None
                            and dw_t is not None
                            and sdy.dtype in ("bfloat16", "float16")
                            and sdb.dtype in ("bfloat16", "float16", "float32")
                            and dy_m >= 32
                            and (dy_m % 32) == 0
                            and (dy_n % 128) == 0
                        )
                        pname = f"_cspart_{bname}"
                        if fuse_dualq_cs:
                            cs_m = dy_m // 32
                            csname = f"_mx8_dycs_{bname}"
                            sg.declare(csname, (cs_m, dy_n), "float32", persistent=False)
                            st.mx8_dualq_cs_scratches[bname] = csname
                            cs_rows = fast_colsum_gx(cs_m, dy_n, target=st.cache.target, num_sms=st.num_sms)
                        elif sdy.dtype in ("bfloat16", "float16", "float32") and sdb.dtype in ("bfloat16", "float16", "float32"):
                            cs_rows = fast_colsum_gx(dy_m, dy_n, target=st.cache.target, num_sms=st.num_sms)
                        else:
                            cs_rows = (dy_m + 3) // 4
                        sg.declare(pname, (cs_rows, dy_n), "float32", persistent=False)
                        st.colsum_part_scratches[bname] = pname

            # Wave-optimal Split-K dW partial scratch (BOTH BF16 and MXFP8!)
            if meta["bwd_outputs"]:
                bt = meta.get("bwd_targets", ())
                dw_n = bt[1] if len(bt) > 1 else None
                if dw_n is not None and sg.specs[dw_n].dtype == "float32":
                    if kind in ("linear", "mxfp8_linear"):
                        sx = sg.specs[meta["inputs"][0]]
                        sw = sg.specs[meta["inputs"][1]]
                        m_out, n_out, k_red = int(sw.shape[0]), int(sx.shape[1]), int(sx.shape[0])
                    else:
                        sa = sg.specs[meta["inputs"][0]]
                        sb = sg.specs[meta["inputs"][1]]
                        m_out, n_out, k_red = int(sa.shape[1]), int(sb.shape[1]), int(sa.shape[0])
                    align_mn = 16 if kind == "mxfp8_linear" else 8
                    if (m_out % align_mn) == 0 and (n_out % align_mn) == 0:
                        tm, tn, tk, cg = _dw_splitk_tile_config(kind, st.cache.target)
                        sk = _choose_dw_split_k(
                            m_out,
                            n_out,
                            k_red,
                            tile_m=tm,
                            tile_n=tn,
                            tile_k=tk,
                            target=st.cache.target,
                            cta_group=cg,
                            num_sms=st.num_sms,
                        )
                        if sk >= 2:
                            sk_n = f"_dwsk_{bname}"
                            sg.declare(sk_n, (sk, m_out, n_out), "float32", persistent=False)
                            st.dw_splitk_scratches[bname] = (sk_n, sk)

            if kind == "mxfp8_linear":
                x_n, w_n = meta["inputs"][0], meta["inputs"][1]
                sx, sw = sg.specs[x_n], sg.specs[w_n]
                m_dim, k_dim = int(sx.shape[0]), int(sx.shape[1])
                n_dim = int(sw.shape[0])
                bt = meta.get("bwd_targets", ())
                dx_n = bt[0] if (meta["bwd_outputs"] and len(bt) > 0) else None
                dw_n = bt[1] if (meta["bwd_outputs"] and len(bt) > 1) else None

                is_hoistable_w = bool(sw.persistent) and (w_n not in all_fwd_outputs)
                if is_hoistable_w:
                    need = hoist_needs.setdefault(w_n, [False, False])
                    if phase_mode != "bwd_only":
                        need[0] = True
                    if dx_n is not None:
                        need[1] = True
                else:
                    lw: dict[str, str] = {}
                    if phase_mode != "bwd_only":
                        wqr_n = f"_mx8_lw_qr_{bname}"
                        wsr_n = f"_mx8_lw_sr_{bname}"
                        sg.declare(wqr_n, (n_dim, k_dim), "uint8", persistent=False, pool="mx_codes")
                        sg.declare(
                            wsr_n,
                            (mx8_scale_buffer_bytes(n_dim, k_dim),),
                            "uint8",
                            persistent=False,
                            pool="mx_scales",
                        )
                        lw["qr"], lw["sr"] = wqr_n, wsr_n
                    if dx_n is not None:
                        wqc_n = f"_mx8_lw_qc_{bname}"
                        wsc_n = f"_mx8_lw_sc_{bname}"
                        sg.declare(wqc_n, (n_dim, k_dim), "uint8", persistent=False, pool="mx_codes")
                        sg.declare(
                            wsc_n,
                            (mx8_scale_buffer_bytes(k_dim, n_dim),),
                            "uint8",
                            persistent=False,
                            pool="mx_scales",
                        )
                        lw["qc"], lw["sc"] = wqc_n, wsc_n
                    if lw:
                        st.mx8_local_w_scratches[bname] = lw

                if phase_mode != "bwd_only":
                    fkey: tuple[Any, ...] = (
                        ("rc", _recomp_gid_of(bname), x_n) if phase_mode == "recompute" else ("fwd", x_n)
                    )
                    fwd_x_groups.setdefault(fkey, []).append((bname, m_dim, k_dim))

                if dw_n is not None:
                    bkey: tuple[Any, ...] = (
                        ("bwd_rc", _bwd_gid_of(bname), x_n)
                        if phase_mode == "bwd_only"
                        else ("bwd", meta.get("region"), x_n)
                    )
                    bwd_x_groups.setdefault(bkey, []).append((bname, m_dim, k_dim))

                if dx_n is not None or dw_n is not None:
                    dy_sc: dict[str, str] = {}
                    if dx_n is not None:
                        dyqr_n = f"_mx8_dy_qr_{bname}"
                        dysr_n = f"_mx8_dy_sr_{bname}"
                        sg.declare(dyqr_n, (m_dim, n_dim), "uint8", persistent=False, pool="mx_codes")
                        sg.declare(
                            dysr_n,
                            (mx8_scale_buffer_bytes(m_dim, n_dim),),
                            "uint8",
                            persistent=False,
                            pool="mx_scales",
                        )
                        dy_sc["qr"], dy_sc["sr"] = dyqr_n, dysr_n
                    if dw_n is not None:
                        dyqc_n = f"_mx8_dy_qc_{bname}"
                        dysc_n = f"_mx8_dy_sc_{bname}"
                        sg.declare(dyqc_n, (m_dim, n_dim), "uint8", persistent=False, pool="mx_codes")
                        sg.declare(
                            dysc_n,
                            (mx8_scale_buffer_bytes(n_dim, m_dim),),
                            "uint8",
                            persistent=False,
                            pool="mx_scales",
                        )
                        dy_sc["qc"], dy_sc["sc"] = dyqc_n, dysc_n
                    st.mx8_dy_scratches[bname] = dy_sc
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
                        gx = fast_norm_max_ctas(m_dim, target=st.cache.target, num_sms=st.num_sms)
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
        elif kind in ("layer_norm", "add_layer_norm"):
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
                has_bias = bool(meta["attrs"].get("has_bias"))
                dw_idx = 2 if kind == "add_layer_norm" else 1
                db_idx = 3 if kind == "add_layer_norm" else 2
                need_dw = len(bt) > dw_idx and bt[dw_idx] is not None
                need_db = has_bias and len(bt) > db_idx and bt[db_idx] is not None
                has_stats = bname in st.ln_stats_scratches
                if _can_use_fast_layernorm_bwd(sg, meta, has_stats):
                    gx = fast_norm_max_ctas(m_dim, target=st.cache.target, num_sms=st.num_sms)
                    if need_dw:
                        dpname = f"_dwpart_{bname}"
                        sg.declare(dpname, (gx, int(sx.shape[1])), "float32", persistent=False)
                        st.dwpart_scratches[bname] = dpname
                    if need_db:
                        bpname = f"_dbpart_{bname}"
                        sg.declare(bpname, (gx, int(sx.shape[1])), "float32", persistent=False)
                        st.dbpart_scratches[bname] = bpname
                else:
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
                if sx.dtype in ("bfloat16", "float16", "float32"):
                    cs_rows = fast_colsum_gx(rows, cols, target=st.cache.target, num_sms=st.num_sms)
                else:
                    cs_rows = (rows + 3) // 4
                sg.declare(pname, (cs_rows, cols), "float32", persistent=False)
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
                # Pad scratch seq dim to 128 (covers both SM12x q_block_size=64 and SM10x q_block_size=128
                # full-tile preprocess/main_bwd/postprocess writes and 512-byte TMA bulk loads for arbitrary T).
                t_pad = ((t_dim + 127) // 128) * 128
                sg.declare(lse2_n, (b_dim, hq_dim, t_pad), "float32", persistent=False)
                sg.declare(delta_n, (b_dim, hq_dim, t_pad), "float32", persistent=False)
                sg.declare(dqa_n, (b_dim, hq_dim, t_pad, d_dim), "float32", persistent=False)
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

    # Materialize hoisted persistent weight MX8 buffers (quantized ONCE per step before the op loop).
    # Dedicated `mx_w_codes` / `mx_w_scales` pools are strictly disjoint from transient activation
    # `mx_codes` / `mx_scales` so multi-microstep execution can hoist weight quantization once before
    # the micro-step loop without activations in micro-step i overwriting weights needed by i + 1.
    for w_n, (need_fwd, need_dx) in hoist_needs.items():
        sw = sg.specs[w_n]
        n_dim, k_dim = int(sw.shape[0]), int(sw.shape[1])
        info: dict[str, Any] = {"n": n_dim, "k": k_dim, "need_fwd": need_fwd, "need_dx": need_dx}
        if need_fwd:
            wqr_n = f"_mx8_w_qr_{w_n}"
            wsr_n = f"_mx8_w_sr_{w_n}"
            sg.declare(wqr_n, (n_dim, k_dim), "uint8", persistent=False, pool="mx_w_codes")
            sg.declare(wsr_n, (mx8_scale_buffer_bytes(n_dim, k_dim),), "uint8", persistent=False, pool="mx_w_scales")
            info["qr"], info["sr"] = wqr_n, wsr_n
        if need_dx:
            wqc_n = f"_mx8_w_qc_{w_n}"
            wsc_n = f"_mx8_w_sc_{w_n}"
            sg.declare(wqc_n, (n_dim, k_dim), "uint8", persistent=False, pool="mx_w_codes")
            sg.declare(wsc_n, (mx8_scale_buffer_bytes(k_dim, n_dim),), "uint8", persistent=False, pool="mx_w_scales")
            info["qc"], info["sc"] = wqc_n, wsc_n
        st.hoisted_weights[w_n] = info

    # Materialize shared-input forward (and recompute) row-MX8 buffers + fused Norm/GELU/SwiGLU->MX8 bindings.
    for grp_i, (fkey, consumers) in enumerate(fwd_x_groups.items()):
        m_dim, k_dim = consumers[0][1], consumers[0][2]
        xqr_n = f"_mx8_fx_qr_{grp_i}"
        xsr_n = f"_mx8_fx_sr_{grp_i}"
        sg.declare(xqr_n, (m_dim, k_dim), "uint8", persistent=False, pool="mx_codes")
        sg.declare(xsr_n, (mx8_scale_buffer_bytes(m_dim, k_dim),), "uint8", persistent=False, pool="mx_scales")
        norm_bname = fusible_norms.get(fkey)
        gelu_bname = None if norm_bname is not None else fusible_gelus.get(fkey)
        swiglu_bname = None if (norm_bname is not None or gelu_bname is not None) else fusible_swiglus.get(fkey)
        geglu_bname = (
            None
            if (norm_bname is not None or gelu_bname is not None or swiglu_bname is not None)
            else fusible_geglus.get(fkey)
        )
        if norm_bname is not None:
            st.norm_mx8_outputs[norm_bname] = (xqr_n, xsr_n)
            for cb, _, _ in consumers:
                st.mx8_fwd_x_plan[cb] = (xqr_n, xsr_n, False)
        elif gelu_bname is not None:
            st.gelu_mx8_outputs[gelu_bname] = (xqr_n, xsr_n)
            for cb, _, _ in consumers:
                st.mx8_fwd_x_plan[cb] = (xqr_n, xsr_n, False)
        elif swiglu_bname is not None:
            st.swiglu_mx8_outputs[swiglu_bname] = (xqr_n, xsr_n)
            for cb, _, _ in consumers:
                st.mx8_fwd_x_plan[cb] = (xqr_n, xsr_n, False)
        elif geglu_bname is not None:
            st.geglu_mx8_outputs[geglu_bname] = (xqr_n, xsr_n)
            for cb, _, _ in consumers:
                st.mx8_fwd_x_plan[cb] = (xqr_n, xsr_n, False)
        else:
            # Forward runs in list order (first consumer produces); recompute runs in reverse order (last produces).
            prod_bn = consumers[-1][0] if fkey[0] == "rc" else consumers[0][0]
            for cb, _, _ in consumers:
                st.mx8_fwd_x_plan[cb] = (xqr_n, xsr_n, cb == prod_bn)

    # Materialize shared-input backward column-MX8 buffers (last consumer in forward order executes FIRST in backward).
    for grp_i, (_bkey, consumers) in enumerate(bwd_x_groups.items()):
        m_dim, k_dim = consumers[0][1], consumers[0][2]
        xqc_n = f"_mx8_bx_qc_{grp_i}"
        xsc_n = f"_mx8_bx_sc_{grp_i}"
        sg.declare(xqc_n, (m_dim, k_dim), "uint8", persistent=False, pool="mx_codes")
        sg.declare(xsc_n, (mx8_scale_buffer_bytes(k_dim, m_dim),), "uint8", persistent=False, pool="mx_scales")
        prod_bn = consumers[-1][0]
        for cb, _, _ in consumers:
            st.mx8_bwd_x_plan[cb] = (xqc_n, xsc_n, cb == prod_bn)


def _emit_hoisted_weight_blocks(st: _GpuLowerState, *, plan_only: bool = False) -> None:
    """Emit ONE leading ``_quant_w_<w>`` block per hoisted persistent weight before the op loop."""
    use_pdl = bool(st.enable_pdl)
    for w_n, info in st.hoisted_weights.items():
        n_dim, k_dim = int(info["n"]), int(info["k"])
        dt_w = st.sg.specs[w_n].dtype
        need_fwd = bool(info["need_fwd"])
        need_dx = bool(info["need_dx"])
        if need_fwd and need_dx:
            wqr_n, wsr_n, wqc_n, wsc_n = info["qr"], info["sr"], info["qc"], info["sc"]
            outs: tuple[str, ...] = (wqr_n, wsr_n, wqc_n, wsc_n)
            if plan_only:
                fn: Any = _plan_noop
            else:
                kq = _make_dual_quantize(st.cache, n_dim, k_dim, dt_in=dt_w, pdl=use_pdl)
                z_sr = (k_dim % 128) != 0
                z_sc = (n_dim % 128) != 0

                def _qw_dual(
                    ctx,
                    _w=w_n,
                    _qr=wqr_n,
                    _sr=wsr_n,
                    _qc=wqc_n,
                    _sc=wsc_n,
                    _zsr=z_sr,
                    _zsc=z_sc,
                    _k=kq,
                ):
                    if _zsr:
                        ctx[_sr].fill_(0)
                    if _zsc:
                        ctx[_sc].fill_(0)
                    _k(x=ctx[_w], qr=ctx[_qr], qr_sf=ctx[_sr], qc=ctx[_qc], qc_sf=ctx[_sc])

                fn = _qw_dual
        elif need_fwd:
            wqr_n, wsr_n = info["qr"], info["sr"]
            outs = (wqr_n, wsr_n)
            if plan_only:
                fn = _plan_noop
            else:
                kq = _make_qrows(st.cache, n_dim, k_dim, dt_in=dt_w, pdl=use_pdl)
                z_sr = (k_dim % 128) != 0

                def _qw_rows(ctx, _w=w_n, _qr=wqr_n, _sr=wsr_n, _zsr=z_sr, _k=kq):
                    if _zsr:
                        ctx[_sr].fill_(0)
                    _k(x=ctx[_w], q=ctx[_qr], q_sf=ctx[_sr])

                fn = _qw_rows
        elif need_dx:
            wqc_n, wsc_n = info["qc"], info["sc"]
            outs = (wqc_n, wsc_n)
            if plan_only:
                fn = _plan_noop
            else:
                kq = _make_qcols(st.cache, n_dim, k_dim, dt_in=dt_w, pdl=use_pdl)
                z_sc = (n_dim % 128) != 0

                def _qw_cols(ctx, _w=w_n, _qc=wqc_n, _sc=wsc_n, _zsc=z_sc, _k=kq):
                    if _zsc:
                        ctx[_sc].fill_(0)
                    _k(x=ctx[_w], q=ctx[_qc], q_sf=ctx[_sc])

                fn = _qw_cols
        else:
            continue

        st.sg.add_block(
            Block(
                name=f"_quant_w_{w_n}",
                inputs=(w_n,),
                outputs=outs,
                saved=(),
                bwd_inputs=(),
                bwd_outputs=(),
                forward_fn=fn,
                backward_fn=None,
                kind="mx8_quant_w",
                region="mx8_weight_quant",
            )
        )

    emit_hoisted_nvfp4_weight_blocks(st, plan_only=plan_only)


def _emit_hoisted_weight_blocks_plan(st: _GpuLowerState) -> None:
    """Zero-compile mirror of ``_emit_hoisted_weight_blocks`` for exact CPU slab planning."""
    _emit_hoisted_weight_blocks(st, plan_only=True)


def _add_lowered_block(
    st: _GpuLowerState,
    meta: dict[str, Any],
    fwd_fn: Any,
    bwd_fn: Any,
    saved: tuple[str, ...],
    extra_fwd_writes: list[str],
    extra_bwd_writes: list[str],
) -> None:
    sg = st.sg
    bname = meta["block_name"]
    kind = meta["kind"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    reg_name = meta.get("region")
    extra_fwd_reads = tuple(st.extra_fwd_reads.get(bname, ()))
    extra_bwd_reads = tuple(st.extra_bwd_reads.get(bname, ()))
    fwd_ins = tuple(dict.fromkeys((*ins, *extra_fwd_reads)))
    fwd_outs = tuple(dict.fromkeys((*outs, *extra_fwd_writes)))
    bwd_ins_full = tuple(dict.fromkeys((*bwd_ins, *extra_bwd_reads)))
    bwd_outs_full = tuple(dict.fromkeys((*bwd_outs, *extra_bwd_writes)))

    if phase_mode == "recompute":
        sg.add_block(
            Block(
                name=bname,
                inputs=(),
                outputs=(),
                saved=(),
                bwd_inputs=fwd_ins,
                bwd_outputs=fwd_outs,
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
                bwd_inputs=bwd_ins_full,
                bwd_outputs=bwd_outs_full,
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
                inputs=fwd_ins,
                outputs=fwd_outs,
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
                inputs=fwd_ins,
                outputs=fwd_outs,
                saved=saved,
                bwd_inputs=bwd_ins_full,
                bwd_outputs=bwd_outs_full,
                forward_fn=fwd_fn,
                backward_fn=bwd_fn,
                kind=kind,
                region=reg_name,
            )
        )


def plan_step_gpu_slabs(
    step,
    *,
    target: str | None = None,
    num_sms: int | None = None,
    enable_pdl: bool = False,
    attn_nondet_dq: bool = False,
    attn_fwd_cta_group: int | None = None,
    attn_bwd_persistent: bool | None = None,
) -> tuple[StepGraph, SlabPlan]:
    """Pure-CPU, zero-compile GPU-lowered static slab planner matching ``compile_step_gpu`` byte-for-byte.

    Declares every GPU-lowered transient scratch (``_lce_buf``, FA4 ``_attn_dqa``/``_attn_lse``/
    ``_attn_sem``, MXFP8 ``_mx8_*`` codes & scales, Split-K ``_dwsk_*``, norm/colsum partials,
    BF16 grad casts, SSD/conv1d workspaces), applies GPU reshape view aliasing, and runs G3
    liveness slab packing without compiling kernels or creating a CUDA context.
    """
    cache = _KernelCache(target=target, allow_spill=False)
    sg = StepGraph(name=f"{step.name}_gpu")
    for tname, sp in step.step_graph.specs.items():
        sg.declare(tname, sp.shape, sp.dtype, persistent=sp.persistent, align=sp.align, pool=sp.pool)

    st = _GpuLowerState(
        sg=sg,
        cache=cache,
        device="cpu",
        precompile_only=True,
        enable_pdl=bool(enable_pdl),
        num_sms=num_sms,
        attn_nondet_dq=bool(attn_nondet_dq),
        attn_fwd_cta_group=attn_fwd_cta_group,
        attn_bwd_persistent=attn_bwd_persistent,
        plan_only=True,
    )
    _predeclare_scratches(st, step.block_meta)
    _emit_hoisted_weight_blocks(st, plan_only=True)

    for meta in step.block_meta:
        has_fwd, has_bwd, saved, extra_fwd_writes, extra_bwd_writes = describe_op_gpu_io(st, meta)
        _add_lowered_block(
            st,
            meta,
            _plan_noop if has_fwd else None,
            _plan_noop if has_bwd else None,
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    return sg, sg.plan_slabs()


def _parallel_precompile_step(
    step,
    *,
    target: str | None,
    allow_spill: bool,
    enable_pdl: bool,
    attn_nondet_dq: bool,
    attn_fwd_cta_group: int | None,
    attn_bwd_persistent: bool | None,
    precompile_only: bool,
    micro_steps: int,
) -> tuple[dict[tuple[Any, ...], Any], dict[str, tuple[tuple[int, ...], str]]]:
    """Collect all unique CPU compile jobs in ``step`` and execute them in parallel.

    Populates process-wide PTX cubin caches (``_CUBIN_MEM_CACHE`` & ``@cached_cubin``),
    DSL ``@kernel`` caches (``_GLOBAL_AUTOGRAD_KERNEL_CACHE``), and Attention AOT caches
    strictly on CPU (zero CUDA driver calls from worker threads), while keeping the
    subsequent sequential ``StepGraph`` block assembly and ``SlabPlan`` 100% deterministic.
    """
    collect_cache = _KernelCache(target=target, allow_spill=allow_spill)
    collect_cache._collect_queue = {}
    collect_sg = StepGraph(name=f"{step.name}_gpu_collect")
    for tname, sp in step.step_graph.specs.items():
        collect_sg.declare(tname, sp.shape, sp.dtype, persistent=sp.persistent, align=sp.align, pool=sp.pool)

    queue = _CompileQueue()
    collect_st = _GpuLowerState(
        sg=collect_sg,
        cache=collect_cache,
        device="cpu",
        precompile_only=True,
        enable_pdl=bool(enable_pdl),
        attn_nondet_dq=bool(attn_nondet_dq),
        attn_fwd_cta_group=attn_fwd_cta_group,
        attn_bwd_persistent=attn_bwd_persistent,
        compile_queue=queue,
    )
    _predeclare_scratches(collect_st, step.block_meta)
    _emit_hoisted_weight_blocks(collect_st)
    for meta in step.block_meta:
        lower_op_to_gpu(collect_st, meta)

    grad_specs = {
        wn: (tuple(int(x) for x in collect_sg.specs[f"d_{wn}"].shape), str(collect_sg.specs[f"d_{wn}"].dtype))
        for wn in step.wrt_names
    }

    fallback_accum_tasks: list[Any] = []
    warm_mt_acc = False
    eff_target_ms = ""
    use_pdl_ms = False
    if precompile_only and int(micro_steps) > 1:
        eff_target_ms = str(resolve_target(target))
        use_pdl_ms = _target_supports_pdl(eff_target_ms)
        _, ptx_loss = generate_loss_accum_f32_ptx(eff_target_ms, pdl=use_pdl_ms)
        queue.add_ptx_spec(ptx_loss, eff_target_ms, allow_spill=allow_spill, lint=True)
        can_mt_acc = len(grad_specs) > 0 and all(
            dt_g in ("float32", "bfloat16") for _gsh, dt_g in grad_specs.values()
        )
        if can_mt_acc:
            _, ptx_acc = generate_mt_grad_accum_f32_ptx(eff_target_ms, pdl=use_pdl_ms)
            _, ptx_sc = generate_mt_grad_scale_f32_ptx(eff_target_ms, pdl=use_pdl_ms)
            queue.add_ptx_spec(ptx_acc, eff_target_ms, allow_spill=allow_spill, lint=True)
            queue.add_ptx_spec(ptx_sc, eff_target_ms, allow_spill=allow_spill, lint=True)
            warm_mt_acc = True
        else:
            seen_acc: set[tuple[str, bool]] = set()
            seen_scale: set[bool] = set()
            for _wn, (gsh, dt_g) in grad_specs.items():
                narrow = (int(gsh[-1]) % 4) != 0
                if (dt_g, narrow) not in seen_acc:
                    seen_acc.add((dt_g, narrow))
                    fallback_accum_tasks.append(
                        lambda _dt=dt_g, _n=narrow: _make_accum_add_kernel(
                            {}, dt_g=_dt, narrow=_n, target=target, allow_spill=allow_spill
                        )
                    )
                if narrow not in seen_scale:
                    seen_scale.add(narrow)
                    fallback_accum_tasks.append(
                        lambda _n=narrow: _make_accum_scale_kernel(
                            {}, narrow=_n, target=target, allow_spill=allow_spill
                        )
                    )

    workers = max(1, int(_cpu_budget.max_workers()))

    # Stage 1: Raw PTX specs via compile_ptx_batch (deduplicated & parallelized across ptxas processes)
    if queue.ptx_specs:
        compile_ptx_batch(queue.ptx_specs, max_workers=workers)

    # Stage 2: Deduplicated @cached_cubin wrappers, DSL @kernel AOT builds, and Attention fwd AOT builds
    _attn_fwd_tag = object()
    precompiled_attn: dict[tuple[Any, ...], Any] = {}
    work_items: list[Any] = []
    for fn in queue.ptx_tasks.values():
        work_items.append(fn)
    for k, prog in collect_cache._collect_queue.items():
        work_items.append(lambda _k=k, _p=prog: collect_cache.compile_collected_entry(_k, _p))
    for vkey, fn in queue.attn_fwd_tasks.items():

        def _run_attn_fwd(_vk=vkey, _fn=fn, _tag=_attn_fwd_tag):
            res = _fn()
            return (_tag, _vk, res)

        work_items.append(_run_attn_fwd)
    work_items.extend(fallback_accum_tasks)

    if work_items:
        n_par = min(workers, len(work_items))
        if n_par <= 1:
            for item in work_items:
                res = item()
                if isinstance(res, tuple) and len(res) == 3 and res[0] is _attn_fwd_tag:
                    precompiled_attn[res[1]] = res[2]
        else:
            with ThreadPoolExecutor(max_workers=n_par) as pool:
                futs = [pool.submit(item) for item in work_items]
                for fut in futs:
                    res = fut.result()
                    if isinstance(res, tuple) and len(res) == 3 and res[0] is _attn_fwd_tag:
                        precompiled_attn[res[1]] = res[2]

    # Stage 3: Attention backward AOT builds (each already fans out up to 3 stage subprocesses internally)
    if queue.attn_bwd_tasks:
        bwd_items = list(queue.attn_bwd_tasks.values())
        n_bwd = max(1, min(len(bwd_items), max(1, workers // 3)))

        def _run_attn_bwd(pair: tuple[tuple[Any, ...], dict[str, Any]]) -> None:
            vkey, kw = pair
            attn_fn = precompiled_attn[vkey]
            attn_fn._ensure_bwd(**kw, load_objects=False)

        if n_bwd <= 1:
            for pair in bwd_items:
                _run_attn_bwd(pair)
        else:
            with ThreadPoolExecutor(max_workers=n_bwd) as pool:
                futs = [pool.submit(_run_attn_bwd, pair) for pair in bwd_items]
                for fut in futs:
                    fut.result()

    # Warm @lru_cache wrappers for micro_steps > 1 helpers from _CUBIN_MEM_CACHE (0 extra ptxas spawns)
    if precompile_only and int(micro_steps) > 1:
        compile_loss_accum_f32_cubin(eff_target_ms, pdl=use_pdl_ms, allow_spill=allow_spill)
        if warm_mt_acc:
            compile_mt_grad_accum_f32_cubin(eff_target_ms, pdl=use_pdl_ms, allow_spill=allow_spill)
            compile_mt_grad_scale_f32_cubin(eff_target_ms, pdl=use_pdl_ms, allow_spill=allow_spill)

    return precompiled_attn, grad_specs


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
    enable_pdl: bool = False,
    attn_nondet_dq: bool = False,
    attn_fwd_cta_group: int | None = None,
    attn_bwd_persistent: bool | None = None,
) -> Any:
    """Compile every op in ``step`` into cached Sleek ``@kernel``s and bind into ``StepGraphRunner``."""
    import sleek

    # Pass 1: Collect unique CPU compile tasks across the entire step and compile in parallel.
    precompiled_attn, grad_specs = _parallel_precompile_step(
        step,
        target=target,
        allow_spill=allow_spill,
        enable_pdl=bool(enable_pdl),
        attn_nondet_dq=bool(attn_nondet_dq),
        attn_fwd_cta_group=attn_fwd_cta_group,
        attn_bwd_persistent=attn_bwd_persistent,
        precompile_only=precompile_only,
        micro_steps=micro_steps,
    )
    if precompile_only:
        return grad_specs

    # Pass 2: Deterministic sequential StepGraph assembly, main-thread CUDA module loading, and slab packing.
    cache = _KernelCache(target=target, allow_spill=allow_spill)
    sg = StepGraph(name=f"{step.name}_gpu")

    for tname, sp in step.step_graph.specs.items():
        sg.declare(tname, sp.shape, sp.dtype, persistent=sp.persistent, align=sp.align, pool=sp.pool)

    st = _GpuLowerState(
        sg=sg,
        cache=cache,
        device=device,
        precompile_only=False,
        enable_pdl=bool(enable_pdl),
        attn_nondet_dq=bool(attn_nondet_dq),
        attn_fwd_cta_group=attn_fwd_cta_group,
        attn_bwd_persistent=attn_bwd_persistent,
        precompiled_attn=precompiled_attn,
    )
    _predeclare_scratches(st, step.block_meta)

    pers_map = dict(persistent or {})
    for tname, sp in sg.specs.items():
        if sp.persistent and tname not in pers_map:
            pers_map[tname] = sleek.zeros(
                *sp.shape,
                dtype=_sleek_dt(sp.dtype),
                device=device,
                locality_domain=locality_domain,
            )

    _emit_hoisted_weight_blocks(st)

    for meta in step.block_meta:
        fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes = lower_op_to_gpu(st, meta)
        _add_lowered_block(st, meta, fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes)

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
