# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers and scratch pre-declarations for zero-sync MoE autograd ops."""

from collections.abc import Callable, Sequence
from typing import Any

from ...ptx import (
    compile_ptx_to_cubin,
    get_native_kernel,
    resolve_stream,
    resolve_target,
    supports_pdl,
)
from .._gpu_kernels import _KernelCache, _make_cast_2d
from .._kernels._moe import (
    _MOE_FLOAT_DTYPES,
    moe_b_hist,
    moe_block_hist_ptx,
    moe_block_x,
    moe_gather_ptx,
    moe_hist_reduce_counts_ptx,
    moe_lb_bwd_ptx,
    moe_lb_reduce_ptx,
    moe_lb_row_dot_ptx,
    moe_permute_bwd_ptx,
    moe_router_topk_bwd_ptx,
    moe_router_topk_fwd_ptx,
    moe_scan_offsets_ptx,
    moe_scatter_perm_ptx,
    moe_unpermute_bwd_dw_ptx,
    moe_unpermute_bwd_dy_ptx,
    moe_unpermute_fwd_ptx,
    moe_vec_elems,
)
from ._common import _GpuLowerState, _plan_noop


def _check_gpu_float_dt(dt: str, name: str, op_name: str) -> str:
    if dt not in _MOE_FLOAT_DTYPES:
        raise TypeError(f"GPU {op_name} expects {name} in {_MOE_FLOAT_DTYPES}, got {dt!r}")
    return dt


def _compile_or_load_moe_kernel(st: _GpuLowerState, key: tuple[Any, ...], ptx_fn):
    tgt = str(resolve_target(st.cache.target))
    kname, ptx_src = ptx_fn(tgt)
    cache_key = ("moe_ptx", *key, tgt)
    if st.enqueue_ptx_spec(ptx_src, tgt, lint=True):
        st.set_cache_entry(cache_key, None)
        return None
    if st.precompile_only:
        compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        st.set_cache_entry(cache_key, None)
        return None

    def _compile() -> bytes:
        cubin, _ = compile_ptx_to_cubin(ptx_src, target=tgt, allow_spill=st.cache.allow_spill, lint=True)
        return cubin

    nk = get_native_kernel("autograd_moe", (*key, tgt), kname, _compile)
    st.set_cache_entry(cache_key, nk)
    return nk


def _make_grouped_bf16(cache: _KernelCache, mode: str, *, pdl: bool = False):
    """Compile (cached) dynamic-shape ``ex.grouped_matmul(..., precision='bf16')`` kernel."""
    use_pdl = bool(pdl)

    def _build():
        from ...dsl import BF16, dims, ex, kernel

        R, C = dims(R=None, C=None)
        pins = [({"grouped_gemm.pdl": True}, "native PDL")] if use_pdl else ()
        pdl_tag = "_pdl" if use_pdl else ""

        @kernel(name=f"ag_grouped_bf16_{mode}{pdl_tag}", pins=pins)
        def fn(a: BF16[R, C]):
            return {"y": BF16(ex.grouped_matmul(a, mode=mode, precision="bf16"))}

        return fn

    return cache.get_or_compile(("grouped_bf16", mode, use_pdl), _build)


def _lb_src_block_name(meta: dict[str, Any]) -> str:
    bname = meta["block_name"]
    if meta.get("phase_mode", "both") == "bwd_only":
        return str(meta.get("recompute_block_name") or meta.get("fwd_block_name") or bname)
    return str(bname)


def predeclare_moe_scratches(
    st: _GpuLowerState,
    op: dict[str, Any] | Sequence[dict[str, Any]],
) -> None:
    """Declare transient scratches for MoE ops (idempotent across planning and lowering).

    Accepts either a single block metadata dict ``op`` (called per op inside ``_predeclare_scratches``)
    or a sequence of metadata dicts.
    """
    if not isinstance(op, dict):
        for item in op:
            predeclare_moe_scratches(st, item)
        return

    kind = op.get("kind")
    if kind not in ("grouped_linear", "moe_permute", "moe_load_balance_loss"):
        return

    bname = str(op["block_name"])
    phase_mode = op.get("phase_mode", "both")
    sg = st.sg

    if kind == "grouped_linear":
        if op.get("bwd_inputs") and op.get("bwd_outputs"):
            bt = op.get("bwd_targets", ())
            dx_n = bt[0] if len(bt) > 0 else None
            dw_n = bt[1] if len(bt) > 1 else None
            if dx_n is not None or dw_n is not None:
                dy_n = op["bwd_inputs"][0]
                if sg.specs[dy_n].dtype != "bfloat16":
                    st.ensure_bf16_scratch(dy_n)
            if dx_n is not None and sg.specs[dx_n].dtype != "bfloat16":
                st.decl(f"{bname}__dx_bf16", sg.specs[dx_n].shape, "bfloat16")
            if dw_n is not None and sg.specs[dw_n].dtype != "bfloat16":
                sw = sg.specs[op["inputs"][1]]
                e_dim, n_dim, k_dim = int(sw.shape[0]), int(sw.shape[1]), int(sw.shape[2])
                st.decl(f"{bname}__dw_bf16", (e_dim * n_dim, k_dim), "bfloat16")
    elif kind == "moe_permute":
        if phase_mode != "bwd_only":
            s_ids = sg.specs[op["inputs"][1]]
            tk = int(s_ids.shape[0]) * int(s_ids.shape[1])
            e_dim = int(op["attrs"]["num_experts"])
            st.decl(f"{bname}__block_hist", (moe_b_hist(tk), e_dim), "int32")
    elif kind == "moe_load_balance_loss":
        s_lg = sg.specs[op["inputs"][0]]
        s_ids = sg.specs[op["inputs"][1]]
        t_dim, e_dim = int(s_lg.shape[0]), int(s_lg.shape[1])
        tk = t_dim * int(s_ids.shape[1])
        src_bn = _lb_src_block_name(op)
        st.decl(f"{src_bn}__lb_counts", (e_dim,), "int32")
        if phase_mode != "bwd_only":
            st.decl(f"{bname}__lb_hist", (moe_b_hist(tk), e_dim), "int32")
            st.decl(f"{bname}__lb_row_dot", (t_dim,), "float32")


def _lower_moe_router_topk(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)
    saved = (ins[0], outs[1]) if has_bwd else ()
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), saved, [], []

    lg_n = ins[0]
    has_bias = bool(attrs.get("has_bias", False))
    bias_n = ins[1] if has_bias else None
    w_out, ids_out = outs[0], outs[1]

    s_lg = st.sg.specs[lg_n]
    s_w = st.sg.specs[w_out]
    s_ids = st.sg.specs[ids_out]
    lg_dt = _check_gpu_float_dt(s_lg.dtype, "logits", "moe_router_topk")
    if bias_n is not None and st.sg.specs[bias_n].dtype != "float32":
        raise TypeError(f"GPU moe_router_topk expects float32 score_bias, got {st.sg.specs[bias_n].dtype!r}")
    if s_w.dtype != "float32":
        raise TypeError(f"GPU moe_router_topk expects float32 topk_weights, got {s_w.dtype!r}")
    if s_ids.dtype != "int32":
        raise TypeError(f"GPU moe_router_topk expects int32 topk_ids, got {s_ids.dtype!r}")

    t_dim, e_dim = int(s_lg.shape[0]), int(s_lg.shape[1])
    k_dim = int(attrs["top_k"])
    routing = str(attrs.get("routing", "softmax"))
    norm_topk = bool(attrs.get("norm_topk_prob", True))
    rscale = float(attrs.get("route_scale", 1.0))
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)
    gx = (t_dim + 3) // 4

    fwd_fn = None
    if has_fwd:
        nk_f = _compile_or_load_moe_kernel(
            st,
            ("router_topk_fwd", lg_dt, routing, norm_topk, use_pdl),
            lambda t, _dt=lg_dt, _rt=routing, _nm=norm_topk, _p=use_pdl: moe_router_topk_fwd_ptx(
                t, in_dtype=_dt, routing=_rt, norm_topk_prob=_nm, pdl=_p
            ),
        )

        def _frouter(
            ctx,
            _lg=lg_n,
            _b=bias_n,
            _wo=w_out,
            _io=ids_out,
            _gx=gx,
            _T=t_dim,
            _E=e_dim,
            _K=k_dim,
            _rs=rscale,
            _nk=nk_f,
            _pdl=use_pdl,
        ):
            _nk.launch(
                grid=(_gx, 1, 1),
                block=(128, 1, 1),
                args=[
                    ctx[_lg],
                    ctx[_b] if _b is not None else ("u64", 0),
                    ctx[_wo],
                    ctx[_io],
                    ("u32", _T),
                    ("u32", _E),
                    ("u32", _K),
                    ("f32", _rs),
                ],
                stream=resolve_stream(ref=ctx[_lg]),
                pdl=_pdl,
            )

        fwd_fn = _frouter

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dw_in = bwd_ins[0]
        if st.sg.specs[dw_in].dtype != "float32":
            raise TypeError(f"GPU moe_router_topk bwd expects float32 d_topk_weights, got {st.sg.specs[dw_in].dtype!r}")
        dlg_dt = _check_gpu_float_dt(st.sg.specs[dx_n].dtype, "d_logits", "moe_router_topk")
        nk_b = _compile_or_load_moe_kernel(
            st,
            ("router_topk_bwd", lg_dt, dlg_dt, routing, norm_topk, use_pdl),
            lambda t, _ldt=lg_dt, _ddt=dlg_dt, _rt=routing, _nm=norm_topk, _p=use_pdl: moe_router_topk_bwd_ptx(
                t, logits_dtype=_ldt, dlogits_dtype=_ddt, routing=_rt, norm_topk_prob=_nm, pdl=_p
            ),
        )

        def _brouter(
            ctx,
            _lg=lg_n,
            _io=ids_out,
            _dw=dw_in,
            _dlg=dx_n,
            _gx=gx,
            _T=t_dim,
            _E=e_dim,
            _K=k_dim,
            _rs=rscale,
            _nk=nk_b,
            _pdl=use_pdl,
        ):
            _nk.launch(
                grid=(_gx, 1, 1),
                block=(128, 1, 1),
                args=[
                    ctx[_lg],
                    ctx[_io],
                    ctx[_dw],
                    ctx[_dlg],
                    ("u32", _T),
                    ("u32", _E),
                    ("u32", _K),
                    ("f32", _rs),
                ],
                stream=resolve_stream(ref=ctx[_lg]),
                pdl=_pdl,
            )

        bwd_fn = _brouter

    return fwd_fn, bwd_fn, saved, [], []


def _lower_moe_load_balance_loss(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = str(meta["block_name"])
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    lg_n, ids_n = ins[0], ins[1]
    out_n = outs[0]
    s_lg = st.sg.specs[lg_n]
    s_ids = st.sg.specs[ids_n]
    t_dim, e_dim = int(s_lg.shape[0]), int(s_lg.shape[1])
    k_dim = int(s_ids.shape[1])
    tk = t_dim * k_dim
    b_hist = moe_b_hist(tk)

    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)

    src_bn = _lb_src_block_name(meta)
    counts_n = f"{src_bn}__lb_counts"
    hist_n = f"{bname}__lb_hist"
    row_dot_n = f"{bname}__lb_row_dot"

    extra_fwd_writes: list[str] = []
    if has_fwd:
        st.decl(hist_n, (b_hist, e_dim), "int32")
        st.decl(row_dot_n, (t_dim,), "float32")
        st.decl(counts_n, (e_dim,), "int32")
        extra_fwd_writes.extend([hist_n, row_dot_n, counts_n])
    if has_bwd:
        st.decl(counts_n, (e_dim,), "int32")

    saved = (lg_n, counts_n) if has_bwd else ()
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), saved, extra_fwd_writes, []

    lg_dt = _check_gpu_float_dt(s_lg.dtype, "logits", "moe_load_balance_loss")
    if s_ids.dtype != "int32":
        raise TypeError(f"GPU moe_load_balance_loss expects int32 topk_ids, got {s_ids.dtype!r}")
    routing = str(attrs.get("routing", "softmax"))
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)
    gx_rows = (t_dim + 3) // 4

    fwd_fn = None
    if has_fwd:
        nk_hist = _compile_or_load_moe_kernel(
            st,
            ("block_hist", use_pdl),
            lambda t, _p=use_pdl: moe_block_hist_ptx(t, pdl=_p),
        )
        nk_cnt = _compile_or_load_moe_kernel(
            st,
            ("hist_reduce_counts", use_pdl),
            lambda t, _p=use_pdl: moe_hist_reduce_counts_ptx(t, pdl=_p),
        )
        nk_dot = _compile_or_load_moe_kernel(
            st,
            ("lb_row_dot", lg_dt, routing, use_pdl),
            lambda t, _dt=lg_dt, _rt=routing, _p=use_pdl: moe_lb_row_dot_ptx(t, in_dtype=_dt, routing=_rt, pdl=_p),
        )
        nk_red = _compile_or_load_moe_kernel(
            st,
            ("lb_reduce", use_pdl),
            lambda t, _p=use_pdl: moe_lb_reduce_ptx(t, pdl=_p),
        )
        inv_tk = 1.0 / float(tk)
        e_over_t = float(e_dim) / float(t_dim)

        def _flb(
            ctx,
            _lg=lg_n,
            _ids=ids_n,
            _hist=hist_n,
            _cnt=counts_n,
            _rdot=row_dot_n,
            _out=out_n,
            _bh=b_hist,
            _tk=tk,
            _T=t_dim,
            _E=e_dim,
            _gx=gx_rows,
            _inv_tk=inv_tk,
            _sc=e_over_t,
            _nkh=nk_hist,
            _nkc=nk_cnt,
            _nkd=nk_dot,
            _nkr=nk_red,
            _pdl=use_pdl,
        ):
            s = resolve_stream(ref=ctx[_lg])
            _nkh.launch(
                grid=(_bh, 1, 1),
                block=(32, 1, 1),
                args=[ctx[_ids], ctx[_hist], ("u32", _tk), ("u32", _E)],
                stream=s,
                pdl=_pdl,
            )
            _nkc.launch(
                grid=(1, 1, 1),
                block=(512, 1, 1),
                args=[ctx[_hist], ctx[_cnt], ("u32", _bh), ("u32", _E)],
                stream=s,
                pdl=_pdl,
            )
            _nkd.launch(
                grid=(_gx, 1, 1),
                block=(128, 1, 1),
                args=[ctx[_lg], ctx[_cnt], ctx[_rdot], ("u32", _T), ("u32", _E), ("f32", _inv_tk)],
                stream=s,
                pdl=_pdl,
            )
            _nkr.launch(
                grid=(1, 1, 1),
                block=(256, 1, 1),
                args=[ctx[_rdot], ctx[_out], ("u32", _T), ("f32", _sc)],
                stream=s,
                pdl=_pdl,
            )

        fwd_fn = _flb

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dloss_n = bwd_ins[0]
        if st.sg.specs[dloss_n].dtype != "float32":
            raise TypeError(f"GPU moe_load_balance_loss bwd expects float32 d_loss, got {st.sg.specs[dloss_n].dtype!r}")
        dlg_dt = _check_gpu_float_dt(st.sg.specs[dx_n].dtype, "d_logits", "moe_load_balance_loss")
        nk_b = _compile_or_load_moe_kernel(
            st,
            ("lb_bwd", lg_dt, dlg_dt, routing, use_pdl),
            lambda t, _ldt=lg_dt, _ddt=dlg_dt, _rt=routing, _p=use_pdl: moe_lb_bwd_ptx(
                t, logits_dtype=_ldt, dlogits_dtype=_ddt, routing=_rt, pdl=_p
            ),
        )
        coef = (float(e_dim) / float(t_dim)) / float(tk)

        def _blb(
            ctx,
            _lg=lg_n,
            _cnt=counts_n,
            _dl=dloss_n,
            _dlg=dx_n,
            _gx=gx_rows,
            _T=t_dim,
            _E=e_dim,
            _coef=coef,
            _nk=nk_b,
            _pdl=use_pdl,
        ):
            _nk.launch(
                grid=(_gx, 1, 1),
                block=(128, 1, 1),
                args=[ctx[_lg], ctx[_cnt], ctx[_dl], ctx[_dlg], ("u32", _T), ("u32", _E), ("f32", _coef)],
                stream=resolve_stream(ref=ctx[_lg]),
                pdl=_pdl,
            )

        bwd_fn = _blb

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, []


def _lower_moe_permute(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = str(meta["block_name"])
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    x_n, ids_n = ins[0], ins[1]
    xp_out, off_out, perm_out, inv_out = outs[0], outs[1], outs[2], outs[3]
    sx = st.sg.specs[x_n]
    s_ids = st.sg.specs[ids_n]
    t_dim, d_dim = int(sx.shape[0]), int(sx.shape[1])
    k_dim = int(s_ids.shape[1])
    e_dim = int(attrs["num_experts"])
    tk = t_dim * k_dim
    b_hist = moe_b_hist(tk)

    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)

    hist_n = f"{bname}__block_hist"
    extra_fwd_writes: list[str] = []
    if has_fwd:
        st.decl(hist_n, (b_hist, e_dim), "int32")
        extra_fwd_writes.append(hist_n)

    saved = (inv_out,) if has_bwd else ()
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), saved, extra_fwd_writes, []

    x_dt = _check_gpu_float_dt(sx.dtype, "x", "moe_permute")
    if s_ids.dtype != "int32":
        raise TypeError(f"GPU moe_permute expects int32 topk_ids, got {s_ids.dtype!r}")
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        nk_hist = _compile_or_load_moe_kernel(
            st,
            ("block_hist", use_pdl),
            lambda t, _p=use_pdl: moe_block_hist_ptx(t, pdl=_p),
        )
        nk_scan = _compile_or_load_moe_kernel(
            st,
            ("scan_offsets", use_pdl),
            lambda t, _p=use_pdl: moe_scan_offsets_ptx(t, pdl=_p),
        )
        nk_scat = _compile_or_load_moe_kernel(
            st,
            ("scatter_perm", use_pdl),
            lambda t, _p=use_pdl: moe_scatter_perm_ptx(t, pdl=_p),
        )
        v128_div = 4 if x_dt == "float32" else 8
        use_v128 = (d_dim % v128_div) == 0
        nk_gath = _compile_or_load_moe_kernel(
            st,
            ("gather", x_dt, use_v128, use_pdl),
            lambda t, _dt=x_dt, _v=use_v128, _p=use_pdl: moe_gather_ptx(t, dtype=_dt, vec128=_v, pdl=_p),
        )
        work_d = (d_dim // v128_div) if use_v128 else d_dim
        bx_g = moe_block_x(work_d)
        gy_g = (work_d + bx_g - 1) // bx_g

        def _fperm(
            ctx,
            _x=x_n,
            _ids=ids_n,
            _hist=hist_n,
            _xp=xp_out,
            _off=off_out,
            _perm=perm_out,
            _inv=inv_out,
            _bh=b_hist,
            _tk=tk,
            _E=e_dim,
            _D=d_dim,
            _K=k_dim,
            _bxg=bx_g,
            _gyg=gy_g,
            _nkh=nk_hist,
            _nks=nk_scan,
            _nkp=nk_scat,
            _nkg=nk_gath,
            _pdl=use_pdl,
        ):
            s = resolve_stream(ref=ctx[_x])
            _nkh.launch(
                grid=(_bh, 1, 1),
                block=(32, 1, 1),
                args=[ctx[_ids], ctx[_hist], ("u32", _tk), ("u32", _E)],
                stream=s,
                pdl=_pdl,
            )
            _nks.launch(
                grid=(1, 1, 1),
                block=(512, 1, 1),
                args=[ctx[_hist], ctx[_off], ("u32", _bh), ("u32", _E)],
                stream=s,
                pdl=_pdl,
            )
            _nkp.launch(
                grid=(_bh, 1, 1),
                block=(32, 1, 1),
                args=[ctx[_ids], ctx[_hist], ctx[_perm], ctx[_inv], ("u32", _tk), ("u32", _E)],
                stream=s,
                pdl=_pdl,
            )
            _nkg.launch(
                grid=(_tk, _gyg, 1),
                block=(_bxg, 1, 1),
                args=[ctx[_x], ctx[_perm], ctx[_xp], ("u32", _D), ("u32", _K)],
                stream=s,
                pdl=_pdl,
            )

        fwd_fn = _fperm

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dy_n = bwd_ins[0]
        dy_dt = _check_gpu_float_dt(st.sg.specs[dy_n].dtype, "d_x_perm", "moe_permute")
        dx_dt = _check_gpu_float_dt(st.sg.specs[dx_n].dtype, "d_x", "moe_permute")
        vec_b = moe_vec_elems(d_dim, dy_dt, dx_dt)
        nk_b = _compile_or_load_moe_kernel(
            st,
            ("permute_bwd", dy_dt, dx_dt, vec_b, use_pdl),
            lambda t, _di=dy_dt, _do=dx_dt, _v=vec_b, _p=use_pdl: moe_permute_bwd_ptx(
                t, in_dtype=_di, out_dtype=_do, vec_elems=_v, pdl=_p
            ),
        )
        work_b = d_dim // vec_b
        bx_b = moe_block_x(work_b)
        gy_b = (work_b + bx_b - 1) // bx_b

        def _bperm(
            ctx,
            _dy=dy_n,
            _inv=inv_out,
            _dx=dx_n,
            _T=t_dim,
            _D=d_dim,
            _K=k_dim,
            _bx=bx_b,
            _gy=gy_b,
            _nk=nk_b,
            _pdl=use_pdl,
        ):
            _nk.launch(
                grid=(_T, _gy, 1),
                block=(_bx, 1, 1),
                args=[ctx[_dy], ctx[_inv], ctx[_dx], ("u32", _D), ("u32", _K)],
                stream=resolve_stream(ref=ctx[_dy]),
                pdl=_pdl,
            )

        bwd_fn = _bperm

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, []


def _lower_moe_unpermute(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())

    yp_n, w_n, perm_n, inv_n = ins[0], ins[1], ins[2], ins[3]
    out_n = outs[0]
    syp = st.sg.specs[yp_n]
    sw = st.sg.specs[w_n]
    so = st.sg.specs[out_n]
    tk, d_dim = int(syp.shape[0]), int(syp.shape[1])
    t_dim, k_dim = int(sw.shape[0]), int(sw.shape[1])

    has_fwd = phase_mode != "bwd_only"
    dyp_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    has_bwd = bool(bwd_outs and (dyp_n is not None or dw_n is not None))

    if has_bwd:
        saved_list: list[str] = []
        if dyp_n is not None:
            saved_list.extend((w_n, perm_n))
        if dw_n is not None:
            saved_list.extend((yp_n, inv_n))
        saved = tuple(dict.fromkeys(saved_list))
    else:
        saved = ()

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), saved, [], []

    yp_dt = _check_gpu_float_dt(syp.dtype, "y_perm", "moe_unpermute")
    out_dt = _check_gpu_float_dt(so.dtype, "out", "moe_unpermute")
    if sw.dtype != "float32":
        raise TypeError(f"GPU moe_unpermute expects float32 topk_weights, got {sw.dtype!r}")
    if st.sg.specs[perm_n].dtype != "int32" or st.sg.specs[inv_n].dtype != "int32":
        raise TypeError(
            f"GPU moe_unpermute expects int32 perm/inv_perm, "
            f"got {st.sg.specs[perm_n].dtype!r}, {st.sg.specs[inv_n].dtype!r}"
        )
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        vec_f = moe_vec_elems(d_dim, yp_dt, out_dt)
        nk_f = _compile_or_load_moe_kernel(
            st,
            ("unpermute_fwd", yp_dt, out_dt, vec_f, use_pdl),
            lambda t, _di=yp_dt, _do=out_dt, _v=vec_f, _p=use_pdl: moe_unpermute_fwd_ptx(
                t, in_dtype=_di, out_dtype=_do, vec_elems=_v, pdl=_p
            ),
        )
        work_f = d_dim // vec_f
        bx_f = moe_block_x(work_f)
        gy_f = (work_f + bx_f - 1) // bx_f

        def _funperm(
            ctx,
            _yp=yp_n,
            _w=w_n,
            _inv=inv_n,
            _o=out_n,
            _T=t_dim,
            _D=d_dim,
            _K=k_dim,
            _bx=bx_f,
            _gy=gy_f,
            _nk=nk_f,
            _pdl=use_pdl,
        ):
            _nk.launch(
                grid=(_T, _gy, 1),
                block=(_bx, 1, 1),
                args=[ctx[_yp], ctx[_w], ctx[_inv], ctx[_o], ("u32", _D), ("u32", _K)],
                stream=resolve_stream(ref=ctx[_yp]),
                pdl=_pdl,
            )

        fwd_fn = _funperm

    bwd_fn = None
    if has_bwd:
        dout_n = bwd_ins[0]
        dout_dt = _check_gpu_float_dt(st.sg.specs[dout_n].dtype, "d_out", "moe_unpermute")
        nk_dy = None
        bx_dy = gy_dy = 0
        if dyp_n is not None:
            dyp_dt = _check_gpu_float_dt(st.sg.specs[dyp_n].dtype, "d_y_perm", "moe_unpermute")
            vec_dy = moe_vec_elems(d_dim, dout_dt, dyp_dt)
            nk_dy = _compile_or_load_moe_kernel(
                st,
                ("unpermute_bwd_dy", dout_dt, dyp_dt, vec_dy, use_pdl),
                lambda t, _di=dout_dt, _do=dyp_dt, _v=vec_dy, _p=use_pdl: moe_unpermute_bwd_dy_ptx(
                    t, dout_dtype=_di, dyp_dtype=_do, vec_elems=_v, pdl=_p
                ),
            )
            work_dy = d_dim // vec_dy
            bx_dy = moe_block_x(work_dy)
            gy_dy = (work_dy + bx_dy - 1) // bx_dy

        nk_dw = None
        gx_dw = 0
        if dw_n is not None:
            if st.sg.specs[dw_n].dtype != "float32":
                raise TypeError(f"GPU moe_unpermute bwd expects float32 d_w, got {st.sg.specs[dw_n].dtype!r}")
            vec_dw = 4 if (d_dim % 4) == 0 else 1
            nk_dw = _compile_or_load_moe_kernel(
                st,
                ("unpermute_bwd_dw", dout_dt, yp_dt, vec_dw, use_pdl),
                lambda t, _dd=dout_dt, _dy=yp_dt, _v=vec_dw, _p=use_pdl: moe_unpermute_bwd_dw_ptx(
                    t, dout_dtype=_dd, y_dtype=_dy, vec_elems=_v, pdl=_p
                ),
            )
            gx_dw = (tk + 3) // 4

        def _bunperm(
            ctx,
            _do=dout_n,
            _yp=yp_n,
            _w=w_n,
            _perm=perm_n,
            _inv=inv_n,
            _dyp=dyp_n,
            _dw=dw_n,
            _tk=tk,
            _D=d_dim,
            _K=k_dim,
            _bxdy=bx_dy,
            _gydy=gy_dy,
            _gxdw=gx_dw,
            _nkdy=nk_dy,
            _nkdw=nk_dw,
            _pdl=use_pdl,
        ):
            s = resolve_stream(ref=ctx[_do])
            if _dyp is not None:
                _nkdy.launch(
                    grid=(_tk, _gydy, 1),
                    block=(_bxdy, 1, 1),
                    args=[ctx[_do], ctx[_w], ctx[_perm], ctx[_dyp], ("u32", _D), ("u32", _K)],
                    stream=s,
                    pdl=_pdl,
                )
            if _dw is not None:
                _nkdw.launch(
                    grid=(_gxdw, 1, 1),
                    block=(128, 1, 1),
                    args=[ctx[_do], ctx[_yp], ctx[_inv], ctx[_dw], ("u32", _tk), ("u32", _D), ("u32", _K)],
                    stream=s,
                    pdl=_pdl,
                )

        bwd_fn = _bunperm

    return fwd_fn, bwd_fn, saved, [], []


def _lower_grouped_linear(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = str(meta["block_name"])
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())

    x_n, w_n, off_n = ins[0], ins[1], ins[2]
    y_n = outs[0]
    sx = st.sg.specs[x_n]
    sw = st.sg.specs[w_n]
    soff = st.sg.specs[off_n]
    tk, k_dim = int(sx.shape[0]), int(sx.shape[1])
    e_dim, n_dim = int(sw.shape[0]), int(sw.shape[1])
    en_dim = e_dim * n_dim

    has_fwd = phase_mode != "bwd_only"
    dy_n = bwd_ins[0] if bwd_outs else None
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    has_bwd = bool(bwd_outs and (dx_n is not None or dw_n is not None))

    extra_bwd_writes: list[str] = []
    dy_bf16: str | None = None
    dx_bf16: str | None = None
    dw_bf16: str | None = None
    if has_bwd:
        assert dy_n is not None
        if st.sg.specs[dy_n].dtype != "bfloat16":
            dy_bf16 = st.ensure_bf16_scratch(dy_n)
            extra_bwd_writes.append(dy_bf16)
        else:
            dy_bf16 = dy_n
        if dx_n is not None and st.sg.specs[dx_n].dtype != "bfloat16":
            dx_bf16 = st.decl(f"{bname}__dx_bf16", (tk, k_dim), "bfloat16")
            extra_bwd_writes.append(dx_bf16)
        if dw_n is not None and st.sg.specs[dw_n].dtype != "bfloat16":
            dw_bf16 = st.decl(f"{bname}__dw_bf16", (en_dim, k_dim), "bfloat16")
            extra_bwd_writes.append(dw_bf16)

    if has_bwd:
        saved_list = [off_n]
        if dx_n is not None:
            saved_list.append(w_n)
        if dw_n is not None:
            saved_list.append(x_n)
        saved = tuple(dict.fromkeys(saved_list))
    else:
        saved = ()

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), saved, [], extra_bwd_writes

    if sx.dtype != "bfloat16" or sw.dtype != "bfloat16":
        raise TypeError(
            f"GPU grouped_linear expects bfloat16 x and weight, got {sx.dtype!r}, {sw.dtype!r}"
        )
    if soff.dtype != "int32":
        raise TypeError(f"GPU grouped_linear expects int32 offsets, got {soff.dtype!r}")

    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        k_fwd = _make_grouped_bf16(st.cache, "var_m", pdl=use_pdl)

        def _fgrp(ctx, _x=x_n, _w=w_n, _off=off_n, _y=y_n, _en=en_dim, _k=k_dim, _kf=k_fwd):
            _kf(a=ctx[_x], b=ctx[_w].view(_en, _k), offsets=ctx[_off], y=ctx[_y])

        fwd_fn = _fgrp

    bwd_fn = None
    if has_bwd:
        assert dy_n is not None and dy_bf16 is not None
        cast_dy = (
            _make_cast_2d(st.cache, st.sg.specs[dy_n].dtype, "bfloat16", tk, n_dim, pdl=use_pdl)
            if dy_bf16 != dy_n
            else None
        )
        k_dgrad = _make_grouped_bf16(st.cache, "var_m_nn", pdl=use_pdl) if dx_n is not None else None
        cast_dx = (
            _make_cast_2d(st.cache, "bfloat16", st.sg.specs[dx_n].dtype, tk, k_dim, pdl=use_pdl)
            if (dx_n is not None and dx_bf16 is not None)
            else None
        )
        k_wgrad = _make_grouped_bf16(st.cache, "var_k", pdl=use_pdl) if dw_n is not None else None
        cast_dw = (
            _make_cast_2d(st.cache, "bfloat16", st.sg.specs[dw_n].dtype, en_dim, k_dim, pdl=use_pdl)
            if (dw_n is not None and dw_bf16 is not None)
            else None
        )

        def _bgrp(
            ctx,
            _x=x_n,
            _w=w_n,
            _off=off_n,
            _dy=dy_n,
            _dy16=dy_bf16,
            _cdy=cast_dy,
            _dx=dx_n,
            _dx16=dx_bf16,
            _kdx=k_dgrad,
            _cdx=cast_dx,
            _dw=dw_n,
            _dw16=dw_bf16,
            _kdw=k_wgrad,
            _cdw=cast_dw,
            _en=en_dim,
            _k=k_dim,
        ):
            if _cdy is not None:
                _cdy(x=ctx[_dy], y=ctx[_dy16])
            dy_src = ctx[_dy16]
            if _dx is not None:
                dx_dst = ctx[_dx16] if _dx16 is not None else ctx[_dx]
                _kdx(a=dy_src, b=ctx[_w].view(_en, _k), offsets=ctx[_off], y=dx_dst)
                if _cdx is not None:
                    _cdx(x=dx_dst, y=ctx[_dx])
            if _dw is not None:
                dw_dst = ctx[_dw16] if _dw16 is not None else ctx[_dw].view(_en, _k)
                _kdw(a=dy_src, b=ctx[_x], offsets=ctx[_off], y=dw_dst)
                if _cdw is not None:
                    _cdw(x=dw_dst, y=ctx[_dw].view(_en, _k))

        bwd_fn = _bgrp

    return fwd_fn, bwd_fn, saved, [], extra_bwd_writes


LOWER_MOE_DISPATCH: dict[str, Callable[..., Any]] = {
    "moe_router_topk": _lower_moe_router_topk,
    "moe_load_balance_loss": _lower_moe_load_balance_loss,
    "moe_permute": _lower_moe_permute,
    "moe_unpermute": _lower_moe_unpermute,
    "grouped_linear": _lower_grouped_linear,
}

__all__ = [
    "LOWER_MOE_DISPATCH",
    "_lower_grouped_linear",
    "_lower_moe_load_balance_loss",
    "_lower_moe_permute",
    "_lower_moe_router_topk",
    "_lower_moe_unpermute",
    "predeclare_moe_scratches",
]
