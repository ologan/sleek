# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers for reductions, softmax, cross-entropy, chunked LCE/logprobs, and MSE loss."""
from __future__ import annotations

import math
from typing import Any

from ...ptx import resolve_target
from .._fast_norms import (
    compile_xent_bwd_vec4_cubin,
    get_fast_xent_bwd_vec4_kernel,
    launch_fast_colsum_2d,
    launch_fast_xent_bwd_vec4,
)
from .._gpu_kernels import (
    _make_broadcast_scalar,
    _make_colsum_2d,
    _make_dense_gemm,
    _make_mse_bwd,
    _make_mse_fwd_row,
    _make_softmax_bwd,
    _make_softmax_fwd,
    _make_sum_row_1d,
    _make_xent_bwd,
    _make_xent_fwd,
    _to_2d,
)
from ._common import _GpuLowerState, _orig_name, _plan_noop
from .linear import _prepare_fast_colsum


def _lower_sum_all(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sx = st.sg.specs[ins[0]]
    rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
    cols = int(sx.shape[-1])
    has_fwd = phase_mode != "bwd_only"

    extra_fwd_writes: list[str] = []
    if has_fwd and rows > 1:
        extra_fwd_writes.extend([st.sum_col_scratches[bname], st.colsum_part_scratches[bname]])

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if bwd_outs else None), meta["saved"], extra_fwd_writes, []

    fwd_fn = None
    if has_fwd:
        if rows > 1:
            cname = st.sum_col_scratches[bname]
            pname = st.colsum_part_scratches[bname]
            k_row = _make_sum_row_1d(st.cache, "float32", cols, scale_fac=1.0)
            if sx.dtype in ("bfloat16", "float16", "float32"):
                use_pdl = bool(st.enable_pdl)
                cs_gx, nk_csp, nk_csr = _prepare_fast_colsum(st, rows, cols, sx.dtype, "float32", use_pdl)
                cs_gx = max(1, min(cs_gx, int(st.sg.specs[pname].shape[0])))

                def _fsum(
                    ctx,
                    _x=ins[0],
                    _c=cname,
                    _p=pname,
                    _o=outs[0],
                    _kr=k_row,
                    _rows=rows,
                    _cols=cols,
                    _csgx=cs_gx,
                    _nkcsp=nk_csp,
                    _nkcsr=nk_csr,
                    _dtin=sx.dtype,
                    _pdl=use_pdl,
                ):
                    launch_fast_colsum_2d(
                        _to_2d(ctx[_x]),
                        ctx[_c],
                        ctx[_p],
                        m=_rows,
                        n=_cols,
                        gx=_csgx,
                        nk_part=_nkcsp,
                        nk_red=_nkcsr,
                        dt_in=_dtin,
                        dt_out="float32",
                        pdl=_pdl,
                    )
                    _kr(x=_to_2d(ctx[_c]), y=ctx[_o])

            else:
                k_col = _make_colsum_2d(st.cache, sx.dtype, "float32", rows, cols)

                def _fsum(ctx, _x=ins[0], _c=cname, _p=pname, _o=outs[0], _kc=k_col, _kr=k_row):
                    _kc(x=_to_2d(ctx[_x]), s=ctx[_c], s_part=ctx[_p])
                    _kr(x=_to_2d(ctx[_c]), y=ctx[_o])

            fwd_fn = _fsum
        else:
            k_row = _make_sum_row_1d(st.cache, sx.dtype, cols, scale_fac=1.0)

            def _fsum1(ctx, _x=ins[0], _o=outs[0], _kr=k_row):
                _kr(x=_to_2d(ctx[_x]), y=ctx[_o])

            fwd_fn = _fsum1

    bwd_fn = None
    if bwd_outs:
        dy_n, dx_n = bwd_ins[0], bwd_targets[0]
        k_bc = _make_broadcast_scalar(st.cache, st.sg.specs[dx_n].dtype, rows, cols, pdl=bool(st.enable_pdl))

        def _bsum(ctx, _dy=dy_n, _dx=dx_n, _k=k_bc):
            d2 = _to_2d(ctx[_dx])
            _k(ref=d2, s=ctx[_dy], dx=d2)

        bwd_fn = _bsum
    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []


def _lower_softmax(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    xn = ins[0]
    sp_x, sp_o = st.sg.specs[xn], st.sg.specs[outs[0]]
    ax = int(meta["attrs"].get("axis", len(sp_x.shape) - 1))
    has_fwd = phase_mode != "bwd_only"
    saved = (outs[0],) if bwd_outs else meta["saved"]
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), saved, [], []
    if ax != len(sp_x.shape) - 1:
        raise NotImplementedError(f"GPU softmax requires last axis ({len(sp_x.shape) - 1}), got axis={ax}")

    rows = int(math.prod(sp_x.shape[:-1])) if len(sp_x.shape) > 1 else 1
    cols = int(sp_x.shape[-1])

    fwd_fn = None
    if has_fwd:
        k_sf = _make_softmax_fwd(st.cache, sp_x.dtype, sp_o.dtype, rows, cols)

        def _fsm(ctx, _x=xn, _o=outs[0], _k=k_sf):
            _k(x=_to_2d(ctx[_x]), y=_to_2d(ctx[_o]))

        fwd_fn = _fsm

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dy_n = bwd_ins[0]
        k_sb = _make_softmax_bwd(st.cache, sp_o.dtype, st.sg.specs[dy_n].dtype, st.sg.specs[dx_n].dtype, rows, cols)

        def _bsm(ctx, _y=outs[0], _dy=dy_n, _dx=dx_n, _k=k_sb):
            _k(y=_to_2d(ctx[_y]), dy=_to_2d(ctx[_dy]), dx=_to_2d(ctx[_dx]))

        bwd_fn = _bsm
    return fwd_fn, bwd_fn, saved, [], []


def _lower_cross_entropy(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sl, st_t = st.sg.specs[ins[0]], st.sg.specs[ins[1]]
    m, v = int(sl.shape[0]), int(sl.shape[1])
    inv_m = 1.0 / float(m)
    lse_n = st.xent_lse_scratches.get(bname)
    has_fwd = phase_mode != "bwd_only"
    save_lse = (lse_n is not None) and has_fwd

    extra_fwd_writes: list[str] = []
    rname = st.xent_row_scratches[bname] if has_fwd else None
    if has_fwd:
        assert rname is not None
        extra_fwd_writes.append(rname)
        if save_lse and lse_n is not None:
            extra_fwd_writes.append(lse_n)

    saved = meta["saved"]
    use_lse = lse_n is not None
    if bwd_outs and use_lse and lse_n is not None:
        saved = tuple(dict.fromkeys((*saved, lse_n)))

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if bwd_outs else None), saved, extra_fwd_writes, []

    fwd_fn = None
    if has_fwd:
        assert rname is not None
        k_xfwd = _make_xent_fwd(st.cache, sl.dtype, st_t.dtype, m, v, save_lse=save_lse, pdl=bool(st.enable_pdl))
        k_xmean = _make_sum_row_1d(st.cache, "float32", m, scale_fac=inv_m)
        if save_lse:

            def _fxent(ctx, _lg=ins[0], _tg=ins[1], _rl=rname, _lse=lse_n, _o=outs[0], _kf=k_xfwd, _km=k_xmean):
                _kf(logits=ctx[_lg], targets=ctx[_tg], row_loss=ctx[_rl], lse=ctx[_lse])
                _km(x=_to_2d(ctx[_rl]), y=ctx[_o])
        else:

            def _fxent(ctx, _lg=ins[0], _tg=ins[1], _rl=rname, _o=outs[0], _kf=k_xfwd, _km=k_xmean):
                _kf(logits=ctx[_lg], targets=ctx[_tg], row_loss=ctx[_rl])
                _km(x=_to_2d(ctx[_rl]), y=ctx[_o])

        fwd_fn = _fxent

    bwd_fn = None
    if bwd_outs:
        dy_n, dx_n = bwd_ins[0], bwd_targets[0]
        if dx_n is None:
            raise NotImplementedError("GPU cross_entropy backward expects wrt logits")
        dt_dx = st.sg.specs[dx_n].dtype
        if (
            use_lse
            and sl.dtype in ("bfloat16", "float16")
            and dt_dx in ("bfloat16", "float16", "float32")
            and st_t.dtype in ("int32", "int64")
            and (v % 4) == 0
        ):
            assert lse_n is not None
            tgt = str(resolve_target(st.cache.target))
            if st.enqueue_ptx_task(
                ("xent_bwd_vec4", tgt, st_t.dtype, dt_dx, sl.dtype, st.cache.allow_spill),
                lambda _t=tgt, _dt=st_t.dtype, _sp=st.cache.allow_spill, _ddx=dt_dx, _dlg=sl.dtype: (
                    compile_xent_bwd_vec4_cubin(_t, _dt, _sp, _ddx, _dlg)
                ),
            ):
                nk_xbwd = None
            elif st.precompile_only:
                compile_xent_bwd_vec4_cubin(tgt, st_t.dtype, st.cache.allow_spill, dt_dx, sl.dtype)
                nk_xbwd = None
            else:
                nk_xbwd = get_fast_xent_bwd_vec4_kernel(
                    st.cache.target, st_t.dtype, st.cache.allow_spill, dt_dx=dt_dx, dt_logits=sl.dtype
                )
            st.set_cache_entry(("xent_bwd_lse", "fast_vec4", sl.dtype, st_t.dtype, dt_dx), nk_xbwd)

            def _bxent_fast(
                ctx,
                _lg=ins[0],
                _tg=ins[1],
                _lse=lse_n,
                _dy=dy_n,
                _dx=dx_n,
                _m=m,
                _v=v,
                _im=inv_m,
                _nk=nk_xbwd,
            ):
                launch_fast_xent_bwd_vec4(_nk, ctx[_lg], ctx[_tg], ctx[_lse], ctx[_dy], ctx[_dx], m=_m, v=_v, inv_m=_im)

            bwd_fn = _bxent_fast
            return fwd_fn, bwd_fn, saved, extra_fwd_writes, []
        k_xbwd = _make_xent_bwd(
            st.cache,
            sl.dtype,
            st_t.dtype,
            st.sg.specs[dx_n].dtype,
            m,
            v,
            use_saved_lse=use_lse,
            pdl=(bool(st.enable_pdl) if use_lse else False),
        )
        if use_lse:

            def _bxent(ctx, _lg=ins[0], _tg=ins[1], _lse=lse_n, _dy=dy_n, _dx=dx_n, _im=inv_m, _k=k_xbwd):
                _k(logits=ctx[_lg], targets=ctx[_tg], lse=ctx[_lse], d_loss=ctx[_dy], inv_m=_im, dx=ctx[_dx])
        else:

            def _bxent(ctx, _lg=ins[0], _tg=ins[1], _dy=dy_n, _dx=dx_n, _im=inv_m, _k=k_xbwd):
                _k(logits=ctx[_lg], targets=ctx[_tg], d_loss=ctx[_dy], inv_m=_im, dx=ctx[_dx])

        bwd_fn = _bxent
    return fwd_fn, bwd_fn, saved, extra_fwd_writes, []


def _lower_linear_cross_entropy(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    from .._linear_xent import (
        choose_chunk_size,
        chunk_spans,
        compile_chunk_xent_bwd_cubin,
        compile_chunk_xent_fwd_cubin,
        compile_xent_reduce_mean_cubin,
        get_chunk_xent_kernels,
        run_linear_cross_entropy_bwd,
        run_linear_cross_entropy_fwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    hn, wn, tn = ins[0], ins[1], ins[2]
    sh, sw, stg = st.sg.specs[hn], st.sg.specs[wn], st.sg.specs[tn]
    m, d = int(sh.shape[0]), int(sh.shape[1])
    v = int(sw.shape[0])
    bc = choose_chunk_size(m, v, attrs.get("chunk_size", "auto"))
    recompute_logits = bool(attrs.get("recompute_logits", True))
    has_fwd = phase_mode != "bwd_only"

    # Static-slab scratch declarations:
    # - recompute_logits=True (default) or forward-only eval: chunked [B_c, V] BF16 scratch.
    # - recompute_logits=False with backward active: [M, V] BF16 slab saved from fwd -> bwd
    #   and overwritten in-place with d_logits so backward skips the logit GEMM completely.
    src_bn = (
        (meta.get("recompute_block_name") or meta.get("fwd_block_name") or bname)
        if phase_mode == "bwd_only"
        else bname
    )
    save_full_logits = (not recompute_logits) and (bool(bwd_outs) or phase_mode in ("recompute", "bwd_only"))
    lse_n = f"_lce_lse_{src_bn}"
    iv_n = f"_lce_iv_{src_bn}"
    buf_n = f"_lce_buf_{src_bn}" if save_full_logits else f"_lce_buf_{bname}"
    rl_n = f"_lce_rl_{bname}"
    val_n = f"_lce_val_{bname}"
    buf_dt = sh.dtype if sh.dtype in ("bfloat16", "float16") else "bfloat16"
    st.decl(buf_n, (m if save_full_logits else bc, v), buf_dt)
    extra_fwd_writes: list[str] = []
    if has_fwd:
        st.decl(rl_n, (m,), "float32")
        st.decl(val_n, (m,), "float32")
        st.decl(lse_n, (m,), "float32")
        st.decl(iv_n, (1,), "float32")
        extra_fwd_writes.extend([buf_n, rl_n, val_n, lse_n, iv_n])

    saved = (
        tuple(dict.fromkeys((*meta["saved"], lse_n, iv_n, buf_n)))
        if save_full_logits
        else tuple(dict.fromkeys((*meta["saved"], lse_n, iv_n)))
    )
    extra_bwd_writes: list[str] = [buf_n] if bwd_outs else []

    if plan_only:
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if bwd_outs else None),
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    if sh.dtype not in ("bfloat16", "float16") or sw.dtype != sh.dtype:
        raise TypeError(
            f"GPU linear_cross_entropy expects matching bfloat16/float16 hidden/weight, got {sh.dtype}, {sw.dtype}"
        )
    vv_raw = attrs.get("valid_vocab", None)
    vv = v if vv_raw is None else int(vv_raw)
    spans = chunk_spans(m, bc)
    ign = int(attrs.get("ignore_index", -100))
    eps_ls = float(attrs.get("label_smoothing", 0.0))
    zl = float(attrs.get("z_loss", 0.0))
    sc = float(attrs.get("softcap", 0.0))
    use_pdl = bool(st.enable_pdl)

    need_fwd_gemm = has_fwd or (not save_full_logits)
    k_fwd_gemm = (
        _make_dense_gemm(st.cache, sh.dtype, sh.dtype, "K", "K", bc, v, d, name_tag="lce_fwd", pdl=use_pdl)
        if need_fwd_gemm
        else None
    )
    tgt = str(resolve_target(st.cache.target))
    if st.enqueue_ptx_task(
        ("chunk_xent_fwd", tgt, stg.dtype, sh.dtype, st.cache.allow_spill),
        lambda _t=tgt, _dt=stg.dtype, _dlg=sh.dtype, _sp=st.cache.allow_spill: compile_chunk_xent_fwd_cubin(
            _t, _dt, _sp, _dlg
        ),
    ):
        st.enqueue_ptx_task(
            ("xent_reduce_mean", tgt, st.cache.allow_spill),
            lambda _t=tgt, _sp=st.cache.allow_spill: compile_xent_reduce_mean_cubin(_t, _sp),
        )
        st.enqueue_ptx_task(
            ("chunk_xent_bwd", tgt, stg.dtype, sh.dtype, st.cache.allow_spill),
            lambda _t=tgt, _dt=stg.dtype, _dlg=sh.dtype, _sp=st.cache.allow_spill: compile_chunk_xent_bwd_cubin(
                _t, _dt, _sp, _dlg
            ),
        )
        nk_fwd = nk_red = nk_bwd = None
    elif st.precompile_only:
        compile_chunk_xent_fwd_cubin(tgt, stg.dtype, st.cache.allow_spill, sh.dtype)
        compile_xent_reduce_mean_cubin(tgt, st.cache.allow_spill)
        compile_chunk_xent_bwd_cubin(tgt, stg.dtype, st.cache.allow_spill, sh.dtype)
        nk_fwd = nk_red = nk_bwd = None
    else:
        nk_fwd, nk_red, nk_bwd = get_chunk_xent_kernels(
            st.cache.target, stg.dtype, st.cache.allow_spill, dt_logits=sh.dtype
        )

    fwd_fn = None
    if has_fwd:

        def _flce(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _rl=rl_n,
            _val=val_n,
            _lse=lse_n,
            _iv=iv_n,
            _o=outs[0],
            _spans=spans,
            _v=v,
            _vv=vv,
            _ign=ign,
            _ls=eps_ls,
            _zl=zl,
            _sc=sc,
            _recomp=(not save_full_logits),
            _pdl=use_pdl,
            _kg=k_fwd_gemm,
            _nkf=nk_fwd,
            _nkr=nk_red,
        ):
            run_linear_cross_entropy_fwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                row_loss=ctx[_rl],
                valid=ctx[_val],
                lse=ctx[_lse],
                loss_out=ctx[_o],
                inv_valid=ctx[_iv],
                k_fwd_gemm=_kg,
                nk_fwd=_nkf,
                nk_red=_nkr,
                spans=_spans,
                vocab_size=_v,
                valid_vocab=_vv,
                ignore_index=_ign,
                label_smoothing=_ls,
                z_loss=_zl,
                softcap=_sc,
                recompute_logits=_recomp,
                pdl=_pdl,
            )

        fwd_fn = _flce

    bwd_fn = None
    if bwd_outs:
        dy_n = bwd_ins[0]
        dh_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        k_dh = (
            _make_dense_gemm(
                st.cache, sh.dtype, st.sg.specs[dh_n].dtype, "K", "N", bc, d, v, name_tag="lce_dh", pdl=use_pdl
            )
            if dh_n is not None
            else None
        )
        k_dw = (
            _make_dense_gemm(
                st.cache,
                sh.dtype,
                st.sg.specs[dw_n].dtype,
                "M",
                "N",
                v,
                d,
                bc,
                name_tag="lce_dw",
                accum=False,
                pdl=use_pdl,
            )
            if dw_n is not None
            else None
        )
        k_dw_acc = (
            _make_dense_gemm(
                st.cache,
                sh.dtype,
                st.sg.specs[dw_n].dtype,
                "M",
                "N",
                v,
                d,
                bc,
                name_tag="lce_dw",
                accum=True,
                pdl=use_pdl,
            )
            if (dw_n is not None and len(spans) > 1)
            else None
        )

        def _blce(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _lse=lse_n,
            _iv=iv_n,
            _dy=dy_n,
            _dh=dh_n,
            _dw=dw_n,
            _spans=spans,
            _v=v,
            _vv=vv,
            _ign=ign,
            _ls=eps_ls,
            _zl=zl,
            _sc=sc,
            _recomp=(not save_full_logits),
            _pdl=use_pdl,
            _kg=(None if save_full_logits else k_fwd_gemm),
            _nkb=nk_bwd,
            _kdh=k_dh,
            _kdw=k_dw,
            _kdw_acc=k_dw_acc,
        ):
            run_linear_cross_entropy_bwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                lse=ctx[_lse],
                inv_valid=ctx[_iv],
                d_loss=ctx[_dy],
                d_hidden=(ctx[_dh] if _dh is not None else None),
                d_weight=(ctx[_dw] if _dw is not None else None),
                k_fwd_gemm=_kg,
                nk_bwd=_nkb,
                k_dh=_kdh,
                k_dw=_kdw,
                k_dw_acc=_kdw_acc,
                spans=_spans,
                vocab_size=_v,
                valid_vocab=_vv,
                ignore_index=_ign,
                label_smoothing=_ls,
                z_loss=_zl,
                softcap=_sc,
                recompute_logits=_recomp,
                pdl=_pdl,
            )

        bwd_fn = _blce

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_linear_logprobs(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    from .._linear_xent import (
        choose_chunk_size,
        chunk_spans,
        compile_chunk_logprobs_bwd_cubin,
        compile_chunk_logprobs_fwd_cubin,
        get_chunk_logprobs_kernels,
        run_linear_logprobs_bwd,
        run_linear_logprobs_fwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    hn, wn, tn = ins[0], ins[1], ins[2]
    sh, sw, stg = st.sg.specs[hn], st.sg.specs[wn], st.sg.specs[tn]
    m, d = int(sh.shape[0]), int(sh.shape[1])
    v = int(sw.shape[0])
    bc = choose_chunk_size(m, v, attrs.get("chunk_size", "auto"))
    has_fwd = phase_mode != "bwd_only"

    src_bn = (
        (meta.get("recompute_block_name") or meta.get("fwd_block_name") or bname)
        if phase_mode == "bwd_only"
        else bname
    )
    lse_n = f"_llp_lse_{src_bn}"
    buf_n = f"_llp_buf_{bname}"
    buf_dt = sh.dtype if sh.dtype in ("bfloat16", "float16") else "bfloat16"
    st.decl(buf_n, (bc, v), buf_dt)
    extra_fwd_writes: list[str] = []
    if has_fwd:
        st.decl(lse_n, (m,), "float32")
        extra_fwd_writes.extend([buf_n, lse_n])

    saved = tuple(dict.fromkeys((*meta["saved"], lse_n)))
    extra_bwd_writes: list[str] = [buf_n] if bwd_outs else []

    if plan_only:
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if bwd_outs else None),
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    if sh.dtype not in ("bfloat16", "float16") or sw.dtype != sh.dtype:
        raise TypeError(
            f"GPU linear_logprobs expects matching bfloat16/float16 hidden/weight, got {sh.dtype}, {sw.dtype}"
        )
    vv_raw = attrs.get("valid_vocab", None)
    vv = v if vv_raw is None else int(vv_raw)
    spans = chunk_spans(m, bc)
    ign = int(attrs.get("ignore_index", -100))
    temperature = float(attrs.get("temperature", 1.0))
    softcap = float(attrs.get("softcap", 0.0))
    ret_ent = bool(attrs.get("return_entropy", False))
    use_pdl = bool(st.enable_pdl)

    k_fwd_gemm = _make_dense_gemm(st.cache, sh.dtype, sh.dtype, "K", "K", bc, v, d, name_tag="llp_fwd", pdl=use_pdl)
    tgt = str(resolve_target(st.cache.target))
    if st.enqueue_ptx_task(
        ("chunk_logprobs_fwd", tgt, stg.dtype, sh.dtype, st.cache.allow_spill),
        lambda _t=tgt, _dt=stg.dtype, _dlg=sh.dtype, _sp=st.cache.allow_spill: compile_chunk_logprobs_fwd_cubin(
            _t, _dt, _sp, _dlg
        ),
    ):
        st.enqueue_ptx_task(
            ("chunk_logprobs_bwd", tgt, stg.dtype, sh.dtype, st.cache.allow_spill),
            lambda _t=tgt, _dt=stg.dtype, _dlg=sh.dtype, _sp=st.cache.allow_spill: compile_chunk_logprobs_bwd_cubin(
                _t, _dt, _sp, _dlg
            ),
        )
        nk_fwd = nk_bwd = None
    elif st.precompile_only:
        compile_chunk_logprobs_fwd_cubin(tgt, stg.dtype, st.cache.allow_spill, sh.dtype)
        compile_chunk_logprobs_bwd_cubin(tgt, stg.dtype, st.cache.allow_spill, sh.dtype)
        nk_fwd = nk_bwd = None
    else:
        nk_fwd, nk_bwd = get_chunk_logprobs_kernels(
            st.cache.target, stg.dtype, st.cache.allow_spill, dt_logits=sh.dtype
        )

    lp_out = outs[0]
    ent_out = outs[1] if ret_ent else None

    fwd_fn = None
    if has_fwd:

        def _fllp(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _lp=lp_out,
            _lse=lse_n,
            _ent=ent_out,
            _spans=spans,
            _v=v,
            _vv=vv,
            _ign=ign,
            _temp=temperature,
            _sc=softcap,
            _pdl=use_pdl,
            _kg=k_fwd_gemm,
            _nkf=nk_fwd,
        ):
            run_linear_logprobs_fwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                logp=ctx[_lp],
                lse=ctx[_lse],
                entropy=(ctx[_ent] if _ent is not None else None),
                k_fwd_gemm=_kg,
                nk_fwd=_nkf,
                spans=_spans,
                vocab_size=_v,
                valid_vocab=_vv,
                ignore_index=_ign,
                temperature=_temp,
                softcap=_sc,
                pdl=_pdl,
            )

        fwd_fn = _fllp

    bwd_fn = None
    if bwd_outs:
        dlp_key = f"d_{_orig_name(lp_out)}"
        dent_key = f"d_{_orig_name(ent_out)}" if ent_out is not None else None
        dlp_n = dlp_key if dlp_key in bwd_ins else None
        dent_n = dent_key if (dent_key is not None and dent_key in bwd_ins) else None
        dh_n = bwd_targets[0] if len(bwd_targets) > 0 else None
        dw_n = bwd_targets[1] if len(bwd_targets) > 1 else None
        k_dh = (
            _make_dense_gemm(
                st.cache, sh.dtype, st.sg.specs[dh_n].dtype, "K", "N", bc, d, v, name_tag="llp_dh", pdl=use_pdl
            )
            if dh_n is not None
            else None
        )
        k_dw = (
            _make_dense_gemm(
                st.cache,
                sh.dtype,
                st.sg.specs[dw_n].dtype,
                "M",
                "N",
                v,
                d,
                bc,
                name_tag="llp_dw",
                accum=False,
                pdl=use_pdl,
            )
            if dw_n is not None
            else None
        )
        k_dw_acc = (
            _make_dense_gemm(
                st.cache,
                sh.dtype,
                st.sg.specs[dw_n].dtype,
                "M",
                "N",
                v,
                d,
                bc,
                name_tag="llp_dw",
                accum=True,
                pdl=use_pdl,
            )
            if (dw_n is not None and len(spans) > 1)
            else None
        )

        def _bllp(
            ctx,
            _h=hn,
            _w=wn,
            _tg=tn,
            _buf=buf_n,
            _lse=lse_n,
            _ent=ent_out,
            _dlp=dlp_n,
            _dent=dent_n,
            _dh=dh_n,
            _dw=dw_n,
            _spans=spans,
            _v=v,
            _vv=vv,
            _ign=ign,
            _temp=temperature,
            _sc=softcap,
            _pdl=use_pdl,
            _kg=k_fwd_gemm,
            _nkb=nk_bwd,
            _kdh=k_dh,
            _kdw=k_dw,
            _kdw_acc=k_dw_acc,
        ):
            run_linear_logprobs_bwd(
                ctx[_h],
                ctx[_w],
                ctx[_tg],
                buf=ctx[_buf],
                lse=ctx[_lse],
                entropy=(ctx[_ent] if (_ent is not None and _dent is not None) else None),
                d_logp=(ctx[_dlp] if _dlp is not None else None),
                d_entropy=(ctx[_dent] if _dent is not None else None),
                d_hidden=(ctx[_dh] if _dh is not None else None),
                d_weight=(ctx[_dw] if _dw is not None else None),
                k_fwd_gemm=_kg,
                nk_bwd=_nkb,
                k_dh=_kdh,
                k_dw=_kdw,
                k_dw_acc=_kdw_acc,
                spans=_spans,
                vocab_size=_v,
                valid_vocab=_vv,
                ignore_index=_ign,
                temperature=_temp,
                softcap=_sc,
                pdl=_pdl,
            )

        bwd_fn = _bllp

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_mse_loss(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_outs = meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    sp_p, sp_t = st.sg.specs[ins[0]], st.sg.specs[ins[1]]
    rows = int(math.prod(sp_p.shape[:-1])) if len(sp_p.shape) > 1 else 1
    cols = int(sp_p.shape[-1])
    has_fwd = phase_mode != "bwd_only"

    extra_fwd_writes: list[str] = []
    rname = f"{bname}__mse_row"
    if has_fwd:
        st.decl(rname, (rows,), "float32")
        extra_fwd_writes.append(rname)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if bwd_outs else None), meta["saved"], extra_fwd_writes, []

    fwd_fn = None
    if has_fwd:
        k_row = _make_mse_fwd_row(st.cache, sp_p.dtype, sp_t.dtype, rows, cols)
        k_sum = _make_sum_row_1d(st.cache, "float32", rows, scale_fac=1.0 / float(rows * cols))

        def _fmse(ctx, _p=ins[0], _t=ins[1], _r=rname, _out=outs[0], _kr=k_row, _ks=k_sum):
            _kr(p_in=_to_2d(ctx[_p]), t_in=_to_2d(ctx[_t]), row_sq=ctx[_r])
            _ks(x=ctx[_r].view(1, rows), y=ctx[_out])

        fwd_fn = _fmse

    bwd_fn = None
    if bwd_outs:
        dp_n = bwd_targets[0]
        if dp_n is None or (len(bwd_targets) > 1 and bwd_targets[1] is not None):
            raise NotImplementedError("GPU mse_loss backward expects wrt pred only (not target)")
        bk = _make_mse_bwd(st.cache, sp_p.dtype, sp_t.dtype, st.sg.specs[dp_n].dtype, rows, cols, pdl=bool(st.enable_pdl))

        def _bmse(ctx, _p=ins[0], _t=ins[1], _dp=dp_n, _k=bk):
            _k(p_in=_to_2d(ctx[_p]), t_in=_to_2d(ctx[_t]), dp=_to_2d(ctx[_dp]))

        bwd_fn = _bmse
    return fwd_fn, bwd_fn, meta["saved"], extra_fwd_writes, []


__all__ = [
    "_lower_cross_entropy",
    "_lower_linear_cross_entropy",
    "_lower_linear_logprobs",
    "_lower_mse_loss",
    "_lower_softmax",
    "_lower_sum_all",
]
