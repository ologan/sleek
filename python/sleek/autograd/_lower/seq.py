# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers for sequence, segment, channel, and last-axis reduction ops."""
from __future__ import annotations

import math
from typing import Any

from ...ptx import (
    compile_ptx_to_cubin,
    get_native_kernel,
    resolve_stream,
    resolve_target,
    supports_pdl,
)
from .._gpu_kernels import _make_cast_2d, _to_2d
from .._kernels._misc import (
    _L2_NORM_WARP_DIMS,
    _broadcast_last_ptx,
    _causal_shift_ptx,
    _l2_normalize_bwd_ptx,
    _l2_normalize_bwd_warp_ptx,
    _l2_normalize_fwd_ptx,
    _l2_normalize_fwd_warp_ptx,
    _reduce_last_ptx,
    _resize_last_dim_ptx,
    _seq_check_dt,
)
from ._common import _GpuLowerState, _plan_noop


def _compile_or_load_seq_kernel(st: _GpuLowerState, key: tuple[Any, ...], ptx_fn):
    tgt = str(resolve_target(st.cache.target))
    kname, ptx_src = ptx_fn(tgt)
    cache_key = ("seq_ptx", *key, tgt)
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

    nk = get_native_kernel("autograd_seq", (*key, tgt), kname, _compile)
    st.set_cache_entry(cache_key, nk)
    return nk


def _lower_gated_ema_scan(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    from ...algorithms._ema import (
        EMABwdWorkspace,
        _classify_p_shape,
        _compile_dp_reduce_aot,
        _compile_scan_bwd_aot,
        _compile_scan_fwd_aot,
        _ema_bwd_tile_width,
        _ema_fwd_tile_width,
        _get_dp_reduce_kernel,
        _get_scan_bwd_kernel,
        _get_scan_fwd_kernel,
        gated_ema_scan as _ema_fwd,
        gated_ema_scan_bwd as _ema_bwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, pn = ins[0], ins[1]
    idx_seg = attrs.get("idx_seg")
    idx_doc = attrs.get("idx_doc")
    idx_cnt = attrs.get("idx_cnt")
    idx_init = attrs.get("idx_init")
    segn = ins[idx_seg] if idx_seg is not None else None
    docn = ins[idx_doc] if idx_doc is not None else None
    cntn = ins[idx_cnt] if idx_cnt is not None else None
    initn = ins[idx_init] if idx_init is not None else None

    sx, sp, so = st.sg.specs[xn], st.sg.specs[pn], st.sg.specs[outs[0]]
    B, T, D = (int(v) for v in sx.shape)
    scalar_p = _classify_p_shape(tuple(int(v) for v in sp.shape), B, T, D, "gated_ema_scan (GPU)")
    has_fwd = phase_mode != "bwd_only"

    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dp_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    dinit_n = bwd_targets[idx_init] if (bwd_outs and idx_init is not None and idx_init < len(bwd_targets)) else None
    has_bwd = bool(bwd_outs and (dx_n is not None or dp_n is not None or dinit_n is not None))

    tile_d_fwd = _ema_fwd_tile_width()
    tile_d_bwd = _ema_bwd_tile_width(scalar_p)

    extra_bwd_writes: list[str] = []
    dx_dst = dx_n
    dp_dst = dp_n
    dinit_dst = dinit_n
    dp_scr: str | None = None
    if has_bwd:
        if dx_dst is None:
            dx_dst = st.decl(f"_ema_dx_sink_{bname}", (B, T, D), sx.dtype)
            extra_bwd_writes.append(dx_dst)
        if dp_dst is None:
            dp_dst = st.decl(f"_ema_dp_sink_{bname}", sp.shape, sp.dtype)
            extra_bwd_writes.append(dp_dst)
        if initn is not None and dinit_dst is None:
            dinit_dst = st.decl(f"_ema_dinit_sink_{bname}", (B, D), "float32")
            extra_bwd_writes.append(dinit_dst)
        if scalar_p:
            n_d_tiles = (D + tile_d_bwd - 1) // tile_d_bwd
            dp_scr = st.decl(f"_ema_dpscr_{bname}", (B, T, n_d_tiles), "float32")
            extra_bwd_writes.append(dp_scr)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], extra_bwd_writes

    _seq_check_dt(sx.dtype, "x", "gated_ema_scan")
    _seq_check_dt(sp.dtype, "p", "gated_ema_scan")
    _seq_check_dt(so.dtype, "out", "gated_ema_scan")
    for opt_name, opt_k in (("seg_starts", segn), ("doc_id", docn), ("count", cntn)):
        if opt_k is not None and st.sg.specs[opt_k].dtype != "int32":
            raise TypeError(f"gated_ema_scan (GPU) expects int32 {opt_name}, got {st.sg.specs[opt_k].dtype}")
    if initn is not None and st.sg.specs[initn].dtype != "float32":
        raise TypeError(f"gated_ema_scan (GPU) expects float32 initial_state, got {st.sg.specs[initn].dtype}")

    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)
    fwd_fn = None
    if has_fwd:
        if st.enqueue_ptx_task(
            ("ema_scan_fwd", tgt, sx.dtype, sp.dtype, so.dtype, scalar_p, tile_d_fwd, use_pdl),
            lambda _t=tgt, _xd=sx.dtype, _pd=sp.dtype, _od=so.dtype, _sp=scalar_p, _td=tile_d_fwd, _p=use_pdl: _compile_scan_fwd_aot(
                _t,
                x_dtype=_xd,
                p_dtype=_pd,
                out_dtype=_od,
                scalar_p=_sp,
                tile_d=_td,
                pdl=_p,
            ),
        ):
            pass
        elif st.precompile_only:
            _compile_scan_fwd_aot(
                tgt,
                x_dtype=sx.dtype,
                p_dtype=sp.dtype,
                out_dtype=so.dtype,
                scalar_p=scalar_p,
                tile_d=tile_d_fwd,
                pdl=use_pdl,
            )
        else:
            _get_scan_fwd_kernel(
                tgt, sx.dtype, sp.dtype, so.dtype, scalar_p, tile_d=tile_d_fwd, pdl=use_pdl
            )

        def _fema(
            ctx,
            _x=xn,
            _p=pn,
            _seg=segn,
            _doc=docn,
            _cnt=cntn,
            _init=initn,
            _out=outs[0],
            _tgt=st.cache.target,
            _pdl=use_pdl,
        ):
            _ema_fwd(
                ctx[_x],
                ctx[_p],
                seg_starts=(ctx[_seg] if _seg is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                count=(ctx[_cnt] if _cnt is not None else None),
                initial_state=(ctx[_init] if _init is not None else None),
                out=ctx[_out],
                target=_tgt,
                pdl=_pdl,
            )

        fwd_fn = _fema

    bwd_fn = None
    if has_bwd:
        assert dx_dst is not None and dp_dst is not None
        dh_n = bwd_ins[0]
        sdh = st.sg.specs[dh_n]
        _seq_check_dt(sdh.dtype, "dh", "gated_ema_scan")
        dx_dt = _seq_check_dt(st.sg.specs[dx_dst].dtype, "dx", "gated_ema_scan")
        dp_dt = _seq_check_dt(st.sg.specs[dp_dst].dtype, "dp", "gated_ema_scan")
        if dinit_dst is not None and st.sg.specs[dinit_dst].dtype != "float32":
            raise TypeError(
                f"gated_ema_scan (GPU) expects float32 d_initial_state, got {st.sg.specs[dinit_dst].dtype}"
            )

        if st.enqueue_ptx_task(
            (
                "ema_scan_bwd",
                tgt,
                sx.dtype,
                sp.dtype,
                so.dtype,
                sdh.dtype,
                dx_dt,
                dp_dt,
                scalar_p,
                tile_d_bwd,
                use_pdl,
            ),
            lambda _t=tgt, _xd=sx.dtype, _pd=sp.dtype, _hd=so.dtype, _dhd=sdh.dtype, _dxd=dx_dt, _dpd=dp_dt, _sp=scalar_p, _td=tile_d_bwd, _p=use_pdl: _compile_scan_bwd_aot(
                _t,
                x_dtype=_xd,
                p_dtype=_pd,
                h_dtype=_hd,
                dh_dtype=_dhd,
                dx_dtype=_dxd,
                dp_dtype=_dpd,
                scalar_p=_sp,
                tile_d=_td,
                pdl=_p,
            ),
        ):
            if scalar_p:
                st.enqueue_ptx_task(
                    ("ema_dp_reduce", tgt, dp_dt, use_pdl),
                    lambda _t=tgt, _od=dp_dt, _p=use_pdl: _compile_dp_reduce_aot(_t, out_dtype=_od, pdl=_p),
                )
        elif st.precompile_only:
            _compile_scan_bwd_aot(
                tgt,
                x_dtype=sx.dtype,
                p_dtype=sp.dtype,
                h_dtype=so.dtype,
                dh_dtype=sdh.dtype,
                dx_dtype=dx_dt,
                dp_dtype=dp_dt,
                scalar_p=scalar_p,
                tile_d=tile_d_bwd,
                pdl=use_pdl,
            )
            if scalar_p:
                _compile_dp_reduce_aot(tgt, out_dtype=dp_dt, pdl=use_pdl)
        else:
            _get_scan_bwd_kernel(
                tgt,
                sx.dtype,
                sp.dtype,
                so.dtype,
                sdh.dtype,
                dx_dt,
                dp_dt,
                scalar_p,
                tile_d=tile_d_bwd,
                pdl=use_pdl,
            )
            if scalar_p:
                _get_dp_reduce_kernel(tgt, dp_dt, pdl=use_pdl)

        def _bema(
            ctx,
            _dh=dh_n,
            _x=xn,
            _p=pn,
            _h=outs[0],
            _seg=segn,
            _doc=docn,
            _cnt=cntn,
            _init=initn,
            _dx=dx_dst,
            _dp=dp_dst,
            _dinit=dinit_dst,
            _scr=dp_scr,
            _dims=(B, T, D),
            _tile_d=tile_d_bwd,
            _tgt=st.cache.target,
            _pdl=use_pdl,
        ):
            ws = (
                EMABwdWorkspace(
                    batch_size=_dims[0],
                    seq_len=_dims[1],
                    hidden_dim=_dims[2],
                    dp_scratch=ctx[_scr],
                    tile_d=_tile_d,
                )
                if _scr is not None
                else None
            )
            _ema_bwd(
                ctx[_dh],
                ctx[_x],
                ctx[_p],
                ctx[_h],
                seg_starts=(ctx[_seg] if _seg is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                count=(ctx[_cnt] if _cnt is not None else None),
                initial_state=(ctx[_init] if _init is not None else None),
                dx=ctx[_dx],
                dp=ctx[_dp],
                d_initial_state=(ctx[_dinit] if _dinit is not None else None),
                workspace=ws,
                target=_tgt,
                pdl=_pdl,
            )

        bwd_fn = _bema

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_gather_rows(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    import numpy as np

    import sleek

    from ...algorithms._segment import (
        _compile_gather_batched_aot,
        _compile_scatter_batched_aot,
        _get_gather_batched_kernel,
        _get_scatter_batched_kernel,
        gather_rows_batched as _gather_fwd,
        scatter_rows_batched as _scatter_bwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, posn = ins[0], ins[1]
    idx_cnt = attrs.get("idx_cnt")
    cntn = ins[idx_cnt] if idx_cnt is not None else None

    sx, spos = st.sg.specs[xn], st.sg.specs[posn]
    B, L, D = (int(v) for v in sx.shape)
    M_cap = int(spos.shape[1])
    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)

    extra_bwd_writes: list[str] = []
    sc_dst = dx_n
    if has_bwd:
        assert dx_n is not None
        dy_n = bwd_ins[0]
        dy_dt_raw = st.sg.specs[dy_n].dtype
        dx_dt_raw = st.sg.specs[dx_n].dtype
        if dy_dt_raw != dx_dt_raw:
            sc_dst = st.decl(f"_gather_dx_{bname}", (B, L, D), dy_dt_raw)
            extra_bwd_writes.append(sc_dst)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], extra_bwd_writes

    x_dt = _seq_check_dt(sx.dtype, "x", "gather_rows")
    if spos.dtype != "int32":
        raise TypeError(f"GPU gather_rows expects int32 positions, got {spos.dtype}")
    if cntn is not None and st.sg.specs[cntn].dtype != "int32":
        raise TypeError(f"GPU gather_rows expects int32 count, got {st.sg.specs[cntn].dtype}")

    skip_device_alloc = st.precompile_only or (st.compile_queue is not None)
    default_cnt_g = (
        None
        if (cntn is not None or skip_device_alloc)
        else sleek.from_numpy(np.full((B,), M_cap, dtype=np.int32)).to(st.device)
    )
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if has_fwd:
        if st.enqueue_ptx_task(
            ("gather_rows_batched", tgt, x_dt),
            lambda _t=tgt, _dt=x_dt: _compile_gather_batched_aot(_t, dtype=_dt),
        ):
            pass
        elif st.precompile_only:
            _compile_gather_batched_aot(tgt, dtype=x_dt)
        else:
            _get_gather_batched_kernel(tgt, x_dt)

        def _fgather(
            ctx,
            _x=xn,
            _pos=posn,
            _cnt=cntn,
            _dcnt=default_cnt_g,
            _out=outs[0],
            _tgt=st.cache.target,
        ):
            _gather_fwd(
                ctx[_x],
                ctx[_pos],
                (ctx[_cnt] if _cnt is not None else _dcnt),
                out=ctx[_out],
                target=_tgt,
            )

        fwd_fn = _fgather

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None and sc_dst is not None
        dy_n = bwd_ins[0]
        dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", "gather_rows")
        dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", "gather_rows")
        cast_dx = _make_cast_2d(st.cache, dy_dt, dx_dt, B * L, D) if dy_dt != dx_dt else None

        if st.enqueue_ptx_task(
            ("scatter_rows_batched", tgt, dy_dt, False),
            lambda _t=tgt, _dt=dy_dt: _compile_scatter_batched_aot(_t, dtype=_dt, accumulate=False),
        ):
            pass
        elif st.precompile_only:
            _compile_scatter_batched_aot(tgt, dtype=dy_dt, accumulate=False)
        else:
            _get_scatter_batched_kernel(tgt, dy_dt, False)

        def _bgather(
            ctx,
            _dy=dy_n,
            _pos=posn,
            _cnt=cntn,
            _dcnt=default_cnt_g,
            _L=L,
            _dst=sc_dst,
            _dx=dx_n,
            _cdx=cast_dx,
            _tgt=st.cache.target,
        ):
            _scatter_bwd(
                ctx[_dy],
                ctx[_pos],
                (ctx[_cnt] if _cnt is not None else _dcnt),
                _L,
                out=ctx[_dst],
                zero_dst=True,
                accumulate=False,
                target=_tgt,
            )
            if _cdx is not None:
                _cdx(x=_to_2d(ctx[_dst]), y=_to_2d(ctx[_dx]))

        bwd_fn = _bgather

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_segment_broadcast(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    import numpy as np

    import sleek

    from ...algorithms._segment import (
        _compile_segment_broadcast_aot,
        _compile_segment_reduce_add_aot,
        _get_segment_broadcast_kernel,
        _get_segment_reduce_add_kernel,
        segment_broadcast as _seg_bcast_fwd,
        segment_reduce_add as _seg_red_bwd,
    )

    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    srcn, idxn, csn, cen = ins[0], ins[1], ins[2], ins[3]
    idx_cnt = attrs.get("idx_cnt")
    cntn = ins[idx_cnt] if idx_cnt is not None else None
    has_fwd = phase_mode != "bwd_only"
    dsrc_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dsrc_n is not None)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    ssrc = st.sg.specs[srcn]
    src_dt = _seq_check_dt(ssrc.dtype, "src", "segment_broadcast")
    for m_name, m_k in (("chunk_idx", idxn), ("chunk_starts", csn), ("chunk_ends", cen), ("chunk_counts", cntn)):
        if m_k is not None and st.sg.specs[m_k].dtype != "int32":
            raise TypeError(f"GPU segment_broadcast expects int32 {m_name}, got {st.sg.specs[m_k].dtype}")
    B, M_cap, _D = (int(v) for v in ssrc.shape)

    skip_device_alloc = st.precompile_only or (st.compile_queue is not None)
    default_cnt_g = (
        None
        if (cntn is not None or skip_device_alloc)
        else sleek.from_numpy(np.full((B,), M_cap, dtype=np.int32)).to(st.device)
    )
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if has_fwd:
        if st.enqueue_ptx_task(
            ("segment_broadcast", tgt, src_dt),
            lambda _t=tgt, _dt=src_dt: _compile_segment_broadcast_aot(_t, dtype=_dt),
        ):
            pass
        elif st.precompile_only:
            _compile_segment_broadcast_aot(tgt, dtype=src_dt)
        else:
            _get_segment_broadcast_kernel(tgt, src_dt)

        def _fsb(ctx, _src=srcn, _idx=idxn, _out=outs[0], _tgt=st.cache.target):
            _seg_bcast_fwd(ctx[_src], ctx[_idx], out=ctx[_out], target=_tgt)

        fwd_fn = _fsb

    bwd_fn = None
    if has_bwd:
        assert dsrc_n is not None
        dy_n = bwd_ins[0]
        dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", "segment_broadcast")
        dsrc_dt = _seq_check_dt(st.sg.specs[dsrc_n].dtype, "dsrc", "segment_broadcast")
        if st.enqueue_ptx_task(
            ("segment_reduce_add", tgt, dy_dt, dsrc_dt),
            lambda _t=tgt, _di=dy_dt, _do=dsrc_dt: _compile_segment_reduce_add_aot(_t, dtype=_di, out_dtype=_do),
        ):
            pass
        elif st.precompile_only:
            _compile_segment_reduce_add_aot(tgt, dtype=dy_dt, out_dtype=dsrc_dt)
        else:
            _get_segment_reduce_add_kernel(tgt, dy_dt, dsrc_dt)

        def _bsb(
            ctx,
            _dy=dy_n,
            _cs=csn,
            _ce=cen,
            _cnt=cntn,
            _dcnt=default_cnt_g,
            _dsrc=dsrc_n,
            _tgt=st.cache.target,
        ):
            _seg_red_bwd(
                ctx[_dy],
                ctx[_cs],
                ctx[_ce],
                (ctx[_cnt] if _cnt is not None else _dcnt),
                out=ctx[_dsrc],
                target=_tgt,
            )

        bwd_fn = _bsb

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_resize_channels(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    kind = meta["kind"]

    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    xn, on = ins[0], outs[0]
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", kind)
    o_dt = _seq_check_dt(so.dtype, "out", kind)
    rows = int(math.prod(sx.shape[:-1]))
    d_in = int(sx.shape[-1])
    d_out = int(so.shape[-1])
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        key_f = ("resize_last_dim", x_dt, o_dt, True) if use_pdl else ("resize_last_dim", x_dt, o_dt)
        nk_f = _compile_or_load_seq_kernel(
            st,
            key_f,
            lambda t, _xi=x_dt, _xo=o_dt, _p=use_pdl: _resize_last_dim_ptx(t, in_dtype=_xi, out_dtype=_xo, pdl=_p),
        )
        gy_f = (d_out + 255) // 256

        def _fres(ctx, _x=xn, _o=on, _rows=rows, _gy=gy_f, _di=d_in, _do=d_out, _nk=nk_f, _pdl=use_pdl):
            _nk.launch(
                grid=(_rows, _gy, 1),
                block=(256, 1, 1),
                args=[ctx[_x], ctx[_o], ("u32", _di), ("u32", _do)],
                stream=resolve_stream(ref=ctx[_x]),
                pdl=_pdl,
            )

        fwd_fn = _fres

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dy_n = bwd_ins[0]
        dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", kind)
        dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", kind)
        key_b = ("resize_last_dim", dy_dt, dx_dt, True) if use_pdl else ("resize_last_dim", dy_dt, dx_dt)
        nk_b = _compile_or_load_seq_kernel(
            st,
            key_b,
            lambda t, _di=dy_dt, _do=dx_dt, _p=use_pdl: _resize_last_dim_ptx(t, in_dtype=_di, out_dtype=_do, pdl=_p),
        )
        gy_b = (d_in + 255) // 256

        def _bres(ctx, _dy=dy_n, _dx=dx_n, _rows=rows, _gy=gy_b, _di=d_out, _do=d_in, _nk=nk_b, _pdl=use_pdl):
            _nk.launch(
                grid=(_rows, _gy, 1),
                block=(256, 1, 1),
                args=[ctx[_dy], ctx[_dx], ("u32", _di), ("u32", _do)],
                stream=resolve_stream(ref=ctx[_dy]),
                pdl=_pdl,
            )

        bwd_fn = _bres

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_l2_normalize(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    eps_f = float((meta.get("attrs") or {}).get("eps", 1e-6))
    xn, on = ins[0], outs[0]
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", "l2_normalize")
    o_dt = _seq_check_dt(so.dtype, "out", "l2_normalize")
    rows = int(math.prod(sx.shape[:-1]))
    d_dim = int(sx.shape[-1])
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        use_warp_f = (d_dim in _L2_NORM_WARP_DIMS) and (int(sx.align) >= 16) and (int(so.align) >= 16)
        if use_warp_f:
            key_f = ("l2_norm_fwd_w32", d_dim, x_dt, o_dt, True) if use_pdl else ("l2_norm_fwd_w32", d_dim, x_dt, o_dt)
            nk_f = _compile_or_load_seq_kernel(
                st,
                key_f,
                lambda t, _xi=x_dt, _xo=o_dt, _d=d_dim, _p=use_pdl: _l2_normalize_fwd_warp_ptx(
                    t, in_dtype=_xi, out_dtype=_xo, d_size=_d, pdl=_p
                ),
            )
            gx_f = (rows + 7) // 8

            def _fl2_w(ctx, _x=xn, _o=on, _rows=rows, _gx=gx_f, _eps=eps_f, _nk=nk_f, _pdl=use_pdl):
                if _rows <= 0:
                    return
                x_t = ctx[_x]
                o_t = ctx[_o]
                if ((int(x_t.data_ptr()) | int(o_t.data_ptr())) & 15) != 0:
                    raise ValueError(
                        "l2_normalize warp fast path requires 16-byte aligned pointers, "
                        f"got x={int(x_t.data_ptr()):#x}, out={int(o_t.data_ptr()):#x}"
                    )
                _nk.launch(
                    grid=(_gx, 1, 1),
                    block=(256, 1, 1),
                    args=[x_t, o_t, ("u32", _rows), ("f32", _eps)],
                    stream=resolve_stream(ref=x_t),
                    pdl=_pdl,
                )

            fwd_fn = _fl2_w
        else:
            key_f = ("l2_norm_fwd", x_dt, o_dt, True) if use_pdl else ("l2_norm_fwd", x_dt, o_dt)
            nk_f = _compile_or_load_seq_kernel(
                st,
                key_f,
                lambda t, _xi=x_dt, _xo=o_dt, _p=use_pdl: _l2_normalize_fwd_ptx(
                    t, in_dtype=_xi, out_dtype=_xo, pdl=_p
                ),
            )

            def _fl2(ctx, _x=xn, _o=on, _rows=rows, _d=d_dim, _eps=eps_f, _nk=nk_f, _pdl=use_pdl):
                if _rows <= 0:
                    return
                _nk.launch(
                    grid=(_rows, 1, 1),
                    block=(256, 1, 1),
                    args=[ctx[_x], ctx[_o], ("u32", _d), ("f32", _eps)],
                    stream=resolve_stream(ref=ctx[_x]),
                    pdl=_pdl,
                )

            fwd_fn = _fl2

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dy_n = bwd_ins[0]
        sdy = st.sg.specs[dy_n]
        sdx = st.sg.specs[dx_n]
        dy_dt = _seq_check_dt(sdy.dtype, "dy", "l2_normalize")
        dx_dt = _seq_check_dt(sdx.dtype, "dx", "l2_normalize")
        use_warp_b = (
            (d_dim in _L2_NORM_WARP_DIMS)
            and (int(sx.align) >= 16)
            and (int(sdy.align) >= 16)
            and (int(sdx.align) >= 16)
        )
        if use_warp_b:
            key_b = (
                ("l2_norm_bwd_w32", d_dim, x_dt, dy_dt, dx_dt, True)
                if use_pdl
                else ("l2_norm_bwd_w32", d_dim, x_dt, dy_dt, dx_dt)
            )
            nk_b = _compile_or_load_seq_kernel(
                st,
                key_b,
                lambda t, _xd=x_dt, _dyd=dy_dt, _dxd=dx_dt, _d=d_dim, _p=use_pdl: _l2_normalize_bwd_warp_ptx(
                    t, x_dtype=_xd, dy_dtype=_dyd, dx_dtype=_dxd, d_size=_d, pdl=_p
                ),
            )
            gx_b = (rows + 7) // 8

            def _bl2_w(ctx, _x=xn, _dy=dy_n, _dx=dx_n, _rows=rows, _gx=gx_b, _eps=eps_f, _nk=nk_b, _pdl=use_pdl):
                if _rows <= 0:
                    return
                x_t = ctx[_x]
                dy_t = ctx[_dy]
                dx_t = ctx[_dx]
                if ((int(x_t.data_ptr()) | int(dy_t.data_ptr()) | int(dx_t.data_ptr())) & 15) != 0:
                    raise ValueError(
                        "l2_normalize warp fast path requires 16-byte aligned pointers, "
                        f"got x={int(x_t.data_ptr()):#x}, dy={int(dy_t.data_ptr()):#x}, dx={int(dx_t.data_ptr()):#x}"
                    )
                _nk.launch(
                    grid=(_gx, 1, 1),
                    block=(256, 1, 1),
                    args=[x_t, dy_t, dx_t, ("u32", _rows), ("f32", _eps)],
                    stream=resolve_stream(ref=x_t),
                    pdl=_pdl,
                )

            bwd_fn = _bl2_w
        else:
            key_b = ("l2_norm_bwd", x_dt, dy_dt, dx_dt, True) if use_pdl else ("l2_norm_bwd", x_dt, dy_dt, dx_dt)
            nk_b = _compile_or_load_seq_kernel(
                st,
                key_b,
                lambda t, _xd=x_dt, _dyd=dy_dt, _dxd=dx_dt, _p=use_pdl: _l2_normalize_bwd_ptx(
                    t, x_dtype=_xd, dy_dtype=_dyd, dx_dtype=_dxd, pdl=_p
                ),
            )

            def _bl2(ctx, _x=xn, _dy=dy_n, _dx=dx_n, _rows=rows, _d=d_dim, _eps=eps_f, _nk=nk_b, _pdl=use_pdl):
                if _rows <= 0:
                    return
                _nk.launch(
                    grid=(_rows, 1, 1),
                    block=(256, 1, 1),
                    args=[ctx[_x], ctx[_dy], ctx[_dx], ("u32", _d), ("f32", _eps)],
                    stream=resolve_stream(ref=ctx[_x]),
                    pdl=_pdl,
                )

            bwd_fn = _bl2

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_causal_shift(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    has_doc = bool((meta.get("attrs") or {}).get("has_doc_id", False))
    xn, on = ins[0], outs[0]
    docn = ins[1] if has_doc else None
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", "causal_shift")
    o_dt = _seq_check_dt(so.dtype, "out", "causal_shift")
    if docn is not None and st.sg.specs[docn].dtype != "int32":
        raise TypeError(f"GPU causal_shift expects int32 doc_id, got {st.sg.specs[docn].dtype}")
    B, T, D = (int(v) for v in sx.shape)
    gx = B * T
    gy = (D + 255) // 256
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        key_f = ("causal_shift_fwd", x_dt, o_dt, has_doc, True) if use_pdl else ("causal_shift_fwd", x_dt, o_dt, has_doc)
        nk_f = _compile_or_load_seq_kernel(
            st,
            key_f,
            lambda t, _xi=x_dt, _xo=o_dt, _hd=has_doc, _p=use_pdl: _causal_shift_ptx(
                t, direction="fwd", in_dtype=_xi, out_dtype=_xo, has_doc_id=_hd, pdl=_p
            ),
        )

        def _fcs(ctx, _x=xn, _doc=docn, _o=on, _gx=gx, _gy=gy, _T=T, _D=D, _nk=nk_f, _pdl=use_pdl):
            _nk.launch(
                grid=(_gx, _gy, 1),
                block=(256, 1, 1),
                args=[
                    ctx[_x],
                    ctx[_doc] if _doc is not None else ("u64", 0),
                    ctx[_o],
                    ("u32", _T),
                    ("u32", _D),
                ],
                stream=resolve_stream(ref=ctx[_x]),
                pdl=_pdl,
            )

        fwd_fn = _fcs

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dy_n = bwd_ins[0]
        dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", "causal_shift")
        dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", "causal_shift")
        key_b = ("causal_shift_bwd", dy_dt, dx_dt, has_doc, True) if use_pdl else ("causal_shift_bwd", dy_dt, dx_dt, has_doc)
        nk_b = _compile_or_load_seq_kernel(
            st,
            key_b,
            lambda t, _di=dy_dt, _do=dx_dt, _hd=has_doc, _p=use_pdl: _causal_shift_ptx(
                t, direction="bwd", in_dtype=_di, out_dtype=_do, has_doc_id=_hd, pdl=_p
            ),
        )

        def _bcs(ctx, _dy=dy_n, _doc=docn, _dx=dx_n, _gx=gx, _gy=gy, _T=T, _D=D, _nk=nk_b, _pdl=use_pdl):
            _nk.launch(
                grid=(_gx, _gy, 1),
                block=(256, 1, 1),
                args=[
                    ctx[_dy],
                    ctx[_doc] if _doc is not None else ("u64", 0),
                    ctx[_dx],
                    ("u32", _T),
                    ("u32", _D),
                ],
                stream=resolve_stream(ref=ctx[_dy]),
                pdl=_pdl,
            )

        bwd_fn = _bcs

    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_reduce_last(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    kind = meta["kind"]
    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)
    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    xn, on = ins[0], outs[0]
    sx, so = st.sg.specs[xn], st.sg.specs[on]
    x_dt = _seq_check_dt(sx.dtype, "x", kind)
    o_dt = _seq_check_dt(so.dtype, "out", kind)
    rows = int(math.prod(sx.shape[:-1])) if len(sx.shape) > 1 else 1
    d_dim = int(sx.shape[-1])
    sc_fac = (1.0 / float(d_dim)) if kind == "mean_last" else 1.0
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        key_f = ("reduce_last", x_dt, o_dt, True) if use_pdl else ("reduce_last", x_dt, o_dt)
        nk_f = _compile_or_load_seq_kernel(
            st,
            key_f,
            lambda t, _xi=x_dt, _xo=o_dt, _p=use_pdl: _reduce_last_ptx(t, in_dtype=_xi, out_dtype=_xo, pdl=_p),
        )

        def _fred(ctx, _x=xn, _o=on, _rows=rows, _d=d_dim, _sc=sc_fac, _nk=nk_f, _pdl=use_pdl):
            _nk.launch(
                grid=(_rows, 1, 1),
                block=(256, 1, 1),
                args=[ctx[_x], ctx[_o], ("u32", _d), ("f32", _sc)],
                stream=resolve_stream(ref=ctx[_x]),
                pdl=_pdl,
            )

        fwd_fn = _fred

    bwd_fn = None
    if has_bwd:
        assert dx_n is not None
        dy_n = bwd_ins[0]
        dy_dt = _seq_check_dt(st.sg.specs[dy_n].dtype, "dy", kind)
        dx_dt = _seq_check_dt(st.sg.specs[dx_n].dtype, "dx", kind)
        key_b = ("broadcast_last", dy_dt, dx_dt, True) if use_pdl else ("broadcast_last", dy_dt, dx_dt)
        nk_b = _compile_or_load_seq_kernel(
            st,
            key_b,
            lambda t, _di=dy_dt, _do=dx_dt, _p=use_pdl: _broadcast_last_ptx(t, in_dtype=_di, out_dtype=_do, pdl=_p),
        )
        gy = (d_dim + 255) // 256

        def _bred(ctx, _dy=dy_n, _dx=dx_n, _rows=rows, _gy=gy, _d=d_dim, _sc=sc_fac, _nk=nk_b, _pdl=use_pdl):
            _nk.launch(
                grid=(_rows, _gy, 1),
                block=(256, 1, 1),
                args=[ctx[_dy], ctx[_dx], ("u32", _d), ("f32", _sc)],
                stream=resolve_stream(ref=ctx[_dy]),
                pdl=_pdl,
            )

        bwd_fn = _bred

    return fwd_fn, bwd_fn, meta["saved"], [], []


__all__ = [
    "_compile_or_load_seq_kernel",
    "_lower_causal_shift",
    "_lower_gated_ema_scan",
    "_lower_gather_rows",
    "_lower_l2_normalize",
    "_lower_reduce_last",
    "_lower_resize_channels",
    "_lower_segment_broadcast",
]
