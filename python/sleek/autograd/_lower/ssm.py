# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers for Mamba-2 SSD, Gated DeltaNet, Gated DeltaProduct, and causal depthwise Conv1D ops."""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from ..._aot import compile_cute_factory_aot, precompile_cute_factories
from ...ptx import resolve_target, supports_pdl
from .._gpu_kernels import _make_cast_2d, _to_2d
from ._common import _GpuLowerState, _orig_name, _plan_noop


def _enqueue_or_precompile_aot(st: _GpuLowerState, specs: Sequence[dict[str, Any]]) -> None:
    """Enqueue CuTe-AOT factory compilations into ``st.compile_queue`` or run directly in ``precompile_only`` mode."""
    allow_spill = bool(st.cache.allow_spill)
    if st.compile_queue is not None:
        for sp in specs:
            ckey = (
                "ssm_aot",
                sp["mod_name"],
                sp["qualname"],
                sp["target"],
                sp.get("name"),
                sp.get("max_regs"),
                allow_spill,
                tuple(sorted((sp.get("factory_kwargs") or {}).items())),
            )
            sp_copy = dict(sp)
            st.enqueue_ptx_task(
                ckey,
                lambda _s=sp_copy, _sp=allow_spill: compile_cute_factory_aot(
                    _s["mod_name"],
                    _s["qualname"],
                    factory_kwargs=_s.get("factory_kwargs"),
                    target=_s["target"],
                    name=_s.get("name"),
                    max_regs=_s.get("max_regs"),
                    allow_spill=_sp,
                    mod_file=_s.get("mod_file"),
                ),
            )
    elif st.precompile_only:
        precompile_cute_factories([{**sp, "allow_spill": allow_spill} for sp in specs])


def _lower_mamba2_ssd_chunk_scan(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    from ...ssm import (
        SSDBwdWorkspace,
        SSDWorkspace,
        mamba2_ssd_chunk_scan as _ssd_fwd,
        mamba2_ssd_chunk_scan_bwd as _ssd_bwd,
        ssd_aot_spec,
    )
    from ...ssm._fwd import _IO_DTYPES, _validate_f32_or_bf16, _validate_ssd_dims

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, dtn, an, bn, cn = ins[0], ins[1], ins[2], ins[3], ins[4]
    idx_D = attrs.get("idx_D")
    idx_z = attrs.get("idx_z")
    idx_db = attrs.get("idx_dt_bias")
    idx_init = attrs.get("idx_init")
    idx_doc = attrs.get("idx_doc_id")
    dn = ins[idx_D] if idx_D is not None else None
    zn = ins[idx_z] if idx_z is not None else None
    dbn = ins[idx_db] if idx_db is not None else None
    initn = ins[idx_init] if idx_init is not None else None
    docn = ins[idx_doc] if idx_doc is not None else None
    save_inter = bool(attrs.get("save_intermediates", False))

    sx, sdt, sa, sb, sc = (
        st.sg.specs[xn],
        st.sg.specs[dtn],
        st.sg.specs[an],
        st.sg.specs[bn],
        st.sg.specs[cn],
    )
    B, T, H, P = (int(v) for v in sx.shape)
    G, N = int(sb.shape[2]), int(sb.shape[3])
    Q = int(attrs.get("chunk_size", 64))
    io_dt = sx.dtype if sx.dtype in _IO_DTYPES else "bfloat16"
    if plan_only:
        nchunks = (T + Q - 1) // Q
    else:
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(B, T, H, G, P, N, Q, "GPU mamba2_ssd_chunk_scan")
        if sx.dtype not in _IO_DTYPES or sb.dtype != sx.dtype or sc.dtype != sx.dtype:
            raise TypeError(
                f"GPU mamba2_ssd_chunk_scan expects matching bfloat16/float16 x/B/C, "
                f"got {sx.dtype}/{sb.dtype}/{sc.dtype}"
            )
        io_dt = sx.dtype
        if sa.dtype != "float32":
            raise TypeError(f"GPU mamba2_ssd_chunk_scan expects float32 A, got {sa.dtype}")
        _validate_f32_or_bf16(sdt.dtype, "dt", "GPU mamba2_ssd_chunk_scan")
        if zn is not None and st.sg.specs[zn].dtype != io_dt:
            raise TypeError(f"GPU mamba2_ssd_chunk_scan expects {io_dt} z, got {st.sg.specs[zn].dtype}")
        if dn is not None:
            _validate_f32_or_bf16(st.sg.specs[dn].dtype, "D", "GPU mamba2_ssd_chunk_scan")
        if dbn is not None:
            _validate_f32_or_bf16(st.sg.specs[dbn].dtype, "dt_bias", "GPU mamba2_ssd_chunk_scan")
        if initn is not None and st.sg.specs[initn].dtype != "float32":
            raise TypeError(
                f"GPU mamba2_ssd_chunk_scan expects float32 initial_states, got {st.sg.specs[initn].dtype}"
            )
        if docn is not None and st.sg.specs[docn].dtype != "int32":
            raise TypeError(f"GPU mamba2_ssd_chunk_scan expects int32 doc_id, got {st.sg.specs[docn].dtype}")

    has_fwd = phase_mode != "bwd_only"
    has_D = dn is not None
    has_z = zn is not None
    has_db = dbn is not None
    has_init = initn is not None
    has_doc = docn is not None

    saved = meta["saved"]
    extra_fwd_writes: list[str] = []
    f_dt = f_da = f_cs = f_cb = None
    if has_fwd:
        f_dt = st.decl(f"_ssd_f_dt_{bname}", (B, nchunks, H, Q), "float32")
        f_da = st.decl(f"_ssd_f_da_{bname}", (B, nchunks, H, Q), "float32")
        f_cs = st.decl(f"_ssd_f_cs_{bname}", (B, nchunks, H, P, N), "float32")
        f_cb = st.decl(f"_ssd_f_cb_{bname}", (B, nchunks, G, Q, Q), "float32")
        extra_fwd_writes.extend([f_dt, f_da, f_cs, f_cb])

    extra_bwd_writes: list[str] = []
    do_n = bwd_ins[0] if bwd_outs else None
    do_bf16 = do_n
    bf_dt = bf_da = bf_cs = bf_cb = None
    use_saved_fwd = False
    bw_map: dict[str, str | None] = {}
    used_direct: set[str] = set()
    pn_blocks = max(1, (P * N) // 512)
    n_tiles = max(1, N // min(N, 64))
    d_tiles = max(1, (Q // 32) * (P // min(P, 64)))

    if bwd_outs:
        assert do_n is not None
        if st.sg.specs[do_n].dtype != io_dt:
            if io_dt == "bfloat16":
                do_bf16 = st.ensure_bf16_scratch(do_n)
            else:
                do_bf16 = st.decl(f"_ssd_do_f16_{bname}", st.sg.specs[do_n].shape, io_dt)
            extra_bwd_writes.append(do_bf16)

        # Retain per-op forward SSDWorkspace across fwd -> bwd when save_intermediates=True
        # (recompute_fwd=False); otherwise recompute into bwd-local scratch workspace.
        if save_inter and has_fwd:
            assert f_dt is not None and f_da is not None and f_cs is not None and f_cb is not None
            bf_dt, bf_da, bf_cs, bf_cb = f_dt, f_da, f_cs, f_cb
            saved = tuple(dict.fromkeys((*saved, bf_dt, bf_da, bf_cs, bf_cb)))
            use_saved_fwd = True
        elif save_inter and phase_mode == "bwd_only":
            src_bn = meta.get("recompute_block_name") or meta.get("fwd_block_name")
            if src_bn:
                bf_dt = st.decl(f"_ssd_f_dt_{src_bn}", (B, nchunks, H, Q), "float32")
                bf_da = st.decl(f"_ssd_f_da_{src_bn}", (B, nchunks, H, Q), "float32")
                bf_cs = st.decl(f"_ssd_f_cs_{src_bn}", (B, nchunks, H, P, N), "float32")
                bf_cb = st.decl(f"_ssd_f_cb_{src_bn}", (B, nchunks, G, Q, Q), "float32")
                saved = tuple(dict.fromkeys((*saved, bf_dt, bf_da, bf_cs, bf_cb)))
                use_saved_fwd = True
        if not use_saved_fwd:
            bf_dt = st.decl(f"_ssd_bf_dt_{bname}", (B, nchunks, H, Q), "float32")
            bf_da = st.decl(f"_ssd_bf_da_{bname}", (B, nchunks, H, Q), "float32")
            bf_cs = st.decl(f"_ssd_bf_cs_{bname}", (B, nchunks, H, P, N), "float32")
            bf_cb = st.decl(f"_ssd_bf_cb_{bname}", (B, nchunks, G, Q, Q), "float32")
            extra_bwd_writes.extend([bf_dt, bf_da, bf_cs, bf_cb])

        # Write matching-dtype SSD gradients directly into autograd bwd_targets to eliminate
        # redundant workspace buffers and DtoD copies/casts (e.g. BF16 dx/dB/dC/dz under act_grad_dtype="bfloat16").
        direct_targets: dict[str, str] = {}
        out_slot_specs: list[tuple[int | None, str, str]] = [
            (0, "dx", io_dt),
            (1, "ddt", sdt.dtype),
            (2, "dA", "float32"),
            (3, "dB", io_dt),
            (4, "dC", io_dt),
            (idx_D, "dD", "float32"),
            (idx_z, "dz", io_dt),
            (idx_db, "ddt_bias", "float32"),
            (idx_init, "dinitial_states", "float32"),
        ]
        for slot, wkey, exp_dt in out_slot_specs:
            if slot is None or slot >= len(bwd_targets):
                continue
            dst_n = bwd_targets[slot]
            if dst_n is None or dst_n in used_direct:
                continue
            if st.sg.specs[dst_n].dtype == exp_dt:
                direct_targets[wkey] = dst_n
                used_direct.add(dst_n)

        def _out_or_decl(wkey: str, scratch_nm: str, shp: tuple[int, ...], dt: str) -> str:
            hit = direct_targets.get(wkey)
            if hit is not None:
                return hit
            return st.decl(scratch_nm, shp, dt)

        bw_map = {
            "dstates": st.decl(f"_ssd_bw_dst_{bname}", (B, nchunks, H, P, N), "float32"),
            "dcb": st.decl(f"_ssd_bw_dcb_{bname}", (B, nchunks, G, Q, Q), "float32"),
            "ddA_sp_partials": st.decl(f"_ssd_bw_dasp_{bname}", (B, nchunks, H, pn_blocks), "float32"),
            "ddA_intra_0": st.decl(f"_ssd_bw_dai0_{bname}", (B, nchunks, H, Q), "float32"),
            "ddA_intra_1": st.decl(f"_ssd_bw_dai1_{bname}", (B, nchunks, H, Q), "float32") if Q == 64 else None,
            "ddt_intra_0": st.decl(f"_ssd_bw_dti0_{bname}", (B, nchunks, H, Q), "float32"),
            "ddt_intra_1": st.decl(f"_ssd_bw_dti1_{bname}", (B, nchunks, H, 32), "float32") if Q == 64 else None,
            "ddA_inter_partials": st.decl(f"_ssd_bw_daip_{bname}", (B, nchunks, H, n_tiles, Q), "float32"),
            "ddt_state_partials": st.decl(f"_ssd_bw_dtsp_{bname}", (B, nchunks, H, n_tiles, Q), "float32"),
            "dA_chunk_partials": st.decl(f"_ssd_bw_dacp_{bname}", (B, nchunks, H), "float32"),
            "ddt_bias_chunk_partials": st.decl(f"_ssd_bw_dbcp_{bname}", (B, nchunks, H), "float32"),
            "dx": _out_or_decl("dx", f"_ssd_bw_dx_{bname}", (B, T, H, P), io_dt),
            "ddt": _out_or_decl("ddt", f"_ssd_bw_ddt_{bname}", (B, T, H), sdt.dtype),
            "dA": _out_or_decl("dA", f"_ssd_bw_dA_{bname}", (H,), "float32"),
            "dB": _out_or_decl("dB", f"_ssd_bw_dB_{bname}", (B, T, G, N), io_dt),
            "dC": _out_or_decl("dC", f"_ssd_bw_dC_{bname}", (B, T, G, N), io_dt),
            "ddt_bias": _out_or_decl("ddt_bias", f"_ssd_bw_ddb_{bname}", (H,), "float32"),
            "dinitial_states": (
                _out_or_decl("dinitial_states", f"_ssd_bw_dinit_{bname}", (B, H, P, N), "float32")
                if has_init
                else None
            ),
            "dD_partials": st.decl(f"_ssd_bw_dDp_{bname}", (B, nchunks, H, d_tiles), "float32") if has_D else None,
            "dD": _out_or_decl("dD", f"_ssd_bw_dD_{bname}", (H,), "float32") if has_D else None,
            "y_pre": st.decl(f"_ssd_bw_ypre_{bname}", (B, T, H, P), io_dt) if has_z else None,
            "dy_pre": st.decl(f"_ssd_bw_dypre_{bname}", (B, T, H, P), io_dt) if has_z else None,
            "dz": _out_or_decl("dz", f"_ssd_bw_dz_{bname}", (B, T, H, P), io_dt) if has_z else None,
        }
        extra_bwd_writes.extend(nm for nm in bw_map.values() if nm is not None and nm not in used_direct)

    if plan_only:
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if bwd_outs else None),
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    dt_softplus = bool(attrs.get("dt_softplus", False))
    dt_limit = tuple(float(v) for v in attrs.get("dt_limit", (0.0, float("inf"))))
    d_dt = st.sg.specs[dn].dtype if dn is not None else "float32"
    db_dt = st.sg.specs[dbn].dtype if dbn is not None else "float32"
    has_dt_lim = dt_limit != (0.0, float("inf"))
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if has_fwd:
        assert f_dt is not None and f_da is not None and f_cs is not None and f_cb is not None
        if st.compile_queue is not None or st.precompile_only:
            fwd_specs = (
                ssd_aot_spec(
                    "chunk_cumsum",
                    tgt,
                    chunk_size=Q,
                    dt_dtype=sdt.dtype,
                    has_dt_bias=has_db,
                    dt_bias_dtype=db_dt,
                    dt_softplus=dt_softplus,
                    has_dt_limit=has_dt_lim,
                    has_doc_id=has_doc,
                ),
                ssd_aot_spec(
                    "chunk_state",
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_doc_id=has_doc,
                    io_dtype=io_dt,
                ),
                ssd_aot_spec("state_passing", tgt, has_doc_id=has_doc),
                ssd_aot_spec("chunk_cb", tgt, chunk_size=Q, dstate=N, io_dtype=io_dt),
                ssd_aot_spec(
                    "chunk_scan_output",
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_D=has_D,
                    d_dtype=d_dt,
                    has_z=has_z,
                    has_doc_id=has_doc,
                    io_dtype=io_dt,
                ),
            )
            _enqueue_or_precompile_aot(st, fwd_specs)

        def _fssd(
            ctx,
            _x=xn,
            _dt=dtn,
            _A=an,
            _B=bn,
            _C=cn,
            _D=dn,
            _z=zn,
            _db=dbn,
            _init=initn,
            _doc=docn,
            _out=outs[0],
            _w_dt=f_dt,
            _w_da=f_da,
            _w_cs=f_cs,
            _w_cb=f_cb,
            _dims=(B, T, H, G, P, N, Q),
            _sp=dt_softplus,
            _lim=dt_limit,
            _tgt=st.cache.target,
        ):
            ws = SSDWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                ngroups=_dims[3],
                headdim=_dims[4],
                dstate=_dims[5],
                chunk_size=_dims[6],
                dt_eff=ctx[_w_dt],
                dA_cumsum=ctx[_w_da],
                chunk_states=ctx[_w_cs],
                cb=ctx[_w_cb],
            )
            _ssd_fwd(
                ctx[_x],
                ctx[_dt],
                ctx[_A],
                ctx[_B],
                ctx[_C],
                chunk_size=_dims[6],
                D=(ctx[_D] if _D is not None else None),
                z=(ctx[_z] if _z is not None else None),
                dt_bias=(ctx[_db] if _db is not None else None),
                dt_softplus=_sp,
                dt_limit=_lim,
                initial_states=(ctx[_init] if _init is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                out=ctx[_out],
                workspace=ws,
                target=_tgt,
            )

        fwd_fn = _fssd

    bwd_fn = None
    if bwd_outs:
        assert do_n is not None and do_bf16 is not None
        assert bf_dt is not None and bf_da is not None and bf_cs is not None and bf_cb is not None
        cast_do = None
        if do_bf16 != do_n and (not st.precompile_only or st.cache._collect_queue is not None):
            cast_do = _make_cast_2d(st.cache, st.sg.specs[do_n].dtype, io_dt, B * T * H, P)

        if st.compile_queue is not None or st.precompile_only:
            bwd_specs = [
                ssd_aot_spec(
                    "bwd_dh_local",
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_doc_id=has_doc,
                    io_dtype=io_dt,
                ),
                ssd_aot_spec("bwd_state_passing", tgt, has_doc_id=has_doc),
                ssd_aot_spec(
                    "bwd_dcb",
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    has_doc_id=has_doc,
                    io_dtype=io_dt,
                ),
                ssd_aot_spec(
                    "bwd_dx",
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_D=has_D,
                    d_dtype=d_dt,
                    has_doc_id=has_doc,
                    io_dtype=io_dt,
                ),
                ssd_aot_spec(
                    "bwd_dc",
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_doc_id=has_doc,
                    io_dtype=io_dt,
                ),
                ssd_aot_spec(
                    "bwd_db",
                    tgt,
                    chunk_size=Q,
                    headdim=P,
                    dstate=N,
                    has_doc_id=has_doc,
                    io_dtype=io_dt,
                ),
                ssd_aot_spec(
                    "bwd_ddt_dA",
                    tgt,
                    chunk_size=Q,
                    dt_dtype=sdt.dtype,
                    has_dt_bias=has_db,
                    dt_bias_dtype=db_dt,
                    dt_softplus=dt_softplus,
                    has_dt_limit=has_dt_lim,
                    n_tiles=n_tiles,
                    has_doc_id=has_doc,
                ),
                ssd_aot_spec("bwd_reduce_head", tgt, has_dt_bias=has_db, has_D=has_D),
            ]
            if phase_mode == "bwd_only" and not use_saved_fwd:
                bwd_specs.extend(
                    [
                        ssd_aot_spec(
                            "chunk_cumsum",
                            tgt,
                            chunk_size=Q,
                            dt_dtype=sdt.dtype,
                            has_dt_bias=has_db,
                            dt_bias_dtype=db_dt,
                            dt_softplus=dt_softplus,
                            has_dt_limit=has_dt_lim,
                            has_doc_id=has_doc,
                        ),
                        ssd_aot_spec(
                            "chunk_state",
                            tgt,
                            chunk_size=Q,
                            headdim=P,
                            dstate=N,
                            has_doc_id=has_doc,
                            io_dtype=io_dt,
                        ),
                        ssd_aot_spec("state_passing", tgt, has_doc_id=has_doc),
                        ssd_aot_spec("chunk_cb", tgt, chunk_size=Q, dstate=N, io_dtype=io_dt),
                    ]
                )
            if has_z:
                bwd_specs.append(
                    ssd_aot_spec(
                        "chunk_scan_output",
                        tgt,
                        chunk_size=Q,
                        headdim=P,
                        dstate=N,
                        has_D=has_D,
                        d_dtype=d_dt,
                        has_z=False,
                        has_doc_id=has_doc,
                        io_dtype=io_dt,
                    )
                )
                bwd_specs.append(ssd_aot_spec("bwd_z_gate", tgt, has_doc_id=has_doc, io_dtype=io_dt))
            _enqueue_or_precompile_aot(st, bwd_specs)

        # Build copy/cast actions from SSDBwdWorkspace outputs into autograd gradient targets
        slot_pairs: list[tuple[int | None, str]] = [
            (0, "dx"),
            (1, "ddt"),
            (2, "dA"),
            (3, "dB"),
            (4, "dC"),
            (idx_D, "dD"),
            (idx_z, "dz"),
            (idx_db, "ddt_bias"),
            (idx_init, "dinitial_states"),
        ]
        copy_actions: list[tuple[str, str, Any]] = []
        for slot, wkey in slot_pairs:
            if slot is None or slot >= len(bwd_targets) or bwd_targets[slot] is None:
                continue
            dst_n = bwd_targets[slot]
            src_n = bw_map[wkey]
            assert src_n is not None and dst_n is not None
            if src_n == dst_n:
                continue
            sp_src, sp_dst = st.sg.specs[src_n], st.sg.specs[dst_n]
            if sp_src.dtype == sp_dst.dtype:
                copy_actions.append((src_n, dst_n, None))
            elif not st.precompile_only or st.cache._collect_queue is not None:
                rows = int(math.prod(sp_dst.shape[:-1])) if len(sp_dst.shape) > 1 else 1
                cols = int(sp_dst.shape[-1])
                ck = _make_cast_2d(st.cache, sp_src.dtype, sp_dst.dtype, rows, cols)
                copy_actions.append((src_n, dst_n, ck))

        def _bssd(
            ctx,
            _x=xn,
            _dt=dtn,
            _A=an,
            _B=bn,
            _C=cn,
            _D=dn,
            _z=zn,
            _db=dbn,
            _init=initn,
            _doc=docn,
            _do=do_n,
            _do16=do_bf16,
            _cdo=cast_do,
            _bf=(bf_dt, bf_da, bf_cs, bf_cb),
            _bw=bw_map,
            _acts=tuple(copy_actions),
            _dims=(B, T, H, G, P, N, Q),
            _dt_dt=sdt.dtype,
            _io_dt=io_dt,
            _flags=(has_D, has_z, dt_softplus, not use_saved_fwd),
            _lim=dt_limit,
            _tgt=st.cache.target,
        ):
            if _cdo is not None:
                _cdo(x=_to_2d(ctx[_do]), y=_to_2d(ctx[_do16]))
            ws = SSDWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                ngroups=_dims[3],
                headdim=_dims[4],
                dstate=_dims[5],
                chunk_size=_dims[6],
                dt_eff=ctx[_bf[0]],
                dA_cumsum=ctx[_bf[1]],
                chunk_states=ctx[_bf[2]],
                cb=ctx[_bf[3]],
            )
            bws = SSDBwdWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                ngroups=_dims[3],
                headdim=_dims[4],
                dstate=_dims[5],
                chunk_size=_dims[6],
                dt_dtype=_dt_dt,
                io_dtype=_io_dt,
                has_D=_flags[0],
                has_z=_flags[1],
                **{k: (ctx[v] if v is not None else None) for k, v in _bw.items()},
            )
            _ssd_bwd(
                ctx[_do16],
                ctx[_x],
                ctx[_dt],
                ctx[_A],
                ctx[_B],
                ctx[_C],
                chunk_size=_dims[6],
                D=(ctx[_D] if _D is not None else None),
                z=(ctx[_z] if _z is not None else None),
                dt_bias=(ctx[_db] if _db is not None else None),
                dt_softplus=_flags[2],
                dt_limit=_lim,
                initial_states=(ctx[_init] if _init is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                workspace=ws,
                bwd_workspace=bws,
                recompute_fwd=_flags[3],
                target=_tgt,
            )
            for src_n, dst_n, ck in _acts:
                if ck is not None:
                    ck(x=_to_2d(ctx[src_n]), y=_to_2d(ctx[dst_n]))
                else:
                    ctx[dst_n].copy_(ctx[src_n])

        bwd_fn = _bssd

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_causal_conv1d(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    from ...ssm import conv1d_aot_spec
    from ...ssm._conv1d import (
        Conv1dBwdWorkspace,
        _get_bwd_fused_kernel,
        _get_bwd_reduce_kernel,
        _get_fwd_kernel,
        causal_conv1d as _conv1d_fwd,
        causal_conv1d_bwd as _conv1d_bwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, wn = ins[0], ins[1]
    idx_bias = attrs.get("idx_bias")
    idx_doc = attrs.get("idx_doc")
    bn = ins[idx_bias] if idx_bias is not None else None
    docn = ins[idx_doc] if idx_doc is not None else None
    silu_f = bool(attrs.get("silu", True))

    sx, sw = st.sg.specs[xn], st.sg.specs[wn]
    B, T, D = (int(v) for v in sx.shape)
    K = int(sw.shape[1])
    has_bias = bn is not None
    has_doc = docn is not None
    has_fwd = phase_mode != "bwd_only"

    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dw_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    db_n = bwd_targets[idx_bias] if (bwd_outs and idx_bias is not None and idx_bias < len(bwd_targets)) else None
    has_bwd = bool(bwd_outs and (dx_n is not None or dw_n is not None or db_n is not None))

    extra_bwd_writes: list[str] = []
    dy_n = bwd_ins[0] if has_bwd else None
    dy_src = dy_n
    ws_dx = dx_n
    ws_dw = dw_n
    ws_db = db_n
    split_t = 1
    dwp_n: str | None = None
    dbp_n: str | None = None
    if has_bwd:
        assert dy_n is not None
        sdy = st.sg.specs[dy_n]
        if sdy.dtype != sx.dtype:
            dy_src = st.decl(f"_conv1d_dy_{bname}", (B, T, D), sx.dtype)
            extra_bwd_writes.append(dy_src)
        if dx_n is None or st.sg.specs[dx_n].dtype != sx.dtype:
            ws_dx = st.decl(f"_conv1d_dx_{bname}", (B, T, D), sx.dtype)
            extra_bwd_writes.append(ws_dx)
        if ws_dw is None:
            ws_dw = st.decl(f"_conv1d_dw_sink_{bname}", (D, K), "float32")
            extra_bwd_writes.append(ws_dw)
        if has_bias and ws_db is None:
            ws_db = st.decl(f"_conv1d_db_sink_{bname}", (D,), "float32")
            extra_bwd_writes.append(ws_db)
        split_t = Conv1dBwdWorkspace.choose_split_t(B, T, D)
        dwp_n = st.decl(f"_conv1d_dwp_{bname}", (B * split_t, K, D), "float32")
        extra_bwd_writes.append(dwp_n)
        if has_bias:
            dbp_n = st.decl(f"_conv1d_dbp_{bname}", (B * split_t, D), "float32")
            extra_bwd_writes.append(dbp_n)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], extra_bwd_writes

    from ...ssm._conv1d_aot import _validate_conv_dtype

    x_dt = _validate_conv_dtype(sx.dtype, "x", "causal_conv1d")
    w_dt = _validate_conv_dtype(sw.dtype, "weight", "causal_conv1d")
    b_dt = _validate_conv_dtype(st.sg.specs[bn].dtype, "bias", "causal_conv1d") if bn is not None else w_dt
    if has_doc and docn is not None and st.sg.specs[docn].dtype != "int32":
        raise TypeError(f"GPU causal_conv1d expects int32 doc_id, got {st.sg.specs[docn].dtype}")

    tgt = str(resolve_target(st.cache.target))
    vec2_choices = (False, True) if (D % 2) == 0 else (False,)
    fwd_fn = None
    if has_fwd:
        if st.compile_queue is not None or st.precompile_only:
            fwd_specs = [
                conv1d_aot_spec(
                    "fwd",
                    tgt,
                    kernel_size=K,
                    dtype=x_dt,
                    weight_dtype=w_dt,
                    has_bias=has_bias,
                    bias_dtype=b_dt,
                    silu=silu_f,
                    has_doc_id=has_doc,
                    vec2=v2,
                )
                for v2 in vec2_choices
            ]
            _enqueue_or_precompile_aot(st, fwd_specs)
        else:
            for v2 in vec2_choices:
                _get_fwd_kernel(tgt, K, x_dt, w_dt, has_bias, b_dt, silu_f, has_doc, vec2=v2)

        def _fconv(
            ctx,
            _x=xn,
            _w=wn,
            _b=bn,
            _doc=docn,
            _out=outs[0],
            _silu=silu_f,
            _tgt=st.cache.target,
        ):
            _conv1d_fwd(
                ctx[_x],
                ctx[_w],
                (ctx[_b] if _b is not None else None),
                silu=_silu,
                doc_id=(ctx[_doc] if _doc is not None else None),
                out=ctx[_out],
                target=_tgt,
            )

        fwd_fn = _fconv

    bwd_fn = None
    if has_bwd:
        assert dy_n is not None and dy_src is not None
        assert ws_dx is not None and ws_dw is not None and dwp_n is not None
        sdy = st.sg.specs[dy_n]
        cast_dy = (
            _make_cast_2d(st.cache, sdy.dtype, x_dt, B * T, D)
            if (dy_src != dy_n and (not st.precompile_only or st.cache._collect_queue is not None))
            else None
        )
        cast_dx = (
            _make_cast_2d(st.cache, x_dt, st.sg.specs[dx_n].dtype, B * T, D)
            if (dx_n is not None and ws_dx != dx_n and (not st.precompile_only or st.cache._collect_queue is not None))
            else None
        )
        dw_dt = _validate_conv_dtype(st.sg.specs[ws_dw].dtype, "dw", "causal_conv1d")
        db_dt = (
            _validate_conv_dtype(st.sg.specs[ws_db].dtype, "dbias", "causal_conv1d")
            if ws_db is not None
            else "float32"
        )

        if st.compile_queue is not None or st.precompile_only:
            bwd_specs = [
                conv1d_aot_spec(
                    "bwd_fused",
                    tgt,
                    kernel_size=K,
                    dtype=x_dt,
                    weight_dtype=w_dt,
                    has_bias=has_bias,
                    bias_dtype=b_dt,
                    silu=silu_f,
                    has_doc_id=has_doc,
                    vec2=v2,
                )
                for v2 in vec2_choices
            ]
            bwd_specs.append(
                conv1d_aot_spec(
                    "bwd_reduce",
                    tgt,
                    kernel_size=K,
                    has_bias=has_bias,
                    dw_dtype=dw_dt,
                    dbias_dtype=db_dt,
                )
            )
            _enqueue_or_precompile_aot(st, bwd_specs)
        else:
            for v2 in vec2_choices:
                _get_bwd_fused_kernel(tgt, K, x_dt, w_dt, has_bias, b_dt, silu_f, has_doc, vec2=v2)
            _get_bwd_reduce_kernel(tgt, K, has_bias, dw_dt, db_dt)

        def _bconv(
            ctx,
            _dy=dy_n,
            _dy_s=dy_src,
            _cdy=cast_dy,
            _x=xn,
            _w=wn,
            _b=bn,
            _doc=docn,
            _ws_dx=ws_dx,
            _ws_dw=ws_dw,
            _ws_db=ws_db,
            _ws_dwp=dwp_n,
            _ws_dbp=dbp_n,
            _dx_out=dx_n,
            _cdx=cast_dx,
            _dims=(B, T, D, K, split_t),
            _dts=(x_dt, dw_dt, db_dt),
            _has_b=has_bias,
            _silu=silu_f,
            _tgt=st.cache.target,
        ):
            if _cdy is not None:
                _cdy(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dy_s]))
            bws = Conv1dBwdWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                channels=_dims[2],
                kernel_size=_dims[3],
                x_dtype=_dts[0],
                has_bias=_has_b,
                dw_dtype=_dts[1],
                dbias_dtype=_dts[2],
                dx=ctx[_ws_dx],
                dw=ctx[_ws_dw],
                dbias=(ctx[_ws_db] if _ws_db is not None else None),
                dw_part=ctx[_ws_dwp],
                db_part=(ctx[_ws_dbp] if _ws_dbp is not None else None),
                split_t=_dims[4],
            )
            _conv1d_bwd(
                ctx[_dy_s],
                ctx[_x],
                ctx[_w],
                (ctx[_b] if _b is not None else None),
                silu=_silu,
                doc_id=(ctx[_doc] if _doc is not None else None),
                bwd_workspace=bws,
                target=_tgt,
            )
            if _cdx is not None and _dx_out is not None:
                _cdx(x=_to_2d(ctx[_ws_dx]), y=_to_2d(ctx[_dx_out]))

        bwd_fn = _bconv

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_gated_deltanet_chunk_scan(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    from ...ssm import gdn_aot_spec
    from ...ssm._fwd import _FP32_OR_BF16, _IO_DTYPES, _validate_f32_or_bf16
    from ...ssm._gdn import (
        GDNBwdWorkspace,
        GDNWorkspace,
        _validate_gdn_dims,
        gated_deltanet_chunk_scan as _gdn_fwd,
        gated_deltanet_chunk_scan_bwd as _gdn_bwd,
    )
    from ...ssm._gdn_cute_common import _select_state_rec_bv_tile

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    qn, kn, vn, gn, bn = ins[0], ins[1], ins[2], ins[3], ins[4]
    idx_init = attrs.get("idx_init")
    idx_doc = attrs.get("idx_doc_id")
    initn = ins[idx_init] if idx_init is not None else None
    docn = ins[idx_doc] if idx_doc is not None else None
    save_inter = bool(attrs.get("save_intermediates", False))
    out_y = outs[0]
    out_fin = outs[1] if len(outs) > 1 else None

    sq, sk, sv, sg_g, sg_b = (
        st.sg.specs[qn],
        st.sg.specs[kn],
        st.sg.specs[vn],
        st.sg.specs[gn],
        st.sg.specs[bn],
    )
    B, T, H, DK = (int(v) for v in sq.shape)
    DV = int(sv.shape[3])
    C = int(attrs.get("chunk_size", 64))
    scale_val = attrs.get("scale")
    io_dt = sq.dtype if sq.dtype in _IO_DTYPES else "bfloat16"

    if plan_only:
        nchunks = (T + C - 1) // C
    else:
        B, T, H, DK, DV, C, nchunks = _validate_gdn_dims(B, T, H, DK, DV, C, "CUDA gated_deltanet_chunk_scan")
        if sq.dtype not in _IO_DTYPES or sk.dtype != sq.dtype or sv.dtype != sq.dtype:
            raise TypeError(
                f"CUDA gated_deltanet_chunk_scan expects matching bfloat16/float16 q/k/v, "
                f"got {sq.dtype}/{sk.dtype}/{sv.dtype}"
            )
        io_dt = sq.dtype
        _validate_f32_or_bf16(sg_g.dtype, "g", "CUDA gated_deltanet_chunk_scan")
        _validate_f32_or_bf16(sg_b.dtype, "beta", "CUDA gated_deltanet_chunk_scan")
        if initn is not None and st.sg.specs[initn].dtype != "float32":
            raise TypeError(
                f"CUDA gated_deltanet_chunk_scan expects float32 initial_state, got {st.sg.specs[initn].dtype}"
            )
        if out_fin is not None and st.sg.specs[out_fin].dtype != "float32":
            raise TypeError(
                f"CUDA gated_deltanet_chunk_scan expects float32 final_state, got {st.sg.specs[out_fin].dtype}"
            )
        if docn is not None and st.sg.specs[docn].dtype != "int32":
            raise TypeError(f"CUDA gated_deltanet_chunk_scan expects int32 doc_id, got {st.sg.specs[docn].dtype}")

    has_fwd = phase_mode != "bwd_only"
    has_init = initn is not None
    has_doc = docn is not None

    saved = meta["saved"]
    extra_fwd_writes: list[str] = []
    f_gcs = f_beff = f_tmat = f_wmat = f_ucorr = f_hst = None
    if has_fwd:
        f_gcs = st.decl(f"_gdn_f_gcs_{bname}", (B, nchunks, H, C), "float32")
        f_beff = st.decl(f"_gdn_f_beff_{bname}", (B, nchunks, H, C), "float32")
        f_tmat = st.decl(f"_gdn_f_tmat_{bname}", (B, nchunks, H, C, C), "float32")
        f_wmat = st.decl(f"_gdn_f_wmat_{bname}", (B, nchunks, H, C, DK), io_dt)
        f_ucorr = st.decl(f"_gdn_f_ucorr_{bname}", (B, nchunks, H, C, DV), io_dt)
        f_hst = st.decl(f"_gdn_f_hst_{bname}", (B, nchunks, H, DK, DV), "float32")
        extra_fwd_writes.extend([f_gcs, f_beff, f_tmat, f_wmat, f_ucorr, f_hst])

    do_key = f"d_{_orig_name(out_y)}"
    dfin_key = f"d_{_orig_name(out_fin)}" if out_fin is not None else None
    do_n = do_key if (bwd_outs and do_key in bwd_ins) else None
    dfin_n = dfin_key if (bwd_outs and dfin_key is not None and dfin_key in bwd_ins) else None
    has_bwd = bool(bwd_outs and (do_n is not None or dfin_n is not None))

    extra_bwd_writes: list[str] = []
    do_src = do_n
    dfin_src = dfin_n
    zero_do = False
    bf_gcs = bf_beff = bf_tmat = bf_wmat = bf_ucorr = bf_hst = None
    use_saved_fwd = False
    bw_map: dict[str, str | None] = {}
    used_direct: set[str] = set()
    bw_dg_dt = sg_g.dtype if sg_g.dtype in _FP32_OR_BF16 else "float32"
    bw_db_dt = sg_b.dtype if sg_b.dtype in _FP32_OR_BF16 else "float32"
    k_tiles = max(1, DK // 64)
    v_tiles = max(1, DV // 64)
    sv_tiles = max(1, DV // 32)

    if has_bwd:
        if do_n is None:
            do_src = st.decl(f"_gdn_do_zero_{bname}", (B, T, H, DV), io_dt)
            extra_bwd_writes.append(do_src)
            zero_do = True
        elif st.sg.specs[do_n].dtype != io_dt:
            if io_dt == "bfloat16":
                do_src = st.ensure_bf16_scratch(do_n)
            else:
                do_src = st.decl(f"_gdn_do_f16_{bname}", (B, T, H, DV), io_dt)
            extra_bwd_writes.append(do_src)

        if dfin_n is not None and st.sg.specs[dfin_n].dtype != "float32":
            dfin_src = st.decl(f"_gdn_dfin_f32_{bname}", (B, H, DK, DV), "float32")
            extra_bwd_writes.append(dfin_src)

        # Retain forward GDNWorkspace across fwd -> bwd when save_intermediates=True
        # (recompute_fwd=False); otherwise recompute into bwd-local scratch workspace.
        if save_inter and has_fwd:
            assert (
                f_gcs is not None
                and f_beff is not None
                and f_tmat is not None
                and f_wmat is not None
                and f_ucorr is not None
                and f_hst is not None
            )
            bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst = (
                f_gcs,
                f_beff,
                f_tmat,
                f_wmat,
                f_ucorr,
                f_hst,
            )
            saved = tuple(dict.fromkeys((*saved, bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst)))
            use_saved_fwd = True
        elif save_inter and phase_mode == "bwd_only":
            src_bn = meta.get("recompute_block_name") or meta.get("fwd_block_name")
            if src_bn:
                bf_gcs = st.decl(f"_gdn_f_gcs_{src_bn}", (B, nchunks, H, C), "float32")
                bf_beff = st.decl(f"_gdn_f_beff_{src_bn}", (B, nchunks, H, C), "float32")
                bf_tmat = st.decl(f"_gdn_f_tmat_{src_bn}", (B, nchunks, H, C, C), "float32")
                bf_wmat = st.decl(f"_gdn_f_wmat_{src_bn}", (B, nchunks, H, C, DK), io_dt)
                bf_ucorr = st.decl(f"_gdn_f_ucorr_{src_bn}", (B, nchunks, H, C, DV), io_dt)
                bf_hst = st.decl(f"_gdn_f_hst_{src_bn}", (B, nchunks, H, DK, DV), "float32")
                saved = tuple(dict.fromkeys((*saved, bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst)))
                use_saved_fwd = True
        if not use_saved_fwd:
            bf_gcs = st.decl(f"_gdn_bf_gcs_{bname}", (B, nchunks, H, C), "float32")
            bf_beff = st.decl(f"_gdn_bf_beff_{bname}", (B, nchunks, H, C), "float32")
            bf_tmat = st.decl(f"_gdn_bf_tmat_{bname}", (B, nchunks, H, C, C), "float32")
            bf_wmat = st.decl(f"_gdn_bf_wmat_{bname}", (B, nchunks, H, C, DK), io_dt)
            bf_ucorr = st.decl(f"_gdn_bf_ucorr_{bname}", (B, nchunks, H, C, DV), io_dt)
            bf_hst = st.decl(f"_gdn_bf_hst_{bname}", (B, nchunks, H, DK, DV), "float32")
            extra_bwd_writes.extend([bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst])

        # Write matching-dtype GDN gradients directly into autograd bwd_targets to eliminate
        # redundant workspace buffers and DtoD copies/casts.
        direct_targets: dict[str, str] = {}
        out_slot_specs: list[tuple[int | None, str, tuple[str, ...]]] = [
            (0, "dq", (io_dt,)),
            (1, "dk", (io_dt,)),
            (2, "dv", (io_dt,)),
            (3, "dg", _FP32_OR_BF16),
            (4, "dbeta", _FP32_OR_BF16),
            (idx_init, "dinitial_state", ("float32",)),
        ]
        for slot, wkey, allowed_dts in out_slot_specs:
            if slot is None or slot >= len(bwd_targets):
                continue
            dst_n = bwd_targets[slot]
            if dst_n is None or dst_n in used_direct:
                continue
            if st.sg.specs[dst_n].dtype in allowed_dts:
                direct_targets[wkey] = dst_n
                used_direct.add(dst_n)

        def _out_or_decl(wkey: str, scratch_nm: str, shp: tuple[int, ...], dt: str) -> str:
            hit = direct_targets.get(wkey)
            if hit is not None:
                return hit
            return st.decl(scratch_nm, shp, dt)

        bw_map = {
            "dh_states": st.decl(f"_gdn_bw_dh_{bname}", (B, nchunks, H, DK, DV), "float32"),
            "du_corr": st.decl(f"_gdn_bw_duc_{bname}", (B, nchunks, H, C, DV), io_dt),
            "r_bar": st.decl(f"_gdn_bw_rbar_{bname}", (B, nchunks, H, C, DV), io_dt),
            "dm_mat": st.decl(f"_gdn_bw_dm_{bname}", (B, nchunks, H, C, C), "float32"),
            "sa_mat": st.decl(f"_gdn_bw_sa_{bname}", (B, nchunks, H, C, C), "float32"),
            "dg_carry_part": st.decl(f"_gdn_bw_dgcp_{bname}", (B, nchunks, H, sv_tiles), "float32"),
            "dg_q_part": st.decl(f"_gdn_bw_dgqp_{bname}", (B, nchunks, H, k_tiles, C), "float32"),
            "dbeta_u_part": st.decl(f"_gdn_bw_dbup_{bname}", (B, nchunks, H, v_tiles, C), "float32"),
            "dbeta_k_part": st.decl(f"_gdn_bw_dbkp_{bname}", (B, nchunks, H, k_tiles, C), "float32"),
            "dg_kstate_part": st.decl(f"_gdn_bw_dgks_{bname}", (B, nchunks, H, k_tiles, C), "float32"),
            "dg_kneg_part": st.decl(f"_gdn_bw_dgkn_{bname}", (B, nchunks, H, k_tiles, C), "float32"),
            "dq": _out_or_decl("dq", f"_gdn_bw_dq_{bname}", (B, T, H, DK), io_dt),
            "dk": _out_or_decl("dk", f"_gdn_bw_dk_{bname}", (B, T, H, DK), io_dt),
            "dv": _out_or_decl("dv", f"_gdn_bw_dv_{bname}", (B, T, H, DV), io_dt),
            "dg": _out_or_decl("dg", f"_gdn_bw_dg_{bname}", (B, T, H), bw_dg_dt),
            "dbeta": _out_or_decl("dbeta", f"_gdn_bw_dbeta_{bname}", (B, T, H), bw_db_dt),
            "dinitial_state": (
                _out_or_decl("dinitial_state", f"_gdn_bw_dinit_{bname}", (B, H, DK, DV), "float32")
                if has_init
                else None
            ),
        }
        dg_nm = bw_map["dg"]
        db_nm = bw_map["dbeta"]
        assert dg_nm is not None and db_nm is not None
        bw_dg_dt = st.sg.specs[dg_nm].dtype
        bw_db_dt = st.sg.specs[db_nm].dtype
        extra_bwd_writes.extend(nm for nm in bw_map.values() if nm is not None and nm not in used_direct)

    if plan_only:
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if has_bwd else None),
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        assert (
            f_gcs is not None
            and f_beff is not None
            and f_tmat is not None
            and f_wmat is not None
            and f_ucorr is not None
            and f_hst is not None
        )
        if st.compile_queue is not None or st.precompile_only:
            fwd_specs = (
                gdn_aot_spec(
                    "chunk_cumsum",
                    tgt,
                    chunk_size=C,
                    g_dtype=sg_g.dtype,
                    beta_dtype=sg_b.dtype,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "chunk_a", tgt, chunk_size=C, d_k=DK, io_dtype=io_dt, has_doc_id=has_doc, pdl=use_pdl
                ),
                gdn_aot_spec("tri_inv", tgt, chunk_size=C, pdl=use_pdl),
                gdn_aot_spec(
                    "chunk_tx",
                    tgt,
                    chunk_size=C,
                    dim=DK,
                    mode="w",
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "chunk_tx",
                    tgt,
                    chunk_size=C,
                    dim=DV,
                    mode="u",
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "state_recurrence",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                    bv_tile=_select_state_rec_bv_tile(B, H, DV),
                ),
                gdn_aot_spec(
                    "chunk_output",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
            )
            _enqueue_or_precompile_aot(st, fwd_specs)

        def _fgdn(
            ctx,
            _q=qn,
            _k=kn,
            _v=vn,
            _g=gn,
            _beta=bn,
            _init=initn,
            _doc=docn,
            _out_y=out_y,
            _out_fin=out_fin,
            _ws_nms=(f_gcs, f_beff, f_tmat, f_wmat, f_ucorr, f_hst),
            _dims=(B, T, H, DK, DV, C),
            _io_dt=io_dt,
            _scale=scale_val,
            _tgt=st.cache.target,
            _pdl=use_pdl,
        ):
            ws = GDNWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                d_k=_dims[3],
                d_v=_dims[4],
                chunk_size=_dims[5],
                io_dtype=_io_dt,
                g_cumsum=ctx[_ws_nms[0]],
                beta_eff=ctx[_ws_nms[1]],
                t_mat=ctx[_ws_nms[2]],
                w_mat=ctx[_ws_nms[3]],
                u_corr=ctx[_ws_nms[4]],
                h_states=ctx[_ws_nms[5]],
            )
            _gdn_fwd(
                ctx[_q],
                ctx[_k],
                ctx[_v],
                ctx[_g],
                ctx[_beta],
                initial_state=(ctx[_init] if _init is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                chunk_size=_dims[5],
                scale=_scale,
                return_final_state=(_out_fin is not None),
                out=ctx[_out_y],
                final_state=(ctx[_out_fin] if _out_fin is not None else None),
                workspace=ws,
                target=_tgt,
                pdl=_pdl,
            )

        fwd_fn = _fgdn

    bwd_fn = None
    if has_bwd:
        assert do_src is not None
        assert (
            bf_gcs is not None
            and bf_beff is not None
            and bf_tmat is not None
            and bf_wmat is not None
            and bf_ucorr is not None
            and bf_hst is not None
        )
        cast_do = None
        if do_n is not None and do_src != do_n and (not st.precompile_only or st.cache._collect_queue is not None):
            cast_do = _make_cast_2d(st.cache, st.sg.specs[do_n].dtype, io_dt, B * T * H, DV, pdl=use_pdl)
        cast_dfin = None
        if (
            dfin_n is not None
            and dfin_src is not None
            and dfin_src != dfin_n
            and (not st.precompile_only or st.cache._collect_queue is not None)
        ):
            cast_dfin = _make_cast_2d(
                st.cache, st.sg.specs[dfin_n].dtype, "float32", B * H * DK, DV, pdl=use_pdl
            )

        if st.compile_queue is not None or st.precompile_only:
            bwd_specs = [
                gdn_aot_spec(
                    "bwd_du_intra",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "bwd_state_recurrence",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "chunk_tx",
                    tgt,
                    chunk_size=C,
                    dim=DV,
                    mode="bwd_r",
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "bwd_dm_da", tgt, chunk_size=C, d_v=DV, io_dtype=io_dt, has_doc_id=has_doc, pdl=use_pdl
                ),
                gdn_aot_spec(
                    "bwd_dq",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "bwd_dk",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdn_aot_spec(
                    "bwd_dg_dbeta",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    g_dtype=bw_dg_dt,
                    beta_dtype=bw_db_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
            ]
            if phase_mode == "bwd_only" and not use_saved_fwd:
                bwd_specs.extend(
                    [
                        gdn_aot_spec(
                            "chunk_cumsum",
                            tgt,
                            chunk_size=C,
                            g_dtype=sg_g.dtype,
                            beta_dtype=sg_b.dtype,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdn_aot_spec(
                            "chunk_a",
                            tgt,
                            chunk_size=C,
                            d_k=DK,
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdn_aot_spec("tri_inv", tgt, chunk_size=C, pdl=use_pdl),
                        gdn_aot_spec(
                            "chunk_tx",
                            tgt,
                            chunk_size=C,
                            dim=DK,
                            mode="w",
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdn_aot_spec(
                            "chunk_tx",
                            tgt,
                            chunk_size=C,
                            dim=DV,
                            mode="u",
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdn_aot_spec(
                            "state_recurrence",
                            tgt,
                            chunk_size=C,
                            d_k=DK,
                            d_v=DV,
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                            bv_tile=_select_state_rec_bv_tile(B, H, DV),
                        ),
                    ]
                )
            _enqueue_or_precompile_aot(st, bwd_specs)

        slot_pairs: list[tuple[int | None, str]] = [
            (0, "dq"),
            (1, "dk"),
            (2, "dv"),
            (3, "dg"),
            (4, "dbeta"),
            (idx_init, "dinitial_state"),
        ]
        copy_actions: list[tuple[str, str, Any]] = []
        for slot, wkey in slot_pairs:
            if slot is None or slot >= len(bwd_targets) or bwd_targets[slot] is None:
                continue
            dst_n = bwd_targets[slot]
            src_n = bw_map[wkey]
            assert src_n is not None and dst_n is not None
            if src_n == dst_n:
                continue
            sp_src, sp_dst = st.sg.specs[src_n], st.sg.specs[dst_n]
            if sp_src.dtype == sp_dst.dtype:
                copy_actions.append((src_n, dst_n, None))
            elif not st.precompile_only or st.cache._collect_queue is not None:
                rows = int(math.prod(sp_dst.shape[:-1])) if len(sp_dst.shape) > 1 else 1
                cols = int(sp_dst.shape[-1])
                ck = _make_cast_2d(st.cache, sp_src.dtype, sp_dst.dtype, rows, cols, pdl=use_pdl)
                copy_actions.append((src_n, dst_n, ck))

        def _bgdn(
            ctx,
            _q=qn,
            _k=kn,
            _v=vn,
            _g=gn,
            _beta=bn,
            _init=initn,
            _doc=docn,
            _do=do_n,
            _do_s=do_src,
            _zero_do=zero_do,
            _cdo=cast_do,
            _dfin=dfin_n,
            _dfin_s=dfin_src,
            _cdfin=cast_dfin,
            _bf=(bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst),
            _bw=bw_map,
            _acts=tuple(copy_actions),
            _dims=(B, T, H, DK, DV, C),
            _dts=(io_dt, bw_dg_dt, bw_db_dt),
            _recomp=not use_saved_fwd,
            _scale=scale_val,
            _tgt=st.cache.target,
            _pdl=use_pdl,
        ):
            if _zero_do:
                ctx[_do_s].fill_(0.0)
            elif _cdo is not None and _do is not None:
                _cdo(x=_to_2d(ctx[_do]), y=_to_2d(ctx[_do_s]))
            if _cdfin is not None and _dfin is not None and _dfin_s is not None:
                _cdfin(x=_to_2d(ctx[_dfin]), y=_to_2d(ctx[_dfin_s]))
            ws = GDNWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                d_k=_dims[3],
                d_v=_dims[4],
                chunk_size=_dims[5],
                io_dtype=_dts[0],
                g_cumsum=ctx[_bf[0]],
                beta_eff=ctx[_bf[1]],
                t_mat=ctx[_bf[2]],
                w_mat=ctx[_bf[3]],
                u_corr=ctx[_bf[4]],
                h_states=ctx[_bf[5]],
            )
            bws = GDNBwdWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads=_dims[2],
                d_k=_dims[3],
                d_v=_dims[4],
                chunk_size=_dims[5],
                io_dtype=_dts[0],
                g_dtype=_dts[1],
                beta_dtype=_dts[2],
                **{k: (ctx[v] if v is not None else None) for k, v in _bw.items()},
            )
            _gdn_bwd(
                ctx[_do_s],
                ctx[_q],
                ctx[_k],
                ctx[_v],
                ctx[_g],
                ctx[_beta],
                initial_state=(ctx[_init] if _init is not None else None),
                dfinal_state=(ctx[_dfin_s] if _dfin_s is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                chunk_size=_dims[5],
                scale=_scale,
                workspace=ws,
                bwd_workspace=bws,
                recompute_fwd=_recomp,
                target=_tgt,
                pdl=_pdl,
            )
            for src_n, dst_n, ck in _acts:
                if ck is not None:
                    ck(x=_to_2d(ctx[src_n]), y=_to_2d(ctx[dst_n]))
                else:
                    ctx[dst_n].copy_(ctx[src_n])

        bwd_fn = _bgdn

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_gated_deltaproduct_chunk_scan(
    st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False
):
    from ...ssm import gdp_aot_spec
    from ...ssm._fwd import _FP32_OR_BF16, _IO_DTYPES, _validate_f32_or_bf16
    from ...ssm._gdn_cute_common import _select_state_rec_bv_tile
    from ...ssm._gdp import (
        GDPBwdWorkspace,
        GDPWorkspace,
        _validate_gdp_dims,
        gated_deltaproduct_chunk_scan as _gdp_fwd,
        gated_deltaproduct_chunk_scan_bwd as _gdp_bwd,
    )

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    qn, kn, vn, gn, bn = ins[0], ins[1], ins[2], ins[3], ins[4]
    idx_init = attrs.get("idx_init")
    idx_doc = attrs.get("idx_doc_id")
    initn = ins[idx_init] if idx_init is not None else None
    docn = ins[idx_doc] if idx_doc is not None else None
    save_inter = bool(attrs.get("save_intermediates", False))
    out_y = outs[0]
    out_fin = outs[1] if len(outs) > 1 else None

    sq, sk, sv, sg_g, sg_b = (
        st.sg.specs[qn],
        st.sg.specs[kn],
        st.sg.specs[vn],
        st.sg.specs[gn],
        st.sg.specs[bn],
    )
    B, T, Hk, DK = (int(v) for v in sq.shape)
    nh = int(attrs.get("n_h", sk.shape[2]))
    Hv, DV = int(sv.shape[3]), int(sv.shape[4])
    C = int(attrs.get("chunk_size", 64))
    scale_val = attrs.get("scale")
    io_dt = sq.dtype if sq.dtype in _IO_DTYPES else "bfloat16"

    if plan_only:
        nchunks = (T * nh + C - 1) // C
    else:
        B, T, Hk, Hv, DK, DV, nh, C, nchunks = _validate_gdp_dims(
            B, T, Hk, Hv, DK, DV, nh, C, "CUDA gated_deltaproduct_chunk_scan"
        )
        if sq.dtype not in _IO_DTYPES or sk.dtype != sq.dtype or sv.dtype != sq.dtype:
            raise TypeError(
                f"CUDA gated_deltaproduct_chunk_scan expects matching bfloat16/float16 q/k/v, "
                f"got {sq.dtype}/{sk.dtype}/{sv.dtype}"
            )
        io_dt = sq.dtype
        _validate_f32_or_bf16(sg_g.dtype, "g", "CUDA gated_deltaproduct_chunk_scan")
        _validate_f32_or_bf16(sg_b.dtype, "beta", "CUDA gated_deltaproduct_chunk_scan")
        if initn is not None and st.sg.specs[initn].dtype != "float32":
            raise TypeError(
                f"CUDA gated_deltaproduct_chunk_scan expects float32 initial_state, got {st.sg.specs[initn].dtype}"
            )
        if out_fin is not None and st.sg.specs[out_fin].dtype != "float32":
            raise TypeError(
                f"CUDA gated_deltaproduct_chunk_scan expects float32 final_state, got {st.sg.specs[out_fin].dtype}"
            )
        if docn is not None and st.sg.specs[docn].dtype != "int32":
            raise TypeError(
                f"CUDA gated_deltaproduct_chunk_scan expects int32 doc_id, got {st.sg.specs[docn].dtype}"
            )

    has_fwd = phase_mode != "bwd_only"
    has_init = initn is not None
    has_doc = docn is not None
    need_gqa = Hv > Hk

    saved = meta["saved"]
    extra_fwd_writes: list[str] = []
    f_gcs = f_beff = f_tmat = f_wmat = f_ucorr = f_hst = None
    if has_fwd:
        f_gcs = st.decl(f"_gdp_f_gcs_{bname}", (B, nchunks, Hv, C), "float32")
        f_beff = st.decl(f"_gdp_f_beff_{bname}", (B, nchunks, Hv, C), "float32")
        f_tmat = st.decl(f"_gdp_f_tmat_{bname}", (B, nchunks, Hv, C, C), "float32")
        f_wmat = st.decl(f"_gdp_f_wmat_{bname}", (B, nchunks, Hv, C, DK), io_dt)
        f_ucorr = st.decl(f"_gdp_f_ucorr_{bname}", (B, nchunks, Hv, C, DV), io_dt)
        f_hst = st.decl(f"_gdp_f_hst_{bname}", (B, nchunks, Hv, DK, DV), "float32")
        extra_fwd_writes.extend([f_gcs, f_beff, f_tmat, f_wmat, f_ucorr, f_hst])

    do_key = f"d_{_orig_name(out_y)}"
    dfin_key = f"d_{_orig_name(out_fin)}" if out_fin is not None else None
    do_n = do_key if (bwd_outs and do_key in bwd_ins) else None
    dfin_n = dfin_key if (bwd_outs and dfin_key is not None and dfin_key in bwd_ins) else None
    has_bwd = bool(bwd_outs and (do_n is not None or dfin_n is not None))

    extra_bwd_writes: list[str] = []
    do_src = do_n
    dfin_src = dfin_n
    zero_do = False
    bf_gcs = bf_beff = bf_tmat = bf_wmat = bf_ucorr = bf_hst = None
    use_saved_fwd = False
    bw_map: dict[str, str | None] = {}
    used_direct: set[str] = set()
    bw_dg_dt = sg_g.dtype if sg_g.dtype in _FP32_OR_BF16 else "float32"
    bw_db_dt = sg_b.dtype if sg_b.dtype in _FP32_OR_BF16 else "float32"
    k_tiles = max(1, DK // 64)
    v_tiles = max(1, DV // 64)
    sv_tiles = max(1, DV // 32)

    if has_bwd:
        if do_n is None:
            do_src = st.decl(f"_gdp_do_zero_{bname}", (B, T, Hv, DV), io_dt)
            extra_bwd_writes.append(do_src)
            zero_do = True
        elif st.sg.specs[do_n].dtype != io_dt:
            if io_dt == "bfloat16":
                do_src = st.ensure_bf16_scratch(do_n)
            else:
                do_src = st.decl(f"_gdp_do_f16_{bname}", (B, T, Hv, DV), io_dt)
            extra_bwd_writes.append(do_src)

        if dfin_n is not None and st.sg.specs[dfin_n].dtype != "float32":
            dfin_src = st.decl(f"_gdp_dfin_f32_{bname}", (B, Hv, DK, DV), "float32")
            extra_bwd_writes.append(dfin_src)

        if save_inter and has_fwd:
            assert (
                f_gcs is not None
                and f_beff is not None
                and f_tmat is not None
                and f_wmat is not None
                and f_ucorr is not None
                and f_hst is not None
            )
            bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst = (
                f_gcs,
                f_beff,
                f_tmat,
                f_wmat,
                f_ucorr,
                f_hst,
            )
            saved = tuple(dict.fromkeys((*saved, bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst)))
            use_saved_fwd = True
        elif save_inter and phase_mode == "bwd_only":
            src_bn = meta.get("recompute_block_name") or meta.get("fwd_block_name")
            if src_bn:
                bf_gcs = st.decl(f"_gdp_f_gcs_{src_bn}", (B, nchunks, Hv, C), "float32")
                bf_beff = st.decl(f"_gdp_f_beff_{src_bn}", (B, nchunks, Hv, C), "float32")
                bf_tmat = st.decl(f"_gdp_f_tmat_{src_bn}", (B, nchunks, Hv, C, C), "float32")
                bf_wmat = st.decl(f"_gdp_f_wmat_{src_bn}", (B, nchunks, Hv, C, DK), io_dt)
                bf_ucorr = st.decl(f"_gdp_f_ucorr_{src_bn}", (B, nchunks, Hv, C, DV), io_dt)
                bf_hst = st.decl(f"_gdp_f_hst_{src_bn}", (B, nchunks, Hv, DK, DV), "float32")
                saved = tuple(dict.fromkeys((*saved, bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst)))
                use_saved_fwd = True
        if not use_saved_fwd:
            bf_gcs = st.decl(f"_gdp_bf_gcs_{bname}", (B, nchunks, Hv, C), "float32")
            bf_beff = st.decl(f"_gdp_bf_beff_{bname}", (B, nchunks, Hv, C), "float32")
            bf_tmat = st.decl(f"_gdp_bf_tmat_{bname}", (B, nchunks, Hv, C, C), "float32")
            bf_wmat = st.decl(f"_gdp_bf_wmat_{bname}", (B, nchunks, Hv, C, DK), io_dt)
            bf_ucorr = st.decl(f"_gdp_bf_ucorr_{bname}", (B, nchunks, Hv, C, DV), io_dt)
            bf_hst = st.decl(f"_gdp_bf_hst_{bname}", (B, nchunks, Hv, DK, DV), "float32")
            extra_bwd_writes.extend([bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst])

        direct_targets: dict[str, str] = {}
        out_slot_specs: list[tuple[int | None, str, tuple[str, ...]]] = [
            (0, "dq", (io_dt,)),
            (1, "dk", (io_dt,)),
            (2, "dv", (io_dt,)),
            (3, "dg", _FP32_OR_BF16),
            (4, "dbeta", _FP32_OR_BF16),
            (idx_init, "dinitial_state", ("float32",)),
        ]
        for slot, wkey, allowed_dts in out_slot_specs:
            if slot is None or slot >= len(bwd_targets):
                continue
            dst_n = bwd_targets[slot]
            if dst_n is None or dst_n in used_direct:
                continue
            if st.sg.specs[dst_n].dtype in allowed_dts:
                direct_targets[wkey] = dst_n
                used_direct.add(dst_n)

        def _out_or_decl(wkey: str, scratch_nm: str, shp: tuple[int, ...], dt: str) -> str:
            hit = direct_targets.get(wkey)
            if hit is not None:
                return hit
            return st.decl(scratch_nm, shp, dt)

        bw_map = {
            "dh_states": st.decl(f"_gdp_bw_dh_{bname}", (B, nchunks, Hv, DK, DV), "float32"),
            "du_corr": st.decl(f"_gdp_bw_duc_{bname}", (B, nchunks, Hv, C, DV), io_dt),
            "r_bar": st.decl(f"_gdp_bw_rbar_{bname}", (B, nchunks, Hv, C, DV), io_dt),
            "dm_mat": st.decl(f"_gdp_bw_dm_{bname}", (B, nchunks, Hv, C, C), "float32"),
            "sa_mat": st.decl(f"_gdp_bw_sa_{bname}", (B, nchunks, Hv, C, C), "float32"),
            "dg_carry_part": st.decl(f"_gdp_bw_dgcp_{bname}", (B, nchunks, Hv, sv_tiles), "float32"),
            "dg_q_part": st.decl(f"_gdp_bw_dgqp_{bname}", (B, nchunks, Hv, k_tiles, C), "float32"),
            "dbeta_u_part": st.decl(f"_gdp_bw_dbup_{bname}", (B, nchunks, Hv, v_tiles, C), "float32"),
            "dbeta_k_part": st.decl(f"_gdp_bw_dbkp_{bname}", (B, nchunks, Hv, k_tiles, C), "float32"),
            "dg_kstate_part": st.decl(f"_gdp_bw_dgks_{bname}", (B, nchunks, Hv, k_tiles, C), "float32"),
            "dg_kneg_part": st.decl(f"_gdp_bw_dgkn_{bname}", (B, nchunks, Hv, k_tiles, C), "float32"),
            "dq_hv": st.decl(f"_gdp_bw_dqhv_{bname}", (B, T, Hv, DK), io_dt) if need_gqa else None,
            "dk_hv": st.decl(f"_gdp_bw_dkhv_{bname}", (B, T, nh, Hv, DK), io_dt) if need_gqa else None,
            "dq": _out_or_decl("dq", f"_gdp_bw_dq_{bname}", (B, T, Hk, DK), io_dt),
            "dk": _out_or_decl("dk", f"_gdp_bw_dk_{bname}", (B, T, nh, Hk, DK), io_dt),
            "dv": _out_or_decl("dv", f"_gdp_bw_dv_{bname}", (B, T, nh, Hv, DV), io_dt),
            "dg": _out_or_decl("dg", f"_gdp_bw_dg_{bname}", (B, T, Hv), bw_dg_dt),
            "dbeta": _out_or_decl("dbeta", f"_gdp_bw_dbeta_{bname}", (B, T, nh, Hv), bw_db_dt),
            "dinitial_state": (
                _out_or_decl("dinitial_state", f"_gdp_bw_dinit_{bname}", (B, Hv, DK, DV), "float32")
                if has_init
                else None
            ),
        }
        dg_nm = bw_map["dg"]
        db_nm = bw_map["dbeta"]
        assert dg_nm is not None and db_nm is not None
        bw_dg_dt = st.sg.specs[dg_nm].dtype
        bw_db_dt = st.sg.specs[db_nm].dtype
        extra_bwd_writes.extend(nm for nm in bw_map.values() if nm is not None and nm not in used_direct)

    if plan_only:
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if has_bwd else None),
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        assert (
            f_gcs is not None
            and f_beff is not None
            and f_tmat is not None
            and f_wmat is not None
            and f_ucorr is not None
            and f_hst is not None
        )
        if st.compile_queue is not None or st.precompile_only:
            fwd_specs = (
                gdp_aot_spec(
                    "chunk_cumsum",
                    tgt,
                    chunk_size=C,
                    n_h=nh,
                    g_dtype=sg_g.dtype,
                    beta_dtype=sg_b.dtype,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "chunk_a",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec("tri_inv", tgt, chunk_size=C, pdl=use_pdl),
                gdp_aot_spec(
                    "chunk_tx",
                    tgt,
                    chunk_size=C,
                    dim=DK,
                    mode="w",
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "chunk_tx",
                    tgt,
                    chunk_size=C,
                    dim=DV,
                    mode="u",
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "state_recurrence",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                    bv_tile=_select_state_rec_bv_tile(B, Hv, DV),
                ),
                gdp_aot_spec(
                    "chunk_output",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
            )
            _enqueue_or_precompile_aot(st, fwd_specs)

        def _fgdp(
            ctx,
            _q=qn,
            _k=kn,
            _v=vn,
            _g=gn,
            _beta=bn,
            _init=initn,
            _doc=docn,
            _out_y=out_y,
            _out_fin=out_fin,
            _ws_nms=(f_gcs, f_beff, f_tmat, f_wmat, f_ucorr, f_hst),
            _dims=(B, T, Hv, DK, DV, nh, C),
            _io_dt=io_dt,
            _scale=scale_val,
            _tgt=st.cache.target,
            _pdl=use_pdl,
        ):
            ws = GDPWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads_v=_dims[2],
                d_k=_dims[3],
                d_v=_dims[4],
                n_h=_dims[5],
                chunk_size=_dims[6],
                io_dtype=_io_dt,
                g_cumsum=ctx[_ws_nms[0]],
                beta_eff=ctx[_ws_nms[1]],
                t_mat=ctx[_ws_nms[2]],
                w_mat=ctx[_ws_nms[3]],
                u_corr=ctx[_ws_nms[4]],
                h_states=ctx[_ws_nms[5]],
            )
            _gdp_fwd(
                ctx[_q],
                ctx[_k],
                ctx[_v],
                ctx[_g],
                ctx[_beta],
                n_h=_dims[5],
                initial_state=(ctx[_init] if _init is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                chunk_size=_dims[6],
                scale=_scale,
                return_final_state=(_out_fin is not None),
                out=ctx[_out_y],
                final_state=(ctx[_out_fin] if _out_fin is not None else None),
                workspace=ws,
                target=_tgt,
                pdl=_pdl,
            )

        fwd_fn = _fgdp

    bwd_fn = None
    if has_bwd:
        assert do_src is not None
        assert (
            bf_gcs is not None
            and bf_beff is not None
            and bf_tmat is not None
            and bf_wmat is not None
            and bf_ucorr is not None
            and bf_hst is not None
        )
        cast_do = None
        if do_n is not None and do_src != do_n and (not st.precompile_only or st.cache._collect_queue is not None):
            cast_do = _make_cast_2d(st.cache, st.sg.specs[do_n].dtype, io_dt, B * T * Hv, DV, pdl=use_pdl)
        cast_dfin = None
        if (
            dfin_n is not None
            and dfin_src is not None
            and dfin_src != dfin_n
            and (not st.precompile_only or st.cache._collect_queue is not None)
        ):
            cast_dfin = _make_cast_2d(
                st.cache, st.sg.specs[dfin_n].dtype, "float32", B * Hv * DK, DV, pdl=use_pdl
            )

        if st.compile_queue is not None or st.precompile_only:
            bwd_specs = [
                gdp_aot_spec(
                    "bwd_du_intra",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "bwd_state_recurrence",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "chunk_tx",
                    tgt,
                    chunk_size=C,
                    dim=DV,
                    mode="bwd_r",
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "bwd_dm_da",
                    tgt,
                    chunk_size=C,
                    d_v=DV,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "bwd_dq",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "bwd_dk",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    n_h=nh,
                    io_dtype=io_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
                gdp_aot_spec(
                    "bwd_dg_dbeta",
                    tgt,
                    chunk_size=C,
                    d_k=DK,
                    d_v=DV,
                    n_h=nh,
                    g_dtype=bw_dg_dt,
                    beta_dtype=bw_db_dt,
                    has_doc_id=has_doc,
                    pdl=use_pdl,
                ),
            ]
            if need_gqa:
                bwd_specs.append(gdp_aot_spec("bwd_reduce_gqa", tgt, d_k=DK, io_dtype=io_dt, pdl=use_pdl))
            if phase_mode == "bwd_only" and not use_saved_fwd:
                bwd_specs.extend(
                    [
                        gdp_aot_spec(
                            "chunk_cumsum",
                            tgt,
                            chunk_size=C,
                            n_h=nh,
                            g_dtype=sg_g.dtype,
                            beta_dtype=sg_b.dtype,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdp_aot_spec(
                            "chunk_a",
                            tgt,
                            chunk_size=C,
                            d_k=DK,
                            n_h=nh,
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdp_aot_spec("tri_inv", tgt, chunk_size=C, pdl=use_pdl),
                        gdp_aot_spec(
                            "chunk_tx",
                            tgt,
                            chunk_size=C,
                            dim=DK,
                            mode="w",
                            n_h=nh,
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdp_aot_spec(
                            "chunk_tx",
                            tgt,
                            chunk_size=C,
                            dim=DV,
                            mode="u",
                            n_h=nh,
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                        ),
                        gdp_aot_spec(
                            "state_recurrence",
                            tgt,
                            chunk_size=C,
                            d_k=DK,
                            d_v=DV,
                            n_h=nh,
                            io_dtype=io_dt,
                            has_doc_id=has_doc,
                            pdl=use_pdl,
                            bv_tile=_select_state_rec_bv_tile(B, Hv, DV),
                        ),
                    ]
                )
            _enqueue_or_precompile_aot(st, bwd_specs)

        slot_pairs: list[tuple[int | None, str]] = [
            (0, "dq"),
            (1, "dk"),
            (2, "dv"),
            (3, "dg"),
            (4, "dbeta"),
            (idx_init, "dinitial_state"),
        ]
        copy_actions: list[tuple[str, str, Any]] = []
        for slot, wkey in slot_pairs:
            if slot is None or slot >= len(bwd_targets) or bwd_targets[slot] is None:
                continue
            dst_n = bwd_targets[slot]
            src_n = bw_map[wkey]
            assert src_n is not None and dst_n is not None
            if src_n == dst_n:
                continue
            sp_src, sp_dst = st.sg.specs[src_n], st.sg.specs[dst_n]
            if sp_src.dtype == sp_dst.dtype:
                copy_actions.append((src_n, dst_n, None))
            elif not st.precompile_only or st.cache._collect_queue is not None:
                rows = int(math.prod(sp_dst.shape[:-1])) if len(sp_dst.shape) > 1 else 1
                cols = int(sp_dst.shape[-1])
                ck = _make_cast_2d(st.cache, sp_src.dtype, sp_dst.dtype, rows, cols, pdl=use_pdl)
                copy_actions.append((src_n, dst_n, ck))

        def _bgdp(
            ctx,
            _q=qn,
            _k=kn,
            _v=vn,
            _g=gn,
            _beta=bn,
            _init=initn,
            _doc=docn,
            _do=do_n,
            _do_s=do_src,
            _zero_do=zero_do,
            _cdo=cast_do,
            _dfin=dfin_n,
            _dfin_s=dfin_src,
            _cdfin=cast_dfin,
            _bf=(bf_gcs, bf_beff, bf_tmat, bf_wmat, bf_ucorr, bf_hst),
            _bw=bw_map,
            _acts=tuple(copy_actions),
            _dims=(B, T, Hk, Hv, DK, DV, nh, C),
            _dts=(io_dt, bw_dg_dt, bw_db_dt),
            _recomp=not use_saved_fwd,
            _scale=scale_val,
            _tgt=st.cache.target,
            _pdl=use_pdl,
        ):
            if _zero_do:
                ctx[_do_s].fill_(0.0)
            elif _cdo is not None and _do is not None:
                _cdo(x=_to_2d(ctx[_do]), y=_to_2d(ctx[_do_s]))
            if _cdfin is not None and _dfin is not None and _dfin_s is not None:
                _cdfin(x=_to_2d(ctx[_dfin]), y=_to_2d(ctx[_dfin_s]))
            ws = GDPWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads_v=_dims[3],
                d_k=_dims[4],
                d_v=_dims[5],
                n_h=_dims[6],
                chunk_size=_dims[7],
                io_dtype=_dts[0],
                g_cumsum=ctx[_bf[0]],
                beta_eff=ctx[_bf[1]],
                t_mat=ctx[_bf[2]],
                w_mat=ctx[_bf[3]],
                u_corr=ctx[_bf[4]],
                h_states=ctx[_bf[5]],
            )
            bws = GDPBwdWorkspace(
                batch_size=_dims[0],
                seq_len=_dims[1],
                nheads_k=_dims[2],
                nheads_v=_dims[3],
                d_k=_dims[4],
                d_v=_dims[5],
                n_h=_dims[6],
                chunk_size=_dims[7],
                io_dtype=_dts[0],
                g_dtype=_dts[1],
                beta_dtype=_dts[2],
                **{k: (ctx[v] if v is not None else None) for k, v in _bw.items()},
            )
            _gdp_bwd(
                ctx[_do_s],
                ctx[_q],
                ctx[_k],
                ctx[_v],
                ctx[_g],
                ctx[_beta],
                n_h=_dims[6],
                initial_state=(ctx[_init] if _init is not None else None),
                dfinal_state=(ctx[_dfin_s] if _dfin_s is not None else None),
                doc_id=(ctx[_doc] if _doc is not None else None),
                chunk_size=_dims[7],
                scale=_scale,
                workspace=ws,
                bwd_workspace=bws,
                recompute_fwd=_recomp,
                target=_tgt,
                pdl=_pdl,
            )
            for src_n, dst_n, ck in _acts:
                if ck is not None:
                    ck(x=_to_2d(ctx[src_n]), y=_to_2d(ctx[dst_n]))
                else:
                    ctx[dst_n].copy_(ctx[src_n])

        bwd_fn = _bgdp

    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


__all__ = [
    "_lower_causal_conv1d",
    "_lower_gated_deltanet_chunk_scan",
    "_lower_gated_deltaproduct_chunk_scan",
    "_lower_mamba2_ssd_chunk_scan",
]
