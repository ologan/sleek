# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GPU lowering handlers for attention, RoPE, fused QK-Norm+RoPE, transpose, and QKV split-transpose ops."""
from __future__ import annotations

import hashlib
import math
from typing import Any

from ..._compile import compile as _sleek_compile
from ...ptx import is_sm10x_target, resolve_target, supports_pdl
from .._gpu_kernels import (
    _make_cast_2d,
    _make_embed_fwd,
    _to_2d,
)
from .._kernels._common import load_native_kernel
from .._kernels._layout import (
    _LAYOUT_DTYPES,
    compile_qkv_split_transpose_bwd_cubin,
    compile_qkv_split_transpose_fwd_cubin,
    compile_transpose_4d_12_cubin,
    generate_qkv_split_transpose_bwd_ptx,
    generate_qkv_split_transpose_fwd_ptx,
    generate_transpose_4d_12_ptx,
    get_qkv_split_transpose_bwd_kernel,
    get_qkv_split_transpose_fwd_kernel,
    get_transpose_4d_12_kernel,
    launch_qkv_split_transpose_bwd,
    launch_qkv_split_transpose_fwd,
    launch_transpose_4d_12,
)
from .._kernels._reduce import compile_partial_dw_reduce_cubin
from .._kernels._rope import (
    _QK_NORMS,
    _ROPE_DTYPES,
    compile_qk_norm_rope_bwd_cubin,
    compile_qk_norm_rope_fwd_cubin,
    compile_rope_cubin,
    get_qk_norm_rope_bwd_kernels,
    get_qk_norm_rope_fwd_kernel,
    get_rope_kernel,
    launch_qk_norm_rope_bwd,
    launch_qk_norm_rope_fwd,
    launch_rope,
    qk_norm_rope_bwd_gx,
    qk_norm_rope_max_k,
)
from ._common import _GpuLowerState, _orig_name, _plan_noop


def generate_qkv_split_transpose_fwd_f16_ptx(target: str, *, pdl: bool = True) -> tuple[str, str]:
    """Compatibility forwarding alias to ``_ptx._layout.generate_qkv_split_transpose_fwd_ptx(..., 'float16')``."""
    return generate_qkv_split_transpose_fwd_ptx(target, "float16", pdl=pdl)


def generate_qkv_split_transpose_bwd_f16_ptx(
    target: str, dt_in: str, dt_out: str | None = None, *, pdl: bool = True
) -> tuple[str, str]:
    """Compatibility forwarding alias to ``_ptx._layout.generate_qkv_split_transpose_bwd_ptx``."""
    return generate_qkv_split_transpose_bwd_ptx(target, dt_in, dt_out, pdl=pdl)


def generate_transpose_4d_12_f16_ptx(
    target: str, dt_in: str, dt_out: str | None = None, *, pdl: bool = True
) -> tuple[str, str]:
    """Compatibility forwarding alias to ``_ptx._layout.generate_transpose_4d_12_ptx``."""
    return generate_transpose_4d_12_ptx(target, dt_in, dt_out, pdl=pdl)


def _attn_bwd_sem_shape(
    b_dim: int,
    hq_dim: int,
    t_dim: int,
    d_dim: int,
    target: str | None,
) -> tuple[int, ...]:
    """Pure-CPU FA4 backward semaphore shape matching ``compile_attention_bwd_aot`` (zero compile)."""
    tgt = str(resolve_target(target) or "sm_100f").strip().lower()
    if tgt.startswith("sm_12"):
        from ...dsl._core.emit.sm12x.attn_bwd import sm12x_bwd_tile_shape

        eff_cg = 1
        bwd_q_blk, _ = sm12x_bwd_tile_shape(d_dim)
    else:
        from ...dsl._core.ws.tcgen05_attn_bwd import attn_bwd_tile_shape
        from ...dsl.schedule import auto_attention_bwd_schedule

        sched = auto_attention_bwd_schedule(head_dim=d_dim, target=tgt, nondet_dq=False, verify=False)
        eff_cg = int(sched.cta_group)
        _kv_blk, bwd_q_blk, _ = attn_bwd_tile_shape(d_dim, cta_group=eff_cg)
    qb = (int(t_dim) + int(bwd_q_blk) - 1) // int(bwd_q_blk)
    return (b_dim, hq_dim, qb, 2) if eff_cg == 2 else (b_dim, hq_dim, qb)


def _lower_attention(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    saved = meta["saved"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]

    sq, sk, sv = st.sg.specs[ins[0]], st.sg.specs[ins[1]], st.sg.specs[ins[2]]
    qkv_dt = sq.dtype
    b_dim, hq_dim, t_dim, d_dim = (int(x) for x in sq.shape)
    hkv_dim = int(sk.shape[1])
    has_fwd = phase_mode != "bwd_only"
    asc = st.attn_scratches[bname]
    lse_n = asc["lse"]
    extra_fwd_writes: list[str] = [lse_n] if has_fwd else []
    if bwd_outs:
        saved = tuple(dict.fromkeys((*saved, outs[0], lse_n)))

    extra_bwd_writes: list[str] = []
    use_nondet_dq = bool(st.attn_nondet_dq)
    lse2_n = asc.get("lse_log2")
    delta_n = asc.get("delta")
    dqa_n = asc.get("dq_accum")
    dq16_n = asc.get("dq16")
    dk16_n = asc.get("dk16")
    dv16_n = asc.get("dv16")
    if qkv_dt == "float16" and bwd_outs:
        dq_t = bwd_targets[0] if len(bwd_targets) > 0 else None
        dk_t = bwd_targets[1] if len(bwd_targets) > 1 else None
        dv_t = bwd_targets[2] if len(bwd_targets) > 2 else None
        dq16_n = (
            st.decl(f"_attn_dqf16_{bname}", (b_dim, hq_dim, t_dim, d_dim), "float16")
            if (dq_t is not None and st.sg.specs[dq_t].dtype != "float16")
            else None
        )
        dk16_n = (
            st.decl(f"_attn_dkf16_{bname}", (b_dim, hkv_dim, t_dim, d_dim), "float16")
            if (dk_t is not None and st.sg.specs[dk_t].dtype != "float16")
            else None
        )
        dv16_n = (
            st.decl(f"_attn_dvf16_{bname}", (b_dim, hkv_dim, t_dim, d_dim), "float16")
            if (dv_t is not None and st.sg.specs[dv_t].dtype != "float16")
            else None
        )

    if plan_only:
        if bwd_outs:
            assert lse2_n is not None and delta_n is not None and dqa_n is not None
            if not use_nondet_dq:
                sem_n = st.decl(
                    f"_attn_sem_{bname}",
                    _attn_bwd_sem_shape(b_dim, hq_dim, t_dim, d_dim, st.cache.target),
                    "int32",
                )
                extra_bwd_writes.extend([lse2_n, delta_n, dqa_n, sem_n])
            else:
                extra_bwd_writes.extend([lse2_n, delta_n, dqa_n])
            for opt_n in (dq16_n, dk16_n, dv16_n):
                if opt_n is not None:
                    extra_bwd_writes.append(opt_n)
            do_n = bwd_ins[0]
            if st.sg.specs[do_n].dtype != qkv_dt:
                if qkv_dt == "float16":
                    extra_bwd_writes.append(st.decl(f"_attn_dof16_{bname}", st.sg.specs[do_n].shape, "float16"))
                else:
                    extra_bwd_writes.append(st.ensure_bf16_scratch(do_n))
        return (
            (_plan_noop if has_fwd else None),
            (_plan_noop if bwd_outs else None),
            saved,
            extra_fwd_writes,
            extra_bwd_writes,
        )

    if qkv_dt not in ("bfloat16", "float16") or sk.dtype != qkv_dt or sv.dtype != qkv_dt:
        raise TypeError(f"GPU attention expects matching bfloat16/float16 q/k/v, got {sq.dtype}, {sk.dtype}, {sv.dtype}")
    attn_prec = "f16" if qkv_dt == "float16" else "bf16"
    causal_f = bool(attrs.get("causal", False))
    win_v = int(attrs.get("window", 0) or 0)
    softcap_v = float(attrs.get("softcap", 0.0) or 0.0)
    alibi_f = bool(attrs.get("alibi", False))
    alibi_sc = float(attrs.get("alibi_scale", 1.0) or 1.0)
    sink_v = attrs.get("sink_logit", None)
    sm_json = attrs.get("score_mod", None)
    mm_json = attrs.get("mask_mod", None)
    bm_obj = attrs.get("block_mask", None)
    use_bm = (bm_obj is not None) or (mm_json is not None)
    use_doc = bool(bm_obj is not None and getattr(bm_obj, "doc_id", None) is not None)
    eff_causal_v = bool(getattr(bm_obj, "doc_causal", causal_f)) if use_doc else causal_f
    eff_win_v = int(getattr(bm_obj, "doc_window", 0) or win_v) if use_doc else win_v
    eff_scale = float(attrs.get("scale", 1.0 / math.sqrt(float(d_dim))))

    from ...dsl.attention import AttentionVariant

    # Both FA4 forward (ring.py) and backward (attn_bwd/kernel.py) support block_mask + doc_mask + PDL
    # on head_dim in (64, 128); head_dim == 256 (attn_bwd/d256.py) stays PDL-off.
    use_attn_pdl = (
        bool(st.enable_pdl)
        and is_sm10x_target(st.cache._target_key)
        and (d_dim in (64, 128))
    )
    fwd_cg = int(st.attn_fwd_cta_group) if st.attn_fwd_cta_group is not None else None
    if fwd_cg is not None and fwd_cg not in (1, 2):
        raise ValueError(f"attn_fwd_cta_group must be None, 1, or 2, got {st.attn_fwd_cta_group!r}")
    eff_fwd_cg = fwd_cg if (is_sm10x_target(st.cache._target_key) and d_dim in (64, 128)) else None
    base_var_key = (
        "attn", d_dim, eff_causal_v, eff_win_v, round(softcap_v, 6),
        alibi_f, round(alibi_sc, 6), sink_v, sm_json, mm_json, use_bm, use_doc, use_attn_pdl,
    )
    if attn_prec != "bf16":
        base_var_key = (*base_var_key, attn_prec)
    var_key = base_var_key if eff_fwd_cg is None else (*base_var_key, eff_fwd_cg)

    def _build_variant() -> AttentionVariant:
        tag = hashlib.sha256(repr(var_key).encode("utf-8")).hexdigest()[:10]
        vname = f"ag_attn_d{d_dim}_{'c' if eff_causal_v else 'f'}_{tag}"
        extra_pins: dict[str, Any] = {}
        if use_attn_pdl:
            extra_pins["attn.pdl"] = True
        if eff_fwd_cg is not None:
            extra_pins["tcgen05.attn_cta_group"] = eff_fwd_cg
        return AttentionVariant(
            name=vname,
            head_dim=d_dim,
            causal=eff_causal_v,
            window=eff_win_v,
            softcap=softcap_v,
            alibi=alibi_f,
            alibi_scale=alibi_sc,
            sink_logit=sink_v,
            score_mod=sm_json,
            mask_mod=mm_json,
            block_mask=use_bm,
            doc_mask=use_doc,
            batched=True,
            precision=attn_prec,
            extra_pins=(extra_pins or None),
        )

    bwd_pers = st.attn_bwd_persistent
    if st.compile_queue is not None:
        if var_key not in st.cache._cache and var_key not in st.precompiled_attn:
            variant = _build_variant()
            st.compile_queue.add_attn_fwd(
                var_key,
                lambda _v=variant, _t=st.cache.target, _s=st.cache.allow_spill: _sleek_compile(
                    _v, target=_t, allow_spill=_s
                ),
            )
        if bwd_outs:
            do_n = bwd_ins[0]
            dq_n, dk_n, dv_n = bwd_targets[0], bwd_targets[1], bwd_targets[2]
            if dq_n is None or dk_n is None or dv_n is None:
                raise NotImplementedError("GPU attention backward requires all three gradients (dq, dk, dv)")
            bwd_key = (var_key, use_nondet_dq, use_attn_pdl, bwd_pers)
            st.compile_queue.add_attn_bwd(
                bwd_key,
                var_key,
                {"nondet_dq": use_nondet_dq, "use_pdl": use_attn_pdl, "persistent": bwd_pers},
            )
            use_pdl = bool(st.enable_pdl)
            if st.sg.specs[do_n].dtype != qkv_dt:
                if qkv_dt == "float16":
                    st.decl(f"_attn_dof16_{bname}", st.sg.specs[do_n].shape, "float16")
                else:
                    st.ensure_bf16_scratch(do_n)
                _make_cast_2d(
                    st.cache, st.sg.specs[do_n].dtype, qkv_dt, b_dim * hq_dim * t_dim, d_dim, pdl=use_pdl
                )
            if dq16_n is not None:
                _make_cast_2d(
                    st.cache, qkv_dt, st.sg.specs[dq_n].dtype, b_dim * hq_dim * t_dim, d_dim, pdl=use_pdl
                )
            if dk16_n is not None:
                _make_cast_2d(
                    st.cache, qkv_dt, st.sg.specs[dk_n].dtype, b_dim * hkv_dim * t_dim, d_dim, pdl=use_pdl
                )
            if dv16_n is not None:
                _make_cast_2d(
                    st.cache, qkv_dt, st.sg.specs[dv_n].dtype, b_dim * hkv_dim * t_dim, d_dim, pdl=use_pdl
                )
        return (_plan_noop if has_fwd else None), (_plan_noop if bwd_outs else None), saved, extra_fwd_writes, extra_bwd_writes

    if var_key not in st.cache._cache:
        pre = st.precompiled_attn.get(var_key)
        if pre is not None:
            st.set_cache_entry(var_key, pre)
        else:
            variant = _build_variant()
            st.set_cache_entry(
                var_key, _sleek_compile(variant, target=st.cache.target, allow_spill=st.cache.allow_spill)
            )
    attn_fn = st.cache._cache[var_key]

    # Pre-build CSR BlockMask once at lowering time when mask_mod is used without an explicit block_mask
    # so forward/backward warmup populates device caches and CUDAGraph capture performs 0 allocations.
    if bm_obj is None and attn_fn.variant.mask_mod is not None:
        from ...dsl._core.score_mod import uses_vars as _uses_vars
        from ...dsl.block_mask import create_block_mask as _create_bm

        mv = _uses_vars(attn_fn.variant.mask_mod)
        bm_obj = _create_bm(
            attn_fn.variant.mask_mod,
            B=(b_dim if "batch" in mv else None),
            H=(hq_dim if ("head" in mv or "h_q" in mv) else None),
            Q_LEN=t_dim,
            KV_LEN=t_dim,
            q_block_size=attn_fn.q_block_size,
            kv_block_size=attn_fn.kv_block_size,
        )

    fwd_fn = None
    if has_fwd:

        def _fattn(
            ctx,
            _q=ins[0],
            _k=ins[1],
            _v=ins[2],
            _o=outs[0],
            _lse=lse_n,
            _sc=eff_scale,
            _win=eff_win_v,
            _bm=bm_obj,
            _use_doc=use_doc,
            _fn=attn_fn,
        ):
            _fn(
                ctx[_q],
                ctx[_k],
                ctx[_v],
                scale=_sc,
                window=_win,
                block_mask=_bm,
                doc_id=(_bm.doc_id if _use_doc else None),
                out=ctx[_o],
                lse=ctx[_lse],
            )

        fwd_fn = _fattn

    bwd_fn = None
    if bwd_outs:
        assert lse2_n is not None and delta_n is not None and dqa_n is not None
        do_n = bwd_ins[0]
        dq_n, dk_n, dv_n = bwd_targets[0], bwd_targets[1], bwd_targets[2]
        if dq_n is None or dk_n is None or dv_n is None:
            raise NotImplementedError("GPU attention backward requires all three gradients (dq, dk, dv)")
        bwd_art, _ = attn_fn._ensure_bwd(
            nondet_dq=use_nondet_dq,
            use_pdl=use_attn_pdl,
            persistent=bwd_pers,
            load_objects=(not st.precompile_only),
        )
        eff_cg = int(bwd_art.cta_group)
        sem_n: str | None = None
        if not use_nondet_dq:
            bwd_q_blk = int(getattr(bwd_art, "q_block_size", 128))
            qb = (t_dim + bwd_q_blk - 1) // bwd_q_blk
            sem_shape = (b_dim, hq_dim, qb, 2) if eff_cg == 2 else (b_dim, hq_dim, qb)
            sem_n = st.decl(f"_attn_sem_{bname}", sem_shape, "int32")
            extra_bwd_writes.extend([lse2_n, delta_n, dqa_n, sem_n])
        else:
            extra_bwd_writes.extend([lse2_n, delta_n, dqa_n])
        for opt_n in (dq16_n, dk16_n, dv16_n):
            if opt_n is not None:
                extra_bwd_writes.append(opt_n)
        do_16 = st.scratch_casts.get(do_n, do_n) if qkv_dt == "bfloat16" else do_n
        cast_do = None
        use_pdl = bool(st.enable_pdl)
        if st.sg.specs[do_n].dtype != qkv_dt:
            if qkv_dt == "float16":
                do_16 = st.decl(f"_attn_dof16_{bname}", st.sg.specs[do_n].shape, "float16")
            else:
                do_16 = st.ensure_bf16_scratch(do_n)
            extra_bwd_writes.append(do_16)
            cast_do = _make_cast_2d(
                st.cache, st.sg.specs[do_n].dtype, qkv_dt, b_dim * hq_dim * t_dim, d_dim, pdl=use_pdl
            )
        cast_q = (
            _make_cast_2d(
                st.cache, qkv_dt, st.sg.specs[dq_n].dtype, b_dim * hq_dim * t_dim, d_dim, pdl=use_pdl
            )
            if dq16_n is not None
            else None
        )
        cast_k = (
            _make_cast_2d(
                st.cache, qkv_dt, st.sg.specs[dk_n].dtype, b_dim * hkv_dim * t_dim, d_dim, pdl=use_pdl
            )
            if dk16_n is not None
            else None
        )
        cast_v = (
            _make_cast_2d(
                st.cache, qkv_dt, st.sg.specs[dv_n].dtype, b_dim * hkv_dim * t_dim, d_dim, pdl=use_pdl
            )
            if dv16_n is not None
            else None
        )

        def _battn(
            ctx,
            _q=ins[0],
            _k=ins[1],
            _v=ins[2],
            _o=outs[0],
            _lse=lse_n,
            _do=do_n,
            _do16=do_16,
            _cdo=cast_do,
            _dq=dq_n,
            _dk=dk_n,
            _dv=dv_n,
            _dq16=dq16_n,
            _dk16=dk16_n,
            _dv16=dv16_n,
            _cq=cast_q,
            _ck=cast_k,
            _cv=cast_v,
            _l2=lse2_n,
            _dl=delta_n,
            _dqa=dqa_n,
            _sm=sem_n,
            _sc=eff_scale,
            _bm=bm_obj,
            _use_doc=use_doc,
            _nd=use_nondet_dq,
            _cg=eff_cg,
            _apdl=use_attn_pdl,
            _pers=bwd_pers,
            _fn=attn_fn,
        ):
            if _cdo is not None:
                _cdo(x=_to_2d(ctx[_do]), y=_to_2d(ctx[_do16]))
            out_dq = ctx[_dq16] if _cq is not None else ctx[_dq]
            out_dk = ctx[_dk16] if _ck is not None else ctx[_dk]
            out_dv = ctx[_dv16] if _cv is not None else ctx[_dv]
            _fn.backward(
                ctx[_q],
                ctx[_k],
                ctx[_v],
                ctx[_o],
                ctx[_lse],
                ctx[_do16],
                scale=_sc,
                block_mask=_bm,
                doc_id=(_bm.doc_id if _use_doc else None),
                nondet_dq=_nd,
                cta_group=_cg,
                use_pdl=_apdl,
                persistent=_pers,
                out=(out_dq, out_dk, out_dv),
                scratch=(ctx[_l2], ctx[_dl], ctx[_dqa], (ctx[_sm] if _sm is not None else None)),
            )
            if _cq is not None:
                _cq(x=_to_2d(out_dq), y=_to_2d(ctx[_dq]))
            if _ck is not None:
                _ck(x=_to_2d(out_dk), y=_to_2d(ctx[_dk]))
            if _cv is not None:
                _cv(x=_to_2d(out_dv), y=_to_2d(ctx[_dv]))

        bwd_fn = _battn
    return fwd_fn, bwd_fn, saved, extra_fwd_writes, extra_bwd_writes


def _lower_rope(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    xn, cn, sn = ins[0], ins[1], ins[2]
    sp_x, sp_c, sp_s, sp_o = st.sg.specs[xn], st.sg.specs[cn], st.sg.specs[sn], st.sg.specs[outs[0]]
    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], []

    if sp_c.dtype != "float32" or sp_s.dtype != "float32":
        raise TypeError(f"GPU rope expects float32 cos/sin tables, got {sp_c.dtype}, {sp_s.dtype}")
    if sp_x.dtype not in _ROPE_DTYPES or sp_o.dtype not in _ROPE_DTYPES:
        raise NotImplementedError(f"GPU rope supports {_ROPE_DTYPES}, got {sp_x.dtype} -> {sp_o.dtype}")

    interleaved = bool(attrs.get("interleaved", True))
    rotary_dim = attrs.get("rotary_dim", None)
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    fwd_fn = None
    if has_fwd:
        if st.enqueue_ptx_task(
            ("rope", tgt, sp_x.dtype, sp_o.dtype, interleaved, use_pdl, st.cache.allow_spill),
            lambda _t=tgt, _di=sp_x.dtype, _do=sp_o.dtype, _ilv=interleaved, _p=use_pdl, _sp=st.cache.allow_spill: (
                compile_rope_cubin(_t, _di, _do, interleaved=_ilv, pdl=_p, allow_spill=_sp)
            ),
        ):
            nk_fwd = None
        elif st.precompile_only:
            compile_rope_cubin(
                tgt, sp_x.dtype, sp_o.dtype, interleaved=interleaved, pdl=use_pdl, allow_spill=st.cache.allow_spill
            )
            nk_fwd = None
        else:
            nk_fwd = get_rope_kernel(
                st.cache.target,
                sp_x.dtype,
                sp_o.dtype,
                interleaved=interleaved,
                pdl=use_pdl,
                allow_spill=st.cache.allow_spill,
            )
        st.set_cache_entry(("rope", sp_x.dtype, sp_o.dtype, interleaved, use_pdl), nk_fwd)

        def _frope(
            ctx,
            _x=xn,
            _c=cn,
            _s=sn,
            _o=outs[0],
            _ilv=interleaved,
            _rdim=rotary_dim,
            _nk=nk_fwd,
            _di=sp_x.dtype,
            _do=sp_o.dtype,
            _pdl=use_pdl,
        ):
            launch_rope(
                ctx[_x],
                ctx[_c],
                ctx[_s],
                ctx[_o],
                interleaved=_ilv,
                rotary_dim=_rdim,
                backward=False,
                nk=_nk,
                dt_in=_di,
                dt_out=_do,
                pdl=_pdl,
            )

        fwd_fn = _frope

    bwd_fn = None
    if bwd_outs:
        if (len(bwd_targets) > 1 and bwd_targets[1] is not None) or (
            len(bwd_targets) > 2 and bwd_targets[2] is not None
        ):
            raise NotImplementedError("GPU rope backward currently supports wrt x only (cos/sin are positional tables)")
        if dx_n is not None:
            sp_dy, sp_dx = st.sg.specs[bwd_ins[0]], st.sg.specs[dx_n]
            if sp_dy.dtype not in _ROPE_DTYPES or sp_dx.dtype not in _ROPE_DTYPES:
                raise NotImplementedError(
                    f"GPU rope backward supports {_ROPE_DTYPES}, got {sp_dy.dtype} -> {sp_dx.dtype}"
                )
            if st.enqueue_ptx_task(
                ("rope", tgt, sp_dy.dtype, sp_dx.dtype, interleaved, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _di=sp_dy.dtype, _do=sp_dx.dtype, _ilv=interleaved, _p=use_pdl, _sp=st.cache.allow_spill: (
                    compile_rope_cubin(_t, _di, _do, interleaved=_ilv, pdl=_p, allow_spill=_sp)
                ),
            ):
                nk_bwd = None
            elif st.precompile_only:
                compile_rope_cubin(
                    tgt, sp_dy.dtype, sp_dx.dtype, interleaved=interleaved, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
                nk_bwd = None
            else:
                nk_bwd = get_rope_kernel(
                    st.cache.target,
                    sp_dy.dtype,
                    sp_dx.dtype,
                    interleaved=interleaved,
                    pdl=use_pdl,
                    allow_spill=st.cache.allow_spill,
                )
            st.set_cache_entry(("rope", sp_dy.dtype, sp_dx.dtype, interleaved, use_pdl), nk_bwd)

            def _brope(
                ctx,
                _dy=bwd_ins[0],
                _c=cn,
                _s=sn,
                _dx=dx_n,
                _ilv=interleaved,
                _rdim=rotary_dim,
                _nk=nk_bwd,
                _di=sp_dy.dtype,
                _do=sp_dx.dtype,
                _pdl=use_pdl,
            ):
                launch_rope(
                    ctx[_dy],
                    ctx[_c],
                    ctx[_s],
                    ctx[_dx],
                    interleaved=_ilv,
                    rotary_dim=_rdim,
                    backward=True,
                    nk=_nk,
                    dt_in=_di,
                    dt_out=_do,
                    pdl=_pdl,
                )

            bwd_fn = _brope
    return fwd_fn, bwd_fn, meta["saved"], [], []


def _lower_qk_norm_rope(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta.get("attrs") or {}

    q_n, k_n, cos_n, sin_n = ins[0], ins[1], ins[2], ins[3]
    idx_qw = attrs.get("idx_qw")
    idx_kw = attrs.get("idx_kw")
    qw_n = ins[idx_qw] if (idx_qw is not None and idx_qw < len(ins)) else None
    kw_n = ins[idx_kw] if (idx_kw is not None and idx_kw < len(ins)) else None
    qo_n, ko_n = outs[0], outs[1]

    sp_q, sp_k = st.sg.specs[q_n], st.sg.specs[k_n]
    sp_c, sp_s = st.sg.specs[cos_n], st.sg.specs[sin_n]
    sp_qo, sp_ko = st.sg.specs[qo_n], st.sg.specs[ko_n]
    b_dim, hq_dim, t_dim, d_dim = (int(v) for v in sp_q.shape)
    hk_dim = int(sp_k.shape[1])
    mq = b_dim * hq_dim * t_dim
    mk = b_dim * hk_dim * t_dim

    has_fwd = phase_mode != "bwd_only"
    dqo_key = f"d_{_orig_name(qo_n)}"
    dko_key = f"d_{_orig_name(ko_n)}"
    dqo_n = dqo_key if dqo_key in bwd_ins else None
    dko_n = dko_key if dko_key in bwd_ins else None
    dq_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    dk_n = bwd_targets[1] if (bwd_outs and len(bwd_targets) > 1) else None
    dcos_n = bwd_targets[2] if (bwd_outs and len(bwd_targets) > 2) else None
    dsin_n = bwd_targets[3] if (bwd_outs and len(bwd_targets) > 3) else None
    dqw_n = bwd_targets[idx_qw] if (bwd_outs and idx_qw is not None and idx_qw < len(bwd_targets)) else None
    dkw_n = bwd_targets[idx_kw] if (bwd_outs and idx_kw is not None and idx_kw < len(bwd_targets)) else None
    has_bwd = bool(bwd_outs and any(t is not None for t in (dq_n, dk_n, dqw_n, dkw_n, dcos_n, dsin_n)))

    extra_bwd_writes: list[str] = []
    dwq_part_n: str | None = None
    dwk_part_n: str | None = None
    gx_q_part: int | None = None
    gx_k_part: int | None = None
    if has_bwd:
        if dqo_n is not None and dqw_n is not None:
            gx_q_part = qk_norm_rope_bwd_gx(mq, need_dw=True, target=st.cache.target, num_sms=st.num_sms)
            dwq_part_n = st.decl(f"_qknr_dwq_{bname}", (gx_q_part, d_dim), "float32")
            extra_bwd_writes.append(dwq_part_n)
        if dko_n is not None and dkw_n is not None:
            gx_k_part = qk_norm_rope_bwd_gx(mk, need_dw=True, target=st.cache.target, num_sms=st.num_sms)
            dwk_part_n = st.decl(f"_qknr_dwk_{bname}", (gx_k_part, d_dim), "float32")
            extra_bwd_writes.append(dwk_part_n)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], extra_bwd_writes

    if d_dim < 2 or d_dim > 256:
        raise NotImplementedError(f"GPU qk_norm_rope currently supports 2 <= head_dim <= 256, got D={d_dim}")
    if sp_c.dtype != "float32" or sp_s.dtype != "float32":
        raise TypeError(f"GPU qk_norm_rope expects float32 cos/sin tables, got {sp_c.dtype}, {sp_s.dtype}")
    if sp_q.dtype not in _ROPE_DTYPES or sp_k.dtype not in _ROPE_DTYPES:
        raise NotImplementedError(f"GPU qk_norm_rope supports {_ROPE_DTYPES}, got q={sp_q.dtype}, k={sp_k.dtype}")
    if sp_qo.dtype != sp_q.dtype or sp_ko.dtype != sp_k.dtype:
        raise NotImplementedError(
            f"GPU qk_norm_rope expects output dtypes matching inputs, got q:{sp_q.dtype}->{sp_qo.dtype}, k:{sp_k.dtype}->{sp_ko.dtype}"
        )

    norm_s = str(attrs.get("norm", "rms")).strip().lower()
    if norm_s not in _QK_NORMS:
        raise ValueError(f"GPU qk_norm_rope: unsupported norm {norm_s!r}")
    eps_f = float(attrs.get("eps", 1e-6))
    unit_offset = bool(attrs.get("unit_offset", False))
    interleaved = bool(attrs.get("interleaved", True))
    rotary_dim = attrs.get("rotary_dim", None)
    max_k_v = qk_norm_rope_max_k(d_dim)
    use_vec2 = interleaved and ((d_dim % 2) == 0)
    tgt = str(resolve_target(st.cache.target))
    use_pdl = bool(st.enable_pdl) and supports_pdl(tgt)

    dt_qw = st.sg.specs[qw_n].dtype if qw_n is not None else None
    dt_kw = st.sg.specs[kw_n].dtype if kw_n is not None else None
    for wn_label, w_dt in (("q_weight", dt_qw), ("k_weight", dt_kw)):
        if w_dt is not None and w_dt not in _ROPE_DTYPES:
            raise NotImplementedError(f"GPU qk_norm_rope supports {wn_label} in {_ROPE_DTYPES}, got {w_dt}")

    fwd_fn = None
    if has_fwd:
        same_w_dt = (dt_qw is None) or (dt_kw is None) or (dt_qw == dt_kw)
        fwd_variants: list[tuple[str, str]]
        if sp_q.dtype == sp_k.dtype and same_w_dt:
            fwd_variants = [(sp_q.dtype, dt_qw or dt_kw or "float32")]
        else:
            fwd_variants = list(
                dict.fromkeys([(sp_q.dtype, dt_qw or "float32"), (sp_k.dtype, dt_kw or "float32")])
            )
        nk_fwd: Any = None
        for v_dio, v_dw in fwd_variants:
            eff_dw = v_dw if norm_s == "rms" else "float32"
            eff_uo = unit_offset and (norm_s == "rms")
            if st.enqueue_ptx_task(
                ("qk_norm_rope_fwd", tgt, v_dio, eff_dw, norm_s, eff_uo, interleaved, max_k_v, use_vec2, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _dio=v_dio, _dw=eff_dw, _n=norm_s, _uo=eff_uo, _ilv=interleaved, _mk=max_k_v, _v2=use_vec2, _p=use_pdl, _sp=st.cache.allow_spill: (
                    compile_qk_norm_rope_fwd_cubin(
                        _t,
                        _dio,
                        dt_w=_dw,
                        norm=_n,
                        unit_offset=_uo,
                        interleaved=_ilv,
                        max_k=_mk,
                        vec2=_v2,
                        pdl=_p,
                        allow_spill=_sp,
                    )
                ),
            ):
                nk_cur = None
            elif st.precompile_only:
                compile_qk_norm_rope_fwd_cubin(
                    tgt,
                    v_dio,
                    dt_w=eff_dw,
                    norm=norm_s,
                    unit_offset=eff_uo,
                    interleaved=interleaved,
                    max_k=max_k_v,
                    vec2=use_vec2,
                    pdl=use_pdl,
                    allow_spill=st.cache.allow_spill,
                )
                nk_cur = None
            else:
                nk_cur = get_qk_norm_rope_fwd_kernel(
                    st.cache.target,
                    v_dio,
                    dt_w=eff_dw,
                    norm=norm_s,
                    unit_offset=eff_uo,
                    interleaved=interleaved,
                    max_k=max_k_v,
                    vec2=use_vec2,
                    pdl=use_pdl,
                    allow_spill=st.cache.allow_spill,
                )
            st.set_cache_entry(
                ("qk_norm_rope_fwd", v_dio, eff_dw, norm_s, eff_uo, interleaved, max_k_v, use_vec2, use_pdl),
                nk_cur,
            )
            if len(fwd_variants) == 1:
                nk_fwd = nk_cur

        def _fqknr(
            ctx,
            _q=q_n,
            _k=k_n,
            _c=cos_n,
            _s=sin_n,
            _qo=qo_n,
            _ko=ko_n,
            _qw=qw_n,
            _kw=kw_n,
            _norm=norm_s,
            _eps=eps_f,
            _uo=unit_offset,
            _ilv=interleaved,
            _rdim=rotary_dim,
            _nk=nk_fwd,
            _tgt=st.cache.target,
            _pdl=use_pdl,
        ):
            launch_qk_norm_rope_fwd(
                ctx[_q],
                ctx[_k],
                ctx[_c],
                ctx[_s],
                ctx[_qo],
                ctx[_ko],
                q_weight=(ctx[_qw] if _qw is not None else None),
                k_weight=(ctx[_kw] if _kw is not None else None),
                norm=_norm,
                eps=_eps,
                unit_offset=_uo,
                interleaved=_ilv,
                rotary_dim=_rdim,
                nk=_nk,
                target=_tgt,
                pdl=_pdl,
            )

        fwd_fn = _fqknr

    bwd_fn = None
    if has_bwd:
        if dcos_n is not None or dsin_n is not None:
            raise NotImplementedError(
                "GPU qk_norm_rope backward supports wrt q, k, q_weight, k_weight only (cos/sin are positional tables)"
            )
        active_q = dqo_n is not None and (dq_n is not None or dqw_n is not None)
        active_k = dko_n is not None and (dk_n is not None or dkw_n is not None)
        need_dwq = active_q and (dqw_n is not None)
        need_dwk = active_k and (dkw_n is not None)

        q_dts = (
            (
                sp_q.dtype,
                st.sg.specs[dqo_n].dtype,
                st.sg.specs[dq_n].dtype if dq_n is not None else st.sg.specs[dqo_n].dtype,
                dt_qw or "float32",
            )
            if active_q and dqo_n is not None
            else None
        )
        k_dts = (
            (
                sp_k.dtype,
                st.sg.specs[dko_n].dtype,
                st.sg.specs[dk_n].dtype if dk_n is not None else st.sg.specs[dko_n].dtype,
                dt_kw or "float32",
            )
            if active_k and dko_n is not None
            else None
        )
        for dts in (q_dts, k_dts):
            if dts is not None:
                for dt_v in dts:
                    if dt_v not in _ROPE_DTYPES:
                        raise NotImplementedError(f"GPU qk_norm_rope backward supports {_ROPE_DTYPES}, got {dt_v}")

        can_fuse = (not active_q) or (not active_k) or (q_dts == k_dts)
        bwd_specs: list[tuple[str, str, str, str, bool]] = []
        if can_fuse and (q_dts is not None or k_dts is not None):
            dts0 = q_dts if q_dts is not None else k_dts
            assert dts0 is not None
            bwd_specs.append((*dts0, (need_dwq or need_dwk)))
        else:
            if q_dts is not None:
                bwd_specs.append((*q_dts, need_dwq))
            if k_dts is not None:
                bwd_specs.append((*k_dts, need_dwk))

        nk_bwd: Any = None
        for dtx, dtdy, dtdx, dtw, ndw in bwd_specs:
            eff_dw = dtw if norm_s == "rms" else "float32"
            eff_uo = unit_offset and (norm_s == "rms")
            eff_ndw = bool(ndw) and (norm_s == "rms")
            if st.enqueue_ptx_task(
                (
                    "qk_norm_rope_bwd",
                    tgt,
                    dtx,
                    dtdy,
                    dtdx,
                    eff_dw,
                    norm_s,
                    eff_uo,
                    interleaved,
                    max_k_v,
                    eff_ndw,
                    use_vec2,
                    use_pdl,
                    st.cache.allow_spill,
                ),
                lambda _t=tgt, _dx=dtx, _dy=dtdy, _ddx=dtdx, _dw=eff_dw, _n=norm_s, _uo=eff_uo, _ilv=interleaved, _mk=max_k_v, _ndw=eff_ndw, _v2=use_vec2, _p=use_pdl, _sp=st.cache.allow_spill: (
                    compile_qk_norm_rope_bwd_cubin(
                        _t,
                        _dx,
                        _dy,
                        _ddx,
                        dt_w=_dw,
                        norm=_n,
                        unit_offset=_uo,
                        interleaved=_ilv,
                        max_k=_mk,
                        need_dw=_ndw,
                        vec2=_v2,
                        pdl=_p,
                        allow_spill=_sp,
                    )
                ),
            ):
                nk_cur = None
            elif st.precompile_only:
                compile_qk_norm_rope_bwd_cubin(
                    tgt,
                    dtx,
                    dtdy,
                    dtdx,
                    dt_w=eff_dw,
                    norm=norm_s,
                    unit_offset=eff_uo,
                    interleaved=interleaved,
                    max_k=max_k_v,
                    need_dw=eff_ndw,
                    vec2=use_vec2,
                    pdl=use_pdl,
                    allow_spill=st.cache.allow_spill,
                )
                nk_cur = None
            else:
                nk_cur, _ = get_qk_norm_rope_bwd_kernels(
                    st.cache.target,
                    dtx,
                    dtdy,
                    dtdx,
                    dt_w=eff_dw,
                    norm=norm_s,
                    unit_offset=eff_uo,
                    interleaved=interleaved,
                    max_k=max_k_v,
                    need_dw=eff_ndw,
                    vec2=use_vec2,
                    pdl=use_pdl,
                    allow_spill=st.cache.allow_spill,
                )
            st.set_cache_entry(
                ("qk_norm_rope_bwd", dtx, dtdy, dtdx, eff_dw, norm_s, eff_uo, interleaved, max_k_v, eff_ndw, use_vec2, use_pdl),
                nk_cur,
            )
            if can_fuse and len(bwd_specs) == 1:
                nk_bwd = nk_cur

        def _prep_red(dw_target: str | None) -> Any:
            if dw_target is None:
                return None
            dt_dw = st.sg.specs[dw_target].dtype
            if dt_dw not in _ROPE_DTYPES:
                raise NotImplementedError(f"GPU qk_norm_rope backward supports d_weight in {_ROPE_DTYPES}, got {dt_dw}")
            if st.enqueue_ptx_task(
                ("partial_dw_reduce", tgt, dt_dw, st.cache.allow_spill),
                lambda _t=tgt, _ddw=dt_dw, _sp=st.cache.allow_spill: compile_partial_dw_reduce_cubin(_t, _ddw, _sp),
            ):
                return None
            if st.precompile_only:
                compile_partial_dw_reduce_cubin(tgt, dt_dw, st.cache.allow_spill)
                return None
            return load_native_kernel(
                ("partial_dw_reduce", tgt, dt_dw),
                compile_partial_dw_reduce_cubin,
                tgt,
                dt_dw,
                st.cache.allow_spill,
            )

        nk_red_q = _prep_red(dqw_n if need_dwq else None)
        nk_red_k = _prep_red(dkw_n if need_dwk else None)

        def _bqknr(
            ctx,
            _q=q_n,
            _k=k_n,
            _c=cos_n,
            _s=sin_n,
            _qw=qw_n,
            _kw=kw_n,
            _dqo=dqo_n,
            _dko=dko_n,
            _dq=dq_n,
            _dk=dk_n,
            _dqw=dqw_n,
            _dkw=dkw_n,
            _dwqp=dwq_part_n,
            _dwkp=dwk_part_n,
            _gxq=gx_q_part,
            _gxk=gx_k_part,
            _norm=norm_s,
            _eps=eps_f,
            _uo=unit_offset,
            _ilv=interleaved,
            _rdim=rotary_dim,
            _nkb=nk_bwd,
            _nkrq=nk_red_q,
            _nkrk=nk_red_k,
            _tgt=st.cache.target,
            _sms=st.num_sms,
            _pdl=use_pdl,
        ):
            launch_qk_norm_rope_bwd(
                ctx[_q],
                ctx[_k],
                ctx[_c],
                ctx[_s],
                q_weight=(ctx[_qw] if _qw is not None else None),
                k_weight=(ctx[_kw] if _kw is not None else None),
                d_q_out=(ctx[_dqo] if _dqo is not None else None),
                d_k_out=(ctx[_dko] if _dko is not None else None),
                d_q=(ctx[_dq] if _dq is not None else None),
                d_k=(ctx[_dk] if _dk is not None else None),
                d_q_weight=(ctx[_dqw] if _dqw is not None else None),
                d_k_weight=(ctx[_dkw] if _dkw is not None else None),
                dwq_part=(ctx[_dwqp] if _dwqp is not None else None),
                dwk_part=(ctx[_dwkp] if _dwkp is not None else None),
                gx_q=_gxq,
                gx_k=_gxk,
                norm=_norm,
                eps=_eps,
                unit_offset=_uo,
                interleaved=_ilv,
                rotary_dim=_rdim,
                nk_bwd=_nkb,
                nk_red_q=_nkrq,
                nk_red_k=_nkrk,
                target=_tgt,
                num_sms=_sms,
                pdl=_pdl,
            )

        bwd_fn = _bqknr

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_transpose(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    import numpy as np

    import sleek

    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]

    xn = ins[0]
    sp_x, sp_o = st.sg.specs[xn], st.sg.specs[outs[0]]
    d0, d1 = int(attrs["dim0"]), int(attrs["dim1"])
    ndim = len(sp_x.shape)
    has_fwd = phase_mode != "bwd_only"
    dx_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dx_n is not None)
    extra_bwd_writes: list[str] = []

    if d0 == d1:
        if plan_only:
            return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], extra_bwd_writes
        fwd_fn = None
        if has_fwd:

            def _ft_id(ctx, _x=xn, _o=outs[0]):
                ctx[_o].copy_(ctx[_x])

            fwd_fn = _ft_id
        bwd_fn = None
        if has_bwd:
            assert dx_n is not None
            if st.sg.specs[bwd_ins[0]].dtype == st.sg.specs[dx_n].dtype:

                def _bt_id(ctx, _dy=bwd_ins[0], _dx=dx_n):
                    ctx[_dx].copy_(ctx[_dy])
            else:
                rows = int(math.prod(sp_x.shape[:-1])) if ndim > 1 else 1
                cols = int(sp_x.shape[-1])
                k_tc = _make_cast_2d(st.cache, st.sg.specs[bwd_ins[0]].dtype, st.sg.specs[dx_n].dtype, rows, cols)

                def _bt_id(ctx, _dy=bwd_ins[0], _dx=dx_n, _k=k_tc):
                    _k(x=_to_2d(ctx[_dy]), y=_to_2d(ctx[_dx]))
            bwd_fn = _bt_id
        return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes

    is_fast_4d = (
        ndim == 4
        and {d0, d1} == {1, 2}
        and sp_x.dtype in _LAYOUT_DTYPES
        and sp_o.dtype in _LAYOUT_DTYPES
    )
    bwd_fast_4d = False
    if is_fast_4d and has_bwd:
        assert dx_n is not None
        sp_dy_c, sp_dx_c = st.sg.specs[bwd_ins[0]], st.sg.specs[dx_n]
        bwd_fast_4d = sp_dy_c.dtype in _LAYOUT_DTYPES and sp_dx_c.dtype in _LAYOUT_DTYPES

    tmp_n: str | None = None
    if has_bwd and not bwd_fast_4d:
        assert dx_n is not None
        sp_dy_c, sp_dx_c = st.sg.specs[bwd_ins[0]], st.sg.specs[dx_n]
        if sp_dy_c.dtype != sp_dx_c.dtype:
            tmp_n = st.decl(f"{bname}__tcast", sp_dx_c.shape, sp_dy_c.dtype)
            extra_bwd_writes.append(tmp_n)

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], extra_bwd_writes

    if d0 == ndim - 1 or d1 == ndim - 1:
        raise NotImplementedError(
            f"GPU transpose currently requires dim0/dim1 not to swap the innermost contiguous dim "
            f"(shape={sp_x.shape}, dims=({d0}, {d1}))"
        )

    fwd_fn = None
    bwd_fn = None
    if is_fast_4d:
        use_pdl = bool(st.enable_pdl)
        b_dim, d1_dim, d2_dim, d3_dim = (int(x) for x in sp_x.shape)
        tgt = str(resolve_target(st.cache.target))
        if has_fwd:
            if st.enqueue_ptx_task(
                ("transpose_4d_12", tgt, sp_x.dtype, sp_o.dtype, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _di=sp_x.dtype, _do=sp_o.dtype, _p=use_pdl, _sp=st.cache.allow_spill: (
                    compile_transpose_4d_12_cubin(_t, _di, _do, pdl=_p, allow_spill=_sp)
                ),
            ):
                nk_tf = None
            elif st.precompile_only:
                compile_transpose_4d_12_cubin(
                    tgt, sp_x.dtype, sp_o.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
                nk_tf = None
            else:
                nk_tf = get_transpose_4d_12_kernel(
                    st.cache.target, sp_x.dtype, sp_o.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
            st.set_cache_entry(("transpose_4d_12", sp_x.dtype, sp_o.dtype, use_pdl), nk_tf)

            def _ftrans_fast(
                ctx,
                _x=xn,
                _o=outs[0],
                _b=b_dim,
                _d1=d1_dim,
                _d2=d2_dim,
                _d3=d3_dim,
                _nk=nk_tf,
                _di=sp_x.dtype,
                _do=sp_o.dtype,
                _pdl=use_pdl,
            ):
                launch_transpose_4d_12(
                    ctx[_x], ctx[_o], b=_b, d1=_d1, d2=_d2, d3=_d3, nk=_nk, dt_in=_di, dt_out=_do, pdl=_pdl
                )

            fwd_fn = _ftrans_fast

        if has_bwd and bwd_fast_4d:
            assert dx_n is not None
            sp_dy, sp_dx = st.sg.specs[bwd_ins[0]], st.sg.specs[dx_n]
            if st.enqueue_ptx_task(
                ("transpose_4d_12", tgt, sp_dy.dtype, sp_dx.dtype, use_pdl, st.cache.allow_spill),
                lambda _t=tgt, _di=sp_dy.dtype, _do=sp_dx.dtype, _p=use_pdl, _sp=st.cache.allow_spill: (
                    compile_transpose_4d_12_cubin(_t, _di, _do, pdl=_p, allow_spill=_sp)
                ),
            ):
                nk_tb = None
            elif st.precompile_only:
                compile_transpose_4d_12_cubin(
                    tgt, sp_dy.dtype, sp_dx.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
                nk_tb = None
            else:
                nk_tb = get_transpose_4d_12_kernel(
                    st.cache.target, sp_dy.dtype, sp_dx.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
                )
            st.set_cache_entry(("transpose_4d_12", sp_dy.dtype, sp_dx.dtype, use_pdl), nk_tb)

            def _btrans_fast(
                ctx,
                _dy=bwd_ins[0],
                _dx=dx_n,
                _b=b_dim,
                _d1=d2_dim,
                _d2=d1_dim,
                _d3=d3_dim,
                _nk=nk_tb,
                _di=sp_dy.dtype,
                _do=sp_dx.dtype,
                _pdl=use_pdl,
            ):
                launch_transpose_4d_12(
                    ctx[_dy], ctx[_dx], b=_b, d1=_d1, d2=_d2, d3=_d3, nk=_nk, dt_in=_di, dt_out=_do, pdl=_pdl
                )

            bwd_fn = _btrans_fast
            return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes
        if not has_bwd:
            return fwd_fn, None, meta["saved"], [], extra_bwd_writes

    outer_in, outer_out = sp_x.shape[:-1], sp_o.shape[:-1]
    rows = int(math.prod(outer_in))
    d_inner = int(sp_x.shape[-1])
    use_pdl_t = bool(st.enable_pdl)
    skip_device_alloc = st.precompile_only or (st.compile_queue is not None)
    if has_fwd and fwd_fn is None:
        fwd_perm_np = np.ascontiguousarray(
            np.swapaxes(np.arange(rows, dtype=np.int32).reshape(outer_in), d0, d1).reshape(-1),
            dtype=np.int32,
        )
        fwd_perm_g = None if skip_device_alloc else sleek.from_numpy(fwd_perm_np).to(st.device)
        k_tf = _make_embed_fwd(st.cache, sp_x.dtype, "int32", rows, rows, d_inner, pdl=use_pdl_t)

        def _ftrans(ctx, _x=xn, _o=outs[0], _fp=fwd_perm_g, _k=k_tf):
            _k(table=_to_2d(ctx[_x]), ids=_fp, y=_to_2d(ctx[_o]))

        fwd_fn = _ftrans
    if has_bwd:
        assert dx_n is not None
        sp_dy, sp_dx = st.sg.specs[bwd_ins[0]], st.sg.specs[dx_n]
        bwd_perm_np = np.ascontiguousarray(
            np.swapaxes(np.arange(rows, dtype=np.int32).reshape(outer_out), d0, d1).reshape(-1),
            dtype=np.int32,
        )
        bwd_perm_g = None if skip_device_alloc else sleek.from_numpy(bwd_perm_np).to(st.device)
        k_tb = _make_embed_fwd(st.cache, sp_dy.dtype, "int32", rows, rows, d_inner, pdl=use_pdl_t)
        if sp_dy.dtype == sp_dx.dtype:

            def _btrans(ctx, _dy=bwd_ins[0], _dx=dx_n, _bp=bwd_perm_g, _k=k_tb):
                _k(table=_to_2d(ctx[_dy]), ids=_bp, y=_to_2d(ctx[_dx]))
        else:
            assert tmp_n is not None
            k_tc = _make_cast_2d(st.cache, sp_dy.dtype, sp_dx.dtype, rows, d_inner, pdl=use_pdl_t)

            def _btrans(ctx, _dy=bwd_ins[0], _tmp=tmp_n, _dx=dx_n, _bp=bwd_perm_g, _k=k_tb, _kc=k_tc):
                _k(table=_to_2d(ctx[_dy]), ids=_bp, y=_to_2d(ctx[_tmp]))
                _kc(x=_to_2d(ctx[_tmp]), y=_to_2d(ctx[_dx]))

        bwd_fn = _btrans
    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


def _lower_qkv_split_transpose(st: _GpuLowerState, meta: dict[str, Any], *, plan_only: bool = False):
    bname = meta["block_name"]
    phase_mode = meta.get("phase_mode", "both")
    ins, outs = meta["inputs"], meta["outputs"]
    bwd_ins, bwd_outs = meta["bwd_inputs"], meta["bwd_outputs"]
    bwd_targets = meta.get("bwd_targets", ())
    attrs = meta["attrs"]

    qkv_n = ins[0]
    sp_qkv = st.sg.specs[qkv_n]
    has_fwd = phase_mode != "bwd_only"
    dqkv_n = bwd_targets[0] if (bwd_outs and len(bwd_targets) > 0) else None
    has_bwd = bool(bwd_outs and dqkv_n is not None)

    extra_bwd_writes: list[str] = []
    dq_n = dk_n = dv_n = None
    present_dts: set[str] = set()
    cast_specs: list[tuple[str, str, str]] = []
    eff_dq: str | None = None
    eff_dk: str | None = None
    eff_dv: str | None = None
    dt_in = sp_qkv.dtype

    if has_bwd:
        assert dqkv_n is not None
        sp_dqkv = st.sg.specs[dqkv_n]
        dq_key = f"d_{_orig_name(outs[0])}"
        dk_key = f"d_{_orig_name(outs[1])}"
        dv_key = f"d_{_orig_name(outs[2])}"
        dq_n = dq_key if dq_key in bwd_ins else None
        dk_n = dk_key if dk_key in bwd_ins else None
        dv_n = dv_key if dv_key in bwd_ins else None

        present_dts = {st.sg.specs[n].dtype for n in (dq_n, dk_n, dv_n) if n is not None}
        if not present_dts:
            dt_in = sp_dqkv.dtype
            eff_dq, eff_dk, eff_dv = dq_n, dk_n, dv_n
        elif len(present_dts) == 1:
            dt_in = next(iter(present_dts))
            eff_dq, eff_dk, eff_dv = dq_n, dk_n, dv_n
        else:
            dt_in = sp_dqkv.dtype
            eff_names: list[str | None] = []
            for tag, gn in (("dq", dq_n), ("dk", dk_n), ("dv", dv_n)):
                if gn is None or st.sg.specs[gn].dtype == dt_in:
                    eff_names.append(gn)
                else:
                    sp_g = st.sg.specs[gn]
                    tmp_n = st.decl(f"_qkv_{tag}_cast_{bname}", sp_g.shape, dt_in)
                    extra_bwd_writes.append(tmp_n)
                    cast_specs.append((gn, tmp_n, sp_g.dtype))
                    eff_names.append(tmp_n)
            eff_dq, eff_dk, eff_dv = eff_names[0], eff_names[1], eff_names[2]

    if plan_only:
        return (_plan_noop if has_fwd else None), (_plan_noop if has_bwd else None), meta["saved"], [], extra_bwd_writes

    if sp_qkv.dtype not in _LAYOUT_DTYPES:
        raise NotImplementedError(f"GPU qkv_split_transpose supports bfloat16/float16/float32, got {sp_qkv.dtype}")
    b_dim, t_dim, c_dim = (int(x) for x in sp_qkv.shape)
    hq = int(attrs["n_heads"])
    hkv = int(attrs["n_kv_heads"])
    d_dim = c_dim // (hq + 2 * hkv)
    use_pdl = bool(st.enable_pdl)
    tgt = str(resolve_target(st.cache.target))

    fwd_fn = None
    if has_fwd:
        if st.enqueue_ptx_task(
            ("qkv_split_transpose_fwd", tgt, sp_qkv.dtype, use_pdl, st.cache.allow_spill),
            lambda _t=tgt, _dt=sp_qkv.dtype, _p=use_pdl, _sp=st.cache.allow_spill: (
                compile_qkv_split_transpose_fwd_cubin(_t, _dt, pdl=_p, allow_spill=_sp)
            ),
        ):
            nk_fwd = None
        elif st.precompile_only:
            compile_qkv_split_transpose_fwd_cubin(tgt, sp_qkv.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill)
            nk_fwd = None
        else:
            nk_fwd = get_qkv_split_transpose_fwd_kernel(
                st.cache.target, sp_qkv.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
            )
        st.set_cache_entry(("qkv_split_transpose_fwd", sp_qkv.dtype, use_pdl), nk_fwd)

        def _fqkv(
            ctx,
            _qkv=qkv_n,
            _q=outs[0],
            _k=outs[1],
            _v=outs[2],
            _b=b_dim,
            _t=t_dim,
            _hq=hq,
            _hkv=hkv,
            _d=d_dim,
            _nk=nk_fwd,
            _dt=sp_qkv.dtype,
            _pdl=use_pdl,
        ):
            launch_qkv_split_transpose_fwd(
                ctx[_qkv], ctx[_q], ctx[_k], ctx[_v], b=_b, t=_t, hq=_hq, hkv=_hkv, d=_d, nk=_nk, dt=_dt, pdl=_pdl
            )

        fwd_fn = _fqkv

    bwd_fn = None
    if has_bwd:
        assert dqkv_n is not None
        sp_dqkv = st.sg.specs[dqkv_n]
        if sp_dqkv.dtype not in _LAYOUT_DTYPES:
            raise NotImplementedError(
                f"GPU qkv_split_transpose backward supports bfloat16/float16/float32, got {sp_dqkv.dtype}"
            )
        if dt_in not in _LAYOUT_DTYPES:
            raise NotImplementedError(f"GPU qkv_split_transpose backward unsupported grad dtype {dt_in}")
        casts: list[tuple[str, str, Any]] = []
        for gn, tmp_n, g_dt in cast_specs:
            sp_g = st.sg.specs[gn]
            rows_g = int(math.prod(sp_g.shape[:-1]))
            cols_g = int(sp_g.shape[-1])
            casts.append((gn, tmp_n, _make_cast_2d(st.cache, g_dt, dt_in, rows_g, cols_g)))

        if st.enqueue_ptx_task(
            ("qkv_split_transpose_bwd", tgt, dt_in, sp_dqkv.dtype, use_pdl, st.cache.allow_spill),
            lambda _t=tgt, _di=dt_in, _do=sp_dqkv.dtype, _p=use_pdl, _sp=st.cache.allow_spill: (
                compile_qkv_split_transpose_bwd_cubin(_t, _di, _do, pdl=_p, allow_spill=_sp)
            ),
        ):
            nk_bwd = None
        elif st.precompile_only:
            compile_qkv_split_transpose_bwd_cubin(
                tgt, dt_in, sp_dqkv.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
            )
            nk_bwd = None
        else:
            nk_bwd = get_qkv_split_transpose_bwd_kernel(
                st.cache.target, dt_in, sp_dqkv.dtype, pdl=use_pdl, allow_spill=st.cache.allow_spill
            )
        st.set_cache_entry(("qkv_split_transpose_bwd", dt_in, sp_dqkv.dtype, use_pdl), nk_bwd)

        def _bqkv(
            ctx,
            _dq=eff_dq,
            _dk=eff_dk,
            _dv=eff_dv,
            _dqkv=dqkv_n,
            _casts=tuple(casts),
            _b=b_dim,
            _t=t_dim,
            _hq=hq,
            _hkv=hkv,
            _d=d_dim,
            _nk=nk_bwd,
            _di=dt_in,
            _do=sp_dqkv.dtype,
            _pdl=use_pdl,
        ):
            for src_n, dst_n, ck in _casts:
                ck(x=_to_2d(ctx[src_n]), y=_to_2d(ctx[dst_n]))
            launch_qkv_split_transpose_bwd(
                ctx[_dq] if _dq is not None else None,
                ctx[_dk] if _dk is not None else None,
                ctx[_dv] if _dv is not None else None,
                ctx[_dqkv],
                b=_b,
                t=_t,
                hq=_hq,
                hkv=_hkv,
                d=_d,
                nk=_nk,
                dt_in=_di,
                dt_out=_do,
                pdl=_pdl,
            )

        bwd_fn = _bqkv

    return fwd_fn, bwd_fn, meta["saved"], [], extra_bwd_writes


__all__ = [
    "_attn_bwd_sem_shape",
    "_lower_attention",
    "_lower_qk_norm_rope",
    "_lower_qkv_split_transpose",
    "_lower_rope",
    "_lower_transpose",
    "generate_qkv_split_transpose_bwd_f16_ptx",
    "generate_qkv_split_transpose_fwd_f16_ptx",
    "generate_transpose_4d_12_f16_ptx",
]
