# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch Blackwell attention custom_op bridge and Paged-KV decode integration."""
from __future__ import annotations

import dataclasses
import math
from typing import Any

from .._attention import (
    _block_mask_fingerprint,
    _check_variant_args,
    _get_or_build_block_mask,
    _get_or_compile,
    _merge_attn_schedule_pins,
    _resolve_causal,
    _validate_qkv_layout,
    attention as _core_attention,
)
from .._compile import _resolve_default_target
from ..dsl._core.base import EmitError, Where
from ..dsl._core.score_mod import ScoreCond, trace_mask_mod, trace_score_mod, uses_vars
from ..dsl.attention import AttentionVariant, validate_fp8_causal_scale_safety
from ..dsl.block_mask import (
    BlockMask,
    causal_block_mask,
    create_block_mask,
    document_block_mask,
    prefix_lm_block_mask,
    sliding_window_block_mask,
    strided_block_mask,
)
from ..paged_kv import PagedKVCache, paged_kv_decode
from ._batch_invariant import (
    batch_invariant_extra_kwargs,
    enable_batch_invariance,
    is_batch_invariant_enabled,
    resolve_attention_batch_invariant,
)
from ._common import (
    _CACHE_LOCK,
    _allow_meta_device,
    _assume_const,
    _BoundedRegistry,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    torch,
)

_ATTN_REGISTRY = _BoundedRegistry(maxsize=256)
_ATTN_BWD_OPTS = _BoundedRegistry(maxsize=256)
_CUSTOM_OPS_READY = False
_COMPILE_WHERE = Where("sleek.torch.attention", 0, "")


def _is_fp8_or_u8_dtype(dt: torch.dtype, fp8_dt: torch.dtype | None) -> bool:
    return dt == torch.uint8 or (fp8_dt is not None and dt == fp8_dt)


@_assume_const
def _fp8_v_block_kv(target: str | None) -> int:
    eff = _resolve_default_target(target or None)
    return 64 if eff.startswith("sm_12") else 128


def _shape_eq(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    return len(a) == len(b) and all(x == y for x, y in zip(a, b, strict=True))


def _validate_fp8_scale_tensor(
    t: torch.Tensor | None,
    *,
    name: str,
    B: int,
    H: int,
    D: int,
    n_kv_blk: int,
    granularity: str,
    causal: bool,
    allow_causal_scale_leak: bool,
    where: Where,
) -> None:
    if t is None:
        return
    if t.dtype != torch.float32:
        raise TypeError(f"sleek.torch.attention (fp8_e4m3): {name} must have dtype float32, got {t.dtype}")
    if not t.is_contiguous():
        raise ValueError(f"sleek.torch.attention (fp8_e4m3): {name} must be contiguous")
    shp = tuple(t.shape)
    ndim = len(shp)
    is_scalar_shape = ndim == 0 or (ndim == 1 and shp[0] == 1)
    if (
        name == "v_scale"
        and is_scalar_shape
        and causal
        and granularity in ("per_channel", "per_block")
        and not allow_causal_scale_leak
    ):
        raise EmitError(
            "E-ATTN-CAUSAL-SCALE-LEAK",
            f"causal FP8 attention with v_scale_granularity={granularity!r} refuses scalar-shaped "
            f"v_scale tensor {shp}: a single scalar acts as a shared per-tensor V scale across future keys",
            where,
            "pass a per-channel/per-block CUDA float32 v_scale tensor, use v_scale=None/1.0, "
            "set causal=False, or explicitly opt in with allow_causal_scale_leak=True "
            "(OPT_CONTRACT('attn_fp8_shared_v_scale'))",
        )
    if granularity == "per_tensor":
        if ndim <= 4 and all(d == 1 for d in shp):
            return
        raise ValueError(f"sleek.torch.attention (fp8_e4m3): {name} (per_tensor) expects shape (1,), got {shp}")
    if granularity == "per_head":
        if (
            ndim == 0
            or (ndim == 1 and (shp[0] == 1 or shp[0] == H))
            or (ndim == 2 and shp[0] == B and shp[1] == H)
            or (ndim == 3 and shp[0] == B and shp[1] == H and shp[2] == 1)
            or (ndim == 4 and shp[0] == B and shp[1] == H and shp[2] == 1 and shp[3] == 1)
        ):
            return
        raise ValueError(
            f"sleek.torch.attention (fp8_e4m3): {name} (per_head) expects shape (1,), ({H},), or ({B}, {H}), got {shp}"
        )
    if granularity == "per_channel":
        if (
            (ndim == 1 and shp[0] == D)
            or (ndim == 2 and shp[0] == H and shp[1] == D)
            or (ndim == 3 and shp[0] == B and shp[1] == H and shp[2] == D)
            or (ndim == 4 and shp[0] == B and shp[1] == H and shp[2] == 1 and shp[3] == D)
        ):
            return
        raise ValueError(
            f"sleek.torch.attention (fp8_e4m3): {name} (per_channel) expects shape ({D},), ({H}, {D}), "
            f"or ({B}, {H}, {D}), got {shp}"
        )
    if granularity == "per_block":
        if (ndim == 2 and shp[0] == H and shp[1] == n_kv_blk) or (
            ndim == 3 and shp[0] == B and shp[1] == H and shp[2] == n_kv_blk
        ):
            return
        raise ValueError(
            f"sleek.torch.attention (fp8_e4m3): {name} (per_block) expects shape ({H}, {n_kv_blk}) "
            f"or ({B}, {H}, {n_kv_blk}), got {shp}"
        )
    raise ValueError(f"sleek.torch.attention (fp8_e4m3): unsupported scale granularity={granularity!r}")


def _validate_fp8_op_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_scale_t: torch.Tensor | None,
    k_scale_t: torch.Tensor | None,
    v_scale_t: torch.Tensor | None,
    v_bf16: torch.Tensor | None,
    v_scale_f: float,
    causal: bool,
    v_scale_granularity: str,
    bf16_diagonal_band: bool,
    allow_causal_scale_leak: bool,
    target: str,
    *,
    allow_meta: bool,
    where: Where,
) -> tuple[bool, int, int, int, int, int, int]:
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    if fp8_dt is None:
        raise RuntimeError("sleek.torch.attention (fp8_e4m3) requires torch.float8_e4m3fn support")
    eff_causal = bool(causal)
    eff_gran = str(v_scale_granularity)
    eff_diag = bool(bf16_diagonal_band)
    eff_allow = bool(allow_causal_scale_leak)
    validate_fp8_causal_scale_safety(
        precision="fp8_e4m3",
        causal=eff_causal,
        v_scale_granularity=eff_gran,
        bf16_diagonal_band=eff_diag,
        allow_causal_scale_leak=eff_allow,
        where=where,
    )
    if (
        v_scale_t is None
        and float(v_scale_f) != 1.0
        and eff_causal
        and eff_gran in ("per_channel", "per_block")
        and not eff_allow
    ):
        raise EmitError(
            "E-ATTN-CAUSAL-SCALE-LEAK",
            f"causal FP8 attention with v_scale_granularity={eff_gran!r} refuses non-1.0 scalar "
            f"v_scale={float(v_scale_f)!r}: a single scalar acts as a shared per-tensor V scale across future keys",
            where,
            "pass a per-channel/per-block CUDA float32 v_scale tensor, use v_scale=None/1.0, "
            "set causal=False, or explicitly opt in with allow_causal_scale_leak=True "
            "(OPT_CONTRACT('attn_fp8_shared_v_scale'))",
        )
    batched, B, Hq, Hkv, T, TKV, head_dim = _validate_qkv_layout(q, k, v, caller="sleek.torch.attention")
    if head_dim not in (64, 128):
        raise ValueError(f"sleek.torch.attention (fp8_e4m3) supports head_dim in (64, 128), got {head_dim}")
    if q.dtype != fp8_dt or k.dtype != fp8_dt or v.dtype != fp8_dt:
        raise TypeError(
            f"sleek.torch.attention (fp8_e4m3) expects float8_e4m3fn q/k/v tensors, "
            f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
        )
    _check_cuda_same_device(
        (
            ("q", q),
            ("k", k),
            ("v", v),
            ("q_scale", q_scale_t),
            ("k_scale", k_scale_t),
            ("v_scale", v_scale_t),
            ("v_bf16", v_bf16),
        ),
        "sleek.torch.attention",
        allow_meta=allow_meta,
    )
    if eff_diag and eff_causal and v_bf16 is None:
        raise ValueError("sleek.torch.attention (fp8_e4m3): bf16_diagonal_band=True requires v_bf16 tensor")
    if v_bf16 is not None:
        if v_bf16.dtype != torch.bfloat16:
            raise TypeError(
                f"sleek.torch.attention (fp8_e4m3): v_bf16 must have dtype bfloat16, got {v_bf16.dtype}"
            )
        if not _shape_eq(tuple(v_bf16.shape), tuple(v.shape)):
            raise ValueError(
                f"sleek.torch.attention (fp8_e4m3): v_bf16 shape {tuple(v_bf16.shape)} != v shape {tuple(v.shape)}"
            )
    block_kv = _fp8_v_block_kv(target or None)
    n_kv_blk = max(1, (TKV + block_kv - 1) // block_kv)
    _validate_fp8_scale_tensor(
        q_scale_t,
        name="q_scale",
        B=B,
        H=Hq,
        D=head_dim,
        n_kv_blk=n_kv_blk,
        granularity="per_head",
        causal=eff_causal,
        allow_causal_scale_leak=eff_allow,
        where=where,
    )
    _validate_fp8_scale_tensor(
        k_scale_t,
        name="k_scale",
        B=B,
        H=Hkv,
        D=head_dim,
        n_kv_blk=n_kv_blk,
        granularity="per_head",
        causal=eff_causal,
        allow_causal_scale_leak=eff_allow,
        where=where,
    )
    _validate_fp8_scale_tensor(
        v_scale_t,
        name="v_scale",
        B=B,
        H=Hkv,
        D=head_dim,
        n_kv_blk=n_kv_blk,
        granularity=eff_gran,
        causal=eff_causal,
        allow_causal_scale_leak=eff_allow,
        where=where,
    )
    return batched, B, Hq, Hkv, T, TKV, head_dim


@_assume_const
def _ensure_attn_custom_ops() -> None:
    global _CUSTOM_OPS_READY
    if _CUSTOM_OPS_READY:
        return
    with _CACHE_LOCK:
        if _CUSTOM_OPS_READY:
            return

        @torch.library.custom_op("sleek::attention_fwd", mutates_args=())
        def _attn_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            op_key: str,
            scale: float,
            window: int,
            q_offset: int,
            nondet_dq: bool,
            doc_id: torch.Tensor | None,
            key_mask: torch.Tensor | None,
            head_bias: torch.Tensor | None,
            score_bias: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            ca, bm = _ATTN_REGISTRY[op_key]
            bi_extra = batch_invariant_extra_kwargs(ca, is_batch_invariant_enabled())
            out, lse = ca(
                q,
                k,
                v,
                scale=scale,
                window=window,
                q_offset=q_offset,
                block_mask=bm,
                doc_id=doc_id,
                key_mask=key_mask,
                head_bias=head_bias,
                score_bias=score_bias,
                return_lse=True,
                **bi_extra,
            )
            return out, lse

        @_attn_fwd.register_fake
        def _attn_fwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            op_key: str,
            scale: float,
            window: int,
            q_offset: int,
            nondet_dq: bool,
            doc_id: torch.Tensor | None,
            key_mask: torch.Tensor | None,
            head_bias: torch.Tensor | None,
            score_bias: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _check_cuda_same_device(
                (
                    ("q", q),
                    ("k", k),
                    ("v", v),
                    ("doc_id", doc_id),
                    ("key_mask", key_mask),
                    ("head_bias", head_bias),
                    ("score_bias", score_bias),
                ),
                "sleek.torch.attention",
                allow_meta=True,
            )
            if q.dim() == 4:
                B, Hq, T, D = q.shape
                return q.new_empty((B, Hq, T, D)), q.new_empty((B, Hq, T), dtype=torch.float32)
            T, Hq, D = q.shape
            return q.new_empty((T, Hq, D)), q.new_empty((T, Hq), dtype=torch.float32)

        @torch.library.custom_op("sleek::attention_bwd", mutates_args=())
        def _attn_bwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            o: torch.Tensor,
            lse: torch.Tensor,
            do: torch.Tensor,
            op_key: str,
            scale: float,
            nondet_dq: bool,
            doc_id: torch.Tensor | None,
            key_mask: torch.Tensor | None,
            head_bias: torch.Tensor | None,
            score_bias: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            ca, bm = _ATTN_REGISTRY[op_key]
            bwd_pdl, bwd_persistent, bwd_cg = _ATTN_BWD_OPTS.get(op_key) or (False, False, None)
            bi_extra = batch_invariant_extra_kwargs(ca.backward, is_batch_invariant_enabled())
            if ca.variant.score_bias_grad:
                dq, dk, dv, dsb = ca.backward(
                    q,
                    k,
                    v,
                    o,
                    lse,
                    do,
                    scale=scale,
                    block_mask=bm,
                    doc_id=doc_id,
                    key_mask=key_mask,
                    head_bias=head_bias,
                    score_bias=score_bias,
                    return_d_score_bias=True,
                    nondet_dq=nondet_dq,
                    cta_group=bwd_cg,
                    use_pdl=bwd_pdl,
                    persistent=bwd_persistent,
                    **bi_extra,
                )
                return dq, dk, dv, dsb
            dq, dk, dv = ca.backward(
                q,
                k,
                v,
                o,
                lse,
                do,
                scale=scale,
                block_mask=bm,
                doc_id=doc_id,
                key_mask=key_mask,
                head_bias=head_bias,
                score_bias=score_bias,
                nondet_dq=nondet_dq,
                cta_group=bwd_cg,
                use_pdl=bwd_pdl,
                persistent=bwd_persistent,
                **bi_extra,
            )
            return dq, dk, dv, torch.empty((0,), device=q.device, dtype=torch.float32)

        @_attn_bwd.register_fake
        def _attn_bwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            o: torch.Tensor,
            lse: torch.Tensor,
            do: torch.Tensor,
            op_key: str,
            scale: float,
            nondet_dq: bool,
            doc_id: torch.Tensor | None,
            key_mask: torch.Tensor | None,
            head_bias: torch.Tensor | None,
            score_bias: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            entry = _ATTN_REGISTRY.get(op_key)
            need_sbg = bool(entry is not None and entry[0].variant.score_bias_grad)
            dsb_fake = (
                torch.empty_like(score_bias, dtype=torch.float32)
                if (score_bias is not None and need_sbg)
                else torch.empty((0,), device=q.device, dtype=torch.float32)
            )
            return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v), dsb_fake

        def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
            q, k, v, op_key, scale, _window, _q_offset, nondet_dq, doc_id, key_mask, head_bias, score_bias = inputs
            o, lse = output
            ctx.save_for_backward(q, k, v, o, lse, doc_id, key_mask, head_bias, score_bias)
            ctx.op_key = op_key
            ctx.scale = scale
            ctx.nondet_dq = nondet_dq

        def _backward(ctx: Any, grad_o: torch.Tensor, grad_lse: torch.Tensor | None):
            q, k, v, o, lse, doc_id, key_mask, head_bias, score_bias = ctx.saved_tensors
            dq, dk, dv, dsb = torch.ops.sleek.attention_bwd(
                q,
                k,
                v,
                o,
                lse,
                grad_o.contiguous(),
                ctx.op_key,
                ctx.scale,
                ctx.nondet_dq,
                doc_id,
                key_mask,
                head_bias,
                score_bias,
            )
            grad_sb = dsb if (score_bias is not None and dsb.numel() > 0) else None
            return dq, dk, dv, None, None, None, None, None, None, None, None, grad_sb

        _attn_fwd.register_autograd(_backward, setup_context=_setup_context)

        @torch.library.custom_op("sleek::paged_kv_decode", mutates_args=())
        def _paged_kv_decode_op(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
            page_table: torch.Tensor,
            kv_lens: torch.Tensor,
            causal: bool,
            softcap: float,
            scale: float,
            return_lse: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            bi_extra = batch_invariant_extra_kwargs(paged_kv_decode, is_batch_invariant_enabled())
            res = paged_kv_decode(
                q,
                k_cache,
                v_cache,
                page_table=page_table,
                kv_lens=kv_lens,
                causal=bool(causal),
                softcap=float(softcap),
                scale=float(scale),
                return_lse=bool(return_lse),
                target=target or None,
                **bi_extra,
            )
            if return_lse:
                return res[0], res[1]
            return res, torch.empty((0,), device=q.device, dtype=torch.float32)

        @_paged_kv_decode_op.register_fake
        def _paged_kv_decode_fake(
            q: torch.Tensor,
            k_cache: torch.Tensor,
            v_cache: torch.Tensor,
            page_table: torch.Tensor,
            kv_lens: torch.Tensor,
            causal: bool,
            softcap: float,
            scale: float,
            return_lse: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _check_cuda_same_device(
                (
                    ("q", q),
                    ("k_cache", k_cache),
                    ("v_cache", v_cache),
                    ("page_table", page_table),
                    ("kv_lens", kv_lens),
                ),
                "sleek.torch.attention",
                allow_meta=True,
            )
            out_fake = torch.empty_like(q)
            if return_lse:
                lse_shape = (q.shape[0], q.shape[1], q.shape[2]) if q.dim() == 4 else (q.shape[0], q.shape[1])
                lse_fake = q.new_empty(lse_shape, dtype=torch.float32)
            else:
                lse_fake = q.new_empty((0,), dtype=torch.float32)
            return out_fake, lse_fake

        @torch.library.custom_op("sleek::attention_fp8_fwd", mutates_args=())
        def _attn_fp8_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            q_scale_t: torch.Tensor | None,
            k_scale_t: torch.Tensor | None,
            v_scale_t: torch.Tensor | None,
            v_bf16: torch.Tensor | None,
            q_scale_f: float,
            k_scale_f: float,
            v_scale_f: float,
            causal: bool,
            scale: float,
            has_scale: bool,
            q_offset: int,
            v_scale_granularity: str,
            bf16_diagonal_band: bool,
            allow_causal_scale_leak: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_fp8_op_inputs(
                q,
                k,
                v,
                q_scale_t,
                k_scale_t,
                v_scale_t,
                v_bf16,
                v_scale_f,
                causal,
                v_scale_granularity,
                bf16_diagonal_band,
                allow_causal_scale_leak,
                target,
                allow_meta=False,
                where=_fp8_where(),
            )
            if q.dim() == 4:
                out_shape = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]), int(q.shape[3]))
                lse_shape = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]))
            else:
                out_shape = (int(q.shape[0]), int(q.shape[1]), int(q.shape[2]))
                lse_shape = (int(q.shape[0]), int(q.shape[1]))
            out_t = torch.empty(out_shape, dtype=torch.bfloat16, device=q.device)
            lse_t = torch.empty(lse_shape, dtype=torch.float32, device=q.device)
            qs_arg: Any = q_scale_t if q_scale_t is not None else (None if q_scale_f == 1.0 else float(q_scale_f))
            ks_arg: Any = k_scale_t if k_scale_t is not None else (None if k_scale_f == 1.0 else float(k_scale_f))
            vs_arg: Any = v_scale_t if v_scale_t is not None else (None if v_scale_f == 1.0 else float(v_scale_f))
            bi_extra = batch_invariant_extra_kwargs(_core_attention, is_batch_invariant_enabled())
            _core_attention(
                q,
                k,
                v,
                causal=bool(causal),
                scale=(float(scale) if has_scale else None),
                q_offset=int(q_offset),
                precision="fp8_e4m3",
                q_scale=qs_arg,
                k_scale=ks_arg,
                v_scale=vs_arg,
                v_scale_granularity=v_scale_granularity,
                bf16_diagonal_band=bool(bf16_diagonal_band),
                v_bf16=v_bf16,
                allow_causal_scale_leak=bool(allow_causal_scale_leak),
                return_lse=True,
                out=out_t,
                lse=lse_t,
                target=target or None,
                stream=_resolve_torch_stream(q),
                **bi_extra,
            )
            return out_t, lse_t

        @_attn_fp8_fwd.register_fake
        def _attn_fp8_fwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            q_scale_t: torch.Tensor | None,
            k_scale_t: torch.Tensor | None,
            v_scale_t: torch.Tensor | None,
            v_bf16: torch.Tensor | None,
            q_scale_f: float,
            k_scale_f: float,
            v_scale_f: float,
            causal: bool,
            scale: float,
            has_scale: bool,
            q_offset: int,
            v_scale_granularity: str,
            bf16_diagonal_band: bool,
            allow_causal_scale_leak: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_fp8_op_inputs(
                q,
                k,
                v,
                q_scale_t,
                k_scale_t,
                v_scale_t,
                v_bf16,
                v_scale_f,
                causal,
                v_scale_granularity,
                bf16_diagonal_band,
                allow_causal_scale_leak,
                target,
                allow_meta=True,
                where=_COMPILE_WHERE,
            )
            if q.dim() == 4:
                B, Hq, T, D = q.shape
                return (
                    q.new_empty((B, Hq, T, D), dtype=torch.bfloat16),
                    q.new_empty((B, Hq, T), dtype=torch.float32),
                )
            T, Hq, D = q.shape
            return (
                q.new_empty((T, Hq, D), dtype=torch.bfloat16),
                q.new_empty((T, Hq), dtype=torch.float32),
            )

        _register_forward_only_autograd(
            _attn_fp8_fwd,
            "sleek.torch.attention (precision='fp8_e4m3') currently supports forward only; "
            "use BF16 attention for backward",
        )

        _CUSTOM_OPS_READY = True


@_assume_const
def _prepare_attn_op_key(
    head_dim: int,
    batched: bool,
    causal: bool,
    window: int,
    softcap: float,
    alibi: bool,
    alibi_scale: float,
    sink_logit: float | None,
    score_mod: Any,
    mask_mod: Any,
    use_bm: bool,
    use_doc: bool,
    use_km: bool,
    use_hb: bool,
    use_sb: bool,
    use_sbg: bool,
    fast_softmax: bool,
    variant: AttentionVariant | None,
    target: str | None,
    block_mask: Any,
    bm_dims: tuple[int, int, int, int] | None,
    pdl: bool = False,
    persistent: bool = False,
    cta_group: int | None = None,
) -> tuple[str, int]:
    _ensure_attn_custom_ops()
    if variant is None:
        traced_sm = trace_score_mod(score_mod) if score_mod is not None else None
        traced_mm = trace_mask_mod(mask_mod) if mask_mod is not None else None
        eff_hb = bool(use_hb or ("head_bias" in uses_vars(traced_sm)))
        extra_pins = _merge_attn_schedule_pins(
            None,
            pdl=bool(pdl),
            cta_group=cta_group,
            head_dim=head_dim,
            target=target,
            caller="sleek.torch.attention",
        )
        variant = AttentionVariant(
            head_dim=head_dim,
            causal=causal,
            window=window,
            softcap=softcap,
            alibi=alibi,
            alibi_scale=alibi_scale,
            sink_logit=sink_logit,
            score_mod=traced_sm,
            mask_mod=traced_mm,
            batched=batched,
            block_mask=use_bm,
            doc_mask=use_doc,
            key_mask=use_km,
            head_bias=eff_hb,
            score_bias=use_sb,
            score_bias_grad=use_sbg,
            fast_softmax=fast_softmax,
            extra_pins=extra_pins,
        )
    else:
        if use_sb and not variant.score_bias:
            raise ValueError("sleek.torch.attention: score_bias tensor provided but variant.score_bias=False")
        if use_sbg and not variant.score_bias_grad:
            raise ValueError(
                "sleek.torch.attention: score_bias.requires_grad=True requires variant.score_bias_grad=True"
            )
        merged_pins = _merge_attn_schedule_pins(
            variant.extra_pins,
            pdl=bool(pdl),
            cta_group=cta_group,
            head_dim=head_dim,
            target=target,
            caller="sleek.torch.attention",
        )
        if merged_pins != dict(variant.extra_pins or {}):
            variant = dataclasses.replace(variant, extra_pins=merged_pins)
    vkey, ca = _get_or_compile(variant, target=target)
    eff_bm = block_mask
    if eff_bm is None and variant.mask_mod is not None and not use_doc and bm_dims is not None:
        b_d, hq_d, t_d, tkv_d = bm_dims
        eff_bm = _get_or_build_block_mask(
            variant.mask_mod,
            B=b_d,
            Hq=hq_d,
            T=t_d,
            TKV=tkv_d,
            q_block_size=ca.q_block_size,
            kv_block_size=ca.kv_block_size,
        )
    bm_tag = _block_mask_fingerprint(eff_bm)
    eff_bwd_pdl = bool(pdl or (variant.extra_pins or {}).get("attn.pdl", False))
    eff_bwd_persistent = bool(persistent)
    eff_bwd_cg: int | None
    if cta_group is None:
        eff_bwd_cg = None
    elif int(cta_group) == 1:
        eff_bwd_cg = 1
    else:
        # 2-CTA backward is supported for head_dim=128; head_dim=64 uses 2-CTA fwd + 1-CTA bwd.
        eff_bwd_cg = 2 if int(head_dim) == 128 else None
    if eff_bwd_pdl or eff_bwd_persistent or eff_bwd_cg is not None:
        op_key = f"{vkey}:{bm_tag}:p{int(eff_bwd_pdl)}r{int(eff_bwd_persistent)}c{eff_bwd_cg or 0}"
    else:
        op_key = f"{vkey}:{bm_tag}"
    _ATTN_REGISTRY.set(op_key, (ca, eff_bm))
    _ATTN_BWD_OPTS.set(op_key, (eff_bwd_pdl, eff_bwd_persistent, eff_bwd_cg))
    return op_key, int(variant.window)


def _fp8_where() -> Where:
    return _COMPILE_WHERE if torch.compiler.is_compiling() else Where.here()


def _split_fp8_scale(val: Any, name: str) -> tuple[torch.Tensor | None, float]:
    if val is None:
        return None, 1.0
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return None, float(val)
    if isinstance(val, torch.Tensor):
        if val.dtype != torch.float32:
            raise TypeError(f"sleek.torch.attention (fp8_e4m3): {name} must have dtype float32, got {val.dtype}")
        if not val.is_contiguous():
            raise ValueError(f"sleek.torch.attention (fp8_e4m3): {name} must be contiguous")
        return val, 1.0
    raise TypeError(
        f"sleek.torch.attention (fp8_e4m3): {name} must be None, float, or a CUDA float32 torch.Tensor, "
        f"got {type(val).__name__}"
    )


def _validate_fp8_attn_config(
    head_dim: int,
    batched: bool,
    causal: bool | None,
    window: int,
    softcap: float,
    alibi: bool,
    alibi_scale: float,
    sink_logit: float | None,
    score_mod: Any,
    mask_mod: Any,
    has_block_mask: bool,
    has_doc_id: bool,
    has_key_mask: bool,
    has_head_bias: bool,
    has_score_bias: bool,
    fast_softmax: bool,
    precision: str,
    v_scale_granularity: str | None,
    bf16_diagonal_band: bool,
    allow_causal_scale_leak: bool,
    v_scale_is_scalar: bool,
    v_scale_scalar: float,
    variant: AttentionVariant | None,
) -> tuple[bool, str, bool, bool]:
    _ensure_attn_custom_ops()
    w_loc = _fp8_where()
    if variant is not None:
        variant = _check_variant_args(
            variant,
            D=head_dim,
            batched=batched,
            causal=causal,
            window=window,
            softcap=softcap,
            alibi=alibi,
            alibi_scale=alibi_scale,
            sink_logit=sink_logit,
            score_mod=score_mod,
            mask_mod=mask_mod,
            fast_softmax=fast_softmax,
            precision=(None if precision == "auto" else precision),
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
            allow_causal_scale_leak=allow_causal_scale_leak,
            caller="sleek.torch.attention",
        )
        if variant.precision != "fp8_e4m3":
            raise ValueError(
                f"sleek.torch.attention: variant.precision={variant.precision!r} does not match fp8_e4m3 inputs "
                "(pass AttentionVariant(precision='fp8_e4m3', ...))"
            )
    eff_causal = (
        bool(variant.causal)
        if variant is not None
        else _resolve_causal(causal, mask_mod=mask_mod, block_mask=(True if has_block_mask else None), caller="sleek.torch.attention")
    )
    eff_v_gran = (
        variant.v_scale_granularity
        if variant is not None
        else ("per_channel" if v_scale_granularity is None else str(v_scale_granularity))
    )
    eff_diag = bool(variant.bf16_diagonal_band) if variant is not None else bool(bf16_diagonal_band)
    eff_allow_leak = bool(variant.allow_causal_scale_leak) if variant is not None else bool(allow_causal_scale_leak)

    validate_fp8_causal_scale_safety(
        precision="fp8_e4m3",
        causal=eff_causal,
        v_scale_granularity=eff_v_gran,
        bf16_diagonal_band=eff_diag,
        allow_causal_scale_leak=eff_allow_leak,
        where=w_loc,
    )
    if (
        v_scale_is_scalar
        and float(v_scale_scalar) != 1.0
        and eff_causal
        and eff_v_gran in ("per_channel", "per_block")
        and not eff_allow_leak
    ):
        raise EmitError(
            "E-ATTN-CAUSAL-SCALE-LEAK",
            f"causal FP8 attention with v_scale_granularity={eff_v_gran!r} refuses non-1.0 scalar "
            f"v_scale={float(v_scale_scalar)!r}: a scalar acts as a shared per-tensor V scale across future keys",
            w_loc,
            "pass a per-channel/per-block CUDA float32 v_scale tensor, use v_scale=None/1.0, "
            "set causal=False, or explicitly opt in with allow_causal_scale_leak=True "
            "(OPT_CONTRACT('attn_fp8_shared_v_scale'))",
        )
    if head_dim not in (64, 128):
        raise ValueError(f"sleek.torch.attention (fp8_e4m3) supports head_dim in (64, 128), got {head_dim}")
    unsupported_fp8 = [
        nm
        for nm, active in (
            ("score_mod", score_mod is not None or (variant is not None and variant.score_mod is not None)),
            ("mask_mod", mask_mod is not None or (variant is not None and variant.mask_mod is not None)),
            ("block_mask", has_block_mask or (variant is not None and variant.block_mask)),
            ("doc_id", has_doc_id or (variant is not None and variant.doc_mask)),
            ("key_mask", has_key_mask or (variant is not None and variant.key_mask)),
            ("head_bias", has_head_bias or (variant is not None and variant.head_bias)),
            ("score_bias", has_score_bias or (variant is not None and variant.score_bias)),
            ("sink_logit", sink_logit is not None or (variant is not None and variant.sink_logit is not None)),
            ("window", bool(window) or (variant is not None and int(variant.window) > 0)),
            ("softcap", bool(softcap) or (variant is not None and float(variant.softcap) > 0.0)),
            ("alibi", bool(alibi) or (variant is not None and variant.alibi)),
        )
        if active
    ]
    if unsupported_fp8:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"sleek.torch.attention (fp8_e4m3) does not yet support {', '.join(unsupported_fp8)}",
            w_loc,
            "use standard BF16 sleek.torch.attention for custom score_mod/mask_mod/softcap/alibi/window/sinks",
        )
    return eff_causal, eff_v_gran, eff_diag, eff_allow_leak


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    score_mod: Any = None,
    mask_mod: Any = None,
    block_mask: BlockMask | None = None,
    doc_id: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    head_bias: torch.Tensor | None = None,
    score_bias: torch.Tensor | None = None,
    page_table: torch.Tensor | None = None,
    kv_lens: torch.Tensor | None = None,
    causal: bool | None = None,
    window: int = 0,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    sink_logit: float | None = None,
    scale: float | None = None,
    q_offset: int = 0,
    fast_softmax: bool = False,
    nondet_dq: bool = False,
    pdl: bool = False,
    persistent: bool = False,
    cta_group: int | None = None,
    precision: str = "auto",
    q_scale: torch.Tensor | float | None = None,
    k_scale: torch.Tensor | float | None = None,
    v_scale: torch.Tensor | float | None = None,
    v_scale_granularity: str | None = None,
    bf16_diagonal_band: bool = False,
    v_bf16: torch.Tensor | None = None,
    allow_causal_scale_leak: bool = False,
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    variant: AttentionVariant | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
):
    """Unified Blackwell attention on 4-D ``(B, H, T, D)`` or 3-D ``(T, H, D)`` PyTorch CUDA tensors.

    Supports BF16 forward & backward (``loss.backward()``, including fused FP32 ``dBias`` when
    ``score_bias.requires_grad=True``), FP8 ``E4M3`` forward (``precision="fp8_e4m3"`` or
    ``float8_e4m3fn`` / ``uint8`` inputs with causal V-scale safety enforcement and optional
    ``bf16_diagonal_band=True``), ``torch.compile(fullgraph=True)``, ``CUDAGraph``, and Paged-KV
    decode when ``page_table`` and ``kv_lens`` are supplied.
    """
    if cta_group is not None:
        if isinstance(cta_group, bool) or not isinstance(cta_group, int) or cta_group not in (1, 2):
            raise ValueError(f"sleek.torch.attention: cta_group must be None, 1, or 2, got {cta_group!r}")
    nondet_dq, fast_softmax, eff_bi = resolve_attention_batch_invariant(
        nondet_dq=bool(nondet_dq),
        fast_softmax=bool(fast_softmax),
        batch_invariant=batch_invariant,
        fn_name="sleek.torch.attention",
    )
    fp8_dt = getattr(torch, "float8_e4m3fn", None)
    allow_meta = _allow_meta_device()
    if page_table is not None or kv_lens is not None:
        if page_table is None or kv_lens is None:
            raise ValueError(
                "sleek.torch.attention: paged-KV decode requires BOTH page_table=(B, max_blocks) and kv_lens=(B,)"
            )
        _check_cuda_same_device(
            (
                ("q", q),
                ("k", k),
                ("v", v),
                ("page_table", page_table),
                ("kv_lens", kv_lens),
            ),
            "sleek.torch.attention",
            allow_meta=allow_meta,
        )
        unsupported = [
            nm
            for nm, val in (
                ("score_mod", score_mod),
                ("mask_mod", mask_mod),
                ("block_mask", block_mask),
                ("doc_id", doc_id),
                ("key_mask", key_mask),
                ("head_bias", head_bias),
                ("score_bias", score_bias),
                ("variant", variant),
                ("cta_group", cta_group),
            )
            if val is not None
        ]
        if alibi:
            unsupported.append("alibi=True")
        if window:
            unsupported.append("window")
        if sink_logit is not None:
            unsupported.append("sink_logit")
        if pdl:
            unsupported.append("pdl=True")
        if persistent:
            unsupported.append("persistent=True")
        if precision == "fp8_e4m3" or any(_is_fp8_or_u8_dtype(t.dtype, fp8_dt) for t in (q, k, v)):
            unsupported.append("precision='fp8_e4m3'")
        if unsupported:
            raise ValueError(
                f"sleek.torch.attention: paged-KV decode does not support {', '.join(unsupported)}; "
                "supported modifiers are causal, softcap, scale, out, lse, return_lse"
            )
        eff_causal_pg = True if causal is None else bool(causal)
        if out is not None or lse is not None:
            bi_extra = batch_invariant_extra_kwargs(paged_kv_decode, eff_bi)
            return paged_kv_decode(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                page_table=page_table.contiguous(),
                kv_lens=kv_lens.contiguous(),
                causal=eff_causal_pg,
                softcap=float(softcap),
                scale=scale,
                return_lse=return_lse,
                out=out,
                lse=lse,
                target=target,
                **bi_extra,
            )
        _ensure_attn_custom_ops()
        d_pg = int(q.shape[-1])
        eff_scale_pg = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_pg)))
        pg_args = (
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            page_table.contiguous(),
            kv_lens.contiguous(),
            eff_causal_pg,
            float(softcap),
            eff_scale_pg,
            bool(return_lse),
            str(target or ""),
        )
        if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
            with enable_batch_invariance(eff_bi):
                o_pg, lse_pg = torch.ops.sleek.paged_kv_decode(*pg_args)
        else:
            o_pg, lse_pg = torch.ops.sleek.paged_kv_decode(*pg_args)
        return (o_pg, lse_pg) if return_lse else o_pg

    if out is not None or lse is not None:
        raise ValueError("sleek.torch.attention: explicit out=/lse= buffers are supported only for paged-KV decode")

    if precision not in ("auto", "bf16", "fp8_e4m3"):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"sleek.torch.attention: unsupported precision={precision!r}",
            _fp8_where(),
            "use precision='auto', 'bf16', or 'fp8_e4m3'",
        )

    if variant is not None and not isinstance(variant, AttentionVariant):
        raise TypeError(f"sleek.torch.attention: variant must be an AttentionVariant, got {type(variant).__name__}")

    batched, B, Hq, Hkv, T, TKV, head_dim = _validate_qkv_layout(q, k, v, caller="sleek.torch.attention")
    q_is_fp8 = _is_fp8_or_u8_dtype(q.dtype, fp8_dt)
    k_is_fp8 = _is_fp8_or_u8_dtype(k.dtype, fp8_dt)
    v_is_fp8 = _is_fp8_or_u8_dtype(v.dtype, fp8_dt)
    any_fp8 = q_is_fp8 or k_is_fp8 or v_is_fp8
    all_fp8 = q_is_fp8 and k_is_fp8 and v_is_fp8

    if precision == "bf16":
        if variant is not None and variant.precision == "fp8_e4m3":
            raise ValueError(
                "sleek.torch.attention: precision='bf16' conflicts with variant.precision='fp8_e4m3'"
            )
        if any_fp8:
            raise TypeError(
                f"sleek.torch.attention (precision='bf16') does not accept float8_e4m3fn or uint8 q/k/v tensors, "
                f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
            )
        want_fp8 = False
    elif precision == "fp8_e4m3":
        if variant is not None and variant.precision != "fp8_e4m3":
            raise ValueError(
                f"sleek.torch.attention: precision='fp8_e4m3' conflicts with variant.precision={variant.precision!r}"
            )
        want_fp8 = True
    else:  # precision == "auto"
        if variant is not None:
            if variant.precision == "bf16":
                if any_fp8:
                    raise TypeError(
                        f"sleek.torch.attention: variant.precision='bf16' does not accept float8_e4m3fn or uint8 "
                        f"q/k/v tensors, got q={q.dtype}, k={k.dtype}, v={v.dtype}"
                    )
                want_fp8 = False
            elif variant.precision == "fp8_e4m3":
                want_fp8 = True
            else:
                want_fp8 = False
        else:
            if any_fp8 and not all_fp8:
                raise TypeError(
                    f"sleek.torch.attention: mixed FP8/uint8 and non-FP8 q/k/v dtypes are not supported; "
                    f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
                )
            want_fp8 = any_fp8

    if want_fp8:
        if pdl or persistent or cta_group is not None:
            unsup_fp8_sched = [
                nm for nm, act in (("pdl", pdl), ("persistent", persistent), ("cta_group", cta_group is not None)) if act
            ]
            raise EmitError(
                "E-ATTN-VARIANT",
                f"sleek.torch.attention (fp8_e4m3) does not yet support {', '.join(unsup_fp8_sched)}",
                _fp8_where(),
                "use standard BF16 sleek.torch.attention for pdl/persistent/cta_group options",
            )
        if fp8_dt is None:
            raise RuntimeError("sleek.torch.attention (fp8_e4m3) requires torch.float8_e4m3fn support")
        qs_t, qs_f = _split_fp8_scale(q_scale, "q_scale")
        ks_t, ks_f = _split_fp8_scale(k_scale, "k_scale")
        vs_t, vs_f = _split_fp8_scale(v_scale, "v_scale")
        v_scale_is_scalar = isinstance(v_scale, (int, float)) and not isinstance(v_scale, bool)
        eff_causal_fp8, eff_v_gran, eff_diag, eff_allow_leak = _validate_fp8_attn_config(
            head_dim,
            batched,
            causal,
            window,
            softcap,
            alibi,
            alibi_scale,
            sink_logit,
            score_mod,
            mask_mod,
            block_mask is not None,
            doc_id is not None,
            key_mask is not None,
            head_bias is not None,
            score_bias is not None,
            fast_softmax,
            precision,
            v_scale_granularity,
            bf16_diagonal_band,
            allow_causal_scale_leak,
            v_scale_is_scalar,
            vs_f,
            variant,
        )
        if not all_fp8:
            raise TypeError(
                f"sleek.torch.attention (fp8_e4m3) expects float8_e4m3fn or uint8 q/k/v tensors, "
                f"got q={q.dtype}, k={k.dtype}, v={v.dtype}"
            )
        _check_cuda_same_device(
            (
                ("q", q),
                ("k", k),
                ("v", v),
                ("q_scale", qs_t),
                ("k_scale", ks_t),
                ("v_scale", vs_t),
                ("v_bf16", v_bf16),
            ),
            "sleek.torch.attention",
            allow_meta=allow_meta,
        )
        qc = (q.view(fp8_dt) if q.dtype == torch.uint8 else q).contiguous()
        kc = (k.view(fp8_dt) if k.dtype == torch.uint8 else k).contiguous()
        vc = (v.view(fp8_dt) if v.dtype == torch.uint8 else v).contiguous()
        if eff_diag and eff_causal_fp8 and v_bf16 is None:
            raise ValueError("sleek.torch.attention (fp8_e4m3): bf16_diagonal_band=True requires v_bf16 tensor")
        if v_bf16 is not None:
            if v_bf16.dtype != torch.bfloat16:
                raise TypeError(
                    f"sleek.torch.attention (fp8_e4m3): v_bf16 must have dtype bfloat16, got {v_bf16.dtype}"
                )
            if not _shape_eq(tuple(v_bf16.shape), tuple(v.shape)):
                raise ValueError(
                    f"sleek.torch.attention (fp8_e4m3): v_bf16 shape {tuple(v_bf16.shape)} != v shape {tuple(v.shape)}"
                )
        w_loc = _fp8_where()
        block_kv = _fp8_v_block_kv(target)
        n_kv_blk = max(1, (TKV + block_kv - 1) // block_kv)
        _validate_fp8_scale_tensor(
            qs_t,
            name="q_scale",
            B=B,
            H=Hq,
            D=head_dim,
            n_kv_blk=n_kv_blk,
            granularity="per_head",
            causal=eff_causal_fp8,
            allow_causal_scale_leak=eff_allow_leak,
            where=w_loc,
        )
        _validate_fp8_scale_tensor(
            ks_t,
            name="k_scale",
            B=B,
            H=Hkv,
            D=head_dim,
            n_kv_blk=n_kv_blk,
            granularity="per_head",
            causal=eff_causal_fp8,
            allow_causal_scale_leak=eff_allow_leak,
            where=w_loc,
        )
        _validate_fp8_scale_tensor(
            vs_t,
            name="v_scale",
            B=B,
            H=Hkv,
            D=head_dim,
            n_kv_blk=n_kv_blk,
            granularity=eff_v_gran,
            causal=eff_causal_fp8,
            allow_causal_scale_leak=eff_allow_leak,
            where=w_loc,
        )
        v_bf16_c = v_bf16.contiguous() if v_bf16 is not None else None
        has_scale = scale is not None
        scale_val = float(scale) if has_scale else 0.0
        fp8_args = (
            qc,
            kc,
            vc,
            qs_t,
            ks_t,
            vs_t,
            v_bf16_c,
            float(qs_f),
            float(ks_f),
            float(vs_f),
            bool(eff_causal_fp8),
            scale_val,
            has_scale,
            int(q_offset),
            str(eff_v_gran),
            bool(eff_diag),
            bool(eff_allow_leak),
            str(target or ""),
        )
        if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
            with enable_batch_invariance(eff_bi):
                out_fp8, lse_fp8 = torch.ops.sleek.attention_fp8_fwd(*fp8_args)
        else:
            out_fp8, lse_fp8 = torch.ops.sleek.attention_fp8_fwd(*fp8_args)
        return (out_fp8, lse_fp8) if return_lse else out_fp8
    _check_cuda_same_device(
        (
            ("q", q),
            ("k", k),
            ("v", v),
            ("doc_id", doc_id),
            ("key_mask", key_mask),
            ("head_bias", head_bias),
            ("score_bias", score_bias),
        ),
        "sleek.torch.attention",
        allow_meta=allow_meta,
    )
    if block_mask is not None and not isinstance(block_mask, BlockMask):
        raise TypeError(f"sleek.torch.attention: block_mask must be a BlockMask, got {type(block_mask).__name__}")
    if variant is not None:
        variant = _check_variant_args(
            variant,
            D=head_dim,
            batched=batched,
            causal=causal,
            window=window,
            softcap=softcap,
            alibi=alibi,
            alibi_scale=alibi_scale,
            sink_logit=sink_logit,
            score_mod=score_mod,
            mask_mod=mask_mod,
            fast_softmax=fast_softmax,
            precision=(None if precision == "auto" else precision),
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
            allow_causal_scale_leak=allow_causal_scale_leak,
            caller="sleek.torch.attention",
        )
        eff_causal = bool(variant.causal)
    else:
        eff_causal = _resolve_causal(causal, mask_mod=mask_mod, block_mask=block_mask, caller="sleek.torch.attention")
    eff_mm = mask_mod
    if eff_mm is None and block_mask is not None:
        if isinstance(getattr(block_mask, "mask_mod", None), ScoreCond):
            eff_mm = block_mask.mask_mod
    has_mm = (eff_mm is not None) or (variant is not None and variant.mask_mod is not None)
    use_bm = (block_mask is not None) or has_mm or (doc_id is not None)
    use_doc = doc_id is not None
    use_km = key_mask is not None
    use_hb = head_bias is not None
    use_sb = score_bias is not None
    use_sbg = bool(use_sb and getattr(score_bias, "requires_grad", False))
    bm_dims = (int(B), int(Hq), int(T), int(TKV)) if (block_mask is None and has_mm and not use_doc) else None

    op_key, eff_window = _prepare_attn_op_key(
        head_dim,
        batched,
        eff_causal,
        window,
        softcap,
        alibi,
        alibi_scale,
        sink_logit,
        score_mod,
        eff_mm,
        use_bm,
        use_doc,
        use_km,
        use_hb,
        use_sb,
        use_sbg,
        fast_softmax,
        variant,
        target,
        block_mask,
        bm_dims,
        bool(pdl),
        bool(persistent),
        cta_group,
    )

    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_dim)))
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    did_c = doc_id.contiguous() if doc_id is not None else None
    km_c = (
        (key_mask.view(torch.uint8) if key_mask.dtype == torch.bool else key_mask).contiguous()
        if key_mask is not None
        else None
    )
    hb_c = head_bias.contiguous() if head_bias is not None else None
    sb_c = score_bias.to(dtype=torch.float32).contiguous() if score_bias is not None else None

    fwd_args = (
        qc,
        kc,
        vc,
        op_key,
        eff_scale,
        eff_window,
        int(q_offset),
        bool(nondet_dq),
        did_c,
        km_c,
        hb_c,
        sb_c,
    )
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            out_t, lse_t = torch.ops.sleek.attention_fwd(*fwd_args)
    else:
        out_t, lse_t = torch.ops.sleek.attention_fwd(*fwd_args)
    return (out_t, lse_t) if return_lse else out_t


__all__ = [
    "attention",
    "PagedKVCache",
    "BlockMask",
    "create_block_mask",
    "causal_block_mask",
    "sliding_window_block_mask",
    "prefix_lm_block_mask",
    "document_block_mask",
    "strided_block_mask",
]
