# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch Blackwell attention custom_op bridge and Paged-KV decode integration."""
from __future__ import annotations

import math
from typing import Any

from .._attention import (
    _block_mask_fingerprint,
    _check_variant_args,
    _get_or_build_block_mask,
    _get_or_compile,
    _resolve_causal,
    _validate_qkv_layout,
)
from ..dsl._core.score_mod import ScoreCond, trace_mask_mod, trace_score_mod, uses_vars
from ..dsl.attention import AttentionVariant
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
from ._common import _CACHE_LOCK, _assume_const, _BoundedRegistry, torch

_ATTN_REGISTRY = _BoundedRegistry(maxsize=256)
_CUSTOM_OPS_READY = False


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
            out_fake = torch.empty_like(q)
            if return_lse:
                lse_shape = (q.shape[0], q.shape[1], q.shape[2]) if q.dim() == 4 else (q.shape[0], q.shape[1])
                lse_fake = q.new_empty(lse_shape, dtype=torch.float32)
            else:
                lse_fake = q.new_empty((0,), dtype=torch.float32)
            return out_fake, lse_fake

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
) -> tuple[str, int]:
    _ensure_attn_custom_ops()
    if variant is None:
        traced_sm = trace_score_mod(score_mod) if score_mod is not None else None
        traced_mm = trace_mask_mod(mask_mod) if mask_mod is not None else None
        eff_hb = bool(use_hb or ("head_bias" in uses_vars(traced_sm)))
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
        )
    else:
        if use_sb and not variant.score_bias:
            raise ValueError("sleek.torch.attention: score_bias tensor provided but variant.score_bias=False")
        if use_sbg and not variant.score_bias_grad:
            raise ValueError(
                "sleek.torch.attention: score_bias.requires_grad=True requires variant.score_bias_grad=True"
            )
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
    op_key = f"{vkey}:{bm_tag}"
    _ATTN_REGISTRY.set(op_key, (ca, eff_bm))
    return op_key, int(variant.window)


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
    return_lse: bool = False,
    out: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
    variant: AttentionVariant | None = None,
    target: str | None = None,
):
    """Unified Blackwell attention on 4-D ``(B, H, T, D)`` or 3-D ``(T, H, D)`` PyTorch CUDA tensors.

    Supports ``torch.autograd`` (``loss.backward()``, including fused FP32 ``dBias`` when
    ``score_bias.requires_grad=True``), ``torch.compile(fullgraph=True)``, and Paged-KV decode when
    ``page_table`` and ``kv_lens`` are supplied (delegating to ``sleek.paged_kv.paged_kv_decode``).
    """
    if page_table is not None or kv_lens is not None:
        if page_table is None or kv_lens is None:
            raise ValueError(
                "sleek.torch.attention: paged-KV decode requires BOTH page_table=(B, max_blocks) and kv_lens=(B,)"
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
            )
            if val is not None
        ]
        if alibi:
            unsupported.append("alibi=True")
        if window:
            unsupported.append("window")
        if sink_logit is not None:
            unsupported.append("sink_logit")
        if unsupported:
            raise ValueError(
                f"sleek.torch.attention: paged-KV decode does not support {', '.join(unsupported)}; "
                "supported modifiers are causal, softcap, scale, out, lse, return_lse"
            )
        eff_causal_pg = True if causal is None else bool(causal)
        if out is not None or lse is not None:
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
            )
        _ensure_attn_custom_ops()
        d_pg = int(q.shape[-1])
        eff_scale_pg = float(scale) if scale is not None else (1.0 / math.sqrt(float(d_pg)))
        o_pg, lse_pg = torch.ops.sleek.paged_kv_decode(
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
        return (o_pg, lse_pg) if return_lse else o_pg

    if out is not None or lse is not None:
        raise ValueError("sleek.torch.attention: explicit out=/lse= buffers are supported only for paged-KV decode")

    batched, B, Hq, _Hkv, T, TKV, head_dim = _validate_qkv_layout(q, k, v, caller="sleek.torch.attention")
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

    out_t, lse_t = torch.ops.sleek.attention_fwd(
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
