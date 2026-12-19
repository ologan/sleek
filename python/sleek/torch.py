# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional PyTorch integration for Sleek (``import sleek.torch``).

Core Sleek has zero PyTorch dependency; this module is loaded only when explicitly imported.
Provides:
  - ``sleek.torch.flex_attention(q, k, v, ...)``: 4-D ``(B, H, T, D)`` FlexAttention-ergonomic
    interface backed by Sleek's verified Blackwell forward & ``tcgen05`` backward kernels,
    registered via ``torch.library.custom_op`` + ``register_fake`` + ``register_autograd`` so
    both ``loss.backward()`` and ``torch.compile`` work out of the box with zero shape-guard
    recompiles.
  - ``sleek.torch.wrap_kernel(prog_or_compiled, ...)``: wrap any ``@sleek.dsl.kernel`` or
    ``CompiledKernel`` as a ``torch.library.custom_op`` callable directly on ``torch.Tensor``s.
  - ``create_block_mask`` / ``document_block_mask`` / ``prefix_lm_block_mask`` re-exports.
"""
from __future__ import annotations

import hashlib
import keyword
import math
import threading
from typing import Any

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "sleek.torch requires PyTorch (core sleek runs without PyTorch; install torch to use sleek.torch)"
    ) from exc

from ._compile import CompiledAttention, CompiledKernel, compile as _sleek_compile
from .dsl.attention import AttentionVariant
from .dsl.block_mask import (
    BlockMask,
    causal_block_mask,
    create_block_mask,
    document_block_mask,
    prefix_lm_block_mask,
    sliding_window_block_mask,
    strided_block_mask,
)

__all__ = [
    "flex_attention",
    "wrap_kernel",
    "BlockMask",
    "create_block_mask",
    "causal_block_mask",
    "sliding_window_block_mask",
    "prefix_lm_block_mask",
    "document_block_mask",
    "strided_block_mask",
]

_ATTN_CACHE: dict[str, CompiledAttention] = {}
_ATTN_REGISTRY: dict[str, tuple[CompiledAttention, Any]] = {}
_CACHE_LOCK = threading.Lock()
_CUSTOM_OPS_READY = False


def _variant_cache_key(variant: AttentionVariant, target: str | None) -> str:
    payload = (
        f"hd={variant.head_dim}|bk={variant.block_kv}|c={variant.causal}|w={variant.window}|"
        f"sc={variant.softcap}|al={variant.alibi}|as={variant.alibi_scale}|sk={variant.sink_logit}|"
        f"sm={variant.score_mod.to_canonical_json() if variant.score_mod is not None else ''}|"
        f"mm={variant.mask_mod.to_canonical_json() if variant.mask_mod is not None else ''}|"
        f"b={variant.batched}|bm={variant.block_mask}|dm={variant.doc_mask}|hb={variant.head_bias}|"
        f"fs={variant.fast_softmax}|t={target or ''}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _get_compiled_attention(variant: AttentionVariant, *, target: str | None = None) -> tuple[str, CompiledAttention]:
    key = _variant_cache_key(variant, target)
    got = _ATTN_CACHE.get(key)
    if got is not None:
        return key, got
    with _CACHE_LOCK:
        got = _ATTN_CACHE.get(key)
        if got is not None:
            return key, got
        ca = _sleek_compile(variant, target=target)
        assert isinstance(ca, CompiledAttention)
        _ATTN_CACHE[key] = ca
        return key, ca


def _ensure_flex_custom_ops() -> None:
    global _CUSTOM_OPS_READY
    if _CUSTOM_OPS_READY:
        return
    with _CACHE_LOCK:
        if _CUSTOM_OPS_READY:
            return

        @torch.library.custom_op("sleek::flex_attention_fwd", mutates_args=())
        def _flex_fwd(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            op_key: str,
            scale: float,
            window: int,
            q_offset: int,
            nondet_dq: bool,
            doc_id: torch.Tensor | None,
            head_bias: torch.Tensor | None,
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
                head_bias=head_bias,
                return_lse=True,
            )
            return out, lse

        @_flex_fwd.register_fake
        def _flex_fwd_fake(
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            op_key: str,
            scale: float,
            window: int,
            q_offset: int,
            nondet_dq: bool,
            doc_id: torch.Tensor | None,
            head_bias: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if q.dim() == 4:
                B, Hq, T, D = q.shape
                return q.new_empty((B, Hq, T, D)), q.new_empty((B, Hq, T), dtype=torch.float32)
            T, Hq, D = q.shape
            return q.new_empty((T, Hq, D)), q.new_empty((T, Hq), dtype=torch.float32)

        @torch.library.custom_op("sleek::flex_attention_bwd", mutates_args=())
        def _flex_bwd(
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
            head_bias: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ca, bm = _ATTN_REGISTRY[op_key]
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
                head_bias=head_bias,
                nondet_dq=nondet_dq,
            )
            return dq, dk, dv

        @_flex_bwd.register_fake
        def _flex_bwd_fake(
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
            head_bias: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

        def _setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
            q, k, v, op_key, scale, _window, _q_offset, nondet_dq, doc_id, head_bias = inputs
            o, lse = output
            ctx.save_for_backward(q, k, v, o, lse, doc_id, head_bias)
            ctx.op_key = op_key
            ctx.scale = scale
            ctx.nondet_dq = nondet_dq

        def _backward(ctx: Any, grad_o: torch.Tensor, grad_lse: torch.Tensor | None):
            q, k, v, o, lse, doc_id, head_bias = ctx.saved_tensors
            dq, dk, dv = torch.ops.sleek.flex_attention_bwd(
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
                head_bias,
            )
            return dq, dk, dv, None, None, None, None, None, None, None

        _flex_fwd.register_autograd(_backward, setup_context=_setup_context)
        _CUSTOM_OPS_READY = True


_assume_const = getattr(getattr(torch, "compiler", None), "assume_constant_result", lambda fn: fn)


@_assume_const
def _prepare_flex_op_key(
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
    use_hb: bool,
    fast_softmax: bool,
    variant: AttentionVariant | None,
    target: str | None,
    block_mask: Any,
) -> tuple[str, int]:
    _ensure_flex_custom_ops()
    if variant is None:
        variant = AttentionVariant(
            head_dim=head_dim,
            causal=causal,
            window=window,
            softcap=softcap,
            alibi=alibi,
            alibi_scale=alibi_scale,
            sink_logit=sink_logit,
            score_mod=score_mod,
            mask_mod=mask_mod,
            batched=batched,
            block_mask=use_bm,
            doc_mask=use_doc,
            head_bias=use_hb,
            fast_softmax=fast_softmax,
        )
    vkey, ca = _get_compiled_attention(variant, target=target)
    bm_tag = str(id(block_mask)) if block_mask is not None else "none"
    op_key = f"{vkey}:{bm_tag}"
    _ATTN_REGISTRY[op_key] = (ca, block_mask)
    return op_key, int(variant.window)


def flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    score_mod: Any = None,
    mask_mod: Any = None,
    block_mask: BlockMask | None = None,
    doc_id: torch.Tensor | None = None,
    head_bias: torch.Tensor | None = None,
    causal: bool = True,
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
    variant: AttentionVariant | None = None,
    target: str | None = None,
):
    """FlexAttention-compatible Blackwell attention on 4-D ``(B, H, T, D)`` (or 3-D ``(T, H, D)``) PyTorch tensors.

    Supports ``torch.autograd`` (``loss.backward()``) and ``torch.compile(fullgraph=True)`` with zero graph breaks.
    """
    if q.dim() not in (3, 4):
        raise ValueError(f"sleek.torch.flex_attention expects 3-D or 4-D q/k/v, got q={tuple(q.shape)}")
    batched = (q.dim() == 4)
    head_dim = int(q.shape[-1])
    use_bm = (block_mask is not None) or (mask_mod is not None) or (doc_id is not None)
    use_doc = doc_id is not None
    use_hb = head_bias is not None

    op_key, eff_window = _prepare_flex_op_key(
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
        use_bm,
        use_doc,
        use_hb,
        fast_softmax,
        variant,
        target,
        block_mask,
    )

    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(head_dim)))
    qc = q.contiguous()
    kc = k.contiguous()
    vc = v.contiguous()
    did_c = doc_id.contiguous() if doc_id is not None else None
    hb_c = head_bias.contiguous() if head_bias is not None else None

    out, lse = torch.ops.sleek.flex_attention_fwd(
        qc,
        kc,
        vc,
        op_key,
        eff_scale,
        eff_window,
        int(q_offset),
        bool(nondet_dq),
        did_c,
        hb_c,
    )
    return (out, lse) if return_lse else out


def wrap_kernel(
    prog_or_compiled: Any,
    *,
    target: str | None = None,
    op_name: str | None = None,
    allow_spill: bool = False,
):
    """Wrap any Sleek ``@kernel`` ``Program``, catalog name, or ``CompiledKernel`` for ``torch.compile``."""
    ck = prog_or_compiled if isinstance(prog_or_compiled, CompiledKernel) else _sleek_compile(
        prog_or_compiled, target=target, allow_spill=allow_spill
    )
    if not isinstance(ck, CompiledKernel):
        raise TypeError(f"wrap_kernel expects a Program, catalog name, or CompiledKernel, got {type(ck).__name__}")

    man = ck.manifest
    arg_defs = list(man["arguments"])
    out_names = [a["name"] for a in arg_defs if a.get("role") not in ("input", "scalar_in")]
    arg_names = [a["name"] for a in arg_defs]
    safe_name = (op_name or f"sleek::{ck.name}_{ck.artifact.cache_key[:10]}").replace("-", "_")
    if "::" not in safe_name:
        safe_name = f"sleek::{safe_name}"

    # Build a typed custom_op taking all manifest arguments in order and mutating outputs in-place.
    ns, name_only = safe_name.split("::", 1)
    if not (ns.isidentifier() and name_only.isidentifier()):
        raise ValueError(f"wrap_kernel: invalid custom_op name {safe_name!r} (expected '<ident>::<ident>')")
    for n in arg_names:
        if not n.isidentifier() or keyword.iskeyword(n):
            raise ValueError(f"wrap_kernel: unsafe or non-identifier argument name {n!r}")
    existing = getattr(getattr(torch.ops, ns, None), name_only, None)
    if existing is None:
        params_sig = ", ".join(
            f"{a['name']}: {'int' if a['dtype'] in ('int32', 'uint32', 'int64') else 'float'}"
            if a["kind"] == "number"
            else f"{a['name']}: torch.Tensor"
            for a in arg_defs
        )
        ns_exec: dict[str, Any] = {"torch": torch, "_ck": ck, "_names": arg_names}
        body = (
            f"def _impl({params_sig}) -> None:\n"
            f"    _ck(**{{{', '.join(f'{n!r}: {n}' for n in arg_names)}}})\n"
            f"def _fake({params_sig}) -> None:\n"
            f"    return None\n"
        )
        exec(body, ns_exec)  # noqa: S102 — outside _core/, pure torch.library signature synthesis
        op = torch.library.custom_op(safe_name, ns_exec["_impl"], mutates_args=tuple(out_names))
        op.register_fake(ns_exec["_fake"])
    else:
        op = existing

    def _caller(**kwargs: Any) -> None:
        ordered = [kwargs[n] for n in arg_names]
        op(*ordered)

    _caller.compiled = ck  # type: ignore[attr-defined]
    _caller.op_name = safe_name  # type: ignore[attr-defined]
    return _caller
