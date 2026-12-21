# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Optional PyTorch integration for Sleek (``import sleek.torch``).

Core Sleek has zero PyTorch dependency; this module is loaded only when explicitly imported.
Provides:
  - ``sleek.torch.attention(q, k, v, ...)``: unified 4-D ``(B, H, T, D)`` / 3-D ``(T, H, D)``
    Blackwell attention (workstation ``sm_120a``/``sm_121a`` AND datacenter ``sm_100f``/``sm_103f``
    forward & deterministic backward, FlexAttention-style ``BlockMask`` / ``score_mod`` /
    ``mask_mod``, ``doc_id``, ``key_mask``, ``head_bias``, zero-copy ``score_bias`` + fused
    FP32 ``dBias``), registered via ``torch.library.custom_op`` + ``register_fake`` +
    ``register_autograd`` for ``loss.backward()`` and ``torch.compile(fullgraph=True)``.
  - Fused Blackwell drop-in ops (``rms_norm``, ``add_rms_norm``, ``swiglu``,
    ``cross_entropy_from_logits``): cached-stat forward + backward, zero graph breaks.
  - ``sleek.torch.wrap_kernel(prog_or_compiled, ..., outputs=..., backward=...)``: wrap any
    ``@sleek.dsl.kernel`` or ``CompiledKernel`` (and optional backward ``@kernel`` / callable) as
    a differentiable ``torch.library.custom_op`` in one line.
  - ``create_block_mask`` / ``document_block_mask`` / ``prefix_lm_block_mask`` re-exports.
"""
from __future__ import annotations

import keyword
import math
import threading
from typing import Any, Callable, Sequence

try:
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "sleek.torch requires PyTorch (core sleek runs without PyTorch; install torch to use sleek.torch)"
    ) from exc

from ._attention import (
    _block_mask_fingerprint,
    _check_variant_args,
    _get_or_build_block_mask,
    _get_or_compile,
    _resolve_causal,
    _validate_qkv_layout,
)
from ._compile import CompiledAttention, CompiledKernel, compile as _sleek_compile
from .dsl._core.score_mod import ScoreCond, trace_mask_mod, trace_score_mod, uses_vars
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
    "attention",
    "rms_norm",
    "add_rms_norm",
    "swiglu",
    "cross_entropy_from_logits",
    "wrap_kernel",
    "BlockMask",
    "create_block_mask",
    "causal_block_mask",
    "sliding_window_block_mask",
    "prefix_lm_block_mask",
    "document_block_mask",
    "strided_block_mask",
]

_ATTN_REGISTRY: dict[str, tuple[CompiledAttention, Any]] = {}
_KERNEL_CACHES: dict[str, Any] = {}
_CACHE_LOCK = threading.Lock()
_CUSTOM_OPS_READY = False
_FUSED_OPS_READY = False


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
        _CUSTOM_OPS_READY = True


_assume_const = getattr(getattr(torch, "compiler", None), "assume_constant_result", lambda fn: fn)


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
    with _CACHE_LOCK:
        _ATTN_REGISTRY[op_key] = (ca, eff_bm)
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
    variant: AttentionVariant | None = None,
    target: str | None = None,
):
    """Unified Blackwell attention on 4-D ``(B, H, T, D)`` or 3-D ``(T, H, D)`` PyTorch CUDA tensors.

    Supports ``torch.autograd`` (``loss.backward()``, including fused FP32 ``dBias`` when
    ``score_bias.requires_grad=True``) and ``torch.compile(fullgraph=True)`` with zero graph breaks.
    """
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
    bm_dims = (
        (int(B), int(Hq), int(T), int(TKV))
        if (block_mask is None and has_mm and not use_doc)
        else None
    )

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

    out, lse = torch.ops.sleek.attention_fwd(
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
    return (out, lse) if return_lse else out


_TORCH_TO_SLEEK_DT = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.uint8: "uint8",
}
_SLEEK_TO_TORCH_DT = {v: k for k, v in _TORCH_TO_SLEEK_DT.items()}


def _torch_dt_name(dt: torch.dtype) -> str:
    name = _TORCH_TO_SLEEK_DT.get(dt)
    if name is None:
        raise TypeError(f"sleek.torch: unsupported dtype {dt}")
    return name


def _get_kcache(target: str | None):
    from ._compile import _resolve_default_target
    from .autograd._gpu_kernels import _KernelCache

    eff = _resolve_default_target(target)
    with _CACHE_LOCK:
        kc = _KERNEL_CACHES.get(eff)
        if kc is None:
            kc = _KernelCache(target=eff, allow_spill=False)
            _KERNEL_CACHES[eff] = kc
        return kc


@_assume_const
def _ensure_fused_custom_ops() -> None:
    global _FUSED_OPS_READY
    if _FUSED_OPS_READY:
        return
    with _CACHE_LOCK:
        if _FUSED_OPS_READY:
            return

        from .autograd._gpu_kernels import (
            _make_add_rmsnorm_bwd_fused,
            _make_add_rmsnorm_fwd,
            _make_colsum_2d,
            _make_rmsnorm_dx,
            _make_rmsnorm_fwd,
            _make_swiglu_bwd,
            _make_swiglu_fwd,
            _make_xent_bwd,
            _make_xent_fwd,
        )

        # ---- 1. RMSNorm (cached FP32 rstd for backward) ----
        @torch.library.custom_op("sleek::rms_norm_fwd", mutates_args=())
        def _rms_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            m, d = int(x.shape[0]), int(x.shape[1])
            dt_x, dt_w = _torch_dt_name(x.dtype), _torch_dt_name(weight.dtype)
            kc = _get_kcache(target or None)
            fk = _make_rmsnorm_fwd(kc, dt_x, dt_w, dt_x, m, d, float(eps), save_rstd=True)
            y = torch.empty_like(x)
            rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
            fk(x=x, w=weight, y=y, rstd=rstd)
            return y, rstd

        @_rms_fwd.register_fake
        def _rms_fwd_fake(x: torch.Tensor, weight: torch.Tensor, eps: float, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), x.new_empty((x.shape[0],), dtype=torch.float32)

        @torch.library.custom_op("sleek::rms_norm_bwd", mutates_args=())
        def _rms_bwd(
            x: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor,
            eps: float,
            need_dx: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, d = int(x.shape[0]), int(x.shape[1])
            dt_x, dt_w, dt_dy = _torch_dt_name(x.dtype), _torch_dt_name(weight.dtype), _torch_dt_name(dy.dtype)
            kc = _get_kcache(target or None)
            bk_row = _make_rmsnorm_dx(
                kc, dt_x, dt_w, dt_dy, dt_x if need_dx else None, m, d, float(eps),
                need_dg_row=need_dw, use_saved_rstd=True,
            )
            dx = torch.empty_like(x) if need_dx else torch.empty((0,), dtype=x.dtype, device=x.device)
            if need_dw:
                dg_row = torch.empty((m, d), dtype=torch.float32, device=x.device)
                s_part = torch.empty(((m + 3) // 4, d), dtype=torch.float32, device=x.device)
                dw_f32 = torch.empty((d,), dtype=torch.float32, device=x.device)
                bk_col = _make_colsum_2d(kc, "float32", "float32", m, d)
                if need_dx:
                    bk_row(x=x, w=weight, dy=dy, rstd=rstd, dx=dx, dg_row=dg_row)
                else:
                    bk_row(x=x, dy=dy, rstd=rstd, dg_row=dg_row)
                bk_col(x=dg_row, s=dw_f32, s_part=s_part)
                dw = dw_f32 if weight.dtype == torch.float32 else dw_f32.to(weight.dtype)
            else:
                if need_dx:
                    bk_row(x=x, w=weight, dy=dy, rstd=rstd, dx=dx)
                dw = torch.empty((0,), dtype=weight.dtype, device=x.device)
            return dx, dw

        @_rms_bwd.register_fake
        def _rms_bwd_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor,
            eps: float,
            need_dx: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            dx = torch.empty_like(x) if need_dx else x.new_empty((0,))
            dw = torch.empty_like(weight) if need_dw else weight.new_empty((0,))
            return dx, dw

        def _rms_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
            x, weight, eps, target = inputs
            _y, rstd = output
            ctx.save_for_backward(x, weight, rstd)
            ctx.eps = float(eps)
            ctx.target = str(target)

        def _rms_backward(ctx: Any, grad_y: torch.Tensor, _grad_rstd: torch.Tensor | None):
            x, weight, rstd = ctx.saved_tensors
            need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
            dx, dw = torch.ops.sleek.rms_norm_bwd(
                x, weight, rstd, grad_y.contiguous(), ctx.eps, need_dx, need_dw, ctx.target
            )
            return (dx if need_dx else None), (dw if need_dw else None), None, None

        _rms_fwd.register_autograd(_rms_backward, setup_context=_rms_setup)

        # ---- 2. Fused Add + RMSNorm (cached rstd + fused residual backward) ----
        @torch.library.custom_op("sleek::add_rms_norm_fwd", mutates_args=())
        def _add_rms_fwd(
            x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, target: str
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m, d = int(x.shape[0]), int(x.shape[1])
            dt_x = _torch_dt_name(x.dtype)
            dt_r = _torch_dt_name(residual.dtype)
            dt_w = _torch_dt_name(weight.dtype)
            kc = _get_kcache(target or None)
            fk = _make_add_rmsnorm_fwd(kc, dt_x, dt_r, dt_w, dt_x, m, d, float(eps), save_rstd=True)
            y = torch.empty_like(x)
            h = torch.empty_like(x)
            rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
            fk(x=x, res=residual, w=weight, y=y, h=h, rstd=rstd)
            return y, h, rstd

        @_add_rms_fwd.register_fake
        def _add_rms_fwd_fake(
            x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, target: str
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), torch.empty_like(x), x.new_empty((x.shape[0],), dtype=torch.float32)

        @torch.library.custom_op("sleek::add_rms_norm_bwd", mutates_args=())
        def _add_rms_bwd(
            h: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor | None,
            dh_in: torch.Tensor | None,
            eps: float,
            need_dx: bool,
            need_dres: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m, d = int(h.shape[0]), int(h.shape[1])
            dt_h, dt_w = _torch_dt_name(h.dtype), _torch_dt_name(weight.dtype)
            kc = _get_kcache(target or None)
            need_any_dx = need_dx or need_dres
            dx = torch.empty_like(h) if need_any_dx else torch.empty((0,), dtype=h.dtype, device=h.device)
            dw = torch.empty((0,), dtype=weight.dtype, device=h.device)
            if dy is None:
                if need_any_dx and dh_in is not None:
                    dx.copy_(dh_in)
                elif need_any_dx:
                    dx.zero_()
                if need_dw:
                    dw = torch.zeros_like(weight)
            elif dh_in is not None and need_any_dx:
                dt_dy, dt_dhi = _torch_dt_name(dy.dtype), _torch_dt_name(dh_in.dtype)
                bk = _make_add_rmsnorm_bwd_fused(
                    kc, dt_h, dt_w, dt_dy, dt_dhi, dt_h, m, d, float(eps),
                    need_dg_row=need_dw, use_saved_rstd=True,
                )
                if need_dw:
                    dg_row = torch.empty((m, d), dtype=torch.float32, device=h.device)
                    s_part = torch.empty(((m + 3) // 4, d), dtype=torch.float32, device=h.device)
                    dw_f32 = torch.empty((d,), dtype=torch.float32, device=h.device)
                    bk(h=h, w=weight, dy=dy, dh_in=dh_in, rstd=rstd, dx=dx, dg_row=dg_row)
                    _make_colsum_2d(kc, "float32", "float32", m, d)(x=dg_row, s=dw_f32, s_part=s_part)
                    dw = dw_f32 if weight.dtype == torch.float32 else dw_f32.to(weight.dtype)
                else:
                    bk(h=h, w=weight, dy=dy, dh_in=dh_in, rstd=rstd, dx=dx)
            else:
                dt_dy = _torch_dt_name(dy.dtype)
                bk_row = _make_rmsnorm_dx(
                    kc, dt_h, dt_w, dt_dy, dt_h if need_any_dx else None, m, d, float(eps),
                    need_dg_row=need_dw, use_saved_rstd=True,
                )
                if need_dw:
                    dg_row = torch.empty((m, d), dtype=torch.float32, device=h.device)
                    s_part = torch.empty(((m + 3) // 4, d), dtype=torch.float32, device=h.device)
                    dw_f32 = torch.empty((d,), dtype=torch.float32, device=h.device)
                    if need_any_dx:
                        bk_row(x=h, w=weight, dy=dy, rstd=rstd, dx=dx, dg_row=dg_row)
                    else:
                        bk_row(x=h, dy=dy, rstd=rstd, dg_row=dg_row)
                    _make_colsum_2d(kc, "float32", "float32", m, d)(x=dg_row, s=dw_f32, s_part=s_part)
                    dw = dw_f32 if weight.dtype == torch.float32 else dw_f32.to(weight.dtype)
                elif need_any_dx:
                    bk_row(x=h, w=weight, dy=dy, rstd=rstd, dx=dx)
            dres = dx.clone() if (need_dres and need_dx) else (dx if need_dres else torch.empty((0,), dtype=h.dtype, device=h.device))
            out_dx = dx if need_dx else torch.empty((0,), dtype=h.dtype, device=h.device)
            return out_dx, dres, dw

        @_add_rms_bwd.register_fake
        def _add_rms_bwd_fake(
            h: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor | None,
            dh_in: torch.Tensor | None,
            eps: float,
            need_dx: bool,
            need_dres: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            dx = torch.empty_like(h) if need_dx else h.new_empty((0,))
            dr = torch.empty_like(h) if need_dres else h.new_empty((0,))
            dw = torch.empty_like(weight) if need_dw else weight.new_empty((0,))
            return dx, dr, dw

        def _add_rms_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
            _x, _res, weight, eps, target = inputs
            _y, h, rstd = output
            ctx.save_for_backward(h, weight, rstd)
            ctx.eps = float(eps)
            ctx.target = str(target)

        def _add_rms_backward(ctx: Any, grad_y: torch.Tensor | None, grad_h: torch.Tensor | None, _grad_rstd: torch.Tensor | None):
            h, weight, rstd = ctx.saved_tensors
            need_dx, need_dr, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
            gy = grad_y.contiguous() if grad_y is not None else None
            gh = grad_h.contiguous() if grad_h is not None else None
            dx, dr, dw = torch.ops.sleek.add_rms_norm_bwd(
                h, weight, rstd, gy, gh, ctx.eps, need_dx, need_dr, need_dw, ctx.target
            )
            return (dx if need_dx else None), (dr if need_dr else None), (dw if need_dw else None), None, None

        _add_rms_fwd.register_autograd(_add_rms_backward, setup_context=_add_rms_setup)

        # ---- 3. Fused SwiGLU (silu(gate) * up) ----
        @torch.library.custom_op("sleek::swiglu_fwd", mutates_args=())
        def _swiglu_fwd(gate: torch.Tensor, up: torch.Tensor, target: str) -> torch.Tensor:
            m, n = int(gate.shape[0]), int(gate.shape[1])
            dt_g, dt_u = _torch_dt_name(gate.dtype), _torch_dt_name(up.dtype)
            kc = _get_kcache(target or None)
            fk = _make_swiglu_fwd(kc, dt_g, dt_u, dt_g, m, n)
            y = torch.empty_like(gate)
            fk(gate=gate, up=up, y=y)
            return y

        @_swiglu_fwd.register_fake
        def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor, target: str) -> torch.Tensor:
            return torch.empty_like(gate)

        @torch.library.custom_op("sleek::swiglu_bwd", mutates_args=())
        def _swiglu_bwd(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = int(gate.shape[0]), int(gate.shape[1])
            dt_g, dt_u, dt_dy = _torch_dt_name(gate.dtype), _torch_dt_name(up.dtype), _torch_dt_name(dy.dtype)
            kc = _get_kcache(target or None)
            bk = _make_swiglu_bwd(kc, dt_g, dt_u, dt_dy, dt_g, dt_u, m, n)
            dg = torch.empty_like(gate)
            du = torch.empty_like(up)
            bk(gate=gate, up=up, dy=dy, dg=dg, du=du)
            return dg, du

        @_swiglu_bwd.register_fake
        def _swiglu_bwd_fake(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(gate), torch.empty_like(up)

        def _swiglu_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            del output
            gate, up, target = inputs
            ctx.save_for_backward(gate, up)
            ctx.target = str(target)

        def _swiglu_backward(ctx: Any, grad_y: torch.Tensor):
            gate, up = ctx.saved_tensors
            dg, du = torch.ops.sleek.swiglu_bwd(gate, up, grad_y.contiguous(), ctx.target)
            return (dg if ctx.needs_input_grad[0] else None), (du if ctx.needs_input_grad[1] else None), None

        _swiglu_fwd.register_autograd(_swiglu_backward, setup_context=_swiglu_setup)

        # ---- 4. Fused Cross-Entropy From Logits (saved-LSE single-pass backward) ----
        @torch.library.custom_op("sleek::xent_fwd", mutates_args=())
        def _xent_fwd(logits: torch.Tensor, targets: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            m, v = int(logits.shape[0]), int(logits.shape[1])
            dt_l, dt_t = _torch_dt_name(logits.dtype), _torch_dt_name(targets.dtype)
            kc = _get_kcache(target or None)
            fk = _make_xent_fwd(kc, dt_l, dt_t, m, v, save_lse=True)
            row_loss = torch.empty((m,), dtype=torch.float32, device=logits.device)
            lse = torch.empty((m,), dtype=torch.float32, device=logits.device)
            fk(logits=logits, targets=targets, row_loss=row_loss, lse=lse)
            return row_loss.mean(), lse

        @_xent_fwd.register_fake
        def _xent_fwd_fake(logits: torch.Tensor, targets: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            return logits.new_empty((), dtype=torch.float32), logits.new_empty((logits.shape[0],), dtype=torch.float32)

        @torch.library.custom_op("sleek::xent_bwd", mutates_args=())
        def _xent_bwd(
            logits: torch.Tensor, targets: torch.Tensor, lse: torch.Tensor, d_loss: torch.Tensor, target: str
        ) -> torch.Tensor:
            m, v = int(logits.shape[0]), int(logits.shape[1])
            dt_l, dt_t = _torch_dt_name(logits.dtype), _torch_dt_name(targets.dtype)
            kc = _get_kcache(target or None)
            bk = _make_xent_bwd(kc, dt_l, dt_t, dt_l, m, v, use_saved_lse=True)
            dx = torch.empty_like(logits)
            dl1 = d_loss.reshape(1).to(torch.float32).contiguous()
            bk(logits=logits, targets=targets, lse=lse, d_loss=dl1, inv_m=1.0 / float(m), dx=dx)
            return dx

        @_xent_bwd.register_fake
        def _xent_bwd_fake(
            logits: torch.Tensor, targets: torch.Tensor, lse: torch.Tensor, d_loss: torch.Tensor, target: str
        ) -> torch.Tensor:
            return torch.empty_like(logits)

        def _xent_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
            logits, targets, target = inputs
            _loss, lse = output
            ctx.save_for_backward(logits, targets, lse)
            ctx.target = str(target)

        def _xent_backward(ctx: Any, grad_loss: torch.Tensor, _grad_lse: torch.Tensor | None):
            logits, targets, lse = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None
            dx = torch.ops.sleek.xent_bwd(logits, targets, lse, grad_loss, ctx.target)
            return dx, None, None

        _xent_fwd.register_autograd(_xent_backward, setup_context=_xent_setup)
        _FUSED_OPS_READY = True


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    target: str | None = None,
) -> torch.Tensor:
    """Fused Blackwell RMSNorm on ``[..., D]`` CUDA tensors with cached FP32 ``rstd`` backward & ``torch.compile`` support."""
    if len(x.shape) < 2 or len(weight.shape) != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(f"sleek.torch.rms_norm expects x:[..., D] and weight:[D], got {tuple(x.shape)} and {tuple(weight.shape)}")
    _ensure_fused_custom_ops()
    orig_shape = x.shape
    x2 = x.contiguous().reshape((-1, x.shape[-1]))
    y2, _ = torch.ops.sleek.rms_norm_fwd(x2, weight.contiguous(), float(eps), str(target or ""))
    return y2.reshape(orig_shape)


def add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Blackwell residual-add + RMSNorm returning ``(y, h)`` with cached ``rstd`` and fused residual backward."""
    if x.shape != residual.shape or len(x.shape) < 2 or len(weight.shape) != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"sleek.torch.add_rms_norm expects matching x/residual:[..., D] and weight:[D], "
            f"got {tuple(x.shape)}, {tuple(residual.shape)}, {tuple(weight.shape)}"
        )
    if x.dtype != residual.dtype:
        raise TypeError(f"sleek.torch.add_rms_norm requires matching dtypes for x ({x.dtype}) and residual ({residual.dtype})")
    _ensure_fused_custom_ops()
    orig_shape = x.shape
    x2 = x.contiguous().reshape((-1, x.shape[-1]))
    r2 = residual.contiguous().reshape((-1, residual.shape[-1]))
    y2, h2, _ = torch.ops.sleek.add_rms_norm_fwd(x2, r2, weight.contiguous(), float(eps), str(target or ""))
    return y2.reshape(orig_shape), h2.reshape(orig_shape)


def swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    target: str | None = None,
) -> torch.Tensor:
    """Fused Blackwell SwiGLU ``silu(gate) * up`` with single-kernel ``(dgate, dup)`` backward & ``torch.compile`` support."""
    if gate.shape != up.shape or len(gate.shape) < 1:
        raise ValueError(f"sleek.torch.swiglu expects matching non-scalar shapes, got {tuple(gate.shape)} and {tuple(up.shape)}")
    if gate.dtype != up.dtype:
        raise TypeError(f"sleek.torch.swiglu requires matching dtypes for gate ({gate.dtype}) and up ({up.dtype})")
    _ensure_fused_custom_ops()
    orig_shape = gate.shape
    d = gate.shape[-1]
    g2 = gate.contiguous().reshape((-1, d))
    u2 = up.contiguous().reshape((-1, d))
    y2 = torch.ops.sleek.swiglu_fwd(g2, u2, str(target or ""))
    return y2.reshape(orig_shape)


def cross_entropy_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    target: str | None = None,
) -> torch.Tensor:
    """Fused Blackwell mean cross-entropy from raw unnormalized logits ``[M, V]`` & ``targets:[M]`` (saved-LSE backward).

    Refuses tensors produced directly by ``softmax`` / ``log_softmax`` / ``sigmoid`` to prevent the
    silent double-softmax convergence bug.
    """
    if len(logits.shape) != 2 or len(targets.shape) != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"sleek.torch.cross_entropy_from_logits expects logits:[M, V] and targets:[M], "
            f"got {tuple(logits.shape)} and {tuple(targets.shape)}"
        )
    if not torch.compiler.is_compiling():
        gfn = getattr(logits, "grad_fn", None)
        if gfn is not None:
            gname = type(gfn).__name__.lower()
            if "softmax" in gname or "sigmoid" in gname:
                raise ValueError(
                    f"sleek.torch.cross_entropy_from_logits expects raw unnormalized logits, not probabilities "
                    f"from {type(gfn).__name__}; pass raw logits directly"
                )
    _ensure_fused_custom_ops()
    loss, _ = torch.ops.sleek.xent_fwd(logits.contiguous(), targets.contiguous(), str(target or ""))
    return loss


def _match_bwd_name(arg_name: str, candidates: Sequence[str], *, single_aliases: tuple[str, ...]) -> str | None:
    for c in candidates:
        if arg_name in (f"d_{c}", f"d{c}", f"grad_{c}"):
            return c
    if len(candidates) == 1 and arg_name in single_aliases:
        return candidates[0]
    return None


def wrap_kernel(
    prog_or_compiled: Any,
    *,
    target: str | None = None,
    op_name: str | None = None,
    allow_spill: bool = False,
    outputs: Sequence[str] | None = None,
    output_shapes: Callable[[dict[str, torch.Tensor]], dict[str, tuple[int, ...]]] | None = None,
    backward: Any = None,
):
    """Wrap any Sleek ``@kernel`` ``Program``, catalog name, or ``CompiledKernel`` for ``torch.compile``.

    Two modes:
      1. **In-place mutating mode (default, ``outputs=None``):** registers a void
         ``torch.library.custom_op`` mutating manifest outputs in-place: ``fn(a=a, b=b, c=c)``.
      2. **Returning & differentiable mode (``outputs=("y", ...)``):** allocates & returns the
         named output tensor(s) (with optional ``output_shapes(in_tensors) -> {out: shape}``), and
         when ``backward`` is provided (either a Sleek ``@kernel`` / ``CompiledKernel`` OR a Python
         callable ``(saved_tensors, grad_outputs) -> {in_name: grad}``), automatically registers
         ``torch.library.custom_op`` + ``register_fake`` + ``register_autograd`` for full
         ``loss.backward()`` and ``torch.compile(fullgraph=True)`` support.
    """
    ck = prog_or_compiled if isinstance(prog_or_compiled, CompiledKernel) else _sleek_compile(
        prog_or_compiled, target=target, allow_spill=allow_spill
    )
    if not isinstance(ck, CompiledKernel):
        raise TypeError(f"wrap_kernel expects a Program, catalog name, or CompiledKernel, got {type(ck).__name__}")

    man = ck.manifest
    arg_defs = list(man["arguments"])
    out_defs = [a for a in arg_defs if a.get("role") not in ("input", "scalar_in")]
    out_names = [a["name"] for a in out_defs]
    arg_names = [a["name"] for a in arg_defs]
    safe_name = (op_name or f"sleek::{ck.name}_{ck.artifact.cache_key[:10]}").replace("-", "_")
    if "::" not in safe_name:
        safe_name = f"sleek::{safe_name}"

    ns, name_only = safe_name.split("::", 1)
    if not (ns.isidentifier() and name_only.isidentifier()):
        raise ValueError(f"wrap_kernel: invalid custom_op name {safe_name!r} (expected '<ident>::<ident>')")
    for n in arg_names:
        if not n.isidentifier() or keyword.iskeyword(n):
            raise ValueError(f"wrap_kernel: unsafe or non-identifier argument name {n!r}")

    # Mode 1: In-place void wrapper (original signature, 100% backward compatible)
    if outputs is None:
        if backward is not None:
            raise ValueError("wrap_kernel: pass outputs=(...) alongside backward=... to register autograd")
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

    # Mode 2: Returning & optionally differentiable custom_op wrapper
    req_outs = tuple(outputs)
    if not req_outs:
        raise ValueError("wrap_kernel: outputs must be a non-empty sequence of output argument names")
    out_by_name = {a["name"]: a for a in out_defs}
    for on in req_outs:
        if on not in out_by_name:
            raise ValueError(f"wrap_kernel: output {on!r} not in kernel outputs {out_names}")
    in_defs = [a for a in arg_defs if a["name"] not in set(req_outs)]
    in_names = [a["name"] for a in in_defs]
    in_tensor_names = [a["name"] for a in in_defs if a["kind"] != "number"]
    in_scalar_names = [a["name"] for a in in_defs if a["kind"] == "number"]
    if not in_tensor_names:
        raise ValueError("wrap_kernel: returning mode requires at least one tensor input")

    ret_op_name = safe_name if op_name else f"{safe_name}_ret"
    r_ns, r_name = ret_op_name.split("::", 1)
    out_torch_dtypes = {on: _SLEEK_TO_TORCH_DT[out_by_name[on]["dtype"]] for on in req_outs}

    def _infer_out_tensors(in_map: dict[str, Any]) -> dict[str, torch.Tensor]:
        t_inputs = {n: in_map[n] for n in in_tensor_names}
        ref_t = t_inputs[in_tensor_names[0]]
        sh_map = output_shapes(t_inputs) if output_shapes is not None else {}
        allocs: dict[str, torch.Tensor] = {}
        for on in req_outs:
            sh = tuple(sh_map[on]) if on in sh_map else tuple(ref_t.shape)
            allocs[on] = ref_t.new_empty(sh, dtype=out_torch_dtypes[on])
        return allocs

    existing_ret = getattr(getattr(torch.ops, r_ns, None), r_name, None)
    if existing_ret is None:
        in_sig = ", ".join(
            f"{a['name']}: {'int' if a['dtype'] in ('int32', 'uint32', 'int64') else 'float'}"
            if a["kind"] == "number"
            else f"{a['name']}: torch.Tensor"
            for a in in_defs
        )
        ret_type = "torch.Tensor" if len(req_outs) == 1 else f"tuple[{', '.join('torch.Tensor' for _ in req_outs)}]"
        ret_expr = f"_outs[{req_outs[0]!r}]" if len(req_outs) == 1 else f"({', '.join(f'_outs[{on!r}]' for on in req_outs)})"
        ns_ret: dict[str, Any] = {"torch": torch, "_ck": ck, "_infer": _infer_out_tensors}
        in_dict_lit = "{" + ", ".join(f"{n!r}: {n}" for n in in_names) + "}"
        body_ret = (
            f"def _impl({in_sig}) -> {ret_type}:\n"
            f"    _in = {in_dict_lit}\n"
            f"    _outs = _infer(_in)\n"
            f"    _ck(**_in, **_outs)\n"
            f"    return {ret_expr}\n"
            f"def _fake({in_sig}) -> {ret_type}:\n"
            f"    _outs = _infer({in_dict_lit})\n"
            f"    return {ret_expr}\n"
        )
        exec(body_ret, ns_ret)  # noqa: S102 — outside _core/, pure torch.library signature synthesis
        ret_op = torch.library.custom_op(ret_op_name, ns_ret["_impl"], mutates_args=())
        ret_op.register_fake(ns_ret["_fake"])

        if backward is not None:
            if isinstance(backward, CompiledKernel) or hasattr(backward, "graph"):
                bck = backward if isinstance(backward, CompiledKernel) else _sleek_compile(
                    backward, target=target, allow_spill=allow_spill
                )
                b_man = bck.manifest
                b_args = list(b_man["arguments"])
                b_in_defs = [a for a in b_args if a.get("role") in ("input", "scalar_in")]
                b_out_defs = [a for a in b_args if a.get("role") not in ("input", "scalar_in")]
                b_out_to_fwd_in: dict[str, str] = {}
                for ba in b_out_defs:
                    m_in = _match_bwd_name(ba["name"], in_tensor_names, single_aliases=("dx", "din"))
                    if m_in is None:
                        raise ValueError(
                            f"wrap_kernel: cannot match backward output {ba['name']!r} to forward inputs {in_tensor_names}"
                        )
                    b_out_to_fwd_in[ba["name"]] = m_in

                bwd_op_name = f"{ret_op_name}_bwd"
                b_sig = ", ".join(
                    f"{a['name']}: {'int' if a['dtype'] in ('int32', 'uint32', 'int64') else 'float'}"
                    if a["kind"] == "number"
                    else f"{a['name']}: torch.Tensor"
                    for a in b_in_defs
                )
                b_in_names = [a["name"] for a in b_in_defs]
                b_out_names = [a["name"] for a in b_out_defs]
                b_out_dtypes = {a["name"]: _SLEEK_TO_TORCH_DT[a["dtype"]] for a in b_out_defs}
                b_ret_t = "torch.Tensor" if len(b_out_names) == 1 else f"tuple[{', '.join('torch.Tensor' for _ in b_out_names)}]"
                b_ret_e = (
                    f"_bo[{b_out_names[0]!r}]"
                    if len(b_out_names) == 1
                    else f"({', '.join(f'_bo[{bn!r}]' for bn in b_out_names)})"
                )
                b_in_dict = "{" + ", ".join(f"{n!r}: {n}" for n in b_in_names) + "}"

                def _alloc_bwd_outs(b_in_map: dict[str, Any]) -> dict[str, torch.Tensor]:
                    ref_any = next(v for v in b_in_map.values() if isinstance(v, torch.Tensor))
                    out_m: dict[str, torch.Tensor] = {}
                    for bn in b_out_names:
                        fwd_n = b_out_to_fwd_in[bn]
                        ref_shape = b_in_map[fwd_n].shape if fwd_n in b_in_map else ref_any.shape
                        out_m[bn] = ref_any.new_empty(ref_shape, dtype=b_out_dtypes[bn])
                    return out_m

                ns_b: dict[str, Any] = {"torch": torch, "_bck": bck, "_balloc": _alloc_bwd_outs}
                body_b = (
                    f"def _bimpl({b_sig}) -> {b_ret_t}:\n"
                    f"    _bi = {b_in_dict}\n"
                    f"    _bo = _balloc(_bi)\n"
                    f"    _bck(**_bi, **_bo)\n"
                    f"    return {b_ret_e}\n"
                    f"def _bfake({b_sig}) -> {b_ret_t}:\n"
                    f"    _bo = _balloc({b_in_dict})\n"
                    f"    return {b_ret_e}\n"
                )
                exec(body_b, ns_b)  # noqa: S102 — outside _core/, pure torch.library signature synthesis
                bwd_op = torch.library.custom_op(bwd_op_name, ns_b["_bimpl"], mutates_args=())
                bwd_op.register_fake(ns_b["_bfake"])

                def _setup_k(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
                    in_map = dict(zip(in_names, inputs, strict=True))
                    out_tuple = (output,) if len(req_outs) == 1 else tuple(output)
                    out_map = dict(zip(req_outs, out_tuple, strict=True))
                    saved_t = [in_map[n] for n in in_tensor_names] + [out_map[n] for n in req_outs]
                    ctx.save_for_backward(*saved_t)
                    ctx._scalars = {n: in_map[n] for n in in_scalar_names}

                def _bwd_k(ctx: Any, *grad_outs: torch.Tensor):
                    saved = ctx.saved_tensors
                    n_it = len(in_tensor_names)
                    s_in = dict(zip(in_tensor_names, saved[:n_it], strict=True))
                    s_out = dict(zip(req_outs, saved[n_it:], strict=True))
                    g_map = dict(zip(req_outs, grad_outs, strict=True))
                    call_vals: list[Any] = []
                    for ba in b_in_defs:
                        bn = ba["name"]
                        if ba["kind"] == "number":
                            call_vals.append(ctx._scalars[bn])
                        elif bn in s_in:
                            call_vals.append(s_in[bn].contiguous())
                        elif bn in s_out:
                            call_vals.append(s_out[bn].contiguous())
                        else:
                            m_out = _match_bwd_name(bn, req_outs, single_aliases=("dy", "dout"))
                            if m_out is None:
                                raise ValueError(f"wrap_kernel: cannot bind backward input {bn!r}")
                            call_vals.append(g_map[m_out].contiguous())
                    res = bwd_op(*call_vals)
                    res_t = (res,) if len(b_out_names) == 1 else tuple(res)
                    grad_by_in = {b_out_to_fwd_in[bn]: val for bn, val in zip(b_out_names, res_t, strict=True)}
                    return tuple(grad_by_in.get(n, None) for n in in_names)

                ret_op.register_autograd(_bwd_k, setup_context=_setup_k)
            elif callable(backward):
                def _setup_fn(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
                    in_map = dict(zip(in_names, inputs, strict=True))
                    out_tuple = (output,) if len(req_outs) == 1 else tuple(output)
                    out_map = dict(zip(req_outs, out_tuple, strict=True))
                    saved_t = [in_map[n] for n in in_tensor_names] + [out_map[n] for n in req_outs]
                    ctx.save_for_backward(*saved_t)
                    ctx._scalars = {n: in_map[n] for n in in_scalar_names}

                def _bwd_fn(ctx: Any, *grad_outs: torch.Tensor):
                    saved = ctx.saved_tensors
                    n_it = len(in_tensor_names)
                    saved_dict: dict[str, Any] = dict(ctx._scalars)
                    saved_dict.update(zip(in_tensor_names, saved[:n_it], strict=True))
                    saved_dict.update(zip(req_outs, saved[n_it:], strict=True))
                    grad_dict = dict(zip(req_outs, grad_outs, strict=True))
                    g_in = backward(saved_dict, grad_dict)
                    return tuple(g_in.get(n, None) for n in in_names)

                ret_op.register_autograd(_bwd_fn, setup_context=_setup_fn)
            else:
                raise TypeError(f"wrap_kernel: backward must be a Program, CompiledKernel, or callable, got {type(backward).__name__}")
    else:
        ret_op = existing_ret

    def _ret_caller(*args: Any, **kwargs: Any):
        if args and kwargs:
            raise TypeError(f"wrap_kernel({ck.name!r}): pass positional OR keyword args, not both")
        if args:
            if len(args) != len(in_names):
                raise TypeError(f"wrap_kernel({ck.name!r}): expected {len(in_names)} args ({in_names}), got {len(args)}")
            ordered = list(args)
        else:
            ordered = [kwargs[n] for n in in_names]
        return ret_op(*ordered)

    _ret_caller.compiled = ck  # type: ignore[attr-defined]
    _ret_caller.op_name = ret_op_name  # type: ignore[attr-defined]
    return _ret_caller
