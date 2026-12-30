# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified zero-footgun Blackwell attention and polymorphic top-level ``sleek.explain`` (zero PyTorch).

Provides:
  - ``sleek.attention(q, k, v, ...)``: process-cached, zero-recompilation Blackwell attention on
    both ``sleek.Tensor`` and ``torch.Tensor`` (zero ``import torch``), covering standard causal/GQA
    attention, sliding window, ALiBi, softcap, sinks, zero-copy ``score_bias`` & ``key_mask``,
    document masks, CSR ``BlockMask`` sparsity, and symbolic ``score_mod`` / ``mask_mod``
    (accepting both PyTorch ``(score, b, h, q_idx, kv_idx)`` / ``(b, h, q_idx, kv_idx)`` and
    Sleek-native ``(score, q_pos, k_pos, head, h_q[, head_bias])`` / ``(q_pos, k_pos, head, h_q)``
    signatures).
  - ``sleek.create_block_mask(...)``: CSR ``BlockMask`` builder with automatic tile adaptation.
  - ``sleek.explain(obj, ...)``: human-readable inspection across Sleek ``Program``, ``Target``,
    ``AttentionVariant``, ``CompiledAttention``, ``CompiledKernel``, ``ExternalKernel``,
    ``BlockMask``, ``PagedKVCache``, ``AutogradStep``, ``Trainer``, ``AdamW``, ``StaticArenaOptimizer``,
    ``CUDAGraph``, ``ParameterizedGraph``, ``StepGraphRunner``,
    ``GreenContext``, ``LocalityTopology``, ``MemoryPool``, ``memory_plan.Plan``, and reports.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
import threading
from typing import Any

from ._compile import CompiledAttention, CompiledKernel, _resolve_default_target, compile as _sleek_compile
from .dsl._core.base import EmitError, Where
from .dsl._core.score_mod import ScoreCond, trace_mask_mod, trace_score_mod, uses_vars
from .dsl.attention import AttentionVariant, validate_fp8_causal_scale_safety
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
    "create_block_mask",
    "explain",
    "BlockMask",
    "causal_block_mask",
    "sliding_window_block_mask",
    "prefix_lm_block_mask",
    "document_block_mask",
    "strided_block_mask",
]

_ATTN_CACHE: dict[str, CompiledAttention] = {}
_FAST_DISPATCH_CACHE: dict[tuple[Any, ...], tuple[CompiledAttention, Any, Any]] = {}
_BM_CACHE: dict[tuple[Any, ...], BlockMask] = {}
_ATTN_LOCK = threading.Lock()
_BM_CACHE_MAX = 256
_FAST_DISPATCH_MAX = 256


def _tensor_ndim(t: Any) -> int:
    return len(t.shape)


def _validate_qkv_layout(
    q: Any, k: Any, v: Any, *, caller: str = "sleek.attention"
) -> tuple[bool, int, int, int, int, int, int]:
    """Validate 4-D ``(B, H, T, D)`` or 3-D ``(T, H, D)`` Q/K/V shapes with layout-footgun hints."""
    qd, kd, vd = _tensor_ndim(q), _tensor_ndim(k), _tensor_ndim(v)
    if qd not in (3, 4) or kd != qd or vd != qd:
        raise ValueError(
            f"{caller} expects matching 4-D (B, H, T, D) or 3-D (T, H, D) q/k/v tensors, "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    qs = tuple(q.shape)
    ks = tuple(k.shape)
    vs = tuple(v.shape)
    if ks != vs:
        raise ValueError(f"{caller}: k and v shapes must match, got k={ks}, v={vs}")
    if qd == 4:
        B, Hq, T, D = qs
        Bk, Hkv, TKV, Dk = ks
        if D != Dk:
            raise ValueError(f"{caller}: head_dim mismatch q={qs} vs k={ks}")
        D_i = int(D)
        if D_i not in (64, 128, 256):
            raise ValueError(
                f"{caller}: head_dim={D_i} not supported (expected 64, 128, or 256); "
                f"check layout is (B, H, T, D), got q={qs}"
            )
        if B != Bk:
            raise ValueError(f"{caller}: batch mismatch q={qs} vs k={ks}")
        if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
            hint = ""
            if isinstance(T, int) and isinstance(TKV, int) and isinstance(Hq, int) and isinstance(Hkv, int):
                if T > 0 and TKV > 0 and (T % TKV == 0) and Hq == Hkv:
                    hint = " — did you pass (B, T, H, D) instead of (B, H, T, D)? Transpose axes (1, 2)."
                elif Hq == TKV or (T > 0 and TKV > 0 and (T % Hkv == 0 or Hq > 128)):
                    hint = " — check layout is (B, H, T, D) rather than (B, T, H, D)."
            raise ValueError(
                f"{caller}: Hq={Hq} must be a positive multiple of Hkv={Hkv} "
                f"(expected (B, H, T, D) layout; got q={qs}, k={ks}){hint}"
            )
        return True, B, Hq, Hkv, T, TKV, D_i

    T, Hq, D = qs
    TKV, Hkv, Dk = ks
    if D != Dk:
        raise ValueError(f"{caller}: head_dim mismatch q={qs} vs k={ks}")
    D_i = int(D)
    if D_i not in (64, 128, 256):
        raise ValueError(
            f"{caller}: head_dim={D_i} not supported (expected 64, 128, or 256); "
            f"expected 3-D (T, H, D), got q={qs}"
        )
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(
            f"{caller}: Hq={Hq} must be a positive multiple of Hkv={Hkv} "
            f"(expected 3-D (T, H, D); got q={qs}, k={ks})"
        )
    return False, 1, Hq, Hkv, T, TKV, D_i


def _resolve_causal(
    causal: bool | None,
    *,
    mask_mod: Any,
    block_mask: Any,
    caller: str = "sleek.attention",
) -> bool:
    """Resolve effective ``causal`` flag while refusing ambiguous ``causal=True`` + custom mask combos."""
    if causal is True and (mask_mod is not None or block_mask is not None):
        raise EmitError(
            "E-ATTN-CONFLICT",
            f"{caller}: combining causal=True with mask_mod or block_mask is ambiguous "
            "(custom mask_mod/block_mask supersedes causal)",
            Where.here(),
            "omit causal (defaults to False with mask_mod/block_mask), or compose `(k_pos <= q_pos)` inside mask_mod",
        )
    if causal is None:
        return False if (mask_mod is not None or block_mask is not None) else True
    return bool(causal)


def _variant_cache_key(variant: AttentionVariant, target: str) -> str:
    extra_pins_s = repr(sorted((str(k), v) for k, v in (variant.extra_pins or {}).items()))
    payload = (
        f"hd={variant.head_dim}|bk={variant.block_kv}|c={variant.causal}|w={variant.window}|"
        f"sc={variant.softcap}|al={variant.alibi}|as={variant.alibi_scale}|sk={variant.sink_logit}|"
        f"sm={variant.score_mod.to_canonical_json() if variant.score_mod is not None else ''}|"
        f"mm={variant.mask_mod.to_canonical_json() if variant.mask_mod is not None else ''}|"
        f"b={variant.batched}|bm={variant.block_mask}|dm={variant.doc_mask}|km={variant.key_mask}|"
        f"hb={variant.head_bias}|sb={variant.score_bias}|sbg={variant.score_bias_grad}|fs={variant.fast_softmax}|"
        f"pr={variant.precision}|vg={variant.v_scale_granularity}|bd={variant.bf16_diagonal_band}|"
        f"al={variant.allow_causal_scale_leak}|ep={extra_pins_s}|t={target}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _get_or_compile(variant: AttentionVariant, *, target: str | None) -> tuple[str, CompiledAttention]:
    eff_target = _resolve_default_target(target)
    key = _variant_cache_key(variant, eff_target)
    hit = _ATTN_CACHE.get(key)
    if hit is not None:
        return key, hit
    with _ATTN_LOCK:
        hit = _ATTN_CACHE.get(key)
        if hit is not None:
            return key, hit
        ca = _sleek_compile(variant, target=eff_target)
        assert isinstance(ca, CompiledAttention)
        _ATTN_CACHE[key] = ca
        return key, ca


def _get_or_build_block_mask(
    mask_cond: ScoreCond,
    *,
    B: int,
    Hq: int,
    T: int,
    TKV: int,
    q_block_size: int,
    kv_block_size: int,
) -> BlockMask:
    mv = uses_vars(mask_cond)
    b_eff = B if "batch" in mv else 1
    h_eff = Hq if ("head" in mv or "h_q" in mv) else 1
    key = (mask_cond.to_canonical_json(), b_eff, h_eff, T, TKV, q_block_size, kv_block_size)
    hit = _BM_CACHE.get(key)
    if hit is not None:
        return hit
    bm = create_block_mask(
        mask_cond,
        B=(b_eff if b_eff > 1 else None),
        H=(h_eff if h_eff > 1 else None),
        Q_LEN=T,
        KV_LEN=TKV,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
    )
    with _ATTN_LOCK:
        if len(_BM_CACHE) >= _BM_CACHE_MAX:
            _BM_CACHE.clear()
        _BM_CACHE[key] = bm
    return bm


def _block_mask_fingerprint(bm: BlockMask | None) -> str:
    """Deterministic content fingerprint for a ``BlockMask`` (cached on the instance)."""
    if bm is None:
        return "none"
    cached = getattr(bm, "_content_fingerprint", None)
    if cached is not None:
        return str(cached)
    h = hashlib.sha256()
    hdr = (
        f"b={bm.batch_size}|h={bm.num_heads}|q={bm.q_len}|k={bm.kv_len}|"
        f"qb={bm.q_block_size}|kb={bm.kv_block_size}|dc={bm.doc_causal}|dw={bm.doc_window}"
    )
    h.update(hdr.encode("utf-8"))
    h.update(bm.block_state.tobytes())
    if isinstance(bm.mask_mod, ScoreCond):
        h.update(bm.mask_mod.to_canonical_json().encode("utf-8"))
    if bm.doc_id is not None:
        h.update(bm.doc_id.tobytes())
    fp = h.hexdigest()[:20]
    try:
        bm._content_fingerprint = fp
    except Exception:
        pass
    return fp


def _check_variant_args(
    variant: Any,
    *,
    D: int,
    batched: bool,
    causal: bool | None,
    window: int,
    softcap: float,
    alibi: bool,
    alibi_scale: float,
    sink_logit: float | None,
    score_mod: Any,
    mask_mod: Any,
    fast_softmax: bool,
    precision: str | None = None,
    v_scale_granularity: str | None = None,
    bf16_diagonal_band: bool = False,
    allow_causal_scale_leak: bool = False,
    caller: str,
) -> AttentionVariant:
    if not isinstance(variant, AttentionVariant):
        raise TypeError(f"{caller}: variant must be an AttentionVariant, got {type(variant).__name__}")
    conflicts: list[str] = []
    if causal is not None:
        conflicts.append("causal")
    if int(window) != 0:
        conflicts.append("window")
    if float(softcap) != 0.0:
        conflicts.append("softcap")
    if alibi:
        conflicts.append("alibi")
    if float(alibi_scale) != 1.0:
        conflicts.append("alibi_scale")
    if sink_logit is not None:
        conflicts.append("sink_logit")
    if score_mod is not None:
        conflicts.append("score_mod")
    if mask_mod is not None:
        conflicts.append("mask_mod")
    if fast_softmax:
        conflicts.append("fast_softmax")
    if precision is not None:
        conflicts.append("precision")
    if v_scale_granularity is not None:
        conflicts.append("v_scale_granularity")
    if bf16_diagonal_band:
        conflicts.append("bf16_diagonal_band")
    if allow_causal_scale_leak:
        conflicts.append("allow_causal_scale_leak")
    if conflicts:
        raise ValueError(
            f"{caller}: pass either variant=... or individual variant kwargs ({', '.join(conflicts)}), not both"
        )
    if variant.head_dim != D:
        raise ValueError(f"{caller}: variant.head_dim={variant.head_dim} != q head_dim={D}")
    if bool(variant.batched) != batched:
        raise ValueError(
            f"{caller}: variant.batched={variant.batched} does not match {4 if batched else 3}-D q/k/v"
        )
    return variant


def _merge_attn_schedule_pins(
    base_pins: dict[str, Any] | None,
    *,
    pdl: bool,
    cta_group: int | None,
    head_dim: int,
    target: str | None,
    caller: str,
) -> dict[str, Any]:
    """Validate and merge ``pdl`` and ``cta_group`` kwargs into ``AttentionVariant.extra_pins``."""
    if cta_group is not None:
        if isinstance(cta_group, bool) or not isinstance(cta_group, int) or cta_group not in (1, 2):
            raise ValueError(f"{caller}: cta_group must be None, 1, or 2, got {cta_group!r}")
    merged: dict[str, Any] = dict(base_pins or {})
    if not pdl and cta_group is None:
        return merged
    if pdl:
        if "attn.pdl" in merged and not bool(merged["attn.pdl"]):
            raise ValueError(f"{caller}: pdl=True conflicts with variant.extra_pins['attn.pdl']=False")
        merged["attn.pdl"] = True
    if cta_group is not None:
        eff_target = _resolve_default_target(target)
        if eff_target.startswith("sm_12"):
            if cta_group == 2:
                raise ValueError(
                    f"{caller}: cta_group=2 requires datacenter Blackwell tcgen05 (sm_100*/sm_103*), not {eff_target!r}"
                )
        else:
            if "tcgen05.attn_cta_group" in merged and int(merged["tcgen05.attn_cta_group"]) != int(cta_group):
                raise ValueError(
                    f"{caller}: cta_group={cta_group} conflicts with "
                    f"variant.extra_pins['tcgen05.attn_cta_group']={merged['tcgen05.attn_cta_group']!r}"
                )
            merged["tcgen05.attn_cta_group"] = int(cta_group)
            if int(cta_group) == 2 and int(head_dim) <= 128 and "tcgen05.attn_ring_pipeline" not in merged:
                merged["tcgen05.attn_ring_pipeline"] = True
    return merged


def attention(
    q: Any,
    k: Any,
    v: Any,
    *,
    score_mod: Any = None,
    mask_mod: Any = None,
    block_mask: BlockMask | None = None,
    doc_id: Any = None,
    key_mask: Any = None,
    head_bias: Any = None,
    score_bias: Any = None,
    page_table: Any = None,
    kv_lens: Any = None,
    causal: bool | None = None,
    window: int = 0,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    sink_logit: float | None = None,
    scale: float | None = None,
    q_offset: int = 0,
    fast_softmax: bool = False,
    pdl: bool = False,
    persistent: bool = False,
    cta_group: int | None = None,
    precision: str | None = None,
    q_scale: Any = None,
    k_scale: Any = None,
    v_scale: Any = None,
    v_scale_granularity: str | None = None,
    bf16_diagonal_band: bool = False,
    v_bf16: Any = None,
    allow_causal_scale_leak: bool = False,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    variant: AttentionVariant | None = None,
    target: str | None = None,
    stream: int | None = None,
):
    """Execute unified, zero-footgun Blackwell attention on 4-D ``(B, H, T, D)`` or 3-D ``(T, H, D)`` tensors.

    One cohesive entry point across plain causal/GQA attention, sliding window, ALiBi, softcap,
    sinks, zero-copy ``score_bias`` & ``key_mask``, document masks, CSR ``BlockMask`` sparsity,
    and symbolic ``score_mod`` / ``mask_mod``. Works zero-copy on both ``sleek.Tensor`` and
    ``torch.Tensor`` (without importing PyTorch), caches compiled kernels and auto-built CSR
    ``BlockMask``s across calls, and enforces static guardrails:
      - Raises ``EmitError('E-ATTN-CONFLICT')`` if ``causal=True`` is explicitly combined with
        ``mask_mod`` or ``block_mask`` (omit ``causal`` to default cleanly to ``False``).
      - Raises ``EmitError('E-SCORE-MOD-BRANCH')`` on Python ``if``/``and``/``or`` inside ``score_mod``/``mask_mod``.
      - Auto-detects both PyTorch ``(score, b, h, q_idx, kv_idx)`` / ``(b, h, q_idx, kv_idx)`` and
        Sleek-native ``(s, q, k, h, h_q[, head_bias])`` / ``(q, k, h, h_q)`` signatures.
      - Guarantees empty (all-masked) rows return finite ``0.0`` output and ``-inf`` LSE.
      - Auto-builds & caches CSR ``BlockMask`` whenever ``mask_mod`` is given without ``block_mask``.
    """
    if cta_group is not None:
        if isinstance(cta_group, bool) or not isinstance(cta_group, int) or cta_group not in (1, 2):
            raise ValueError(f"sleek.attention: cta_group must be None, 1, or 2, got {cta_group!r}")
    _ = bool(persistent)  # accepted for API parity with sleek.torch.attention (applies to backward)
    if page_table is not None or kv_lens is not None:
        if page_table is None or kv_lens is None:
            raise ValueError(
                "sleek.attention: paged-KV decode requires BOTH page_table=(B, max_blocks) and kv_lens=(B,)"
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
        if q_scale is not None:
            unsupported.append("q_scale")
        if v_scale_granularity is not None:
            unsupported.append("v_scale_granularity")
        if bf16_diagonal_band:
            unsupported.append("bf16_diagonal_band=True")
        if v_bf16 is not None:
            unsupported.append("v_bf16")
        if allow_causal_scale_leak:
            unsupported.append("allow_causal_scale_leak=True")
        if precision is not None:
            from .ptx import dtype_name as _dt_name

            k_dt_pg = _dt_name(k) if hasattr(k, "dtype") else ""
            v_dt_pg = _dt_name(v) if hasattr(v, "dtype") else ""
            prec_s = str(precision)
            ok_prec = (
                (prec_s in ("bf16", "bfloat16") and k_dt_pg == "bfloat16" and v_dt_pg == "bfloat16")
                or (
                    prec_s in ("fp8_e4m3", "float8_e4m3fn")
                    and (k_dt_pg == "float8_e4m3fn" or v_dt_pg == "float8_e4m3fn")
                )
                or (prec_s == "int8" and (k_dt_pg == "int8" or v_dt_pg == "int8"))
            )
            if not ok_prec:
                unsupported.append(f"precision={precision!r} for k={k_dt_pg!r}, v={v_dt_pg!r}")
        if unsupported:
            raise ValueError(
                f"sleek.attention: paged-KV decode does not support {', '.join(unsupported)}; "
                "supported modifiers are causal, softcap, scale, k_scale, v_scale, out, lse, return_lse"
            )
        from .paged_kv import paged_kv_decode

        return paged_kv_decode(
            q,
            k,
            v,
            page_table=page_table,
            kv_lens=kv_lens,
            k_scale=k_scale,
            v_scale=v_scale,
            causal=(True if causal is None else bool(causal)),
            softcap=float(softcap),
            scale=scale,
            return_lse=return_lse,
            out=out,
            lse=lse,
            target=target,
            stream=stream,
        )

    batched, B, Hq, _Hkv, T, TKV, D = _validate_qkv_layout(q, k, v, caller="sleek.attention")
    from .ptx import dtype_name as _dtype_name

    q_dt = _dtype_name(q) if hasattr(q, "dtype") else ""
    k_dt = _dtype_name(k) if hasattr(k, "dtype") else ""
    v_dt = _dtype_name(v) if hasattr(v, "dtype") else ""
    want_fp8 = (
        q_dt == "float8_e4m3fn"
        or precision == "fp8_e4m3"
        or (variant is not None and variant.precision == "fp8_e4m3")
    )
    if want_fp8:
        if variant is not None:
            variant = _check_variant_args(
                variant,
                D=D,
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
                precision=precision,
                v_scale_granularity=v_scale_granularity,
                bf16_diagonal_band=bf16_diagonal_band,
                allow_causal_scale_leak=allow_causal_scale_leak,
                caller="sleek.attention",
            )
            if variant.precision != "fp8_e4m3":
                raise ValueError(
                    f"sleek.attention: variant.precision={variant.precision!r} does not match float8_e4m3fn inputs "
                    "(pass AttentionVariant(precision='fp8_e4m3', ...))"
                )
        eff_causal_fp8 = (
            bool(variant.causal)
            if variant is not None
            else _resolve_causal(causal, mask_mod=mask_mod, block_mask=block_mask, caller="sleek.attention")
        )
        eff_v_gran = (
            variant.v_scale_granularity
            if variant is not None
            else ("per_channel" if v_scale_granularity is None else str(v_scale_granularity))
        )
        eff_diag = bool(variant.bf16_diagonal_band) if variant is not None else bool(bf16_diagonal_band)
        eff_allow_leak = bool(variant.allow_causal_scale_leak) if variant is not None else bool(allow_causal_scale_leak)

        # Enforce causal scale-leak safety invariant BEFORE any kernel compilation or launch!
        validate_fp8_causal_scale_safety(
            precision="fp8_e4m3",
            causal=eff_causal_fp8,
            v_scale_granularity=eff_v_gran,
            bf16_diagonal_band=eff_diag,
            allow_causal_scale_leak=eff_allow_leak,
        )
        if (
            isinstance(v_scale, (int, float))
            and not isinstance(v_scale, bool)
            and float(v_scale) != 1.0
            and eff_causal_fp8
            and eff_v_gran in ("per_channel", "per_block")
            and not eff_allow_leak
        ):
            raise EmitError(
                "E-ATTN-CAUSAL-SCALE-LEAK",
                f"causal FP8 attention with v_scale_granularity={eff_v_gran!r} refuses non-1.0 scalar "
                f"v_scale={float(v_scale)!r}: a scalar acts as a shared per-tensor V scale across future keys",
                Where.here(),
                "pass a per-channel/per-block CUDA float32 v_scale tensor, use v_scale=None/1.0, "
                "set causal=False, or explicitly opt in with allow_causal_scale_leak=True "
                "(OPT_CONTRACT('attn_fp8_shared_v_scale'))",
            )
        if q_dt != "float8_e4m3fn" or k_dt != "float8_e4m3fn" or v_dt != "float8_e4m3fn":
            raise TypeError(
                f"sleek.attention (fp8_e4m3) expects float8_e4m3fn q/k/v tensors, "
                f"got q={q_dt}, k={k_dt}, v={v_dt}"
            )
        if D not in (64, 128):
            raise ValueError(f"sleek.attention (fp8_e4m3) supports head_dim in (64, 128), got {D}")
        if not (
            hasattr(q, "is_cuda") and q.is_cuda and hasattr(k, "is_cuda") and k.is_cuda and hasattr(v, "is_cuda") and v.is_cuda
        ):
            raise TypeError(
                "sleek.attention (fp8_e4m3) expects CUDA tensors (sleek.Tensor or torch.Tensor on device='cuda')"
            )
        for nm, tens in (("q", q), ("k", k), ("v", v)):
            if hasattr(tens, "is_contiguous") and not tens.is_contiguous():
                raise ValueError(f"sleek.attention (fp8_e4m3): {nm} must be contiguous")
        if eff_diag and eff_causal_fp8:
            if v_bf16 is None:
                raise ValueError("sleek.attention (fp8_e4m3): bf16_diagonal_band=True requires v_bf16 tensor")
            if not getattr(v_bf16, "is_cuda", False) or _dtype_name(v_bf16) != "bfloat16":
                raise TypeError("sleek.attention (fp8_e4m3): v_bf16 must be a CUDA bfloat16 tensor")
            if tuple(int(x) for x in v_bf16.shape) != tuple(int(x) for x in v.shape):
                raise ValueError(
                    f"sleek.attention (fp8_e4m3): v_bf16 shape {tuple(v_bf16.shape)} != v shape {tuple(v.shape)}"
                )
            if hasattr(v_bf16, "is_contiguous") and not v_bf16.is_contiguous():
                raise ValueError("sleek.attention (fp8_e4m3): v_bf16 must be contiguous")
        unsupported_fp8 = [
            nm
            for nm, val in (
                ("score_mod", score_mod if score_mod is not None else (variant.score_mod if variant is not None else None)),
                ("mask_mod", mask_mod if mask_mod is not None else (variant.mask_mod if variant is not None else None)),
                ("block_mask", block_mask if block_mask is not None else (True if (variant is not None and variant.block_mask) else None)),
                ("doc_id", doc_id if doc_id is not None else (True if (variant is not None and variant.doc_mask) else None)),
                ("key_mask", key_mask if key_mask is not None else (True if (variant is not None and variant.key_mask) else None)),
                ("head_bias", head_bias if head_bias is not None else (True if (variant is not None and variant.head_bias) else None)),
                ("score_bias", score_bias if score_bias is not None else (True if (variant is not None and variant.score_bias) else None)),
                ("sink_logit", sink_logit if sink_logit is not None else (variant.sink_logit if variant is not None else None)),
            )
            if val is not None
        ]
        if window or (variant is not None and int(variant.window) > 0):
            unsupported_fp8.append("window")
        if softcap or (variant is not None and float(variant.softcap) > 0.0):
            unsupported_fp8.append("softcap")
        if alibi or (variant is not None and variant.alibi):
            unsupported_fp8.append("alibi")
        if pdl:
            unsupported_fp8.append("pdl")
        if persistent:
            unsupported_fp8.append("persistent")
        if cta_group is not None:
            unsupported_fp8.append("cta_group")
        if unsupported_fp8:
            raise EmitError(
                "E-ATTN-VARIANT",
                f"sleek.attention (fp8_e4m3) does not yet support {', '.join(unsupported_fp8)}",
                Where.here(),
                "use standard BF16 sleek.attention for custom score_mod/mask_mod/softcap/alibi/window/sinks",
            )
        eff_target = _resolve_default_target(target)
        if eff_target.startswith("sm_12"):
            from ._attn_fp8 import launch_fp8_attn_sm12x

            return launch_fp8_attn_sm12x(
                q,
                k,
                v,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                v_scale_granularity=eff_v_gran,
                bf16_diagonal_band=eff_diag,
                v_bf16=v_bf16,
                allow_causal_scale_leak=eff_allow_leak,
                causal=eff_causal_fp8,
                scale=scale,
                q_offset=int(q_offset),
                return_lse=return_lse,
                out=out,
                lse=lse,
                target=eff_target,
                stream=stream,
            )
        if eff_target.startswith(("sm_100", "sm_103")):
            from ._attn_fp8 import launch_fp8_attn_tcgen05

            return launch_fp8_attn_tcgen05(
                q,
                k,
                v,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                v_scale_granularity=eff_v_gran,
                bf16_diagonal_band=eff_diag,
                v_bf16=v_bf16,
                allow_causal_scale_leak=eff_allow_leak,
                causal=eff_causal_fp8,
                scale=scale,
                q_offset=int(q_offset),
                return_lse=return_lse,
                out=out,
                lse=lse,
                target=eff_target,
                stream=stream,
            )
        raise EmitError(
            "E-TARGET",
            f"sleek.attention (fp8_e4m3) requires Blackwell sm_120*/sm_121* or sm_100*/sm_103*, got {eff_target!r}",
            Where.here(),
            "target sm_120a, sm_100f, or sm_103f",
        )

    eff_causal: bool | None = None
    if variant is None:
        eff_causal = _resolve_causal(causal, mask_mod=mask_mod, block_mask=block_mask, caller="sleek.attention")
    if not (hasattr(q, "is_cuda") and q.is_cuda and hasattr(k, "is_cuda") and k.is_cuda and hasattr(v, "is_cuda") and v.is_cuda):
        raise TypeError(
            "sleek.attention expects CUDA tensors (sleek.Tensor or torch.Tensor on device='cuda'); "
            f"got {type(q).__name__}, {type(k).__name__}, {type(v).__name__}"
        )

    eff_doc = doc_id
    if block_mask is not None and not isinstance(block_mask, BlockMask):
        raise TypeError(f"sleek.attention: block_mask must be a BlockMask, got {type(block_mask).__name__}")
    bm_mm = block_mask.mask_mod if block_mask is not None else None
    if block_mask is not None and eff_doc is None and block_mask.doc_id is not None:
        eff_doc = block_mask.doc_id

    if variant is not None:
        variant = _check_variant_args(
            variant,
            D=D,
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
            precision=precision,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
            allow_causal_scale_leak=allow_causal_scale_leak,
            caller="sleek.attention",
        )
        merged_pins = _merge_attn_schedule_pins(
            variant.extra_pins,
            pdl=bool(pdl),
            cta_group=cta_group,
            head_dim=D,
            target=target,
            caller="sleek.attention",
        )
        if merged_pins != dict(variant.extra_pins or {}):
            variant = dataclasses.replace(variant, extra_pins=merged_pins)
        _, compiled = _get_or_compile(variant, target=target)
        traced_mm = variant.mask_mod
        eff_window = int(variant.window)
    else:
        assert eff_causal is not None
        eff_window = int(window)
        fast_key = (
            D, batched, eff_causal, eff_window, float(softcap), bool(alibi), float(alibi_scale),
            sink_logit, score_mod, mask_mod, bm_mm,
            block_mask is not None, eff_doc is not None, key_mask is not None, head_bias is not None, score_bias is not None,
            bool(fast_softmax), bool(pdl), cta_group, target,
        )
        fast_hit = None
        try:
            fast_hit = _FAST_DISPATCH_CACHE.get(fast_key)
        except TypeError:
            fast_key = None

        if fast_hit is not None:
            compiled, _traced_sm, traced_mm = fast_hit
        else:
            traced_sm = trace_score_mod(score_mod) if score_mod is not None else None
            traced_mm = trace_mask_mod(mask_mod) if mask_mod is not None else None
            if traced_mm is None and isinstance(bm_mm, ScoreCond):
                traced_mm = bm_mm
            use_bm = (block_mask is not None) or (traced_mm is not None) or (eff_doc is not None)
            use_hb = (head_bias is not None) or ("head_bias" in uses_vars(traced_sm))
            extra_pins = _merge_attn_schedule_pins(
                None,
                pdl=bool(pdl),
                cta_group=cta_group,
                head_dim=D,
                target=target,
                caller="sleek.attention",
            )
            built = AttentionVariant(
                head_dim=D,
                causal=eff_causal,
                window=eff_window,
                softcap=float(softcap),
                alibi=bool(alibi),
                alibi_scale=float(alibi_scale),
                sink_logit=sink_logit,
                score_mod=traced_sm,
                mask_mod=traced_mm,
                batched=batched,
                block_mask=use_bm,
                doc_mask=(eff_doc is not None),
                key_mask=(key_mask is not None),
                head_bias=use_hb,
                score_bias=(score_bias is not None),
                fast_softmax=bool(fast_softmax),
                extra_pins=extra_pins,
            )
            _, compiled = _get_or_compile(built, target=target)
            if fast_key is not None:
                with _ATTN_LOCK:
                    if len(_FAST_DISPATCH_CACHE) >= _FAST_DISPATCH_MAX:
                        _FAST_DISPATCH_CACHE.clear()
                    _FAST_DISPATCH_CACHE[fast_key] = (compiled, traced_sm, traced_mm)

    eff_bm = block_mask
    if eff_bm is None and traced_mm is not None and eff_doc is None:
        eff_bm = _get_or_build_block_mask(
            traced_mm,
            B=B,
            Hq=Hq,
            T=T,
            TKV=TKV,
            q_block_size=compiled.q_block_size,
            kv_block_size=compiled.kv_block_size,
        )

    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    return compiled(
        q,
        k,
        v,
        scale=eff_scale,
        window=eff_window,
        q_offset=int(q_offset),
        block_mask=eff_bm,
        doc_id=eff_doc,
        key_mask=key_mask,
        head_bias=head_bias,
        score_bias=score_bias,
        out=out,
        lse=lse,
        return_lse=return_lse,
        stream=stream,
    )


def explain(
    obj: Any,
    *,
    target: str | None = None,
    block_mask: BlockMask | None = None,
    nondet_dq: bool = False,
    **kwargs: Any,
) -> str:
    """Inspect any Sleek ``Program``, ``Target``, ``AttentionVariant``, ``CompiledAttention``,
    ``CompiledKernel``, ``ExternalKernel``, ``BlockMask``, ``PagedKVCache``, ``AutogradStep``,
    ``Trainer``, ``AdamW``, ``StaticArenaOptimizer``, ``CUDAGraph``, ``ParameterizedGraph``,
    ``StepGraphRunner``, ``GreenContext``, ``LocalityTopology``, ``MemoryPool``, ``Plan``, or report."""
    from .dsl._core.base import Target as _DslTarget

    if isinstance(obj, _DslTarget):
        from .dsl.arch import describe_target

        return describe_target(obj)
    if isinstance(obj, CompiledAttention):
        return obj.explain(block_mask=block_mask, nondet_dq=nondet_dq)
    if isinstance(obj, AttentionVariant):
        eff_t = _resolve_default_target(target)
        return obj.explain(target=eff_t, block_mask=block_mask, nondet_dq=nondet_dq)
    if isinstance(obj, CompiledKernel):
        rep = obj.inspect()
        pdl_s = f", pdl={rep.pdl_lint}({rep.pdl_wait_count}w/{rep.pdl_launch_count}l)" if rep.pdl_lint != "inactive" else ""
        hdr = (
            f"CompiledKernel: {obj.name}  [target={obj.target}, regs={rep.regs}, "
            f"stack={rep.stack_bytes} B, fence_lint={rep.fence_lint}{pdl_s}]"
        )
        if obj.program is not None:
            from .dsl import explain as _dsl_explain

            return hdr + "\n" + _dsl_explain(obj.program, **kwargs)
        return hdr
    exp_fn = getattr(obj, "explain", None)
    if callable(exp_fn):
        return str(exp_fn(**kwargs))
    from .dsl import explain as _dsl_explain

    return _dsl_explain(obj, **kwargs)
