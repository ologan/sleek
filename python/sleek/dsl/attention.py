# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Composable Tier-1 attention variant builder reusing Sleek's verified Blackwell pipelines.

Allows researchers to define new attention architectures (logit softcap, ALiBi per-head linear
slopes, virtual attention sinks, sliding windows, causal vs. bidirectional masking) in a few lines
of Python while reusing Sleek's entire ``sm_120a`` warp-MMA and ``sm_100f``/``sm_103f`` ``tcgen05``
unified-ring emitters, Peled POR schedule proofs, PTX fence lint, and pure-NumPy float64 oracle.

Standard-library only at import time (NumPy is imported lazily inside ``oracle()``).
"""
from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from typing import Any

from ._core.base import EmitError, Where
from ._core.score_mod import (
    HEAD_BIAS,
    ScoreCond,
    ScoreExpr,
    clamp,
    exp2,
    log2,
    maximum,
    minimum,
    tanh,
    trace_mask_mod,
    trace_score_mod,
    where,
)
from ._oracle.block_mask import (
    BlockMask,
    causal_block_mask,
    create_block_mask,
    document_block_mask,
    prefix_lm_block_mask,
    sliding_window_block_mask,
    strided_block_mask,
)

_BASE_PROGRAM_FOR_TILE: dict[tuple[int, int], str] = {
    (64, 64): "attn_prefill_tc_gqa_d64",
    (128, 64): "attn_prefill_tc_gqa_d128",
    (64, 128): "attn_prefill_tc_gqa_b128_d64",
    (128, 128): "attn_prefill_tc_gqa_b128_d128",
}


def _default_block_kv(head_dim: int, target: str) -> int:
    if head_dim == 256:
        return 64
    if target.startswith(("sm_100", "sm_103")):
        return 128
    # sm_120a supports Bc=128 for D=64 and Bc=64 for D=128
    return 64 if head_dim == 128 else 128


def _build_prefill_tc_program(
    name: str,
    *,
    head_dim: int,
    block: int,
    target: str,
    batched: bool = False,
    block_mask: bool = False,
    doc_mask: bool = False,
    head_bias: bool = False,
):
    """Build a standalone data-flow prefill attention Program (used for D=256 or FlexAttention variants)."""
    import inspect as _inspect
    import math
    from ._core.base import dt
    from ._core.lang import BF16, F32, I32, ex, round_to
    from ._core.mathform import dims, kernel
    from ._core.softmax_order import SoftmaxOrder

    T, TKV, HQ, HKV, D = dims(T=None, TKV=None, HQ=None, HKV=None, D=head_dim)
    BMQ, MKV, BDOC, TDOC = dims(BMQ=None, MKV=None, BDOC=None, TDOC=None)
    order = SoftmaxOrder(block=block)

    def f(q, k, v, q_offset, window, scale, *_extra):
        s = q @ k.T
        sm = ex.where(ex.causal_mask(s, q_offset, window), s * scale, -math.inf)
        p, lse = ex.row_softmax(sm, order=order, return_lse=True)
        o = round_to(p, dt.bf16) @ v
        return {"o": BF16(o), "lse": F32(lse)}

    ann: dict[str, Any] = {
        "q": BF16[T, HQ, D],
        "k": BF16[TKV, HKV, D],
        "v": BF16[TKV, HKV, D],
        "q_offset": I32.scalar,
        "window": I32.scalar,
        "scale": F32.scalar,
    }
    if block_mask:
        ann["kv_num_blocks"] = I32[BMQ]
        ann["kv_indices"] = I32[BMQ, MKV]
    if doc_mask:
        ann["doc_id"] = I32[BDOC, TDOC]
    if head_bias:
        ann["head_bias"] = F32[HQ]
    if batched:
        ann["batch_size"] = I32.scalar
    if block_mask:
        ann["bm_b_stride"] = I32.scalar
        ann["bm_h_stride"] = I32.scalar
        ann["n_q_blocks"] = I32.scalar

    f.__annotations__ = ann
    f.__signature__ = _inspect.Signature(
        [
            _inspect.Parameter(pn, _inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=sp)
            for pn, sp in ann.items()
        ]
    )
    return kernel(name=name, target=target)(f)


@dataclass(frozen=True)
class AttentionVariant:
    """Declarative Tier-1 attention architecture specification.

    Reuses Sleek's verified ``sm_120a`` (desk) and ``sm_100f``/``sm_103f`` (B200/B300 ``tcgen05``)
    online-softmax pipelines, ``Tcgen05Spec`` Peled POR verification, and pure-NumPy float64 oracle.
    """

    head_dim: int = 128
    block_kv: int | None = None
    causal: bool = True
    window: int = 0
    softcap: float = 0.0
    alibi: bool = False
    alibi_scale: float = 1.0
    sink_logit: float | None = None
    score_mod: Any = None
    mask_mod: Any = None
    batched: bool = False
    block_mask: bool = False
    doc_mask: bool = False
    head_bias: bool = False
    fast_softmax: bool = False
    extra_pins: dict[str, Any] = field(default_factory=dict)
    name: str = ""

    def __post_init__(self) -> None:
        if self.head_dim not in (64, 128, 256):
            raise EmitError(
                "E-ATTN-VARIANT",
                f"AttentionVariant.head_dim={self.head_dim!r} is not supported by Tier-1 emitters",
                Where.here(),
                "use head_dim=64, 128, or 256 (sm_100f/sm_103f) for Tier-1 reuse, or sleek.dsl.external.ExternalKernel",
            )
        if self.block_kv is not None and self.block_kv not in (64, 128):
            raise EmitError(
                "E-ATTN-VARIANT",
                f"AttentionVariant.block_kv={self.block_kv!r} must be 64 or 128",
                Where.here(),
                "use block_kv=64 or 128 (or None to pick the target default)",
            )
        if int(self.window) < 0:
            raise EmitError(
                "E-ATTN-VARIANT",
                f"AttentionVariant.window={self.window!r} must be >= 0",
                Where.here(),
                "pass 0 for no sliding window or a positive integer window width",
            )
        if float(self.softcap) < 0.0:
            raise EmitError(
                "E-ATTN-VARIANT",
                f"AttentionVariant.softcap={self.softcap!r} must be >= 0.0",
                Where.here(),
                "pass 0.0 to disable softcap or a positive cap such as 50.0",
            )
        if float(self.alibi_scale) <= 0.0:
            raise EmitError(
                "E-ATTN-VARIANT",
                f"AttentionVariant.alibi_scale={self.alibi_scale!r} must be > 0.0",
                Where.here(),
                "pass a positive float such as 1.0",
            )
        if self.score_mod is not None:
            traced_sm = trace_score_mod(self.score_mod)
            object.__setattr__(self, "score_mod", traced_sm)
            from ._core.score_mod import uses_vars as _uv

            if "head_bias" in _uv(traced_sm):
                object.__setattr__(self, "head_bias", True)
        if self.mask_mod is not None:
            object.__setattr__(self, "mask_mod", trace_mask_mod(self.mask_mod))
            object.__setattr__(self, "block_mask", True)
        if self.doc_mask:
            object.__setattr__(self, "block_mask", True)

    def resolved_block_kv(self, target: str) -> int:
        if self.block_kv is not None:
            if target.startswith("sm_12") and self.head_dim == 128 and self.block_kv == 128:
                return 64
            return int(self.block_kv)
        return _default_block_kv(self.head_dim, target)

    def base_program_name(self, target: str) -> str:
        bc = self.resolved_block_kv(target)
        return _BASE_PROGRAM_FOR_TILE.get((self.head_dim, bc), f"attn_prefill_tc_gqa_b{bc}_d{self.head_dim}")

    def pins(self, target: str = "sm_100f") -> dict[str, Any]:
        """Return the exact Sleek plan pins encoding this variant (omitting inactive defaults)."""
        out: dict[str, Any] = {}
        if not self.causal:
            out["attn.causal"] = False
        if float(self.softcap) > 0.0:
            out["attn.softcap"] = float(self.softcap)
        if self.alibi:
            out["attn.alibi"] = True
            if float(self.alibi_scale) != 1.0:
                out["attn.alibi_scale"] = float(self.alibi_scale)
        if self.sink_logit is not None:
            out["attn.sink_logit"] = float(self.sink_logit)
        if self.score_mod is not None:
            out["attn.score_mod"] = self.score_mod.to_canonical_json()
        if self.batched:
            out["attn.batched_4d"] = True
        if self.block_mask:
            out["attn.block_mask"] = True
        if self.mask_mod is not None:
            out["attn.mask_mod"] = self.mask_mod.to_canonical_json()
        if self.doc_mask:
            out["attn.doc_mask"] = True
        if self.head_bias:
            out["attn.head_bias"] = True
        if self.fast_softmax and target.startswith(("sm_100", "sm_103")):
            out["attn.fast_softmax"] = True
        if self.extra_pins:
            out.update(self.extra_pins)
        return out

    def default_name(self) -> str:
        if self.name:
            return self.name
        parts = [f"attn_d{self.head_dim}"]
        if not self.causal:
            parts.append("full")
        if int(self.window) > 0:
            parts.append(f"w{int(self.window)}")
        if float(self.softcap) > 0.0:
            sc_s = str(int(self.softcap)) if float(self.softcap).is_integer() else str(self.softcap).replace(".", "p")
            parts.append(f"cap{sc_s}")
        if self.alibi:
            parts.append("alibi")
        if self.sink_logit is not None:
            parts.append("sink")
        if self.score_mod is not None:
            parts.append("smod")
        if self.batched:
            parts.append("b4d")
        if self.block_mask:
            parts.append("bmask")
        if self.doc_mask:
            parts.append("doc")
        if self.head_bias:
            parts.append("hbias")
        return "_".join(parts)

    def _uses_flex_abi(self) -> bool:
        return bool(self.batched or self.block_mask or self.doc_mask or self.head_bias)

    def program(
        self,
        *,
        name: str | None = None,
        target: str = "sm_100f",
        catalog: str | None = None,
    ):
        """Materialize a verified Sleek ``Program`` for ``target`` (``sm_120a``, ``sm_100f``, ``sm_103f``)."""
        from ._core.catalog import load_catalog

        bc = self.resolved_block_kv(target)
        if self.head_dim == 256:
            if target.startswith("sm_12"):
                raise EmitError(
                    "E-TARGET",
                    f"AttentionVariant(head_dim=256) requires datacenter Blackwell tcgen05, not {target}",
                    Where.here(),
                    "target sm_100f or sm_103f for head_dim=256 attention",
                )
            prog = _build_prefill_tc_program(
                name or self.default_name(),
                head_dim=256,
                block=bc,
                target=str(target),
                batched=self.batched,
                block_mask=self.block_mask,
                doc_mask=self.doc_mask,
                head_bias=self.head_bias,
            )
        elif self._uses_flex_abi():
            prog = _build_prefill_tc_program(
                name or self.default_name(),
                head_dim=self.head_dim,
                block=bc,
                target=str(target),
                batched=self.batched,
                block_mask=self.block_mask,
                doc_mask=self.doc_mask,
                head_bias=self.head_bias,
            )
        else:
            cat = load_catalog(catalog)
            base_name = self.base_program_name(target)
            prog = copy.copy(cat.program(base_name))
            prog.name = name or self.default_name()
            prog.target = str(target)
        g = prog.graph
        contracts = list(getattr(g, "contracts", ()) or ())
        if self.fast_softmax and "attn_fast_softmax" not in contracts:
            contracts.append("attn_fast_softmax")
        prog.graph = dataclasses.replace(g, name=prog.name, target=prog.target, contracts=tuple(contracts))
        pdict = self.pins(target)
        if pdict:
            prog.pin(pdict, f"AttentionVariant({prog.name})")
        return prog

    def compile(
        self,
        *,
        target: str | None = None,
        pins: dict[str, Any] | None = None,
        allow_spill: bool = False,
        fresh: bool = False,
        cache_dir: str | None = None,
    ):
        """Compile this attention variant on CPU into a directly callable ``CompiledAttention``."""
        import importlib

        _compile = importlib.import_module("sleek._compile").compile
        return _compile(
            self,
            target=target,
            pins=pins,
            allow_spill=allow_spill,
            fresh=fresh,
            cache_dir=cache_dir,
        )

    def oracle(
        self,
        q,
        k,
        v,
        *,
        h_q: int | None = None,
        h_kv: int | None = None,
        q_offset: int = 0,
        window: int | None = None,
        scale: float | None = None,
        block_mask: Any = None,
        doc_id: Any = None,
        head_bias: Any = None,
    ):
        """Pure-NumPy float64 reference oracle matching this variant's exact mathematical semantics."""
        from ._oracle.model_oracles import attention_prefill_oracle

        eff_win = int(self.window if window is None else window)
        return attention_prefill_oracle(
            q,
            k,
            v,
            h_q=h_q,
            h_kv=h_kv,
            head_dim=self.head_dim,
            q_offset=q_offset,
            window=eff_win,
            scale=scale,
            causal=self.causal,
            softcap=float(self.softcap),
            alibi=self.alibi,
            alibi_scale=float(self.alibi_scale),
            sink_logit=self.sink_logit,
            score_mod=self.score_mod,
            block_mask=block_mask,
            mask_mod=self.mask_mod,
            doc_id=doc_id,
            head_bias=head_bias,
        )

    def backward_module(
        self,
        *,
        target: str = "sm_100f",
        cta_group: int | None = None,
        q_stages: int | None = None,
        nondet_dq: bool = False,
        pack_factor: int = 0,
        use_spt: bool | None = None,
        persistent: bool | None = None,
        contracts: tuple[str, ...] = (),
        name: str | None = None,
    ):
        """Emit a Peled-POR-verified SM10x ``tcgen05`` backward CuTe DSL module for this variant.

        Returns ``(module_source, tcgen05_spec, plan)``.
        """
        from ._core.emit.sm10x.attn_bwd import emit_tcgen05_attn_bwd_module
        from ._core.ws.tcgen05_attn_bwd import ATTN_BWD_NONDET_CONTRACT

        eff_contracts = tuple(contracts)
        if nondet_dq and ATTN_BWD_NONDET_CONTRACT not in eff_contracts:
            eff_contracts = eff_contracts + (ATTN_BWD_NONDET_CONTRACT,)
        return emit_tcgen05_attn_bwd_module(
            head_dim=self.head_dim,
            cta_group=cta_group,
            q_stages=q_stages,
            nondet_dq=nondet_dq,
            pack_factor=pack_factor,
            use_spt=use_spt,
            causal=self.causal,
            softcap=float(self.softcap),
            alibi=self.alibi,
            alibi_scale=float(self.alibi_scale),
            sink_logit=self.sink_logit,
            score_mod=self.score_mod,
            block_mask=self.block_mask,
            mask_mod=self.mask_mod,
            doc_mask=self.doc_mask,
            head_bias=self.head_bias,
            persistent=persistent,
            contracts=eff_contracts,
            target=target,
            name=name or f"{self.default_name()}_bwd",
        )

    def backward_oracle(
        self,
        q,
        k,
        v,
        do,
        *,
        scale: float | None = None,
        window: int | None = None,
        block_mask: Any = None,
        doc_id: Any = None,
        head_bias: Any = None,
        lse=None,
        o=None,
    ):
        """Pure-NumPy float64 backward oracle returning ``(dq, dk, dv, delta)`` for 4-D ``(B, H, T, D)`` tensors."""
        from ._oracle.model_oracles import attn_bwd_gqa_f64

        eff_win = int(self.window if window is None else window)
        return attn_bwd_gqa_f64(
            q,
            k,
            v,
            do,
            scale=scale,
            causal=self.causal,
            window=eff_win,
            softcap=float(self.softcap),
            alibi=self.alibi,
            alibi_scale=float(self.alibi_scale),
            sink_logit=self.sink_logit,
            score_mod=self.score_mod,
            block_mask=block_mask,
            mask_mod=self.mask_mod,
            doc_id=doc_id,
            head_bias=head_bias,
            lse=lse,
            o=o,
        )


def attention_program(
    *,
    name: str | None = None,
    target: str = "sm_100f",
    head_dim: int = 128,
    block_kv: int | None = None,
    causal: bool = True,
    window: int = 0,
    softcap: float = 0.0,
    alibi: bool = False,
    alibi_scale: float = 1.0,
    sink_logit: float | None = None,
    score_mod: Any = None,
    fast_softmax: bool = False,
    extra_pins: dict[str, Any] | None = None,
):
    """One-call convenience constructor returning a Sleek ``Program`` for a Tier-1 attention variant."""
    var = AttentionVariant(
        head_dim=head_dim,
        block_kv=block_kv,
        causal=causal,
        window=window,
        softcap=softcap,
        alibi=alibi,
        alibi_scale=alibi_scale,
        sink_logit=sink_logit,
        score_mod=score_mod,
        fast_softmax=fast_softmax,
        extra_pins=dict(extra_pins or {}),
        name=name or "",
    )
    return var.program(name=name, target=target)


def attention_shape(
    *,
    seq: int = 512,
    kv_seq: int | None = None,
    heads: int = 8,
    kv_heads: int | None = None,
    head_dim: int = 128,
    q_offset: int = 0,
    window: int = 0,
    scale: float | None = None,
) -> tuple[dict[str, int], dict[str, int | float]]:
    """Build consistent ``(dims, scalars)`` dicts for Sleek prefill attention in one line."""
    tkv = int(seq if kv_seq is None else kv_seq)
    h_kv = int(heads if kv_heads is None else kv_heads)
    sc = float(1.0 / (head_dim ** 0.5)) if scale is None else float(scale)
    dims = {
        "R": int(seq),
        "TKV": tkv,
        "HQ": int(heads),
        "HQD": int(heads) * int(head_dim),
        "HKVD": h_kv * int(head_dim),
    }
    scalars: dict[str, int | float] = {
        "t_len": int(seq),
        "tkv": tkv,
        "h_q": int(heads),
        "h_kv": h_kv,
        "q_offset": int(q_offset),
        "window": int(window),
        "scale": sc,
    }
    return dims, scalars


__all__ = [
    "AttentionVariant",
    "BlockMask",
    "HEAD_BIAS",
    "ScoreCond",
    "ScoreExpr",
    "attention_program",
    "attention_shape",
    "causal_block_mask",
    "clamp",
    "create_block_mask",
    "document_block_mask",
    "exp2",
    "log2",
    "maximum",
    "minimum",
    "prefix_lm_block_mask",
    "sliding_window_block_mask",
    "strided_block_mask",
    "tanh",
    "trace_mask_mod",
    "where",
]
