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
from ._core.softmax_order import (
    FP8_P_BIAS_LOG2,
    FP8_P_BIAS_SCALE,
    SoftmaxOrder,
)

VALID_ATTN_PRECISIONS = ("bf16", "f16", "fp8_e4m3")
VALID_V_SCALE_GRANULARITIES = ("per_channel", "per_head", "per_tensor", "per_block")
ATTN_FP8_SHARED_V_SCALE_CONTRACT = "attn_fp8_shared_v_scale"
_CAUSAL_SHARED_V_GRANULARITIES = frozenset({"per_head", "per_tensor", "per_block"})


def validate_fp8_causal_scale_safety(
    *,
    precision: str = "bf16",
    causal: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_causal_scale_leak: bool = False,
    where: Where | None = None,
) -> None:
    """Enforce the FP8 causal V-scale leak safety invariant (``E-ATTN-CAUSAL-SCALE-LEAK``).

    When ``precision == 'fp8_e4m3'`` and ``causal=True`` with a V scale shared across key positions
    (``v_scale_granularity in ('per_head', 'per_tensor', 'per_block')``), future keys' magnitudes
    change the shared V quantization scale and leak information into earlier causal query rows.
    Refuses unless ``bf16_diagonal_band=True`` or explicit opt-in ``allow_causal_scale_leak=True``
    (``OPT_CONTRACT('attn_fp8_shared_v_scale')``).
    """
    w = where or Where.here()
    if precision not in VALID_ATTN_PRECISIONS:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported AttentionVariant.precision={precision!r}",
            w,
            f"use one of {VALID_ATTN_PRECISIONS}",
        )
    if v_scale_granularity not in VALID_V_SCALE_GRANULARITIES:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported AttentionVariant.v_scale_granularity={v_scale_granularity!r}",
            w,
            f"use one of {VALID_V_SCALE_GRANULARITIES}",
        )
    if (
        precision == "fp8_e4m3"
        and bool(causal)
        and v_scale_granularity in _CAUSAL_SHARED_V_GRANULARITIES
        and not bool(allow_causal_scale_leak)
    ):
        # bf16_diagonal_band=True ONLY eliminates causal leak for per_block (strictly-past blocks use
        # past-only scales); per_head / per_tensor scales span the entire sequence [0..TKV) including
        # strictly-past tiles, so they require explicit allow_causal_scale_leak=True regardless.
        if v_scale_granularity == "per_block" and bool(bf16_diagonal_band):
            return
        if v_scale_granularity in ("per_head", "per_tensor") and bool(bf16_diagonal_band):
            msg = (
                f"causal FP8 attention with v_scale_granularity={v_scale_granularity!r} and "
                "bf16_diagonal_band=True still leaks future-token magnitudes through the sequence-wide "
                "V scale applied to strictly-past blocks (bf16_diagonal_band only isolates per_block V scales)"
            )
            hint = (
                "use v_scale_granularity='per_block' with bf16_diagonal_band=True, "
                "v_scale_granularity='per_channel', set causal=False, or explicitly opt in with "
                f"allow_causal_scale_leak=True (OPT_CONTRACT({ATTN_FP8_SHARED_V_SCALE_CONTRACT!r}))"
            )
        else:
            msg = (
                f"causal FP8 attention with v_scale_granularity={v_scale_granularity!r} shares a V scale "
                "across future keys, leaking future-token magnitude information into earlier causal query rows"
            )
            hint = (
                "use v_scale_granularity='per_channel', set causal=False, "
                "use v_scale_granularity='per_block' with bf16_diagonal_band=True, "
                "or explicitly opt in with allow_causal_scale_leak=True "
                f"(OPT_CONTRACT({ATTN_FP8_SHARED_V_SCALE_CONTRACT!r}))"
            )
        raise EmitError("E-ATTN-CAUSAL-SCALE-LEAK", msg, w, hint)


def _fp8_causal_safety_status(
    *,
    causal: bool,
    v_scale_granularity: str,
    bf16_diagonal_band: bool,
    allow_causal_scale_leak: bool,
) -> str:
    if not causal:
        return "safe (bidirectional: no causal future-key boundary)"
    if v_scale_granularity == "per_channel":
        return "safe (per_channel V scales: zero cross-key scale coupling)"
    if v_scale_granularity == "per_block" and bf16_diagonal_band:
        return "safe (per_block + bf16_diagonal_band=True: diagonal tiles in BF16, zero future-key leak)"
    if allow_causal_scale_leak:
        return f"OPT_CONTRACT({ATTN_FP8_SHARED_V_SCALE_CONTRACT!r}): explicit causal scale-leak opt-in"
    return "unsafe (refused)"
from ._core.score_mod import (
    BATCH,
    HEAD_BIAS,
    ScoreCond,
    ScoreExpr,
    clamp,
    exp2,
    format_score_cond,
    format_score_expr,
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
    if target.startswith(("sm_100", "sm_103", "sm_107")):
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
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    precision: str = "bf16",
):
    """Build a standalone data-flow prefill attention Program (used for D=256, F16, or FlexAttention variants)."""
    import inspect as _inspect
    import math
    from ._core.base import dt
    from ._core.lang import BF16, F16, F32, I32, U8, ex, round_to
    from ._core.mathform import dims, kernel
    from ._core.softmax_order import SoftmaxOrder

    is_f16 = precision == "f16"
    QKV_T = F16 if is_f16 else BF16
    p_dt = dt.f16 if is_f16 else dt.bf16

    T, TKV, HQ, HKV, D = dims(T=None, TKV=None, HQ=None, HKV=None, D=head_dim)
    BMQ, MKV, BDOC, TDOC, BKM, TKM, SB_LEN = dims(
        BMQ=None, MKV=None, BDOC=None, TDOC=None, BKM=None, TKM=None, SB_LEN=None,
    )
    order = SoftmaxOrder(block=block)

    def f(q, k, v, q_offset, window, scale, *_extra):
        s = q @ k.T
        sm = ex.where(ex.causal_mask(s, q_offset, window), s * scale, -math.inf)
        p, lse = ex.row_softmax(sm, order=order, return_lse=True)
        o = round_to(p, p_dt) @ v
        return {"o": QKV_T(o), "lse": F32(lse)}

    ann: dict[str, Any] = {
        "q": QKV_T[T, HQ, D],
        "k": QKV_T[TKV, HKV, D],
        "v": QKV_T[TKV, HKV, D],
        "q_offset": I32.scalar,
        "window": I32.scalar,
        "scale": F32.scalar,
    }
    if block_mask:
        ann["kv_num_blocks"] = I32[BMQ]
        ann["kv_indices"] = I32[BMQ, MKV]
    if doc_mask:
        ann["doc_id"] = I32[BDOC, TDOC]
    if key_mask:
        ann["key_mask"] = U8[BKM, TKM]
    if head_bias:
        ann["head_bias"] = F32[HQ]
    if score_bias:
        ann["score_bias"] = F32[SB_LEN]
    if batched:
        ann["batch_size"] = I32.scalar
    if block_mask:
        ann["bm_b_stride"] = I32.scalar
        ann["bm_h_stride"] = I32.scalar
        ann["n_q_blocks"] = I32.scalar
    if score_bias:
        ann["sb_b_div"] = I32.scalar
        ann["sb_b_stride"] = I32.scalar
        ann["sb_h_stride"] = I32.scalar
        ann["sb_q_stride"] = I32.scalar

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
    key_mask: bool = False
    head_bias: bool = False
    score_bias: bool = False
    score_bias_grad: bool = False
    fast_softmax: bool = False
    extra_pins: dict[str, Any] = field(default_factory=dict)
    name: str = ""
    precision: str = "bf16"
    v_scale_granularity: str = "per_channel"
    bf16_diagonal_band: bool = False
    allow_causal_scale_leak: bool = False

    def __post_init__(self) -> None:
        validate_fp8_causal_scale_safety(
            precision=self.precision,
            causal=self.causal,
            v_scale_granularity=self.v_scale_granularity,
            bf16_diagonal_band=self.bf16_diagonal_band,
            allow_causal_scale_leak=self.allow_causal_scale_leak,
        )
        if self.precision == "fp8_e4m3":
            if self.head_dim not in (64, 128):
                raise EmitError(
                    "E-ATTN-VARIANT",
                    f"AttentionVariant(precision='fp8_e4m3', head_dim={self.head_dim!r}) only supports head_dim in (64, 128)",
                    Where.here(),
                    "use head_dim=64 or 128 for FP8 E4M3 attention",
                )
            unsupported_fp8: list[str] = []
            if float(self.softcap) > 0.0:
                unsupported_fp8.append("softcap")
            if self.alibi:
                unsupported_fp8.append("alibi")
            if int(self.window) > 0:
                unsupported_fp8.append("window")
            if self.sink_logit is not None:
                unsupported_fp8.append("sink_logit")
            if self.score_mod is not None:
                unsupported_fp8.append("score_mod")
            if self.mask_mod is not None:
                unsupported_fp8.append("mask_mod")
            if self.block_mask:
                unsupported_fp8.append("block_mask")
            if self.doc_mask:
                unsupported_fp8.append("doc_mask")
            if self.key_mask:
                unsupported_fp8.append("key_mask")
            if self.head_bias:
                unsupported_fp8.append("head_bias")
            if self.score_bias:
                unsupported_fp8.append("score_bias")
            if self.score_bias_grad:
                unsupported_fp8.append("score_bias_grad")
            if unsupported_fp8:
                raise EmitError(
                    "E-ATTN-VARIANT",
                    f"AttentionVariant(precision='fp8_e4m3') does not support {', '.join(unsupported_fp8)}",
                    Where.here(),
                    "use precision='bf16' for custom score_mod/mask_mod/softcap/alibi/window/sinks/biases",
                )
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
        if self.score_bias_grad and not self.score_bias:
            raise EmitError(
                "E-ATTN-VARIANT",
                "AttentionVariant.score_bias_grad=True requires score_bias=True",
                Where.here(),
                "pass score_bias=True alongside score_bias_grad=True",
            )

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
        if self.key_mask:
            out["attn.key_mask"] = True
        if self.head_bias:
            out["attn.head_bias"] = True
        if self.score_bias:
            out["attn.score_bias"] = True
        if self.fast_softmax and target.startswith(("sm_100", "sm_103", "sm_107")):
            out["attn.fast_softmax"] = True
        if self.precision == "fp8_e4m3":
            out["attn.precision"] = self.precision
            out["attn.v_scale_granularity"] = self.v_scale_granularity
            if self.bf16_diagonal_band:
                out["attn.bf16_diagonal_band"] = True
            if self.allow_causal_scale_leak:
                out["attn.allow_causal_scale_leak"] = True
        elif self.precision == "f16" and target.startswith(("sm_100", "sm_103", "sm_107")) and self.head_dim <= 128:
            out["tcgen05.attn_ring_pipeline"] = True
        if self.extra_pins:
            out.update(self.extra_pins)
        return out

    def default_name(self) -> str:
        if self.name:
            return self.name
        parts = [f"attn_d{self.head_dim}"]
        if self.precision == "fp8_e4m3":
            parts.append("fp8")
        elif self.precision == "f16":
            parts.append("f16")
        if self.bf16_diagonal_band:
            parts.append("bf16diag")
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
        if self.key_mask:
            parts.append("kmask")
        if self.head_bias:
            parts.append("hbias")
        if self.score_bias:
            parts.append("sbias")
        if self.score_bias_grad:
            parts.append("sbgrad")
        return "_".join(parts)

    def _uses_flex_abi(self) -> bool:
        return bool(
            self.batched or self.block_mask or self.doc_mask or self.key_mask
            or self.head_bias or self.score_bias
        )

    def program(
        self,
        *,
        name: str | None = None,
        target: str = "sm_100f",
        catalog: str | None = None,
    ):
        """Materialize a verified Sleek ``Program`` for ``target`` (``sm_120a``, ``sm_100f``, ``sm_103f``)."""
        if self.precision == "fp8_e4m3":
            raise EmitError(
                "E-ATTN-VARIANT",
                "AttentionVariant(precision='fp8_e4m3').program() is not materialized through the BF16 DSL PlanSchema; "
                "FP8 E4M3 attention compiles via Layer-2 CuTe AOT kernels",
                Where.here(),
                "call sleek.attention(q_fp8, k_fp8, v_fp8, variant=variant, ...) or precompile via "
                "sleek.dsl.precompile_fp8_attention_kernels(...)",
            )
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
                key_mask=self.key_mask,
                head_bias=self.head_bias,
                score_bias=self.score_bias,
                precision=self.precision,
            )
        elif self._uses_flex_abi() or self.precision == "f16":
            prog = _build_prefill_tc_program(
                name or self.default_name(),
                head_dim=self.head_dim,
                block=bc,
                target=str(target),
                batched=self.batched,
                block_mask=self.block_mask,
                doc_mask=self.doc_mask,
                key_mask=self.key_mask,
                head_bias=self.head_bias,
                score_bias=self.score_bias,
                precision=self.precision,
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
        domains = tuple(getattr(g, "domains", ()) or ())
        if self.precision == "f16":
            domains = tuple(kv for kv in domains if kv[0] != "attn.qkv_dtype") + (("attn.qkv_dtype", "float16"),)
        prog.graph = dataclasses.replace(
            g, name=prog.name, target=prog.target, contracts=tuple(contracts), domains=domains
        )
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

    def explain(
        self,
        *,
        target: str = "sm_100f",
        block_mask: Any = None,
        nondet_dq: bool = False,
    ) -> str:
        """Render a clear, inspectable explanation of score/mask algebra, symbolic backward derivative,
        target schedule, ``BlockMask`` sparsity, and empty-row / preflight guarantees."""
        if self.precision == "fp8_e4m3":
            is_sm12 = str(target).startswith("sm_12")
            bm = 64 if is_sm12 else 128
            bs = 64 if is_sm12 else int(self.block_kv or 128)
            sm_order = SoftmaxOrder(block=bs, p_round="e4m3")
            safety_s = _fp8_causal_safety_status(
                causal=self.causal,
                v_scale_granularity=self.v_scale_granularity,
                bf16_diagonal_band=self.bf16_diagonal_band,
                allow_causal_scale_leak=self.allow_causal_scale_leak,
            )
            if is_sm12:
                sched_label = (
                    "sm_12x Layer-2 CuTe AOT warp-MMA mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "(128 threads, 4 warps)"
                )
            else:
                from ._core.emit.sm10x.attn.fp8 import fp8_attn_tcgen05_smem_bytes

                use_diag = bool(self.bf16_diagonal_band and self.causal)
                two_o_buf = (self.v_scale_granularity == "per_block") or use_diag
                tmem_cols = 512 if (two_o_buf and self.head_dim == 128) else 256
                smem_bytes = fp8_attn_tcgen05_smem_bytes(
                    head_dim=self.head_dim,
                    kv_stages=4,
                    bf16_diagonal_band=use_diag,
                )
                sched_label = (
                    f"sm_10x Layer-2 CuTe AOT tcgen05.mma.cta_group::1.kind::f8f6f4 FA4 "
                    f"(192 threads, {tmem_cols} TMEM cols, "
                    f"tP=32 cols E4M3, smem={smem_bytes} B)"
                )
            mask_s = "causal (k_pos <= q_pos)" if self.causal else "bidirectional (all valid k_pos)"
            if self.bf16_diagonal_band:
                mask_s += " ; bf16_diagonal_band (diagonal tiles evaluated in BF16)"
            lines = [
                f"Attention: {self.default_name()}  [target={target}, layout={'4-D (B,H,T,D)' if self.batched else '3-D (T,H,D)'}]",
                "  precision     : fp8_e4m3 (E4M3FN Q/K/V, BF16 out, FP32 LSE)",
                f"  softmax order : {sm_order.canonical_text()}  (2^{int(FP8_P_BIAS_LOG2)}={FP8_P_BIAS_SCALE:g} P bias)",
                f"  v_scale       : {self.v_scale_granularity}",
                f"  causal safety : {safety_s}",
                f"  schedule      : {sched_label}",
                f"  physical tiles: Br={bm}, Bc={bs}, D={self.head_dim}",
                f"  masking       : {mask_s}",
                "  empty rows    : guaranteed finite O = 0.0, LSE = -inf (zero NaN)",
                "  preflight     : enforced 0 B local-memory stack + sleek-ptx fence_lint + uncapped Peled-POR",
            ]
            return "\n".join(lines)

        from ._core.plan.core import make_plan

        prog = self.program(target=target)
        plan = make_plan(prog)
        br, bc, bd = plan["attn.tile_qkv"]
        is_tc = str(plan.get("mma_op", "")).startswith("tcgen05.")
        is_ring = bool(plan.get("tcgen05.attn_ring_pipeline", False))
        cta_group = int(plan.get("tcgen05.attn_cta_group", 1)) if is_tc else 1
        q_blk = (512 if cta_group == 2 else 256) if (is_tc and is_ring) else int(br)
        kv_blk = int(bc)
        sched_label = (
            f"tcgen05 unified-ring ({cta_group}-CTA, {plan['threads']} threads, kv_stages={plan.get('tcgen05.kv_stages', 3)})"
            if (is_tc and is_ring) else (
                f"tcgen05 1-q-stage ({plan['threads']} threads)"
                if is_tc else
                f"sm_12x warp-MMA ({plan['threads']} threads, 4 warps)"
            )
        )

        # Build human-readable score pipeline & symbolic derivative d(f)/d(score)
        score_steps: list[str] = ["s = (Q @ K^T) * scale"]
        deriv_terms: list[str] = []
        if self.score_bias:
            score_steps.append("s = s + score_bias[b // sb_b_div, h, q, k]  (broadcast zero-copy)")
        if float(self.softcap) > 0.0:
            cap_s = f"{float(self.softcap):g}"
            score_steps.append(f"s = {cap_s} * tanh(s / {cap_s})")
            deriv_terms.append(f"(1 - tanh(s / {cap_s})^2)")
        if self.alibi:
            sc_s = f"{float(self.alibi_scale):g} * " if float(self.alibi_scale) != 1.0 else ""
            score_steps.append(f"s = s - {sc_s}2^(-8*(h+1)/H_q) * |q_pos - k_pos|")
        if self.score_mod is not None:
            from ._core.score_mod import shared_score_subexprs, simplify_score_expr

            sm_opt, sm_rules = simplify_score_expr(self.score_mod)
            raw_sm_s = format_score_expr(self.score_mod)
            opt_sm_s = format_score_expr(sm_opt)
            if sm_rules and opt_sm_s != raw_sm_s:
                score_steps.append(f"s = {opt_sm_s}  [simplified from {raw_sm_s}: {', '.join(sm_rules)}]")
            else:
                score_steps.append(f"s = {opt_sm_s}")
            raw_diff = sm_opt.diff_score()
            diff_expr, diff_rules = simplify_score_expr(raw_diff)
            diff_str = format_score_expr(diff_expr)
            if diff_str != "1.0":
                shared = shared_score_subexprs(sm_opt, diff_expr)
                notes: list[str] = []
                if diff_rules and format_score_expr(raw_diff) != diff_str:
                    notes.append(f"simplified: {', '.join(diff_rules)}")
                if shared:
                    notes.append(f"CSE shared: {', '.join(shared)}")
                suffix = f"  [{'; '.join(notes)}]" if notes else ""
                deriv_terms.append(f"({diff_str}){suffix}")
        if self.sink_logit is not None:
            score_steps.append(f"denom += exp({float(self.sink_logit):g} - max)  (virtual sink)")
        deriv_str = " * ".join(deriv_terms) if deriv_terms else "1.0  (pure additive / identity derivative)"

        # Masking semantics
        mask_parts: list[str] = []
        if self.mask_mod is not None:
            mask_parts.append(f"mask_mod: {format_score_cond(self.mask_mod)}")
        elif self.causal:
            mask_parts.append("causal (k_pos <= q_pos)")
        else:
            mask_parts.append("bidirectional (all valid k_pos)")
        if int(self.window) > 0:
            mask_parts.append(f"window={int(self.window)} (k_pos >= q_pos - {int(self.window) - 1})")
        if self.doc_mask:
            mask_parts.append("doc_mask (doc_id[b, q] == doc_id[b, k])")
        if self.key_mask:
            mask_parts.append("key_mask (key_mask[b, k] != 0, zero-copy uint8)")
        if self.block_mask:
            mask_parts.append("CSR BlockMask O(1) tile skip + branchless FULL fast path")

        lines = [
            f"Attention: {self.default_name()}  [target={target}, layout={'4-D (B,H,T,D)' if self.batched else '3-D (T,H,D)'}]",
            *(["  precision     : f16 (FP16 Q/K/V/O, FP32 accumulators & online softmax)"] if self.precision == "f16" else []),
            f"  schedule      : {sched_label}",
            f"  physical tiles: Br={q_blk}, Bc={kv_blk}, D={bd}  (plan_hash={plan.hash()[:12]})",
            f"  score pipeline: {' -> '.join(score_steps)}",
            f"  d(f)/d(score) : {deriv_str}",
            f"  masking       : {' ; '.join(mask_parts)}",
            "  empty rows    : guaranteed finite O = 0.0, LSE = -inf, dQ = dK = dV = 0.0 (zero NaN)",
        ]
        if self.score_bias_grad:
            lines.append("  dBias backward: fused FP32 L2 atomic (red.global.add.f32), +0.0 MiB extra VRAM")
        if block_mask is not None:
            bm_ad = block_mask.adapt(q_blk, kv_blk)
            total_blk = int(bm_ad.block_state.size)
            active_blk = int((bm_ad.block_state > 0).sum())
            full_blk = int((bm_ad.block_state == 2).sum())
            skip_pct = bm_ad.sparsity * 100.0
            full_pct = bm_ad.full_fraction * 100.0
            flop_mult = (float(total_blk) / float(active_blk)) if active_blk > 0 else float("inf")
            lines.append(
                f"  block mask    : {active_blk}/{total_blk} tiles active ({skip_pct:.1f}% skipped, "
                f"{full_pct:.1f}% FULL branchless fast-path, {flop_mult:.2f}x theoretical FLOP reduction)"
            )
        bwd_mode = "nondet_red (OPT_CONTRACT)" if nondet_dq else "deterministic (semaphore-ordered)"
        if target.startswith("sm_12"):
            bwd_tile = "Br=32/Bc=32" if self.head_dim == 256 else "Br=64/Bc=64"
            lines.append(
                f"  backward      : 3-kernel sm_12x warp-MMA 5-MMA ({bwd_mode}, {bwd_tile}, symbolic diff_score())"
            )
        else:
            lines.append(f"  backward      : 3-kernel tcgen05 5-MMA ({bwd_mode}, symbolic diff_score())")
        if self.score_bias_grad:
            lines.append(
                "  dBias grad    : fused zero-copy FP32 L2 red.global.add across sb_b_div (dQ/dK/dV bit-deterministic)"
            )
        lines.append("  preflight     : enforced 0 B local-memory stack + sleek-ptx fence_lint on compile()")
        return "\n".join(lines)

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
        key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        q_scale: Any = None,
        k_scale: Any = None,
        v_scale: Any = None,
        v_bf16: Any = None,
        target: str | None = None,
        block_q: int | None = None,
        block_kv: int | None = None,
    ):
        """Pure-NumPy float64 reference oracle matching this variant's exact mathematical semantics."""
        if self.precision == "fp8_e4m3":
            is_sm10 = bool(target is not None and str(target).startswith(("sm_100", "sm_103", "sm_107")))
            default_blk = 128 if is_sm10 else 64
            eff_bq = int(block_q if block_q is not None else default_blk)
            eff_bkv = int(block_kv if block_kv is not None else (self.block_kv if self.block_kv is not None else default_blk))
            return fp8_attention_oracle_f64(
                q,
                k,
                v,
                q_scale=q_scale,
                k_scale=k_scale,
                v_scale=v_scale,
                sm_scale=scale,
                causal=self.causal,
                p_round="e4m3",
                v_scale_granularity=self.v_scale_granularity,
                bf16_diagonal_band=self.bf16_diagonal_band,
                v_bf16=v_bf16,
                block_q=eff_bq,
                block_kv=eff_bkv,
                q_offset=q_offset,
            )
        from ._oracle.graph_interp import attention_prefill_oracle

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
            key_mask=key_mask,
            head_bias=head_bias,
            score_bias=score_bias,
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
        score_bias_grad: bool | None = None,
        use_pdl: bool = False,
        contracts: tuple[str, ...] = (),
        name: str | None = None,
    ):
        """Emit a verified Blackwell backward CuTe DSL module for this variant (``sm_10x`` ``tcgen05`` or ``sm_12x`` warp-MMA).

        Returns ``(module_source, tcgen05_spec_or_none, plan)``.
        """
        if self.precision == "fp8_e4m3":
            raise EmitError(
                "E-ATTN-VARIANT",
                "AttentionVariant(precision='fp8_e4m3').backward_module() is not yet supported (forward-only)",
                Where.here(),
                "use precision='bf16' for Blackwell attention backward",
            )
        eff_sbg = self.score_bias_grad if score_bias_grad is None else bool(score_bias_grad)
        qkv_dtype = "float16" if self.precision == "f16" else "bfloat16"
        if str(target).startswith("sm_12"):
            from ._core.emit.sm12x.attn_bwd import emit_sm12x_attn_bwd_module

            return emit_sm12x_attn_bwd_module(
                head_dim=self.head_dim,
                nondet_dq=nondet_dq,
                causal=self.causal,
                window=int(self.window),
                softcap=float(self.softcap),
                alibi=self.alibi,
                alibi_scale=float(self.alibi_scale),
                score_mod=self.score_mod,
                block_mask=self.block_mask,
                mask_mod=self.mask_mod,
                doc_mask=self.doc_mask,
                key_mask=self.key_mask,
                head_bias=self.head_bias,
                score_bias=self.score_bias,
                score_bias_grad=eff_sbg,
                qkv_dtype=qkv_dtype,
                target=str(target),
                name=name or f"{self.default_name()}_bwd",
            )
        if int(self.window) > 0 and not self.block_mask:
            raise EmitError(
                "E-ATTN-VARIANT",
                f"AttentionVariant(window={int(self.window)}) backward on {target} requires block_mask=True "
                "(tcgen05 backward does not support raw window without a BlockMask)",
                Where.here(),
                "use sliding_window_block_mask(...) or mask_mod with block_mask=True for sm_100*/sm_103* sliding-window backward",
            )
        from ._core.ws.tcgen05_attn_bwd import ATTN_BWD_NONDET_CONTRACT

        eff_contracts = tuple(contracts)
        if nondet_dq and ATTN_BWD_NONDET_CONTRACT not in eff_contracts:
            eff_contracts = eff_contracts + (ATTN_BWD_NONDET_CONTRACT,)
        if self.precision == "f16":
            from ._core.emit.sm10x.attn_bwd.d256 import emit_bwd_d256_kernel
            from ._core.emit.sm10x.attn_bwd.kernel import emit_bwd_kernel
            from ._core.emit.sm12x.gemm import HEADER, _W
            from ._core.plan.attn_bwd import plan_attn_bwd
            from ._core.score_mod import trace_mask_mod as _tmm, trace_score_mod as _tsm
            from ._core.ws.tcgen05_attn_bwd import (
                attn_bwd_default_stages,
                build_tcgen05_attn_bwd_spec,
            )

            d_val = int(self.head_dim)
            eff_cg = (2 if d_val == 128 else 1) if cta_group is None else int(cta_group)
            eff_qs = int(attn_bwd_default_stages(d_val, cta_group=eff_cg)[0] if q_stages is None else q_stages)
            kname = name or f"{self.default_name()}_bwd"
            plan = plan_attn_bwd(
                d_val,
                target=target,
                cta_group=eff_cg,
                q_stages=eff_qs,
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
                key_mask=self.key_mask,
                head_bias=self.head_bias,
                score_bias=self.score_bias,
                score_bias_grad=eff_sbg,
                contracts=eff_contracts,
                name=kname,
            )
            sm_expr = _tsm(self.score_mod) if self.score_mod is not None else None
            mm_cond = _tmm(self.mask_mod) if self.mask_mod is not None else None
            use_bm = bool(self.block_mask or (mm_cond is not None) or self.doc_mask)
            eff_spt = True if use_spt is None else bool(use_spt)
            if use_bm and (not nondet_dq):
                eff_spt = False
            has_sb = bool(self.score_bias) or bool(eff_sbg)
            has_sm = (
                (float(self.softcap) > 0.0) or bool(self.alibi) or (sm_expr is not None)
                or (mm_cond is not None) or bool(self.key_mask) or bool(self.head_bias) or has_sb
            )
            eff_pers = bool(False if persistent is None else persistent)
            tc_spec = build_tcgen05_attn_bwd_spec(
                head_dim=d_val,
                cta_group=eff_cg,
                q_stages=eff_qs,
                nondet_dq=bool(nondet_dq),
                has_score_mod=has_sm,
                has_score_bias=has_sb,
                persistent=eff_pers,
                target=target,
            )
            tc_spec.verify(allow_racy=False, stage_cap=None)
            w = _W()
            w(HEADER.format(
                gen="sleek.dsl.tcgen05_attn_bwd v2",
                name=kname,
                phash=plan.hash(),
                nhash=plan.numeric_hash(),
            ).rstrip())
            w("import cutlass")
            w("import cutlass.cute as cute")
            w("import cuda.bindings.driver as cuda")
            w("")
            if d_val == 256:
                emit_bwd_d256_kernel(
                    w,
                    nondet_dq=bool(nondet_dq),
                    use_spt=eff_spt,
                    allow_racy=False,
                    tc_spec=tc_spec,
                    pack_factor=int(pack_factor),
                    causal=self.causal,
                    softcap=float(self.softcap),
                    alibi=self.alibi,
                    alibi_scale=float(self.alibi_scale),
                    score_mod=sm_expr,
                    block_mask=use_bm,
                    mask_mod=mm_cond,
                    doc_mask=self.doc_mask,
                    key_mask=self.key_mask,
                    head_bias=self.head_bias,
                    score_bias=self.score_bias,
                    score_bias_grad=eff_sbg,
                    qkv_dtype="float16",
                )
            else:
                emit_bwd_kernel(
                    w,
                    head_dim=d_val,
                    cta_group=eff_cg,
                    q_stages=eff_qs,
                    nondet_dq=bool(nondet_dq),
                    pack_factor=int(pack_factor),
                    pack_gqa_5d=False,
                    use_spt=eff_spt,
                    allow_racy=False,
                    tc_spec=tc_spec,
                    causal=self.causal,
                    softcap=float(self.softcap),
                    alibi=self.alibi,
                    alibi_scale=float(self.alibi_scale),
                    score_mod=sm_expr,
                    block_mask=use_bm,
                    mask_mod=mm_cond,
                    doc_mask=self.doc_mask,
                    key_mask=self.key_mask,
                    head_bias=self.head_bias,
                    score_bias=self.score_bias,
                    score_bias_grad=eff_sbg,
                    persistent=eff_pers,
                    use_pdl=bool(use_pdl),
                    qkv_dtype="float16",
                )
            return w.text(), tc_spec, plan
        from ._core.emit.sm10x.attn_bwd import emit_tcgen05_attn_bwd_module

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
            key_mask=self.key_mask,
            head_bias=self.head_bias,
            score_bias=self.score_bias,
            score_bias_grad=eff_sbg,
            persistent=persistent,
            use_pdl=bool(use_pdl),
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
        key_mask: Any = None,
        head_bias: Any = None,
        score_bias: Any = None,
        return_d_score_bias: bool = False,
        lse=None,
        o=None,
    ):
        """Pure-NumPy float64 backward oracle returning ``(dq, dk, dv, delta)`` (or ``+ d_score_bias``)."""
        from ._oracle.graph_interp import attn_bwd_gqa_f64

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
            key_mask=key_mask,
            head_bias=head_bias,
            score_bias=score_bias,
            return_d_score_bias=return_d_score_bias,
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
    mask_mod: Any = None,
    batched: bool = False,
    block_mask: bool = False,
    doc_mask: bool = False,
    key_mask: bool = False,
    head_bias: bool = False,
    score_bias: bool = False,
    score_bias_grad: bool = False,
    fast_softmax: bool = False,
    precision: str = "bf16",
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_causal_scale_leak: bool = False,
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
        mask_mod=mask_mod,
        batched=batched,
        block_mask=block_mask,
        doc_mask=doc_mask,
        key_mask=key_mask,
        head_bias=head_bias,
        score_bias=score_bias,
        score_bias_grad=score_bias_grad,
        fast_softmax=fast_softmax,
        precision=precision,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
        allow_causal_scale_leak=allow_causal_scale_leak,
        extra_pins=dict(extra_pins or {}),
        name=name or "",
    )
    return var.program(name=name, target=target)


# ---------------------------------------------------------------------------
# Pure-NumPy float64 bound-mode FP8 (E4M3FN) attention oracle (lazily imported
# so importing ``sleek.dsl.attention`` stays 100% Python-stdlib-only)
# ---------------------------------------------------------------------------


def _get_e4m3fn_tables() -> Any:
    from ._oracle.fp8_attention import _get_e4m3fn_tables as _impl

    return _impl()


def _quantize_e4m3fn_f64(x_f64: Any) -> Any:
    from ._oracle.fp8_attention import _quantize_e4m3fn_f64 as _impl

    return _impl(x_f64)


def fp8_attention_oracle_f64(*args: Any, **kwargs: Any) -> Any:
    from ._oracle.fp8_attention import fp8_attention_oracle_f64 as _impl

    return _impl(*args, **kwargs)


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
    "ATTN_FP8_SHARED_V_SCALE_CONTRACT",
    "AttentionVariant",
    "BATCH",
    "BlockMask",
    "HEAD_BIAS",
    "ScoreCond",
    "ScoreExpr",
    "VALID_ATTN_PRECISIONS",
    "VALID_V_SCALE_GRANULARITIES",
    "attention_program",
    "attention_shape",
    "causal_block_mask",
    "clamp",
    "create_block_mask",
    "document_block_mask",
    "exp2",
    "format_score_cond",
    "format_score_expr",
    "fp8_attention_oracle_f64",
    "log2",
    "maximum",
    "minimum",
    "prefix_lm_block_mask",
    "sliding_window_block_mask",
    "strided_block_mask",
    "tanh",
    "trace_mask_mod",
    "validate_fp8_causal_scale_safety",
    "where",
]
