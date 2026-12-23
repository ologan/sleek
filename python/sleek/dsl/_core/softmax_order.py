# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declared online-softmax floating-point order (``SoftmaxOrder``) and shared PTX-exact emitters.

Pure Python (standard library only; Layer L0).

``SoftmaxOrder`` is part of a tensor-core attention program's ``program.core`` hash
and is printed by ``explain()``. Two realizations on different architectures
(e.g. SM120 warp-MMA and SM100/SM103 ``tcgen05``) that share a ``SoftmaxOrder`` execute
the exact same floating-point rounding and reduction order, so any difference in
output bits is attributable either to the declared order or to hardware ``ex2``/``lg2``
approximation tables (never silent ``ptxas`` FMA contraction or reduction drift).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import EmitError, Where

VALID_BLOCKS = (32, 64, 128)
VALID_ROW_SUMS = ("thread_chain+quad", "linear", "f32x2_quad")
VALID_RESCALES = ("every_block", "skip_unit", "threshold", "rescale_skip")
VALID_EXPS = ("hardware", "fma_emu_4", "fma_emu_3", "fma_emu_f32x2", "fma_emu_f32x2_25", "fma_emu_f32x2_fast")
VALID_P_ROUNDS = ("bf16", "f16", "e4m3")
VALID_SCALES = ("scores", "exponent", "fused_fma")
VALID_FINISHES = ("rcp_rn_mul", "div_rn", "rcp_approx_mul")
VALID_FMA_SITE_NAMES = ("denom_update",)

LOG2_E_F32 = 1.4426950408889634
LN2_F32 = 0.6931471805599453
FP8_P_BIAS_LOG2 = 8.0
FP8_P_BIAS_SCALE = 256.0
THRESHOLD_RESCALE_DELTA = 0.25
RESCALE_SKIP_DELTA = 8.0

# Degree-4 c0-pinned minimax polynomial for 2^f on f in [-0.5, +0.5] with magic-bias range reduction.
# Exact P(0.0) == 1.0, exact 2^n for integer n in [-126, 127], exact +0.0 for x < -126.0,
# NaN-propagating, and max relative error 2.873e-6 <= 5e-6 across [-126.0, +127.0] in FP32 Horner FMA.
EX2_EMU_MAGIC_BIAS_HEX = "0x4b40007f"  # 12583039.0 = 1.5 * 2^23 + 127
EX2_EMU_FLOOR_HEX = "0xc2fc0000"       # -126.0f
EX2_EMU_COEFFS_HEX: tuple[str, str, str, str, str] = (
    "0x3f800000",  # c0 = 1.0
    "0x3f317095",  # c1 = 0.6931241155
    "0x3e7601c1",  # c2 = 0.2402410656
    "0x3d64fe8f",  # c3 = 0.05590682849
    "0x3c1d003d",  # c4 = 0.009582576342
)

# Degree-3 c0-pinned minimax polynomial for 2^f on f in [-0.5, +0.5] (packed f32x2 Horner FMA).
# Exact P(0.0) == 1.0, exact 2^n for integer n in [-126, 127], exact +0.0 for x < -126.0,
# NaN-propagating, and max relative error 1.023e-4 <= 1.2e-4 across [-126.0, +127.0].
EX2_EMU_DEG3_COEFFS_HEX: tuple[str, str, str, str] = (
    "0x3f800000",  # c0 = 1.0
    "0x3f317af9",  # c1 = 0.6932826638
    "0x3e780521",  # c2 = 0.2422070652
    "0x3d614f47",  # c3 = 0.0550072454
)

# Clean-room [0, 1) endpoint-pinned Remez cubic for 2^f with floor range reduction
# (add.rm.ftz.f32x2 + sub.rn.ftz.f32x2 + Horner + shl.b32/add.s32 exponent shift; zero setp/selp/FMUL2).
# Fitted via scripts/fit_exp2_poly.py: P(0)=1.0, P(1)=2.0 exact, max rel err 1.031e-4 <= 1.2e-4 on [-126, 127].
EX2_EMU_FLOOR01_BIAS_HEX = "0x4b400000"  # 12582912.0 = 1.5 * 2^23
EX2_EMU_CLAMP01_HEX = "0xc2fe0000"       # -127.0f
EX2_EMU_DEG3_01_COEFFS_HEX: tuple[str, str, str, str] = (
    "0x3f800000",  # c0 = 1.0
    "0x3f320755",  # c1 = 0.695424378
    "0x3e67bd33",  # c2 = 0.226307675
    "0x3da04af5",  # c3 = 0.0782679692
)


def is_ex2_emu_col(exp_mode: str, col_idx: int, *, block: int = 128) -> bool:
    """Return True iff column ``col_idx`` uses FMA-emulated exp2 under ``exp_mode``.

    - ``fma_emu_4``: 25% of lanes (every 4th column, scalar deg-4).
    - ``fma_emu_3``: 31.25% of lanes (5 of 16 columns, scalar deg-4).
    - ``fma_emu_f32x2`` / ``fma_emu_f32x2_fast``: 12.5% of lanes (4 lanes per 16 = pairs (0,1),(8,9)
      on interior 32-element chunks ``chunk in [1, n_chunks - 2]`` for BS>=128, or chunk 0 for BS=64;
      packed f32x2 deg-3).
    - ``fma_emu_f32x2_25``: 25% of lanes (4 lanes per 16 on every chunk; packed f32x2 deg-3).
    """
    if exp_mode == "fma_emu_4":
        return (col_idx & 3) == 0
    if exp_mode == "fma_emu_3":
        return (col_idx & 15) in (0, 3, 6, 9, 12)
    if exp_mode in ("fma_emu_f32x2", "fma_emu_f32x2_fast"):
        n_chunks = max(1, block // 32)
        ch = col_idx // 32
        in_chunk = (1 <= ch <= n_chunks - 2) if n_chunks >= 4 else (ch == 0)
        return in_chunk and ((col_idx & 7) < 2)
    if exp_mode == "fma_emu_f32x2_25":
        return (col_idx & 7) < 2
    return False


@dataclass(frozen=True)
class SoftmaxOrder:
    """Frozen declaration of online-softmax arithmetic order."""

    block: int = 64
    row_sum: str = "thread_chain+quad"
    rescale: str = "every_block"
    exp: str = "hardware"
    p_round: str = "bf16"
    scale: str = "scores"
    finish: str = "rcp_rn_mul"
    fma_sites: tuple[str, ...] = ("denom_update",)

    def __post_init__(self) -> None:
        if isinstance(self.block, bool) or not isinstance(self.block, int) or self.block not in VALID_BLOCKS:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported SoftmaxOrder.block={self.block!r}",
                Where.here(),
                f"use one of {VALID_BLOCKS}",
            )
        if self.row_sum not in VALID_ROW_SUMS:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported SoftmaxOrder.row_sum={self.row_sum!r}",
                Where.here(),
                f"use one of {VALID_ROW_SUMS}",
            )
        if self.rescale not in VALID_RESCALES:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported SoftmaxOrder.rescale={self.rescale!r}",
                Where.here(),
                f"use one of {VALID_RESCALES}",
            )
        if self.exp not in VALID_EXPS:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported SoftmaxOrder.exp={self.exp!r}",
                Where.here(),
                f"use one of {VALID_EXPS}",
            )
        if self.p_round not in VALID_P_ROUNDS:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported SoftmaxOrder.p_round={self.p_round!r}",
                Where.here(),
                f"use one of {VALID_P_ROUNDS}",
            )
        if self.scale not in VALID_SCALES:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported SoftmaxOrder.scale={self.scale!r}",
                Where.here(),
                f"use one of {VALID_SCALES}",
            )
        if self.finish not in VALID_FINISHES:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported SoftmaxOrder.finish={self.finish!r}",
                Where.here(),
                f"use one of {VALID_FINISHES}",
            )
        if not isinstance(self.fma_sites, tuple):
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"SoftmaxOrder.fma_sites must be a tuple of site names, got {type(self.fma_sites).__name__}",
                Where.here(),
                f"use ('denom_update',) or ()",
            )
        bad = [s for s in self.fma_sites if s not in VALID_FMA_SITE_NAMES]
        if bad or len(set(self.fma_sites)) != len(self.fma_sites):
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"unsupported or duplicate SoftmaxOrder.fma_sites={self.fma_sites!r}",
                Where.here(),
                f"each entry must be a unique member of {VALID_FMA_SITE_NAMES}",
            )

    def canonical_text(self) -> str:
        """Canonical single-line representation hashed into ``program.core`` and printed by ``explain()``."""
        fmas = ",".join(self.fma_sites) if self.fma_sites else "none"
        return (
            f"block={self.block} row_sum={self.row_sum} rescale={self.rescale} "
            f"exp={self.exp} p_round={self.p_round} scale={self.scale} "
            f"finish={self.finish} fma_sites=({fmas})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "block": self.block,
            "row_sum": self.row_sum,
            "rescale": self.rescale,
            "exp": self.exp,
            "p_round": self.p_round,
            "scale": self.scale,
            "finish": self.finish,
            "fma_sites": list(self.fma_sites),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SoftmaxOrder":
        return cls(
            block=int(d["block"]),
            row_sum=str(d["row_sum"]),
            rescale=str(d["rescale"]),
            exp=str(d["exp"]),
            p_round=str(d["p_round"]),
            scale=str(d["scale"]),
            finish=str(d["finish"]),
            fma_sites=tuple(d["fma_sites"]),
        )


DEFAULT_SOFTMAX_ORDER = SoftmaxOrder()
DEFAULT_SOFTMAX_ORDER_B128 = SoftmaxOrder(block=128)
DEFAULT_SOFTMAX_ORDER_FP8 = SoftmaxOrder(block=128, p_round="e4m3")


def default_softmax_order_for_op(op: str) -> SoftmaxOrder | None:
    """Return the default ``SoftmaxOrder`` for an opaque attention op, else ``None`` (prefill uses explicit SoftmaxOrder)."""
    return None


def validate_emitter_support(
    order: SoftmaxOrder,
    *,
    emitter: str,
    supported_blocks: tuple[int, ...] = VALID_BLOCKS,
    supported_row_sums: tuple[str, ...] = ("thread_chain+quad", "linear"),
    supported_rescales: tuple[str, ...] = VALID_RESCALES,
    supported_exps: tuple[str, ...] = ("hardware",),
    supported_p_rounds: tuple[str, ...] = VALID_P_ROUNDS,
    supported_scales: tuple[str, ...] = ("scores", "exponent"),
    supported_finishes: tuple[str, ...] = ("rcp_rn_mul", "div_rn"),
    supported_fma_sites: tuple[tuple[str, ...], ...] = (("denom_update",), ()),
    where: Where | None = None,
) -> None:
    """Explicitly refuse any ``SoftmaxOrder`` field value not implemented by ``emitter``."""
    w = where or Where.here()
    checks = (
        ("block", order.block, supported_blocks),
        ("row_sum", order.row_sum, supported_row_sums),
        ("rescale", order.rescale, supported_rescales),
        ("exp", order.exp, supported_exps),
        ("p_round", order.p_round, supported_p_rounds),
        ("scale", order.scale, supported_scales),
        ("finish", order.finish, supported_finishes),
        ("fma_sites", order.fma_sites, supported_fma_sites),
    )
    for field_name, val, allowed in checks:
        if val not in allowed:
            raise EmitError(
                "E-SOFTMAX-ORDER",
                f"{emitter} does not implement SoftmaxOrder.{field_name}={val!r}",
                w,
                f"supported values for {emitter}: {allowed!r}",
            )


def validate_tcgen05_attn_order(order: SoftmaxOrder, where=None) -> None:
    """Explicitly refuse any ``SoftmaxOrder`` value not implemented by the ``tcgen05`` attention emitter."""
    validate_emitter_support(
        order,
        emitter="sm_100f tcgen05 attention",
        supported_blocks=(64, 128),
        supported_row_sums=("thread_chain+quad", "linear", "f32x2_quad"),
        supported_rescales=("every_block", "skip_unit", "threshold", "rescale_skip"),
        supported_exps=("hardware", "fma_emu_4", "fma_emu_3", "fma_emu_f32x2", "fma_emu_f32x2_25", "fma_emu_f32x2_fast"),
        supported_p_rounds=("bf16",),
        supported_scales=("scores", "exponent", "fused_fma"),
        supported_finishes=("rcp_rn_mul", "div_rn", "rcp_approx_mul"),
        supported_fma_sites=(("denom_update",), ()),
        where=where,
    )


def validate_tcgen05_attn_fp8_order(order: SoftmaxOrder, where=None) -> None:
    """Explicitly refuse any ``SoftmaxOrder`` value not implemented by the FP8 ``tcgen05`` attention emitter."""
    validate_emitter_support(
        order,
        emitter="sm_100f tcgen05 fp8 attention",
        supported_blocks=(64, 128),
        supported_row_sums=("thread_chain+quad", "linear"),
        supported_rescales=("every_block", "skip_unit", "threshold", "rescale_skip"),
        supported_exps=("hardware",),
        supported_p_rounds=("e4m3",),
        supported_scales=("scores", "exponent"),
        supported_finishes=("rcp_rn_mul", "div_rn"),
        supported_fma_sites=(("denom_update",), ()),
        where=where,
    )


def validate_softmax_contracts(order: SoftmaxOrder, contracts: tuple[str, ...] | frozenset[str] | list[str] | None, *, where=None) -> None:
    """Validate that opt-in ``SoftmaxOrder`` fields have their required ``@kernel`` contracts declared."""
    cset = set(contracts or ())
    if order.exp != "hardware" and "attn_ex2_emu" not in cset:
        raise EmitError(
            "E-CONTRACT",
            f"SoftmaxOrder.exp={order.exp!r} requires program text to declare contract 'attn_ex2_emu'",
            where,
            "declare @kernel(..., contracts=('attn_ex2_emu',)) on the program",
        )
    if (
        order.row_sum == "f32x2_quad"
        or order.scale == "fused_fma"
        or order.finish == "rcp_approx_mul"
    ) and "attn_fast_softmax" not in cset:
        raise EmitError(
            "E-CONTRACT",
            "fast softmax order requires program text to declare contract 'attn_fast_softmax'",
            where,
            "declare @kernel(..., contracts=('attn_fast_softmax',)) on the program",
        )
