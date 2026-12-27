# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib validation and entry-name helpers for SM12x FP8 (``E4M3``) Warp-MMA Attention.

Layer-2 CuTe-AOT compilation and PTX emission live in ``sleek.dsl._device.fp8_ptx`` and
``sleek.dsl._device._fp8_attn_sm12x_cute`` so ``sleek.dsl._core`` remains strictly
standard-library and one-way layered.
"""
from __future__ import annotations

from ...base import EmitError, Where
from ..sm10x.attn.fp8 import TCGEN05_TARGETS

__all__ = [
    "BLACKWELL_FP8_ATTN_TARGETS",
    "SM12X_TARGETS",
    "fp8_attn_sm12x_entry_name",
    "validate_fp8_attn_sm12x",
]

_VALID_V_GRAN = ("per_channel", "per_head", "per_tensor", "per_block")
SM12X_TARGETS = frozenset({"sm_120a", "sm_120f", "sm_121a", "sm_121f"})
BLACKWELL_FP8_ATTN_TARGETS = TCGEN05_TARGETS | SM12X_TARGETS


def fp8_attn_sm12x_entry_name(
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Return canonical export/entry symbol name for SM12x FP8 warp-MMA attention."""
    if isinstance(head_dim, bool):
        raise TypeError(f"fp8_attn_sm12x_ptx: head_dim must be an int, got bool ({head_dim!r})")
    bd = int(head_dim)
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_sm12x_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )
    use_diag = bool(bf16_diagonal_band and causal)
    tag_c = "causal" if causal else "full"
    tag_b = "4d" if batched else "3d"
    tag_d = "_bf16diag" if use_diag else ""
    tag_r = "_racy" if allow_racy else ""
    return f"sleek_fp8_attn_sm12x_{tag_c}_{tag_b}_d{bd}_{v_scale_granularity}{tag_d}{tag_r}"


def validate_fp8_attn_sm12x(
    target: str | None = None,
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> tuple[str | None, int, bool]:
    """Validate SM12x FP8 warp-MMA attention target & parameters; return ``(target, head_dim, use_diag)``."""
    eff_target: str | None = None
    if target is not None:
        eff_target = str(target).strip().lower()
        if eff_target not in BLACKWELL_FP8_ATTN_TARGETS:
            raise EmitError(
                "E-TARGET",
                f"fp8_attn_sm12x_ptx requires a Blackwell target in {sorted(BLACKWELL_FP8_ATTN_TARGETS)}, got {target!r}",
                Where.here(),
                "target sm_120a/f, sm_121a/f, sm_100a/f, sm_103a/f, or sm_107a/f",
            )
    fp8_attn_sm12x_entry_name(
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
        allow_racy=allow_racy,
    )
    return eff_target, int(head_dim), bool(bf16_diagonal_band and causal)
