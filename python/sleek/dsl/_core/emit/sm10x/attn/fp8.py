# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib validation, SMEM sizing, and entry-name helpers for SM10x FP8 ``tcgen05`` Attention.

Layer-2 CuTe-AOT compilation and PTX emission live in ``sleek.dsl._device.fp8_ptx`` and
``sleek.dsl._device._fp8_attn_sm10x_cute`` so ``sleek.dsl._core`` remains strictly standard-library
and one-way layered.
"""
from __future__ import annotations

from ....base import TARGETS, EmitError, Where

__all__ = [
    "TCGEN05_TARGETS",
    "fp8_attn_tcgen05_entry_name",
    "fp8_attn_tcgen05_smem_bytes",
    "validate_fp8_attn_tcgen05",
]

_VALID_V_GRAN = ("per_channel", "per_head", "per_tensor", "per_block")
TCGEN05_TARGETS = frozenset({"sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107a", "sm_107f"})


def fp8_attn_tcgen05_smem_bytes(
    *,
    head_dim: int = 128,
    kv_stages: int = 4,
    bf16_diagonal_band: bool = False,
) -> int:
    """Exact dynamic shared memory byte budget for SM10x ``tcgen05`` FP8 attention."""
    bd = int(head_dim)
    stages = int(kv_stages)
    if bd not in (64, 128):
        raise ValueError(f"fp8_attn_tcgen05_smem_bytes: head_dim must be 64 or 128, got {bd}")
    if stages < 1:
        raise ValueError(f"fp8_attn_tcgen05_smem_bytes: kv_stages must be >= 1, got {stages}")
    q_bytes = 128 * bd
    kv_bytes = 128 * bd
    bar_bytes = 1024
    diag_bytes = (128 * 128 * 2 + 16 * 32 * 2) if bf16_diagonal_band else 0
    return q_bytes + 2 * stages * kv_bytes + bar_bytes + diag_bytes


_VGRAN_SHORT = {
    "per_channel": "ch",
    "per_head": "hd",
    "per_tensor": "tn",
    "per_block": "bk",
}


def fp8_attn_tcgen05_entry_name(
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Return canonical export/entry symbol name for SM10x ``tcgen05`` FP8 attention."""
    bd = int(head_dim)
    stages = int(kv_stages)
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_tcgen05_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if stages < 2 or stages > 8:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} must be in 2..8",
            Where.here(),
            "choose kv_stages in 2..8 fitting target SMEM",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )
    use_diag = bool(bf16_diagonal_band and causal)
    tag_c = "c" if causal else "f"
    tag_b = "4" if batched else "3"
    tag_v = _VGRAN_SHORT[v_scale_granularity]
    tag_d = "_dg" if use_diag else ""
    tag_r = "_rc" if allow_racy else ""
    return f"slk_fa8_{tag_c}{tag_b}_d{bd}_s{stages}_{tag_v}{tag_d}{tag_r}"


def validate_fp8_attn_tcgen05(
    target: str = "sm_100f",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
) -> tuple[str, int, int, bool]:
    """Validate SM10x ``tcgen05`` FP8 attention parameters and SMEM budget; return ``(target, bd, stages, use_diag)``."""
    del batched
    if isinstance(head_dim, bool):
        raise TypeError(f"fp8_attn_tcgen05_ptx: head_dim must be an int, got bool ({head_dim!r})")
    if isinstance(kv_stages, bool):
        raise TypeError(f"fp8_attn_tcgen05_ptx: kv_stages must be an int, got bool ({kv_stages!r})")
    bd = int(head_dim)
    stages = int(kv_stages)
    tgt_str = str(target).strip().lower()
    if bd not in (64, 128):
        raise EmitError(
            "E-ATTN-VARIANT",
            f"fp8_attn_tcgen05_ptx: head_dim={bd} not in (64, 128)",
            Where.here(),
            "use head_dim=64 or 128",
        )
    if stages < 2 or stages > 8:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} must be in 2..8",
            Where.here(),
            "choose kv_stages in 2..8 fitting target SMEM",
        )
    if v_scale_granularity not in _VALID_V_GRAN:
        raise EmitError(
            "E-ATTN-VARIANT",
            f"unsupported v_scale_granularity={v_scale_granularity!r}",
            Where.here(),
            f"choose one of {_VALID_V_GRAN}",
        )
    if tgt_str not in TCGEN05_TARGETS:
        raise EmitError(
            "E-TARGET",
            f"fp8_attn_tcgen05_ptx requires one of {sorted(TCGEN05_TARGETS)}, got {target!r}",
            Where.here(),
            "target sm_100a/f, sm_103a/f, or sm_107a/f",
        )
    use_diag = bool(bf16_diagonal_band and causal)
    tgt_obj = TARGETS.get(tgt_str)
    smem_cap = max(tgt_obj.smem_capacity, tgt_obj.max_cluster_smem_cap) if tgt_obj is not None else 232448
    need_smem = fp8_attn_tcgen05_smem_bytes(head_dim=bd, kv_stages=stages, bf16_diagonal_band=use_diag)
    if need_smem > smem_cap:
        raise EmitError(
            "E-WS",
            f"fp8_attn_tcgen05_ptx: kv_stages={stages} requires {need_smem} B SMEM > {smem_cap} B on {tgt_str}",
            Where.here(),
            "reduce kv_stages or target a higher-SMEM architecture (e.g. sm_107f)",
        )
    return tgt_str, bd, stages, use_diag
