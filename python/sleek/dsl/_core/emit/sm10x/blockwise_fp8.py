# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib validation, SMEM sizing, and entry-name helpers for 2-CTA ``tcgen05`` FP8 Blockwise GEMM.

Layer-2 CuTe-AOT compilation and PTX emission live in ``sleek.dsl._device.fp8_ptx`` and
``sleek.dsl._device._blockwise_fp8_sm10x_cute`` so ``sleek.dsl._core`` remains strictly
standard-library and one-way layered.
"""
from __future__ import annotations

from ...base import TARGETS, EmitError
from ...ws.spec import (
    TCGEN05_VALID_TMEM_COLS,
    tmem_alloc_chunks,
    tmem_round_up_cols,
)
from ...ws.tcgen05_blockwise_fp8 import (
    BLOCKWISE_DEFAULT_ACC_STAGES,
    BLOCKWISE_DEFAULT_STAGES,
    BLOCKWISE_EPI_SC_BYTES,
    BLOCKWISE_STAGE_BYTES,
)
from .attn.fp8 import TCGEN05_TARGETS

_HEADER_DENSE = 1024
_HEADER_GROUPED = 6144
_RUBIN_TARGETS = frozenset({"sm_107a", "sm_107f"})

__all__ = [
    "tcgen05_blockwise_fp8_entry_name",
    "tcgen05_blockwise_fp8_smem_bytes",
    "validate_tcgen05_blockwise_fp8",
]


def _normalize_out_dtype(out_dtype: str) -> str:
    s = str(out_dtype).strip().lower()
    if s in ("bfloat16", "bf16"):
        return "bfloat16"
    if s in ("float32", "f32"):
        return "float32"
    raise ValueError(f"tcgen05_blockwise_fp8_ptx: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")


def tcgen05_blockwise_fp8_entry_name(*, out_dtype: str = "bfloat16", grouped: bool = False) -> str:
    """Canonical export/entry symbol prefix for the 2-CTA ``tcgen05`` FP8 blockwise GEMM kernel."""
    norm = _normalize_out_dtype(out_dtype)
    mode = "grouped" if grouped else "dense"
    return f"sleek_tcgen05_fp8_blockwise_{mode}_{norm}"


def tcgen05_blockwise_fp8_smem_bytes(
    *,
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
) -> int:
    """Exact dynamic shared-memory bytes required for ``(grouped, stages)``."""
    if isinstance(stages, bool):
        raise TypeError(f"tcgen05_blockwise_fp8_smem_bytes: stages must be an int, got bool ({stages!r})")
    st = int(stages)
    if st < 2 or st > 8:
        raise ValueError(f"tcgen05_blockwise_fp8_smem_bytes: stages must be in 2..8, got {st}")
    header = _HEADER_GROUPED if grouped else _HEADER_DENSE
    return header + st * BLOCKWISE_STAGE_BYTES + BLOCKWISE_EPI_SC_BYTES


def validate_tcgen05_blockwise_fp8(
    target: str = "sm_100f",
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int = 0,
) -> tuple[str, str, int, int, int]:
    """Validate 2-CTA ``tcgen05`` FP8 blockwise GEMM parameters, SMEM, and TMEM budgets."""
    tgt_str = str(target).strip().lower()
    if tgt_str not in TCGEN05_TARGETS:
        raise EmitError(
            "E-TARGET",
            f"tcgen05_blockwise_fp8_ptx requires one of {sorted(TCGEN05_TARGETS)}, got {tgt_str!r}",
            None,
            "target sm_100a/f, sm_103a/f, or sm_107a/f",
        )
    if isinstance(stages, bool):
        raise TypeError(f"tcgen05_blockwise_fp8_ptx: stages must be an int, got bool ({stages!r})")
    if isinstance(acc_stages, bool):
        raise TypeError(f"tcgen05_blockwise_fp8_ptx: acc_stages must be an int, got bool ({acc_stages!r})")
    if isinstance(rubin_aux_tmem_cols, bool):
        raise TypeError(
            f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols must be an int, got bool ({rubin_aux_tmem_cols!r})"
        )
    norm_out = _normalize_out_dtype(out_dtype)
    st = int(stages)
    ast = int(acc_stages)
    aux_cols = int(rubin_aux_tmem_cols)
    if st < 2 or st > 8:
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: stages must be in 2..8, got {st}")
    if ast not in (1, 2, 4):
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: acc_stages must be in (1, 2, 4), got {ast}")
    if aux_cols < 0:
        raise ValueError(f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols must be >= 0, got {aux_cols}")

    tgt_obj = TARGETS.get(tgt_str)
    smem_cap = max(tgt_obj.smem_capacity, tgt_obj.max_cluster_smem_cap) if tgt_obj is not None else 232448
    need_smem = tcgen05_blockwise_fp8_smem_bytes(grouped=grouped, stages=st)
    if need_smem > smem_cap:
        raise EmitError(
            "E-WS",
            f"tcgen05_blockwise_fp8_ptx: stages={st} requires {need_smem} B SMEM > {smem_cap} B on {tgt_str}",
            None,
            "reduce stages or target sm_107f/sm_107a",
        )

    primary_tmem_cols = ast * 128
    tmem_max = tgt_obj.tmem_cols if tgt_obj is not None and tgt_obj.tmem_cols > 0 else 512
    if aux_cols > 0:
        if tgt_str not in _RUBIN_TARGETS:
            raise EmitError(
                "E-WS",
                f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols={aux_cols} requires sm_107a/sm_107f, got {tgt_str!r}",
                None,
                "set rubin_aux_tmem_cols=0 or target sm_107f/sm_107a",
            )
        if aux_cols not in TCGEN05_VALID_TMEM_COLS:
            raise EmitError(
                "E-WS",
                f"tcgen05_blockwise_fp8_ptx: rubin_aux_tmem_cols={aux_cols} must be in {sorted(TCGEN05_VALID_TMEM_COLS)}",
                None,
                "use rubin_aux_tmem_cols=64 (or 32)",
            )
    total_tmem_cols = tmem_round_up_cols(primary_tmem_cols + aux_cols, max_cols=tmem_max)
    tmem_alloc_chunks(total_tmem_cols, max_cols=tmem_max)
    return tgt_str, norm_out, st, ast, aux_cols
