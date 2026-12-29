# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 CuTe-AOT facade for Blackwell FP8 Attention and 2-CTA ``tcgen05`` Blockwise FP8 GEMM.

Houses:
  - Internal CuTe-AOT PTX wrappers (``fp8_attn_tcgen05_ptx``, ``tcgen05_blockwise_fp8_ptx``,
    ``fp8_attn_sm12x_ptx``) moved out of pure-stdlib ``sleek.dsl._core.emit``.
  - Public Layer-2 AOT spec builders and parallel CPU precompilers lazily re-exported by
    ``sleek.dsl``:
      * ``list_fp8_attention_aot_specs`` / ``precompile_fp8_attention_kernels``
      * ``list_tcgen05_blockwise_fp8_aot_specs`` / ``precompile_tcgen05_blockwise_fp8_kernels``

Zero top-level ``cutlass``, ``cuda``, ``numpy``, or ``torch`` imports.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .._core.base import EmitError, Where
from .._core.emit.sm10x.attn.fp8 import TCGEN05_TARGETS, validate_fp8_attn_tcgen05
from .._core.emit.sm10x.blockwise_fp8 import (
    tcgen05_blockwise_fp8_entry_name,
    validate_tcgen05_blockwise_fp8,
)
from .._core.emit.sm12x.attn_fp8 import (
    BLACKWELL_FP8_ATTN_TARGETS,
    validate_fp8_attn_sm12x,
)
from .._core.ws.tcgen05_blockwise_fp8 import (
    BLOCKWISE_DEFAULT_ACC_STAGES,
    BLOCKWISE_DEFAULT_STAGES,
)
from ._blockwise_fp8_sm10x_cute import (
    _THIS_FILE as _BW_FILE,
    _THIS_MOD as _BW_MOD,
    _rename_ptx_entry,
    tcgen05_blockwise_fp8_aot_ptx,
    tcgen05_blockwise_fp8_export_name,
)
from ._fp8_attn_sm10x_cute import (
    _THIS_FILE as _SM10X_FILE,
    _THIS_MOD as _SM10X_MOD,
    fp8_attn_tcgen05_aot_ptx,
    fp8_attn_tcgen05_export_name,
)
from ._fp8_attn_sm12x_cute import (
    _THIS_FILE as _SM12X_FILE,
    _THIS_MOD as _SM12X_MOD,
    fp8_attn_sm12x_aot_ptx,
    fp8_attn_sm12x_export_name,
    fp8_attn_sm12x_factory_kwargs,
)

if TYPE_CHECKING:
    from ..._aot import AotArtifact

__all__ = [
    "fp8_attn_sm12x_ptx",
    "fp8_attn_tcgen05_ptx",
    "list_fp8_attention_aot_specs",
    "list_tcgen05_blockwise_fp8_aot_specs",
    "precompile_fp8_attention_kernels",
    "precompile_tcgen05_blockwise_fp8_kernels",
    "tcgen05_blockwise_fp8_ptx",
]


def _normalize_int_seq(value: int | Iterable[int], *, name: str) -> tuple[int, ...]:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an int or iterable of ints, got bool")
    if isinstance(value, int):
        return (int(value),)
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be an int or iterable of ints, got {type(value).__name__}")
    out: list[int] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int):
            raise TypeError(f"{name} elements must be ints, got {type(item).__name__}")
        out.append(int(item))
    return tuple(out)


def _normalize_str_seq(value: str | Iterable[str], *, name: str) -> tuple[str, ...]:
    if isinstance(value, (bytes, bytearray)):
        raise TypeError(f"{name} must be a str or iterable of strs, got {type(value).__name__}")
    if isinstance(value, str):
        return (value,)
    out: list[str] = []
    for item in value:
        if isinstance(item, (bytes, bytearray)) or not isinstance(item, str):
            raise TypeError(f"{name} elements must be strs, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


def _normalize_bool_seq(value: bool | Iterable[bool], *, name: str) -> tuple[bool, ...]:
    if isinstance(value, bool):
        return (value,)
    if isinstance(value, (str, bytes, bytearray)):
        raise TypeError(f"{name} must be a bool or iterable of bools, got {type(value).__name__}")
    out: list[bool] = []
    for item in value:
        if not isinstance(item, bool):
            raise TypeError(f"{name} elements must be bools, got {type(item).__name__}")
        out.append(item)
    return tuple(out)


# ---------------------------------------------------------------------------
# Internal CuTe-AOT PTX wrappers (moved out of pure-stdlib dsl._core.emit)
# ---------------------------------------------------------------------------


def fp8_attn_tcgen05_ptx(
    target: str = "sm_100f",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    kv_stages: int = 4,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Return CuTe AOT compiled PTX for ``sm_100a/f``, ``sm_103a/f``, or ``sm_107a/f`` FP8 ``tcgen05`` attention."""
    tgt_str, bd, stages, use_diag = validate_fp8_attn_tcgen05(
        target,
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        kv_stages=kv_stages,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
    )
    return fp8_attn_tcgen05_aot_ptx(
        tgt_str,
        head_dim=bd,
        causal=causal,
        batched=batched,
        kv_stages=stages,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=use_diag,
        allow_racy=allow_racy,
    )


def tcgen05_blockwise_fp8_ptx(
    target: str = "sm_100f",
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int = 0,
    allow_racy: bool = False,
) -> str:
    """Return CuTe AOT compiled PTX for the zero-spill 2-CTA ``tcgen05`` DeepSeek FP8 Blockwise GEMM."""
    tgt_str, norm_out, st, ast, aux_cols = validate_tcgen05_blockwise_fp8(
        target,
        out_dtype=out_dtype,
        grouped=grouped,
        stages=stages,
        acc_stages=acc_stages,
        rubin_aux_tmem_cols=rubin_aux_tmem_cols,
    )
    return tcgen05_blockwise_fp8_aot_ptx(
        tgt_str,
        out_dtype=norm_out,
        grouped=grouped,
        stages=st,
        acc_stages=ast,
        rubin_aux_tmem_cols=aux_cols,
        allow_racy=allow_racy,
    )


def fp8_attn_sm12x_ptx(
    target: str = "sm_120a",
    *,
    head_dim: int = 128,
    causal: bool = True,
    batched: bool = True,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    allow_racy: bool = False,
) -> str:
    """Return CuTe AOT compiled PTX for Blackwell FP8 (``E4M3``) warp-MMA attention."""
    eff_target, bd, use_diag = validate_fp8_attn_sm12x(
        "" if target is None else target,
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
        allow_racy=allow_racy,
    )
    assert eff_target is not None
    return fp8_attn_sm12x_aot_ptx(
        eff_target,
        head_dim=bd,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=use_diag,
        allow_racy=allow_racy,
    )


# ---------------------------------------------------------------------------
# Public Layer-2 AOT Spec Builders & Precompilers (re-exported by sleek.dsl)
# ---------------------------------------------------------------------------


def list_fp8_attention_aot_specs(
    target: str,
    *,
    backend: str = "auto",
    head_dims: Sequence[int] = (128,),
    causal_modes: bool | Sequence[bool] = (True,),
    batched_modes: bool | Sequence[bool] = (True,),
    v_scale_granularities: Sequence[str] = ("per_channel",),
    bf16_diagonal_bands: bool | Sequence[bool] = (False,),
    kv_stages: int | Sequence[int] = 2,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for Blackwell FP8 (``E4M3``) attention forward kernels.

    ``backend`` selects the kernel architecture:
      - ``"auto"`` (default): ``"tcgen05"`` on ``sm_100a/f``/``sm_103a/f``/``sm_107a/f``, else ``"sm12x"``.
      - ``"tcgen05"``: datacenter 1-CTA ``tcgen05`` pipeline (raises ``EmitError("E-TARGET")`` on
        non-``sm_100a/f``/``sm_103a/f``/``sm_107a/f`` targets).
      - ``"sm12x"``: portable Blackwell warp-MMA pipeline (valid on any Blackwell target).
    """
    eff_target = str(target).strip().lower()
    if eff_target not in BLACKWELL_FP8_ATTN_TARGETS:
        raise EmitError(
            "E-TARGET",
            f"list_fp8_attention_aot_specs requires a Blackwell target in {sorted(BLACKWELL_FP8_ATTN_TARGETS)}, got {target!r}",
            Where.here(),
            "target sm_100a/f, sm_103a/f, sm_107a/f, sm_120a/f, or sm_121a/f",
        )
    be = str(backend).strip().lower()
    if be not in ("auto", "tcgen05", "sm12x"):
        raise ValueError(
            f"list_fp8_attention_aot_specs: backend must be 'auto', 'tcgen05', or 'sm12x', got {backend!r}"
        )
    is_tcgen05_tgt = eff_target in TCGEN05_TARGETS
    if be == "tcgen05" and not is_tcgen05_tgt:
        raise EmitError(
            "E-TARGET",
            f"fp8_attn_tcgen05 requires one of {sorted(TCGEN05_TARGETS)}, got {target!r}",
            Where.here(),
            "target sm_100a/f, sm_103a/f, or sm_107a/f, or pass backend='sm12x'",
        )
    resolved_be = ("tcgen05" if is_tcgen05_tgt else "sm12x") if be == "auto" else be

    bd_list = _normalize_int_seq(head_dims, name="head_dims")
    causal_list = _normalize_bool_seq(causal_modes, name="causal_modes")
    batched_list = _normalize_bool_seq(batched_modes, name="batched_modes")
    v_grans = _normalize_str_seq(v_scale_granularities, name="v_scale_granularities")
    diag_list = _normalize_bool_seq(bf16_diagonal_bands, name="bf16_diagonal_bands")

    specs: list[dict[str, Any]] = []
    seen: set[str] = set()

    if resolved_be == "sm12x":
        for bd in bd_list:
            for c in causal_list:
                for b in batched_list:
                    for vg in v_grans:
                        for dg in diag_list:
                            tgt_str, bd_i, use_d = validate_fp8_attn_sm12x(
                                eff_target,
                                head_dim=bd,
                                causal=c,
                                batched=b,
                                v_scale_granularity=vg,
                                bf16_diagonal_band=dg,
                            )
                            assert tgt_str is not None
                            export_name = fp8_attn_sm12x_export_name(
                                head_dim=bd_i,
                                causal=c,
                                batched=b,
                                v_scale_granularity=vg,
                                bf16_diagonal_band=use_d,
                                allow_racy=False,
                            )
                            if export_name in seen:
                                continue
                            seen.add(export_name)
                            sp: dict[str, Any] = {
                                "mod_name": _SM12X_MOD,
                                "qualname": "make_fp8_attn_sm12x_kernel",
                                "factory_kwargs": fp8_attn_sm12x_factory_kwargs(
                                    target=tgt_str,
                                    head_dim=bd_i,
                                    causal=c,
                                    batched=b,
                                    v_scale_granularity=vg,
                                    bf16_diagonal_band=use_d,
                                    allow_racy=False,
                                ),
                                "target": tgt_str,
                                "name": export_name,
                                "allow_spill": False,
                                "mod_file": _SM12X_FILE,
                            }
                            if cache_dir is not None:
                                sp["cache_dir"] = cache_dir
                            specs.append(sp)
        return specs

    kv_stage_list = _normalize_int_seq(kv_stages, name="kv_stages")
    for bd in bd_list:
        for c in causal_list:
            for b in batched_list:
                for vg in v_grans:
                    for dg in diag_list:
                        for st in kv_stage_list:
                            tgt_str, bd_i, st_i, use_d = validate_fp8_attn_tcgen05(
                                eff_target,
                                head_dim=bd,
                                causal=c,
                                batched=b,
                                kv_stages=st,
                                v_scale_granularity=vg,
                                bf16_diagonal_band=dg,
                            )
                            export_name = fp8_attn_tcgen05_export_name(
                                head_dim=bd_i,
                                causal=c,
                                batched=b,
                                kv_stages=st_i,
                                v_scale_granularity=vg,
                                bf16_diagonal_band=use_d,
                                allow_racy=False,
                            )
                            if export_name in seen:
                                continue
                            seen.add(export_name)
                            sp = {
                                "mod_name": _SM10X_MOD,
                                "qualname": "make_fp8_attn_tcgen05_kernel",
                                "factory_kwargs": {
                                    "target": tgt_str,
                                    "head_dim": bd_i,
                                    "causal": c,
                                    "batched": b,
                                    "kv_stages": st_i,
                                    "v_scale_granularity": vg,
                                    "bf16_diagonal_band": use_d,
                                    "allow_racy": False,
                                },
                                "target": tgt_str,
                                "name": export_name,
                                "allow_spill": False,
                                "mod_file": _SM10X_FILE,
                            }
                            if cache_dir is not None:
                                sp["cache_dir"] = cache_dir
                            specs.append(sp)
    return specs


def precompile_fp8_attention_kernels(
    target: str | None = None,
    *,
    backend: str = "auto",
    head_dims: Sequence[int] = (128,),
    causal_modes: bool | Sequence[bool] = (True,),
    batched_modes: bool | Sequence[bool] = (True,),
    v_scale_granularities: Sequence[str] = ("per_channel",),
    bf16_diagonal_bands: bool | Sequence[bool] = (False,),
    kv_stages: int | Sequence[int] = 2,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) Blackwell FP8 attention CuTe AOT kernels on CPU in parallel."""
    from ..._aot import precompile_cute_factories
    from ...ptx import resolve_target

    eff_target = (
        str(resolve_target(None, fallback="sm_120a") or "sm_120a").strip().lower()
        if target is None
        else str(target).strip().lower()
    )
    specs = list_fp8_attention_aot_specs(
        eff_target,
        backend=backend,
        head_dims=head_dims,
        causal_modes=causal_modes,
        batched_modes=batched_modes,
        v_scale_granularities=v_scale_granularities,
        bf16_diagonal_bands=bf16_diagonal_bands,
        kv_stages=kv_stages,
        cache_dir=cache_dir,
    )
    return precompile_cute_factories(specs, max_workers=max_workers)


def list_tcgen05_blockwise_fp8_aot_specs(
    target: str,
    *,
    out_dtypes: Sequence[str] = ("bfloat16",),
    grouped_modes: bool | Sequence[bool] = (False, True),
    stages: int | Sequence[int] = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int | Sequence[int] = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int | Sequence[int] = 0,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for 2-CTA ``tcgen05`` DeepSeek FP8 blockwise GEMM kernels."""
    eff_target = str(target).strip().lower()
    if eff_target not in TCGEN05_TARGETS:
        raise EmitError(
            "E-TARGET",
            f"tcgen05_blockwise_fp8 requires one of {sorted(TCGEN05_TARGETS)}, got {target!r}",
            None,
            "target sm_100a/f, sm_103a/f, or sm_107a/f",
        )
    dtype_list = _normalize_str_seq(out_dtypes, name="out_dtypes")
    grouped_list = _normalize_bool_seq(grouped_modes, name="grouped_modes")
    stage_list = _normalize_int_seq(stages, name="stages")
    acc_list = _normalize_int_seq(acc_stages, name="acc_stages")
    aux_list = _normalize_int_seq(rubin_aux_tmem_cols, name="rubin_aux_tmem_cols")

    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for out_dt in dtype_list:
        for grp in grouped_list:
            for st in stage_list:
                for ast in acc_list:
                    for aux in aux_list:
                        tgt_str, norm_out, st_i, ast_i, aux_i = validate_tcgen05_blockwise_fp8(
                            eff_target,
                            out_dtype=out_dt,
                            grouped=grp,
                            stages=st,
                            acc_stages=ast,
                            rubin_aux_tmem_cols=aux,
                        )
                        export_name = tcgen05_blockwise_fp8_export_name(
                            out_dtype=norm_out,
                            grouped=grp,
                            stages=st_i,
                            acc_stages=ast_i,
                            rubin_aux_tmem_cols=aux_i,
                            allow_racy=False,
                        )
                        if export_name in seen:
                            continue
                        seen.add(export_name)
                        sp: dict[str, Any] = {
                            "mod_name": _BW_MOD,
                            "qualname": "make_tcgen05_blockwise_fp8_kernel",
                            "factory_kwargs": {
                                "target": tgt_str,
                                "out_dtype": norm_out,
                                "grouped": grp,
                                "stages": st_i,
                                "acc_stages": ast_i,
                                "rubin_aux_tmem_cols": aux_i,
                                "allow_racy": False,
                            },
                            "target": tgt_str,
                            "name": export_name,
                            "allow_spill": False,
                            "mod_file": _BW_FILE,
                        }
                        if cache_dir is not None:
                            sp["cache_dir"] = cache_dir
                        specs.append(sp)
    return specs


def precompile_tcgen05_blockwise_fp8_kernels(
    target: str | None = None,
    *,
    out_dtypes: Sequence[str] = ("bfloat16",),
    grouped_modes: bool | Sequence[bool] = (False, True),
    stages: int | Sequence[int] = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int | Sequence[int] = BLOCKWISE_DEFAULT_ACC_STAGES,
    rubin_aux_tmem_cols: int | Sequence[int] = 0,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
    warm_cubin_cache: bool = False,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) 2-CTA ``tcgen05`` FP8 blockwise GEMM CuTe AOT kernels on CPU.

    When ``warm_cubin_cache=True``, also compiles each artifact's renamed canonical-entry PTX through
    ``sleek.ptx.compile_ptx_batch`` (with ``allow_spill=False, lint=True``) to warm
    ``SLEEK_PTX_CUBIN_CACHE`` for air-gapped ``SLEEK_PTX_OFFLINE=1`` execution.
    """
    from ..._aot import dsl_ptx_for, precompile_cute_factories
    from ...ptx import CompilePtxSpec, compile_ptx_batch, resolve_target

    eff_target = (
        str(resolve_target(None, fallback="sm_100f") or "sm_100f").strip().lower()
        if target is None
        else str(target).strip().lower()
    )
    specs = list_tcgen05_blockwise_fp8_aot_specs(
        eff_target,
        out_dtypes=out_dtypes,
        grouped_modes=grouped_modes,
        stages=stages,
        acc_stages=acc_stages,
        rubin_aux_tmem_cols=rubin_aux_tmem_cols,
        cache_dir=cache_dir,
    )
    arts = precompile_cute_factories(specs, max_workers=max_workers)
    if warm_cubin_cache and arts:
        ptx_specs = [
            CompilePtxSpec(
                ptx_src=_rename_ptx_entry(
                    dsl_ptx_for(art),
                    tcgen05_blockwise_fp8_entry_name(
                        out_dtype=sp["factory_kwargs"]["out_dtype"],
                        grouped=bool(sp["factory_kwargs"]["grouped"]),
                    ),
                ),
                target=eff_target,
                allow_spill=False,
                lint=True,
            )
            for sp, art in zip(specs, arts, strict=True)
        ]
        compile_ptx_batch(ptx_specs, max_workers=max_workers)
    return arts
