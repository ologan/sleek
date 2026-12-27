# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-5 autograd NVFP4 compatibility facade delegating downward to Layer-2 ``sleek.quant`` & Layer-3 ``sleek.splitk``.

All 7 NVFP4 quantizer & amax factories live in Layer-2 ``sleek.quant._blockscaled._nvfp4_cute``
and the scaled Split-K reducer factory lives in Layer-3 ``sleek.splitk._reduce_cute``. This module
delegates runtime launches and kernel loading downward while preserving PTX/cubin inspection shims
and ``@cached_cubin`` compatibility for ``autograd`` callers and tests.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..._aot import (
    AotArtifact,
    CuteAotLauncher,
    compile_cute_factory_aot,
    dsl_ptx_for,
    resolve_stream_handle,
)
from ...quant._blockscaled import (
    NVFP4_DEFAULT_SIGN_MASK,
    NVFP4_E2M1_MAX,
    NVFP4_MIN_S_TENSOR,
    NVFP4_SF_VEC,
    NVFP4_TENSOR_AMAX,
    NVFP4_UE4M3_MAX,
    NVFP4_VALID_IN_DTYPES,
    NVFP4_VALID_RHT_MODES,
    get_nvfp4_amax_dual_kernels,
    get_nvfp4_amax_kernels,
    get_nvfp4_quant_col_kernel,
    get_nvfp4_quant_row_kernel,
    get_nvfp4_quant_weight_2d_kernel,
    launch_nvfp4_amax,
    launch_nvfp4_amax_dual,
    launch_nvfp4_quant_col_1x16,
    launch_nvfp4_quant_row_1x16,
    launch_nvfp4_quant_weight_2d_16x16,
    nvfp4_amax_dual_finalize_spec,
    nvfp4_amax_dual_grid,
    nvfp4_amax_dual_part_spec,
    nvfp4_amax_finalize_spec,
    nvfp4_amax_grid_x,
    nvfp4_amax_part_spec,
    nvfp4_quant_col_spec,
    nvfp4_quant_row_spec,
    nvfp4_quant_weight_2d_spec,
    nvfp4_scale_buffer_bytes,
    supports_hw_e2m1_sr,
)
from ...quant._blockscaled._nvfp4_cute import _MOD_FILE as _L2_NVFP4_FILE, _MOD_NAME as _L2_NVFP4_MOD
from ...splitk import (
    get_splitk_reduce_scaled_kernel as get_nvfp4_splitk_reduce_kernel,
    launch_splitk_reduce_scaled as launch_nvfp4_splitk_reduce,
)
from ...splitk._reduce_cute import (
    _MOD_FILE as _L3_REDUCE_FILE,
    _MOD_NAME as _L3_REDUCE_MOD,
    SPLITK_REDUCE_VALID_OUT_DTYPES as NVFP4_VALID_OUT_DTYPES,
    splitk_reduce_scaled_spec,
)
from ._common import cached_cubin, compile_ptx_to_cubin

_Nvfp4AotKernel = CuteAotLauncher
_current_stream_or_zero = resolve_stream_handle

_ENTRY_RE = re.compile(r"(?m)^[^\n]*\.entry\s+([A-Za-z0-9_.$]+)\s*\(")


def _extract_ptx_entry_name(ptx: str, fallback: str) -> str:
    m = _ENTRY_RE.search(ptx)
    return m.group(1) if m is not None else fallback


def _compile_factory_artifact(
    mod_name: str,
    mod_file: Path,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
) -> AotArtifact:
    return compile_cute_factory_aot(
        mod_name,
        qualname,
        factory_kwargs=factory_kwargs,
        target=str(target),
        max_regs=max_regs,
        name=name,
        allow_spill=allow_spill,
        mod_file=mod_file,
        frontend_next=True,
    )


def _generate_factory_ptx(
    mod_name: str,
    mod_file: Path,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
) -> tuple[str, str]:
    art = _compile_factory_artifact(
        mod_name,
        mod_file,
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
    )
    ptx = dsl_ptx_for(art)
    kname = _extract_ptx_entry_name(ptx, name)
    return kname, ptx


def _compile_factory_cubin(
    mod_name: str,
    mod_file: Path,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any],
    target: str,
    name: str,
    max_regs: int | None = None,
    allow_spill: bool = False,
    lint: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    from sleek_ptx.sass_stats import extract_device_elfs

    art = _compile_factory_artifact(
        mod_name,
        mod_file,
        qualname,
        factory_kwargs=factory_kwargs,
        target=target,
        name=name,
        max_regs=max_regs,
        allow_spill=allow_spill,
    )
    ptx = dsl_ptx_for(art)
    kname = _extract_ptx_entry_name(ptx, name)
    elfs = extract_device_elfs(art.so_path)
    if elfs and art.regs is not None and art.stack_bytes is not None:
        cubin = elfs[0]
        stack_b = int(art.stack_bytes)
        stats: dict[str, int] = {
            "regs": int(art.regs),
            "stack_bytes": stack_b,
            "spill_loads": 0 if stack_b == 0 else int((art.insn_counts or {}).get("LDL", 0)),
            "spill_stores": 0 if stack_b == 0 else int((art.insn_counts or {}).get("STL", 0)),
            "cmem_bytes": 0,
            "smem_bytes": 0,
        }
        return kname, cubin, stats, ptx
    extra = (f"--maxrregcount={int(max_regs)}",) if max_regs is not None else ()
    cubin, stats = compile_ptx_to_cubin(
        ptx,
        str(target),
        allow_spill=allow_spill,
        lint=bool(lint),
        extra_flags=extra,
    )
    return kname, cubin, stats, ptx


# ---------------------------------------------------------------------------
# PTX Inspection Shims (Backed by Layer-2 quant & Layer-3 splitk Factories)
# ---------------------------------------------------------------------------


def generate_nvfp4_amax_part_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    rht_mode: str = "none",
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for Stage-1 deterministic per-tensor amax reduction."""
    kw, name = nvfp4_amax_part_spec(str(target), in_dtype=in_dtype, rht_mode=rht_mode, pdl=pdl)
    return _generate_factory_ptx(
        _L2_NVFP4_MOD, _L2_NVFP4_FILE, "make_nvfp4_amax_part", factory_kwargs=kw, target=str(target), name=name
    )


def generate_nvfp4_amax_finalize_ptx(
    target: str,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for Stage-2 1-CTA deterministic amax finalizer."""
    kw, name = nvfp4_amax_finalize_spec(str(target), pdl=pdl)
    return _generate_factory_ptx(
        _L2_NVFP4_MOD, _L2_NVFP4_FILE, "make_nvfp4_amax_finalize", factory_kwargs=kw, target=str(target), name=name
    )


def generate_nvfp4_amax_dual_part_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    with_colsum: bool = False,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for fused single-read dual amax (+ optional colsum)."""
    kw, name = nvfp4_amax_dual_part_spec(str(target), in_dtype=in_dtype, with_colsum=with_colsum, pdl=pdl)
    return _generate_factory_ptx(
        _L2_NVFP4_MOD, _L2_NVFP4_FILE, "make_nvfp4_amax_dual_part", factory_kwargs=kw, target=str(target), name=name
    )


def generate_nvfp4_amax_dual_finalize_ptx(
    target: str,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for Stage-2 1-CTA deterministic dual finalizer."""
    kw, name = nvfp4_amax_dual_finalize_spec(str(target), pdl=pdl)
    return _generate_factory_ptx(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_amax_dual_finalize",
        factory_kwargs=kw,
        target=str(target),
        name=name,
    )


def generate_nvfp4_quant_row_1x16_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for row-wise 1x16 NVFP4 quantizer."""
    kw, name = nvfp4_quant_row_spec(
        str(target), in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl
    )
    return _generate_factory_ptx(
        _L2_NVFP4_MOD, _L2_NVFP4_FILE, "make_nvfp4_quant_row_1x16", factory_kwargs=kw, target=str(target), name=name
    )


def generate_nvfp4_quant_col_1x16_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for 64x64 XOR-swizzled SMEM transpose-quantizer."""
    kw, name = nvfp4_quant_col_spec(
        str(target), in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl
    )
    return _generate_factory_ptx(
        _L2_NVFP4_MOD, _L2_NVFP4_FILE, "make_nvfp4_quant_col_1x16", factory_kwargs=kw, target=str(target), name=name
    )


def generate_nvfp4_quant_weight_2d_16x16_ptx(
    target: str,
    *,
    in_dtype: str = "bfloat16",
    emit_row: bool = True,
    emit_col: bool = True,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for 64x64 2D 16x16 weight quantizer."""
    kw, name = nvfp4_quant_weight_2d_spec(
        str(target), in_dtype=in_dtype, emit_row=emit_row, emit_col=emit_col, pdl=pdl
    )
    return _generate_factory_ptx(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_quant_weight_2d_16x16",
        factory_kwargs=kw,
        target=str(target),
        name=name,
    )


def generate_nvfp4_splitk_reduce_ptx(
    target: str,
    *,
    dt_out: str = "float32",
    accum: bool = False,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for vectorized ``v4.f32`` scaled Split-K reducer."""
    kw, name = splitk_reduce_scaled_spec(str(target), dt_out=dt_out, accum=accum, pdl=pdl)
    return _generate_factory_ptx(
        _L3_REDUCE_MOD,
        _L3_REDUCE_FILE,
        "make_splitk_reduce_scaled_kernel",
        factory_kwargs=kw,
        target=str(target),
        name=name,
    )


# ---------------------------------------------------------------------------
# Cached Cubin Compilers (@cached_cubin preserved)
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=64)
def compile_nvfp4_amax_part_cubin(
    target: str,
    in_dtype: str = "bfloat16",
    rht_mode: str = "none",
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = nvfp4_amax_part_spec(str(target), in_dtype=in_dtype, rht_mode=rht_mode, pdl=pdl)
    return _compile_factory_cubin(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_amax_part",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=16)
def compile_nvfp4_amax_finalize_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = nvfp4_amax_finalize_spec(str(target), pdl=pdl)
    return _compile_factory_cubin(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_amax_finalize",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=64)
def compile_nvfp4_amax_dual_part_cubin(
    target: str,
    in_dtype: str = "bfloat16",
    with_colsum: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = nvfp4_amax_dual_part_spec(str(target), in_dtype=in_dtype, with_colsum=with_colsum, pdl=pdl)
    return _compile_factory_cubin(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_amax_dual_part",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=16)
def compile_nvfp4_amax_dual_finalize_cubin(
    target: str,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = nvfp4_amax_dual_finalize_spec(str(target), pdl=pdl)
    return _compile_factory_cubin(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_amax_dual_finalize",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_nvfp4_quant_row_cubin(
    target: str,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = nvfp4_quant_row_spec(
        str(target), in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl
    )
    return _compile_factory_cubin(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_quant_row_1x16",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=128)
def compile_nvfp4_quant_col_cubin(
    target: str,
    in_dtype: str = "bfloat16",
    use_rht: bool = False,
    use_sr: bool = False,
    hw_sr: bool | None = None,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = nvfp4_quant_col_spec(
        str(target), in_dtype=in_dtype, use_rht=use_rht, use_sr=use_sr, hw_sr=hw_sr, pdl=pdl
    )
    return _compile_factory_cubin(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_quant_col_1x16",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=64)
def compile_nvfp4_quant_weight_2d_cubin(
    target: str,
    in_dtype: str = "bfloat16",
    emit_row: bool = True,
    emit_col: bool = True,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = nvfp4_quant_weight_2d_spec(
        str(target), in_dtype=in_dtype, emit_row=emit_row, emit_col=emit_col, pdl=pdl
    )
    return _compile_factory_cubin(
        _L2_NVFP4_MOD,
        _L2_NVFP4_FILE,
        "make_nvfp4_quant_weight_2d_16x16",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=64)
def compile_nvfp4_splitk_reduce_cubin(
    target: str,
    dt_out: str = "float32",
    accum: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    kw, name = splitk_reduce_scaled_spec(str(target), dt_out=dt_out, accum=accum, pdl=pdl)
    return _compile_factory_cubin(
        _L3_REDUCE_MOD,
        _L3_REDUCE_FILE,
        "make_splitk_reduce_scaled_kernel",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


__all__ = [
    "NVFP4_DEFAULT_SIGN_MASK",
    "NVFP4_E2M1_MAX",
    "NVFP4_MIN_S_TENSOR",
    "NVFP4_SF_VEC",
    "NVFP4_TENSOR_AMAX",
    "NVFP4_UE4M3_MAX",
    "NVFP4_VALID_IN_DTYPES",
    "NVFP4_VALID_OUT_DTYPES",
    "NVFP4_VALID_RHT_MODES",
    "compile_nvfp4_amax_dual_finalize_cubin",
    "compile_nvfp4_amax_dual_part_cubin",
    "compile_nvfp4_amax_finalize_cubin",
    "compile_nvfp4_amax_part_cubin",
    "compile_nvfp4_quant_col_cubin",
    "compile_nvfp4_quant_row_cubin",
    "compile_nvfp4_quant_weight_2d_cubin",
    "compile_nvfp4_splitk_reduce_cubin",
    "generate_nvfp4_amax_dual_finalize_ptx",
    "generate_nvfp4_amax_dual_part_ptx",
    "generate_nvfp4_amax_finalize_ptx",
    "generate_nvfp4_amax_part_ptx",
    "generate_nvfp4_quant_col_1x16_ptx",
    "generate_nvfp4_quant_row_1x16_ptx",
    "generate_nvfp4_quant_weight_2d_16x16_ptx",
    "generate_nvfp4_splitk_reduce_ptx",
    "get_nvfp4_amax_dual_kernels",
    "get_nvfp4_amax_kernels",
    "get_nvfp4_quant_col_kernel",
    "get_nvfp4_quant_row_kernel",
    "get_nvfp4_quant_weight_2d_kernel",
    "get_nvfp4_splitk_reduce_kernel",
    "launch_nvfp4_amax",
    "launch_nvfp4_amax_dual",
    "launch_nvfp4_quant_col_1x16",
    "launch_nvfp4_quant_row_1x16",
    "launch_nvfp4_quant_weight_2d_16x16",
    "launch_nvfp4_splitk_reduce",
    "nvfp4_amax_dual_grid",
    "nvfp4_amax_grid_x",
    "nvfp4_scale_buffer_bytes",
    "supports_hw_e2m1_sr",
]
