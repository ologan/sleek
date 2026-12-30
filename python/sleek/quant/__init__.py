# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Generic Blackwell quantization, BF16 stochastic rounding, 16-entry codebook, and Unified CuTe AOT linear primitives.

Layer-2 building blocks (100% PyTorch-free, zero external dependencies beyond NumPy) organized into:
  - ``_common``: codebooks (NF4/NVFP4), counter PRNG, BF16-SR, W4A16 linear, NumPy pack/dequant, snippet helpers.
  - ``_cute_ops`` / ``_cute_gemv`` / ``_cute_gemm``: Unified CuTe DSL 4.9 Blackwell kernel factories & AOT launchers.
  - ``_gemv``: ModelOpt NVFP4 / OCP MXFP8 dequant, batched GEMV, and heterogeneous multi-linear GEMV AOT dispatch.
  - ``_gemm``: Tier-2 pipelined on-the-fly dequant Tensor-Core GEMM (W4A16/W8A16) & Split-K reduction.
  - ``__init__``: Public API surface, validation, descriptor builders, precompilation, and zero-alloc CUDAGraph launchers.
"""
from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture
from .._aot import AotArtifact, precompile_cute_factories
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_not_capturing,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..dsl._core.blockscaled import BlockScaled, QuantPolicy
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
    supports_clc,
    supports_pdl,
    supports_v8_256b,
)
from ._blockscaled import BlockScaledTensor, quantize_blockscaled
from ._common import (
    _E4M3_DTYPES,
    _MAX_GRID_X,
    _MAX_GRID_Y,
    _MAX_U32,
    _MODELOPT_X_DTYPES,
    _NVFP4_W_DTYPES,
    _UE8M0_DTYPES,
    E2M1_CODEBOOK,
    NF4_CODEBOOK,
    NVFP4_CODEBOOK,
    _check_ptr_align,
    _choose_gemv_subwarp as _choose_gemv_subwarp,
    _choose_gemv_wpr as _choose_gemv_wpr,
    _normalize_modelopt_epilogue,
    _normalize_w4_fmt as _normalize_w4_fmt,
    bf16_u16_to_f32,
    dequantize_mxfp8_np,
    dequantize_nvfp4_modelopt_np,
    dequantize_w4_groupwise,
    e4m3fn_u8_to_f32_np,
    f32_to_bf16_u16,
    f32_to_e4m3fn_u8_np,
    list_w4a16_aot_specs,
    lowbias32_np,
    pack_mxfp8_np,
    pack_nvfp4_modelopt_np,
    pack_w4_groupwise,
    sr_f32_to_bf16_u16_np,
    supports_hw_bf16_sr,
    ue8m0_u8_to_f32_np,
    w4a16_linear,
)
from ._cute_ops import resolve_stream_handle, tensor_ptr_u64
from ._gemm import (
    _get_multi_linear_gemm_runner as _get_multi_linear_gemm_runner,
    _get_multi_linear_splitk_reduce_runner as _get_multi_linear_splitk_reduce_runner,
    _get_mxfp8_gemm_runner as _get_mxfp8_gemm_runner,
    _get_nvfp4_modelopt_gemm_runner as _get_nvfp4_modelopt_gemm_runner,
    _get_quant_splitk_reduce_runner as _get_quant_splitk_reduce_runner,
    choose_quant_gemm_config,
    launch_multi_linear_gemm,
    launch_quant_gemm,
    list_multi_linear_gemm_aot_specs,
    list_quant_gemm_aot_specs,
    multi_linear_gemm_scratch_shape,
)
from ._gemv import (
    _get_multi_linear_gemv_runner,
    _get_mxfp8_dequant_runner,
    _get_mxfp8_gemv_runner,
    _get_nvfp4_modelopt_dequant_runner,
    _get_nvfp4_modelopt_gemv_runner,
    list_multi_linear_aot_specs,
    list_quant_gemv_aot_specs,
)
from ._sparse_col import (
    ColumnQuantAudit,
    SparseColumnResidual,
    add_sparse_col_residual,
    audit_quant_columns,
    compute_smooth_scales,
    extract_sparse_col_residual,
    list_sparse_col_residual_aot_specs,
    precompile_sparse_col_residual_kernels,
)


def _validate_modelopt_epilogue(
    epilogue: str | None,
    epilogue_vec: Any,
    *,
    x_dt: str,
    N: int,
    out: Any,
    out_shape: tuple[int, ...],
    read_items: list[tuple[str, Any]],
    fn: str,
) -> tuple[str, Any | None]:
    epi = _normalize_modelopt_epilogue(epilogue, fn)
    if epi in ("none", "relu2"):
        if epilogue_vec is not None:
            raise ValueError(f"{fn}: epilogue_vec must be None when epilogue={epi!r}")
        return epi, None
    if epi == "row_mul":
        if epilogue_vec is None:
            raise ValueError(f"{fn}: epilogue='row_mul' requires epilogue_vec of shape {(N,)}")
        if tuple(int(v) for v in epilogue_vec.shape) != (N,):
            raise ValueError(
                f"{fn}: epilogue_vec shape {tuple(epilogue_vec.shape)} != expected {(N,)} for epilogue='row_mul'"
            )
        if not getattr(epilogue_vec, "is_cuda", False):
            raise TypeError(f"{fn}: epilogue_vec must live on CUDA")
        if hasattr(epilogue_vec, "is_contiguous") and not epilogue_vec.is_contiguous():
            raise ValueError(f"{fn}: epilogue_vec must be contiguous")
        if dtype_name(epilogue_vec) != x_dt:
            raise TypeError(f"{fn}: epilogue_vec must have dtype {x_dt}, got {dtype_name(epilogue_vec)}")
        _check_ptr_align("epilogue_vec", epilogue_vec, 4 if x_dt == "float32" else 2, fn)
        read_items.append(("epilogue_vec", epilogue_vec))
        return epi, epilogue_vec
    if epilogue_vec is None:
        if out is None:
            raise ValueError(
                f"{fn}: epilogue='res_add' with epilogue_vec=None requires 'out' to be provided"
            )
        return epi, ("u64", 0)
    if tuple(int(v) for v in epilogue_vec.shape) != out_shape:
        raise ValueError(
            f"{fn}: epilogue_vec shape {tuple(epilogue_vec.shape)} != expected {out_shape} for epilogue='res_add'"
        )
    if not getattr(epilogue_vec, "is_cuda", False):
        raise TypeError(f"{fn}: epilogue_vec must live on CUDA")
    if hasattr(epilogue_vec, "is_contiguous") and not epilogue_vec.is_contiguous():
        raise ValueError(f"{fn}: epilogue_vec must be contiguous")
    if dtype_name(epilogue_vec) != x_dt:
        raise TypeError(f"{fn}: epilogue_vec must have dtype {x_dt}, got {dtype_name(epilogue_vec)}")
    _check_ptr_align("epilogue_vec", epilogue_vec, 4 if x_dt == "float32" else 2, fn)
    read_items.append(("epilogue_vec", epilogue_vec))
    return epi, epilogue_vec


def _resolve_scale2_arg(scale2: Any, fn_name: str) -> tuple[Any, float, Any | None]:
    """Normalize ``weight_scale_2_f32`` (float or 0-D/1-elem Tensor) without forcing DtoH sync."""
    if getattr(scale2, "is_cuda", False):
        if int(scale2.numel()) != 1:
            raise ValueError(f"{fn_name}: weight_scale_2_f32 tensor must have 1 element, got shape {tuple(scale2.shape)}")
        if dtype_name(scale2) != "float32":
            raise TypeError(f"{fn_name}: CUDA weight_scale_2_f32 must be float32, got {dtype_name(scale2)}")
        if hasattr(scale2, "is_contiguous") and not scale2.is_contiguous():
            raise ValueError(f"{fn_name}: weight_scale_2_f32 must be contiguous")
        _check_ptr_align("weight_scale_2_f32", scale2, 4, fn_name)
        return scale2, 1.0, scale2
    if hasattr(scale2, "cpu") and hasattr(scale2, "numpy"):
        arr = scale2.cpu().numpy().reshape(-1)
        if arr.size != 1:
            raise ValueError(f"{fn_name}: weight_scale_2_f32 tensor must have 1 element, got shape {arr.shape}")
        return ("u64", 0), float(arr[0]), None
    if isinstance(scale2, np.ndarray):
        arr = scale2.reshape(-1)
        if arr.size != 1:
            raise ValueError(f"{fn_name}: weight_scale_2_f32 array must have 1 element, got shape {scale2.shape}")
        return ("u64", 0), float(arr[0]), None
    return ("u64", 0), float(scale2), None


def nvfp4_modelopt_dequant_bf16(
    weight_u8: Any,
    weight_scale_e4m3: Any,
    weight_scale_2_f32: Any,
    *,
    out: Any = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """Unified CuTe AOT Blackwell ModelOpt NVFP4 -> BF16 dequantization (``0 B`` spills, PDL, ``CUDAGraph``-safe).

    Computes ``out[n, k] = bfloat16(e2m1(q[n, k]) * e4m3(weight_scale[n, k // 16]) * weight_scale_2)``.
    """
    fn = "nvfp4_modelopt_dequant_bf16"
    if len(weight_u8.shape) != 2:
        raise ValueError(f"{fn}: weight_u8 must be 2-D [N, K//2], got {tuple(weight_u8.shape)}")
    N, half_k = (int(v) for v in weight_u8.shape)
    K = half_k * 2
    if N < 1 or K <= 0 or (K % 16) != 0:
        raise ValueError(f"{fn}: requires N >= 1 and K a positive multiple of 16, got N={N}, K={K}")
    if tuple(int(v) for v in weight_scale_e4m3.shape) != (N, K // 16):
        raise ValueError(
            f"{fn}: weight_scale_e4m3 shape {tuple(weight_scale_e4m3.shape)} != expected {(N, K // 16)}"
        )

    for nm, t, dts in (
        ("weight_u8", weight_u8, _NVFP4_W_DTYPES),
        ("weight_scale_e4m3", weight_scale_e4m3, _E4M3_DTYPES),
    ):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"{fn}: {nm} must be contiguous")
        if dtype_name(t) not in dts:
            raise TypeError(f"{fn}: {nm} dtype must be in {dts}, got {dtype_name(t)}")

    _check_ptr_align("weight_u8", weight_u8, 8, fn)
    s2_ptr, s2_val, s2_cuda = _resolve_scale2_arg(weight_scale_2_f32, fn)
    read_items: list[tuple[str, Any]] = [
        ("weight_u8", weight_u8),
        ("weight_scale_e4m3", weight_scale_e4m3),
    ]
    if s2_cuda is not None:
        read_items.append(("weight_scale_2_f32", s2_cuda))

    dev_items = list(read_items)
    if out is not None:
        if tuple(int(v) for v in out.shape) != (N, K):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(N, K)}")
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn}: out must live on CUDA")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if dtype_name(out) != "bfloat16":
            raise TypeError(f"{fn}: out must be bfloat16, got {dtype_name(out)}")
        _check_ptr_align("out", out, 16, fn)
        _check_writable("out", out, fn)
        for rn, rb in read_items:
            if _ranges_overlap(out, rb):
                raise ValueError(f"{fn}: out must not alias or overlap {rn}")
        dev_items.append(("out", out))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    ngroups = N * (K // 16)
    if ngroups > _MAX_U32:
        raise ValueError(f"{fn}: ngroups={ngroups} exceeds uint32 max ({_MAX_U32})")

    alloc_ref = _pick_stream_ref(read_items)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if out is None:
        _check_not_capturing(fn, "out", hint="pre-allocate 'out' outside sleek.cuda.graph(...)")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (N, K), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)

    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    runner = _get_nvfp4_modelopt_dequant_runner(eff_target, use_pdl)
    if _capture.depth > 0:
        _capture.keep(*(t for _, t in read_items), out)
    runner.launch(
        st_handle,
        tensor_ptr_u64(weight_u8),
        tensor_ptr_u64(weight_scale_e4m3),
        tensor_ptr_u64(s2_ptr),
        float(s2_val),
        tensor_ptr_u64(out),
        int(ngroups),
        (ngroups + 127) // 128,
        keep_tensors=(*(t for _, t in read_items), out),
    )
    _bump_version(out)
    return out


def mxfp8_dequant_bf16(
    weight_e4m3: Any,
    weight_scale_u8: Any,
    *,
    out: Any = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
):
    """Unified CuTe AOT Blackwell MXFP8 (E4M3FN + UE8M0 group-32) -> BF16 dequantization (``0 B`` spills, PDL)."""
    fn = "mxfp8_dequant_bf16"
    if len(weight_e4m3.shape) != 2:
        raise ValueError(f"{fn}: weight_e4m3 must be 2-D [N, K], got {tuple(weight_e4m3.shape)}")
    N, K = (int(v) for v in weight_e4m3.shape)
    if N < 1 or K <= 0 or (K % 32) != 0:
        raise ValueError(f"{fn}: requires N >= 1 and K a positive multiple of 32, got N={N}, K={K}")
    if tuple(int(v) for v in weight_scale_u8.shape) != (N, K // 32):
        raise ValueError(
            f"{fn}: weight_scale_u8 shape {tuple(weight_scale_u8.shape)} != expected {(N, K // 32)}"
        )

    for nm, t, dts in (
        ("weight_e4m3", weight_e4m3, _E4M3_DTYPES),
        ("weight_scale_u8", weight_scale_u8, _UE8M0_DTYPES),
    ):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"{fn}: {nm} must be contiguous")
        if dtype_name(t) not in dts:
            raise TypeError(f"{fn}: {nm} dtype must be in {dts}, got {dtype_name(t)}")

    _check_ptr_align("weight_e4m3", weight_e4m3, 16, fn)
    read_items: list[tuple[str, Any]] = [
        ("weight_e4m3", weight_e4m3),
        ("weight_scale_u8", weight_scale_u8),
    ]
    dev_items = list(read_items)
    if out is not None:
        if tuple(int(v) for v in out.shape) != (N, K):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(N, K)}")
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn}: out must live on CUDA")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if dtype_name(out) != "bfloat16":
            raise TypeError(f"{fn}: out must be bfloat16, got {dtype_name(out)}")
        _check_ptr_align("out", out, 16, fn)
        _check_writable("out", out, fn)
        for rn, rb in read_items:
            if _ranges_overlap(out, rb):
                raise ValueError(f"{fn}: out must not alias or overlap {rn}")
        dev_items.append(("out", out))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    nhalves = N * (K // 16)
    if nhalves > _MAX_U32:
        raise ValueError(f"{fn}: nhalves={nhalves} exceeds uint32 max ({_MAX_U32})")

    alloc_ref = _pick_stream_ref(read_items)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if out is None:
        _check_not_capturing(fn, "out", hint="pre-allocate 'out' outside sleek.cuda.graph(...)")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (N, K), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)

    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    runner = _get_mxfp8_dequant_runner(eff_target, use_pdl)
    if _capture.depth > 0:
        _capture.keep(weight_e4m3, weight_scale_u8, out)
    runner.launch(
        st_handle,
        tensor_ptr_u64(weight_e4m3),
        tensor_ptr_u64(weight_scale_u8),
        tensor_ptr_u64(out),
        int(nhalves),
        (nhalves + 127) // 128,
        keep_tensors=(weight_e4m3, weight_scale_u8, out),
    )
    _bump_version(out)
    return out


def _should_use_quant_gemv(
    M: int,
    N: int,
    K: int,
    split_k: int | str,
    *,
    can_split_k: bool,
    kind: str = "mxfp8",
    x_dt: str = "bfloat16",
    fn_name: str = "quant_linear",
) -> bool:
    """Select swizzled SMEM GEMV vs Tier-2 pipelined Tensor-Core GEMM (+ Split-K)."""
    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {split_k!r}")
    elif isinstance(split_k, bool) or not isinstance(split_k, int):
        raise TypeError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {type(split_k).__name__}")
    else:
        if split_k < 1 or split_k > 65535:
            raise ValueError(f"{fn_name}: split_k must be in 1..65535, got {split_k}")
        if split_k > 1:
            return False
        if split_k == 1 and M <= 8:
            return True
    if M <= 4:
        return True
    if M <= 8:
        # Cold-L2 Blackwell crossover (sm_120a): NVFP4 SIMT e2m1 decode hits an occupancy/SM-pipe
        # cliff at b_tile=8 (M=5..8), where Tier-2 Split-K TC GEMM (tile_m=16) wins 1.10x-2.06x
        # across N>=256, K>=256. MXFP8 e4m3 decode stays faster on SMEM GEMV through M=8.
        if (
            kind == "nvfp4_modelopt"
            and can_split_k
            and x_dt in ("bfloat16", "float16")
            and N >= 256
            and K >= 256
        ):
            return False
        return True
    return (not can_split_k) and N <= 512 and M <= 32 and K >= 256


def nvfp4_modelopt_linear(
    x: Any,
    weight_u8: Any,
    weight_scale_e4m3: Any,
    weight_scale_2_f32: Any,
    *,
    bias: Any = None,
    out: Any = None,
    pdl: bool = True,
    scratch_bf16: Any = None,
    epilogue: str = "none",
    epilogue_vec: Any = None,
    use_clc: bool = False,
    workspace: Any = None,
    split_k: int | str = "auto",
    target: str | None = None,
    stream: Any = None,
):
    """Unified CuTe AOT Blackwell ModelOpt NVFP4 inference linear: ``out = epilogue(x @ W^T (+ bias))``.

    Dequantizes ``W[n, k] = e2m1(q[n, k]) * e4m3(weight_scale[n, k // 16]) * weight_scale_2``
    on-the-fly with ZERO scratch HBM allocations (Tier-1A SMEM GEMV for decode ``M <= 4`` or
    explicit ``split_k=1`` up to ``M <= 8`` with 0-bit exact parity; Tier-2 pipelined Split-K
    Tensor-Core GEMM for ``M >= 5`` on ``N >= 256, K >= 256`` BF16/FP16 and all ``M > 8``).
    """
    _ = scratch_bf16
    fn = "nvfp4_modelopt_linear"
    if len(x.shape) < 2:
        raise ValueError(f"{fn}: x must be >= 2-D [..., K], got {tuple(x.shape)}")
    K = int(x.shape[-1])
    out_prefix = tuple(int(v) for v in x.shape[:-1])
    M = 1
    for d in out_prefix:
        M *= d

    if len(weight_u8.shape) != 2:
        raise ValueError(f"{fn}: weight_u8 must be 2-D [N, K//2], got {tuple(weight_u8.shape)}")
    N, half_k = (int(v) for v in weight_u8.shape)
    if M < 1 or N < 1 or K <= 0 or (K % 32) != 0 or half_k * 2 != K:
        raise ValueError(
            f"{fn}: requires M >= 1, N >= 1, K % 32 == 0 matching weight_u8; "
            f"got M={M}, N={N}, K={K}, weight_u8={tuple(weight_u8.shape)}"
        )
    if tuple(int(v) for v in weight_scale_e4m3.shape) != (N, K // 16):
        raise ValueError(
            f"{fn}: weight_scale_e4m3 shape {tuple(weight_scale_e4m3.shape)} != expected {(N, K // 16)}"
        )

    for nm, t, dts in (
        ("x", x, _MODELOPT_X_DTYPES),
        ("weight_u8", weight_u8, _NVFP4_W_DTYPES),
        ("weight_scale_e4m3", weight_scale_e4m3, _E4M3_DTYPES),
    ):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"{fn}: {nm} must be contiguous")
        if dtype_name(t) not in dts:
            raise TypeError(f"{fn}: {nm} dtype must be in {dts}, got {dtype_name(t)}")

    _check_ptr_align("x", x, 16, fn)
    _check_ptr_align("weight_u8", weight_u8, 16, fn)
    _check_ptr_align("weight_scale_e4m3", weight_scale_e4m3, 2, fn)

    x_dt = dtype_name(x)
    s2_ptr, s2_val, s2_cuda = _resolve_scale2_arg(weight_scale_2_f32, fn)
    read_items: list[tuple[str, Any]] = [
        ("x", x),
        ("weight_u8", weight_u8),
        ("weight_scale_e4m3", weight_scale_e4m3),
    ]
    if s2_cuda is not None:
        read_items.append(("weight_scale_2_f32", s2_cuda))

    bias_dt = "none"
    if bias is not None:
        if tuple(int(v) for v in bias.shape) != (N,):
            raise ValueError(f"{fn}: bias shape {tuple(bias.shape)} != expected {(N,)}")
        if not getattr(bias, "is_cuda", False):
            raise TypeError(f"{fn}: bias must live on CUDA")
        if hasattr(bias, "is_contiguous") and not bias.is_contiguous():
            raise ValueError(f"{fn}: bias must be contiguous")
        bias_dt = dtype_name(bias)
        if bias_dt not in _MODELOPT_X_DTYPES:
            raise TypeError(f"{fn}: bias dtype must be in {_MODELOPT_X_DTYPES}, got {bias_dt}")
        _check_ptr_align("bias", bias, 4 if bias_dt == "float32" else 2, fn)
        read_items.append(("bias", bias))

    out_shape = (*out_prefix, N)
    epi, epi_arg = _validate_modelopt_epilogue(
        epilogue,
        epilogue_vec,
        x_dt=x_dt,
        N=N,
        out=out,
        out_shape=out_shape,
        read_items=read_items,
        fn=fn,
    )

    dev_items = list(read_items)
    if out is not None:
        if tuple(int(v) for v in out.shape) != out_shape:
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {out_shape}")
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn}: out must live on CUDA")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if dtype_name(out) != x_dt:
            raise TypeError(f"{fn}: out must have dtype {x_dt}, got {dtype_name(out)}")
        _check_ptr_align("out", out, 4 if x_dt == "float32" else 2, fn)
        _check_writable("out", out, fn)
        for rn, rb in read_items:
            if _ranges_overlap(out, rb):
                if epi == "res_add" and rn == "epilogue_vec" and int(out.data_ptr()) == int(rb.data_ptr()):
                    continue
                raise ValueError(f"{fn}: out must not alias or overlap {rn}")
        dev_items.append(("out", out))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if M > _MAX_U32 or N > _MAX_U32 or K > _MAX_U32:
        raise ValueError(f"{fn}: M, N, K must fit in uint32, got M={M}, N={N}, K={K}")
    can_sk = (K % 64) == 0 and (workspace is not None or _capture.depth == 0)
    use_gemv = _should_use_quant_gemv(
        M, N, K, split_k, can_split_k=can_sk, kind="nvfp4_modelopt", x_dt=x_dt, fn_name=fn
    )
    if use_gemv:
        b_tile = 1 if M == 1 else (4 if M <= 4 else 8)
        wpr = _choose_gemv_wpr(N, K, b_tile)
        sw = 32 if wpr > 1 else _choose_gemv_subwarp("nvfp4_modelopt", N, K)
        rows_per_cta = (4 // wpr) if sw == 32 else (128 // sw)
        grid_x = (N + rows_per_cta - 1) // rows_per_cta
        grid_y = (M + b_tile - 1) // b_tile
        if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_Y:
            raise ValueError(
                f"{fn}: launch grid ({grid_x}, {grid_y}) exceeds CUDA limits "
                f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_Y})"
            )
    else:
        tm_est = 16 if M <= 16 else (32 if M <= 32 else 64)
        gx_est = (N + 63) // 64
        gy_est = (M + tm_est - 1) // tm_est
        if gx_est > _MAX_GRID_X or gy_est > _MAX_GRID_Y:
            raise ValueError(
                f"{fn}: launch grid ({gx_est}, {gy_est}) exceeds CUDA limits "
                f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_Y})"
            )

    alloc_ref = _pick_stream_ref(read_items)
    stream_items = (
        [*dev_items, ("workspace", workspace)]
        if (workspace is not None and hasattr(workspace, "data_ptr"))
        else dev_items
    )
    stream_ref = _pick_stream_ref(stream_items)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if out is None:
        _check_not_capturing(fn, "out", hint="pre-allocate 'out' outside sleek.cuda.graph(...)")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, out_shape, dtype=x_dt)
            _record_foreign_stream(out, foreign_ext)

    if use_gemv:
        eff_clc = bool(use_clc) and b_tile == 1 and wpr == 1 and sw == 32 and supports_clc(eff_target)
        runner = _get_nvfp4_modelopt_gemv_runner(
            eff_target,
            x_dt,
            bias_dt,
            b_tile,
            use_pdl,
            epilogue=epi,
            warps_per_row=wpr,
            subwarp=sw,
            use_clc=eff_clc,
        )
        st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
        if _capture.depth > 0:
            _capture.keep(*(t for _, t in read_items), out)
        runner.launch(
            st_handle,
            tensor_ptr_u64(x),
            tensor_ptr_u64(weight_u8),
            tensor_ptr_u64(weight_scale_e4m3),
            tensor_ptr_u64(s2_ptr),
            float(s2_val),
            tensor_ptr_u64(out),
            tensor_ptr_u64(bias),
            tensor_ptr_u64(epi_arg),
            int(M),
            int(N),
            int(K),
            grid_x,
            grid_y,
            keep_tensors=(*(t for _, t in read_items), out),
        )
    else:
        launch_quant_gemm(
            "nvfp4_modelopt",
            x=x,
            w=weight_u8,
            sc=weight_scale_e4m3,
            s2_ptr=s2_ptr,
            s2_val=s2_val,
            out=out,
            M=int(M),
            N=int(N),
            K=int(K),
            x_dt=x_dt,
            bias=bias,
            bias_dt=bias_dt,
            epi=epi,
            epi_arg=epi_arg,
            eff_target=eff_target,
            eff_stream=eff_stream,
            use_pdl=use_pdl,
            workspace=workspace,
            split_k=split_k,
        )
    _bump_version(out)
    return out


def mxfp8_linear_infer(
    x: Any,
    weight_e4m3: Any,
    weight_scale_u8: Any,
    *,
    bias: Any = None,
    out: Any = None,
    pdl: bool = True,
    scratch_bf16: Any = None,
    epilogue: str = "none",
    epilogue_vec: Any = None,
    use_clc: bool = False,
    workspace: Any = None,
    split_k: int | str = "auto",
    target: str | None = None,
    stream: Any = None,
):
    """Unified CuTe AOT Blackwell MXFP8 inference linear: ``out = epilogue(x @ W^T (+ bias))``."""
    _ = scratch_bf16
    fn = "mxfp8_linear_infer"
    if len(x.shape) < 2:
        raise ValueError(f"{fn}: x must be >= 2-D [..., K], got {tuple(x.shape)}")
    K = int(x.shape[-1])
    out_prefix = tuple(int(v) for v in x.shape[:-1])
    M = 1
    for d in out_prefix:
        M *= d

    if len(weight_e4m3.shape) != 2:
        raise ValueError(f"{fn}: weight_e4m3 must be 2-D [N, K], got {tuple(weight_e4m3.shape)}")
    N, wK = (int(v) for v in weight_e4m3.shape)
    if M < 1 or N < 1 or K <= 0 or (K % 32) != 0 or wK != K:
        raise ValueError(
            f"{fn}: requires M >= 1, N >= 1, K % 32 == 0 matching weight_e4m3; "
            f"got M={M}, N={N}, K={K}, weight_e4m3={tuple(weight_e4m3.shape)}"
        )
    if tuple(int(v) for v in weight_scale_u8.shape) != (N, K // 32):
        raise ValueError(
            f"{fn}: weight_scale_u8 shape {tuple(weight_scale_u8.shape)} != expected {(N, K // 32)}"
        )

    for nm, t, dts in (
        ("x", x, _MODELOPT_X_DTYPES),
        ("weight_e4m3", weight_e4m3, _E4M3_DTYPES),
        ("weight_scale_u8", weight_scale_u8, _UE8M0_DTYPES),
    ):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"{fn}: {nm} must be contiguous")
        if dtype_name(t) not in dts:
            raise TypeError(f"{fn}: {nm} dtype must be in {dts}, got {dtype_name(t)}")

    _check_ptr_align("x", x, 16, fn)
    _check_ptr_align("weight_e4m3", weight_e4m3, 16, fn)

    x_dt = dtype_name(x)
    read_items: list[tuple[str, Any]] = [
        ("x", x),
        ("weight_e4m3", weight_e4m3),
        ("weight_scale_u8", weight_scale_u8),
    ]

    bias_dt = "none"
    if bias is not None:
        if tuple(int(v) for v in bias.shape) != (N,):
            raise ValueError(f"{fn}: bias shape {tuple(bias.shape)} != expected {(N,)}")
        if not getattr(bias, "is_cuda", False):
            raise TypeError(f"{fn}: bias must live on CUDA")
        if hasattr(bias, "is_contiguous") and not bias.is_contiguous():
            raise ValueError(f"{fn}: bias must be contiguous")
        bias_dt = dtype_name(bias)
        if bias_dt not in _MODELOPT_X_DTYPES:
            raise TypeError(f"{fn}: bias dtype must be in {_MODELOPT_X_DTYPES}, got {bias_dt}")
        _check_ptr_align("bias", bias, 4 if bias_dt == "float32" else 2, fn)
        read_items.append(("bias", bias))

    out_shape = (*out_prefix, N)
    epi, epi_arg = _validate_modelopt_epilogue(
        epilogue,
        epilogue_vec,
        x_dt=x_dt,
        N=N,
        out=out,
        out_shape=out_shape,
        read_items=read_items,
        fn=fn,
    )

    dev_items = list(read_items)
    if out is not None:
        if tuple(int(v) for v in out.shape) != out_shape:
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {out_shape}")
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn}: out must live on CUDA")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if dtype_name(out) != x_dt:
            raise TypeError(f"{fn}: out must have dtype {x_dt}, got {dtype_name(out)}")
        _check_ptr_align("out", out, 4 if x_dt == "float32" else 2, fn)
        _check_writable("out", out, fn)
        for rn, rb in read_items:
            if _ranges_overlap(out, rb):
                if epi == "res_add" and rn == "epilogue_vec" and int(out.data_ptr()) == int(rb.data_ptr()):
                    continue
                raise ValueError(f"{fn}: out must not alias or overlap {rn}")
        dev_items.append(("out", out))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if M > _MAX_U32 or N > _MAX_U32 or K > _MAX_U32:
        raise ValueError(f"{fn}: M, N, K must fit in uint32, got M={M}, N={N}, K={K}")
    can_sk = (K % 64) == 0 and (workspace is not None or _capture.depth == 0)
    use_gemv = _should_use_quant_gemv(M, N, K, split_k, can_split_k=can_sk, kind="mxfp8", x_dt=x_dt, fn_name=fn)
    if use_gemv:
        b_tile = 1 if M == 1 else (4 if M <= 4 else 8)
        wpr = _choose_gemv_wpr(N, K, b_tile)
        sw = 32 if wpr > 1 else _choose_gemv_subwarp("mxfp8", N, K)
        rows_per_cta = (4 // wpr) if sw == 32 else (128 // sw)
        grid_x = (N + rows_per_cta - 1) // rows_per_cta
        grid_y = (M + b_tile - 1) // b_tile
        if grid_x > _MAX_GRID_X or grid_y > _MAX_GRID_Y:
            raise ValueError(
                f"{fn}: launch grid ({grid_x}, {grid_y}) exceeds CUDA limits "
                f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_Y})"
            )
    else:
        tm_est = 16 if M <= 16 else (32 if M <= 32 else 64)
        gx_est = (N + 63) // 64
        gy_est = (M + tm_est - 1) // tm_est
        if gx_est > _MAX_GRID_X or gy_est > _MAX_GRID_Y:
            raise ValueError(
                f"{fn}: launch grid ({gx_est}, {gy_est}) exceeds CUDA limits "
                f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_Y})"
            )

    alloc_ref = _pick_stream_ref(read_items)
    stream_items = (
        [*dev_items, ("workspace", workspace)]
        if (workspace is not None and hasattr(workspace, "data_ptr"))
        else dev_items
    )
    stream_ref = _pick_stream_ref(stream_items)
    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if out is None:
        _check_not_capturing(fn, "out", hint="pre-allocate 'out' outside sleek.cuda.graph(...)")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, out_shape, dtype=x_dt)
            _record_foreign_stream(out, foreign_ext)

    if use_gemv:
        use_v8 = (
            supports_v8_256b(eff_target)
            and b_tile == 1
            and sw == 32
            and wpr in (1, 2)
            and (K % (wpr * 1024)) == 0
            and (int(weight_e4m3.data_ptr()) & 31) == 0
        )
        eff_clc = bool(use_clc) and b_tile == 1 and wpr == 1 and sw == 32 and supports_clc(eff_target)
        runner = _get_mxfp8_gemv_runner(
            eff_target,
            x_dt,
            bias_dt,
            b_tile,
            use_pdl,
            epilogue=epi,
            warps_per_row=wpr,
            subwarp=sw,
            v8_256b=use_v8,
            use_clc=eff_clc,
        )
        st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
        if _capture.depth > 0:
            _capture.keep(*(t for _, t in read_items), out)
        runner.launch(
            st_handle,
            tensor_ptr_u64(x),
            tensor_ptr_u64(weight_e4m3),
            tensor_ptr_u64(weight_scale_u8),
            tensor_ptr_u64(out),
            tensor_ptr_u64(bias),
            tensor_ptr_u64(epi_arg),
            int(M),
            int(N),
            int(K),
            grid_x,
            grid_y,
            keep_tensors=(*(t for _, t in read_items), out),
        )
    else:
        launch_quant_gemm(
            "mxfp8",
            x=x,
            w=weight_e4m3,
            sc=weight_scale_u8,
            s2_ptr=("u64", 0),
            s2_val=1.0,
            out=out,
            M=int(M),
            N=int(N),
            K=int(K),
            x_dt=x_dt,
            bias=bias,
            bias_dt=bias_dt,
            epi=epi,
            epi_arg=epi_arg,
            eff_target=eff_target,
            eff_stream=eff_stream,
            use_pdl=use_pdl,
            workspace=workspace,
            split_k=split_k,
        )
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# Heterogeneous Single-Launch Mixed-Format Multi-Linear GEMV (BF16 + MXFP8 + NVFP4)
# ---------------------------------------------------------------------------

_MULTI_FMT_TO_ID: dict[Any, int] = {
    0: 0,
    "bf16": 0,
    "bfloat16": 0,
    1: 1,
    "mxfp8": 1,
    2: 2,
    "nvfp4": 2,
}


def _resolve_ptr_u64(val: Any, name: str, fn: str) -> int:
    if val is None:
        return 0
    if isinstance(val, int) and not isinstance(val, bool):
        if val < 0:
            raise ValueError(f"{fn}: {name} pointer must be >= 0, got {val}")
        return int(val)
    if hasattr(val, "data_ptr"):
        return int(val.data_ptr())
    raise TypeError(f"{fn}: {name} must be an int address, Tensor, or None, got {type(val).__name__}")


def build_multi_linear_desc(
    segments: Sequence[Mapping[str, Any]],
    *,
    rows_per_cta: int = 4,
) -> tuple[np.ndarray, int]:
    """Build static GPU descriptor table ``np.uint64[n_segs, 8]`` and ``total_ctas`` for
    :func:`multi_linear_gemv` (``rows_per_cta=4``) or :func:`multi_linear_gemm` (``rows_per_cta=64``).
    """
    fn = "build_multi_linear_desc"
    if isinstance(rows_per_cta, bool) or not isinstance(rows_per_cta, int):
        raise TypeError(f"{fn}: rows_per_cta must be an int in (4, 64), got {type(rows_per_cta).__name__}")
    if rows_per_cta not in (4, 64):
        raise ValueError(f"{fn}: rows_per_cta must be in (4, 64), got {rows_per_cta}")
    rpc = int(rows_per_cta)
    n_segs = len(segments)
    desc = np.zeros((n_segs, 8), dtype=np.uint64)
    cta_cur = 0
    for idx, seg in enumerate(segments):
        raw_fmt = seg["fmt"]
        fmt_key = raw_fmt.strip().lower() if isinstance(raw_fmt, str) else int(raw_fmt)
        if fmt_key not in _MULTI_FMT_TO_ID:
            raise ValueError(f"{fn}: segment {idx} unsupported fmt {raw_fmt!r}")
        fmt_id = _MULTI_FMT_TO_ID[fmt_key]
        N_s = int(seg["N"] if "N" in seg else seg["out_features"])
        if N_s <= 0 or N_s >= (1 << 32):
            raise ValueError(f"{fn}: segment {idx} N must be in [1, 2^32-1], got {N_s}")
        out_stride = int(seg.get("out_stride", N_s))
        if out_stride <= 0 or out_stride >= (1 << 32):
            raise ValueError(f"{fn}: segment {idx} out_stride must be in [1, 2^32-1], got {out_stride}")
        w_ptr = _resolve_ptr_u64(seg.get("w_ptr", seg.get("weight")), "w_ptr", fn)
        sc_ptr = _resolve_ptr_u64(seg.get("sc_ptr", seg.get("weight_scale")), "sc_ptr", fn)
        s2_ptr = _resolve_ptr_u64(seg.get("s2_ptr", seg.get("weight_scale_2")), "s2_ptr", fn)
        out_ptr = _resolve_ptr_u64(seg.get("out_ptr", seg.get("out")), "out_ptr", fn)
        col_off = int(seg.get("out_col_offset", 0))
        if col_off < 0:
            raise ValueError(f"{fn}: segment {idx} out_col_offset must be >= 0, got {col_off}")
        out_ptr += col_off * 2
        bias_ptr = _resolve_ptr_u64(seg.get("bias_ptr", seg.get("bias")), "bias_ptr", fn)

        if (w_ptr & 15) != 0:
            raise ValueError(f"{fn}: segment {idx} w_ptr must be 16-byte aligned")
        if fmt_id == 2 and (sc_ptr & 1) != 0:
            raise ValueError(f"{fn}: segment {idx} nvfp4 sc_ptr must be 2-byte aligned")
        if fmt_id == 2 and (s2_ptr & 3) != 0:
            raise ValueError(f"{fn}: segment {idx} nvfp4 s2_ptr must be 4-byte aligned")
        if (out_ptr & 1) != 0:
            raise ValueError(f"{fn}: segment {idx} out_ptr must be 2-byte aligned")
        if (bias_ptr & 1) != 0:
            raise ValueError(f"{fn}: segment {idx} bias_ptr must be 2-byte aligned")

        cta_cnt = (N_s + rpc - 1) // rpc
        cta_end = cta_cur + cta_cnt
        if cta_end >= (1 << 32):
            raise ValueError(f"{fn}: total_ctas overflowed uint32 ({cta_end})")

        desc[idx, 0] = np.uint64((cta_cur & 0xFFFFFFFF) | (cta_end << 32))
        desc[idx, 1] = np.uint64((fmt_id & 0xFFFFFFFF) | (N_s << 32))
        desc[idx, 2] = np.uint64(out_stride & 0xFFFFFFFF)
        desc[idx, 3] = np.uint64(w_ptr)
        desc[idx, 4] = np.uint64(sc_ptr)
        desc[idx, 5] = np.uint64(s2_ptr)
        desc[idx, 6] = np.uint64(out_ptr)
        desc[idx, 7] = np.uint64(bias_ptr)
        cta_cur = cta_end

    return np.ascontiguousarray(desc, dtype=np.uint64), int(cta_cur)


def multi_linear_gemv(
    x: Any,
    desc_gpu: Any,
    total_ctas: int,
    n_segs: int,
    *,
    M: int | None = None,
    use_clc: bool | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch heterogeneous mixed-format multi-projection GEMV (BF16 + MXFP8 + NVFP4) from a static GPU descriptor."""
    fn = "multi_linear_gemv"
    if len(x.shape) != 2:
        raise ValueError(f"{fn}: expected 2-D x[M, K], got {tuple(x.shape)}")
    for nm, t, allowed in (("x", x, ("bfloat16",)), ("desc_gpu", desc_gpu, ("uint64", "int64"))):
        if not getattr(t, "is_cuda", False):
            raise TypeError(f"{fn}: {nm} must live on CUDA")
        if hasattr(t, "is_contiguous") and not t.is_contiguous():
            raise ValueError(f"{fn}: {nm} must be contiguous")
        dt = dtype_name(t)
        if dt not in allowed:
            raise TypeError(f"{fn}: {nm} must have dtype in {allowed}, got {dt!r}")
    _check_ptr_align("x", x, 16, fn)
    _check_ptr_align("desc_gpu", desc_gpu, 8, fn)
    Mx, K = int(x.shape[0]), int(x.shape[1])
    if K <= 0 or (K % 32) != 0:
        raise ValueError(f"{fn}: requires K > 0 and K % 32 == 0, got K={K}")
    m_eff = Mx if M is None else int(M)
    if m_eff < 0 or m_eff > Mx:
        raise ValueError(f"{fn}: M={m_eff} out of range [0, {Mx}]")
    t_ctas = int(total_ctas)
    ns = int(n_segs)
    if ns > 0 and int(desc_gpu.numel()) < ns * 8:
        raise ValueError(f"{fn}: desc_gpu numel {int(desc_gpu.numel())} < required {ns * 8} for n_segs={ns}")
    dev_items = [("x", x), ("desc_gpu", desc_gpu)]
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if m_eff == 0 or t_ctas <= 0 or ns <= 0:
        return
    if m_eff > _MAX_U32 or K > _MAX_U32 or ns > _MAX_U32:
        raise ValueError(f"{fn}: M, K, n_segs must fit in uint32, got M={m_eff}, K={K}, n_segs={ns}")
    bt = 1 if m_eff == 1 else (4 if m_eff <= 4 else 8)
    grid_y = (m_eff + bt - 1) // bt
    if t_ctas > _MAX_GRID_X or grid_y > _MAX_GRID_Y:
        raise ValueError(
            f"{fn}: launch grid ({t_ctas}, {grid_y}) exceeds CUDA limits "
            f"(grid_x <= {_MAX_GRID_X}, grid_y <= {_MAX_GRID_Y})"
        )
    eff_target = str(resolve_target(target))
    st_handle = resolve_stream_handle(ref=_pick_stream_ref(dev_items), stream=stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    if use_clc is None:
        eff_clc = (bt == 1) and supports_clc(eff_target)
    else:
        eff_clc = bool(use_clc) and (bt == 1) and supports_clc(eff_target)
    runner = _get_multi_linear_gemv_runner(eff_target, bt, eff_clc, use_pdl)
    if _capture.depth > 0:
        _capture.keep(x, desc_gpu)
    runner.launch(
        st_handle,
        tensor_ptr_u64(x),
        tensor_ptr_u64(desc_gpu),
        int(m_eff),
        int(K),
        int(ns),
        t_ctas,
        grid_y,
        keep_tensors=(x, desc_gpu),
    )


def multi_linear_gemm(
    x: Any,
    desc_gpu: Any,
    total_ctas: int,
    n_segs: int,
    *,
    M: int | None = None,
    split_k: int = 1,
    scratch: Any = None,
    keep_tensors: tuple[Any, ...] | list[Any] = (),
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch heterogeneous mixed-format multi-projection TC GEMM (BF16 + MXFP8 + NVFP4) from a static GPU descriptor."""
    launch_multi_linear_gemm(
        x,
        desc_gpu,
        total_ctas,
        n_segs,
        M=M,
        split_k=split_k,
        scratch=scratch,
        keep_tensors=keep_tensors,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def precompile_quant_kernels(
    target: str,
    *,
    pdl: bool | None = None,
    include_gemm: bool = True,
    include_gemv: bool = True,
    include_multi_linear: bool = True,
    include_w4a16: bool = False,
    include_sparse_col_residual: bool = False,
    gemv_epilogues: Sequence[str] = ("none",),
    gemv_bias_dtypes: Sequence[str] = ("none",),
    gemv_b_tiles: Sequence[int] = (1, 4, 8),
    gemv_warps_per_rows: Sequence[int] = (1, 2, 4),
    gemv_subwarps: Sequence[int] = (32,),
    w4a16_group_sizes: Sequence[int] = (32, 64),
    w4a16_fmts: Sequence[str] = ("nvfp4",),
    w4a16_scale_dtypes: Sequence[str] = ("bfloat16",),
    w4a16_b_tiles: Sequence[int] = (1, 4),
    sparse_col_dtypes: Sequence[str] = ("bfloat16",),
    sparse_col_epilogues: Sequence[str] = ("none", "relu2"),
    max_workers: int | None = None,
    cache_dir: str | Path | None = None,
) -> list[AotArtifact]:
    """Precompile Unified CuTe AOT quantization kernels on CPU for ``target``."""
    specs: list[dict[str, Any]] = []
    if include_gemv:
        specs.extend(
            list_quant_gemv_aot_specs(
                target,
                pdl=pdl,
                cache_dir=cache_dir,
                epilogues=gemv_epilogues,
                bias_dtypes=gemv_bias_dtypes,
                b_tiles=gemv_b_tiles,
                warps_per_rows=gemv_warps_per_rows,
                subwarps=gemv_subwarps,
            )
        )
    if include_multi_linear:
        specs.extend(list_multi_linear_aot_specs(target, pdl=pdl, cache_dir=cache_dir))
    if include_gemm:
        specs.extend(list_quant_gemm_aot_specs(target, pdl=pdl, cache_dir=cache_dir))
    if include_w4a16:
        specs.extend(
            list_w4a16_aot_specs(
                target,
                group_sizes=w4a16_group_sizes,
                fmts=w4a16_fmts,
                scale_dtypes=w4a16_scale_dtypes,
                b_tiles=w4a16_b_tiles,
                cache_dir=cache_dir,
            )
        )
    if include_sparse_col_residual:
        specs.extend(
            list_sparse_col_residual_aot_specs(
                target,
                dtypes=sparse_col_dtypes,
                epilogues=sparse_col_epilogues,
                pdl=pdl,
                cache_dir=cache_dir,
            )
        )
    return precompile_cute_factories(specs, max_workers=max_workers)


_LAZY_BLOCKSCALED: dict[str, tuple[str, str]] = {
    "list_nvfp4_quant_aot_specs": ("._blockscaled", "list_nvfp4_quant_aot_specs"),
    "list_nvfp4_quant_per_row_aot_specs": ("._blockscaled", "list_nvfp4_quant_per_row_aot_specs"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_BLOCKSCALED.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_rel, attr = target
    mod = importlib.import_module(mod_rel, __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "BlockScaled",
    "BlockScaledTensor",
    "QuantPolicy",
    "quantize_blockscaled",
    "E2M1_CODEBOOK",
    "NF4_CODEBOOK",
    "NVFP4_CODEBOOK",
    "bf16_u16_to_f32",
    "f32_to_bf16_u16",
    "supports_hw_bf16_sr",
    "lowbias32_np",
    "sr_f32_to_bf16_u16_np",
    "pack_w4_groupwise",
    "dequantize_w4_groupwise",
    "w4a16_linear",
    "list_w4a16_aot_specs",
    "e4m3fn_u8_to_f32_np",
    "f32_to_e4m3fn_u8_np",
    "ue8m0_u8_to_f32_np",
    "pack_nvfp4_modelopt_np",
    "dequantize_nvfp4_modelopt_np",
    "pack_mxfp8_np",
    "dequantize_mxfp8_np",
    "choose_quant_gemm_config",
    "list_quant_gemm_aot_specs",
    "list_quant_gemv_aot_specs",
    "nvfp4_modelopt_dequant_bf16",
    "mxfp8_dequant_bf16",
    "nvfp4_modelopt_linear",
    "mxfp8_linear_infer",
    "build_multi_linear_desc",
    "multi_linear_gemv",
    "multi_linear_gemm",
    "multi_linear_gemm_scratch_shape",
    "list_multi_linear_aot_specs",
    "list_multi_linear_gemm_aot_specs",
    "ColumnQuantAudit",
    "SparseColumnResidual",
    "audit_quant_columns",
    "compute_smooth_scales",
    "extract_sparse_col_residual",
    "add_sparse_col_residual",
    "list_nvfp4_quant_aot_specs",
    "list_nvfp4_quant_per_row_aot_specs",
    "list_sparse_col_residual_aot_specs",
    "precompile_sparse_col_residual_kernels",
    "precompile_quant_kernels",
]
