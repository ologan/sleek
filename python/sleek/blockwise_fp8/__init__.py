# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch DeepSeek-Style FP8 Blockwise Quantization & Tensor-Core GEMM (Dense + MoE Grouped).

Implements DeepSeek-V3/R1 FP8 blockwise matrix multiplication in Unified CuTe DSL Layer-2 AOT
with ``0 B`` local-memory stack spills across ``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103f``,
and ``sm_107f``:

  - ``quantize_fp8_1x128(x) -> (x_fp8, scale_a_f32)``: row-wise ``1x128`` E4M3FN activation quantizer
    using IEEE-safe ``[-448.0, 448.0]`` clamping and hardware ``cvt.rn.satfinite.e4m3x2.f32``.
  - ``quantize_fp8_128x128(w) -> (w_fp8, scale_b_f32)``: block-wise ``128x128`` E4M3FN weight quantizer
    supporting both 2-D ``[N, K]`` dense weights and 3-D ``[E, N, K]`` MoE expert stacks.
  - ``fp8_blockwise_gemm(a_fp8, scale_a, b_fp8, scale_b, *, out=None, out_dtype="bfloat16")``:
    2-stage ``cp.async``-pipelined, XOR-swizzled (0 bank conflicts), Blackwell Tensor Core
    ``warp.MmaFP8Op`` (``BM=64, BN=128, BK=128``) with 2x4-slice N-half register split (<= 128 regs,
    2 CTAs/SM), per-``128``-K-block FP32 scale promotion ``acc_outer += (s_a * s_b) * acc_inner``,
    arbitrary ``M >= 1`` predication, ``BF16`` or ``FP32`` outputs, SM10x 2-CTA ``tcgen05`` dispatch,
    and full ``CUDAGraph`` capture support.
  - ``fp8_blockwise_grouped_gemm(a_fp8, scale_a, b_fp8_experts, scale_b_experts, expert_offsets, ...)``:
    zero-host-sync ragged MoE grouped FP8 blockwise GEMM over ``[E, N, K]`` experts with ``[E + 1]``
    CSR token offsets (supports empty experts, non-multiple-of-64 expert counts, and ``CUDAGraph`` replay).
  - ``precompile_blockwise_fp8_kernels`` / ``list_blockwise_fp8_aot_specs``:
    parallel CPU precompilation and static spill/fence-lint audit helpers.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture, _native
from .._aot import (
    AotArtifact,
    CuteAotLauncher,
    compile_cute_factory_aot,
    get_cached_aot_launcher,
    load_aot_cobject,
    precompile_cute_factories,
    resolve_stream_handle,
)
from .._errors import CaptureError
from .._hosted_launch import _is_torch_tensor, _record_torch_tensors_stream
from .._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..dsl._core.emit.sm10x.blockwise_fp8 import (
    tcgen05_blockwise_fp8_entry_name,
    tcgen05_blockwise_fp8_smem_bytes,
)
from ..dsl._core.ws.tcgen05_blockwise_fp8 import (
    BLOCKWISE_DEFAULT_ACC_STAGES,
    BLOCKWISE_DEFAULT_STAGES,
    BLOCKWISE_MAX_EXPERTS,
)
from ..dsl._device.fp8_cute import tcgen05_blockwise_fp8_ptx
from ..ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    encode_tma_2d_u8,
    encode_tma_3d_u8,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from ..quant._blockscaled import (
    get_fp8_1x128_runner as _get_fp8_1x128_runner_l2,
    get_fp8_128x128_runner as _get_fp8_128x128_runner_l2,
    list_fp8_block_quant_aot_specs,
    quantize_fp8_1x128 as _quantize_fp8_1x128_l2,
    quantize_fp8_128x128 as _quantize_fp8_128x128_l2,
)

__all__ = [
    "BLOCKWISE_FP8_AOT_TARGETS",
    "fp8_blockwise_gemm",
    "fp8_blockwise_grouped_gemm",
    "fp8_e4m3fn_u8_to_f32",
    "list_blockwise_fp8_aot_specs",
    "precompile_blockwise_fp8_kernels",
    "quantize_fp8_128x128",
    "quantize_fp8_1x128",
]

BLOCKWISE_FP8_AOT_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107f")
_CUTE_MOD = "sleek.blockwise_fp8._cute"
_CUTE_FILE = Path(__file__).resolve().with_name("_cute.py")

_DEFAULT_EPS = 1e-12
_FP8_VALID_DTYPES = ("float8_e4m3fn", "uint8")


def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for bits in range(256):
        sign = -1.0 if (bits & 0x80) else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 0x0F and mant == 0x07:
            lut[bits] = np.nan
        elif exp == 0:
            lut[bits] = sign * (mant / 8.0) * (2.0**-6)
        else:
            lut[bits] = sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3FN_LUT = _build_e4m3fn_lut()


def fp8_e4m3fn_u8_to_f32(u8: np.ndarray) -> np.ndarray:
    """Convert raw IEEE/OCP FP8 E4M3FN ``uint8`` bit patterns to ``float32`` on host."""
    return _E4M3FN_LUT[np.asarray(u8, dtype=np.uint8)]


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


# ---------------------------------------------------------------------------
# 1. Zero-Allocation Layer-2 CuTe AOT Launcher & Cache
# ---------------------------------------------------------------------------


_RUNNER_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], CuteAotLauncher] = {}


def _get_runner(
    key: tuple[Any, ...],
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    target: str,
    *,
    max_regs: int | None = None,
) -> CuteAotLauncher:
    return get_cached_aot_launcher(
        key,
        _CUTE_MOD,
        qualname,
        factory_kwargs,
        target=target,
        export_name=export_name,
        max_regs=max_regs,
        allow_spill=False,
        mod_file=_CUTE_FILE,
        cache=_RUNNER_CACHE,
        lock=_RUNNER_LOCK,
        compile_fn=compile_cute_factory_aot,
        load_fn=load_aot_cobject,
    )


def _get_quant_1x128_runner(target: str, in_dtype: str) -> CuteAotLauncher:
    return _get_fp8_1x128_runner_l2(
        target,
        in_dtype,
        cache=_RUNNER_CACHE,
        lock=_RUNNER_LOCK,
        compile_fn=compile_cute_factory_aot,
        load_fn=load_aot_cobject,
    )


def _get_quant_128x128_runner(target: str, in_dtype: str) -> CuteAotLauncher:
    return _get_fp8_128x128_runner_l2(
        target,
        in_dtype,
        cache=_RUNNER_CACHE,
        lock=_RUNNER_LOCK,
        compile_fn=compile_cute_factory_aot,
        load_fn=load_aot_cobject,
    )


def _get_gemm_runner(target: str, out_dtype: str, grouped: bool) -> CuteAotLauncher:
    norm = dtype_name(out_dtype)
    mode_tag = "grouped" if grouped else "dense"
    return _get_runner(
        ("gemm", mode_tag, target, norm),
        "make_fp8_blockwise_gemm_kernel",
        {"out_dtype": norm, "grouped": bool(grouped)},
        f"sleek_fp8_blockwise_{mode_tag}_{norm}",
        target,
        max_regs=128,
    )


# ---------------------------------------------------------------------------
# 2. CPU Precompilation & SM10x tcgen05 Dispatch
# ---------------------------------------------------------------------------


def list_blockwise_fp8_aot_specs(
    target: str,
    *,
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe AOT factory specs for all ``sleek.blockwise_fp8`` warp-MMA & quantizer kernels."""
    tgt = str(target)
    specs: list[dict[str, Any]] = list(list_fp8_block_quant_aot_specs(tgt, cache_dir=cache_dir))

    def _add(qualname: str, fk: dict[str, Any], name: str, *, max_regs: int | None = None) -> None:
        sp: dict[str, Any] = {
            "mod_name": _CUTE_MOD,
            "qualname": qualname,
            "factory_kwargs": fk,
            "target": tgt,
            "name": name,
            "allow_spill": False,
            "mod_file": _CUTE_FILE,
        }
        if max_regs is not None:
            sp["max_regs"] = int(max_regs)
        if cache_dir is not None:
            sp["cache_dir"] = cache_dir
        specs.append(sp)

    for grouped in (False, True):
        mode_tag = "grouped" if grouped else "dense"
        for out_dt in ("bfloat16", "float32"):
            _add(
                "make_fp8_blockwise_gemm_kernel",
                {"out_dtype": out_dt, "grouped": grouped},
                f"sleek_fp8_blockwise_{mode_tag}_{out_dt}",
                max_regs=128,
            )
    return specs


def precompile_blockwise_fp8_kernels(
    target: str | None = None,
    *,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Compile (or warm from disk cache) all CuTe DSL FP8 blockwise quantizer & warp-MMA GEMM kernels on CPU."""
    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    specs = list_blockwise_fp8_aot_specs(eff_target, cache_dir=cache_dir)
    return precompile_cute_factories(specs, max_workers=max_workers)


def fp8_blockwise_tcgen05_ptx(
    target: str = "sm_100f",
    *,
    out_dtype: str = "bfloat16",
    grouped: bool = False,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
    allow_racy: bool = False,
) -> str:
    """Internal delegator to ``sleek.dsl._device.fp8_cute.tcgen05_blockwise_fp8_ptx``."""
    return tcgen05_blockwise_fp8_ptx(
        target,
        out_dtype=dtype_name(out_dtype),
        grouped=grouped,
        stages=stages,
        acc_stages=acc_stages,
        allow_racy=allow_racy,
    )


def _is_tcgen05_target(target: str) -> bool:
    return str(target).strip().startswith(("sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107a", "sm_107f"))


def _select_blockwise_backend(
    backend: str,
    target: str,
    *,
    grouped: bool,
    m: int,
    num_experts: int = 1,
    fn_name: str,
) -> str:
    norm = str(backend).strip().lower()
    if norm not in ("auto", "tcgen05", "warp_mma"):
        raise ValueError(f"{fn_name}: backend must be 'auto', 'tcgen05', or 'warp_mma', got {backend!r}")
    if norm == "warp_mma":
        return "warp_mma"
    if norm == "tcgen05":
        if not _is_tcgen05_target(target):
            raise ValueError(
                f"{fn_name}: backend='tcgen05' requires sm_100*, sm_103*, or sm_107* target, got {target!r}"
            )
        if grouped and num_experts > BLOCKWISE_MAX_EXPERTS:
            raise ValueError(
                f"{fn_name}: backend='tcgen05' grouped mode supports E <= {BLOCKWISE_MAX_EXPERTS}, got E={num_experts}"
            )
        return "tcgen05"
    # backend == "auto"
    if _is_tcgen05_target(target):
        if grouped:
            if m >= 1 and num_experts <= BLOCKWISE_MAX_EXPERTS:
                return "tcgen05"
        elif m >= 64:
            return "tcgen05"
    return "warp_mma"


_MAX_2CTA_CLUSTERS_CACHE: dict[tuple[int, int], int] = {}


def _max_2cta_clusters(smem_bytes: int, dev_idx: int = 0) -> int:
    key = (int(dev_idx), int(smem_bytes))
    cached = _MAX_2CTA_CLUSTERS_CACHE.get(key)
    if cached is not None:
        return cached
    if _capture.depth > 0:
        raise CaptureError(
            "sleek.blockwise_fp8: cannot probe 2-CTA cluster occupancy during CUDA Graph capture; "
            "warm up eagerly before capture"
        )
    with _RUNNER_LOCK:
        cached = _MAX_2CTA_CLUSTERS_CACHE.get(key)
        if cached is not None:
            return cached
        if _capture.depth > 0:
            raise CaptureError(
                "sleek.blockwise_fp8: cannot probe 2-CTA cluster occupancy during CUDA Graph capture; "
                "warm up eagerly before capture"
            )
        try:
            c = int(_native.max_active_clusters(2, 1, 256, int(smem_bytes)))
            if c >= 1:
                _MAX_2CTA_CLUSTERS_CACHE[key] = c
                return c
        except Exception:
            pass
        try:
            sms = int(_native.device_attribute(16))  # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
            val = max(1, sms // 2)
            _MAX_2CTA_CLUSTERS_CACHE[key] = val
            return val
        except Exception:
            return 1


def _get_tcgen05_gemm_kernel(
    target: str,
    out_dtype: str,
    grouped: bool,
    *,
    stages: int = BLOCKWISE_DEFAULT_STAGES,
    acc_stages: int = BLOCKWISE_DEFAULT_ACC_STAGES,
) -> NativeKernel:
    norm = dtype_name(out_dtype)
    mode_tag = "grouped" if grouped else "dense"
    st = int(stages)
    ac = int(acc_stages)
    kname = tcgen05_blockwise_fp8_entry_name(out_dtype=norm, grouped=grouped)

    def _compile() -> bytes:
        if _capture.depth > 0:
            raise CaptureError(
                f"sleek.blockwise_fp8: cannot compile/load {kname!r} during CUDA Graph capture; "
                "warm up eagerly before capture"
            )
        ptx = tcgen05_blockwise_fp8_ptx(target, out_dtype=norm, grouped=grouped, stages=st, acc_stages=ac)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("blockwise_fp8_tcgen05", (mode_tag, target, norm, st, ac), kname, _compile)


# ---------------------------------------------------------------------------
# 3. Public Runtime Entry Points
# ---------------------------------------------------------------------------


def quantize_fp8_1x128(
    x: Any,
    *,
    out_fp8: Any = None,
    out_scale: Any = None,
    eps: float = _DEFAULT_EPS,
    target: str | None = None,
    stream: Any = None,
):
    """Quantize 2-D activation ``x: [M, K]`` (BF16/FP32) to row-wise ``1x128`` FP8 E4M3FN + FP32 scales.

    Returns ``(x_fp8: [M, K] float8_e4m3fn, scale_a: [M, K // 128] float32)``.
    Delegates downward to Layer-2 :func:`sleek.quant._blockscaled.quantize_fp8_1x128`.
    """
    return _quantize_fp8_1x128_l2(
        x,
        out_fp8=out_fp8,
        out_scale=out_scale,
        eps=eps,
        target=target,
        stream=stream,
        _alloc_fn=alloc_like,
        _runner_cache=_RUNNER_CACHE,
        _runner_lock=_RUNNER_LOCK,
        _compile_fn=compile_cute_factory_aot,
        _load_fn=load_aot_cobject,
    )


def quantize_fp8_128x128(
    w: Any,
    *,
    out_fp8: Any = None,
    out_scale: Any = None,
    eps: float = _DEFAULT_EPS,
    target: str | None = None,
    stream: Any = None,
):
    """Quantize weight ``w: [N, K]`` or ``[E, N, K]`` (BF16/FP32) to block-wise ``128x128`` FP8 E4M3FN + FP32 scales.

    Returns ``(w_fp8, scale_b)`` with ``scale_b`` shaped ``[N // 128, K // 128]`` (or ``[E, N // 128, K // 128]``).
    Delegates downward to Layer-2 :func:`sleek.quant._blockscaled.quantize_fp8_128x128`.
    """
    return _quantize_fp8_128x128_l2(
        w,
        out_fp8=out_fp8,
        out_scale=out_scale,
        eps=eps,
        target=target,
        stream=stream,
        _alloc_fn=alloc_like,
        _runner_cache=_RUNNER_CACHE,
        _runner_lock=_RUNNER_LOCK,
        _compile_fn=compile_cute_factory_aot,
        _load_fn=load_aot_cobject,
    )


def fp8_blockwise_gemm(
    a_fp8: Any,
    scale_a: Any,
    b_fp8: Any,
    scale_b: Any,
    *,
    out: Any = None,
    out_dtype: str = "bfloat16",
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Compute DeepSeek-V3 FP8 blockwise GEMM ``C = A @ B^T`` with ``1x128`` x ``128x128`` FP32 scales.

    Arguments:
      - ``a_fp8``: ``[M, K]`` (``float8_e4m3fn`` or ``uint8``)
      - ``scale_a``: ``[M, K // 128]`` (``float32``)
      - ``b_fp8``: ``[N, K]`` (``float8_e4m3fn`` or ``uint8``, K-major transposed weight)
      - ``scale_b``: ``[N // 128, K // 128]`` (``float32``)
      - ``out``: optional pre-allocated ``[M, N]`` output tensor (CUDAGraph-safe when supplied)
      - ``out_dtype``: ``"bfloat16"`` (default) or ``"float32"``
      - ``backend``: ``"auto"`` (default: 2-CTA ``tcgen05`` on ``sm_100*``/``sm_103*`` for ``M >= 64``,
        ``warp_mma`` on ``sm_120*``/``sm_121*`` or tiny ``M < 64``), ``"tcgen05"``, or ``"warp_mma"``.
    """
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"fp8_blockwise_gemm expects 2-D a_fp8 [M, K] and b_fp8 [N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = (int(v) for v in a_fp8.shape)
    N, Kb = (int(v) for v in b_fp8.shape)
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"fp8_blockwise_gemm shape mismatch: a={(M, K)}, b={(N, Kb)}")
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"fp8_blockwise_gemm requires N and K divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks = N // 128

    if tuple(int(v) for v in scale_a.shape) != (M, k_blocks):
        raise ValueError(f"fp8_blockwise_gemm: scale_a shape {tuple(scale_a.shape)} != {(M, k_blocks)}")
    if tuple(int(v) for v in scale_b.shape) != (n_blocks, k_blocks):
        raise ValueError(f"fp8_blockwise_gemm: scale_b shape {tuple(scale_b.shape)} != {(n_blocks, k_blocks)}")

    _check_cuda_tensor("a_fp8", a_fp8, _FP8_VALID_DTYPES, "fp8_blockwise_gemm")
    _check_cuda_tensor("scale_a", scale_a, ("float32",), "fp8_blockwise_gemm")
    _check_cuda_tensor("b_fp8", b_fp8, _FP8_VALID_DTYPES, "fp8_blockwise_gemm")
    _check_cuda_tensor("scale_b", scale_b, ("float32",), "fp8_blockwise_gemm")
    if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8.data_ptr()) % 16) != 0:
        raise ValueError("fp8_blockwise_gemm: a_fp8 and b_fp8 pointers must be 16-byte aligned")

    norm_out = dtype_name(out_dtype if out is None else out)
    if norm_out not in ("bfloat16", "float32"):
        raise TypeError(f"fp8_blockwise_gemm: out_dtype must be 'bfloat16' or 'float32', got {norm_out!r}")

    eff_target = str(resolve_target(target))
    eff_backend = _select_blockwise_backend(
        backend, eff_target, grouped=False, m=M, fn_name="fp8_blockwise_gemm"
    )

    read_items = [("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b)]
    all_items = list(read_items)
    if out is not None:
        if tuple(int(v) for v in out.shape) != (M, N):
            raise ValueError(f"fp8_blockwise_gemm: out shape {tuple(out.shape)} != {(M, N)}")
        _check_cuda_tensor("out", out, (norm_out,), "fp8_blockwise_gemm")
        _check_writable("out", out, "fp8_blockwise_gemm")
        if (int(out.data_ptr()) % 16) != 0:
            raise ValueError("fp8_blockwise_gemm: out pointer must be 16-byte aligned")
        for rn, rb in read_items:
            if _ranges_overlap(out, rb):
                raise ValueError(f"fp8_blockwise_gemm: out must not alias or overlap {rn} in memory")
        all_items.append(("out", out))

    dev_idx = _check_same_cuda_device(all_items, "fp8_blockwise_gemm")
    _check_primary_cuda_device(dev_idx, "fp8_blockwise_gemm")

    alloc_ref = _pick_stream_ref(read_items)
    stream_ref = _pick_stream_ref(all_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError("fp8_blockwise_gemm: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (M, N), dtype=norm_out)
            _record_foreign_stream(out, foreign_ext)

    live_tensors = (a_fp8, scale_a, b_fp8, scale_b, out)
    if eff_backend == "tcgen05":
        eff_ab = BLOCKWISE_DEFAULT_STAGES if ab_stages is None else int(ab_stages)
        eff_acc = BLOCKWISE_DEFAULT_ACC_STAGES if acc_stages is None else int(acc_stages)
        nk = _get_tcgen05_gemm_kernel(eff_target, norm_out, grouped=False, stages=eff_ab, acc_stages=eff_acc)
        smem_bytes = tcgen05_blockwise_fp8_smem_bytes(stages=eff_ab, grouped=False)
        total_tiles = ((M + 255) // 256) * n_blocks
        n_clusters = max(1, min(total_tiles, _max_2cta_clusters(smem_bytes, dev_idx)))
        tmap_a = encode_tma_2d_u8(a_fp8, box_m=128, box_n=128, swizzle="128b")
        tmap_b = encode_tma_2d_u8(b_fp8, box_m=64, box_n=128, swizzle="128b")
        exec_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
        torch_live = tuple(t for t in live_tensors if _is_torch_tensor(t))
        if torch_live:
            _record_torch_tensors_stream(torch_live, exec_handle, getattr(torch_live[0], "device", None))
        if _capture.depth > 0:
            _capture.keep(*live_tensors)
        nk.launch(
            grid=(n_clusters * 2, 1, 1),
            block=(256, 1, 1),
            args=[tmap_a, tmap_b, scale_a, scale_b, out, int(M), int(N), int(K), int(k_blocks)],
            smem=smem_bytes,
            cluster=(2, 1, 1),
            stream=eff_stream,
        )
        _bump_version(out)
        return out

    m_tiles = (M + 63) // 64
    if m_tiles > 65535:
        raise ValueError(f"fp8_blockwise_gemm: m_tiles={m_tiles} exceeds CUDA gridDim.y limit 65535")
    runner = _get_gemm_runner(eff_target, norm_out, grouped=False)
    runner.call(
        int(a_fp8.data_ptr()),
        int(scale_a.data_ptr()),
        int(b_fp8.data_ptr()),
        int(scale_b.data_ptr()),
        int(out.data_ptr()),
        0,
        1,
        int(M),
        int(N),
        int(K),
        int(k_blocks),
        int(n_blocks),
        int(m_tiles),
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=live_tensors,
    )
    _bump_version(out)
    return out


def fp8_blockwise_grouped_gemm(
    a_fp8: Any,
    scale_a: Any,
    b_fp8_experts: Any,
    scale_b_experts: Any,
    expert_offsets: Any,
    *,
    out: Any = None,
    out_dtype: str = "bfloat16",
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Compute ragged MoE grouped FP8 blockwise GEMM over ``[E, N, K]`` experts with ``[E + 1]`` CSR offsets.

    Arguments:
      - ``a_fp8``: ``[M_total, K]`` (``float8_e4m3fn`` or ``uint8``) concatenated routed tokens.
      - ``scale_a``: ``[M_total, K // 128]`` (``float32``) per-token ``1x128`` activation scales.
      - ``b_fp8_experts``: ``[E, N, K]`` (``float8_e4m3fn`` or ``uint8``) stacked expert weights.
      - ``scale_b_experts``: ``[E, N // 128, K // 128]`` (``float32``) per-expert ``128x128`` scales.
      - ``expert_offsets``: ``[E + 1]`` (``int32``) monotonic CSR token offsets ``[0, m_0, ..., M_total]``.
      - ``out``: optional pre-allocated ``[M_total, N]`` output tensor (CUDAGraph-safe even as
        ``expert_offsets`` mutates in-place on GPU without host synchronization).
      - ``backend``: ``"auto"`` (default: 2-CTA ``tcgen05`` on ``sm_100*``/``sm_103*`` for ``M_total >= 1``,
        ``warp_mma`` on ``sm_120*``/``sm_121*``), ``"tcgen05"``, or ``"warp_mma"``.
    """
    if len(a_fp8.shape) != 2 or len(b_fp8_experts.shape) != 3:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm expects a_fp8 [M_total, K] and b_fp8_experts [E, N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8_experts.shape)}"
        )
    M_total, K = (int(v) for v in a_fp8.shape)
    E, N, Kb = (int(v) for v in b_fp8_experts.shape)
    if E <= 0 or N <= 0 or K <= 0 or K != Kb or M_total < 0:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm invalid shapes: a={(M_total, K)}, b={(E, N, Kb)}"
        )
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"fp8_blockwise_grouped_gemm requires N and K divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks = N // 128

    if tuple(int(v) for v in scale_a.shape) != (M_total, k_blocks):
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: scale_a shape {tuple(scale_a.shape)} != {(M_total, k_blocks)}"
        )
    if tuple(int(v) for v in scale_b_experts.shape) != (E, n_blocks, k_blocks):
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: scale_b_experts shape {tuple(scale_b_experts.shape)} != "
            f"{(E, n_blocks, k_blocks)}"
        )
    if len(expert_offsets.shape) != 1 or int(expert_offsets.shape[0]) != E + 1:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: expert_offsets must have shape ({E + 1},), "
            f"got {tuple(expert_offsets.shape)}"
        )

    _check_cuda_tensor("a_fp8", a_fp8, _FP8_VALID_DTYPES, "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("scale_a", scale_a, ("float32",), "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("b_fp8_experts", b_fp8_experts, _FP8_VALID_DTYPES, "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("scale_b_experts", scale_b_experts, ("float32",), "fp8_blockwise_grouped_gemm")
    _check_cuda_tensor("expert_offsets", expert_offsets, ("int32",), "fp8_blockwise_grouped_gemm")
    if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8_experts.data_ptr()) % 16) != 0:
        raise ValueError(
            "fp8_blockwise_grouped_gemm: a_fp8 and b_fp8_experts pointers must be 16-byte aligned"
        )

    norm_out = dtype_name(out_dtype if out is None else out)
    if norm_out not in ("bfloat16", "float32"):
        raise TypeError(
            f"fp8_blockwise_grouped_gemm: out_dtype must be 'bfloat16' or 'float32', got {norm_out!r}"
        )

    eff_target = str(resolve_target(target))
    eff_backend = _select_blockwise_backend(
        backend, eff_target, grouped=True, m=M_total, num_experts=E, fn_name="fp8_blockwise_grouped_gemm"
    )

    read_items = [
        ("a_fp8", a_fp8),
        ("scale_a", scale_a),
        ("b_fp8_experts", b_fp8_experts),
        ("scale_b_experts", scale_b_experts),
        ("expert_offsets", expert_offsets),
    ]
    all_items = list(read_items)
    if out is not None:
        if tuple(int(v) for v in out.shape) != (M_total, N):
            raise ValueError(f"fp8_blockwise_grouped_gemm: out shape {tuple(out.shape)} != {(M_total, N)}")
        _check_cuda_tensor("out", out, (norm_out,), "fp8_blockwise_grouped_gemm")
        _check_writable("out", out, "fp8_blockwise_grouped_gemm")
        if M_total > 0 and (int(out.data_ptr()) % 16) != 0:
            raise ValueError("fp8_blockwise_grouped_gemm: out pointer must be 16-byte aligned")
        for rn, rb in read_items:
            if _ranges_overlap(out, rb):
                raise ValueError(f"fp8_blockwise_grouped_gemm: out must not alias or overlap {rn} in memory")
        all_items.append(("out", out))

    dev_idx = _check_same_cuda_device(all_items, "fp8_blockwise_grouped_gemm")
    _check_primary_cuda_device(dev_idx, "fp8_blockwise_grouped_gemm")

    alloc_ref = _pick_stream_ref(read_items)
    stream_ref = _pick_stream_ref(all_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError("fp8_blockwise_grouped_gemm: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (M_total, N), dtype=norm_out)
            _record_foreign_stream(out, foreign_ext)

    if M_total == 0:
        return out

    live_tensors = (a_fp8, scale_a, b_fp8_experts, scale_b_experts, expert_offsets, out)
    if eff_backend == "tcgen05":
        eff_ab = BLOCKWISE_DEFAULT_STAGES if ab_stages is None else int(ab_stages)
        eff_acc = BLOCKWISE_DEFAULT_ACC_STAGES if acc_stages is None else int(acc_stages)
        nk = _get_tcgen05_gemm_kernel(eff_target, norm_out, grouped=True, stages=eff_ab, acc_stages=eff_acc)
        smem_bytes = tcgen05_blockwise_fp8_smem_bytes(stages=eff_ab, grouped=True)
        max_tiles = (((M_total + 255) // 256) + E) * n_blocks
        n_clusters = max(1, min(max_tiles, _max_2cta_clusters(smem_bytes, dev_idx)))
        tmap_a = encode_tma_2d_u8(a_fp8, box_m=128, box_n=128, swizzle="128b")
        tmap_b = encode_tma_3d_u8(b_fp8_experts, box_d0=128, box_d1=64, box_d2=1, swizzle="128b")
        exec_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
        torch_live = tuple(t for t in live_tensors if _is_torch_tensor(t))
        if torch_live:
            _record_torch_tensors_stream(torch_live, exec_handle, getattr(torch_live[0], "device", None))
        if _capture.depth > 0:
            _capture.keep(*live_tensors)
        nk.launch(
            grid=(n_clusters * 2, 1, 1),
            block=(256, 1, 1),
            args=[
                tmap_a,
                tmap_b,
                scale_a,
                scale_b_experts,
                out,
                expert_offsets,
                int(E),
                int(M_total),
                int(N),
                int(K),
                int(k_blocks),
            ],
            smem=smem_bytes,
            cluster=(2, 1, 1),
            stream=eff_stream,
        )
        _bump_version(out)
        return out

    # Tight upper bound on total 64-row tiles across E experts (depends only on static M_total and E -> CUDAGraph-safe!)
    max_m_tiles = (M_total + 63) // 64 + E
    if max_m_tiles > 65535:
        raise ValueError(
            f"fp8_blockwise_grouped_gemm: max_m_tiles={max_m_tiles} exceeds CUDA gridDim.y limit 65535"
        )
    runner = _get_gemm_runner(eff_target, norm_out, grouped=True)
    runner.call(
        int(a_fp8.data_ptr()),
        int(scale_a.data_ptr()),
        int(b_fp8_experts.data_ptr()),
        int(scale_b_experts.data_ptr()),
        int(out.data_ptr()),
        int(expert_offsets.data_ptr()),
        int(E),
        int(M_total),
        int(N),
        int(K),
        int(k_blocks),
        int(n_blocks),
        int(max_m_tiles),
        stream=eff_stream,
        ref=stream_ref,
        keep_tensors=live_tensors,
    )
    _bump_version(out)
    return out
