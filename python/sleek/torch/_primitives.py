# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch ``torch.library.custom_op`` drop-ins for Blackwell MLA, Mamba-2 SSD, Gated EMA, Causal Conv1d, Split-K GEMM, FP8 blockwise, W4A16, and TMA reduce primitives.

All ops register ``register_fake`` implementations and normalize the active PyTorch CUDA stream via
``_resolve_torch_stream``, making all GPU-kernel primitives safe for both ``torch.compile(fullgraph=True)``
(zero graph breaks) and ``torch.cuda.CUDAGraph`` capture/replay:
  - ``mla_paged_decode`` & ``MLACache`` (absorbed DeepSeek-V3/R1 paged MLA decode)
  - ``mamba2_ssd_chunk_scan``, ``mamba2_ssd_chunk_scan_bwd``, ``mamba2_ssd_step``, ``SSDWorkspace``,
    & ``SSDBwdWorkspace`` (differentiable Blackwell Mamba-2 SSD prefill/training & recurrent decode)
  - ``gated_ema_scan``, ``gated_ema_scan_bwd``, ``gated_ema_step``, & ``EMABwdWorkspace``
    (differentiable segmented causal 1st-order gated EMA scan, deterministic backward, & O(1) step)
  - ``causal_conv1d``, ``causal_conv1d_bwd``, ``causal_conv1d_step``, & ``Conv1dBwdWorkspace``
    (differentiable channel-last causal depthwise 1-D convolution, deterministic backward, & O(1) step)
  - ``splitk_bf16_gemm``, ``splitk_fp8_blockwise_gemm``, ``SplitKWorkspace``, & ``choose_split_k``
    (Blackwell Split-K BF16 & DeepSeek FP8 blockwise decode GEMMs: deterministic & 2-D TMA reduce-store)
  - ``quantize_fp8_1x128`` & ``quantize_fp8_128x128`` (row-wise & 2-D/3-D block-wise E4M3FN quantizers)
  - ``fp8_blockwise_gemm`` & ``fp8_blockwise_grouped_gemm`` (dense & ragged MoE FP8 blockwise GEMM)
  - ``w4a16_linear`` (NF4 / NVFP4 groupwise 4-bit weight-only decode linear)
  - ``tma_reduce_add_rows`` (in-place hardware TMA bulk-atomic 1-D / 2-D / indexed FP32 row reduction)
  - ``pack_w4_groupwise`` (offline 4-bit weight packing helper: ``torch.compile``-safe, not
    ``CUDAGraph``-capturable because packing uses host staging)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..algorithms._ema import EMABwdWorkspace
from ..mla import MLACache
from ..ptx import dtype_name as _sleek_dtype_name
from ..quant import _normalize_w4_fmt
from ..splitk import SplitKWorkspace, choose_split_k
from ..ssm import SSDBwdWorkspace, SSDWorkspace
from ..ssm._conv1d import Conv1dBwdWorkspace
from ._batch_invariant import (
    batch_invariant_extra_kwargs,
    enable_batch_invariance,
    is_batch_invariant_enabled,
    resolve_batch_invariant,
    resolve_blockwise_batch_invariant,
    resolve_splitk_batch_invariant,
)
from ._common import (
    _CACHE_LOCK,
    _allow_meta_device,
    _assume_const,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    from_sleek_tensor,
    torch,
)

_PRIMITIVE_OPS_READY = False
_FP8_E4M3_DT = getattr(torch, "float8_e4m3fn", None)
_VALID_MLA_D_LATENT = (128, 256, 512)
_VALID_MLA_D_ROPE = (32, 64)
_VALID_MLA_BLOCK_SIZES = (16, 32, 64)
_VALID_BLOCKWISE_BACKENDS = ("auto", "tcgen05", "warp_mma")
_VALID_W4_GROUP_SIZES = (32, 64, 128)
_VALID_SSM_CHUNK_SIZES = (32, 64)
_VALID_SSM_HEADDIMS = (32, 64, 128)
_VALID_SSM_DSTATES = (16, 32, 64, 128)
_VALID_SPLITK_MODES = ("deterministic", "tma_reduce")
_MAX_SPLITK_GRID_Z = 65535
_VALID_CONV1D_KERNEL_SIZES = (2, 3, 4)
_MAX_CUDA_GRID_X = (1 << 31) - 1
_MAX_CONV1D_CHANNELS = 65535 * 256
_TMA_REDUCE_AUTOGRAD_ERR = (
    "sleek.torch.tma_reduce_add_rows is an in-place forward/epilogue primitive and does not "
    "support autograd; wrap in torch.no_grad() or a custom autograd.Function"
)
_MAMBA2_STEP_AUTOGRAD_ERR = (
    "sleek.torch.mamba2_ssd_step mutates state in-place and does not support autograd; "
    "wrap in torch.no_grad() or a custom autograd.Function"
)
_MAMBA2_WS_AUTOGRAD_ERR = (
    "sleek.torch.mamba2_ssd_chunk_scan: workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit workspace"
)
_MAMBA2_BWD_WS_AUTOGRAD_ERR = (
    "sleek.torch.mamba2_ssd_chunk_scan_bwd: workspace/bwd_workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit workspace/bwd_workspace"
)
_EMA_STEP_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_step mutates state in-place and does not support autograd; "
    "wrap in torch.no_grad() or a custom autograd.Function"
)
_EMA_BWD_WS_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_scan_bwd: workspace/bwd_workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit workspace/bwd_workspace"
)
_EMA_OUT_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_scan: explicit out/final_state_out buffers cannot be used under autograd; "
    "wrap in torch.no_grad() or omit out/final_state_out"
)
_EMA_BWD_OUT_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_scan_bwd: explicit dx/dp/d_initial_state output buffers cannot be used under autograd; "
    "wrap in torch.no_grad() or omit dx/dp/d_initial_state"
)
_CONV1D_STEP_AUTOGRAD_ERR = (
    "sleek.torch.causal_conv1d_step mutates conv_state in-place and does not support autograd; "
    "wrap in torch.no_grad() or a custom autograd.Function"
)
_CONV1D_BWD_WS_AUTOGRAD_ERR = (
    "sleek.torch.causal_conv1d_bwd: bwd_workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit bwd_workspace"
)
_CONV1D_OUT_AUTOGRAD_ERR = (
    "sleek.torch.causal_conv1d: explicit out buffer cannot be used under autograd; "
    "wrap in torch.no_grad() or omit out"
)


def _any_requires_grad(*tensors: torch.Tensor | None) -> bool:
    return any(t is not None and t.requires_grad for t in tensors)


_F32_OVERFLOW_THRESHOLD = float.fromhex("0x1.ffffffp+127")


def _validate_ssm_dt_limit(
    dt_limit_lo: float, dt_limit_hi: float, fn_name: str
) -> tuple[float, float]:
    if isinstance(dt_limit_lo, torch.SymFloat) or isinstance(dt_limit_hi, torch.SymFloat):
        lo = dt_limit_lo if isinstance(dt_limit_lo, torch.SymFloat) else float(dt_limit_lo)
        hi = dt_limit_hi if isinstance(dt_limit_hi, torch.SymFloat) else float(dt_limit_hi)
        return lo, hi
    lo = float(dt_limit_lo)
    hi = float(dt_limit_hi)
    if not torch.compiler.is_compiling():
        if math.isnan(lo) or math.isnan(hi) or lo > hi:
            raise ValueError(
                f"{fn_name}: dt_limit must satisfy lo <= hi with no NaNs, got {(lo, hi)!r}"
            )
        if math.isinf(lo) and lo > 0.0:
            raise ValueError(f"{fn_name}: dt_limit lower bound cannot be +inf, got {(lo, hi)!r}")
        if math.isinf(hi) and hi < 0.0:
            raise ValueError(f"{fn_name}: dt_limit upper bound cannot be -inf, got {(lo, hi)!r}")
        if (not math.isinf(lo) and abs(lo) >= _F32_OVERFLOW_THRESHOLD) or (
            not math.isinf(hi) and abs(hi) >= _F32_OVERFLOW_THRESHOLD
        ):
            raise ValueError(
                f"{fn_name}: finite dt_limit bounds overflow float32 range, got {(lo, hi)!r}"
            )
    return lo, hi


def _is_sleek_tensor(t: Any) -> bool:
    return type(t).__module__.startswith("sleek") and hasattr(t, "data_ptr")


class _NoSyncDLPackProxy:
    """Zero-sync DLPack proxy for a ``sleek.Tensor`` already produced on PyTorch's active CUDA stream.

    Delegates ``__dlpack__`` with ``stream=-1`` so ``torch.from_dlpack`` skips DLPack stream-0
    event synchronization (safe inside ``torch.cuda.graph(...)`` capture).
    """

    __slots__ = ("_t",)

    def __init__(self, t: Any) -> None:
        self._t = t

    def __dlpack__(self, stream: Any = None, **kwargs: Any) -> Any:
        del stream
        return self._t.__dlpack__(stream=-1, **kwargs)

    def __dlpack_device__(self) -> tuple[int, int]:
        return self._t.__dlpack_device__()


def _ws_buf_dtype_name(buf: Any) -> str:
    if isinstance(buf, torch.Tensor):
        dt = buf.dtype
        if dt == torch.float32:
            return "float32"
        if dt == torch.bfloat16:
            return "bfloat16"
        return str(dt)
    raw_dt = getattr(buf, "dtype", None)
    raw_name = getattr(raw_dt, "name", None)
    if isinstance(raw_name, str):
        return raw_name
    return _sleek_dtype_name(buf)


def _tensor_byte_range(t: Any) -> tuple[int, int]:
    nbytes = int(t.numel()) * int(t.element_size())
    if nbytes <= 0:
        return (0, 0)
    start = int(t.data_ptr())
    return (start, start + nbytes)


def _tensor_storage_byte_range(t: Any) -> tuple[int, int]:
    """Return the bounding byte span ``[min_ptr, max_ptr)`` accessed by contiguous or strided tensor ``t``."""
    numel = int(t.numel())
    elem_size = int(t.element_size())
    if numel <= 0 or elem_size <= 0:
        return (0, 0)
    base_ptr = int(t.data_ptr())
    if t.is_contiguous():
        return (base_ptr, base_ptr + numel * elem_size)
    min_off = 0
    max_off = 0
    for dim, st in zip(t.shape, t.stride(), strict=True):
        span = (int(dim) - 1) * int(st)
        if span < 0:
            min_off += span
        else:
            max_off += span
    return (base_ptr + min_off * elem_size, base_ptr + (max_off + 1) * elem_size)


def _check_no_byte_overlap(
    written: tuple[tuple[str, Any], ...],
    read_only: tuple[tuple[str, Any | None], ...],
    fn_name: str,
) -> None:
    for wn, wb in written:
        s1, e1 = _tensor_storage_byte_range(wb)
        if s1 == e1:
            continue
        for rn, rb in read_only:
            if rb is None:
                continue
            s2, e2 = _tensor_storage_byte_range(rb)
            if s2 == e2:
                continue
            if s1 < e2 and s2 < e1:
                raise ValueError(f"{fn_name}: {wn} must not alias or overlap {rn} in memory")


def _unpack_dt_limit(dt_limit: Any, fn_name: str) -> tuple[float, float]:
    if not isinstance(dt_limit, (tuple, list)) or len(dt_limit) != 2:
        raise ValueError(f"{fn_name}: dt_limit must be a 2-tuple (lo, hi), got {dt_limit!r}")
    return _validate_ssm_dt_limit(dt_limit[0], dt_limit[1], fn_name)


def _normalize_gemm_out_dtype(out_dtype: torch.dtype | str) -> str:
    if out_dtype == torch.bfloat16 or out_dtype in ("bfloat16", "bf16"):
        return "bfloat16"
    if out_dtype == torch.float32 or out_dtype in ("float32", "fp32", "f32"):
        return "float32"
    raise TypeError(
        f"sleek.torch: out_dtype must be torch.bfloat16, torch.float32, 'bfloat16', or 'float32', got {out_dtype!r}"
    )


def _normalize_w4_scale_dtype(scale_dtype: torch.dtype | str | None, weight_dtype: torch.dtype) -> str:
    if scale_dtype is None:
        return "bfloat16" if weight_dtype == torch.bfloat16 else "float32"
    if scale_dtype == torch.bfloat16 or scale_dtype in ("bfloat16", "bf16"):
        return "bfloat16"
    if scale_dtype == torch.float32 or scale_dtype in ("float32", "fp32", "f32"):
        return "float32"
    raise ValueError(
        f"sleek.torch.pack_w4_groupwise: scale_dtype must be torch.bfloat16, torch.float32, 'bfloat16', or 'float32', "
        f"got {scale_dtype!r}"
    )


def _check_fp8_input_dtype(name: str, t: torch.Tensor, fn_name: str) -> None:
    if t.dtype == torch.uint8:
        return
    if _FP8_E4M3_DT is not None and t.dtype == _FP8_E4M3_DT:
        return
    raise TypeError(f"{fn_name}: {name} must have dtype float8_e4m3fn or uint8, got {t.dtype}")


def _validate_opt_pos_int(val: int | None, name: str, fn_name: str) -> int:
    if val is None:
        return -1
    if isinstance(val, bool) or not isinstance(val, (int, torch.SymInt)) or val < 1:
        raise ValueError(f"{fn_name}: {name} must be None or an integer >= 1, got {val!r}")
    return val


def _validate_encoded_pos_int(val: int, name: str, fn_name: str) -> int | None:
    if isinstance(val, bool) or not isinstance(val, (int, torch.SymInt)) or val == 0 or val < -1:
        raise ValueError(f"{fn_name}: {name} must be -1 (auto) or an integer >= 1, got {val!r}")
    return None if val == -1 else val


def _validate_blockwise_backend(backend: str, fn_name: str) -> str:
    if not isinstance(backend, str) or backend not in _VALID_BLOCKWISE_BACKENDS:
        raise ValueError(
            f"{fn_name}: backend must be one of {_VALID_BLOCKWISE_BACKENDS}, got {backend!r}"
        )
    return backend


def _validate_group_size(group_size: int, fn_name: str) -> int:
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, (int, torch.SymInt))
        or (group_size != 32 and group_size != 64 and group_size != 128)
    ):
        raise ValueError(f"{fn_name}: group_size must be in {_VALID_W4_GROUP_SIZES}, got {group_size!r}")
    return group_size


def _validate_mla_paged_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent_cache: torch.Tensor,
    k_pe_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    softcap: float,
    *,
    allow_meta: bool,
) -> float:
    fn = "sleek.torch.mla_paged_decode"
    _check_cuda_same_device(
        (
            ("q_nope", q_nope),
            ("q_pe", q_pe),
            ("kv_latent_cache", kv_latent_cache),
            ("k_pe_cache", k_pe_cache),
            ("page_table", page_table),
            ("kv_lens", kv_lens),
        ),
        fn,
        allow_meta=allow_meta,
    )
    if len(q_nope.shape) != 3 or len(q_pe.shape) != 3:
        raise ValueError(
            f"{fn} expects 3-D q_nope [B, H, D_latent] and q_pe [B, H, D_rope], "
            f"got q_nope={tuple(q_nope.shape)}, q_pe={tuple(q_pe.shape)}"
        )
    if len(kv_latent_cache.shape) != 3 or len(k_pe_cache.shape) != 3:
        raise ValueError(
            f"{fn} expects 3-D kv_latent_cache [num_blocks, block_size, D_latent] and "
            f"k_pe_cache [num_blocks, block_size, D_rope], "
            f"got kv_latent_cache={tuple(kv_latent_cache.shape)}, k_pe_cache={tuple(k_pe_cache.shape)}"
        )
    if q_nope.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: q_nope must have dtype bfloat16, got {q_nope.dtype}")
    if q_pe.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: q_pe must have dtype bfloat16, got {q_pe.dtype}")
    if kv_latent_cache.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: kv_latent_cache must have dtype bfloat16, got {kv_latent_cache.dtype}")
    if k_pe_cache.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: k_pe_cache must have dtype bfloat16, got {k_pe_cache.dtype}")
    if page_table.dtype != torch.int32:
        raise TypeError(f"{fn}: page_table must have dtype int32, got {page_table.dtype}")
    if kv_lens.dtype != torch.int32:
        raise TypeError(f"{fn}: kv_lens must have dtype int32, got {kv_lens.dtype}")

    B, H, d_latent = q_nope.shape
    B_pe, H_pe, d_rope = q_pe.shape
    if B_pe != B or H_pe != H:
        raise ValueError(f"{fn}: q_pe leading dims {(B_pe, H_pe)} != q_nope {(B, H)}")
    if B < 0 or H <= 0:
        raise ValueError(f"{fn}: B must be >= 0 and H > 0, got B={B}, H={H}")

    num_blocks, block_size, ckv_d = kv_latent_cache.shape
    kpe_nb, kpe_bs, kpe_d = k_pe_cache.shape
    if num_blocks <= 0:
        raise ValueError(f"{fn}: num_blocks must be > 0, got {num_blocks}")
    if kpe_nb != num_blocks or kpe_bs != block_size:
        raise ValueError(
            f"{fn}: kv_latent_cache pool {(num_blocks, block_size)} != k_pe_cache {(kpe_nb, kpe_bs)}"
        )
    if ckv_d != d_latent:
        raise ValueError(f"{fn}: d_latent mismatch q_nope={d_latent} vs kv_latent_cache={ckv_d}")
    if kpe_d != d_rope:
        raise ValueError(f"{fn}: d_rope mismatch q_pe={d_rope} vs k_pe_cache={kpe_d}")
    if d_latent != 128 and d_latent != 256 and d_latent != 512:
        raise ValueError(f"{fn}: d_latent must be in {_VALID_MLA_D_LATENT}, got {d_latent}")
    if d_rope != 32 and d_rope != 64:
        raise ValueError(f"{fn}: d_rope must be in {_VALID_MLA_D_ROPE}, got {d_rope}")
    if block_size != 16 and block_size != 32 and block_size != 64:
        raise ValueError(
            f"{fn}: block_size must be a supported power of 2 in {_VALID_MLA_BLOCK_SIZES}, got {block_size}"
        )

    if len(page_table.shape) != 2 or page_table.shape[0] != B:
        raise ValueError(f"{fn}: page_table must have shape ({B}, max_blocks), got {tuple(page_table.shape)}")
    if len(kv_lens.shape) != 1 or kv_lens.shape[0] != B:
        raise ValueError(f"{fn}: kv_lens must have shape ({B},), got {tuple(kv_lens.shape)}")

    if isinstance(softcap, torch.SymFloat):
        return softcap
    sc = float(softcap)
    if not torch.compiler.is_compiling() and (not math.isfinite(sc) or sc < 0.0):
        raise ValueError(f"{fn}: softcap must be finite and >= 0.0, got {softcap!r}")
    return sc


def _ceil_div_128(n: int) -> int:
    return (n + 127) // 128


def _pad_2d_to_128(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad a 2-D tensor ``[R, C]`` to ``[rows, cols]`` (FP8/uint8/BF16/FP32 safe)."""
    r, c = int(t.shape[0]), int(t.shape[1])
    if r == rows and c == cols:
        return t.contiguous()
    out = t.new_zeros((rows, cols))
    out[:r, :c] = t
    return out


def _pad_3d_to_128(t: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Zero-pad a 3-D tensor ``[E, R, C]`` to ``[E, rows, cols]`` (FP8/uint8/BF16/FP32 safe)."""
    e, r, c = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
    if r == rows and c == cols:
        return t.contiguous()
    out = t.new_zeros((e, rows, cols))
    out[:, :r, :c] = t
    return out


def _fp8_as_f32(t: torch.Tensor) -> torch.Tensor:
    """Interpret ``float8_e4m3fn`` or raw ``uint8`` E4M3FN storage as ``float32``."""
    if t.dtype == torch.uint8:
        if _FP8_E4M3_DT is None:
            raise RuntimeError("sleek.torch FP8 blockwise backward requires torch.float8_e4m3fn support")
        return t.view(_FP8_E4M3_DT).to(torch.float32)
    return t.to(torch.float32)


def _expand_scale_a(scale_a: torch.Tensor, k: int) -> torch.Tensor:
    return scale_a.repeat_interleave(128, dim=1)[:, :k]


def _expand_scale_b_2d(scale_b: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return scale_b.repeat_interleave(128, dim=0)[:n, :].repeat_interleave(128, dim=1)[:, :k]


def _expand_scale_b_3d(scale_b: torch.Tensor, n: int, k: int) -> torch.Tensor:
    return scale_b.repeat_interleave(128, dim=1)[:, :n, :].repeat_interleave(128, dim=2)[:, :, :k]


def _cast_fp8_grad(g_f32: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    if _FP8_E4M3_DT is not None and target_dtype == _FP8_E4M3_DT:
        return g_f32.clamp(-448.0, 448.0).to(target_dtype)
    return g_f32.to(target_dtype)


def _fp8_blockwise_gemm_bwd_impl(
    grad_out: torch.Tensor,
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    need_a: bool,
    need_sa: bool,
    need_b: bool,
    need_sb: bool,
    quant_1x128_fn: Any,
    quant_128x128_fn: Any,
    gemm_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(da_fp8, dscale_a, db_fp8, dscale_b)`` for ``C = (a_fp8 * scale_a) @ (b_fp8 * scale_b)^T``.

    Uses transposed FP8 blockwise quantization + GEMM with explicit zero-padding on any
    ``M % 128 != 0``, ``N % 128 != 0``, or ``K % 128 != 0`` tail (preventing ``pytorch/ao#5223``
    tail corruption).
    """
    m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
    n = int(b_fp8.shape[0])
    k_blocks = _ceil_div_128(k)
    n_blocks = _ceil_div_128(n)
    m_blocks = _ceil_div_128(m)
    k_pad = k_blocks * 128
    n_pad = n_blocks * 128
    m_pad = m_blocks * 128
    dev = scale_a.device

    dc_f32 = grad_out.to(torch.float32).contiguous()

    da_fp8 = torch.empty((0,), dtype=a_fp8.dtype, device=dev)
    dscale_a = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_a or need_sa:
        # dA_deq = dC @ B = dC @ (B^T)^T where B^T preserves exact 128x128 block scales.
        dc_pad = _pad_2d_to_128(dc_f32, m, n_pad)
        dc_q, dc_s = quant_1x128_fn(dc_pad)
        b_pad = _pad_2d_to_128(b_fp8, n_pad, k_pad)
        b_t = b_pad.transpose(0, 1).contiguous()
        sb_t = scale_b.transpose(0, 1).contiguous()
        da_deq_pad = gemm_fn(dc_q, dc_s, b_t, sb_t)
        da_deq = da_deq_pad[:, :k].to(torch.float32)
        if need_a:
            sa_exp = _expand_scale_a(scale_a, k)
            da_fp8 = _cast_fp8_grad(da_deq * sa_exp, a_fp8.dtype)
        if need_sa:
            a_f32 = _fp8_as_f32(a_fp8)
            prod_a = _pad_2d_to_128(da_deq * a_f32, m, k_pad)
            dscale_a = prod_a.reshape(m, k_blocks, 128).sum(dim=-1)

    db_fp8 = torch.empty((0,), dtype=b_fp8.dtype, device=dev)
    dscale_b = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_b or need_sb:
        # dB_deq = dC^T @ A = dC^T @ (A^T)^T with zero-padded M_pad & K_pad tails.
        dc_t_pad = _pad_2d_to_128(dc_f32.transpose(0, 1).contiguous(), n, m_pad)
        dc_t_q, dc_t_s = quant_1x128_fn(dc_t_pad)
        a_deq = _fp8_as_f32(a_fp8) * _expand_scale_a(scale_a, k)
        a_t_pad = _pad_2d_to_128(a_deq.transpose(0, 1).contiguous(), k_pad, m_pad)
        a_t_q, a_t_s = quant_128x128_fn(a_t_pad)
        db_deq_pad = gemm_fn(dc_t_q, dc_t_s, a_t_q, a_t_s)
        db_deq = db_deq_pad[:, :k].to(torch.float32)
        if need_b:
            sb_exp = _expand_scale_b_2d(scale_b, n, k)
            db_fp8 = _cast_fp8_grad(db_deq * sb_exp, b_fp8.dtype)
        if need_sb:
            b_f32 = _fp8_as_f32(b_fp8)
            prod_b = _pad_2d_to_128(db_deq * b_f32, n_pad, k_pad)
            dscale_b = prod_b.reshape(n_blocks, 128, k_blocks, 128).sum(dim=(1, 3))

    return da_fp8, dscale_a, db_fp8, dscale_b


def _fp8_blockwise_grouped_gemm_bwd_impl(
    grad_out: torch.Tensor,
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_experts: torch.Tensor,
    scale_b_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    need_a: bool,
    need_sa: bool,
    need_b: bool,
    need_sb: bool,
    quant_1x128_fn: Any,
    quant_128x128_fn: Any,
    gemm_fn: Any,
    grouped_gemm_fn: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(da_fp8, dscale_a, db_fp8_experts, dscale_b_experts)`` for ragged MoE FP8 grouped GEMM.

    Guarantees:
      - Empty experts (``expert_offsets[e] == expert_offsets[e + 1]``, i.e. ``split_size == 0``)
        receive bit-exact zero gradients (fixing ``pytorch/pytorch#172439``).
      - Arbitrary ``K % 128 != 0`` and ``N % 128 != 0`` tails are zero-padded cleanly before kernel
        dispatch and sliced back (fixing ``pytorch/ao#5223``).
      - Zero host syncs under active CUDA graph capture.
    """
    m_total, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
    num_experts, n = int(b_fp8_experts.shape[0]), int(b_fp8_experts.shape[1])
    k_blocks = _ceil_div_128(k)
    n_blocks = _ceil_div_128(n)
    k_pad = k_blocks * 128
    n_pad = n_blocks * 128
    dev = scale_a.device

    dc_f32 = grad_out.to(torch.float32).contiguous()

    da_fp8 = torch.empty((0,), dtype=a_fp8.dtype, device=dev)
    dscale_a = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_a or need_sa:
        dc_pad = _pad_2d_to_128(dc_f32, m_total, n_pad)
        dc_q, dc_s = quant_1x128_fn(dc_pad)
        b_pad = _pad_3d_to_128(b_fp8_experts, n_pad, k_pad)
        b_t = b_pad.transpose(1, 2).contiguous()
        sb_t = scale_b_experts.transpose(1, 2).contiguous()
        da_deq_pad = grouped_gemm_fn(dc_q, dc_s, b_t, sb_t, expert_offsets)
        da_deq = da_deq_pad[:, :k].to(torch.float32)
        if need_a:
            sa_exp = _expand_scale_a(scale_a, k)
            da_fp8 = _cast_fp8_grad(da_deq * sa_exp, a_fp8.dtype)
        if need_sa:
            a_f32 = _fp8_as_f32(a_fp8)
            prod_a = _pad_2d_to_128(da_deq * a_f32, m_total, k_pad)
            dscale_a = prod_a.reshape(m_total, k_blocks, 128).sum(dim=-1)

    db_fp8 = torch.empty((0,), dtype=b_fp8_experts.dtype, device=dev)
    dscale_b = torch.empty((0,), dtype=torch.float32, device=dev)
    if need_b or need_sb:
        db_deq = torch.zeros((num_experts, n, k), dtype=torch.float32, device=dev)
        a_deq = _fp8_as_f32(a_fp8) * _expand_scale_a(scale_a, k)
        capturing = bool(a_fp8.is_cuda and torch.cuda.is_current_stream_capturing())
        if capturing:
            row_idx = torch.arange(m_total, device=dev, dtype=expert_offsets.dtype).unsqueeze(0)
            starts = expert_offsets[:-1].unsqueeze(1)
            ends = expert_offsets[1:].unsqueeze(1)
            mask = ((row_idx >= starts) & (row_idx < ends)).to(torch.float32)
            # Empty experts (starts == ends) have all-zero masks -> exact 0.0 gradients.
            db_deq = torch.einsum("em,mn,mk->enk", mask, dc_f32, a_deq)
        else:
            offs = [int(v) for v in expert_offsets.tolist()]
            if offs[0] < 0 or offs[-1] > m_total or any(offs[i] > offs[i + 1] for i in range(num_experts)):
                raise ValueError(
                    f"sleek.torch.fp8_blockwise_grouped_gemm_bwd: expert_offsets must be monotonic within "
                    f"[0, {m_total}], got {offs}"
                )
            for e in range(num_experts):
                s0, s1 = offs[e], offs[e + 1]
                m_e = s1 - s0
                if m_e == 0:
                    # Empty expert (split_size == 0): preserve bit-exact 0.0 gradient (pytorch/pytorch#172439).
                    continue
                m_e_pad = _ceil_div_128(m_e) * 128
                dc_e_t_pad = _pad_2d_to_128(dc_f32[s0:s1].transpose(0, 1).contiguous(), n, m_e_pad)
                dc_e_q, dc_e_s = quant_1x128_fn(dc_e_t_pad)
                a_e_t_pad = _pad_2d_to_128(a_deq[s0:s1].transpose(0, 1).contiguous(), k_pad, m_e_pad)
                a_e_q, a_e_s = quant_128x128_fn(a_e_t_pad)
                db_e_pad = gemm_fn(dc_e_q, dc_e_s, a_e_q, a_e_s)
                db_deq[e] = db_e_pad[:, :k].to(torch.float32)

        zero_f32 = torch.zeros((), dtype=torch.float32, device=dev)
        if need_b:
            sb_exp = _expand_scale_b_3d(scale_b_experts, n, k)
            # Guard against 0.0 * non-finite scale poisoning empty experts.
            db_scaled = torch.where(db_deq == 0.0, zero_f32, db_deq * sb_exp)
            db_fp8 = _cast_fp8_grad(db_scaled, b_fp8_experts.dtype)
        if need_sb:
            b_f32 = _fp8_as_f32(b_fp8_experts)
            prod_b = _pad_3d_to_128(torch.where(db_deq == 0.0, zero_f32, db_deq * b_f32), n_pad, k_pad)
            dscale_b = prod_b.reshape(num_experts, n_blocks, 128, k_blocks, 128).sum(dim=(2, 4))

    return da_fp8, dscale_a, db_fp8, dscale_b


def _validate_quantize_fp8_1x128(x: torch.Tensor, eps: float, *, allow_meta: bool) -> float:
    fn = "sleek.torch.quantize_fp8_1x128"
    if _FP8_E4M3_DT is None:
        raise RuntimeError(f"{fn} requires torch.float8_e4m3fn support")
    _check_cuda_same_device((("x", x),), fn, allow_meta=allow_meta)
    if len(x.shape) != 2:
        raise ValueError(f"{fn} expects 2-D [M, K], got {tuple(x.shape)}")
    if x.shape[0] <= 0 or x.shape[1] <= 0:
        raise ValueError(f"{fn} requires M >= 1 and K >= 1, got {tuple(x.shape)}")
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{fn} expects bfloat16 or float32 x, got {x.dtype}")
    if isinstance(eps, torch.SymFloat):
        return eps
    eff_eps = float(eps)
    if not torch.compiler.is_compiling() and (not math.isfinite(eff_eps) or eff_eps <= 0.0):
        raise ValueError(f"{fn}: eps must be finite and > 0, got {eps!r}")
    return eff_eps


def _validate_quantize_fp8_128x128(w: torch.Tensor, eps: float, *, allow_meta: bool) -> float:
    fn = "sleek.torch.quantize_fp8_128x128"
    if _FP8_E4M3_DT is None:
        raise RuntimeError(f"{fn} requires torch.float8_e4m3fn support")
    _check_cuda_same_device((("w", w),), fn, allow_meta=allow_meta)
    if len(w.shape) not in (2, 3):
        raise ValueError(f"{fn} expects 2-D [N, K] or 3-D [E, N, K], got {tuple(w.shape)}")
    if (len(w.shape) == 3 and w.shape[0] <= 0) or w.shape[-2] <= 0 or w.shape[-1] <= 0:
        raise ValueError(f"{fn} requires positive dims, got {tuple(w.shape)}")
    if w.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{fn} expects bfloat16 or float32 w, got {w.dtype}")
    if isinstance(eps, torch.SymFloat):
        return eps
    eff_eps = float(eps)
    if not torch.compiler.is_compiling() and (not math.isfinite(eff_eps) or eff_eps <= 0.0):
        raise ValueError(f"{fn}: eps must be finite and > 0, got {eps!r}")
    return eff_eps


def _validate_fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    out_dtype: str,
    backend: str,
    ab_stages: int,
    acc_stages: int,
    *,
    allow_meta: bool,
) -> tuple[int | None, int | None]:
    fn = "sleek.torch.fp8_blockwise_gemm"
    _check_cuda_same_device(
        (("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b)),
        fn,
        allow_meta=allow_meta,
    )
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"{fn} expects 2-D a_fp8 [M, K] and b_fp8 [N, K], got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = a_fp8.shape
    N, Kb = b_fp8.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(
            f"{fn}: incompatible shapes a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)} "
            "(M, N, K must be > 0 and K must match)"
        )
    k_blocks = (K + 127) // 128
    n_blocks = (N + 127) // 128
    if len(scale_a.shape) != 2 or scale_a.shape[0] != M or scale_a.shape[1] != k_blocks:
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if len(scale_b.shape) != 2 or scale_b.shape[0] != n_blocks or scale_b.shape[1] != k_blocks:
        raise ValueError(f"{fn}: scale_b shape {tuple(scale_b.shape)} != expected {(n_blocks, k_blocks)}")
    _check_fp8_input_dtype("a_fp8", a_fp8, fn)
    _check_fp8_input_dtype("b_fp8", b_fp8, fn)
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 scales, got scale_a={scale_a.dtype}, scale_b={scale_b.dtype}"
        )
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    _validate_blockwise_backend(backend, fn)
    eff_ab = _validate_encoded_pos_int(ab_stages, "ab_stages", fn)
    eff_acc = _validate_encoded_pos_int(acc_stages, "acc_stages", fn)
    return eff_ab, eff_acc


def _validate_fp8_blockwise_grouped_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_experts: torch.Tensor,
    scale_b_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    out_dtype: str,
    backend: str,
    ab_stages: int,
    acc_stages: int,
    *,
    allow_meta: bool,
) -> tuple[int | None, int | None]:
    fn = "sleek.torch.fp8_blockwise_grouped_gemm"
    _check_cuda_same_device(
        (
            ("a_fp8", a_fp8),
            ("scale_a", scale_a),
            ("b_fp8_experts", b_fp8_experts),
            ("scale_b_experts", scale_b_experts),
            ("expert_offsets", expert_offsets),
        ),
        fn,
        allow_meta=allow_meta,
    )
    if len(a_fp8.shape) != 2 or len(b_fp8_experts.shape) != 3:
        raise ValueError(
            f"{fn} expects a_fp8 [M_total, K] and b_fp8_experts [E, N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8_experts.shape)}"
        )
    M, K = a_fp8.shape
    E, N, Kb = b_fp8_experts.shape
    if M <= 0 or E <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(
            f"{fn}: incompatible shapes a={tuple(a_fp8.shape)}, b={tuple(b_fp8_experts.shape)} "
            "(M, E, N, K must be > 0 and K must match)"
        )
    k_blocks = (K + 127) // 128
    n_blocks = (N + 127) // 128
    if len(scale_a.shape) != 2 or scale_a.shape[0] != M or scale_a.shape[1] != k_blocks:
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if (
        len(scale_b_experts.shape) != 3
        or scale_b_experts.shape[0] != E
        or scale_b_experts.shape[1] != n_blocks
        or scale_b_experts.shape[2] != k_blocks
    ):
        raise ValueError(
            f"{fn}: scale_b_experts shape {tuple(scale_b_experts.shape)} != expected {(E, n_blocks, k_blocks)}"
        )
    if len(expert_offsets.shape) != 1 or expert_offsets.shape[0] != E + 1:
        raise ValueError(
            f"{fn}: expert_offsets must have shape ({E + 1},), got {tuple(expert_offsets.shape)}"
        )
    _check_fp8_input_dtype("a_fp8", a_fp8, fn)
    _check_fp8_input_dtype("b_fp8_experts", b_fp8_experts, fn)
    if scale_a.dtype != torch.float32 or scale_b_experts.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 scales, got scale_a={scale_a.dtype}, scale_b_experts={scale_b_experts.dtype}"
        )
    if expert_offsets.dtype != torch.int32:
        raise TypeError(f"{fn} requires int32 expert_offsets, got {expert_offsets.dtype}")
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    _validate_blockwise_backend(backend, fn)
    eff_ab = _validate_encoded_pos_int(ab_stages, "ab_stages", fn)
    eff_acc = _validate_encoded_pos_int(acc_stages, "acc_stages", fn)
    return eff_ab, eff_acc


def _validate_pack_w4_groupwise(
    w: torch.Tensor,
    fmt: str,
    group_size: int,
    scale_dtype: str,
    *,
    allow_meta: bool,
) -> tuple[str, int]:
    fn = "sleek.torch.pack_w4_groupwise"
    _check_cuda_same_device((("w", w),), fn, allow_meta=allow_meta)
    gs = _validate_group_size(group_size, fn)
    eff_fmt = _normalize_w4_fmt(fmt)
    if len(w.shape) != 2:
        raise ValueError(f"{fn} expects 2-D weight [N, K], got {tuple(w.shape)}")
    if w.shape[0] <= 0 or w.shape[1] <= 0 or (w.shape[1] % gs) != 0:
        raise ValueError(f"{fn}: N={w.shape[0]} and K={w.shape[1]} must be positive with K divisible by group_size={gs}")
    if w.dtype not in (torch.bfloat16, torch.float32, torch.float16, torch.float64):
        raise TypeError(f"{fn}: unsupported weight dtype {w.dtype}")
    if scale_dtype not in ("bfloat16", "float32"):
        raise ValueError(f"{fn}: scale_dtype must be 'bfloat16' or 'float32', got {scale_dtype!r}")
    return eff_fmt, gs


def _validate_w4a16_linear(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    fmt: str,
    group_size: int,
    *,
    allow_meta: bool,
    allow_nd: bool,
) -> tuple[str, int]:
    fn = "sleek.torch.w4a16_linear"
    _check_cuda_same_device((("x", x), ("q_packed", q_packed), ("scales", scales)), fn, allow_meta=allow_meta)
    gs = _validate_group_size(group_size, fn)
    eff_fmt = _normalize_w4_fmt(fmt)
    if allow_nd:
        if len(x.shape) < 2:
            raise ValueError(f"{fn} expects x of rank >= 2 [..., K], got {tuple(x.shape)}")
    elif len(x.shape) not in (2, 3):
        raise ValueError(f"{fn} expects 2-D or 3-D x, got {tuple(x.shape)}")
    if len(q_packed.shape) != 2:
        raise ValueError(f"{fn} expects 2-D q_packed [N, K//2], got {tuple(q_packed.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"{fn} expects bfloat16 x, got {x.dtype}")
    if q_packed.dtype != torch.uint8:
        raise TypeError(f"{fn} expects uint8 q_packed, got {q_packed.dtype}")
    if scales.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{fn} expects bfloat16 or float32 scales, got {scales.dtype}")
    k_dim = x.shape[-1]
    n_dim = q_packed.shape[0]
    if any(d <= 0 for d in x.shape) or n_dim <= 0 or k_dim <= 0 or (k_dim % gs) != 0 or q_packed.shape[1] * 2 != k_dim:
        raise ValueError(
            f"{fn}: positive dims required with K={k_dim} divisible by group_size={gs} "
            f"matching q_packed={tuple(q_packed.shape)}"
        )
    if len(scales.shape) != 2 or scales.shape[0] != n_dim or scales.shape[1] != k_dim // gs:
        raise ValueError(f"{fn}: scales shape {tuple(scales.shape)} != expected {(n_dim, k_dim // gs)}")
    return eff_fmt, gs


def _validate_tma_reduce_add_rows(
    src_tiles: torch.Tensor,
    dst: torch.Tensor,
    tile_indices: torch.Tensor | None,
    use_2d_tmap: bool,
    g_chunk: int,
    *,
    allow_meta: bool,
) -> int | None:
    fn = "sleek.torch.tma_reduce_add_rows"
    if torch.is_grad_enabled() and (src_tiles.requires_grad or dst.requires_grad):
        raise RuntimeError(_TMA_REDUCE_AUTOGRAD_ERR)
    _check_cuda_same_device(
        (("src_tiles", src_tiles), ("dst", dst), ("tile_indices", tile_indices)),
        fn,
        allow_meta=allow_meta,
    )
    if src_tiles.dtype != torch.float32 or dst.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 src_tiles and dst, got {src_tiles.dtype} and {dst.dtype}"
        )
    if tile_indices is not None and tile_indices.dtype != torch.int32:
        raise TypeError(f"{fn} requires int32 tile_indices, got {tile_indices.dtype}")
    if not dst.is_contiguous():
        raise ValueError(f"{fn}: dst must be contiguous (mutated in-place)")
    if len(src_tiles.shape) == 3:
        G, M, N = src_tiles.shape
    elif len(src_tiles.shape) == 2:
        G, N = src_tiles.shape
        M = 1
    else:
        raise ValueError(f"{fn} expects 2-D [G, N] or 3-D [G, M, N] src_tiles, got {tuple(src_tiles.shape)}")
    if len(dst.shape) == 2:
        M_dst, N_dst = dst.shape
    elif len(dst.shape) == 1:
        M_dst, N_dst = 1, dst.shape[0]
    else:
        raise ValueError(f"{fn} expects 1-D [N] or 2-D [M_dst, N] dst, got {tuple(dst.shape)}")
    if G <= 0 or M <= 0 or N <= 0 or M_dst <= 0 or N_dst <= 0:
        raise ValueError(
            f"{fn} requires positive dims, got src_tiles={tuple(src_tiles.shape)}, dst={tuple(dst.shape)}"
        )
    if N != N_dst:
        raise ValueError(f"{fn}: feature dim mismatch src_tiles.shape[-1]={N} vs dst.shape[-1]={N_dst}")
    if (N % 4) != 0:
        raise ValueError(f"{fn} requires N divisible by 4 (16-byte TMA alignment), got N={N}")
    if tile_indices is None:
        if M != M_dst:
            raise ValueError(f"{fn}: dst rows M_dst={M_dst} != src rows M={M} when tile_indices is None")
    else:
        if use_2d_tmap:
            raise ValueError(f"{fn}: use_2d_tmap=True does not support tile_indices")
        idx_shape = tuple(tile_indices.shape)
        if len(src_tiles.shape) == 2:
            valid_idx = len(idx_shape) == 1 and idx_shape[0] == G
        else:
            valid_idx = (len(idx_shape) == 2 and idx_shape[0] == G and idx_shape[1] == M) or (
                len(idx_shape) == 1 and idx_shape[0] == M
            )
        if not valid_idx:
            raise ValueError(
                f"{fn}: incompatible tile_indices shape {idx_shape} for src_tiles={tuple(src_tiles.shape)}"
            )
    return _validate_encoded_pos_int(g_chunk, "g_chunk", fn)


def _validate_mamba2_ssd_chunk_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit_lo: float,
    dt_limit_hi: float,
    initial_states: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[float, float]:
    fn = "sleek.torch.mamba2_ssd_chunk_scan"
    tensors = (
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
        ("D", D),
        ("z", z),
        ("dt_bias", dt_bias),
        ("initial_states", initial_states),
    )
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, (int, torch.SymInt))
        or (chunk_size != 32 and chunk_size != 64)
    ):
        raise ValueError(f"{fn}: chunk_size must be in {_VALID_SSM_CHUNK_SIZES}, got {chunk_size!r}")

    if len(x.shape) != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {tuple(x.shape)}")
    B, T, H, P = x.shape
    if len(dt.shape) != 3 or dt.shape[0] != B or dt.shape[1] != T or dt.shape[2] != H:
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or A.shape[0] != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 4 or len(C_ssm.shape) != 4:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 4-D [B, T, G, N], "
            f"got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, Tb, G, N = B_ssm.shape
    if Bb != B or Tb != T or tuple(C_ssm.shape) != (B, T, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, T, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    if B <= 0 or T <= 0 or H <= 0 or G <= 0:
        raise ValueError(f"{fn}: B, T, H, G must all be >= 1, got B={B}, T={T}, H={H}, G={G}")
    if (H % G) != 0:
        raise ValueError(f"{fn}: nheads ({H}) must be divisible by ngroups ({G})")
    if P != 32 and P != 64 and P != 128:
        raise ValueError(f"{fn}: headdim P must be in {_VALID_SSM_HEADDIMS}, got {P}")
    if N != 16 and N != 32 and N != 64 and N != 128:
        raise ValueError(f"{fn}: dstate N must be in {_VALID_SSM_DSTATES}, got {N}")

    if x.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: x must have dtype bfloat16, got {x.dtype}")
    if dt.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: dt must have dtype float32 or bfloat16, got {dt.dtype}")
    if A.dtype != torch.float32:
        raise TypeError(f"{fn}: A must have dtype float32, got {A.dtype}")
    if B_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: B_ssm must have dtype bfloat16, got {B_ssm.dtype}")
    if C_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: C_ssm must have dtype bfloat16, got {C_ssm.dtype}")

    if D is not None:
        if len(D.shape) != 1 or D.shape[0] != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        if D.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: D must have dtype float32 or bfloat16, got {D.dtype}")
    if z is not None:
        if len(z.shape) != 4 or tuple(z.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {tuple(z.shape)}")
        if z.dtype != torch.bfloat16:
            raise TypeError(f"{fn}: z must have dtype bfloat16, got {z.dtype}")
    if dt_bias is not None:
        if len(dt_bias.shape) != 1 or dt_bias.shape[0] != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        if dt_bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: dt_bias must have dtype float32 or bfloat16, got {dt_bias.dtype}")
    if initial_states is not None:
        if len(initial_states.shape) != 4 or tuple(initial_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: initial_states must have shape {(B, H, P, N)}, got {tuple(initial_states.shape)}"
            )
        if initial_states.dtype != torch.float32:
            raise TypeError(f"{fn}: initial_states must have dtype float32, got {initial_states.dtype}")

    return _validate_ssm_dt_limit(dt_limit_lo, dt_limit_hi, fn)


def _validate_ssd_workspace(
    workspace: Any,
    x: torch.Tensor,
    B_ssm: torch.Tensor,
    chunk_size: int,
    *,
    allow_meta: bool,
    fn_name: str = "sleek.torch.mamba2_ssd_chunk_scan",
    grad_err: str = _MAMBA2_WS_AUTOGRAD_ERR,
) -> tuple[Any, Any, Any, Any] | None:
    if not isinstance(workspace, SSDWorkspace):
        raise TypeError(f"{fn_name}: workspace must be an SSDWorkspace, got {type(workspace).__name__}")

    B, T, H, P = x.shape
    G, N = B_ssm.shape[2], B_ssm.shape[3]
    nchunks = (T + chunk_size - 1) // chunk_size

    raw_bufs = (
        ("workspace.dt_eff", workspace.dt_eff, (B, nchunks, H, chunk_size), 4),
        ("workspace.dA_cumsum", workspace.dA_cumsum, (B, nchunks, H, chunk_size), 4),
        ("workspace.chunk_states", workspace.chunk_states, (B, nchunks, H, P, N), 16),
        ("workspace.cb", workspace.cb, (B, nchunks, G, chunk_size, chunk_size), 8),
    )

    if torch.is_grad_enabled() and any(
        isinstance(buf, torch.Tensor) and buf.requires_grad for _, buf, _, _ in raw_bufs
    ):
        raise RuntimeError(grad_err)
    for name, buf, _, _ in raw_bufs:
        if buf is None or not hasattr(buf, "shape"):
            raise ValueError(f"{fn_name}: {name} must be a valid tensor buffer")
        if getattr(buf, "_ro", False):
            raise RuntimeError(f"{fn_name}: {name} is read-only and cannot be mutated")

    # Under torch.compile / FakeTensorMode, mamba2_ssd_chunk_scan(_bwd) routes to the functional
    # custom_op (workspace buffers are not reused). Validate actual underlying buffer .shape and
    # dtype (not just spoofable metadata fields) without DLPack/torch conversion so both
    # sleek.Tensor- and torch.Tensor-backed SSDWorkspace objects trace with 0 graph breaks.
    if torch.compiler.is_compiling() or allow_meta:
        for name, buf, want_shape, _ in raw_bufs:
            got_dt = _ws_buf_dtype_name(buf)
            if got_dt != "float32":
                raise TypeError(f"{fn_name}: {name} must have dtype float32, got {getattr(buf, 'dtype', got_dt)}")
            got_shape = buf.shape
            if len(got_shape) != len(want_shape) or any(
                g != w for g, w in zip(got_shape, want_shape, strict=True)
            ):
                if torch.compiler.is_compiling():
                    raise ValueError(
                        f"{fn_name}: workspace dimensions do not match inputs ({name} shape mismatch)"
                    )
                raise ValueError(
                    f"{fn_name}: workspace dimensions do not match inputs: "
                    f"{name} shape {tuple(got_shape)} != expected {tuple(want_shape)}"
                )
        return None

    # Validate sleek.Tensor workspaces directly without torch.from_dlpack (avoids DLPack stream-0
    # synchronization barriers that would break torch.cuda.graph capture and non-default streams).
    checked_bufs: list[tuple[str, Any]] = []
    ref_dev = x.device
    ref_idx: int | None = None
    for name, buf, want_shape, req_align in raw_bufs:
        if _is_sleek_tensor(buf):
            ws_dev = getattr(buf, "device", None)
            if not getattr(buf, "is_cuda", False):
                raise ValueError(f"{fn_name}: {name} must live on a CUDA device, got device={ws_dev!r}")
            if ref_idx is None:
                ref_idx = ref_dev.index if ref_dev.index is not None else int(torch.cuda.current_device())
            ws_idx = getattr(ws_dev, "index", None)
            if ws_idx is None:
                from .. import cuda as _sleek_cuda

                ws_idx = int(_sleek_cuda.current_device())
            if int(ws_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn_name}: all tensor arguments must be on the same device, "
                    f"got x.device={ref_dev!r} vs {name}.device=cuda:{int(ws_idx)}"
                )
            ws_dt = _sleek_dtype_name(buf)
            if ws_dt != "float32":
                raise TypeError(f"{fn_name}: {name} must have dtype float32, got {buf.dtype}")
            if not buf.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")
            ws_buf = buf
        else:
            ws_buf = _as_torch_tensor(buf)
            if torch.is_grad_enabled() and ws_buf.requires_grad:
                raise RuntimeError(grad_err)
            _check_cuda_same_device((("x", x), (name, ws_buf)), fn_name, allow_meta=False)
            if ws_buf.dtype != torch.float32:
                raise TypeError(f"{fn_name}: {name} must have dtype float32, got {ws_buf.dtype}")
            if not ws_buf.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")
        want_ints = tuple(int(v) for v in want_shape)
        if tuple(int(v) for v in ws_buf.shape) != want_ints:
            raise ValueError(f"{fn_name}: {name} shape {tuple(ws_buf.shape)} != expected {want_ints}")
        if (int(ws_buf.data_ptr()) % req_align) != 0:
            raise ValueError(f"{fn_name}: {name} pointer must be {req_align}-byte aligned")
        checked_bufs.append((name, ws_buf))

    for i in range(len(checked_bufs)):
        n1, b1 = checked_bufs[i]
        s1, e1 = _tensor_byte_range(b1)
        for j in range(i + 1, len(checked_bufs)):
            n2, b2 = checked_bufs[j]
            s2, e2 = _tensor_byte_range(b2)
            if s1 < e2 and s2 < e1:
                raise ValueError(f"{fn_name}: {n1} and {n2} must not alias or overlap in memory")

    return (
        checked_bufs[0][1],
        checked_bufs[1][1],
        checked_bufs[2][1],
        checked_bufs[3][1],
    )


def _validate_mamba2_ssd_chunk_scan_bwd(
    dout: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    chunk_size: int,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit_lo: float,
    dt_limit_hi: float,
    initial_states: torch.Tensor | None,
    dfinal_states: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[float, float]:
    fn = "sleek.torch.mamba2_ssd_chunk_scan_bwd"
    lo, hi = _validate_mamba2_ssd_chunk_scan(
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        chunk_size,
        D,
        z,
        dt_bias,
        dt_limit_lo,
        dt_limit_hi,
        initial_states,
        allow_meta=allow_meta,
        check_contiguous=check_contiguous,
    )
    _check_cuda_same_device(
        (("x", x), ("dout", dout), ("dfinal_states", dfinal_states)),
        fn,
        allow_meta=allow_meta,
    )
    if check_contiguous:
        if not dout.is_contiguous():
            raise ValueError(f"{fn}: dout must be contiguous")
        if dfinal_states is not None and not dfinal_states.is_contiguous():
            raise ValueError(f"{fn}: dfinal_states must be contiguous")

    B, T, H, P = x.shape
    N = B_ssm.shape[3]
    if len(dout.shape) != 4 or tuple(dout.shape) != (B, T, H, P):
        raise ValueError(f"{fn}: dout must have shape {(B, T, H, P)}, got {tuple(dout.shape)}")
    if dout.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: dout must have dtype bfloat16, got {dout.dtype}")
    if dfinal_states is not None:
        if len(dfinal_states.shape) != 4 or tuple(dfinal_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: dfinal_states must have shape {(B, H, P, N)}, got {tuple(dfinal_states.shape)}"
            )
        if dfinal_states.dtype != torch.float32:
            raise TypeError(f"{fn}: dfinal_states must have dtype float32, got {dfinal_states.dtype}")
    if check_contiguous and not allow_meta and not torch.compiler.is_compiling():
        for nm, buf in (("dout", dout), ("x", x), ("B_ssm", B_ssm), ("C_ssm", C_ssm)):
            if (int(buf.data_ptr()) % 4) != 0:
                raise ValueError(f"{fn}: {nm} pointer must be 4-byte aligned")
        if z is not None and (int(z.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")
    return lo, hi


def _validate_ssd_bwd_workspace(
    bwd_workspace: Any,
    x: torch.Tensor,
    dt: torch.Tensor,
    B_ssm: torch.Tensor,
    chunk_size: int,
    *,
    has_D: bool,
    has_z: bool,
    has_initial_states: bool,
    allow_meta: bool,
) -> list[tuple[str, Any]] | None:
    fn = "sleek.torch.mamba2_ssd_chunk_scan_bwd"
    if not isinstance(bwd_workspace, SSDBwdWorkspace):
        raise TypeError(
            f"{fn}: bwd_workspace must be an SSDBwdWorkspace, got {type(bwd_workspace).__name__}"
        )

    B, T, H, P = x.shape
    G, N = B_ssm.shape[2], B_ssm.shape[3]
    nchunks = (T + chunk_size - 1) // chunk_size
    want_dt = "float32" if dt.dtype == torch.float32 else "bfloat16"

    named_bufs = bwd_workspace._named_buffers()
    if torch.is_grad_enabled() and any(
        isinstance(buf, torch.Tensor) and buf.requires_grad for _, buf in named_bufs
    ):
        raise RuntimeError(_MAMBA2_BWD_WS_AUTOGRAD_ERR)
    if any(getattr(buf, "_ro", False) for _, buf in named_bufs):
        raise RuntimeError(f"{fn}: bwd_workspace contains a read-only buffer and cannot be mutated")

    if torch.compiler.is_compiling() or allow_meta:
        pn_blocks = (P * N) // 512
        n_tiles = 2 if N == 128 else 1
        p_tiles = 2 if P == 128 else 1
        m_tiles = 2 if chunk_size == 64 else 1
        d_tiles = m_tiles * p_tiles

        required: list[tuple[str, Any, tuple[Any, ...], str]] = [
            ("bwd_workspace.dstates", bwd_workspace.dstates, (B, nchunks, H, P, N), "float32"),
            ("bwd_workspace.dcb", bwd_workspace.dcb, (B, nchunks, G, chunk_size, chunk_size), "float32"),
            ("bwd_workspace.ddA_sp_partials", bwd_workspace.ddA_sp_partials, (B, nchunks, H, pn_blocks), "float32"),
            ("bwd_workspace.ddA_intra_0", bwd_workspace.ddA_intra_0, (B, nchunks, H, chunk_size), "float32"),
            ("bwd_workspace.ddt_intra_0", bwd_workspace.ddt_intra_0, (B, nchunks, H, chunk_size), "float32"),
            (
                "bwd_workspace.ddA_inter_partials",
                bwd_workspace.ddA_inter_partials,
                (B, nchunks, H, n_tiles, chunk_size),
                "float32",
            ),
            (
                "bwd_workspace.ddt_state_partials",
                bwd_workspace.ddt_state_partials,
                (B, nchunks, H, n_tiles, chunk_size),
                "float32",
            ),
            ("bwd_workspace.dA_chunk_partials", bwd_workspace.dA_chunk_partials, (B, nchunks, H), "float32"),
            (
                "bwd_workspace.ddt_bias_chunk_partials",
                bwd_workspace.ddt_bias_chunk_partials,
                (B, nchunks, H),
                "float32",
            ),
            ("bwd_workspace.dx", bwd_workspace.dx, (B, T, H, P), "bfloat16"),
            ("bwd_workspace.ddt", bwd_workspace.ddt, (B, T, H), want_dt),
            ("bwd_workspace.dA", bwd_workspace.dA, (H,), "float32"),
            ("bwd_workspace.dB", bwd_workspace.dB, (B, T, G, N), "bfloat16"),
            ("bwd_workspace.dC", bwd_workspace.dC, (B, T, G, N), "bfloat16"),
            ("bwd_workspace.ddt_bias", bwd_workspace.ddt_bias, (H,), "float32"),
        ]
        if chunk_size == 64 or bwd_workspace.ddA_intra_1 is not None or bwd_workspace.ddt_intra_1 is not None:
            if chunk_size == 64 and (
                bwd_workspace.ddA_intra_1 is None or bwd_workspace.ddt_intra_1 is None
            ):
                raise ValueError(
                    f"{fn}: chunk_size=64 requires bwd_workspace.ddA_intra_1 and bwd_workspace.ddt_intra_1"
                )
            if bwd_workspace.ddA_intra_1 is not None:
                required.append(
                    ("bwd_workspace.ddA_intra_1", bwd_workspace.ddA_intra_1, (B, nchunks, H, chunk_size), "float32")
                )
            if bwd_workspace.ddt_intra_1 is not None:
                required.append(
                    ("bwd_workspace.ddt_intra_1", bwd_workspace.ddt_intra_1, (B, nchunks, H, 32), "float32")
                )
        if has_D or bwd_workspace.dD is not None or bwd_workspace.dD_partials is not None:
            if has_D and (bwd_workspace.dD is None or bwd_workspace.dD_partials is None):
                raise ValueError(f"{fn}: D was provided but bwd_workspace was allocated with has_D=False")
            if bwd_workspace.dD_partials is not None:
                required.append(
                    ("bwd_workspace.dD_partials", bwd_workspace.dD_partials, (B, nchunks, H, d_tiles), "float32")
                )
            if bwd_workspace.dD is not None:
                required.append(("bwd_workspace.dD", bwd_workspace.dD, (H,), "float32"))
        if has_z or bwd_workspace.y_pre is not None or bwd_workspace.dy_pre is not None or bwd_workspace.dz is not None:
            if has_z and (
                bwd_workspace.y_pre is None or bwd_workspace.dy_pre is None or bwd_workspace.dz is None
            ):
                raise ValueError(f"{fn}: z was provided but bwd_workspace was allocated with has_z=False")
            if bwd_workspace.y_pre is not None:
                required.append(("bwd_workspace.y_pre", bwd_workspace.y_pre, (B, T, H, P), "bfloat16"))
            if bwd_workspace.dy_pre is not None:
                required.append(("bwd_workspace.dy_pre", bwd_workspace.dy_pre, (B, T, H, P), "bfloat16"))
            if bwd_workspace.dz is not None:
                required.append(("bwd_workspace.dz", bwd_workspace.dz, (B, T, H, P), "bfloat16"))
        if has_initial_states or bwd_workspace.dinitial_states is not None:
            if has_initial_states and bwd_workspace.dinitial_states is None:
                raise ValueError(
                    f"{fn}: initial_states was provided but bwd_workspace.dinitial_states is None"
                )
            if bwd_workspace.dinitial_states is not None:
                required.append(
                    ("bwd_workspace.dinitial_states", bwd_workspace.dinitial_states, (B, H, P, N), "float32")
                )

        for name, buf, want_shape, want_buf_dt in required:
            if buf is None or not hasattr(buf, "shape"):
                raise ValueError(f"{fn}: {name} must be a valid tensor buffer")
            if getattr(buf, "_ro", False):
                raise RuntimeError(f"{fn}: {name} is read-only and cannot be mutated")
            got_dt = _ws_buf_dtype_name(buf)
            if got_dt != want_buf_dt:
                raise TypeError(
                    f"{fn}: {name} must have dtype {want_buf_dt}, got {getattr(buf, 'dtype', got_dt)}"
                )
            got_shape = buf.shape
            if len(got_shape) != len(want_shape) or any(
                g != w for g, w in zip(got_shape, want_shape, strict=True)
            ):
                if torch.compiler.is_compiling():
                    raise ValueError(
                        f"{fn}: bwd_workspace dimensions do not match inputs ({name} shape mismatch)"
                    )
                raise ValueError(
                    f"{fn}: bwd_workspace dimensions do not match inputs: "
                    f"{name} shape {tuple(got_shape)} != expected {tuple(want_shape)}"
                )
        return None

    bwd_workspace.validate(
        int(B),
        int(T),
        int(H),
        int(G),
        int(P),
        int(N),
        chunk_size=int(chunk_size),
        dt_dtype=want_dt,
        has_D=has_D,
        has_z=has_z,
        has_initial_states=has_initial_states,
    )
    ref_idx = x.device.index if x.device.index is not None else int(torch.cuda.current_device())
    for name, buf in named_bufs:
        if isinstance(buf, torch.Tensor):
            _check_cuda_same_device((("x", x), (name, buf)), fn, allow_meta=False)
        else:
            b_dev = getattr(buf, "device", None)
            b_idx = getattr(b_dev, "index", None)
            if b_idx is None:
                from .. import cuda as _sleek_cuda

                b_idx = int(_sleek_cuda.current_device())
            if int(b_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn}: all tensor arguments must be on the same device, "
                    f"got x.device={x.device!r} vs {name}.device=cuda:{int(b_idx)}"
                )
    return named_bufs


def _validate_mamba2_ssd_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    state: torch.Tensor,
    D: torch.Tensor | None,
    z: torch.Tensor | None,
    dt_bias: torch.Tensor | None,
    dt_limit_lo: float,
    dt_limit_hi: float,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[float, float]:
    fn = "sleek.torch.mamba2_ssd_step"
    if torch.is_grad_enabled() and _any_requires_grad(x, dt, A, B_ssm, C_ssm, state, D, z, dt_bias):
        raise RuntimeError(_MAMBA2_STEP_AUTOGRAD_ERR)
    tensors = (
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
        ("state", state),
        ("D", D),
        ("z", z),
        ("dt_bias", dt_bias),
    )
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if not state.is_contiguous():
        raise ValueError(f"{fn}: state must be contiguous (mutated in-place)")
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, H, P], got {tuple(x.shape)}")
    B, H, P = x.shape
    if len(dt.shape) != 2 or dt.shape[0] != B or dt.shape[1] != H:
        raise ValueError(f"{fn}: dt must have shape {(B, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or A.shape[0] != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 3 or len(C_ssm.shape) != 3:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 3-D [B, G, N], "
            f"got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, G, N = B_ssm.shape
    if Bb != B or tuple(C_ssm.shape) != (B, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    if len(state.shape) != 4 or tuple(state.shape) != (B, H, P, N):
        raise ValueError(f"{fn}: state must have shape {(B, H, P, N)}, got {tuple(state.shape)}")
    if B <= 0 or H <= 0 or G <= 0:
        raise ValueError(f"{fn}: B, H, G must all be >= 1, got B={B}, H={H}, G={G}")
    if (H % G) != 0:
        raise ValueError(f"{fn}: nheads ({H}) must be divisible by ngroups ({G})")
    if P != 32 and P != 64 and P != 128:
        raise ValueError(f"{fn}: headdim P must be in {_VALID_SSM_HEADDIMS}, got {P}")
    if N != 16 and N != 32 and N != 64 and N != 128:
        raise ValueError(f"{fn}: dstate N must be in {_VALID_SSM_DSTATES}, got {N}")

    if x.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: x must have dtype bfloat16, got {x.dtype}")
    if dt.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: dt must have dtype float32 or bfloat16, got {dt.dtype}")
    if A.dtype != torch.float32:
        raise TypeError(f"{fn}: A must have dtype float32, got {A.dtype}")
    if B_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: B_ssm must have dtype bfloat16, got {B_ssm.dtype}")
    if C_ssm.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: C_ssm must have dtype bfloat16, got {C_ssm.dtype}")
    if state.dtype != torch.float32:
        raise TypeError(f"{fn}: state must have dtype float32, got {state.dtype}")

    if D is not None:
        if len(D.shape) != 1 or D.shape[0] != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        if D.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: D must have dtype float32 or bfloat16, got {D.dtype}")
    if z is not None:
        if len(z.shape) != 3 or tuple(z.shape) != (B, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, H, P)}, got {tuple(z.shape)}")
        if z.dtype != torch.bfloat16:
            raise TypeError(f"{fn}: z must have dtype bfloat16, got {z.dtype}")
    if dt_bias is not None:
        if len(dt_bias.shape) != 1 or dt_bias.shape[0] != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        if dt_bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: dt_bias must have dtype float32 or bfloat16, got {dt_bias.dtype}")

    if not allow_meta and check_contiguous:
        _check_no_byte_overlap(
            (("state", state),),
            (
                ("x", x),
                ("dt", dt),
                ("A", A),
                ("B_ssm", B_ssm),
                ("C_ssm", C_ssm),
                ("D", D),
                ("z", z),
                ("dt_bias", dt_bias),
            ),
            fn,
        )

    return _validate_ssm_dt_limit(dt_limit_lo, dt_limit_hi, fn)


def _validate_splitk_mode(mode: Any, fn_name: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_SPLITK_MODES}, got {mode!r}")
    norm = mode.strip().lower()
    if norm not in _VALID_SPLITK_MODES:
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_SPLITK_MODES}, got {mode!r}")
    return norm


def _encode_split_k(split_k: str | int, fn_name: str) -> int:
    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {split_k!r}")
        return -1
    if isinstance(split_k, bool):
        raise TypeError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got bool ({split_k!r})")
    if not isinstance(split_k, (int, torch.SymInt)):
        if not torch.compiler.is_compiling() and isinstance(split_k, np.integer):
            split_k = int(split_k)
        else:
            raise TypeError(
                f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {type(split_k).__name__} ({split_k!r})"
            )
    if split_k <= 0 or split_k > _MAX_SPLITK_GRID_Z:
        if torch.compiler.is_compiling() or isinstance(split_k, torch.SymInt):
            raise ValueError(f"{fn_name}: split_k must be in 1..{_MAX_SPLITK_GRID_Z}")
        raise ValueError(f"{fn_name}: split_k must be in 1..{_MAX_SPLITK_GRID_Z}, got {split_k!r}")
    return split_k


def _validate_encoded_split_k(split_k: int, k_blocks: int, k_step: int, fn_name: str) -> int | str:
    if isinstance(split_k, bool) or not isinstance(split_k, (int, torch.SymInt)):
        raise TypeError(f"{fn_name}: split_k must be -1 ('auto') or an integer >= 1, got {split_k!r}")
    if split_k == -1:
        return "auto"
    if split_k <= 0 or split_k > _MAX_SPLITK_GRID_Z:
        if torch.compiler.is_compiling() or isinstance(split_k, torch.SymInt):
            raise ValueError(f"{fn_name}: split_k must be -1 ('auto') or in 1..{_MAX_SPLITK_GRID_Z}")
        raise ValueError(f"{fn_name}: split_k must be -1 ('auto') or in 1..{_MAX_SPLITK_GRID_Z}, got {split_k!r}")
    if split_k > k_blocks:
        if (
            torch.compiler.is_compiling()
            or isinstance(split_k, torch.SymInt)
            or isinstance(k_blocks, torch.SymInt)
        ):
            raise ValueError(
                f"{fn_name}: split_k exceeds available K-blocks (K//{k_step}); "
                f"use split_k <= K//{k_step} or split_k='auto'"
            )
        raise ValueError(
            f"{fn_name}: split_k={split_k} exceeds available K-blocks ({k_blocks} = K//{k_step}); "
            f"use split_k <= {k_blocks} or split_k='auto'"
        )
    return split_k


def _validate_splitk_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    split_k: int,
    mode: str,
    out_dtype: str,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[int | str, str]:
    fn = "sleek.torch.splitk_bf16_gemm"
    _check_cuda_same_device((("a", a), ("b", b)), fn, allow_meta=allow_meta)
    if check_contiguous:
        if not a.is_contiguous():
            raise ValueError(f"{fn}: a must be contiguous")
        if not b.is_contiguous():
            raise ValueError(f"{fn}: b must be contiguous")
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError(
            f"{fn}: expects 2-D a [M, K] and b [N, K], got a={tuple(a.shape)}, b={tuple(b.shape)}"
        )
    M, K = a.shape
    N, Kb = b.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (M, N, K, Kb)):
            raise ValueError(f"{fn}: incompatible shapes for a [M, K] and b [N, K]")
        raise ValueError(f"{fn}: incompatible shapes a={(M, K)}, b={(N, Kb)}")
    if (N % 16) != 0:
        if torch.compiler.is_compiling() or isinstance(N, torch.SymInt):
            raise ValueError(f"{fn}: N must be divisible by 16")
        raise ValueError(f"{fn}: N must be divisible by 16, got N={N}")
    if (K % 64) != 0:
        if torch.compiler.is_compiling() or isinstance(K, torch.SymInt):
            raise ValueError(f"{fn}: K must be divisible by 64")
        raise ValueError(f"{fn}: K must be divisible by 64, got K={K}")
    if a.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: a must have dtype bfloat16, got {a.dtype}")
    if b.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: b must have dtype bfloat16, got {b.dtype}")
    eff_mode = _validate_splitk_mode(mode, fn)
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    eff_sk = _validate_encoded_split_k(split_k, K // 64, 64, fn)
    if check_contiguous and not allow_meta and not torch.compiler.is_compiling():
        if (int(a.data_ptr()) % 16) != 0 or (int(b.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a and b pointers must be 16-byte aligned")
    return eff_sk, eff_mode


def _validate_splitk_fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    split_k: int,
    mode: str,
    out_dtype: str,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> tuple[int | str, str]:
    fn = "sleek.torch.splitk_fp8_blockwise_gemm"
    tensors = (("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b))
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"{fn}: expects 2-D a_fp8 [M, K] and b_fp8 [N, K], got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = a_fp8.shape
    N, Kb = b_fp8.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb or (N % 128) != 0 or (K % 128) != 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (M, N, K, Kb)):
            raise ValueError(
                f"{fn}: incompatible shapes for a_fp8 [M, K] and b_fp8 [N, K] "
                "(M, N, K must be > 0, N and K divisible by 128, and K must match)"
            )
        raise ValueError(
            f"{fn}: incompatible shapes a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)} "
            "(M, N, K must be > 0, N and K divisible by 128, and K must match)"
        )
    k_blocks = K // 128
    n_blocks = N // 128
    if len(scale_a.shape) != 2 or scale_a.shape[0] != M or scale_a.shape[1] != k_blocks:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (*scale_a.shape, M, k_blocks)):
            raise ValueError(f"{fn}: scale_a shape mismatch (expected [M, K//128])")
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if len(scale_b.shape) != 2 or scale_b.shape[0] != n_blocks or scale_b.shape[1] != k_blocks:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (*scale_b.shape, n_blocks, k_blocks)):
            raise ValueError(f"{fn}: scale_b shape mismatch (expected [N//128, K//128])")
        raise ValueError(f"{fn}: scale_b shape {tuple(scale_b.shape)} != expected {(n_blocks, k_blocks)}")
    _check_fp8_input_dtype("a_fp8", a_fp8, fn)
    _check_fp8_input_dtype("b_fp8", b_fp8, fn)
    if scale_a.dtype != torch.float32 or scale_b.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 scales, got scale_a={scale_a.dtype}, scale_b={scale_b.dtype}"
        )
    eff_mode = _validate_splitk_mode(mode, fn)
    if out_dtype not in ("bfloat16", "float32"):
        raise TypeError(f"{fn}: out_dtype must be 'bfloat16' or 'float32', got {out_dtype!r}")
    eff_sk = _validate_encoded_split_k(split_k, k_blocks, 128, fn)
    if check_contiguous and not allow_meta and not torch.compiler.is_compiling():
        if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a_fp8 and b_fp8 pointers must be 16-byte aligned")
    return eff_sk, eff_mode


def _validate_splitk_workspace(
    workspace: Any,
    *,
    ref: torch.Tensor,
    M: int,
    N: int,
    K: int,
    enc_sk: int,
    mode: str,
    out_dtype: str,
    precision: str,
    target: str,
    allow_meta: bool,
    fn_name: str,
) -> Any:
    if not isinstance(workspace, SplitKWorkspace):
        raise TypeError(f"{fn_name}: workspace must be a SplitKWorkspace, got {type(workspace).__name__}")

    ws_grad_err = (
        f"{fn_name}: workspace buffers cannot require grad under autograd; "
        "wrap in torch.no_grad() or omit workspace"
    )

    # Under torch.compile, Split-K ops always route to the functional custom_op (workspace buffers
    # are not reused). Validate writability and actual partials.shape without DLPack/torch conversion
    # so both sleek.Tensor- and torch.Tensor-backed SplitKWorkspace objects trace with 0 graph breaks.
    if torch.compiler.is_compiling():
        if getattr(workspace.partials, "_ro", False):
            raise RuntimeError(f"{fn_name}: workspace.partials is read-only and cannot be mutated")
        ws_shape = workspace.partials.shape
        if len(ws_shape) != 3 or ws_shape[1] != M or ws_shape[2] != N:
            raise ValueError(f"{fn_name}: workspace dimensions do not match inputs (M, N)")
        req_slices = enc_sk if (mode == "deterministic" and enc_sk != -1) else 1
        if ws_shape[0] < req_slices:
            raise ValueError(
                f"{fn_name}: workspace split_k is smaller than required split_k for mode={mode!r}"
            )
        if (
            torch.is_grad_enabled()
            and isinstance(workspace.partials, torch.Tensor)
            and workspace.partials.requires_grad
        ):
            raise RuntimeError(ws_grad_err)
        return None

    partials = workspace.partials
    if getattr(partials, "_ro", False):
        raise RuntimeError(f"{fn_name}: workspace.partials is read-only and cannot be mutated")

    # Validate sleek.Tensor workspaces directly without torch.from_dlpack (avoids DLPack stream-0
    # synchronization barriers that would break torch.cuda.graph capture and non-default streams).
    if _is_sleek_tensor(partials):
        ws_partials = partials
        ws_dev = getattr(ws_partials, "device", None)
        ws_dev_type = getattr(ws_dev, "type", None)
        ref_dev = ref.device
        if ref_dev.type == "meta":
            if not (allow_meta and ws_dev_type == "meta"):
                raise ValueError(
                    f"{fn_name}: all tensor arguments must be on the same device, "
                    f"got ref.device={ref_dev!r} vs workspace.partials.device={ws_dev!r}"
                )
        else:
            if not getattr(ws_partials, "is_cuda", False):
                if allow_meta and ws_dev_type == "meta":
                    raise ValueError(
                        f"{fn_name}: all tensor arguments must be on the same device, "
                        f"got ref.device={ref_dev!r} vs workspace.partials.device={ws_dev!r}"
                    )
                raise ValueError(
                    f"{fn_name}: workspace.partials must live on a CUDA device, got device={ws_dev!r}"
                )
            ref_idx = ref_dev.index if ref_dev.index is not None else int(torch.cuda.current_device())
            ws_idx = getattr(ws_dev, "index", None)
            if ws_idx is None:
                from .. import cuda as _sleek_cuda

                ws_idx = int(_sleek_cuda.current_device())
            if int(ws_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn_name}: all tensor arguments must be on the same device, "
                    f"got ref.device={ref_dev!r} vs workspace.partials.device=cuda:{int(ws_idx)}"
                )
        ws_dt = _sleek_dtype_name(ws_partials)
        if ws_dt != "float32":
            raise TypeError(f"{fn_name}: workspace.partials must have dtype float32, got {ws_partials.dtype}")
        if not ws_partials.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.partials must be contiguous")
    else:
        ws_partials = _as_torch_tensor(partials)
        if torch.is_grad_enabled() and ws_partials.requires_grad:
            raise RuntimeError(ws_grad_err)
        _check_cuda_same_device((("ref", ref), ("workspace.partials", ws_partials)), fn_name, allow_meta=allow_meta)
        if ws_partials.dtype != torch.float32:
            raise TypeError(f"{fn_name}: workspace.partials must have dtype float32, got {ws_partials.dtype}")
        if not ws_partials.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.partials must be contiguous")

    if not allow_meta:
        eff_sk = (
            choose_split_k(int(M), int(N), int(K), precision=precision, target=target or None)
            if enc_sk == -1
            else int(enc_sk)
        )
        need_slices = 0
        if eff_sk > 1:
            if mode == "deterministic":
                need_slices = eff_sk
            elif out_dtype == "bfloat16":
                need_slices = 1
        req_slices: int | torch.SymInt = max(1, need_slices)
    else:
        req_slices = enc_sk if (mode == "deterministic" and enc_sk != -1) else 1

    if (
        len(ws_partials.shape) != 3
        or ws_partials.shape[1] != M
        or ws_partials.shape[2] != N
        or ws_partials.shape[0] < req_slices
    ):
        raise ValueError(
            f"{fn_name}: workspace.partials shape {tuple(ws_partials.shape)} incompatible with "
            f"required (>= {req_slices}, {M}, {N})"
        )
    if not allow_meta and (int(ws_partials.data_ptr()) % 16) != 0:
        raise ValueError(f"{fn_name}: workspace.partials pointer must be 16-byte aligned")
    return ws_partials


def _is_exact_same_torch_buffer(a: torch.Tensor, b: torch.Tensor) -> bool:
    return (
        int(a.data_ptr()) == int(b.data_ptr())
        and tuple(int(v) for v in a.shape) == tuple(int(v) for v in b.shape)
        and a.dtype == b.dtype
        and a.is_contiguous()
        and b.is_contiguous()
    )


def _wrap_sleek_or_torch(v: Any) -> torch.Tensor | None:
    if v is None or isinstance(v, torch.Tensor):
        return v
    if _is_sleek_tensor(v):
        return torch.from_dlpack(_NoSyncDLPackProxy(v))
    return _as_torch_tensor(v)


def _validate_gated_ema_scan(
    x: torch.Tensor,
    p: torch.Tensor,
    seg_starts: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    count: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
    fn_name: str = "sleek.torch.gated_ema_scan",
) -> None:
    tensors = (
        ("x", x),
        ("p", p),
        ("seg_starts", seg_starts),
        ("doc_id", doc_id),
        ("count", count),
        ("initial_state", initial_state),
    )
    _check_cuda_same_device(tensors, fn_name, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")

    if len(x.shape) != 3:
        raise ValueError(f"{fn_name}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    B, T, D = x.shape
    if B <= 0 or T <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, T, D)):
            raise ValueError(f"{fn_name}: B, T, D must all be >= 1")
        raise ValueError(f"{fn_name}: B, T, D must all be >= 1, got B={B}, T={T}, D={D}")
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, T, D)):
        if B > _MAX_CUDA_GRID_X or T > _MAX_CUDA_GRID_X or D > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn_name}: dimensions must be <= {_MAX_CUDA_GRID_X}, got B={B}, T={T}, D={D}"
            )
        n_d_tiles = (int(D) + 127) // 128
        if int(B) * n_d_tiles > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn_name}: launch gridDim.x={int(B) * n_d_tiles} exceeds CUDA limit {_MAX_CUDA_GRID_X}"
            )

    if x.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: x must have dtype float32 or bfloat16, got {x.dtype}")
    if p.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: p must have dtype float32 or bfloat16, got {p.dtype}")

    if len(p.shape) == 2:
        if p.shape[0] != B or p.shape[1] != T:
            raise ValueError(
                f"{fn_name}: p must have shape {(B, T)}, {(B, T, 1)}, or {(B, T, D)}, got {tuple(p.shape)}"
            )
    elif len(p.shape) == 3:
        if p.shape[0] != B or p.shape[1] != T or (p.shape[2] != D and p.shape[2] != 1):
            raise ValueError(
                f"{fn_name}: p must have shape {(B, T)}, {(B, T, 1)}, or {(B, T, D)}, got {tuple(p.shape)}"
            )
    else:
        raise ValueError(
            f"{fn_name}: p must have shape {(B, T)}, {(B, T, 1)}, or {(B, T, D)}, got {tuple(p.shape)}"
        )

    if seg_starts is not None:
        if seg_starts.dtype != torch.int32:
            raise TypeError(f"{fn_name}: seg_starts must have dtype int32, got {seg_starts.dtype}")
        if len(seg_starts.shape) != 2 or seg_starts.shape[0] != B or seg_starts.shape[1] != T:
            raise ValueError(f"{fn_name}: seg_starts must have shape {(B, T)}, got {tuple(seg_starts.shape)}")
    if doc_id is not None:
        if doc_id.dtype != torch.int32:
            raise TypeError(f"{fn_name}: doc_id must have dtype int32, got {doc_id.dtype}")
        if len(doc_id.shape) != 2 or doc_id.shape[0] != B or doc_id.shape[1] != T:
            raise ValueError(f"{fn_name}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
    if count is not None:
        if count.dtype != torch.int32:
            raise TypeError(f"{fn_name}: count must have dtype int32, got {count.dtype}")
        if len(count.shape) != 1 or count.shape[0] != B:
            raise ValueError(f"{fn_name}: count must have shape ({B},), got {tuple(count.shape)}")
    if initial_state is not None:
        if initial_state.dtype != torch.float32:
            raise TypeError(
                f"{fn_name}: initial_state must have dtype float32, got {initial_state.dtype}"
            )
        if len(initial_state.shape) != 2 or initial_state.shape[0] != B or initial_state.shape[1] != D:
            raise ValueError(
                f"{fn_name}: initial_state must have shape {(B, D)}, got {tuple(initial_state.shape)}"
            )


def _validate_gated_ema_scan_bwd(
    dh: torch.Tensor,
    x: torch.Tensor,
    p: torch.Tensor,
    h: torch.Tensor,
    seg_starts: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    count: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.gated_ema_scan_bwd"
    _validate_gated_ema_scan(
        x,
        p,
        seg_starts,
        doc_id,
        count,
        initial_state,
        allow_meta=allow_meta,
        check_contiguous=check_contiguous,
        fn_name=fn,
    )
    _check_cuda_same_device((("x", x), ("dh", dh), ("h", h)), fn, allow_meta=allow_meta)
    if check_contiguous:
        if not dh.is_contiguous():
            raise ValueError(f"{fn}: dh must be contiguous")
        if not h.is_contiguous():
            raise ValueError(f"{fn}: h must be contiguous")

    B, T, D = x.shape
    if len(dh.shape) != 3 or dh.shape[0] != B or dh.shape[1] != T or dh.shape[2] != D:
        raise ValueError(f"{fn}: dh must have shape {(B, T, D)}, got {tuple(dh.shape)}")
    if len(h.shape) != 3 or h.shape[0] != B or h.shape[1] != T or h.shape[2] != D:
        raise ValueError(f"{fn}: h must have shape {(B, T, D)}, got {tuple(h.shape)}")
    if dh.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: dh must have dtype float32 or bfloat16, got {dh.dtype}")
    if h.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: h must have dtype float32 or bfloat16, got {h.dtype}")

    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, T, D)):
        is_scalar_p = (len(p.shape) == 2) or (int(p.shape[2]) == 1 and int(D) != 1)
        if is_scalar_p and int(B) * int(T) > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn}: dp_reduce launch gridDim.x={int(B) * int(T)} exceeds CUDA limit {_MAX_CUDA_GRID_X}"
            )


def _validate_ema_bwd_workspace(
    workspace: Any,
    x: torch.Tensor,
    *,
    allow_meta: bool,
    fn_name: str = "sleek.torch.gated_ema_scan_bwd",
) -> Any:
    if not isinstance(workspace, EMABwdWorkspace):
        raise TypeError(f"{fn_name}: workspace must be an EMABwdWorkspace, got {type(workspace).__name__}")

    buf = workspace.dp_scratch
    if buf is None or not hasattr(buf, "shape"):
        raise ValueError(f"{fn_name}: workspace.dp_scratch must be a valid tensor buffer")
    if torch.is_grad_enabled() and isinstance(buf, torch.Tensor) and buf.requires_grad:
        raise RuntimeError(_EMA_BWD_WS_AUTOGRAD_ERR)
    if getattr(buf, "_ro", False):
        raise RuntimeError(f"{fn_name}: workspace.dp_scratch is read-only and cannot be mutated")

    B, T, D = x.shape
    want_tiles = (D + 127) // 128
    want_shape = (B, T, want_tiles)

    if torch.compiler.is_compiling() or allow_meta:
        got_dt = _ws_buf_dtype_name(buf)
        if got_dt != "float32":
            raise TypeError(
                f"{fn_name}: workspace.dp_scratch must have dtype float32, got {getattr(buf, 'dtype', got_dt)}"
            )
        got_shape = buf.shape
        if len(got_shape) != 3 or any(g != w for g, w in zip(got_shape, want_shape, strict=True)):
            if torch.compiler.is_compiling():
                raise ValueError(
                    f"{fn_name}: workspace dimensions do not match inputs (workspace.dp_scratch shape mismatch)"
                )
            raise ValueError(
                f"{fn_name}: workspace dimensions do not match inputs: "
                f"workspace.dp_scratch shape {tuple(got_shape)} != expected {tuple(want_shape)}"
            )
        return None

    ref_dev = x.device
    if _is_sleek_tensor(buf):
        ws_dev = getattr(buf, "device", None)
        if not getattr(buf, "is_cuda", False):
            raise ValueError(
                f"{fn_name}: workspace.dp_scratch must live on a CUDA device, got device={ws_dev!r}"
            )
        ref_idx = ref_dev.index if ref_dev.index is not None else int(torch.cuda.current_device())
        ws_idx = getattr(ws_dev, "index", None)
        if ws_idx is None:
            from .. import cuda as _sleek_cuda

            ws_idx = int(_sleek_cuda.current_device())
        if int(ws_idx) != int(ref_idx):
            raise ValueError(
                f"{fn_name}: all tensor arguments must be on the same device, "
                f"got x.device={ref_dev!r} vs workspace.dp_scratch.device=cuda:{int(ws_idx)}"
            )
        ws_dt = _sleek_dtype_name(buf)
        if ws_dt != "float32":
            raise TypeError(f"{fn_name}: workspace.dp_scratch must have dtype float32, got {buf.dtype}")
        if not buf.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.dp_scratch must be contiguous")
        ws_buf = buf
    else:
        ws_buf = _as_torch_tensor(buf)
        if torch.is_grad_enabled() and ws_buf.requires_grad:
            raise RuntimeError(_EMA_BWD_WS_AUTOGRAD_ERR)
        _check_cuda_same_device((("x", x), ("workspace.dp_scratch", ws_buf)), fn_name, allow_meta=False)
        if ws_buf.dtype != torch.float32:
            raise TypeError(f"{fn_name}: workspace.dp_scratch must have dtype float32, got {ws_buf.dtype}")
        if not ws_buf.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.dp_scratch must be contiguous")

    want_ints = (int(B), int(T), int(want_tiles))
    if tuple(int(v) for v in ws_buf.shape) != want_ints:
        raise ValueError(
            f"{fn_name}: workspace.dp_scratch shape {tuple(ws_buf.shape)} != expected {want_ints}"
        )
    if (int(ws_buf.data_ptr()) % 4) != 0:
        raise ValueError(f"{fn_name}: workspace.dp_scratch pointer must be 4-byte aligned")
    return ws_buf


def _validate_gated_ema_step(
    state: torch.Tensor,
    x_t: torch.Tensor,
    p_t: torch.Tensor,
    reset_flag: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.gated_ema_step"
    if torch.is_grad_enabled() and _any_requires_grad(state, x_t, p_t, reset_flag):
        raise RuntimeError(_EMA_STEP_AUTOGRAD_ERR)
    tensors = (("state", state), ("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag))
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if getattr(state, "_ro", False):
        raise RuntimeError(f"{fn}: state is read-only and cannot be mutated")
    if not state.is_contiguous():
        raise ValueError(f"{fn}: state must be contiguous (mutated in-place)")
    if check_contiguous:
        for name, t in tensors[1:]:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if len(state.shape) != 2:
        raise ValueError(f"{fn}: state must be 2-D [B, D], got {tuple(state.shape)}")
    B, D = state.shape
    if B <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, D)):
            raise ValueError(f"{fn}: B and D must be >= 1")
        raise ValueError(f"{fn}: B and D must be >= 1, got B={B}, D={D}")
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, D)):
        n_d_tiles = (int(D) + 127) // 128
        if int(B) * n_d_tiles > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn}: step launch gridDim.x={int(B) * n_d_tiles} exceeds CUDA limit {_MAX_CUDA_GRID_X}"
            )

    if state.dtype != torch.float32:
        raise TypeError(f"{fn}: state must have dtype float32, got {state.dtype}")
    if x_t.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: x_t must have dtype float32 or bfloat16, got {x_t.dtype}")
    if p_t.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: p_t must have dtype float32 or bfloat16, got {p_t.dtype}")
    if len(x_t.shape) != 2 or x_t.shape[0] != B or x_t.shape[1] != D:
        raise ValueError(f"{fn}: x_t must have shape {(B, D)}, got {tuple(x_t.shape)}")

    if len(p_t.shape) == 1:
        if p_t.shape[0] != B:
            raise ValueError(
                f"{fn}: p_t must have shape ({B},), {(B, 1)}, or {(B, D)}, got {tuple(p_t.shape)}"
            )
    elif len(p_t.shape) == 2:
        if p_t.shape[0] != B or (p_t.shape[1] != D and p_t.shape[1] != 1):
            raise ValueError(
                f"{fn}: p_t must have shape ({B},), {(B, 1)}, or {(B, D)}, got {tuple(p_t.shape)}"
            )
    else:
        raise ValueError(
            f"{fn}: p_t must have shape ({B},), {(B, 1)}, or {(B, D)}, got {tuple(p_t.shape)}"
        )

    if reset_flag is not None:
        if reset_flag.dtype != torch.int32:
            raise TypeError(f"{fn}: reset_flag must have dtype int32, got {reset_flag.dtype}")
        if len(reset_flag.shape) != 1 or reset_flag.shape[0] != B:
            raise ValueError(f"{fn}: reset_flag must have shape ({B},), got {tuple(reset_flag.shape)}")

    if not allow_meta and check_contiguous:
        _check_no_byte_overlap(
            (("state", state),),
            (("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag)),
            fn,
        )


def _validate_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
    fn_name: str = "sleek.torch.causal_conv1d",
) -> None:
    tensors = (("x", x), ("weight", weight), ("bias", bias), ("doc_id", doc_id))
    _check_cuda_same_device(tensors, fn_name, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")

    if len(x.shape) != 3:
        raise ValueError(f"{fn_name}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn_name}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, T, D = x.shape
    Dw, K = weight.shape
    if B <= 0 or T <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, T, D)):
            raise ValueError(f"{fn_name}: B, T, D must all be >= 1")
        raise ValueError(f"{fn_name}: B, T, D must all be >= 1, got B={B}, T={T}, D={D}")
    if Dw != D:
        raise ValueError(f"{fn_name}: weight channels ({Dw}) must match x channels ({D})")
    if K != 2 and K != 3 and K != 4:
        raise ValueError(
            f"{fn_name}: kernel_size K must be in {_VALID_CONV1D_KERNEL_SIZES}, got {K}"
        )
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, T, D)):
        if int(B) * int(T) > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn_name}: B * T ({int(B) * int(T)}) exceeds CUDA launch limit {_MAX_CUDA_GRID_X}"
            )
        if int(D) > _MAX_CONV1D_CHANNELS:
            raise ValueError(
                f"{fn_name}: channels ({int(D)}) exceeds 2-D grid limit {_MAX_CONV1D_CHANNELS}"
            )

    if x.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: x must have dtype float32 or bfloat16, got {x.dtype}")
    if weight.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: weight must have dtype float32 or bfloat16, got {weight.dtype}")
    if bias is not None:
        if len(bias.shape) != 1 or bias.shape[0] != D:
            raise ValueError(f"{fn_name}: bias must have shape ({D},), got {tuple(bias.shape)}")
        if bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn_name}: bias must have dtype float32 or bfloat16, got {bias.dtype}")
    if doc_id is not None:
        if len(doc_id.shape) != 2 or doc_id.shape[0] != B or doc_id.shape[1] != T:
            raise ValueError(f"{fn_name}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        if doc_id.dtype != torch.int32:
            raise TypeError(f"{fn_name}: doc_id must have dtype int32, got {doc_id.dtype}")


def _validate_causal_conv1d_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.causal_conv1d_bwd"
    _validate_causal_conv1d(
        x,
        weight,
        bias,
        doc_id,
        allow_meta=allow_meta,
        check_contiguous=check_contiguous,
        fn_name=fn,
    )
    _check_cuda_same_device((("x", x), ("dy", dy)), fn, allow_meta=allow_meta)
    if check_contiguous and not dy.is_contiguous():
        raise ValueError(f"{fn}: dy must be contiguous")
    B, T, D = x.shape
    if len(dy.shape) != 3 or dy.shape[0] != B or dy.shape[1] != T or dy.shape[2] != D:
        raise ValueError(f"{fn}: dy must have shape {(B, T, D)}, got {tuple(dy.shape)}")
    if dy.dtype != x.dtype:
        raise TypeError(f"{fn}: dy must have dtype matching x ({x.dtype}), got {dy.dtype}")


def _validate_conv1d_bwd_workspace(
    bwd_workspace: Any,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    has_bias: bool,
    allow_meta: bool,
) -> list[tuple[str, Any]] | None:
    fn = "sleek.torch.causal_conv1d_bwd"
    if not isinstance(bwd_workspace, Conv1dBwdWorkspace):
        raise TypeError(
            f"{fn}: bwd_workspace must be a Conv1dBwdWorkspace, got {type(bwd_workspace).__name__}"
        )

    B, T, D = x.shape
    K = weight.shape[1]
    want_x_dt = "float32" if x.dtype == torch.float32 else "bfloat16"

    named_bufs = bwd_workspace._named_buffers()
    if torch.is_grad_enabled() and any(
        isinstance(buf, torch.Tensor) and buf.requires_grad for _, buf in named_bufs
    ):
        raise RuntimeError(_CONV1D_BWD_WS_AUTOGRAD_ERR)
    if any(getattr(buf, "_ro", False) for _, buf in named_bufs):
        raise RuntimeError(f"{fn}: bwd_workspace contains a read-only buffer and cannot be mutated")

    if torch.compiler.is_compiling() or allow_meta:
        if bwd_workspace.dx is None or bwd_workspace.dw is None:
            raise ValueError(f"{fn}: bwd_workspace.dx and bwd_workspace.dw must be non-None")
        if has_bias and bwd_workspace.dbias is None:
            raise ValueError(f"{fn}: bwd_workspace.dbias is required when bias is provided")
        required: list[tuple[str, Any, tuple[Any, ...], tuple[str, ...]]] = [
            ("bwd_workspace.dx", bwd_workspace.dx, (B, T, D), (want_x_dt,)),
            ("bwd_workspace.dw", bwd_workspace.dw, (D, K), ("float32", "bfloat16")),
        ]
        if has_bias:
            required.append(("bwd_workspace.dbias", bwd_workspace.dbias, (D,), ("float32", "bfloat16")))
        for name, buf, want_shape, want_dts in required:
            if buf is None or not hasattr(buf, "shape"):
                raise ValueError(f"{fn}: {name} must be a valid tensor buffer")
            if getattr(buf, "_ro", False):
                raise RuntimeError(f"{fn}: {name} is read-only and cannot be mutated")
            got_dt = _ws_buf_dtype_name(buf)
            if got_dt not in want_dts:
                raise TypeError(
                    f"{fn}: {name} must have dtype in {want_dts}, got {getattr(buf, 'dtype', got_dt)}"
                )
            got_shape = buf.shape
            if len(got_shape) != len(want_shape) or any(
                g != w for g, w in zip(got_shape, want_shape, strict=True)
            ):
                if torch.compiler.is_compiling():
                    raise ValueError(
                        f"{fn}: bwd_workspace dimensions do not match inputs ({name} shape mismatch)"
                    )
                raise ValueError(
                    f"{fn}: bwd_workspace dimensions do not match inputs: "
                    f"{name} shape {tuple(got_shape)} != expected {tuple(want_shape)}"
                )
        return None

    bwd_workspace.validate(
        int(B),
        int(T),
        int(D),
        int(K),
        x_dtype=want_x_dt,
        has_bias=has_bias,
    )
    active_bufs = bwd_workspace._active_written_buffers(has_bias=has_bias)
    ref_idx = x.device.index if x.device.index is not None else int(torch.cuda.current_device())
    for name, buf in active_bufs:
        if isinstance(buf, torch.Tensor):
            _check_cuda_same_device((("x", x), (name, buf)), fn, allow_meta=False)
        else:
            b_dev = getattr(buf, "device", None)
            b_idx = getattr(b_dev, "index", None)
            if b_idx is None:
                from .. import cuda as _sleek_cuda

                b_idx = int(_sleek_cuda.current_device())
            if int(b_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn}: all tensor arguments must be on the same device, "
                    f"got x.device={x.device!r} vs {name}.device=cuda:{int(b_idx)}"
                )
    return active_bufs


def _validate_causal_conv1d_step(
    x_t: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    bias: torch.Tensor | None,
    reset_flag: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.causal_conv1d_step"
    if torch.is_grad_enabled() and _any_requires_grad(x_t, weight, conv_state, bias, reset_flag):
        raise RuntimeError(_CONV1D_STEP_AUTOGRAD_ERR)
    tensors = (
        ("x_t", x_t),
        ("weight", weight),
        ("conv_state", conv_state),
        ("bias", bias),
        ("reset_flag", reset_flag),
    )
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if getattr(conv_state, "_ro", False):
        raise RuntimeError(f"{fn}: conv_state is read-only and cannot be mutated")
    if not conv_state.is_contiguous():
        raise ValueError(f"{fn}: conv_state must be contiguous (mutated in-place)")
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if len(x_t.shape) != 2:
        raise ValueError(f"{fn}: x_t must be 2-D [B, D], got {tuple(x_t.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, D = x_t.shape
    Dw, K = weight.shape
    if B <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, D)):
            raise ValueError(f"{fn}: B and D must be >= 1")
        raise ValueError(f"{fn}: B and D must be >= 1, got B={B}, D={D}")
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x_t channels ({D})")
    if K != 2 and K != 3 and K != 4:
        raise ValueError(
            f"{fn}: kernel_size K must be in {_VALID_CONV1D_KERNEL_SIZES}, got {K}"
        )
    if (
        len(conv_state.shape) != 3
        or conv_state.shape[0] != B
        or conv_state.shape[1] != K - 1
        or conv_state.shape[2] != D
    ):
        raise ValueError(
            f"{fn}: conv_state must have shape {(B, K - 1, D)}, got {tuple(conv_state.shape)}"
        )
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, D)):
        if int(B) > _MAX_CUDA_GRID_X:
            raise ValueError(f"{fn}: B ({int(B)}) exceeds CUDA launch limit {_MAX_CUDA_GRID_X}")
        if int(D) > _MAX_CONV1D_CHANNELS:
            raise ValueError(
                f"{fn}: channels ({int(D)}) exceeds 2-D grid limit {_MAX_CONV1D_CHANNELS}"
            )

    if x_t.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: x_t must have dtype float32 or bfloat16, got {x_t.dtype}")
    if weight.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: weight must have dtype float32 or bfloat16, got {weight.dtype}")
    if conv_state.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(
            f"{fn}: conv_state must have dtype float32 or bfloat16, got {conv_state.dtype}"
        )
    if bias is not None:
        if len(bias.shape) != 1 or bias.shape[0] != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        if bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: bias must have dtype float32 or bfloat16, got {bias.dtype}")
    if reset_flag is not None:
        if len(reset_flag.shape) != 1 or reset_flag.shape[0] != B:
            raise ValueError(f"{fn}: reset_flag must have shape ({B},), got {tuple(reset_flag.shape)}")
        if reset_flag.dtype != torch.int32:
            raise TypeError(f"{fn}: reset_flag must have dtype int32, got {reset_flag.dtype}")

    if not allow_meta and check_contiguous:
        _check_no_byte_overlap(
            (("conv_state", conv_state),),
            (("x_t", x_t), ("weight", weight), ("bias", bias), ("reset_flag", reset_flag)),
            fn,
        )


@_assume_const
def _ensure_primitive_custom_ops() -> None:
    global _PRIMITIVE_OPS_READY
    if _PRIMITIVE_OPS_READY:
        return
    with _CACHE_LOCK:
        if _PRIMITIVE_OPS_READY:
            return

        from ..algorithms._ema import (
            gated_ema_scan as _core_gated_ema_scan,
            gated_ema_scan_bwd as _core_gated_ema_scan_bwd,
            gated_ema_step as _core_gated_ema_step,
        )
        from ..blockwise_fp8 import (
            fp8_blockwise_gemm as _core_fp8_blockwise_gemm,
            fp8_blockwise_grouped_gemm as _core_fp8_blockwise_grouped_gemm,
            quantize_fp8_1x128 as _core_quantize_fp8_1x128,
            quantize_fp8_128x128 as _core_quantize_fp8_128x128,
        )
        from ..mla import mla_paged_decode as _core_mla_paged_decode
        from ..quant import (
            pack_w4_groupwise as _core_pack_w4_groupwise,
            w4a16_linear as _core_w4a16_linear,
        )
        from ..splitk import (
            splitk_bf16_gemm as _core_splitk_bf16_gemm,
            splitk_fp8_blockwise_gemm as _core_splitk_fp8_blockwise_gemm,
        )
        from ..ssm import (
            mamba2_ssd_chunk_scan as _core_mamba2_ssd_chunk_scan,
            mamba2_ssd_chunk_scan_bwd as _core_mamba2_ssd_chunk_scan_bwd,
            mamba2_ssd_step as _core_mamba2_ssd_step,
        )
        from ..ssm._conv1d import (
            causal_conv1d as _core_causal_conv1d,
            causal_conv1d_bwd as _core_causal_conv1d_bwd,
            causal_conv1d_step as _core_causal_conv1d_step,
        )
        from ..tma_reduce import tma_reduce_add_rows as _core_tma_reduce_add_rows

        # ---- 1. Absorbed Paged MLA Decode ----
        @torch.library.custom_op("sleek::mla_paged_decode", mutates_args=())
        def _mla_paged_decode_op(
            q_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_latent_cache: torch.Tensor,
            k_pe_cache: torch.Tensor,
            page_table: torch.Tensor,
            kv_lens: torch.Tensor,
            scale: float,
            has_scale: bool,
            softcap: float,
            target: str,
        ) -> torch.Tensor:
            sc = _validate_mla_paged_decode(
                q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=False
            )
            out = torch.empty(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device)
            _core_mla_paged_decode(
                q_nope,
                q_pe,
                kv_latent_cache,
                k_pe_cache,
                page_table=page_table,
                kv_lens=kv_lens,
                scale=(float(scale) if has_scale else None),
                softcap=sc,
                return_lse=False,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(q_nope),
            )
            return out

        @_mla_paged_decode_op.register_fake
        def _mla_paged_decode_fake(
            q_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_latent_cache: torch.Tensor,
            k_pe_cache: torch.Tensor,
            page_table: torch.Tensor,
            kv_lens: torch.Tensor,
            scale: float,
            has_scale: bool,
            softcap: float,
            target: str,
        ) -> torch.Tensor:
            _validate_mla_paged_decode(
                q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=True
            )
            return q_nope.new_empty(q_nope.shape)

        _register_forward_only_autograd(
            _mla_paged_decode_op,
            "sleek.torch.mla_paged_decode supports forward/inference only and does not support autograd backward",
        )

        @torch.library.custom_op("sleek::mla_paged_decode_lse", mutates_args=())
        def _mla_paged_decode_lse_op(
            q_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_latent_cache: torch.Tensor,
            k_pe_cache: torch.Tensor,
            page_table: torch.Tensor,
            kv_lens: torch.Tensor,
            scale: float,
            has_scale: bool,
            softcap: float,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            sc = _validate_mla_paged_decode(
                q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=False
            )
            out = torch.empty(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device)
            lse = torch.empty((int(q_nope.shape[0]), int(q_nope.shape[1])), dtype=torch.float32, device=q_nope.device)
            _core_mla_paged_decode(
                q_nope,
                q_pe,
                kv_latent_cache,
                k_pe_cache,
                page_table=page_table,
                kv_lens=kv_lens,
                scale=(float(scale) if has_scale else None),
                softcap=sc,
                return_lse=True,
                out=out,
                lse=lse,
                target=target or None,
                stream=_resolve_torch_stream(q_nope),
            )
            return out, lse

        @_mla_paged_decode_lse_op.register_fake
        def _mla_paged_decode_lse_fake(
            q_nope: torch.Tensor,
            q_pe: torch.Tensor,
            kv_latent_cache: torch.Tensor,
            k_pe_cache: torch.Tensor,
            page_table: torch.Tensor,
            kv_lens: torch.Tensor,
            scale: float,
            has_scale: bool,
            softcap: float,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_mla_paged_decode(
                q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=True
            )
            return (
                q_nope.new_empty(q_nope.shape),
                q_nope.new_empty((q_nope.shape[0], q_nope.shape[1]), dtype=torch.float32),
            )

        _register_forward_only_autograd(
            _mla_paged_decode_lse_op,
            "sleek.torch.mla_paged_decode supports forward/inference only and does not support autograd backward",
        )

        # ---- 2. FP8 1x128 Activation Quantizer ----
        @torch.library.custom_op("sleek::quantize_fp8_1x128", mutates_args=())
        def _quantize_fp8_1x128_op(
            x: torch.Tensor,
            eps: float,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            eff_eps = _validate_quantize_fp8_1x128(x, eps, allow_meta=False)
            m, k = int(x.shape[0]), int(x.shape[1])
            k_blocks = _ceil_div_128(k)
            k_pad = k_blocks * 128
            x_in = _pad_2d_to_128(x, m, k_pad) if (k % 128) != 0 else x
            out_fp8_pad = torch.empty((m, k_pad), dtype=torch.float8_e4m3fn, device=x.device)
            out_scale = torch.empty((m, k_blocks), dtype=torch.float32, device=x.device)
            _core_quantize_fp8_1x128(
                x_in,
                out_fp8=out_fp8_pad,
                out_scale=out_scale,
                eps=eff_eps,
                target=target or None,
                stream=_resolve_torch_stream(x),
            )
            out_fp8 = out_fp8_pad if k_pad == k else out_fp8_pad[:, :k].contiguous()
            return out_fp8, out_scale

        @_quantize_fp8_1x128_op.register_fake
        def _quantize_fp8_1x128_fake(
            x: torch.Tensor,
            eps: float,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_quantize_fp8_1x128(x, eps, allow_meta=True)
            return (
                x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
                x.new_empty((x.shape[0], (x.shape[1] + 127) // 128), dtype=torch.float32),
            )

        _register_forward_only_autograd(
            _quantize_fp8_1x128_op,
            "sleek.torch.quantize_fp8_1x128 supports forward/inference only and does not support autograd backward",
        )

        # ---- 3. FP8 128x128 Weight Quantizer (2-D & 3-D) ----
        @torch.library.custom_op("sleek::quantize_fp8_128x128", mutates_args=())
        def _quantize_fp8_128x128_op(
            w: torch.Tensor,
            eps: float,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            eff_eps = _validate_quantize_fp8_128x128(w, eps, allow_meta=False)
            n, k = int(w.shape[-2]), int(w.shape[-1])
            n_blocks, k_blocks = _ceil_div_128(n), _ceil_div_128(k)
            n_pad, k_pad = n_blocks * 128, k_blocks * 128
            padded = (n_pad != n) or (k_pad != k)
            if padded:
                w_in = _pad_2d_to_128(w, n_pad, k_pad) if len(w.shape) == 2 else _pad_3d_to_128(w, n_pad, k_pad)
            else:
                w_in = w
            pad_shape = (*w.shape[:-2], n_pad, k_pad)
            scale_shape = (*w.shape[:-2], n_blocks, k_blocks)
            out_fp8_pad = torch.empty(pad_shape, dtype=torch.float8_e4m3fn, device=w.device)
            out_scale = torch.empty(scale_shape, dtype=torch.float32, device=w.device)
            _core_quantize_fp8_128x128(
                w_in,
                out_fp8=out_fp8_pad,
                out_scale=out_scale,
                eps=eff_eps,
                target=target or None,
                stream=_resolve_torch_stream(w),
            )
            if not padded:
                return out_fp8_pad, out_scale
            out_fp8 = out_fp8_pad[:n, :k].contiguous() if len(w.shape) == 2 else out_fp8_pad[:, :n, :k].contiguous()
            return out_fp8, out_scale

        @_quantize_fp8_128x128_op.register_fake
        def _quantize_fp8_128x128_fake(
            w: torch.Tensor,
            eps: float,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_quantize_fp8_128x128(w, eps, allow_meta=True)
            return (
                w.new_empty(w.shape, dtype=torch.float8_e4m3fn),
                w.new_empty(
                    (*w.shape[:-2], (w.shape[-2] + 127) // 128, (w.shape[-1] + 127) // 128),
                    dtype=torch.float32,
                ),
            )

        _register_forward_only_autograd(
            _quantize_fp8_128x128_op,
            "sleek.torch.quantize_fp8_128x128 supports forward/inference only and does not support autograd backward",
        )

        # ---- 4. FP8 Blockwise Dense GEMM (+ Differentiable Autograd Backward) ----
        @torch.library.custom_op("sleek::fp8_blockwise_gemm", mutates_args=())
        def _fp8_blockwise_gemm_op(
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8: torch.Tensor,
            scale_b: torch.Tensor,
            out_dtype: str,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> torch.Tensor:
            eff_ab, eff_acc = _validate_fp8_blockwise_gemm(
                a_fp8, scale_a, b_fp8, scale_b, out_dtype, backend, ab_stages, acc_stages, allow_meta=False
            )
            m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
            n = int(b_fp8.shape[0])
            k_pad = _ceil_div_128(k) * 128
            n_pad = _ceil_div_128(n) * 128
            a_in = _pad_2d_to_128(a_fp8, m, k_pad) if k_pad != k else a_fp8
            b_in = _pad_2d_to_128(b_fp8, n_pad, k_pad) if (n_pad != n or k_pad != k) else b_fp8
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            out_pad = torch.empty((m, n_pad), dtype=eff_dt, device=scale_a.device)
            bi_extra = batch_invariant_extra_kwargs(_core_fp8_blockwise_gemm, is_batch_invariant_enabled())
            _core_fp8_blockwise_gemm(
                a_in,
                scale_a,
                b_in,
                scale_b,
                out=out_pad,
                out_dtype=out_dtype,
                backend=backend,
                ab_stages=eff_ab,
                acc_stages=eff_acc,
                target=target or None,
                stream=_resolve_torch_stream(a_fp8),
                **bi_extra,
            )
            return out_pad if n_pad == n else out_pad[:, :n].contiguous()

        @_fp8_blockwise_gemm_op.register_fake
        def _fp8_blockwise_gemm_fake(
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8: torch.Tensor,
            scale_b: torch.Tensor,
            out_dtype: str,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> torch.Tensor:
            _validate_fp8_blockwise_gemm(
                a_fp8, scale_a, b_fp8, scale_b, out_dtype, backend, ab_stages, acc_stages, allow_meta=True
            )
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            return scale_a.new_empty((a_fp8.shape[0], b_fp8.shape[0]), dtype=eff_dt)

        @torch.library.custom_op("sleek::fp8_blockwise_gemm_bwd", mutates_args=())
        def _fp8_blockwise_gemm_bwd_op(
            grad_out: torch.Tensor,
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8: torch.Tensor,
            scale_b: torch.Tensor,
            need_a: bool,
            need_sa: bool,
            need_b: bool,
            need_sb: bool,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            eff_ab, eff_acc = _validate_fp8_blockwise_gemm(
                a_fp8, scale_a, b_fp8, scale_b, "float32", backend, ab_stages, acc_stages, allow_meta=False
            )
            _check_cuda_same_device(
                (("grad_out", grad_out), ("a_fp8", a_fp8)),
                "sleek.torch.fp8_blockwise_gemm_bwd",
                allow_meta=False,
            )
            if len(grad_out.shape) != 2 or grad_out.shape[0] != a_fp8.shape[0] or grad_out.shape[1] != b_fp8.shape[0]:
                raise ValueError(
                    f"sleek.torch.fp8_blockwise_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                    f"expected {(int(a_fp8.shape[0]), int(b_fp8.shape[0]))}"
                )
            stream = _resolve_torch_stream(a_fp8)
            tgt = target or None
            bi_extra = batch_invariant_extra_kwargs(_core_fp8_blockwise_gemm, is_batch_invariant_enabled())

            def _q1x128(x_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                q = torch.empty(x_pad.shape, dtype=torch.float8_e4m3fn, device=x_pad.device)
                s = torch.empty((int(x_pad.shape[0]), int(x_pad.shape[1]) // 128), dtype=torch.float32, device=x_pad.device)
                _core_quantize_fp8_1x128(x_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
                return q, s

            def _q128x128(w_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                q = torch.empty(w_pad.shape, dtype=torch.float8_e4m3fn, device=w_pad.device)
                s = torch.empty(
                    (int(w_pad.shape[0]) // 128, int(w_pad.shape[1]) // 128),
                    dtype=torch.float32,
                    device=w_pad.device,
                )
                _core_quantize_fp8_128x128(w_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
                return q, s

            def _gemm(aq: torch.Tensor, sa: torch.Tensor, bq: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
                out = torch.empty((int(aq.shape[0]), int(bq.shape[0])), dtype=torch.float32, device=sa.device)
                _core_fp8_blockwise_gemm(
                    aq,
                    sa,
                    bq,
                    sb,
                    out=out,
                    out_dtype="float32",
                    backend=backend,
                    ab_stages=eff_ab,
                    acc_stages=eff_acc,
                    target=tgt,
                    stream=stream,
                    **bi_extra,
                )
                return out

            return _fp8_blockwise_gemm_bwd_impl(
                grad_out,
                a_fp8,
                scale_a,
                b_fp8,
                scale_b,
                need_a=bool(need_a),
                need_sa=bool(need_sa),
                need_b=bool(need_b),
                need_sb=bool(need_sb),
                quant_1x128_fn=_q1x128,
                quant_128x128_fn=_q128x128,
                gemm_fn=_gemm,
            )

        @_fp8_blockwise_gemm_bwd_op.register_fake
        def _fp8_blockwise_gemm_bwd_fake(
            grad_out: torch.Tensor,
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8: torch.Tensor,
            scale_b: torch.Tensor,
            need_a: bool,
            need_sa: bool,
            need_b: bool,
            need_sb: bool,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate_fp8_blockwise_gemm(
                a_fp8, scale_a, b_fp8, scale_b, "float32", backend, ab_stages, acc_stages, allow_meta=True
            )
            _check_cuda_same_device(
                (("grad_out", grad_out), ("a_fp8", a_fp8)),
                "sleek.torch.fp8_blockwise_gemm_bwd",
                allow_meta=True,
            )
            if len(grad_out.shape) != 2 or grad_out.shape[0] != a_fp8.shape[0] or grad_out.shape[1] != b_fp8.shape[0]:
                raise ValueError(
                    f"sleek.torch.fp8_blockwise_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                    f"expected {(a_fp8.shape[0], b_fp8.shape[0])}"
                )
            return (
                a_fp8.new_empty(a_fp8.shape) if need_a else a_fp8.new_empty((0,)),
                scale_a.new_empty(scale_a.shape) if need_sa else scale_a.new_empty((0,)),
                b_fp8.new_empty(b_fp8.shape) if need_b else b_fp8.new_empty((0,)),
                scale_b.new_empty(scale_b.shape) if need_sb else scale_b.new_empty((0,)),
            )

        _register_forward_only_autograd(
            _fp8_blockwise_gemm_bwd_op,
            "sleek.torch.fp8_blockwise_gemm_bwd does not support higher-order (double) backward",
        )

        def _fp8_blockwise_gemm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            del output
            a_fp8, scale_a, b_fp8, scale_b, _out_dtype, backend, ab_stages, acc_stages, target = inputs
            ctx.save_for_backward(a_fp8, scale_a, b_fp8, scale_b)
            ctx.backend = str(backend)
            ctx.ab_stages = int(ab_stages)
            ctx.acc_stages = int(acc_stages)
            ctx.target = str(target)

        def _fp8_blockwise_gemm_backward(ctx: Any, grad_out: torch.Tensor | None):
            a_fp8, scale_a, b_fp8, scale_b = ctx.saved_tensors
            needs = ctx.needs_input_grad
            need_a, need_sa, need_b, need_sb = bool(needs[0]), bool(needs[1]), bool(needs[2]), bool(needs[3])
            if grad_out is None or not (need_a or need_sa or need_b or need_sb):
                return (None,) * 9
            da, dsa, db, dsb = torch.ops.sleek.fp8_blockwise_gemm_bwd(
                grad_out.contiguous(),
                a_fp8,
                scale_a,
                b_fp8,
                scale_b,
                need_a,
                need_sa,
                need_b,
                need_sb,
                ctx.backend,
                ctx.ab_stages,
                ctx.acc_stages,
                ctx.target,
            )
            return (
                da if need_a else None,
                dsa if need_sa else None,
                db if need_b else None,
                dsb if need_sb else None,
                *(None,) * 5,
            )

        _fp8_blockwise_gemm_op.register_autograd(
            _fp8_blockwise_gemm_backward,
            setup_context=_fp8_blockwise_gemm_setup_context,
        )

        # ---- 5. FP8 Blockwise Ragged MoE Grouped GEMM (+ Differentiable Autograd Backward) ----
        @torch.library.custom_op("sleek::fp8_blockwise_grouped_gemm", mutates_args=())
        def _fp8_blockwise_grouped_gemm_op(
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8_experts: torch.Tensor,
            scale_b_experts: torch.Tensor,
            expert_offsets: torch.Tensor,
            out_dtype: str,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> torch.Tensor:
            eff_ab, eff_acc = _validate_fp8_blockwise_grouped_gemm(
                a_fp8,
                scale_a,
                b_fp8_experts,
                scale_b_experts,
                expert_offsets,
                out_dtype,
                backend,
                ab_stages,
                acc_stages,
                allow_meta=False,
            )
            m, k = int(a_fp8.shape[0]), int(a_fp8.shape[1])
            n = int(b_fp8_experts.shape[1])
            k_pad = _ceil_div_128(k) * 128
            n_pad = _ceil_div_128(n) * 128
            a_in = _pad_2d_to_128(a_fp8, m, k_pad) if k_pad != k else a_fp8
            b_in = _pad_3d_to_128(b_fp8_experts, n_pad, k_pad) if (n_pad != n or k_pad != k) else b_fp8_experts
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            out_pad = torch.empty((m, n_pad), dtype=eff_dt, device=scale_a.device)
            bi_extra = batch_invariant_extra_kwargs(_core_fp8_blockwise_grouped_gemm, is_batch_invariant_enabled())
            _core_fp8_blockwise_grouped_gemm(
                a_in,
                scale_a,
                b_in,
                scale_b_experts,
                expert_offsets,
                out=out_pad,
                out_dtype=out_dtype,
                backend=backend,
                ab_stages=eff_ab,
                acc_stages=eff_acc,
                target=target or None,
                stream=_resolve_torch_stream(a_fp8),
                **bi_extra,
            )
            return out_pad if n_pad == n else out_pad[:, :n].contiguous()

        @_fp8_blockwise_grouped_gemm_op.register_fake
        def _fp8_blockwise_grouped_gemm_fake(
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8_experts: torch.Tensor,
            scale_b_experts: torch.Tensor,
            expert_offsets: torch.Tensor,
            out_dtype: str,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> torch.Tensor:
            _validate_fp8_blockwise_grouped_gemm(
                a_fp8,
                scale_a,
                b_fp8_experts,
                scale_b_experts,
                expert_offsets,
                out_dtype,
                backend,
                ab_stages,
                acc_stages,
                allow_meta=True,
            )
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            return scale_a.new_empty((a_fp8.shape[0], b_fp8_experts.shape[1]), dtype=eff_dt)

        @torch.library.custom_op("sleek::fp8_blockwise_grouped_gemm_bwd", mutates_args=())
        def _fp8_blockwise_grouped_gemm_bwd_op(
            grad_out: torch.Tensor,
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8_experts: torch.Tensor,
            scale_b_experts: torch.Tensor,
            expert_offsets: torch.Tensor,
            need_a: bool,
            need_sa: bool,
            need_b: bool,
            need_sb: bool,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            eff_ab, eff_acc = _validate_fp8_blockwise_grouped_gemm(
                a_fp8,
                scale_a,
                b_fp8_experts,
                scale_b_experts,
                expert_offsets,
                "float32",
                backend,
                ab_stages,
                acc_stages,
                allow_meta=False,
            )
            _check_cuda_same_device(
                (("grad_out", grad_out), ("a_fp8", a_fp8)),
                "sleek.torch.fp8_blockwise_grouped_gemm_bwd",
                allow_meta=False,
            )
            if (
                len(grad_out.shape) != 2
                or grad_out.shape[0] != a_fp8.shape[0]
                or grad_out.shape[1] != b_fp8_experts.shape[1]
            ):
                raise ValueError(
                    f"sleek.torch.fp8_blockwise_grouped_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                    f"expected {(int(a_fp8.shape[0]), int(b_fp8_experts.shape[1]))}"
                )
            stream = _resolve_torch_stream(a_fp8)
            tgt = target or None
            bi_enabled = is_batch_invariant_enabled()
            bi_gemm = batch_invariant_extra_kwargs(_core_fp8_blockwise_gemm, bi_enabled)
            bi_grp = batch_invariant_extra_kwargs(_core_fp8_blockwise_grouped_gemm, bi_enabled)

            def _q1x128(x_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                q = torch.empty(x_pad.shape, dtype=torch.float8_e4m3fn, device=x_pad.device)
                s = torch.empty((int(x_pad.shape[0]), int(x_pad.shape[1]) // 128), dtype=torch.float32, device=x_pad.device)
                _core_quantize_fp8_1x128(x_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
                return q, s

            def _q128x128(w_pad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                q = torch.empty(w_pad.shape, dtype=torch.float8_e4m3fn, device=w_pad.device)
                s = torch.empty(
                    (int(w_pad.shape[0]) // 128, int(w_pad.shape[1]) // 128),
                    dtype=torch.float32,
                    device=w_pad.device,
                )
                _core_quantize_fp8_128x128(w_pad, out_fp8=q, out_scale=s, eps=1e-12, target=tgt, stream=stream)
                return q, s

            def _gemm(aq: torch.Tensor, sa: torch.Tensor, bq: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
                out = torch.empty((int(aq.shape[0]), int(bq.shape[0])), dtype=torch.float32, device=sa.device)
                _core_fp8_blockwise_gemm(
                    aq,
                    sa,
                    bq,
                    sb,
                    out=out,
                    out_dtype="float32",
                    backend=backend,
                    ab_stages=eff_ab,
                    acc_stages=eff_acc,
                    target=tgt,
                    stream=stream,
                    **bi_gemm,
                )
                return out

            def _grp_gemm(
                aq: torch.Tensor,
                sa: torch.Tensor,
                bq: torch.Tensor,
                sb: torch.Tensor,
                offs: torch.Tensor,
            ) -> torch.Tensor:
                out = torch.empty((int(aq.shape[0]), int(bq.shape[1])), dtype=torch.float32, device=sa.device)
                _core_fp8_blockwise_grouped_gemm(
                    aq,
                    sa,
                    bq,
                    sb,
                    offs,
                    out=out,
                    out_dtype="float32",
                    backend=backend,
                    ab_stages=eff_ab,
                    acc_stages=eff_acc,
                    target=tgt,
                    stream=stream,
                    **bi_grp,
                )
                return out

            return _fp8_blockwise_grouped_gemm_bwd_impl(
                grad_out,
                a_fp8,
                scale_a,
                b_fp8_experts,
                scale_b_experts,
                expert_offsets,
                need_a=bool(need_a),
                need_sa=bool(need_sa),
                need_b=bool(need_b),
                need_sb=bool(need_sb),
                quant_1x128_fn=_q1x128,
                quant_128x128_fn=_q128x128,
                gemm_fn=_gemm,
                grouped_gemm_fn=_grp_gemm,
            )

        @_fp8_blockwise_grouped_gemm_bwd_op.register_fake
        def _fp8_blockwise_grouped_gemm_bwd_fake(
            grad_out: torch.Tensor,
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8_experts: torch.Tensor,
            scale_b_experts: torch.Tensor,
            expert_offsets: torch.Tensor,
            need_a: bool,
            need_sa: bool,
            need_b: bool,
            need_sb: bool,
            backend: str,
            ab_stages: int,
            acc_stages: int,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate_fp8_blockwise_grouped_gemm(
                a_fp8,
                scale_a,
                b_fp8_experts,
                scale_b_experts,
                expert_offsets,
                "float32",
                backend,
                ab_stages,
                acc_stages,
                allow_meta=True,
            )
            _check_cuda_same_device(
                (("grad_out", grad_out), ("a_fp8", a_fp8)),
                "sleek.torch.fp8_blockwise_grouped_gemm_bwd",
                allow_meta=True,
            )
            if (
                len(grad_out.shape) != 2
                or grad_out.shape[0] != a_fp8.shape[0]
                or grad_out.shape[1] != b_fp8_experts.shape[1]
            ):
                raise ValueError(
                    f"sleek.torch.fp8_blockwise_grouped_gemm_bwd: grad_out shape {tuple(grad_out.shape)} != "
                    f"expected {(a_fp8.shape[0], b_fp8_experts.shape[1])}"
                )
            return (
                a_fp8.new_empty(a_fp8.shape) if need_a else a_fp8.new_empty((0,)),
                scale_a.new_empty(scale_a.shape) if need_sa else scale_a.new_empty((0,)),
                b_fp8_experts.new_empty(b_fp8_experts.shape) if need_b else b_fp8_experts.new_empty((0,)),
                scale_b_experts.new_empty(scale_b_experts.shape) if need_sb else scale_b_experts.new_empty((0,)),
            )

        _register_forward_only_autograd(
            _fp8_blockwise_grouped_gemm_bwd_op,
            "sleek.torch.fp8_blockwise_grouped_gemm_bwd does not support higher-order (double) backward",
        )

        def _fp8_blockwise_grouped_gemm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            del output
            (
                a_fp8,
                scale_a,
                b_fp8_experts,
                scale_b_experts,
                expert_offsets,
                _out_dtype,
                backend,
                ab_stages,
                acc_stages,
                target,
            ) = inputs
            ctx.save_for_backward(a_fp8, scale_a, b_fp8_experts, scale_b_experts, expert_offsets)
            ctx.backend = str(backend)
            ctx.ab_stages = int(ab_stages)
            ctx.acc_stages = int(acc_stages)
            ctx.target = str(target)

        def _fp8_blockwise_grouped_gemm_backward(ctx: Any, grad_out: torch.Tensor | None):
            a_fp8, scale_a, b_fp8_experts, scale_b_experts, expert_offsets = ctx.saved_tensors
            needs = ctx.needs_input_grad
            need_a, need_sa, need_b, need_sb = bool(needs[0]), bool(needs[1]), bool(needs[2]), bool(needs[3])
            if grad_out is None or not (need_a or need_sa or need_b or need_sb):
                return (None,) * 10
            da, dsa, db, dsb = torch.ops.sleek.fp8_blockwise_grouped_gemm_bwd(
                grad_out.contiguous(),
                a_fp8,
                scale_a,
                b_fp8_experts,
                scale_b_experts,
                expert_offsets,
                need_a,
                need_sa,
                need_b,
                need_sb,
                ctx.backend,
                ctx.ab_stages,
                ctx.acc_stages,
                ctx.target,
            )
            return (
                da if need_a else None,
                dsa if need_sa else None,
                db if need_b else None,
                dsb if need_sb else None,
                *(None,) * 6,
            )

        _fp8_blockwise_grouped_gemm_op.register_autograd(
            _fp8_blockwise_grouped_gemm_backward,
            setup_context=_fp8_blockwise_grouped_gemm_setup_context,
        )

        # ---- 6. W4A16 Groupwise Weight Packing & Decode Linear ----
        @torch.library.custom_op("sleek::pack_w4_groupwise", mutates_args=())
        def _pack_w4_groupwise_op(
            w: torch.Tensor,
            fmt: str,
            group_size: int,
            scale_dtype: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            eff_fmt, gs = _validate_pack_w4_groupwise(w, fmt, group_size, scale_dtype, allow_meta=False)
            w_np = w.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()
            packed_u8, scales_arr = _core_pack_w4_groupwise(
                w_np,
                group_size=gs,
                fmt=eff_fmt,
                scale_dtype=scale_dtype,
            )
            q_packed = torch.from_numpy(np.ascontiguousarray(packed_u8)).to(device=w.device)
            if scale_dtype == "bfloat16":
                scales = (
                    torch.from_numpy(np.ascontiguousarray(scales_arr).view(np.int16))
                    .view(torch.bfloat16)
                    .to(device=w.device)
                )
            else:
                scales = torch.from_numpy(np.ascontiguousarray(scales_arr, dtype=np.float32)).to(device=w.device)
            return q_packed, scales

        @_pack_w4_groupwise_op.register_fake
        def _pack_w4_groupwise_fake(
            w: torch.Tensor,
            fmt: str,
            group_size: int,
            scale_dtype: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_pack_w4_groupwise(w, fmt, group_size, scale_dtype, allow_meta=True)
            sd = torch.bfloat16 if scale_dtype == "bfloat16" else torch.float32
            return (
                w.new_empty((w.shape[0], w.shape[1] // 2), dtype=torch.uint8),
                w.new_empty((w.shape[0], w.shape[1] // group_size), dtype=sd),
            )

        _register_forward_only_autograd(
            _pack_w4_groupwise_op,
            "sleek.torch.pack_w4_groupwise supports forward/inference only and does not support autograd backward",
        )

        @torch.library.custom_op("sleek::w4a16_linear", mutates_args=())
        def _w4a16_linear_op(
            x: torch.Tensor,
            q_packed: torch.Tensor,
            scales: torch.Tensor,
            fmt: str,
            group_size: int,
            target: str,
        ) -> torch.Tensor:
            eff_fmt, gs = _validate_w4a16_linear(
                x, q_packed, scales, fmt, group_size, allow_meta=False, allow_nd=False
            )
            out_shape = (*x.shape[:-1], int(q_packed.shape[0]))
            out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
            _core_w4a16_linear(
                x,
                q_packed,
                scales,
                group_size=gs,
                fmt=eff_fmt,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(x),
            )
            return out

        @_w4a16_linear_op.register_fake
        def _w4a16_linear_fake(
            x: torch.Tensor,
            q_packed: torch.Tensor,
            scales: torch.Tensor,
            fmt: str,
            group_size: int,
            target: str,
        ) -> torch.Tensor:
            _validate_w4a16_linear(x, q_packed, scales, fmt, group_size, allow_meta=True, allow_nd=False)
            return x.new_empty((*x.shape[:-1], q_packed.shape[0]))

        _register_forward_only_autograd(
            _w4a16_linear_op,
            "sleek.torch.w4a16_linear supports forward/inference only and does not support autograd backward",
        )

        # ---- 7. Hardware TMA Bulk-Atomic Row Reduce-Add (in-place on dst) ----
        @torch.library.custom_op("sleek::tma_reduce_add_rows", mutates_args=("dst",))
        def _tma_reduce_add_rows_op(
            src_tiles: torch.Tensor,
            dst: torch.Tensor,
            tile_indices: torch.Tensor | None,
            use_2d_tmap: bool,
            g_chunk: int,
            noftz: bool,
            target: str,
        ) -> None:
            eff_chunk = _validate_tma_reduce_add_rows(
                src_tiles, dst, tile_indices, use_2d_tmap, g_chunk, allow_meta=False
            )
            _core_tma_reduce_add_rows(
                src_tiles,
                dst,
                tile_indices=tile_indices,
                use_2d_tmap=bool(use_2d_tmap),
                g_chunk=eff_chunk,
                noftz=bool(noftz),
                target=target or None,
                stream=_resolve_torch_stream(dst),
            )

        @_tma_reduce_add_rows_op.register_fake
        def _tma_reduce_add_rows_fake(
            src_tiles: torch.Tensor,
            dst: torch.Tensor,
            tile_indices: torch.Tensor | None,
            use_2d_tmap: bool,
            g_chunk: int,
            noftz: bool,
            target: str,
        ) -> None:
            _validate_tma_reduce_add_rows(
                src_tiles, dst, tile_indices, use_2d_tmap, g_chunk, allow_meta=True
            )
            return None

        # Non-functional (mutates_args) custom_ops cannot use register_autograd in PyTorch;
        # register an explicit Autograd dispatch kernel that fails loudly before any mutation.
        @torch.library.impl("sleek::tma_reduce_add_rows", "Autograd")
        def _tma_reduce_add_rows_autograd(
            src_tiles: torch.Tensor,
            dst: torch.Tensor,
            tile_indices: torch.Tensor | None,
            use_2d_tmap: bool,
            g_chunk: int,
            noftz: bool,
            target: str,
        ) -> None:
            if torch.is_grad_enabled() and (src_tiles.requires_grad or dst.requires_grad):
                raise RuntimeError(_TMA_REDUCE_AUTOGRAD_ERR)
            with torch._C._AutoDispatchBelowAutograd():
                torch.ops.sleek.tma_reduce_add_rows(
                    src_tiles,
                    dst,
                    tile_indices,
                    use_2d_tmap,
                    g_chunk,
                    noftz,
                    target,
                )

        # ---- 8. Mamba-2 SSD Chunk-Scan (Prefill) & Recurrent Decode Step ----
        @torch.library.custom_op("sleek::mamba2_ssd_chunk_scan", mutates_args=())
        def _mamba2_ssd_chunk_scan_op(
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            chunk_size: int,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            initial_states: torch.Tensor | None,
            target: str,
        ) -> torch.Tensor:
            lo, hi = _validate_mamba2_ssd_chunk_scan(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                initial_states,
                allow_meta=False,
                check_contiguous=True,
            )
            out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
            bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan, is_batch_invariant_enabled())
            _core_mamba2_ssd_chunk_scan(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size=int(chunk_size),
                D=D,
                z=z,
                dt_bias=dt_bias,
                dt_softplus=bool(dt_softplus),
                dt_limit=(lo, hi),
                initial_states=initial_states,
                return_final_states=False,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(x),
                **bi_extra,
            )
            return out

        @_mamba2_ssd_chunk_scan_op.register_fake
        def _mamba2_ssd_chunk_scan_fake(
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            chunk_size: int,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            initial_states: torch.Tensor | None,
            target: str,
        ) -> torch.Tensor:
            _validate_mamba2_ssd_chunk_scan(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                initial_states,
                allow_meta=True,
                check_contiguous=True,
            )
            return x.new_empty(x.shape, dtype=torch.bfloat16)

        @torch.library.custom_op("sleek::mamba2_ssd_chunk_scan_bwd", mutates_args=())
        def _mamba2_ssd_chunk_scan_bwd_op(
            dout: torch.Tensor,
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            chunk_size: int,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            initial_states: torch.Tensor | None,
            dfinal_states: torch.Tensor | None,
            target: str = "",
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor,
        ]:
            lo, hi = _validate_mamba2_ssd_chunk_scan_bwd(
                dout,
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                initial_states,
                dfinal_states,
                allow_meta=False,
                check_contiguous=True,
            )
            bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan_bwd, is_batch_invariant_enabled())
            res = _core_mamba2_ssd_chunk_scan_bwd(
                dout,
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size=int(chunk_size),
                D=D,
                z=z,
                dt_bias=dt_bias,
                dt_softplus=bool(dt_softplus),
                dt_limit=(lo, hi),
                initial_states=initial_states,
                dfinal_states=dfinal_states,
                target=target or None,
                stream=_resolve_torch_stream(x),
                **bi_extra,
            )
            dD_out = (
                res["dD"]
                if res["dD"] is not None
                else torch.empty((0,), dtype=torch.float32, device=x.device)
            )
            dz_out = (
                res["dz"]
                if res["dz"] is not None
                else torch.empty((0,), dtype=torch.bfloat16, device=x.device)
            )
            ddt_bias_out = (
                res["ddt_bias"]
                if res["ddt_bias"] is not None
                else torch.empty((0,), dtype=torch.float32, device=x.device)
            )
            dinit_out = (
                res["dinitial_states"]
                if res["dinitial_states"] is not None
                else torch.empty((0,), dtype=torch.float32, device=x.device)
            )
            return (
                res["dx"],
                res["ddt"],
                res["dA"],
                res["dB"],
                res["dC"],
                dD_out,
                dz_out,
                ddt_bias_out,
                dinit_out,
            )

        @_mamba2_ssd_chunk_scan_bwd_op.register_fake
        def _mamba2_ssd_chunk_scan_bwd_fake(
            dout: torch.Tensor,
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            chunk_size: int,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            initial_states: torch.Tensor | None,
            dfinal_states: torch.Tensor | None,
            target: str = "",
        ) -> tuple[
            torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor,
            torch.Tensor, torch.Tensor, torch.Tensor,
        ]:
            _validate_mamba2_ssd_chunk_scan_bwd(
                dout,
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                initial_states,
                dfinal_states,
                allow_meta=True,
                check_contiguous=True,
            )
            B, _T, H, P = x.shape
            N = B_ssm.shape[3]
            dx = x.new_empty(x.shape, dtype=torch.bfloat16)
            ddt = dt.new_empty(dt.shape, dtype=dt.dtype)
            dA = A.new_empty(A.shape, dtype=torch.float32)
            dB = B_ssm.new_empty(B_ssm.shape, dtype=torch.bfloat16)
            dC = C_ssm.new_empty(C_ssm.shape, dtype=torch.bfloat16)
            dD = (
                x.new_empty((H,), dtype=torch.float32)
                if D is not None
                else x.new_empty((0,), dtype=torch.float32)
            )
            dz = (
                x.new_empty(x.shape, dtype=torch.bfloat16)
                if z is not None
                else x.new_empty((0,), dtype=torch.bfloat16)
            )
            ddt_bias = (
                x.new_empty((H,), dtype=torch.float32)
                if dt_bias is not None
                else x.new_empty((0,), dtype=torch.float32)
            )
            dinit = (
                x.new_empty((B, H, P, N), dtype=torch.float32)
                if initial_states is not None
                else x.new_empty((0,), dtype=torch.float32)
            )
            return dx, ddt, dA, dB, dC, dD, dz, ddt_bias, dinit

        _register_forward_only_autograd(
            _mamba2_ssd_chunk_scan_bwd_op,
            "sleek.torch.mamba2_ssd_chunk_scan_bwd does not support higher-order (double) backward",
        )

        def _mamba2_ssd_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
            del output
            (
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size,
                D,
                z,
                dt_bias,
                dt_softplus,
                dt_limit_lo,
                dt_limit_hi,
                initial_states,
                target,
            ) = inputs
            ctx.save_for_backward(x, dt, A, B_ssm, C_ssm, D, z, dt_bias, initial_states)
            ctx.chunk_size = chunk_size
            ctx.dt_softplus = bool(dt_softplus)
            ctx.dt_limit_lo = dt_limit_lo
            ctx.dt_limit_hi = dt_limit_hi
            ctx.target = str(target)

        def _mamba2_ssd_backward_common(
            ctx: Any,
            dout: torch.Tensor | None,
            dfinal_states: torch.Tensor | None,
        ):
            x, dt, A, B_ssm, C_ssm, D, z, dt_bias, initial_states = ctx.saved_tensors
            needs = ctx.needs_input_grad
            if not (
                needs[0]
                or needs[1]
                or needs[2]
                or needs[3]
                or needs[4]
                or needs[6]
                or needs[7]
                or needs[8]
                or needs[12]
            ):
                return (None,) * 14
            if dout is None and dfinal_states is None:
                return (None,) * 14
            dout_c = dout.contiguous() if dout is not None else torch.zeros_like(x)
            dfin_c = dfinal_states.contiguous() if dfinal_states is not None else None
            if not _allow_meta_device():
                if dout_c.device.type == "cuda" and (int(dout_c.data_ptr()) % 4) != 0:
                    dout_c = dout_c.clone()
                if dfin_c is not None and dfin_c.device.type == "cuda" and (int(dfin_c.data_ptr()) % 4) != 0:
                    dfin_c = dfin_c.clone()
                if x.device.type == "cuda" and (int(x.data_ptr()) % 4) != 0:
                    x = x.clone()
            dx, ddt, dA, dB, dC, dD_out, dz_out, ddt_bias_out, dinit_out = (
                torch.ops.sleek.mamba2_ssd_chunk_scan_bwd(
                    dout_c,
                    x,
                    dt,
                    A,
                    B_ssm,
                    C_ssm,
                    ctx.chunk_size,
                    D,
                    z,
                    dt_bias,
                    ctx.dt_softplus,
                    ctx.dt_limit_lo,
                    ctx.dt_limit_hi,
                    initial_states,
                    dfin_c,
                    ctx.target,
                )
            )
            grad_D: torch.Tensor | None = None
            if D is not None and needs[6]:
                grad_D = dD_out if dD_out.dtype == D.dtype else dD_out.to(D.dtype)
            grad_z: torch.Tensor | None = dz_out if (z is not None and needs[7]) else None
            grad_dt_bias: torch.Tensor | None = None
            if dt_bias is not None and needs[8]:
                grad_dt_bias = (
                    ddt_bias_out if ddt_bias_out.dtype == dt_bias.dtype else ddt_bias_out.to(dt_bias.dtype)
                )
            grad_init: torch.Tensor | None = (
                dinit_out if (initial_states is not None and needs[12]) else None
            )
            return (
                dx if needs[0] else None,
                ddt if needs[1] else None,
                dA if needs[2] else None,
                dB if needs[3] else None,
                dC if needs[4] else None,
                None,  # chunk_size
                grad_D,
                grad_z,
                grad_dt_bias,
                None,  # dt_softplus
                None,  # dt_limit_lo
                None,  # dt_limit_hi
                grad_init,
                None,  # target
            )

        def _mamba2_ssd_chunk_scan_backward(ctx: Any, grad_out: torch.Tensor | None):
            return _mamba2_ssd_backward_common(ctx, grad_out, None)

        def _mamba2_ssd_chunk_scan_states_backward(
            ctx: Any,
            grad_out: torch.Tensor | None,
            grad_final_states: torch.Tensor | None,
        ):
            return _mamba2_ssd_backward_common(ctx, grad_out, grad_final_states)

        _mamba2_ssd_chunk_scan_op.register_autograd(
            _mamba2_ssd_chunk_scan_backward,
            setup_context=_mamba2_ssd_setup_context,
        )

        @torch.library.custom_op("sleek::mamba2_ssd_chunk_scan_states", mutates_args=())
        def _mamba2_ssd_chunk_scan_states_op(
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            chunk_size: int,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            initial_states: torch.Tensor | None,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            lo, hi = _validate_mamba2_ssd_chunk_scan(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                initial_states,
                allow_meta=False,
                check_contiguous=True,
            )
            B, _T, H, P = x.shape
            N = B_ssm.shape[3]
            out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
            final_states = torch.empty((int(B), int(H), int(P), int(N)), dtype=torch.float32, device=x.device)
            bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan, is_batch_invariant_enabled())
            _core_mamba2_ssd_chunk_scan(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size=int(chunk_size),
                D=D,
                z=z,
                dt_bias=dt_bias,
                dt_softplus=bool(dt_softplus),
                dt_limit=(lo, hi),
                initial_states=initial_states,
                return_final_states=True,
                out=out,
                final_states_out=final_states,
                target=target or None,
                stream=_resolve_torch_stream(x),
                **bi_extra,
            )
            return out, final_states

        @_mamba2_ssd_chunk_scan_states_op.register_fake
        def _mamba2_ssd_chunk_scan_states_fake(
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            chunk_size: int,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            initial_states: torch.Tensor | None,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_mamba2_ssd_chunk_scan(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                chunk_size,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                initial_states,
                allow_meta=True,
                check_contiguous=True,
            )
            return (
                x.new_empty(x.shape, dtype=torch.bfloat16),
                x.new_empty((x.shape[0], x.shape[2], x.shape[3], B_ssm.shape[3]), dtype=torch.float32),
            )

        _mamba2_ssd_chunk_scan_states_op.register_autograd(
            _mamba2_ssd_chunk_scan_states_backward,
            setup_context=_mamba2_ssd_setup_context,
        )

        @torch.library.custom_op("sleek::mamba2_ssd_step", mutates_args=("state",))
        def _mamba2_ssd_step_op(
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            state: torch.Tensor,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            target: str,
        ) -> torch.Tensor:
            lo, hi = _validate_mamba2_ssd_step(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                state,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                allow_meta=False,
                check_contiguous=True,
            )
            out = torch.empty(x.shape, dtype=torch.bfloat16, device=x.device)
            _core_mamba2_ssd_step(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                state,
                D=D,
                z=z,
                dt_bias=dt_bias,
                dt_softplus=bool(dt_softplus),
                dt_limit=(lo, hi),
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(x),
            )
            return out

        @_mamba2_ssd_step_op.register_fake
        def _mamba2_ssd_step_fake(
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            state: torch.Tensor,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            target: str,
        ) -> torch.Tensor:
            _validate_mamba2_ssd_step(
                x,
                dt,
                A,
                B_ssm,
                C_ssm,
                state,
                D,
                z,
                dt_bias,
                dt_limit_lo,
                dt_limit_hi,
                allow_meta=True,
                check_contiguous=True,
            )
            return x.new_empty(x.shape, dtype=torch.bfloat16)

        # Non-functional (mutates_args=("state",)) custom_ops cannot use register_autograd in PyTorch;
        # register an explicit Autograd dispatch kernel that fails loudly before mutating state.
        @torch.library.impl("sleek::mamba2_ssd_step", "Autograd")
        def _mamba2_ssd_step_autograd(
            x: torch.Tensor,
            dt: torch.Tensor,
            A: torch.Tensor,
            B_ssm: torch.Tensor,
            C_ssm: torch.Tensor,
            state: torch.Tensor,
            D: torch.Tensor | None,
            z: torch.Tensor | None,
            dt_bias: torch.Tensor | None,
            dt_softplus: bool,
            dt_limit_lo: float,
            dt_limit_hi: float,
            target: str,
        ) -> torch.Tensor:
            if torch.is_grad_enabled() and _any_requires_grad(x, dt, A, B_ssm, C_ssm, state, D, z, dt_bias):
                raise RuntimeError(_MAMBA2_STEP_AUTOGRAD_ERR)
            with torch._C._AutoDispatchBelowAutograd():
                return torch.ops.sleek.mamba2_ssd_step(
                    x,
                    dt,
                    A,
                    B_ssm,
                    C_ssm,
                    state,
                    D,
                    z,
                    dt_bias,
                    dt_softplus,
                    dt_limit_lo,
                    dt_limit_hi,
                    target,
                )

        # ---- 9. Blackwell Split-K GEMM (BF16 & DeepSeek FP8 Blockwise) ----
        @torch.library.custom_op("sleek::splitk_bf16_gemm", mutates_args=())
        def _splitk_bf16_gemm_op(
            a: torch.Tensor,
            b: torch.Tensor,
            split_k: int,
            mode: str,
            out_dtype: str,
            target: str = "",
        ) -> torch.Tensor:
            eff_sk, eff_mode = _validate_splitk_bf16_gemm(
                a, b, split_k, mode, out_dtype, allow_meta=False, check_contiguous=True
            )
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            out = torch.empty((int(a.shape[0]), int(b.shape[0])), dtype=eff_dt, device=a.device)
            bi_extra = batch_invariant_extra_kwargs(_core_splitk_bf16_gemm, is_batch_invariant_enabled())
            _core_splitk_bf16_gemm(
                a,
                b,
                split_k=("auto" if eff_sk == "auto" else int(eff_sk)),
                mode=eff_mode,
                out_dtype=out_dtype,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(a),
                **bi_extra,
            )
            return out

        @_splitk_bf16_gemm_op.register_fake
        def _splitk_bf16_gemm_fake(
            a: torch.Tensor,
            b: torch.Tensor,
            split_k: int,
            mode: str,
            out_dtype: str,
            target: str = "",
        ) -> torch.Tensor:
            _validate_splitk_bf16_gemm(
                a, b, split_k, mode, out_dtype, allow_meta=True, check_contiguous=True
            )
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            return a.new_empty((a.shape[0], b.shape[0]), dtype=eff_dt)

        _register_forward_only_autograd(
            _splitk_bf16_gemm_op,
            "sleek.torch.splitk_bf16_gemm supports forward/inference only and does not support autograd backward",
        )

        @torch.library.custom_op("sleek::splitk_fp8_blockwise_gemm", mutates_args=())
        def _splitk_fp8_blockwise_gemm_op(
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8: torch.Tensor,
            scale_b: torch.Tensor,
            split_k: int,
            mode: str,
            out_dtype: str,
            target: str = "",
        ) -> torch.Tensor:
            eff_sk, eff_mode = _validate_splitk_fp8_blockwise_gemm(
                a_fp8, scale_a, b_fp8, scale_b, split_k, mode, out_dtype, allow_meta=False, check_contiguous=True
            )
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            out = torch.empty((int(a_fp8.shape[0]), int(b_fp8.shape[0])), dtype=eff_dt, device=scale_a.device)
            bi_extra = batch_invariant_extra_kwargs(_core_splitk_fp8_blockwise_gemm, is_batch_invariant_enabled())
            _core_splitk_fp8_blockwise_gemm(
                a_fp8,
                scale_a,
                b_fp8,
                scale_b,
                split_k=("auto" if eff_sk == "auto" else int(eff_sk)),
                mode=eff_mode,
                out_dtype=out_dtype,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(a_fp8),
                **bi_extra,
            )
            return out

        @_splitk_fp8_blockwise_gemm_op.register_fake
        def _splitk_fp8_blockwise_gemm_fake(
            a_fp8: torch.Tensor,
            scale_a: torch.Tensor,
            b_fp8: torch.Tensor,
            scale_b: torch.Tensor,
            split_k: int,
            mode: str,
            out_dtype: str,
            target: str = "",
        ) -> torch.Tensor:
            _validate_splitk_fp8_blockwise_gemm(
                a_fp8, scale_a, b_fp8, scale_b, split_k, mode, out_dtype, allow_meta=True, check_contiguous=True
            )
            eff_dt = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
            return scale_a.new_empty((a_fp8.shape[0], b_fp8.shape[0]), dtype=eff_dt)

        _register_forward_only_autograd(
            _splitk_fp8_blockwise_gemm_op,
            "sleek.torch.splitk_fp8_blockwise_gemm supports forward/inference only and does not support autograd backward",
        )

        # ---- 10. Segmented Causal 1st-Order Gated EMA Scan, Backward & Decode Step ----
        @torch.library.custom_op("sleek::gated_ema_scan", mutates_args=())
        def _gated_ema_scan_op(
            x: torch.Tensor,
            p: torch.Tensor,
            seg_starts: torch.Tensor | None = None,
            doc_id: torch.Tensor | None = None,
            count: torch.Tensor | None = None,
            initial_state: torch.Tensor | None = None,
            target: str = "",
        ) -> torch.Tensor:
            _validate_gated_ema_scan(
                x,
                p,
                seg_starts,
                doc_id,
                count,
                initial_state,
                allow_meta=False,
                check_contiguous=False,
            )
            xc = x.contiguous()
            pc = p.contiguous()
            segc = seg_starts.contiguous() if seg_starts is not None else None
            docc = doc_id.contiguous() if doc_id is not None else None
            cntc = count.contiguous() if count is not None else None
            initc = initial_state.contiguous() if initial_state is not None else None
            out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
            _core_gated_ema_scan(
                xc,
                pc,
                seg_starts=segc,
                doc_id=docc,
                count=cntc,
                initial_state=initc,
                return_final_state=False,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(xc),
            )
            return out

        @_gated_ema_scan_op.register_fake
        def _gated_ema_scan_fake(
            x: torch.Tensor,
            p: torch.Tensor,
            seg_starts: torch.Tensor | None = None,
            doc_id: torch.Tensor | None = None,
            count: torch.Tensor | None = None,
            initial_state: torch.Tensor | None = None,
            target: str = "",
        ) -> torch.Tensor:
            _validate_gated_ema_scan(
                x,
                p,
                seg_starts,
                doc_id,
                count,
                initial_state,
                allow_meta=True,
                check_contiguous=False,
            )
            return x.new_empty(x.shape, dtype=x.dtype)

        @torch.library.custom_op("sleek::gated_ema_scan_states", mutates_args=())
        def _gated_ema_scan_states_op(
            x: torch.Tensor,
            p: torch.Tensor,
            seg_starts: torch.Tensor | None = None,
            doc_id: torch.Tensor | None = None,
            count: torch.Tensor | None = None,
            initial_state: torch.Tensor | None = None,
            target: str = "",
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_gated_ema_scan(
                x,
                p,
                seg_starts,
                doc_id,
                count,
                initial_state,
                allow_meta=False,
                check_contiguous=False,
            )
            xc = x.contiguous()
            pc = p.contiguous()
            segc = seg_starts.contiguous() if seg_starts is not None else None
            docc = doc_id.contiguous() if doc_id is not None else None
            cntc = count.contiguous() if count is not None else None
            initc = initial_state.contiguous() if initial_state is not None else None
            B_dim, _T_dim, D_dim = (int(v) for v in xc.shape)
            out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
            fin = torch.empty((B_dim, D_dim), dtype=torch.float32, device=xc.device)
            _core_gated_ema_scan(
                xc,
                pc,
                seg_starts=segc,
                doc_id=docc,
                count=cntc,
                initial_state=initc,
                return_final_state=True,
                out=out,
                final_state_out=fin,
                target=target or None,
                stream=_resolve_torch_stream(xc),
            )
            return out, fin

        @_gated_ema_scan_states_op.register_fake
        def _gated_ema_scan_states_fake(
            x: torch.Tensor,
            p: torch.Tensor,
            seg_starts: torch.Tensor | None = None,
            doc_id: torch.Tensor | None = None,
            count: torch.Tensor | None = None,
            initial_state: torch.Tensor | None = None,
            target: str = "",
        ) -> tuple[torch.Tensor, torch.Tensor]:
            _validate_gated_ema_scan(
                x,
                p,
                seg_starts,
                doc_id,
                count,
                initial_state,
                allow_meta=True,
                check_contiguous=False,
            )
            return (
                x.new_empty(x.shape, dtype=x.dtype),
                x.new_empty((x.shape[0], x.shape[2]), dtype=torch.float32),
            )

        @torch.library.custom_op("sleek::gated_ema_scan_bwd", mutates_args=())
        def _gated_ema_scan_bwd_op(
            dh: torch.Tensor,
            x: torch.Tensor,
            p: torch.Tensor,
            h: torch.Tensor,
            seg_starts: torch.Tensor | None = None,
            doc_id: torch.Tensor | None = None,
            count: torch.Tensor | None = None,
            initial_state: torch.Tensor | None = None,
            target: str = "",
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate_gated_ema_scan_bwd(
                dh,
                x,
                p,
                h,
                seg_starts,
                doc_id,
                count,
                initial_state,
                allow_meta=False,
                check_contiguous=False,
            )
            dhc = dh.contiguous()
            xc = x.contiguous()
            pc = p.contiguous()
            hc = h.contiguous()
            segc = seg_starts.contiguous() if seg_starts is not None else None
            docc = doc_id.contiguous() if doc_id is not None else None
            cntc = count.contiguous() if count is not None else None
            initc = initial_state.contiguous() if initial_state is not None else None
            dx = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
            dp = torch.empty(pc.shape, dtype=pc.dtype, device=pc.device)
            d_init_buf = (
                torch.empty((int(xc.shape[0]), int(xc.shape[2])), dtype=torch.float32, device=xc.device)
                if initc is not None
                else None
            )
            _core_gated_ema_scan_bwd(
                dhc,
                xc,
                pc,
                hc,
                seg_starts=segc,
                doc_id=docc,
                count=cntc,
                initial_state=initc,
                dx=dx,
                dp=dp,
                d_initial_state=d_init_buf,
                target=target or None,
                stream=_resolve_torch_stream(xc),
            )
            d_init_out = (
                d_init_buf
                if d_init_buf is not None
                else torch.empty((0,), dtype=torch.float32, device=xc.device)
            )
            return dx, dp, d_init_out

        @_gated_ema_scan_bwd_op.register_fake
        def _gated_ema_scan_bwd_fake(
            dh: torch.Tensor,
            x: torch.Tensor,
            p: torch.Tensor,
            h: torch.Tensor,
            seg_starts: torch.Tensor | None = None,
            doc_id: torch.Tensor | None = None,
            count: torch.Tensor | None = None,
            initial_state: torch.Tensor | None = None,
            target: str = "",
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate_gated_ema_scan_bwd(
                dh,
                x,
                p,
                h,
                seg_starts,
                doc_id,
                count,
                initial_state,
                allow_meta=True,
                check_contiguous=False,
            )
            dx = x.new_empty(x.shape, dtype=x.dtype)
            dp = p.new_empty(p.shape, dtype=p.dtype)
            d_init = (
                x.new_empty((x.shape[0], x.shape[2]), dtype=torch.float32)
                if initial_state is not None
                else x.new_empty((0,), dtype=torch.float32)
            )
            return dx, dp, d_init

        _register_forward_only_autograd(
            _gated_ema_scan_bwd_op,
            "sleek.torch.gated_ema_scan_bwd does not support higher-order (double) backward",
        )

        def _gated_ema_scan_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
            x, p, seg_starts, doc_id, count, initial_state, target = inputs
            h = output[0] if isinstance(output, tuple) else output
            ctx.save_for_backward(x, p, h, seg_starts, doc_id, count, initial_state)
            ctx.target = str(target)

        def _gated_ema_scan_states_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
            ctx.set_materialize_grads(False)
            _gated_ema_scan_setup_context(ctx, inputs, output)

        def _gated_ema_scan_backward(ctx: Any, grad_out: torch.Tensor | None):
            x, p, h, seg_starts, doc_id, count, initial_state = ctx.saved_tensors
            needs = ctx.needs_input_grad
            if not (needs[0] or needs[1] or needs[5]):
                return (None,) * 7
            if grad_out is None:
                return (None,) * 7
            dh_c = grad_out.contiguous()
            dx, dp, d_init = torch.ops.sleek.gated_ema_scan_bwd(
                dh_c,
                x.contiguous(),
                p.contiguous(),
                h.contiguous(),
                seg_starts.contiguous() if seg_starts is not None else None,
                doc_id.contiguous() if doc_id is not None else None,
                count.contiguous() if count is not None else None,
                initial_state.contiguous() if initial_state is not None else None,
                ctx.target,
            )
            return (
                dx if needs[0] else None,
                dp if needs[1] else None,
                None,  # seg_starts
                None,  # doc_id
                None,  # count
                d_init if (initial_state is not None and needs[5]) else None,
                None,  # target
            )

        def _gated_ema_scan_states_backward(
            ctx: Any,
            grad_out: torch.Tensor | None,
            grad_final_state: torch.Tensor | None,
        ):
            if grad_final_state is not None:
                raise NotImplementedError(
                    "sleek.torch.gated_ema_scan: autograd backward through final_state is not supported; "
                    "backpropagate through output h only"
                )
            return _gated_ema_scan_backward(ctx, grad_out)

        _gated_ema_scan_op.register_autograd(
            _gated_ema_scan_backward,
            setup_context=_gated_ema_scan_setup_context,
        )
        _gated_ema_scan_states_op.register_autograd(
            _gated_ema_scan_states_backward,
            setup_context=_gated_ema_scan_states_setup_context,
        )

        @torch.library.custom_op("sleek::gated_ema_step", mutates_args=("state",))
        def _gated_ema_step_op(
            state: torch.Tensor,
            x_t: torch.Tensor,
            p_t: torch.Tensor,
            reset_flag: torch.Tensor | None = None,
            target: str = "",
        ) -> None:
            _validate_gated_ema_step(
                state,
                x_t,
                p_t,
                reset_flag,
                allow_meta=False,
                check_contiguous=False,
            )
            xc = x_t.contiguous()
            pc = p_t.contiguous()
            rstc = reset_flag.contiguous() if reset_flag is not None else None
            _check_no_byte_overlap(
                (("state", state),),
                (("x_t", xc), ("p_t", pc), ("reset_flag", rstc)),
                "sleek.torch.gated_ema_step",
            )
            _core_gated_ema_step(
                state,
                xc,
                pc,
                reset_flag=rstc,
                out=None,
                target=target or None,
                stream=_resolve_torch_stream(state),
            )

        @_gated_ema_step_op.register_fake
        def _gated_ema_step_fake(
            state: torch.Tensor,
            x_t: torch.Tensor,
            p_t: torch.Tensor,
            reset_flag: torch.Tensor | None = None,
            target: str = "",
        ) -> None:
            _validate_gated_ema_step(
                state,
                x_t,
                p_t,
                reset_flag,
                allow_meta=True,
                check_contiguous=False,
            )
            return None

        @torch.library.impl("sleek::gated_ema_step", "Autograd")
        def _gated_ema_step_autograd(
            state: torch.Tensor,
            x_t: torch.Tensor,
            p_t: torch.Tensor,
            reset_flag: torch.Tensor | None = None,
            target: str = "",
        ) -> None:
            if torch.is_grad_enabled() and _any_requires_grad(state, x_t, p_t, reset_flag):
                raise RuntimeError(_EMA_STEP_AUTOGRAD_ERR)
            with torch._C._AutoDispatchBelowAutograd():
                torch.ops.sleek.gated_ema_step(state, x_t, p_t, reset_flag, target)

        # ---- 11. Causal Depthwise 1-D Convolution, Backward & Decode Step ----
        @torch.library.custom_op("sleek::causal_conv1d", mutates_args=())
        def _causal_conv1d_op(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            silu: bool = True,
            doc_id: torch.Tensor | None = None,
            target: str = "",
        ) -> torch.Tensor:
            _validate_causal_conv1d(
                x,
                weight,
                bias,
                doc_id,
                allow_meta=False,
                check_contiguous=False,
            )
            xc = x.contiguous()
            wc = weight.contiguous()
            bc = bias.contiguous() if bias is not None else None
            docc = doc_id.contiguous() if doc_id is not None else None
            out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
            _core_causal_conv1d(
                xc,
                wc,
                bc,
                silu=bool(silu),
                doc_id=docc,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(xc),
            )
            return out

        @_causal_conv1d_op.register_fake
        def _causal_conv1d_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            silu: bool = True,
            doc_id: torch.Tensor | None = None,
            target: str = "",
        ) -> torch.Tensor:
            del silu, target
            _validate_causal_conv1d(
                x,
                weight,
                bias,
                doc_id,
                allow_meta=True,
                check_contiguous=False,
            )
            return x.new_empty(x.shape, dtype=x.dtype)

        @torch.library.custom_op("sleek::causal_conv1d_bwd", mutates_args=())
        def _causal_conv1d_bwd_op(
            dy: torch.Tensor,
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            silu: bool = True,
            doc_id: torch.Tensor | None = None,
            target: str = "",
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate_causal_conv1d_bwd(
                dy,
                x,
                weight,
                bias,
                doc_id,
                allow_meta=False,
                check_contiguous=False,
            )
            dyc = dy.contiguous()
            xc = x.contiguous()
            wc = weight.contiguous()
            bc = bias.contiguous() if bias is not None else None
            docc = doc_id.contiguous() if doc_id is not None else None
            res = _core_causal_conv1d_bwd(
                dyc,
                xc,
                wc,
                bc,
                silu=bool(silu),
                doc_id=docc,
                target=target or None,
                stream=_resolve_torch_stream(xc),
            )
            dbias_out = (
                res["dbias"]
                if res["dbias"] is not None
                else torch.empty((0,), dtype=torch.float32, device=xc.device)
            )
            return res["dx"], res["dw"], dbias_out

        @_causal_conv1d_bwd_op.register_fake
        def _causal_conv1d_bwd_fake(
            dy: torch.Tensor,
            x: torch.Tensor,
            weight: torch.Tensor,
            bias: torch.Tensor | None = None,
            silu: bool = True,
            doc_id: torch.Tensor | None = None,
            target: str = "",
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            del silu, target
            _validate_causal_conv1d_bwd(
                dy,
                x,
                weight,
                bias,
                doc_id,
                allow_meta=True,
                check_contiguous=False,
            )
            D = x.shape[2]
            K = weight.shape[1]
            dx = x.new_empty(x.shape, dtype=x.dtype)
            dw = x.new_empty((D, K), dtype=torch.float32)
            dbias = (
                x.new_empty((D,), dtype=torch.float32)
                if bias is not None
                else x.new_empty((0,), dtype=torch.float32)
            )
            return dx, dw, dbias

        _register_forward_only_autograd(
            _causal_conv1d_bwd_op,
            "sleek.torch.causal_conv1d_bwd does not support higher-order (double) backward",
        )

        def _causal_conv1d_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
            del output
            x, weight, bias, silu, doc_id, target = inputs
            ctx.save_for_backward(x, weight, bias, doc_id)
            ctx.silu = bool(silu)
            ctx.target = str(target)

        def _causal_conv1d_backward(ctx: Any, grad_out: torch.Tensor | None):
            x, weight, bias, doc_id = ctx.saved_tensors
            needs = ctx.needs_input_grad
            if not (needs[0] or needs[1] or needs[2]):
                return (None,) * 6
            if grad_out is None:
                return (None,) * 6
            dy_c = grad_out.contiguous()
            if dy_c.dtype != x.dtype:
                dy_c = dy_c.to(x.dtype)
            dx, dw, dbias_out = torch.ops.sleek.causal_conv1d_bwd(
                dy_c,
                x.contiguous(),
                weight.contiguous(),
                bias.contiguous() if bias is not None else None,
                ctx.silu,
                doc_id.contiguous() if doc_id is not None else None,
                ctx.target,
            )
            grad_w: torch.Tensor | None = None
            if needs[1]:
                grad_w = dw if dw.dtype == weight.dtype else dw.to(weight.dtype)
            grad_bias: torch.Tensor | None = None
            if bias is not None and needs[2]:
                grad_bias = dbias_out if dbias_out.dtype == bias.dtype else dbias_out.to(bias.dtype)
            return (
                dx if needs[0] else None,
                grad_w,
                grad_bias,
                None,  # silu
                None,  # doc_id
                None,  # target
            )

        _causal_conv1d_op.register_autograd(
            _causal_conv1d_backward,
            setup_context=_causal_conv1d_setup_context,
        )

        @torch.library.custom_op("sleek::causal_conv1d_step", mutates_args=("conv_state",))
        def _causal_conv1d_step_op(
            x_t: torch.Tensor,
            weight: torch.Tensor,
            conv_state: torch.Tensor,
            bias: torch.Tensor | None = None,
            silu: bool = True,
            reset_flag: torch.Tensor | None = None,
            target: str = "",
        ) -> torch.Tensor:
            _validate_causal_conv1d_step(
                x_t,
                weight,
                conv_state,
                bias,
                reset_flag,
                allow_meta=False,
                check_contiguous=False,
            )
            xc = x_t.contiguous()
            wc = weight.contiguous()
            bc = bias.contiguous() if bias is not None else None
            rstc = reset_flag.contiguous() if reset_flag is not None else None
            _check_no_byte_overlap(
                (("conv_state", conv_state),),
                (("x_t", xc), ("weight", wc), ("bias", bc), ("reset_flag", rstc)),
                "sleek.torch.causal_conv1d_step",
            )
            out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
            _core_causal_conv1d_step(
                xc,
                wc,
                conv_state,
                bias=bc,
                silu=bool(silu),
                reset_flag=rstc,
                out=out,
                target=target or None,
                stream=_resolve_torch_stream(xc),
            )
            return out

        @_causal_conv1d_step_op.register_fake
        def _causal_conv1d_step_fake(
            x_t: torch.Tensor,
            weight: torch.Tensor,
            conv_state: torch.Tensor,
            bias: torch.Tensor | None = None,
            silu: bool = True,
            reset_flag: torch.Tensor | None = None,
            target: str = "",
        ) -> torch.Tensor:
            del silu, target
            _validate_causal_conv1d_step(
                x_t,
                weight,
                conv_state,
                bias,
                reset_flag,
                allow_meta=True,
                check_contiguous=False,
            )
            return x_t.new_empty(x_t.shape, dtype=x_t.dtype)

        @torch.library.impl("sleek::causal_conv1d_step", "Autograd")
        def _causal_conv1d_step_autograd(
            x_t: torch.Tensor,
            weight: torch.Tensor,
            conv_state: torch.Tensor,
            bias: torch.Tensor | None = None,
            silu: bool = True,
            reset_flag: torch.Tensor | None = None,
            target: str = "",
        ) -> torch.Tensor:
            if torch.is_grad_enabled() and _any_requires_grad(x_t, weight, conv_state, bias, reset_flag):
                raise RuntimeError(_CONV1D_STEP_AUTOGRAD_ERR)
            with torch._C._AutoDispatchBelowAutograd():
                return torch.ops.sleek.causal_conv1d_step(
                    x_t,
                    weight,
                    conv_state,
                    bias,
                    silu,
                    reset_flag,
                    target,
                )

        _PRIMITIVE_OPS_READY = True


def _as_torch_tensor(t: Any) -> torch.Tensor:
    if isinstance(t, torch.Tensor):
        return t
    return from_sleek_tensor(t)


def mla_paged_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent_cache: torch.Tensor,
    k_pe_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    scale: float | None = None,
    softcap: float = 0.0,
    return_lse: bool = False,
    target: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Blackwell zero-spill Absorbed Paged MLA Decode (``torch.compile(fullgraph=True)`` & ``CUDAGraph`` safe).

    Arguments:
      - ``q_nope``: ``[B, H, D_latent]`` (BF16) absorbed latent query.
      - ``q_pe``: ``[B, H, D_rope]`` (BF16) decoupled RoPE query.
      - ``kv_latent_cache``: ``[num_blocks, block_size, D_latent]`` (BF16) shared compressed KV pool.
      - ``k_pe_cache``: ``[num_blocks, block_size, D_rope]`` (BF16) shared RoPE key pool.
      - ``page_table``: ``[B, max_blocks]`` (int32) logical-to-physical block map.
      - ``kv_lens``: ``[B]`` (int32) per-sequence KV lengths.
    """
    if not torch.compiler.is_compiling():
        kv_latent_cache = _as_torch_tensor(kv_latent_cache)
        k_pe_cache = _as_torch_tensor(k_pe_cache)
    sc = _validate_mla_paged_decode(
        q_nope,
        q_pe,
        kv_latent_cache,
        k_pe_cache,
        page_table,
        kv_lens,
        softcap,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    has_scale = scale is not None
    scale_val = float(scale) if has_scale else 0.0
    args = (
        q_nope.contiguous(),
        q_pe.contiguous(),
        kv_latent_cache.contiguous(),
        k_pe_cache.contiguous(),
        page_table.contiguous(),
        kv_lens.contiguous(),
        scale_val,
        has_scale,
        sc,
        str(target or ""),
    )
    if return_lse:
        return torch.ops.sleek.mla_paged_decode_lse(*args)
    return torch.ops.sleek.mla_paged_decode(*args)


def quantize_fp8_1x128(
    x: torch.Tensor,
    *,
    eps: float = 1e-12,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise ``1x128`` FP8 E4M3FN activation quantizer returning ``(x_fp8, scale_a)``."""
    eff_eps = _validate_quantize_fp8_1x128(x, eps, allow_meta=_allow_meta_device())
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.quantize_fp8_1x128(x.contiguous(), eff_eps, str(target or ""))


def quantize_fp8_128x128(
    w: torch.Tensor,
    *,
    eps: float = 1e-12,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise ``128x128`` FP8 E4M3FN weight quantizer for 2-D ``[N, K]`` or 3-D ``[E, N, K]`` weights."""
    eff_eps = _validate_quantize_fp8_128x128(w, eps, allow_meta=_allow_meta_device())
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.quantize_fp8_128x128(w.contiguous(), eff_eps, str(target or ""))


def fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    out_dtype: torch.dtype | str = torch.bfloat16,
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """DeepSeek-V3 FP8 blockwise dense GEMM ``C = A @ B^T`` with ``1x128`` x ``128x128`` FP32 scales.

    Supports autograd backward (``loss.backward()``), arbitrary ``K % 128 != 0`` / ``N % 128 != 0``
    tails (zero-padded safely), ``torch.compile(fullgraph=True)``, and ``enable_batch_invariance()``.
    """
    from ..blockwise_fp8 import fp8_blockwise_gemm as _core_fp8_blockwise_gemm

    fn = "sleek.torch.fp8_blockwise_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    eff_backend = _validate_blockwise_backend(backend, fn)
    eff_backend, eff_bi = resolve_blockwise_batch_invariant(
        eff_backend,
        batch_invariant=batch_invariant,
        core_fn=_core_fp8_blockwise_gemm,
        fn_name=fn,
    )
    enc_ab = _validate_opt_pos_int(ab_stages, "ab_stages", fn)
    enc_acc = _validate_opt_pos_int(acc_stages, "acc_stages", fn)
    _validate_fp8_blockwise_gemm(
        a_fp8,
        scale_a,
        b_fp8,
        scale_b,
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    call_args = (
        a_fp8.contiguous(),
        scale_a.contiguous(),
        b_fp8.contiguous(),
        scale_b.contiguous(),
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        str(target or ""),
    )
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.fp8_blockwise_gemm(*call_args)
    return torch.ops.sleek.fp8_blockwise_gemm(*call_args)


def fp8_blockwise_grouped_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8_experts: torch.Tensor,
    scale_b_experts: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    out_dtype: torch.dtype | str = torch.bfloat16,
    backend: str = "auto",
    ab_stages: int | None = None,
    acc_stages: int | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Ragged MoE grouped FP8 blockwise GEMM over ``[E, N, K]`` experts with ``[E + 1]`` CSR ``expert_offsets``.

    Supports autograd backward (``loss.backward()``) with bit-exact zero gradients on empty
    (``split_size == 0``) experts, arbitrary ``K % 128 != 0`` / ``N % 128 != 0`` tails,
    ``torch.compile(fullgraph=True)``, and ``enable_batch_invariance()``.
    """
    from ..blockwise_fp8 import fp8_blockwise_grouped_gemm as _core_fp8_blockwise_grouped_gemm

    fn = "sleek.torch.fp8_blockwise_grouped_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    eff_backend = _validate_blockwise_backend(backend, fn)
    eff_backend, eff_bi = resolve_blockwise_batch_invariant(
        eff_backend,
        batch_invariant=batch_invariant,
        core_fn=_core_fp8_blockwise_grouped_gemm,
        fn_name=fn,
    )
    enc_ab = _validate_opt_pos_int(ab_stages, "ab_stages", fn)
    enc_acc = _validate_opt_pos_int(acc_stages, "acc_stages", fn)
    _validate_fp8_blockwise_grouped_gemm(
        a_fp8,
        scale_a,
        b_fp8_experts,
        scale_b_experts,
        expert_offsets,
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    call_args = (
        a_fp8.contiguous(),
        scale_a.contiguous(),
        b_fp8_experts.contiguous(),
        scale_b_experts.contiguous(),
        expert_offsets.contiguous(),
        eff_out,
        eff_backend,
        enc_ab,
        enc_acc,
        str(target or ""),
    )
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.fp8_blockwise_grouped_gemm(*call_args)
    return torch.ops.sleek.fp8_blockwise_grouped_gemm(*call_args)


def pack_w4_groupwise(
    w: torch.Tensor,
    *,
    fmt: str = "nvfp4",
    group_size: int = 64,
    scale_dtype: torch.dtype | str | None = None,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline groupwise 4-bit weight quantization helper (``nvfp4``/E2M1 or ``nf4``).

    Returns ``(q_packed[N, K//2], scales[N, K//gs])``. Safe for ``torch.compile(fullgraph=True)``,
    but NOT ``CUDAGraph``-capturable because packing uses host staging.
    """
    del target
    eff_sd = _normalize_w4_scale_dtype(scale_dtype, w.dtype)
    eff_fmt, gs = _validate_pack_w4_groupwise(
        w, fmt, group_size, eff_sd, allow_meta=_allow_meta_device()
    )
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.pack_w4_groupwise(w.contiguous(), eff_fmt, gs, eff_sd)


def w4a16_linear(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    fmt: str = "nvfp4",
    group_size: int = 64,
    target: str | None = None,
) -> torch.Tensor:
    """Blackwell W4A16 weight-only decode linear ``x @ dequant(q_packed, scales).T`` on 2-D / 3-D+ BF16 inputs."""
    eff_fmt, gs = _validate_w4a16_linear(
        x, q_packed, scales, fmt, group_size, allow_meta=_allow_meta_device(), allow_nd=True
    )
    _ensure_primitive_custom_ops()
    xc = x.contiguous()
    qp_c = q_packed.contiguous()
    sc_c = scales.contiguous()
    tgt = str(target or "")
    if len(xc.shape) in (2, 3):
        return torch.ops.sleek.w4a16_linear(xc, qp_c, sc_c, eff_fmt, gs, tgt)
    orig_prefix = xc.shape[:-1]
    k_dim = xc.shape[-1]
    n_dim = qp_c.shape[0]
    out2 = torch.ops.sleek.w4a16_linear(xc.reshape((-1, k_dim)), qp_c, sc_c, eff_fmt, gs, tgt)
    return out2.reshape((*orig_prefix, n_dim))


def tma_reduce_add_rows(
    src_tiles: torch.Tensor,
    dst: torch.Tensor,
    *,
    tile_indices: torch.Tensor | None = None,
    use_2d_tmap: bool = False,
    g_chunk: int | None = None,
    noftz: bool = True,
    target: str | None = None,
) -> torch.Tensor:
    """In-place hardware TMA bulk-atomic FP32 reduce-add from ``src_tiles`` into ``dst`` (returns ``dst``).

    Forward/epilogue-only in-place primitive (does not support autograd; wrap in ``torch.no_grad()`` or
    a custom ``torch.autograd.Function`` when operating on tensors with ``requires_grad=True``).
    """
    fn = "sleek.torch.tma_reduce_add_rows"
    if torch.is_grad_enabled() and (src_tiles.requires_grad or dst.requires_grad):
        raise RuntimeError(_TMA_REDUCE_AUTOGRAD_ERR)
    enc_chunk = _validate_opt_pos_int(g_chunk, "g_chunk", fn)
    _validate_tma_reduce_add_rows(
        src_tiles,
        dst,
        tile_indices,
        bool(use_2d_tmap),
        enc_chunk,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    idx_c = tile_indices.contiguous() if tile_indices is not None else None
    torch.ops.sleek.tma_reduce_add_rows(
        src_tiles.contiguous(),
        dst,
        idx_c,
        bool(use_2d_tmap),
        enc_chunk,
        bool(noftz),
        str(target or ""),
    )
    return dst


def mamba2_ssd_chunk_scan(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    *,
    chunk_size: int = 64,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: torch.Tensor | None = None,
    return_final_states: bool = False,
    workspace: SSDWorkspace | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Blackwell zero-spill Tensor-Core Mamba-2 SSD chunked scan (``loss.backward()``, ``torch.compile(fullgraph=True)``, & ``CUDAGraph`` safe).

    Arguments:
      - ``x``: ``[B, T, H, P]`` (``bfloat16``) input sequence.
      - ``dt``: ``[B, T, H]`` (``float32`` or ``bfloat16``) discretization step sizes.
      - ``A``: ``[H]`` (``float32``) diagonal state transition parameters.
      - ``B_ssm``: ``[B, T, G, N]`` (``bfloat16``) input projections (``H % G == 0``).
      - ``C_ssm``: ``[B, T, G, N]`` (``bfloat16``) output projections.
      - ``chunk_size``: SSD chunk length (``32`` or ``64``).
      - ``D``: optional ``[H]`` (``float32`` or ``bfloat16``) residual skip connection.
      - ``z``: optional ``[B, T, H, P]`` (``bfloat16``) SiLU output gate.
      - ``dt_bias``: optional ``[H]`` (``float32`` or ``bfloat16``) bias added before softplus/clamp.
      - ``dt_softplus``: apply numerically stable ``softplus`` to ``dt`` (after ``dt_bias``).
      - ``dt_limit``: ``(lo, hi)`` clamping bounds applied when ``dt_limit != (0.0, inf)``.
      - ``initial_states``: optional ``[B, H, P, N]`` (``float32``) entering recurrent state.
      - ``return_final_states``: when ``True``, returns ``(out, final_states)``.
      - ``workspace``: optional pre-allocated ``SSDWorkspace`` (``torch.Tensor``- or ``sleek.Tensor``-backed)
        reused for zero-allocation scratch in eager and ``CUDAGraph`` inference; ignored under
        ``torch.compile`` (where functional custom ops allocate scratch per call) and when autograd
        is active on any input (routing through the differentiable ``custom_op`` so gradients always flow).
    """
    fn = "sleek.torch.mamba2_ssd_chunk_scan"
    lo, hi = _unpack_dt_limit(dt_limit, fn)
    allow_meta = _allow_meta_device()
    _validate_mamba2_ssd_chunk_scan(
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        chunk_size,
        D,
        z,
        dt_bias,
        lo,
        hi,
        initial_states,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    ws_bufs: tuple[Any, Any, Any, Any] | None = None
    if workspace is not None:
        ws_bufs = _validate_ssd_workspace(
            workspace,
            x,
            B_ssm,
            chunk_size,
            allow_meta=allow_meta,
            fn_name=fn,
            grad_err=_MAMBA2_WS_AUTOGRAD_ERR,
        )

    if ws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            (
                ("workspace.dt_eff", ws_bufs[0]),
                ("workspace.dA_cumsum", ws_bufs[1]),
                ("workspace.chunk_states", ws_bufs[2]),
                ("workspace.cb", ws_bufs[3]),
            ),
            (
                ("x", x),
                ("dt", dt),
                ("A", A),
                ("B_ssm", B_ssm),
                ("C_ssm", C_ssm),
                ("D", D),
                ("z", z),
                ("dt_bias", dt_bias),
                ("initial_states", initial_states),
            ),
            fn,
        )

    xc = x.contiguous()
    dtc = dt.contiguous()
    Ac = A.contiguous()
    Bc = B_ssm.contiguous()
    Cc = C_ssm.contiguous()
    Dc = D.contiguous() if D is not None else None
    zc = z.contiguous() if z is not None else None
    dtbc = dt_bias.contiguous() if dt_bias is not None else None
    initc = initial_states.contiguous() if initial_states is not None else None
    tgt = str(target or "")

    if ws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            (
                ("workspace.dt_eff", ws_bufs[0]),
                ("workspace.dA_cumsum", ws_bufs[1]),
                ("workspace.chunk_states", ws_bufs[2]),
                ("workspace.cb", ws_bufs[3]),
            ),
            (
                ("x", xc),
                ("dt", dtc),
                ("A", Ac),
                ("B_ssm", Bc),
                ("C_ssm", Cc),
                ("D", Dc),
                ("z", zc),
                ("dt_bias", dtbc),
                ("initial_states", initc),
            ),
            fn,
        )

    # Reuse caller-supplied SSDWorkspace directly in eager & CUDAGraph inference (zero scratch allocs).
    # Under torch.compile / FakeTensorMode or active autograd, route through the functional custom_op
    # so Dynamo traces cleanly with 0 graph breaks and differentiable autograd hooks attach reliably.
    eff_bi = resolve_batch_invariant(batch_invariant, fn_name=fn)
    if (
        ws_bufs is not None
        and not allow_meta
        and not (
            torch.is_grad_enabled()
            and _any_requires_grad(xc, dtc, Ac, Bc, Cc, Dc, zc, dtbc, initc)
        )
    ):
        from ..ssm import mamba2_ssd_chunk_scan as _core_mamba2_ssd_chunk_scan

        B_dim, T_dim, H_dim, P_dim = (int(v) for v in xc.shape)
        G_dim, N_dim = int(Bc.shape[2]), int(Bc.shape[3])
        ws_eff = (
            workspace
            if (
                workspace is not None
                and ws_bufs[0] is workspace.dt_eff
                and ws_bufs[1] is workspace.dA_cumsum
                and ws_bufs[2] is workspace.chunk_states
                and ws_bufs[3] is workspace.cb
            )
            else SSDWorkspace(
                batch_size=B_dim,
                seq_len=T_dim,
                nheads=H_dim,
                ngroups=G_dim,
                headdim=P_dim,
                dstate=N_dim,
                chunk_size=int(chunk_size),
                dt_eff=ws_bufs[0],
                dA_cumsum=ws_bufs[1],
                chunk_states=ws_bufs[2],
                cb=ws_bufs[3],
            )
        )
        out = torch.empty(xc.shape, dtype=torch.bfloat16, device=xc.device)
        fin = (
            torch.empty((B_dim, H_dim, P_dim, N_dim), dtype=torch.float32, device=xc.device)
            if return_final_states
            else None
        )
        bi_extra = batch_invariant_extra_kwargs(_core_mamba2_ssd_chunk_scan, eff_bi)
        _core_mamba2_ssd_chunk_scan(
            xc,
            dtc,
            Ac,
            Bc,
            Cc,
            chunk_size=int(chunk_size),
            D=Dc,
            z=zc,
            dt_bias=dtbc,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            initial_states=initc,
            return_final_states=bool(return_final_states),
            out=out,
            final_states_out=fin,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
            **bi_extra,
        )
        return (out, fin) if return_final_states else out

    _ensure_primitive_custom_ops()
    args = (
        xc,
        dtc,
        Ac,
        Bc,
        Cc,
        chunk_size,
        Dc,
        zc,
        dtbc,
        bool(dt_softplus),
        lo,
        hi,
        initc,
        tgt,
    )
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            if return_final_states:
                return torch.ops.sleek.mamba2_ssd_chunk_scan_states(*args)
            return torch.ops.sleek.mamba2_ssd_chunk_scan(*args)
    if return_final_states:
        return torch.ops.sleek.mamba2_ssd_chunk_scan_states(*args)
    return torch.ops.sleek.mamba2_ssd_chunk_scan(*args)


def mamba2_ssd_chunk_scan_bwd(
    dout: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    *,
    chunk_size: int = 64,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: torch.Tensor | None = None,
    dfinal_states: torch.Tensor | None = None,
    workspace: SSDWorkspace | None = None,
    bwd_workspace: SSDBwdWorkspace | None = None,
    target: str | None = None,
) -> dict[str, torch.Tensor | None]:
    """Blackwell zero-spill Tensor-Core analytic backward for ``mamba2_ssd_chunk_scan``.

    Returns a dict of exact PyTorch gradients: ``"dx"``, ``"ddt"``, ``"dA"``, ``"dB"``, ``"dC"``,
    and optional ``"dD"`` (``float32``), ``"dz"`` (``bfloat16``), ``"ddt_bias"`` (``float32``),
    ``"dinitial_states"`` (``float32``). Safe for ``torch.compile(fullgraph=True)`` and
    ``torch.cuda.CUDAGraph`` capture/replay.
    """
    fn = "sleek.torch.mamba2_ssd_chunk_scan_bwd"
    lo, hi = _unpack_dt_limit(dt_limit, fn)
    allow_meta = _allow_meta_device()
    _validate_mamba2_ssd_chunk_scan_bwd(
        dout,
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        chunk_size,
        D,
        z,
        dt_bias,
        lo,
        hi,
        initial_states,
        dfinal_states,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    ws_bufs: tuple[Any, Any, Any, Any] | None = None
    if workspace is not None:
        ws_bufs = _validate_ssd_workspace(
            workspace,
            x,
            B_ssm,
            chunk_size,
            allow_meta=allow_meta,
            fn_name=fn,
            grad_err=_MAMBA2_BWD_WS_AUTOGRAD_ERR,
        )
    bws_bufs: list[tuple[str, Any]] | None = None
    if bwd_workspace is not None:
        bws_bufs = _validate_ssd_bwd_workspace(
            bwd_workspace,
            x,
            dt,
            B_ssm,
            chunk_size,
            has_D=(D is not None),
            has_z=(z is not None),
            has_initial_states=(initial_states is not None),
            allow_meta=allow_meta,
        )

    written_ws: list[tuple[str, Any]] = []
    if (ws_bufs is not None or bws_bufs is not None) and not allow_meta:
        if ws_bufs is not None:
            written_ws.extend(
                [
                    ("workspace.dt_eff", ws_bufs[0]),
                    ("workspace.dA_cumsum", ws_bufs[1]),
                    ("workspace.chunk_states", ws_bufs[2]),
                    ("workspace.cb", ws_bufs[3]),
                ]
            )
        if bws_bufs is not None:
            written_ws.extend(bws_bufs)
        for i in range(len(written_ws)):
            wn1, wb1 = written_ws[i]
            s1, e1 = _tensor_storage_byte_range(wb1)
            if s1 == e1:
                continue
            for j in range(i + 1, len(written_ws)):
                wn2, wb2 = written_ws[j]
                s2, e2 = _tensor_storage_byte_range(wb2)
                if s2 == e2:
                    continue
                if s1 < e2 and s2 < e1:
                    raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        _check_no_byte_overlap(
            tuple(written_ws),
            (
                ("dout", dout),
                ("x", x),
                ("dt", dt),
                ("A", A),
                ("B_ssm", B_ssm),
                ("C_ssm", C_ssm),
                ("D", D),
                ("z", z),
                ("dt_bias", dt_bias),
                ("initial_states", initial_states),
                ("dfinal_states", dfinal_states),
            ),
            fn,
        )

    doutc = dout.contiguous()
    xc = x.contiguous()
    dtc = dt.contiguous()
    Ac = A.contiguous()
    Bc = B_ssm.contiguous()
    Cc = C_ssm.contiguous()
    Dc = D.contiguous() if D is not None else None
    zc = z.contiguous() if z is not None else None
    dtbc = dt_bias.contiguous() if dt_bias is not None else None
    initc = initial_states.contiguous() if initial_states is not None else None
    dfinc = dfinal_states.contiguous() if dfinal_states is not None else None
    tgt = str(target or "")

    if not allow_meta and not torch.compiler.is_compiling():
        for nm, buf in (("dout", doutc), ("x", xc), ("B_ssm", Bc), ("C_ssm", Cc)):
            if (int(buf.data_ptr()) % 4) != 0:
                raise ValueError(f"{fn}: {nm} pointer must be 4-byte aligned")
        if zc is not None and (int(zc.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")

    if written_ws:
        _check_no_byte_overlap(
            tuple(written_ws),
            (
                ("dout", doutc),
                ("x", xc),
                ("dt", dtc),
                ("A", Ac),
                ("B_ssm", Bc),
                ("C_ssm", Cc),
                ("D", Dc),
                ("z", zc),
                ("dt_bias", dtbc),
                ("initial_states", initc),
                ("dfinal_states", dfinc),
            ),
            fn,
        )

    if (
        (ws_bufs is not None or bws_bufs is not None)
        and not allow_meta
        and not (
            torch.is_grad_enabled()
            and _any_requires_grad(doutc, xc, dtc, Ac, Bc, Cc, Dc, zc, dtbc, initc, dfinc)
        )
    ):
        from ..ssm import mamba2_ssd_chunk_scan_bwd as _core_mamba2_ssd_chunk_scan_bwd

        B_dim, T_dim, H_dim, P_dim = (int(v) for v in xc.shape)
        G_dim, N_dim = int(Bc.shape[2]), int(Bc.shape[3])
        ws_eff = (
            workspace
            if (
                workspace is not None
                and ws_bufs is not None
                and ws_bufs[0] is workspace.dt_eff
                and ws_bufs[1] is workspace.dA_cumsum
                and ws_bufs[2] is workspace.chunk_states
                and ws_bufs[3] is workspace.cb
            )
            else (
                SSDWorkspace(
                    batch_size=B_dim,
                    seq_len=T_dim,
                    nheads=H_dim,
                    ngroups=G_dim,
                    headdim=P_dim,
                    dstate=N_dim,
                    chunk_size=int(chunk_size),
                    dt_eff=ws_bufs[0],
                    dA_cumsum=ws_bufs[1],
                    chunk_states=ws_bufs[2],
                    cb=ws_bufs[3],
                )
                if ws_bufs is not None
                else None
            )
        )
        raw_res = _core_mamba2_ssd_chunk_scan_bwd(
            doutc,
            xc,
            dtc,
            Ac,
            Bc,
            Cc,
            chunk_size=int(chunk_size),
            D=Dc,
            z=zc,
            dt_bias=dtbc,
            dt_softplus=bool(dt_softplus),
            dt_limit=(lo, hi),
            initial_states=initc,
            dfinal_states=dfinc,
            workspace=ws_eff,
            bwd_workspace=bwd_workspace,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return {
            k: (
                v
                if (v is None or isinstance(v, torch.Tensor))
                else (
                    torch.from_dlpack(_NoSyncDLPackProxy(v))
                    if _is_sleek_tensor(v)
                    else _as_torch_tensor(v)
                )
            )
            for k, v in raw_res.items()
        }

    _ensure_primitive_custom_ops()
    dx, ddt, dA, dB, dC, dD_out, dz_out, ddt_bias_out, dinit_out = (
        torch.ops.sleek.mamba2_ssd_chunk_scan_bwd(
            doutc,
            xc,
            dtc,
            Ac,
            Bc,
            Cc,
            chunk_size,
            Dc,
            zc,
            dtbc,
            bool(dt_softplus),
            lo,
            hi,
            initc,
            dfinc,
            tgt,
        )
    )
    return {
        "dx": dx,
        "ddt": ddt,
        "dA": dA,
        "dB": dB,
        "dC": dC,
        "dD": dD_out if Dc is not None else None,
        "dz": dz_out if zc is not None else None,
        "ddt_bias": ddt_bias_out if dtbc is not None else None,
        "dinitial_states": dinit_out if initc is not None else None,
    }


def mamba2_ssd_step(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B_ssm: torch.Tensor,
    C_ssm: torch.Tensor,
    state: torch.Tensor,
    *,
    D: torch.Tensor | None = None,
    z: torch.Tensor | None = None,
    dt_bias: torch.Tensor | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    target: str | None = None,
) -> torch.Tensor:
    """Single-token fused Mamba-2 SSD recurrent decode updating ``state`` IN-PLACE (``torch.compile`` & ``CUDAGraph`` safe).

    Forward/inference-only in-place primitive (does not support autograd; wrap in ``torch.no_grad()`` or
    a custom ``torch.autograd.Function`` when operating on tensors with ``requires_grad=True``).
    """
    fn = "sleek.torch.mamba2_ssd_step"
    if torch.is_grad_enabled() and _any_requires_grad(x, dt, A, B_ssm, C_ssm, state, D, z, dt_bias):
        raise RuntimeError(_MAMBA2_STEP_AUTOGRAD_ERR)
    lo, hi = _unpack_dt_limit(dt_limit, fn)
    allow_meta = _allow_meta_device()
    _validate_mamba2_ssd_step(
        x,
        dt,
        A,
        B_ssm,
        C_ssm,
        state,
        D,
        z,
        dt_bias,
        lo,
        hi,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    xc = x.contiguous()
    dtc = dt.contiguous()
    Ac = A.contiguous()
    Bc = B_ssm.contiguous()
    Cc = C_ssm.contiguous()
    Dc = D.contiguous() if D is not None else None
    zc = z.contiguous() if z is not None else None
    dtbc = dt_bias.contiguous() if dt_bias is not None else None
    if not allow_meta:
        _check_no_byte_overlap(
            (("state", state),),
            (
                ("x", xc),
                ("dt", dtc),
                ("A", Ac),
                ("B_ssm", Bc),
                ("C_ssm", Cc),
                ("D", Dc),
                ("z", zc),
                ("dt_bias", dtbc),
            ),
            fn,
        )
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.mamba2_ssd_step(
        xc,
        dtc,
        Ac,
        Bc,
        Cc,
        state,
        Dc,
        zc,
        dtbc,
        bool(dt_softplus),
        lo,
        hi,
        str(target or ""),
    )


def splitk_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: torch.dtype | str = torch.bfloat16,
    workspace: SplitKWorkspace | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Blackwell zero-spill Split-K BF16 GEMM ``a @ b.T`` (``torch.compile(fullgraph=True)`` & ``CUDAGraph`` safe).

    Arguments:
      - ``a``: ``[M, K]`` CUDA ``bfloat16`` (arbitrary ``M >= 1``, ``K % 64 == 0``).
      - ``b``: ``[N, K]`` CUDA ``bfloat16`` (``N % 16 == 0``).
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 64``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``torch.bfloat16`` / ``"bfloat16"`` (default) or ``torch.float32`` / ``"float32"``.
      - ``workspace``: optional pre-allocated ``SplitKWorkspace`` (``torch.Tensor``- or ``sleek.Tensor``-backed)
        reused for zero-allocation scratch in eager and ``CUDAGraph`` inference; ignored under
        ``torch.compile`` / ``FakeTensorMode`` or active autograd where the functional ``custom_op`` runs.
      - ``batch_invariant``: optional per-call override for ``sleek.torch.enable_batch_invariance()``.
    """
    fn = "sleek.torch.splitk_bf16_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    split_k, mode, eff_bi = resolve_splitk_batch_invariant(
        split_k, mode, batch_invariant=batch_invariant, fn_name=fn
    )
    enc_sk = _encode_split_k(split_k, fn)
    allow_meta = _allow_meta_device()
    _eff_sk, eff_mode = _validate_splitk_bf16_gemm(
        a, b, enc_sk, mode, eff_out, allow_meta=allow_meta, check_contiguous=False
    )
    tgt = str(target or "")
    ws_partials: Any = None
    if workspace is not None:
        ws_partials = _validate_splitk_workspace(
            workspace,
            ref=a,
            M=a.shape[0],
            N=b.shape[0],
            K=a.shape[1],
            enc_sk=enc_sk,
            mode=eff_mode,
            out_dtype=eff_out,
            precision="bf16",
            target=tgt,
            allow_meta=allow_meta,
            fn_name=fn,
        )

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a", a), ("b", b)),
            fn,
        )

    ac = a.contiguous()
    bc = b.contiguous()
    if not allow_meta and not torch.compiler.is_compiling():
        if (int(ac.data_ptr()) % 16) != 0 or (int(bc.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a and b pointers must be 16-byte aligned")

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a", ac), ("b", bc)),
            fn,
        )

    if (
        ws_partials is not None
        and not allow_meta
        and not (torch.is_grad_enabled() and _any_requires_grad(ac, bc))
    ):
        from ..splitk import splitk_bf16_gemm as _core_splitk_bf16_gemm

        M_dim, N_dim = int(ac.shape[0]), int(bc.shape[0])
        ws_eff = (
            workspace
            if (workspace is not None and ws_partials is workspace.partials)
            else SplitKWorkspace(
                M=M_dim,
                N=N_dim,
                split_k=int(ws_partials.shape[0]),
                partials=ws_partials,
            )
        )
        eff_dt = torch.bfloat16 if eff_out == "bfloat16" else torch.float32
        out = torch.empty((M_dim, N_dim), dtype=eff_dt, device=ac.device)
        bi_extra = batch_invariant_extra_kwargs(_core_splitk_bf16_gemm, eff_bi)
        _core_splitk_bf16_gemm(
            ac,
            bc,
            split_k=("auto" if enc_sk == -1 else int(enc_sk)),
            mode=eff_mode,
            out_dtype=eff_out,
            out=out,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(ac),
            **bi_extra,
        )
        return out

    _ensure_primitive_custom_ops()
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.splitk_bf16_gemm(ac, bc, enc_sk, eff_mode, eff_out, tgt)
    return torch.ops.sleek.splitk_bf16_gemm(ac, bc, enc_sk, eff_mode, eff_out, tgt)


def splitk_fp8_blockwise_gemm(
    a_fp8: torch.Tensor,
    scale_a: torch.Tensor,
    b_fp8: torch.Tensor,
    scale_b: torch.Tensor,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: torch.dtype | str = torch.bfloat16,
    workspace: SplitKWorkspace | None = None,
    batch_invariant: bool | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Blackwell zero-spill DeepSeek ``1x128 x 128x128`` FP8 Blockwise Split-K GEMM ``A @ B^T``.

    Arguments:
      - ``a_fp8``: ``[M, K]`` CUDA ``float8_e4m3fn`` or ``uint8`` (arbitrary ``M >= 1``, ``K % 128 == 0``).
      - ``scale_a``: ``[M, K // 128]`` CUDA ``float32``.
      - ``b_fp8``: ``[N, K]`` CUDA ``float8_e4m3fn`` or ``uint8`` (``N % 128 == 0``).
      - ``scale_b``: ``[N // 128, K // 128]`` CUDA ``float32``.
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 128``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``torch.bfloat16`` / ``"bfloat16"`` (default) or ``torch.float32`` / ``"float32"``.
      - ``workspace``: optional pre-allocated ``SplitKWorkspace`` (``torch.Tensor``- or ``sleek.Tensor``-backed)
        reused for zero-allocation scratch in eager and ``CUDAGraph`` inference; ignored under
        ``torch.compile`` / ``FakeTensorMode`` or active autograd where the functional ``custom_op`` runs.
      - ``batch_invariant``: optional per-call override for ``sleek.torch.enable_batch_invariance()``.
    """
    fn = "sleek.torch.splitk_fp8_blockwise_gemm"
    eff_out = _normalize_gemm_out_dtype(out_dtype)
    split_k, mode, eff_bi = resolve_splitk_batch_invariant(
        split_k, mode, batch_invariant=batch_invariant, fn_name=fn
    )
    enc_sk = _encode_split_k(split_k, fn)
    allow_meta = _allow_meta_device()
    _eff_sk, eff_mode = _validate_splitk_fp8_blockwise_gemm(
        a_fp8, scale_a, b_fp8, scale_b, enc_sk, mode, eff_out, allow_meta=allow_meta, check_contiguous=False
    )
    tgt = str(target or "")
    ws_partials: Any = None
    if workspace is not None:
        ws_partials = _validate_splitk_workspace(
            workspace,
            ref=scale_a,
            M=a_fp8.shape[0],
            N=b_fp8.shape[0],
            K=a_fp8.shape[1],
            enc_sk=enc_sk,
            mode=eff_mode,
            out_dtype=eff_out,
            precision="fp8",
            target=tgt,
            allow_meta=allow_meta,
            fn_name=fn,
        )

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b)),
            fn,
        )

    ac = a_fp8.contiguous()
    sac = scale_a.contiguous()
    bc = b_fp8.contiguous()
    sbc = scale_b.contiguous()
    if not allow_meta and not torch.compiler.is_compiling():
        if (int(ac.data_ptr()) % 16) != 0 or (int(bc.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: a_fp8 and b_fp8 pointers must be 16-byte aligned")

    if ws_partials is not None and not allow_meta:
        _check_no_byte_overlap(
            (("workspace.partials", ws_partials),),
            (("a_fp8", ac), ("scale_a", sac), ("b_fp8", bc), ("scale_b", sbc)),
            fn,
        )

    if (
        ws_partials is not None
        and not allow_meta
        and not (torch.is_grad_enabled() and _any_requires_grad(ac, sac, bc, sbc))
    ):
        from ..splitk import splitk_fp8_blockwise_gemm as _core_splitk_fp8_blockwise_gemm

        M_dim, N_dim = int(ac.shape[0]), int(bc.shape[0])
        ws_eff = (
            workspace
            if (workspace is not None and ws_partials is workspace.partials)
            else SplitKWorkspace(
                M=M_dim,
                N=N_dim,
                split_k=int(ws_partials.shape[0]),
                partials=ws_partials,
            )
        )
        eff_dt = torch.bfloat16 if eff_out == "bfloat16" else torch.float32
        out = torch.empty((M_dim, N_dim), dtype=eff_dt, device=sac.device)
        bi_extra = batch_invariant_extra_kwargs(_core_splitk_fp8_blockwise_gemm, eff_bi)
        _core_splitk_fp8_blockwise_gemm(
            ac,
            sac,
            bc,
            sbc,
            split_k=("auto" if enc_sk == -1 else int(enc_sk)),
            mode=eff_mode,
            out_dtype=eff_out,
            out=out,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(ac),
            **bi_extra,
        )
        return out

    _ensure_primitive_custom_ops()
    if batch_invariant is not None and eff_bi != is_batch_invariant_enabled():
        with enable_batch_invariance(eff_bi):
            return torch.ops.sleek.splitk_fp8_blockwise_gemm(ac, sac, bc, sbc, enc_sk, eff_mode, eff_out, tgt)
    return torch.ops.sleek.splitk_fp8_blockwise_gemm(ac, sac, bc, sbc, enc_sk, eff_mode, eff_out, tgt)


def gated_ema_scan(
    x: torch.Tensor,
    p: torch.Tensor,
    *,
    seg_starts: torch.Tensor | None = None,
    doc_id: torch.Tensor | None = None,
    count: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    out: torch.Tensor | None = None,
    final_state_out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Blackwell pure-PTX segmented causal 1st-order gated EMA scan.

    Computes exact FP32 recurrence ``h[b, t, d] = (1 - p) * h_prev + p * x[b, t, d]`` without
    ``log(1 - p)`` or ``exp`` (exact at ``p = 0.0`` and ``p = 1.0``). Safe for ``loss.backward()``,
    ``torch.compile(fullgraph=True)``, and ``torch.cuda.CUDAGraph``.

    Arguments:
      - ``x``: ``[B, T, D]`` (``float32`` or ``bfloat16``) CUDA input sequence.
      - ``p``: ``[B, T]``, ``[B, T, 1]``, or ``[B, T, D]`` (``float32`` or ``bfloat16``) gate.
      - ``seg_starts``: optional ``int32[B, T]`` nonzero segment-reset mask.
      - ``doc_id``: optional ``int32[B, T]`` packed document IDs (``< 0`` masked to 0 + reset).
      - ``count``: optional ``int32[B]`` active prefix length per batch row.
      - ``initial_state``: optional ``float32[B, D]`` initial recurrence state.
      - ``return_final_state``: when ``True``, returns ``(h, final_state)`` with ``float32[B, D]``.
      - ``out`` / ``final_state_out``: optional pre-allocated CUDA buffers for 0-alloc inference /
        ``CUDAGraph`` capture (refused loudly under active autograd).
    """
    fn = "sleek.torch.gated_ema_scan"
    allow_meta = _allow_meta_device()
    _validate_gated_ema_scan(
        x,
        p,
        seg_starts,
        doc_id,
        count,
        initial_state,
        allow_meta=allow_meta,
        check_contiguous=False,
        fn_name=fn,
    )
    want_final = bool(return_final_state) or (final_state_out is not None)
    B, T, D = x.shape

    if out is not None or final_state_out is not None:
        if torch.is_grad_enabled() and _any_requires_grad(
            x, p, seg_starts, doc_id, count, initial_state, out, final_state_out
        ):
            raise RuntimeError(_EMA_OUT_AUTOGRAD_ERR)
        if out is not None:
            _check_cuda_same_device((("x", x), ("out", out)), fn, allow_meta=allow_meta)
            if getattr(out, "_ro", False):
                raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
            if not out.is_contiguous():
                raise ValueError(f"{fn}: out must be contiguous")
            if out.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"{fn}: out must have dtype float32 or bfloat16, got {out.dtype}")
            if len(out.shape) != 3 or out.shape[0] != B or out.shape[1] != T or out.shape[2] != D:
                raise ValueError(f"{fn}: out must have shape {(B, T, D)}, got {tuple(out.shape)}")
        if final_state_out is not None:
            _check_cuda_same_device(
                (("x", x), ("final_state_out", final_state_out)), fn, allow_meta=allow_meta
            )
            if getattr(final_state_out, "_ro", False):
                raise RuntimeError(f"{fn}: final_state_out is read-only and cannot be mutated")
            if not final_state_out.is_contiguous():
                raise ValueError(f"{fn}: final_state_out must be contiguous")
            if final_state_out.dtype != torch.float32:
                raise TypeError(
                    f"{fn}: final_state_out must have dtype float32, got {final_state_out.dtype}"
                )
            if (
                len(final_state_out.shape) != 2
                or final_state_out.shape[0] != B
                or final_state_out.shape[1] != D
            ):
                raise ValueError(
                    f"{fn}: final_state_out must have shape {(B, D)}, got {tuple(final_state_out.shape)}"
                )

    written_outs: list[tuple[str, torch.Tensor]] = []
    if out is not None:
        written_outs.append(("out", out))
    if final_state_out is not None:
        written_outs.append(("final_state_out", final_state_out))

    if written_outs and not allow_meta:
        if len(written_outs) == 2:
            _check_no_byte_overlap((written_outs[0],), (written_outs[1],), fn)
        _check_no_byte_overlap(
            tuple(written_outs),
            (
                ("x", x),
                ("p", p),
                ("seg_starts", seg_starts),
                ("doc_id", doc_id),
                ("count", count),
                ("initial_state", initial_state),
            ),
            fn,
        )

    xc = x.contiguous()
    pc = p.contiguous()
    segc = seg_starts.contiguous() if seg_starts is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    cntc = count.contiguous() if count is not None else None
    initc = initial_state.contiguous() if initial_state is not None else None
    tgt = str(target or "")

    if written_outs and not allow_meta:
        _check_no_byte_overlap(
            tuple(written_outs),
            (
                ("x", xc),
                ("p", pc),
                ("seg_starts", segc),
                ("doc_id", docc),
                ("count", cntc),
                ("initial_state", initc),
            ),
            fn,
        )
        from ..algorithms._ema import gated_ema_scan as _core_gated_ema_scan

        res = _core_gated_ema_scan(
            xc,
            pc,
            seg_starts=segc,
            doc_id=docc,
            count=cntc,
            initial_state=initc,
            return_final_state=want_final,
            out=out,
            final_state_out=final_state_out,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return res

    _ensure_primitive_custom_ops()
    if want_final:
        h_res, fin_res = torch.ops.sleek.gated_ema_scan_states(xc, pc, segc, docc, cntc, initc, tgt)
        if out is not None:
            out.copy_(h_res if out.dtype == h_res.dtype else h_res.to(out.dtype))
            h_res = out
        if final_state_out is not None:
            final_state_out.copy_(fin_res)
            fin_res = final_state_out
        return h_res, fin_res
    h_res = torch.ops.sleek.gated_ema_scan(xc, pc, segc, docc, cntc, initc, tgt)
    if out is not None:
        out.copy_(h_res if out.dtype == h_res.dtype else h_res.to(out.dtype))
        return out
    return h_res


def gated_ema_scan_bwd(
    dh: torch.Tensor,
    x: torch.Tensor,
    p: torch.Tensor,
    h: torch.Tensor,
    *,
    seg_starts: torch.Tensor | None = None,
    doc_id: torch.Tensor | None = None,
    count: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    dx: torch.Tensor | None = None,
    dp: torch.Tensor | None = None,
    d_initial_state: torch.Tensor | None = None,
    workspace: EMABwdWorkspace | None = None,
    bwd_workspace: EMABwdWorkspace | None = None,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Deterministic pure-PTX reverse-scan backward for ``gated_ema_scan``.

    Matches core ``sleek.algorithms._ema.gated_ema_scan_bwd(dh, x, p, h, ...)`` and returns
    ``(dx, dp, d_initial_state)`` where ``d_initial_state`` is ``float32[B, D]`` when
    ``initial_state`` or ``d_initial_state`` is provided, else ``None``. Accepts either
    ``workspace=`` or ``bwd_workspace=`` for an optional pre-allocated ``EMABwdWorkspace``
    (zero-alloc ``CUDAGraph`` scalar-gate reduction; ignored under ``torch.compile`` or active
    autograd on inputs).
    """
    fn = "sleek.torch.gated_ema_scan_bwd"
    if workspace is not None and bwd_workspace is not None and workspace is not bwd_workspace:
        raise ValueError(
            f"{fn}: specify at most one of workspace or bwd_workspace (got two distinct instances)"
        )
    eff_ws_obj = bwd_workspace if bwd_workspace is not None else workspace

    allow_meta = _allow_meta_device()
    _validate_gated_ema_scan_bwd(
        dh,
        x,
        p,
        h,
        seg_starts,
        doc_id,
        count,
        initial_state,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    B, T, D = x.shape

    ws_buf: Any = None
    if eff_ws_obj is not None:
        ws_buf = _validate_ema_bwd_workspace(eff_ws_obj, x, allow_meta=allow_meta, fn_name=fn)

    has_explicit_out = (dx is not None) or (dp is not None) or (d_initial_state is not None)
    if has_explicit_out:
        if torch.is_grad_enabled() and _any_requires_grad(
            dh, x, p, h, seg_starts, doc_id, count, initial_state, dx, dp, d_initial_state
        ):
            raise RuntimeError(_EMA_BWD_OUT_AUTOGRAD_ERR)
        if dx is not None:
            _check_cuda_same_device((("x", x), ("dx", dx)), fn, allow_meta=allow_meta)
            if getattr(dx, "_ro", False):
                raise RuntimeError(f"{fn}: dx is read-only and cannot be mutated")
            if not dx.is_contiguous():
                raise ValueError(f"{fn}: dx must be contiguous")
            if dx.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"{fn}: dx must have dtype float32 or bfloat16, got {dx.dtype}")
            if len(dx.shape) != 3 or dx.shape[0] != B or dx.shape[1] != T or dx.shape[2] != D:
                raise ValueError(f"{fn}: dx must have shape {(B, T, D)}, got {tuple(dx.shape)}")
        if dp is not None:
            _check_cuda_same_device((("x", x), ("dp", dp)), fn, allow_meta=allow_meta)
            if getattr(dp, "_ro", False):
                raise RuntimeError(f"{fn}: dp is read-only and cannot be mutated")
            if not dp.is_contiguous():
                raise ValueError(f"{fn}: dp must be contiguous")
            if dp.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"{fn}: dp must have dtype float32 or bfloat16, got {dp.dtype}")
            if len(dp.shape) != len(p.shape) or any(
                a != b for a, b in zip(dp.shape, p.shape, strict=True)
            ):
                raise ValueError(f"{fn}: dp must have shape {tuple(p.shape)}, got {tuple(dp.shape)}")
        if d_initial_state is not None:
            _check_cuda_same_device(
                (("x", x), ("d_initial_state", d_initial_state)), fn, allow_meta=allow_meta
            )
            if getattr(d_initial_state, "_ro", False):
                raise RuntimeError(f"{fn}: d_initial_state is read-only and cannot be mutated")
            if not d_initial_state.is_contiguous():
                raise ValueError(f"{fn}: d_initial_state must be contiguous")
            if d_initial_state.dtype != torch.float32:
                raise TypeError(
                    f"{fn}: d_initial_state must have dtype float32, got {d_initial_state.dtype}"
                )
            if (
                len(d_initial_state.shape) != 2
                or d_initial_state.shape[0] != B
                or d_initial_state.shape[1] != D
            ):
                raise ValueError(
                    f"{fn}: d_initial_state must have shape {(B, D)}, got {tuple(d_initial_state.shape)}"
                )

    written: list[tuple[str, Any]] = []
    if dx is not None:
        written.append(("dx", dx))
    if dp is not None:
        written.append(("dp", dp))
    if d_initial_state is not None:
        written.append(("d_initial_state", d_initial_state))
    if ws_buf is not None:
        written.append(("workspace.dp_scratch", ws_buf))

    if written and not allow_meta:
        for i in range(len(written)):
            wn1, wb1 = written[i]
            s1, e1 = _tensor_storage_byte_range(wb1)
            if s1 == e1:
                continue
            for j in range(i + 1, len(written)):
                wn2, wb2 = written[j]
                s2, e2 = _tensor_storage_byte_range(wb2)
                if s2 == e2:
                    continue
                if s1 < e2 and s2 < e1:
                    raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        _check_no_byte_overlap(
            tuple(written),
            (
                ("dh", dh),
                ("x", x),
                ("p", p),
                ("h", h),
                ("seg_starts", seg_starts),
                ("doc_id", doc_id),
                ("count", count),
                ("initial_state", initial_state),
            ),
            fn,
        )

    dhc = dh.contiguous()
    xc = x.contiguous()
    pc = p.contiguous()
    hc = h.contiguous()
    segc = seg_starts.contiguous() if seg_starts is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    cntc = count.contiguous() if count is not None else None
    initc = initial_state.contiguous() if initial_state is not None else None
    tgt = str(target or "")

    if written and not allow_meta:
        _check_no_byte_overlap(
            tuple(written),
            (
                ("dh", dhc),
                ("x", xc),
                ("p", pc),
                ("h", hc),
                ("seg_starts", segc),
                ("doc_id", docc),
                ("count", cntc),
                ("initial_state", initc),
            ),
            fn,
        )

    if (
        (ws_buf is not None or has_explicit_out)
        and not allow_meta
        and not (
            torch.is_grad_enabled()
            and _any_requires_grad(dhc, xc, pc, hc, segc, docc, cntc, initc)
        )
    ):
        from ..algorithms._ema import gated_ema_scan_bwd as _core_gated_ema_scan_bwd

        ws_eff = (
            eff_ws_obj
            if (eff_ws_obj is not None and ws_buf is eff_ws_obj.dp_scratch)
            else (
                EMABwdWorkspace(
                    batch_size=int(xc.shape[0]),
                    seq_len=int(xc.shape[1]),
                    hidden_dim=int(xc.shape[2]),
                    dp_scratch=ws_buf,
                )
                if ws_buf is not None
                else None
            )
        )
        dx_r, dp_r, dinit_r = _core_gated_ema_scan_bwd(
            dhc,
            xc,
            pc,
            hc,
            seg_starts=segc,
            doc_id=docc,
            count=cntc,
            initial_state=initc,
            dx=dx,
            dp=dp,
            d_initial_state=d_initial_state,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return (
            _wrap_sleek_or_torch(dx_r),
            _wrap_sleek_or_torch(dp_r),
            _wrap_sleek_or_torch(dinit_r),
        )

    _ensure_primitive_custom_ops()
    eff_init = (
        initc
        if initc is not None
        else (
            torch.zeros((B, D), dtype=torch.float32, device=xc.device)
            if d_initial_state is not None
            else None
        )
    )
    dx_out, dp_out, dinit_out = torch.ops.sleek.gated_ema_scan_bwd(
        dhc, xc, pc, hc, segc, docc, cntc, eff_init, tgt
    )
    if dx is not None:
        dx.copy_(dx_out if dx.dtype == dx_out.dtype else dx_out.to(dx.dtype))
        dx_out = dx
    if dp is not None:
        dp.copy_(dp_out if dp.dtype == dp_out.dtype else dp_out.to(dp.dtype))
        dp_out = dp
    if d_initial_state is not None:
        d_initial_state.copy_(dinit_out)
        return dx_out, dp_out, d_initial_state
    return dx_out, dp_out, (dinit_out if initc is not None else None)


def gated_ema_step(
    state: torch.Tensor,
    x_t: torch.Tensor,
    p_t: torch.Tensor,
    *,
    reset_flag: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Single-token O(1) gated EMA decode step mutating FP32 ``state[B, D]`` IN-PLACE.

    Forward/inference-only in-place primitive (refuses autograd loudly; wrap in ``torch.no_grad()``
    or a custom ``torch.autograd.Function``). Safe for ``torch.compile(fullgraph=True)`` and
    ``torch.cuda.CUDAGraph`` capture/replay with zero dynamic allocations.
    """
    fn = "sleek.torch.gated_ema_step"
    if torch.is_grad_enabled() and _any_requires_grad(state, x_t, p_t, reset_flag, out):
        raise RuntimeError(_EMA_STEP_AUTOGRAD_ERR)
    allow_meta = _allow_meta_device()
    _validate_gated_ema_step(
        state,
        x_t,
        p_t,
        reset_flag,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    B, D = state.shape
    if out is not None:
        _check_cuda_same_device((("state", state), ("out", out)), fn, allow_meta=allow_meta)
        if getattr(out, "_ro", False):
            raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
        if not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if out.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: out must have dtype float32 or bfloat16, got {out.dtype}")
        if len(out.shape) != 2 or out.shape[0] != B or out.shape[1] != D:
            raise ValueError(f"{fn}: out must have shape {(B, D)}, got {tuple(out.shape)}")

    if not allow_meta:
        _check_no_byte_overlap(
            (("state", state),),
            (("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag)),
                fn,
            )
            if not _is_exact_same_torch_buffer(out, state):
                _check_no_byte_overlap((("out", out),), (("state", state),), fn)

    xc = x_t.contiguous()
    pc = p_t.contiguous()
    rstc = reset_flag.contiguous() if reset_flag is not None else None
    tgt = str(target or "")

    if not allow_meta:
        _check_no_byte_overlap(
            (("state", state),),
            (("x_t", xc), ("p_t", pc), ("reset_flag", rstc)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("x_t", xc), ("p_t", pc), ("reset_flag", rstc)),
                fn,
            )

    if out is None or (allow_meta and out is state) or (
        not allow_meta and _is_exact_same_torch_buffer(out, state)
    ):
        _ensure_primitive_custom_ops()
        torch.ops.sleek.gated_ema_step(state, xc, pc, rstc, tgt)
        return state if out is None else out

    if not allow_meta:
        from ..algorithms._ema import gated_ema_step as _core_gated_ema_step

        _core_gated_ema_step(
            state,
            xc,
            pc,
            reset_flag=rstc,
            out=out,
            target=tgt or None,
            stream=_resolve_torch_stream(state),
        )
        return out

    _ensure_primitive_custom_ops()
    torch.ops.sleek.gated_ema_step(state, xc, pc, rstc, tgt)
    out.copy_(state if out.dtype == torch.float32 else state.to(out.dtype))
    return out


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    silu: bool = True,
    doc_id: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Differentiable Blackwell pure-PTX channel-last ``[B, T, D]`` causal depthwise 1-D convolution.

    Supports ``K in {2, 3, 4}``, ``float32`` / ``bfloat16`` inputs, optional fused SiLU, and
    optional ``doc_id: int32[B, T]`` document isolation (``< 0`` masked to 0). Safe for
    ``loss.backward()``, ``torch.compile(fullgraph=True)``, and ``torch.cuda.CUDAGraph``.
    """
    fn = "sleek.torch.causal_conv1d"
    allow_meta = _allow_meta_device()
    _validate_causal_conv1d(
        x,
        weight,
        bias,
        doc_id,
        allow_meta=allow_meta,
        check_contiguous=False,
        fn_name=fn,
    )
    B, T, D = x.shape

    if out is not None:
        if torch.is_grad_enabled() and _any_requires_grad(x, weight, bias, doc_id, out):
            raise RuntimeError(_CONV1D_OUT_AUTOGRAD_ERR)
        _check_cuda_same_device((("x", x), ("out", out)), fn, allow_meta=allow_meta)
        if getattr(out, "_ro", False):
            raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
        if not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if out.dtype != x.dtype:
            raise TypeError(f"{fn}: out must have dtype matching x ({x.dtype}), got {out.dtype}")
        if len(out.shape) != 3 or out.shape[0] != B or out.shape[1] != T or out.shape[2] != D:
            raise ValueError(f"{fn}: out must have shape {(B, T, D)}, got {tuple(out.shape)}")
        if not allow_meta:
            _check_no_byte_overlap(
                (("out", out),),
                (("x", x), ("weight", weight), ("bias", bias), ("doc_id", doc_id)),
                fn,
            )

    xc = x.contiguous()
    wc = weight.contiguous()
    bc = bias.contiguous() if bias is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    tgt = str(target or "")

    if out is not None:
        if not allow_meta:
            _check_no_byte_overlap(
                (("out", out),),
                (("x", xc), ("weight", wc), ("bias", bc), ("doc_id", docc)),
                fn,
            )
            from ..ssm._conv1d import causal_conv1d as _core_causal_conv1d

            _core_causal_conv1d(
                xc,
                wc,
                bc,
                silu=bool(silu),
                doc_id=docc,
                out=out,
                target=tgt or None,
                stream=_resolve_torch_stream(xc),
            )
            return out
        _ensure_primitive_custom_ops()
        res = torch.ops.sleek.causal_conv1d(xc, wc, bc, bool(silu), docc, tgt)
        out.copy_(res)
        return out

    _ensure_primitive_custom_ops()
    return torch.ops.sleek.causal_conv1d(xc, wc, bc, bool(silu), docc, tgt)


def causal_conv1d_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    silu: bool = True,
    doc_id: torch.Tensor | None = None,
    bwd_workspace: Conv1dBwdWorkspace | None = None,
    target: str | None = None,
) -> dict[str, torch.Tensor | None]:
    """Deterministic pure-PTX analytic backward for ``causal_conv1d``.

    Returns ``{"dx": dx, "dw": dw, "dbias": dbias}`` matching core ``sleek.ssm._conv1d.causal_conv1d_bwd``
    (``dbias`` is ``None`` when ``bias is None``). Supports optional pre-allocated
    ``Conv1dBwdWorkspace`` for 0-alloc eager & ``CUDAGraph`` execution (ignored under
    ``torch.compile`` / ``FakeTensorMode`` or active autograd on inputs, where the functional
    ``custom_op`` allocates FP32 ``dw``/``dbias``).
    """
    fn = "sleek.torch.causal_conv1d_bwd"
    allow_meta = _allow_meta_device()
    _validate_causal_conv1d_bwd(
        dy,
        x,
        weight,
        bias,
        doc_id,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    bws_bufs: list[tuple[str, Any]] | None = None
    if bwd_workspace is not None:
        bws_bufs = _validate_conv1d_bwd_workspace(
            bwd_workspace,
            x,
            weight,
            has_bias=(bias is not None),
            allow_meta=allow_meta,
        )

    if bws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            tuple(bws_bufs),
            (("dy", dy), ("x", x), ("weight", weight), ("bias", bias), ("doc_id", doc_id)),
            fn,
        )

    dyc = dy.contiguous()
    xc = x.contiguous()
    wc = weight.contiguous()
    bc = bias.contiguous() if bias is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    tgt = str(target or "")

    if bws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            tuple(bws_bufs),
            (("dy", dyc), ("x", xc), ("weight", wc), ("bias", bc), ("doc_id", docc)),
            fn,
        )

    if (
        bws_bufs is not None
        and not allow_meta
        and not (torch.is_grad_enabled() and _any_requires_grad(dyc, xc, wc, bc, docc))
    ):
        from ..ssm._conv1d import causal_conv1d_bwd as _core_causal_conv1d_bwd

        raw_res = _core_causal_conv1d_bwd(
            dyc,
            xc,
            wc,
            bc,
            silu=bool(silu),
            doc_id=docc,
            bwd_workspace=bwd_workspace,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return {k: _wrap_sleek_or_torch(v) for k, v in raw_res.items()}

    _ensure_primitive_custom_ops()
    dx, dw, dbias_out = torch.ops.sleek.causal_conv1d_bwd(
        dyc, xc, wc, bc, bool(silu), docc, tgt
    )
    return {
        "dx": dx,
        "dw": dw,
        "dbias": dbias_out if bc is not None else None,
    }


def causal_conv1d_step(
    x_t: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    silu: bool = True,
    reset_flag: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Single-token O(1) causal depthwise 1-D conv decode mutating ``conv_state[B, K-1, D]`` IN-PLACE.

    Forward/inference-only in-place primitive (refuses autograd loudly; wrap in ``torch.no_grad()``
    or a custom ``torch.autograd.Function``). Safe for ``torch.compile(fullgraph=True)`` and
    ``torch.cuda.CUDAGraph`` capture/replay.
    """
    fn = "sleek.torch.causal_conv1d_step"
    if torch.is_grad_enabled() and _any_requires_grad(x_t, weight, conv_state, bias, reset_flag, out):
        raise RuntimeError(_CONV1D_STEP_AUTOGRAD_ERR)
    allow_meta = _allow_meta_device()
    _validate_causal_conv1d_step(
        x_t,
        weight,
        conv_state,
        bias,
        reset_flag,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    B, D = x_t.shape
    if out is not None:
        _check_cuda_same_device((("x_t", x_t), ("out", out)), fn, allow_meta=allow_meta)
        if getattr(out, "_ro", False):
            raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
        if not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if out.dtype != x_t.dtype:
            raise TypeError(f"{fn}: out must have dtype matching x_t ({x_t.dtype}), got {out.dtype}")
        if len(out.shape) != 2 or out.shape[0] != B or out.shape[1] != D:
            raise ValueError(f"{fn}: out must have shape {(B, D)}, got {tuple(out.shape)}")

    if not allow_meta:
        _check_no_byte_overlap(
            (("conv_state", conv_state),),
            (("x_t", x_t), ("weight", weight), ("bias", bias), ("reset_flag", reset_flag)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("conv_state", conv_state), ("weight", weight), ("bias", bias), ("reset_flag", reset_flag)),
                fn,
            )
            if not _is_exact_same_torch_buffer(out, x_t):
                _check_no_byte_overlap((("out", out),), (("x_t", x_t),), fn)

    xc = x_t.contiguous()
    wc = weight.contiguous()
    bc = bias.contiguous() if bias is not None else None
    rstc = reset_flag.contiguous() if reset_flag is not None else None
    tgt = str(target or "")

    if not allow_meta:
        _check_no_byte_overlap(
            (("conv_state", conv_state),),
            (("x_t", xc), ("weight", wc), ("bias", bc), ("reset_flag", rstc)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("conv_state", conv_state), ("weight", wc), ("bias", bc), ("reset_flag", rstc)),
                fn,
            )
            if not _is_exact_same_torch_buffer(out, xc):
                _check_no_byte_overlap((("out", out),), (("x_t", xc),), fn)

    if out is not None:
        if not allow_meta:
            from ..ssm._conv1d import causal_conv1d_step as _core_causal_conv1d_step

            _core_causal_conv1d_step(
                xc,
                wc,
                conv_state,
                bias=bc,
                silu=bool(silu),
                reset_flag=rstc,
                out=out,
                target=tgt or None,
                stream=_resolve_torch_stream(xc),
            )
            return out
        _ensure_primitive_custom_ops()
        res = torch.ops.sleek.causal_conv1d_step(xc, wc, conv_state, bc, bool(silu), rstc, tgt)
        out.copy_(res)
        return out

    _ensure_primitive_custom_ops()
    return torch.ops.sleek.causal_conv1d_step(xc, wc, conv_state, bc, bool(silu), rstc, tgt)


__all__ = [
    "MLACache",
    "mla_paged_decode",
    "SSDWorkspace",
    "SSDBwdWorkspace",
    "mamba2_ssd_chunk_scan",
    "mamba2_ssd_chunk_scan_bwd",
    "mamba2_ssd_step",
    "EMABwdWorkspace",
    "gated_ema_scan",
    "gated_ema_scan_bwd",
    "gated_ema_step",
    "Conv1dBwdWorkspace",
    "causal_conv1d",
    "causal_conv1d_bwd",
    "causal_conv1d_step",
    "SplitKWorkspace",
    "choose_split_k",
    "splitk_bf16_gemm",
    "splitk_fp8_blockwise_gemm",
    "quantize_fp8_1x128",
    "quantize_fp8_128x128",
    "fp8_blockwise_gemm",
    "fp8_blockwise_grouped_gemm",
    "pack_w4_groupwise",
    "w4a16_linear",
    "tma_reduce_add_rows",
]
