# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Mamba-2 Structured State Space Duality (SSD) Chunk-Scan & Recurrent Decode.

Implements exact Mamba-2 SSD chunked prefill and single-token recurrent decode in pure PTX 8.8+
with ``0 B`` local-memory stack spills and ``sleek_ptx.fence_lint`` compliance across
``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``:

  - ``SSDWorkspace``: pre-allocated 4-buffer FP32 workspace (``dt_eff``, ``dA_cumsum``,
    ``chunk_states``, ``cb``) enabling zero-allocation, zero-host-sync ``CUDAGraph`` capture and
    replay of ``mamba2_ssd_chunk_scan``.
  - ``mamba2_ssd_chunk_scan(...)``: exact 4-stage Blackwell Tensor-Core
    (``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32``) Mamba-2 SSD chunked scan supporting
    arbitrary ``B >= 1``, arbitrary ``T >= 1`` (exact non-multiple-of-``chunk_size`` boundary
    handling), ``H % G == 0``, ``P in {32, 64, 128}``, ``N in {16, 32, 64, 128}``,
    ``chunk_size in {32, 64}``, ``dt``/``D``/``dt_bias`` in FP32 or BF16, numerically stable
    ``dt_softplus``, ``dt_limit``, optional ``D`` skip connection, optional ``z`` SiLU gate,
    optional ``initial_states``, and optional ``return_final_states``.
  - ``mamba2_ssd_step(...)``: single-kernel fused recurrent decode updating FP32
    ``state: [B, H, P, N]`` in-place and producing BF16 ``out: [B, H, P]`` with 0 dynamic
    allocations (when ``out`` is provided), 0-bit determinism, and full ``CUDAGraph`` capture.
  - ``mamba2_ssd_reference_f64(...)``: independent pure-NumPy ``float64`` unchunked sequential
    recurrence oracle verifying both ``mamba2_ssd_chunk_scan`` and ``mamba2_ssd_step``.
"""
from __future__ import annotations

import contextlib
import math
import sys
from typing import Any

import numpy as np

from .. import _capture, cuda
from .._errors import CaptureError
from .._hosted_launch import _is_foreign_cuda_tensor
from ..ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "SSDWorkspace",
    "mamba2_ssd_chunk_scan",
    "mamba2_ssd_reference_f64",
    "mamba2_ssd_step",
    "ssd_chunk_cb_ptx",
    "ssd_chunk_cumsum_ptx",
    "ssd_chunk_scan_output_ptx",
    "ssd_chunk_state_ptx",
    "ssd_state_passing_ptx",
    "ssd_step_ptx",
]

_LOG2E_HEX = "0f3FB8AA3B"  # 1.4426950408889634
_LN2_HEX = "0f3F317218"  # 0.6931471805599453
_SP_HI_HEX = "0f41A00000"  # 20.0
_SP_LO_HEX = "0fC0800000"  # -4.0
_NEG_HALF_HEX = "0fBF000000"  # -0.5
_THIRD_HEX = "0f3EAAAAAB"  # 0.33333334

_VALID_CHUNK_SIZES = (32, 64)
_VALID_HEADDIMS = (32, 64, 128)
_VALID_DSTATES = (16, 32, 64, 128)
_FP32_OR_BF16 = ("float32", "bfloat16")
_MAX_GRID_X = (1 << 31) - 1
_MAX_SEQ_LEN = (1 << 31) - 64


def _ptx_version(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _validate_target(target: str) -> str:
    tgt = str(target).strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _require_int_dim(val: Any, name: str, fn_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{fn_name}: {name} must be an integer, got {type(val).__name__} ({val!r})")
    return int(val)


def _validate_chunk_size(chunk_size: int, fn_name: str) -> int:
    q = _require_int_dim(chunk_size, "chunk_size", fn_name)
    if q not in _VALID_CHUNK_SIZES:
        raise ValueError(f"{fn_name}: chunk_size must be in {_VALID_CHUNK_SIZES}, got {chunk_size!r}")
    return q


def _validate_headdim(headdim: int, fn_name: str) -> int:
    p = _require_int_dim(headdim, "headdim", fn_name)
    if p not in _VALID_HEADDIMS:
        raise ValueError(f"{fn_name}: headdim must be in {_VALID_HEADDIMS}, got {headdim!r}")
    return p


def _validate_dstate(dstate: int, fn_name: str) -> int:
    n = _require_int_dim(dstate, "dstate", fn_name)
    if n not in _VALID_DSTATES:
        raise ValueError(f"{fn_name}: dstate must be in {_VALID_DSTATES}, got {dstate!r}")
    return n


def _validate_grid_x(grid_x: int, stage: str, fn_name: str) -> None:
    if grid_x <= 0 or grid_x > _MAX_GRID_X:
        raise ValueError(
            f"{fn_name}: {stage} launch gridDim.x={grid_x} exceeds CUDA limit {_MAX_GRID_X}"
        )


def _validate_f32_or_bf16(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{fn_name}: {name} must be float32 or bfloat16, got {norm}")
    return norm


def _validate_dt_limit(dt_limit: Any, fn_name: str) -> tuple[float, float, bool]:
    if not isinstance(dt_limit, (tuple, list)) or len(dt_limit) != 2:
        raise ValueError(f"{fn_name}: dt_limit must be a 2-tuple (lo, hi), got {dt_limit!r}")
    lo = float(dt_limit[0])
    hi = float(dt_limit[1])
    if math.isnan(lo) or math.isnan(hi) or lo > hi:
        raise ValueError(f"{fn_name}: dt_limit must satisfy lo <= hi with no NaNs, got {(lo, hi)!r}")
    if math.isinf(lo) and lo > 0.0:
        raise ValueError(f"{fn_name}: dt_limit lower bound cannot be +inf, got {(lo, hi)!r}")
    if math.isinf(hi) and hi < 0.0:
        raise ValueError(f"{fn_name}: dt_limit upper bound cannot be -inf, got {(lo, hi)!r}")
    with np.errstate(over="ignore"):
        lo_f32 = float(np.float32(lo))
        hi_f32 = float(np.float32(hi))
    if (math.isinf(lo_f32) and not math.isinf(lo)) or (math.isinf(hi_f32) and not math.isinf(hi)):
        raise ValueError(
            f"{fn_name}: finite dt_limit bounds overflow float32 range, got {(lo, hi)!r}"
        )
    if (math.isinf(lo_f32) and lo_f32 > 0.0) or (math.isinf(hi_f32) and hi_f32 < 0.0):
        raise ValueError(f"{fn_name}: dt_limit bounds out of range in float32, got {(lo, hi)!r}")
    has_limit = (lo != 0.0) or (hi != float("inf"))
    return lo, hi, has_limit


def _cuda_device_index(t: Any) -> int:
    dev = getattr(t, "device", None)
    is_cuda_attr = getattr(t, "is_cuda", None)
    if is_cuda_attr is False:
        raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
    dev_type = getattr(dev, "type", None)
    if dev_type is not None:
        if dev_type != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        idx = getattr(dev, "index", None)
        if idx is not None:
            return int(idx)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if isinstance(dev, str):
        prefix, sep, idx_s = dev.strip().partition(":")
        if prefix != "cuda":
            raise TypeError(f"tensor must live on CUDA, got device={dev!r}")
        if sep and idx_s:
            return int(idx_s)
        return int(cuda.current_device()) if cuda.is_available() else 0
    if is_cuda_attr is True:
        return int(cuda.current_device()) if cuda.is_available() else 0
    raise TypeError(f"tensor must live on CUDA, got device={dev!r}")


def _check_primary_cuda_device(dev_idx: int, fn_name: str) -> None:
    if cuda.is_available():
        cur_dev = int(cuda.current_device())
        if dev_idx != cur_dev:
            raise ValueError(
                f"{fn_name}: tensors live on cuda:{dev_idx}, "
                f"but Sleek's active primary CUDA device is cuda:{cur_dev}"
            )


def _check_same_cuda_device(items: tuple[tuple[str, Any], ...] | list[tuple[str, Any]], fn_name: str) -> int:
    ref_name: str | None = None
    ref_idx: int | None = None
    for name, t in items:
        if t is None:
            continue
        idx = _cuda_device_index(t)
        if ref_idx is None:
            ref_name = name
            ref_idx = idx
        elif idx != ref_idx:
            raise ValueError(
                f"{fn_name}: all CUDA tensors must live on the same device "
                f"({ref_name} is on cuda:{ref_idx}, {name} is on cuda:{idx})"
            )
    return 0 if ref_idx is None else ref_idx


def _tensor_byte_range(t: Any) -> tuple[int, int]:
    nbytes = int(t.numel()) * int(t.element_size())
    if nbytes <= 0:
        return (0, 0)
    start = int(t.data_ptr())
    return (start, start + nbytes)


def _ranges_overlap(a: Any, b: Any) -> bool:
    a0, a1 = _tensor_byte_range(a)
    b0, b1 = _tensor_byte_range(b)
    if a0 == a1 or b0 == b1:
        return False
    return a0 < b1 and b0 < a1


def _is_exact_same_buffer(a: Any, b: Any) -> bool:
    return (
        int(a.data_ptr()) == int(b.data_ptr())
        and tuple(int(v) for v in a.shape) == tuple(int(v) for v in b.shape)
        and dtype_name(a) == dtype_name(b)
    )


def _check_writable(name: str, t: Any, fn_name: str) -> None:
    if getattr(t, "_ro", False):
        raise RuntimeError(f"{fn_name}: {name} is read-only and cannot be mutated")


def _bump_version(t: Any) -> None:
    base = getattr(t, "_base", None)
    if base is not None and isinstance(getattr(base, "version", None), int):
        base.version += 1


def _check_cuda_tensor(name: str, t: Any, want_dts: tuple[str, ...], fn_name: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = dtype_name(t)
    if got_dt not in want_dts:
        raise TypeError(f"{fn_name}: {name} must have dtype in {want_dts}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")
    return got_dt


def _pick_stream_ref(items: list[tuple[str, Any]]) -> Any:
    """Choose a consistent stream/allocation reference tensor, preferring foreign CUDA tensors if present."""
    for _, t in items:
        if t is not None and _is_foreign_cuda_tensor(t):
            return t
    for _, t in items:
        if t is not None:
            return t
    return None


@contextlib.contextmanager
def _allocation_stream(alloc_ref: Any, eff_stream: cuda.Stream | None):
    """Bind stream-ordered CUDA allocation to ``eff_stream`` (Sleek or foreign ``torch``) without importing torch."""
    if eff_stream is None:
        yield None
        return
    if _is_foreign_cuda_tensor(alloc_ref):
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None:
            raw_h = int(eff_stream.cuda_stream)
            dev = getattr(alloc_ref, "device", None)
            ext = (
                torch_mod.cuda.ExternalStream(raw_h, device=dev)
                if raw_h != 0
                else torch_mod.cuda.default_stream(dev)
            )
            with torch_mod.cuda.stream(ext):
                yield ext
            return
        yield None
        return
    with cuda.stream(eff_stream):
        yield None


def _record_foreign_stream(buf: Any, foreign_ext: Any) -> None:
    if foreign_ext is not None and buf is not None and hasattr(buf, "record_stream"):
        buf.record_stream(foreign_ext)


def _resolve_consistent_stream(stream_ref: Any, stream: Any) -> cuda.Stream | None:
    """Resolve a single concrete CUstream handle shared by allocations and every kernel stage."""
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    if eff_stream is None and cuda.is_available():
        has_foreign = stream_ref is not None and _is_foreign_cuda_tensor(stream_ref)
        if has_foreign or int(cuda.current_stream_handle()) != 0:
            eff_stream = cuda.current_stream() if stream is None else cuda.default_stream()
    return eff_stream


def _emit_softplus_f32(val_reg: str) -> list[str]:
    """Emit branchless, overflow-free, NaN-preserving FP32 softplus(x) = ln(1 + exp(x)) into ``val_reg``.

    Uses:
      - ``x > 20`` or ``isnan(x)`` (via unordered ``setp.gtu.f32``) -> ``x``
        (exact in FP32, prevents exp overflow for arbitrarily large ``x``, preserves ``NaN`` and ``+inf``)
      - ``x < -4`` -> ``e * (1 + e * (-0.5 + e / 3))`` (avoids ``lg2(1 + tiny)`` precision loss; ``-inf -> 0.0``)
      - ``-4 <= x <= 20`` -> ``ln(2) * lg2(1 + exp(x))``
    Clobbers ``%f_sp_c``, ``%f_sp_e``, ``%f_sp_t``, ``%f_sp_l``, ``%p_sp_hi``, ``%p_sp_lo``.
    """
    return [
        f"    setp.gtu.f32 %p_sp_hi, {val_reg}, {_SP_HI_HEX};",
        f"    setp.lt.f32 %p_sp_lo, {val_reg}, {_SP_LO_HEX};",
        f"    min.f32 %f_sp_c, {val_reg}, {_SP_HI_HEX};",
        f"    mul.f32 %f_sp_e, %f_sp_c, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_sp_e, %f_sp_e;",
        # Small-e branch: e * (1 + e * (-0.5 + e/3))
        f"    fma.rn.f32 %f_sp_t, %f_sp_e, {_THIRD_HEX}, {_NEG_HALF_HEX};",
        "    fma.rn.f32 %f_sp_t, %f_sp_e, %f_sp_t, 0f3F800000;",
        "    mul.f32 %f_sp_t, %f_sp_e, %f_sp_t;",
        # Mid branch: ln(2) * lg2(1 + e)
        "    add.f32 %f_sp_l, %f_sp_e, 0f3F800000;",
        "    lg2.approx.ftz.f32 %f_sp_l, %f_sp_l;",
        f"    mul.f32 %f_sp_l, %f_sp_l, {_LN2_HEX};",
        "    selp.f32 %f_sp_l, %f_sp_t, %f_sp_l, %p_sp_lo;",
        f"    selp.f32 {val_reg}, {val_reg}, %f_sp_l, %p_sp_hi;",
    ]


def _emit_silu_f32(dst_reg: str, z_reg: str) -> list[str]:
    """Emit overflow-free, ``±inf``/``NaN``-exact FP32 ``silu(z) = z / (1 + exp(-z))`` into ``dst_reg``.

    Returns ``+inf`` for ``+inf``, ``0.0`` for ``-inf`` (avoiding ``-inf / +inf -> NaN``), and preserves ``NaN``.
    Clobbers ``%f_sz0``, ``%f_sz1``, ``%p_sz``.
    """
    return [
        f"    setp.eq.f32 %p_sz, {z_reg}, 0fFF800000;",
        f"    neg.f32 %f_sz0, {z_reg};",
        f"    mul.f32 %f_sz0, %f_sz0, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_sz0, %f_sz0;",
        "    add.f32 %f_sz1, %f_sz0, 0f3F800000;",
        f"    div.rn.f32 {dst_reg}, {z_reg}, %f_sz1;",
        f"    selp.f32 {dst_reg}, 0f00000000, {dst_reg}, %p_sz;",
    ]


def _emit_load_scalar_f32(dst_reg: str, ptr_reg: str, dt: str, h_reg: str = "%h_tmp") -> list[str]:
    if dt == "float32":
        return [f"    ld.global.f32 {dst_reg}, [{ptr_reg}];"]
    return [
        f"    ld.global.u16 {h_reg}, [{ptr_reg}];",
        f"    cvt.f32.bf16 {dst_reg}, {h_reg};",
    ]


def _elem_shift(dt: str) -> int:
    return 2 if dt == "float32" else 1


# ---------------------------------------------------------------------------
# 1. Pure-PTX 8.8+ Zero-Spill Kernel Emitters (sm_120a / sm_100f / sm_103f / sm_107f)
# ---------------------------------------------------------------------------


def ssd_chunk_cumsum_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
) -> str:
    """Emit pure-PTX zero-spill Mamba-2 SSD Stage-1 chunk cumsum kernel.

    Computes ``dt_eff[B, nchunks, H, Q]`` and inclusive prefix sum ``dA_cumsum[B, nchunks, H, Q]``
    in FP32, padding out-of-bounds tokens ``t >= T`` cleanly with ``dt_eff = 0, dA = 0`` so that
    ``dA_cumsum[b, last_chunk, h, Q - 1] == dA_cumsum[b, last_chunk, h, L_valid - 1]``.
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_chunk_cumsum_ptx")
    dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", "ssd_chunk_cumsum_ptx")
    bias_norm = _validate_f32_or_bf16(dt_bias_dtype, "dt_bias_dtype", "ssd_chunk_cumsum_ptx")
    b_tag = f"_b{bias_norm[0]}" if has_dt_bias else ""
    sp_tag = "_sp" if dt_softplus else ""
    lim_tag = "_lim" if has_dt_limit else ""
    entry_name = f"sleek_ssd_chunk_cumsum_q{Q}_{dt_norm}{b_tag}{sp_tag}{lim_tag}"

    need_h_reg = (dt_norm == "bfloat16") or (has_dt_bias and bias_norm == "bfloat16")
    h_decl = "    .reg .b16 %h_tmp;" if need_h_reg else ""
    sp_decls = (
        "    .reg .pred %p_sp_hi, %p_sp_lo;\n    .reg .f32 %f_sp_c, %f_sp_e, %f_sp_t, %f_sp_l;"
        if dt_softplus
        else ""
    )
    bias_decls = "    .reg .u64 %rd_bias;\n    .reg .f32 %f_bias;" if has_dt_bias else ""
    lim_decls = "    .reg .f32 %f_dt_min, %f_dt_max;" if has_dt_limit else ""
    smem_decl = "    .shared .align 16 .f32 s_w0[1];" if Q == 64 else ""

    dt_load_lines = [
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_off, %r_t;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_off;",
        "    cvt.u64.u32 %rd_off, %r_H;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_off;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_h;",
        f"    shl.b64 %rd_tmp, %rd_tmp, {_elem_shift(dt_norm)};",
        "    ld.param.u64 %rd_dt, [p_dt];",
        "    add.u64 %rd_dt, %rd_dt, %rd_tmp;",
        *_emit_load_scalar_f32("%f_dt", "%rd_dt", dt_norm),
    ]
    if has_dt_bias:
        dt_load_lines.extend(
            [
                "    ld.param.u64 %rd_bias, [p_dt_bias];",
                f"    shl.b64 %rd_tmp, %rd_h, {_elem_shift(bias_norm)};",
                "    add.u64 %rd_bias, %rd_bias, %rd_tmp;",
                *_emit_load_scalar_f32("%f_bias", "%rd_bias", bias_norm),
                "    add.f32 %f_dt, %f_dt, %f_bias;",
            ]
        )
    if dt_softplus:
        dt_load_lines.extend(_emit_softplus_f32("%f_dt"))
    if has_dt_limit:
        dt_load_lines.extend(
            [
                "    ld.param.f32 %f_dt_min, [p_dt_min];",
                "    ld.param.f32 %f_dt_max, [p_dt_max];",
                "    max.NaN.f32 %f_dt, %f_dt, %f_dt_min;",
                "    min.NaN.f32 %f_dt, %f_dt, %f_dt_max;",
            ]
        )
    dt_load_lines.extend(
        [
            "    ld.param.u64 %rd_A, [p_A];",
            "    shl.b64 %rd_tmp, %rd_h, 2;",
            "    add.u64 %rd_A, %rd_A, %rd_tmp;",
            "    ld.global.f32 %f_A, [%rd_A];",
            "    mul.f32 %f_dA, %f_dt, %f_A;",
        ]
    )

    scan_lines: list[str] = []
    for off in (1, 2, 4, 8, 16):
        scan_lines.append(f"    shfl.sync.up.b32 %f_shf|%p_ok, %f_dA, {off}, 0, 0xFFFFFFFF;")
        scan_lines.append("    @%p_ok add.f32 %f_dA, %f_dA, %f_shf;")

    if Q == 64:
        scan_lines.extend(
            [
                "    setp.eq.u32 %p_ok, %r_l, 31;",
                "    @%p_ok st.shared.f32 [s_w0], %f_dA;",
                "    bar.sync 0;",
                "    setp.ge.u32 %p_ok, %r_l, 32;",
                "    @%p_ok ld.shared.f32 %f_shf, [s_w0];",
                "    @%p_ok add.f32 %f_dA, %f_dA, %f_shf;",
            ]
        )

    q_shift = 5 if Q == 32 else 6
    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_dt,
    .param .u64 p_A,
    .param .u64 p_dt_bias,
    .param .u64 p_dt_eff,
    .param .u64 p_dA_cs,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_nchunks,
    .param .f32 p_dt_min,
    .param .f32 p_dt_max
)
.maxntid {Q}, 1, 1
{{
{smem_decl}
    .reg .pred %p_inb, %p_ok;
    .reg .u32 %r_idx, %r_l, %r_T, %r_H, %r_nc, %r_h, %r_bc, %r_c, %r_b, %r_t, %r_tmp;
    .reg .u64 %rd_dt, %rd_A, %rd_out, %rd_h, %rd_tmp, %rd_off;
    .reg .f32 %f_dt, %f_A, %f_dA, %f_shf;
{h_decl}
{bias_decls}
{sp_decls}
{lim_decls}

    mov.u32 %r_idx, %ctaid.x;
    mov.u32 %r_l, %tid.x;
    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_nc, [p_nchunks];

    // idx = (b * nchunks + c) * H + h
    rem.u32 %r_h, %r_idx, %r_H;
    div.u32 %r_bc, %r_idx, %r_H;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;

    shl.b32 %r_t, %r_c, {q_shift};
    add.u32 %r_t, %r_t, %r_l;

    mov.f32 %f_dt, 0f00000000;
    mov.f32 %f_dA, 0f00000000;
    setp.lt.u32 %p_inb, %r_t, %r_T;
    @!%p_inb bra PAD_DONE;
{chr(10).join(dt_load_lines)}

PAD_DONE:
    // Output byte offset = (idx * Q + l) * 4
    cvt.u64.u32 %rd_off, %r_idx;
    shl.b64 %rd_off, %rd_off, {q_shift};
    cvt.u64.u32 %rd_tmp, %r_l;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;

    ld.param.u64 %rd_out, [p_dt_eff];
    add.u64 %rd_out, %rd_out, %rd_off;
    st.global.f32 [%rd_out], %f_dt;

{chr(10).join(scan_lines)}

    ld.param.u64 %rd_out, [p_dA_cs];
    add.u64 %rd_out, %rd_out, %rd_off;
    st.global.f32 [%rd_out], %f_dA;
    ret;
}}
"""


def ssd_chunk_state_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
) -> str:
    """Emit pure-PTX zero-spill Blackwell Tensor-Core Mamba-2 SSD Stage-2 local chunk state kernel.

    Uses ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` with 4 warps/CTA and bank-conflict-free
    padded SMEM (stride ``Q + 8`` BF16) to compute ``chunk_states[B, nchunks, H, P, N]`` in FP32.
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_chunk_state_ptx")
    P = _validate_headdim(headdim, "ssd_chunk_state_ptx")
    N = _validate_dstate(dstate, "ssd_chunk_state_ptx")
    entry_name = f"sleek_ssd_chunk_state_q{Q}_p{P}_n{N}"

    BM = min(P, 64)  # 32 or 64
    BN = min(N, 64)  # 16, 32, or 64
    P_tiles = P // BM  # 1 or 2
    N_tiles = N // BN  # 1 or 2
    Q_stride = Q + 8  # 40 or 72 BF16 -> 80 or 144 B -> 0 bank conflicts on ld.shared.b32
    Q_stride_bytes = Q_stride * 2
    q_shift = 5 if Q == 32 else 6

    M_rep = (BM // 2) // 16  # 1 or 2
    N_rep = (BN // 2) // 8  # 1, 2, or 4
    K_steps = Q // 16  # 2 or 4

    sx_bytes = BM * Q_stride_bytes
    sb_bytes = BN * Q_stride_bytes

    # Tile decoding for (pt, nt, bch) from %ctaid.x
    decode_lines: list[str] = ["    mov.u32 %r_bch, %ctaid.x;"]
    if N_tiles == 2:
        decode_lines.extend(
            [
                "    and.b32 %r_nt, %r_bch, 1;",
                "    shr.u32 %r_bch, %r_bch, 1;",
            ]
        )
    else:
        decode_lines.append("    mov.u32 %r_nt, 0;")
    if P_tiles == 2:
        decode_lines.extend(
            [
                "    and.b32 %r_pt, %r_bch, 1;",
                "    shr.u32 %r_bch, %r_bch, 1;",
            ]
        )
    else:
        decode_lines.append("    mov.u32 %r_pt, 0;")

    # Load X[b, cQ+l, h, p0+ploc] * sW[l] -> sX[ploc, l] (coalesced along p!)
    x_step_l = 128 // BM  # 4 for BM=32, 2 for BM=64
    x_n_iters = Q // x_step_l
    x_p_mask = BM - 1
    x_p_shift = 5 if BM == 32 else 6
    load_x_lines: list[str] = [
        f"    and.b32 %r_ploc, %r_tid, {x_p_mask};",
        f"    shr.u32 %r_l0, %r_tid, {x_p_shift};",
        "    add.u32 %r_pabs, %r_p0, %r_ploc;",
        f"    mul.lo.u32 %r_sx_row, %r_ploc, {Q_stride_bytes};",
        "    add.u32 %r_sx_row, %r_base_sx, %r_sx_row;",
        # Base row ptr in X for l=0: ((b * T + c * Q) * H + h) * P + pabs
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_H;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_h;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {P};",
        "    cvt.u64.u32 %rd_p, %r_pabs;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        "    ld.param.u64 %rd_x_base, [p_x];",
        "    add.u64 %rd_x_base, %rd_x_base, %rd_tmp;",
        # Stride along l in X: H * P * 2 bytes
        f"    mul.wide.u32 %rd_x_lstr, %r_H, {P * 2};",
    ]
    for it in range(x_n_iters):
        l_off = it * x_step_l
        load_x_lines.extend(
            [
                f"    add.u32 %r_l, %r_l0, {l_off};" if l_off else "    mov.u32 %r_l, %r_l0;",
                "    add.u32 %r_t, %r_t0, %r_l;",
                "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                "    mov.b16 %h_v, 0;",
                "    @!%p_inb bra SKIP_X_" + str(it) + ";",
                "    cvt.u64.u32 %rd_tmp, %r_l;",
                "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_x_lstr;",
                "    add.u64 %rd_ptr, %rd_x_base, %rd_tmp;",
                "    ld.global.u16 %h_v, [%rd_ptr];",
                "    cvt.f32.bf16 %f_v, %h_v;",
                "    shl.b32 %r_tmp, %r_l, 2;",
                "    add.u32 %r_sptr, %r_base_sw, %r_tmp;",
                "    ld.shared.f32 %f_w, [%r_sptr];",
                "    mul.f32 %f_v, %f_v, %f_w;",
                "    cvt.rn.bf16.f32 %h_v, %f_v;",
                "SKIP_X_" + str(it) + ":",
                "    shl.b32 %r_tmp, %r_l, 1;",
                "    add.u32 %r_sptr, %r_sx_row, %r_tmp;",
                "    st.shared.u16 [%r_sptr], %h_v;",
            ]
        )

    # Load B_ssm[b, cQ+l, g, n0+nloc] -> sB[nloc, l] (coalesced along n!)
    b_step_l = 128 // BN  # 8 for BN=16, 4 for BN=32, 2 for BN=64
    b_n_iters = Q // b_step_l
    b_n_mask = BN - 1
    b_n_shift = 4 if BN == 16 else (5 if BN == 32 else 6)
    load_b_lines: list[str] = [
        f"    and.b32 %r_nloc, %r_tid, {b_n_mask};",
        f"    shr.u32 %r_l0, %r_tid, {b_n_shift};",
        "    add.u32 %r_nabs, %r_n0, %r_nloc;",
        f"    mul.lo.u32 %r_sb_row, %r_nloc, {Q_stride_bytes};",
        "    add.u32 %r_sb_row, %r_base_sb, %r_sb_row;",
        # Base row ptr in B for l=0: ((b * T + c * Q) * G + g) * N + nabs
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_G;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_g, %r_g;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_g;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {N};",
        "    cvt.u64.u32 %rd_p, %r_nabs;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        "    ld.param.u64 %rd_b_base, [p_B];",
        "    add.u64 %rd_b_base, %rd_b_base, %rd_tmp;",
        f"    mul.wide.u32 %rd_b_lstr, %r_G, {N * 2};",
    ]
    for it in range(b_n_iters):
        l_off = it * b_step_l
        load_b_lines.extend(
            [
                f"    add.u32 %r_l, %r_l0, {l_off};" if l_off else "    mov.u32 %r_l, %r_l0;",
                "    add.u32 %r_t, %r_t0, %r_l;",
                "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                "    mov.b16 %h_v, 0;",
                "    @!%p_inb bra SKIP_B_" + str(it) + ";",
                "    cvt.u64.u32 %rd_tmp, %r_l;",
                "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_b_lstr;",
                "    add.u64 %rd_ptr, %rd_b_base, %rd_tmp;",
                "    ld.global.u16 %h_v, [%rd_ptr];",
                "SKIP_B_" + str(it) + ":",
                "    shl.b32 %r_tmp, %r_l, 1;",
                "    add.u32 %r_sptr, %r_sb_row, %r_tmp;",
                "    st.shared.u16 [%r_sptr], %h_v;",
            ]
        )

    # MMA loop: zero accumulators & emit m16n8k16
    acc_regs = ", ".join(
        f"%acc_{mi}_{ni}_{c}" for mi in range(M_rep) for ni in range(N_rep) for c in range(4)
    )
    zero_acc = "\n".join(
        f"    mov.f32 %acc_{mi}_{ni}_{c}, 0f00000000;"
        for mi in range(M_rep)
        for ni in range(N_rep)
        for c in range(4)
    )

    mma_lines: list[str] = [
        # Warp A base in sX: (warp_m * (BM//2) + gid) * Q_stride_bytes + tig * 4
        f"    mul.lo.u32 %r_tmp, %r_wm, {BM // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {Q_stride_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sx, %r_sa_lane;",
        # Warp B base in sB: (warp_n * (BN//2) + gid) * Q_stride_bytes + tig * 4
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {Q_stride_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;",
    ]
    for ks in range(K_steps):
        kb = ks * 32  # 16 BF16 = 32 bytes
        for mi in range(M_rep):
            m_off = mi * 16 * Q_stride_bytes
            o0 = m_off + kb
            o1 = m_off + 8 * Q_stride_bytes + kb
            o2 = o0 + 16
            o3 = o1 + 16
            mma_lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            mma_lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            mma_lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            mma_lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                n_off = ni * 8 * Q_stride_bytes
                bo0 = n_off + kb
                bo1 = bo0 + 16
                mma_lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                mma_lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                mma_lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{mi}_{ni}_0, %acc_{mi}_{ni}_1, %acc_{mi}_{ni}_2, %acc_{mi}_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{mi}_{ni}_0, %acc_{mi}_{ni}_1, %acc_{mi}_{ni}_2, %acc_{mi}_{ni}_3}};"
                )

    # Epilogue: store FP32 accumulators to chunk_states[bch, P, N] via coalesced v2.f32
    epi_lines: list[str] = [
        "    ld.param.u64 %rd_out, [p_states];",
        f"    mul.wide.u32 %rd_tmp, %r_bch, {P * N};",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    add.u64 %rd_out, %rd_out, %rd_tmp;",
        # Base row = p0 + warp_m * (BM//2) + gid, base col = n0 + warp_n * (BN//2) + 2*tig
        f"    mul.lo.u32 %r_tmp, %r_wm, {BM // 2};",
        "    add.u32 %r_row0, %r_p0, %r_tmp;",
        "    add.u32 %r_row0, %r_row0, %r_gid;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_col0, %r_n0, %r_tmp;",
        "    shl.b32 %r_tmp, %r_tig, 1;",
        "    add.u32 %r_col0, %r_col0, %r_tmp;",
        f"    mul.wide.u32 %rd_tmp, %r_row0, {N};",
        "    cvt.u64.u32 %rd_p, %r_col0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    add.u64 %rd_out, %rd_out, %rd_tmp;",
    ]
    for mi in range(M_rep):
        for ni in range(N_rep):
            off0 = (mi * 16 * N + ni * 8) * 4
            off1 = ((mi * 16 + 8) * N + ni * 8) * 4
            a0 = f"[%rd_out+{off0}]" if off0 else "[%rd_out]"
            epi_lines.append(
                f"    st.global.v2.f32 {a0}, {{%acc_{mi}_{ni}_0, %acc_{mi}_{ni}_1}};"
            )
            epi_lines.append(
                f"    st.global.v2.f32 [%rd_out+{off1}], {{%acc_{mi}_{ni}_2, %acc_{mi}_{ni}_3}};"
            )

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_x,
    .param .u64 p_B,
    .param .u64 p_dt_eff,
    .param .u64 p_dA_cs,
    .param .u64 p_states,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_G,
    .param .u32 p_grp_sz,
    .param .u32 p_nchunks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 sW[{Q}];
    .shared .align 16 .b8 sX[{sx_bytes}];
    .shared .align 16 .b8 sB[{sb_bytes}];

    .reg .pred %p_w, %p_inb;
    .reg .b16 %h_v;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_bch, %r_pt, %r_nt, %r_T, %r_H, %r_G, %r_gsz, %r_nc;
    .reg .u32 %r_h, %r_bc, %r_c, %r_b, %r_g, %r_t0, %r_p0, %r_n0;
    .reg .u32 %r_ploc, %r_nloc, %r_l0, %r_l, %r_t, %r_pabs, %r_nabs;
    .reg .u32 %r_base_sw, %r_base_sx, %r_base_sb, %r_sx_row, %r_sb_row, %r_sptr;
    .reg .u32 %r_sa_lane, %r_sb_lane, %r_row0, %r_col0, %r_tmp;
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %rb0, %rb1;
    .reg .u64 %rd_x_base, %rd_b_base, %rd_x_lstr, %rd_b_lstr, %rd_da, %rd_dt, %rd_out;
    .reg .u64 %rd_ptr, %rd_tmp, %rd_h, %rd_g, %rd_p;
    .reg .f32 %f_da_end, %f_da_l, %f_dt_l, %f_w, %f_v;
    .reg .f32 {acc_regs};

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_gsz, [p_grp_sz];
    ld.param.u32 %r_nc, [p_nchunks];

{chr(10).join(decode_lines)}
    rem.u32 %r_h, %r_bch, %r_H;
    div.u32 %r_bc, %r_bch, %r_H;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;
    div.u32 %r_g, %r_h, %r_gsz;

    shl.b32 %r_t0, %r_c, {q_shift};
    mul.lo.u32 %r_p0, %r_pt, {BM};
    mul.lo.u32 %r_n0, %r_nt, {BN};

    mov.u32 %r_base_sw, sW;
    mov.u32 %r_base_sx, sX;
    mov.u32 %r_base_sb, sB;

    // Precompute sW[l] = exp(dA_cs[Q-1] - dA_cs[l]) * dt_eff[l] for l in 0..Q-1
    setp.lt.u32 %p_w, %r_tid, {Q};
    @!%p_w bra SKIP_W;
    cvt.u64.u32 %rd_tmp, %r_bch;
    shl.b64 %rd_tmp, %rd_tmp, {q_shift + 2};
    ld.param.u64 %rd_da, [p_dA_cs];
    add.u64 %rd_da, %rd_da, %rd_tmp;
    ld.global.f32 %f_da_end, [%rd_da+{(Q - 1) * 4}];
    shl.b32 %r_tmp, %r_tid, 2;
    cvt.u64.u32 %rd_p, %r_tmp;
    add.u64 %rd_ptr, %rd_da, %rd_p;
    ld.global.f32 %f_da_l, [%rd_ptr];
    ld.param.u64 %rd_dt, [p_dt_eff];
    add.u64 %rd_dt, %rd_dt, %rd_tmp;
    add.u64 %rd_dt, %rd_dt, %rd_p;
    ld.global.f32 %f_dt_l, [%rd_dt];
    sub.f32 %f_w, %f_da_end, %f_da_l;
    mul.f32 %f_w, %f_w, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_w, %f_w;
    mul.f32 %f_w, %f_w, %f_dt_l;
    add.u32 %r_sptr, %r_base_sw, %r_tmp;
    st.shared.f32 [%r_sptr], %f_w;
SKIP_W:
    bar.sync 0;

{chr(10).join(load_x_lines)}
{chr(10).join(load_b_lines)}
    bar.sync 0;

{zero_acc}
{chr(10).join(mma_lines)}

{chr(10).join(epi_lines)}
    ret;
}}
"""


def ssd_state_passing_ptx(target: str) -> str:
    """Emit pure-PTX zero-spill Mamba-2 SSD Stage-3 software-pipelined FP32 state passing kernel.

    Uses 128-bit ``v4.f32`` coalesced loads/stores with 1-chunk software-pipelined prefetch to
    update ``chunk_states[B, nchunks, H, P, N]`` in-place from local chunk states to chunk-entering
    states, and optionally writes ``final_states[B, H, P, N]`` when ``p_final != 0``.

    Precondition: ``PN = P * N`` must satisfy ``PN % 512 == 0`` (128 threads x 4 floats per CTA),
    which holds for all supported ``P in {32, 64, 128}`` and ``N in {16, 32, 64, 128}`` (min
    ``PN = 512``), with ``p_pn_blocks == PN // 512`` and ``gridDim.x == B * H * p_pn_blocks <= 2**31 - 1``.
    """
    tgt = _validate_target(target)
    entry_name = "sleek_ssd_state_passing_f32"
    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_states,
    .param .u64 p_dA_cs,
    .param .u64 p_init,
    .param .u64 p_final,
    .param .u32 p_nchunks,
    .param .u32 p_H,
    .param .u32 p_PN,
    .param .u32 p_Q,
    .param .u32 p_pn_blocks
)
.maxntid 128, 1, 1
{{
    .reg .pred %p_nz, %p_loop;
    .reg .u32 %r_cta, %r_tid, %r_nc, %r_ncm1, %r_H, %r_PN, %r_Q, %r_pnb;
    .reg .u32 %r_pn_blk, %r_bh, %r_h, %r_b, %r_pn_idx, %r_c, %r_qm1, %r_tmp;
    .reg .u64 %rd_st, %rd_stn, %rd_da, %rd_init, %rd_fin, %rd_st_str, %rd_da_str;
    .reg .u64 %rd_bnc, %rd_bh0, %rd_tmp, %rd_off;
    .reg .f32 %h0, %h1, %h2, %h3, %l0, %l1, %l2, %l3, %n0, %n1, %n2, %n3, %f_da, %f_sc;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    ld.param.u32 %r_nc, [p_nchunks];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_PN, [p_PN];
    ld.param.u32 %r_Q, [p_Q];
    ld.param.u32 %r_pnb, [p_pn_blocks];

    // cta = (b * H + h) * pn_blocks + pn_blk (each CTA covers 512 elements = 128 threads x 4 floats)
    rem.u32 %r_pn_blk, %r_cta, %r_pnb;
    div.u32 %r_bh, %r_cta, %r_pnb;
    rem.u32 %r_h, %r_bh, %r_H;
    div.u32 %r_b, %r_bh, %r_H;

    shl.b32 %r_pn_idx, %r_pn_blk, 9;
    shl.b32 %r_tmp, %r_tid, 2;
    add.u32 %r_pn_idx, %r_pn_idx, %r_tmp;

    // Load optional initial_states[bh, pn_idx..pn_idx+3] (scalar f32 -> no 16B alignment requirement on caller)
    mov.f32 %h0, 0f00000000;
    mov.f32 %h1, 0f00000000;
    mov.f32 %h2, 0f00000000;
    mov.f32 %h3, 0f00000000;
    ld.param.u64 %rd_init, [p_init];
    setp.ne.u64 %p_nz, %rd_init, 0;
    @!%p_nz bra SKIP_INIT;
    mul.wide.u32 %rd_off, %r_bh, %r_PN;
    cvt.u64.u32 %rd_tmp, %r_pn_idx;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_init, %rd_init, %rd_off;
    ld.global.f32 %h0, [%rd_init];
    ld.global.f32 %h1, [%rd_init+4];
    ld.global.f32 %h2, [%rd_init+8];
    ld.global.f32 %h3, [%rd_init+12];
SKIP_INIT:

    // Chunk-0 base index bch0 = b * nchunks * H + h
    mul.wide.u32 %rd_bnc, %r_b, %r_nc;
    cvt.u64.u32 %rd_tmp, %r_H;
    mul.lo.u64 %rd_bh0, %rd_bnc, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_h;
    add.u64 %rd_bh0, %rd_bh0, %rd_tmp;

    // p_states[bch0 * PN + pn_idx] (16B aligned) and chunk stride = H * PN * 4
    cvt.u64.u32 %rd_tmp, %r_PN;
    mul.lo.u64 %rd_off, %rd_bh0, %rd_tmp;
    cvt.u64.u32 %rd_tmp, %r_pn_idx;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    ld.param.u64 %rd_st, [p_states];
    add.u64 %rd_st, %rd_st, %rd_off;
    mul.wide.u32 %rd_st_str, %r_H, %r_PN;
    shl.b64 %rd_st_str, %rd_st_str, 2;

    // p_dA_cs[bch0 * Q + (Q - 1)] and chunk stride = H * Q * 4
    cvt.u64.u32 %rd_tmp, %r_Q;
    mul.lo.u64 %rd_off, %rd_bh0, %rd_tmp;
    sub.u32 %r_qm1, %r_Q, 1;
    cvt.u64.u32 %rd_tmp, %r_qm1;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    ld.param.u64 %rd_da, [p_dA_cs];
    add.u64 %rd_da, %rd_da, %rd_off;
    mul.wide.u32 %rd_da_str, %r_H, %r_Q;
    shl.b64 %rd_da_str, %rd_da_str, 2;

    // Software-pipelined prefetch: load chunk 0, overlap chunk c+1 load with chunk c store + FMA
    ld.global.v4.f32 {{%l0, %l1, %l2, %l3}}, [%rd_st];
    sub.u32 %r_ncm1, %r_nc, 1;
    mov.u32 %r_c, 0;
    setp.lt.u32 %p_loop, %r_c, %r_ncm1;
    @!%p_loop bra LAST_CHUNK;

CHUNK_LOOP:
    add.u64 %rd_stn, %rd_st, %rd_st_str;
    ld.global.v4.f32 {{%n0, %n1, %n2, %n3}}, [%rd_stn];
    ld.global.f32 %f_da, [%rd_da];
    st.global.v4.f32 [%rd_st], {{%h0, %h1, %h2, %h3}};
    mul.f32 %f_da, %f_da, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_sc, %f_da;
    fma.rn.f32 %h0, %f_sc, %h0, %l0;
    fma.rn.f32 %h1, %f_sc, %h1, %l1;
    fma.rn.f32 %h2, %f_sc, %h2, %l2;
    fma.rn.f32 %h3, %f_sc, %h3, %l3;
    mov.f32 %l0, %n0;
    mov.f32 %l1, %n1;
    mov.f32 %l2, %n2;
    mov.f32 %l3, %n3;
    mov.u64 %rd_st, %rd_stn;
    add.u64 %rd_da, %rd_da, %rd_da_str;
    add.u32 %r_c, %r_c, 1;
    setp.lt.u32 %p_loop, %r_c, %r_ncm1;
    @%p_loop bra CHUNK_LOOP;

LAST_CHUNK:
    st.global.v4.f32 [%rd_st], {{%h0, %h1, %h2, %h3}};
    ld.global.f32 %f_da, [%rd_da];
    mul.f32 %f_da, %f_da, {_LOG2E_HEX};
    ex2.approx.ftz.f32 %f_sc, %f_da;
    fma.rn.f32 %h0, %f_sc, %h0, %l0;
    fma.rn.f32 %h1, %f_sc, %h1, %l1;
    fma.rn.f32 %h2, %f_sc, %h2, %l2;
    fma.rn.f32 %h3, %f_sc, %h3, %l3;

    // Optional final_states[bh, pn_idx..pn_idx+3] store
    ld.param.u64 %rd_fin, [p_final];
    setp.ne.u64 %p_nz, %rd_fin, 0;
    @!%p_nz bra DONE;
    mul.wide.u32 %rd_off, %r_bh, %r_PN;
    cvt.u64.u32 %rd_tmp, %r_pn_idx;
    add.u64 %rd_off, %rd_off, %rd_tmp;
    shl.b64 %rd_off, %rd_off, 2;
    add.u64 %rd_fin, %rd_fin, %rd_off;
    st.global.f32 [%rd_fin], %h0;
    st.global.f32 [%rd_fin+4], %h1;
    st.global.f32 [%rd_fin+8], %h2;
    st.global.f32 [%rd_fin+12], %h3;
DONE:
    ret;
}}
"""


def ssd_chunk_cb_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    dstate: int = 64,
) -> str:
    """Emit pure-PTX zero-spill Blackwell Tensor-Core Mamba-2 SSD Stage-4a ``CB = C @ B^T`` kernel.

    Uses ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` with 4 warps/CTA over ``32x32``
    output tiles, skipping the strictly upper-right causal tile ``(0, 1)`` when ``chunk_size == 64``.
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_chunk_cb_ptx")
    N = _validate_dstate(dstate, "ssd_chunk_cb_ptx")
    entry_name = f"sleek_ssd_chunk_cb_q{Q}_n{N}"

    BK = min(N, 64)  # 16, 32, or 64
    K_iters = N // BK  # 1 or 2
    K_steps = BK // 16  # 1, 2, or 4
    BK_stride = BK + 8  # 24, 40, or 72 BF16 -> 0 bank conflicts on ld.shared.b32
    BK_stride_bytes = BK_stride * 2
    smem_mat_bytes = 32 * BK_stride_bytes
    q_shift = 5 if Q == 32 else 6

    # Cooperative b32 (2 BF16) loader for 32 x BK tile across 128 threads
    words_per_row = BK // 2  # 8, 16, or 32
    rows_per_step = 128 // words_per_row  # 16, 8, or 4
    load_iters = 32 // rows_per_step  # 2, 4, or 8
    w_mask = words_per_row - 1
    w_shift = 3 if words_per_row == 8 else (4 if words_per_row == 16 else 5)

    def _emit_load_tile(tag: str, ptr_base: str, tbase_reg: str, smem_base: str, kb_idx: int) -> list[str]:
        n_byte_off = kb_idx * BK * 2
        lines: list[str] = []
        for it in range(load_iters):
            r_off = it * rows_per_step
            lines.extend(
                [
                    f"    add.u32 %r_row, %r_row0, {r_off};" if r_off else "    mov.u32 %r_row, %r_row0;",
                    f"    add.u32 %r_t, {tbase_reg}, %r_row;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b32 %r_val, 0;",
                    f"    @!%p_inb bra SKIP_{tag}_{kb_idx}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_row;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_tstr;",
                    f"    add.u64 %rd_ptr, {ptr_base}, %rd_tmp;",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_wbyte;",
                    f"    ld.global.b32 %r_val, [%rd_ptr+{n_byte_off}];"
                    if n_byte_off
                    else "    ld.global.b32 %r_val, [%rd_ptr];",
                    f"SKIP_{tag}_{kb_idx}_{it}:",
                    f"    mul.lo.u32 %r_sptr, %r_row, {BK_stride_bytes};",
                    "    add.u32 %r_sptr, %r_sptr, %r_wbyte;",
                    f"    add.u32 %r_sptr, {smem_base}, %r_sptr;",
                    "    st.shared.b32 [%r_sptr], %r_val;",
                ]
            )
        return lines

    if Q == 64:
        tile_decode = """    // 3 lower-triangular 32x32 tiles per (b, c, g): 0->(0,0), 1->(32,0), 2->(32,32)
    rem.u32 %r_tile, %r_cta, 3;
    div.u32 %r_bcg, %r_cta, 3;
    setp.ne.u32 %p_inb, %r_tile, 0;
    selp.u32 %r_i0, 32, 0, %p_inb;
    setp.eq.u32 %p_inb, %r_tile, 2;
    selp.u32 %r_j0, 32, 0, %p_inb;"""
    else:
        tile_decode = """    mov.u32 %r_bcg, %r_cta;
    mov.u32 %r_i0, 0;
    mov.u32 %r_j0, 0;"""

    k_loop_lines: list[str] = []
    for kb in range(K_iters):
        if kb > 0:
            k_loop_lines.append("    bar.sync 0;")
        k_loop_lines.extend(_emit_load_tile("C", "%rd_c_base", "%r_ti0", "%r_base_sc", kb))
        k_loop_lines.extend(_emit_load_tile("B", "%rd_b_base", "%r_tj0", "%r_base_sb", kb))
        k_loop_lines.append("    bar.sync 0;")
        for ks in range(K_steps):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * BK_stride_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            k_loop_lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            k_loop_lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            k_loop_lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            k_loop_lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in (0, 1):
                bo0 = ni * 8 * BK_stride_bytes + kbyte
                bo1 = bo0 + 16
                k_loop_lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                k_loop_lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                k_loop_lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}};"
                )

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_C,
    .param .u64 p_B,
    .param .u64 p_CB,
    .param .u32 p_T,
    .param .u32 p_G,
    .param .u32 p_nchunks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .b8 sC[{smem_mat_bytes}];
    .shared .align 16 .b8 sB[{smem_mat_bytes}];

    .reg .pred %p_inb;
    .reg .u32 %r_cta, %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_tile, %r_bcg, %r_i0, %r_j0, %r_T, %r_G, %r_nc, %r_g, %r_bc, %r_c, %r_b;
    .reg .u32 %r_t0, %r_ti0, %r_tj0, %r_row0, %r_row, %r_t, %r_wloc, %r_wbyte;
    .reg .u32 %r_base_sc, %r_base_sb, %r_sptr, %r_sa_lane, %r_sb_lane, %r_orow, %r_ocol, %r_tmp;
    .reg .b32 %r_val, %ra0, %ra1, %ra2, %ra3, %rb0, %rb1;
    .reg .u64 %rd_c_base, %rd_b_base, %rd_cb, %rd_tstr, %rd_wbyte, %rd_ptr, %rd_tmp, %rd_g;
    .reg .f32 %acc_0_0, %acc_0_1, %acc_0_2, %acc_0_3, %acc_1_0, %acc_1_1, %acc_1_2, %acc_1_3;

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_nc, [p_nchunks];

{tile_decode}
    rem.u32 %r_g, %r_bcg, %r_G;
    div.u32 %r_bc, %r_bcg, %r_G;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;

    shl.b32 %r_t0, %r_c, {q_shift};
    add.u32 %r_ti0, %r_t0, %r_i0;
    add.u32 %r_tj0, %r_t0, %r_j0;

    mov.u32 %r_base_sc, sC;
    mov.u32 %r_base_sb, sB;

    // Loader thread coords & C/B base pointers
    and.b32 %r_wloc, %r_tid, {w_mask};
    shr.u32 %r_row0, %r_tid, {w_shift};
    shl.b32 %r_wbyte, %r_wloc, 2;
    cvt.u64.u32 %rd_wbyte, %r_wbyte;
    mul.wide.u32 %rd_tstr, %r_G, {N * 2};

    // C base at (b, ti0, g, 0)
    mul.wide.u32 %rd_tmp, %r_b, %r_T;
    cvt.u64.u32 %rd_ptr, %r_ti0;
    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    cvt.u64.u32 %rd_ptr, %r_G;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    cvt.u64.u32 %rd_g, %r_g;
    add.u64 %rd_tmp, %rd_tmp, %rd_g;
    mul.lo.u64 %rd_tmp, %rd_tmp, {N * 2};
    ld.param.u64 %rd_c_base, [p_C];
    add.u64 %rd_c_base, %rd_c_base, %rd_tmp;

    // B base at (b, tj0, g, 0)
    mul.wide.u32 %rd_tmp, %r_b, %r_T;
    cvt.u64.u32 %rd_ptr, %r_tj0;
    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    cvt.u64.u32 %rd_ptr, %r_G;
    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    add.u64 %rd_tmp, %rd_tmp, %rd_g;
    mul.lo.u64 %rd_tmp, %rd_tmp, {N * 2};
    ld.param.u64 %rd_b_base, [p_B];
    add.u64 %rd_b_base, %rd_b_base, %rd_tmp;

    // MMA per-lane SMEM base addresses
    shl.b32 %r_tmp, %r_wm, 4;
    add.u32 %r_tmp, %r_tmp, %r_gid;
    mul.lo.u32 %r_sa_lane, %r_tmp, {BK_stride_bytes};
    shl.b32 %r_tmp, %r_tig, 2;
    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;
    add.u32 %r_sa_lane, %r_base_sc, %r_sa_lane;

    shl.b32 %r_tmp, %r_wn, 4;
    add.u32 %r_tmp, %r_tmp, %r_gid;
    mul.lo.u32 %r_sb_lane, %r_tmp, {BK_stride_bytes};
    shl.b32 %r_tmp, %r_tig, 2;
    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;
    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;

    mov.f32 %acc_0_0, 0f00000000;
    mov.f32 %acc_0_1, 0f00000000;
    mov.f32 %acc_0_2, 0f00000000;
    mov.f32 %acc_0_3, 0f00000000;
    mov.f32 %acc_1_0, 0f00000000;
    mov.f32 %acc_1_1, 0f00000000;
    mov.f32 %acc_1_2, 0f00000000;
    mov.f32 %acc_1_3, 0f00000000;

{chr(10).join(k_loop_lines)}

    // Store 32x32 FP32 tile to CB[bcg, i0 + wm*16 + gid/{+8}, j0 + wn*16 + ni*8 + 2*tig/{+1}]
    ld.param.u64 %rd_cb, [p_CB];
    mul.wide.u32 %rd_tmp, %r_bcg, {Q * Q};
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_cb, %rd_cb, %rd_tmp;

    shl.b32 %r_tmp, %r_wm, 4;
    add.u32 %r_orow, %r_i0, %r_tmp;
    add.u32 %r_orow, %r_orow, %r_gid;
    shl.b32 %r_tmp, %r_wn, 4;
    add.u32 %r_ocol, %r_j0, %r_tmp;
    shl.b32 %r_tmp, %r_tig, 1;
    add.u32 %r_ocol, %r_ocol, %r_tmp;

    mul.wide.u32 %rd_tmp, %r_orow, {Q};
    cvt.u64.u32 %rd_ptr, %r_ocol;
    add.u64 %rd_tmp, %rd_tmp, %rd_ptr;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_cb, %rd_cb, %rd_tmp;

    st.global.v2.f32 [%rd_cb], {{%acc_0_0, %acc_0_1}};
    st.global.v2.f32 [%rd_cb+{8 * Q * 4}], {{%acc_0_2, %acc_0_3}};
    st.global.v2.f32 [%rd_cb+32], {{%acc_1_0, %acc_1_1}};
    st.global.v2.f32 [%rd_cb+{8 * Q * 4 + 32}], {{%acc_1_2, %acc_1_3}};
    ret;
}}
"""


def ssd_chunk_scan_output_ptx(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_z: bool = False,
) -> str:
    """Emit pure-PTX zero-spill fused Blackwell Tensor-Core Mamba-2 SSD Stage-4b output kernel.

    Fuses:
      1. Inter-chunk ``exp(dA_cs[i]) * (C[i, :] @ chunk_in_states[p, :]^T)`` via ``m16n8k16``
      2. Intra-chunk causal ``((exp(dA_cs[i] - dA_cs[j]) * dt[j] * CB[i, j]) @ X[j, p])`` via ``m16n8k16``
         (strictly skipping ``j > i`` without reading ``CB`` or calling ``exp``)
      3. Optional skip connection ``+ D[h] * x[i, p]`` (reusing ``X`` already staged in SMEM)
      4. Optional SiLU gate ``* silu(z[i, p])``
      5. Bounds-guarded BF16x2 coalesced store to ``out[B, T, H, P]``.
    """
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, "ssd_chunk_scan_output_ptx")
    P = _validate_headdim(headdim, "ssd_chunk_scan_output_ptx")
    N = _validate_dstate(dstate, "ssd_chunk_scan_output_ptx")
    d_norm = _validate_f32_or_bf16(d_dtype, "d_dtype", "ssd_chunk_scan_output_ptx")
    d_tag = f"_d{d_norm[0]}" if has_D else ""
    z_tag = "_z" if has_z else ""
    entry_name = f"sleek_ssd_chunk_scan_out_q{Q}_p{P}_n{N}{d_tag}{z_tag}"

    BM = 32
    BN = min(P, 64)  # 32 or 64
    M_tiles = Q // 32  # 1 or 2
    P_tiles = P // BN  # 1 or 2
    N_rep = (BN // 2) // 8  # 2 (BN=32) or 4 (BN=64)
    q_shift = 5 if Q == 32 else 6

    # Phase 1 (Inter-chunk): C[32, BK_n] @ h_c[BN, BK_n]^T
    BK_n = min(N, 64)  # 16, 32, or 64
    N_iters = N // BK_n  # 1 or 2
    K1_steps = BK_n // 16  # 1, 2, or 4
    S1 = BK_n + 8  # 24, 40, or 72 BF16 -> 0 bank conflicts
    S1_bytes = S1 * 2

    # Phase 2 (Intra-chunk): M[32, 32] @ X^T[BN, 32] in 1 (mt=0) or 2 (Q=64, mt=1) stages of BK_q=32
    S2 = 32 + 8  # 40 BF16 = 80 B -> 0 bank conflicts
    S2_bytes = S2 * 2

    sA_bytes = max(BM * S1_bytes, BM * S2_bytes)
    sB_bytes = max(BN * S1_bytes, BN * S2_bytes)

    # Tile decoding: cta -> (bch, mt, pt)
    decode_lines: list[str] = ["    mov.u32 %r_bch, %ctaid.x;"]
    if P_tiles == 2:
        decode_lines.extend(
            [
                "    and.b32 %r_pt, %r_bch, 1;",
                "    shr.u32 %r_bch, %r_bch, 1;",
            ]
        )
    else:
        decode_lines.append("    mov.u32 %r_pt, 0;")
    if M_tiles == 2:
        decode_lines.extend(
            [
                "    and.b32 %r_mt, %r_bch, 1;",
                "    shr.u32 %r_bch, %r_bch, 1;",
            ]
        )
    else:
        decode_lines.append("    mov.u32 %r_mt, 0;")

    acc_regs = ", ".join(f"%acc_{ni}_{c}" for ni in range(N_rep) for c in range(4))
    zero_acc = "\n".join(f"    mov.f32 %acc_{ni}_{c}, 0f00000000;" for ni in range(N_rep) for c in range(4))

    # --- Phase 1 cooperative loaders (C BF16 and chunk_in_states FP32 -> BF16) ---
    p1_wpr = BK_n // 2  # b32 words per row: 8, 16, or 32
    p1_w_mask = p1_wpr - 1
    p1_w_shift = 3 if p1_wpr == 8 else (4 if p1_wpr == 16 else 5)
    p1_rps = 128 // p1_wpr  # 16, 8, or 4
    p1_c_iters = BM // p1_rps  # 2, 4, or 8
    p1_h_iters = BN // p1_rps  # 2, 4, 8, or 16

    phase1_lines: list[str] = [
        f"    and.b32 %r_wloc, %r_tid, {p1_w_mask};",
        f"    shr.u32 %r_r0_ld, %r_tid, {p1_w_shift};",
        "    shl.b32 %r_wbyte, %r_wloc, 2;",
        "    cvt.u64.u32 %rd_wbyte, %r_wbyte;",
        "    shl.b32 %r_fbyte, %r_wloc, 3;",
        "    cvt.u64.u32 %rd_fbyte, %r_fbyte;",
        # C base at (b, cQ + i0, g, 0)
        "    add.u32 %r_ti0, %r_t0, %r_i0;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_ti0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_G;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_g, %r_g;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_g;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {N * 2};",
        "    ld.param.u64 %rd_c_base, [p_C];",
        "    add.u64 %rd_c_base, %rd_c_base, %rd_tmp;",
        f"    mul.wide.u32 %rd_c_tstr, %r_G, {N * 2};",
        # chunk_in_states base at [bch, p0, 0]
        f"    mul.wide.u32 %rd_tmp, %r_bch, {P * N};",
        f"    mul.wide.u32 %rd_p, %r_p0, {N};",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    ld.param.u64 %rd_h_base, [p_states];",
        "    add.u64 %rd_h_base, %rd_h_base, %rd_tmp;",
        # MMA lane pointers for Phase 1 (stride S1_bytes)
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {S1_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sa, %r_sa_lane;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {S1_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;",
    ]
    for kb in range(N_iters):
        c_noff = kb * BK_n * 2
        h_noff = kb * BK_n * 4
        if kb > 0:
            phase1_lines.append("    bar.sync 0;")
        for it in range(p1_c_iters):
            r_off = it * p1_rps
            phase1_lines.extend(
                [
                    f"    add.u32 %r_row, %r_r0_ld, {r_off};" if r_off else "    mov.u32 %r_row, %r_r0_ld;",
                    "    add.u32 %r_t, %r_ti0, %r_row;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b32 %r_val, 0;",
                    f"    @!%p_inb bra P1_SKIPC_{kb}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_row;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_c_tstr;",
                    "    add.u64 %rd_ptr, %rd_c_base, %rd_tmp;",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_wbyte;",
                    f"    ld.global.b32 %r_val, [%rd_ptr+{c_noff}];"
                    if c_noff
                    else "    ld.global.b32 %r_val, [%rd_ptr];",
                    f"P1_SKIPC_{kb}_{it}:",
                    f"    mul.lo.u32 %r_sptr, %r_row, {S1_bytes};",
                    "    add.u32 %r_sptr, %r_sptr, %r_wbyte;",
                    "    add.u32 %r_sptr, %r_base_sa, %r_sptr;",
                    "    st.shared.b32 [%r_sptr], %r_val;",
                ]
            )
        for it in range(p1_h_iters):
            r_off = it * p1_rps
            phase1_lines.extend(
                [
                    f"    add.u32 %r_row, %r_r0_ld, {r_off};" if r_off else "    mov.u32 %r_row, %r_r0_ld;",
                    f"    mul.wide.u32 %rd_tmp, %r_row, {N * 4};",
                    "    add.u64 %rd_ptr, %rd_h_base, %rd_tmp;",
                    "    add.u64 %rd_ptr, %rd_ptr, %rd_fbyte;",
                    f"    ld.global.v2.f32 {{%f_t0, %f_t1}}, [%rd_ptr+{h_noff}];"
                    if h_noff
                    else "    ld.global.v2.f32 {%f_t0, %f_t1}, [%rd_ptr];",
                    "    cvt.rn.bf16x2.f32 %r_val, %f_t1, %f_t0;",
                    f"    mul.lo.u32 %r_sptr, %r_row, {S1_bytes};",
                    "    add.u32 %r_sptr, %r_sptr, %r_wbyte;",
                    "    add.u32 %r_sptr, %r_base_sb, %r_sptr;",
                    "    st.shared.b32 [%r_sptr], %r_val;",
                ]
            )
        phase1_lines.append("    bar.sync 0;")
        for ks in range(K1_steps):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * S1_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            phase1_lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            phase1_lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            phase1_lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            phase1_lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                bo0 = ni * 8 * S1_bytes + kbyte
                bo1 = bo0 + 16
                phase1_lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                phase1_lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                phase1_lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}};"
                )
    phase1_lines.append("    bar.sync 0;")

    # --- Scale inter-chunk FP32 accumulator by exp(dA_cs[r0]) and exp(dA_cs[r1]) ---
    scale_inter_lines: list[str] = [
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_r0, %r_i0, %r_tmp;",
        "    add.u32 %r_r0, %r_r0, %r_gid;",
        "    add.u32 %r_r1, %r_r0, 8;",
        "    shl.b32 %r_tmp, %r_r0, 2;",
        "    add.u32 %r_sptr, %r_base_da, %r_tmp;",
        "    ld.shared.f32 %f_t0, [%r_sptr];",
        f"    mul.f32 %f_t0, %f_t0, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_t0, %f_t0;",
        "    ld.shared.f32 %f_t1, [%r_sptr+32];",
        f"    mul.f32 %f_t1, %f_t1, {_LOG2E_HEX};",
        "    ex2.approx.ftz.f32 %f_t1, %f_t1;",
    ]
    for ni in range(N_rep):
        scale_inter_lines.extend(
            [
                f"    mul.f32 %acc_{ni}_0, %acc_{ni}_0, %f_t0;",
                f"    mul.f32 %acc_{ni}_1, %acc_{ni}_1, %f_t0;",
                f"    mul.f32 %acc_{ni}_2, %acc_{ni}_2, %f_t1;",
                f"    mul.f32 %acc_{ni}_3, %acc_{ni}_3, %f_t1;",
            ]
        )

    # --- Phase 2: Intra-chunk causal (L * dt * CB) @ X in 32-step K stages ---
    # Helper to emit one K=32 intra-chunk stage starting at j_base (0 or 32)
    x_p_mask = BN - 1
    x_p_shift = 5 if BN == 32 else 6
    x_j_step = 128 // BN  # 4 for BN=32, 2 for BN=64
    x_j_iters = 32 // x_j_step  # 8 or 16

    def _emit_intra_stage(tag: str, j_base: int) -> list[str]:
        lines: list[str] = [
            # Build sA[i_loc, j_loc] = bf16(M[i0 + i_loc, j_base + j_loc]) (32x32 = 8 elems/thread)
            "    and.b32 %r_jloc, %r_tid, 31;",
            "    shr.u32 %r_iloc0, %r_tid, 5;",
            f"    add.u32 %r_jabs, %r_jloc, {j_base};" if j_base else "    mov.u32 %r_jabs, %r_jloc;",
            "    shl.b32 %r_tmp, %r_jabs, 2;",
            "    add.u32 %r_sptr, %r_base_da, %r_tmp;",
            "    ld.shared.f32 %f_daj, [%r_sptr];",
            "    add.u32 %r_sptr, %r_base_dt, %r_tmp;",
            "    ld.shared.f32 %f_dtj, [%r_sptr];",
        ]
        for it in range(8):
            r_off = it * 4
            lines.extend(
                [
                    f"    add.u32 %r_iloc, %r_iloc0, {r_off};" if r_off else "    mov.u32 %r_iloc, %r_iloc0;",
                    "    add.u32 %r_iabs, %r_i0, %r_iloc;",
                    "    setp.le.u32 %p_inb, %r_jabs, %r_iabs;",
                    "    mov.b16 %h_v, 0;",
                    f"    @!%p_inb bra P2_SKIPM_{tag}_{it};",
                    # Load CB[bcg, iabs, jabs] (ONLY when jabs <= iabs -> never touches uninit upper triangle!)
                    f"    shl.b32 %r_tmp, %r_iabs, {q_shift};",
                    "    add.u32 %r_tmp, %r_tmp, %r_jabs;",
                    "    shl.b32 %r_tmp, %r_tmp, 2;",
                    "    cvt.u64.u32 %rd_tmp, %r_tmp;",
                    "    add.u64 %rd_ptr, %rd_cb_base, %rd_tmp;",
                    "    ld.global.f32 %f_cb, [%rd_ptr];",
                    "    shl.b32 %r_tmp, %r_iabs, 2;",
                    "    add.u32 %r_sptr, %r_base_da, %r_tmp;",
                    "    ld.shared.f32 %f_dai, [%r_sptr];",
                    "    sub.f32 %f_t0, %f_dai, %f_daj;",
                    f"    mul.f32 %f_t0, %f_t0, {_LOG2E_HEX};",
                    "    ex2.approx.ftz.f32 %f_t0, %f_t0;",
                    "    mul.f32 %f_t0, %f_t0, %f_dtj;",
                    "    mul.f32 %f_t0, %f_t0, %f_cb;",
                    "    cvt.rn.bf16.f32 %h_v, %f_t0;",
                    f"P2_SKIPM_{tag}_{it}:",
                    f"    mul.lo.u32 %r_sptr, %r_iloc, {S2_bytes};",
                    "    shl.b32 %r_tmp, %r_jloc, 1;",
                    "    add.u32 %r_sptr, %r_sptr, %r_tmp;",
                    "    add.u32 %r_sptr, %r_base_sa, %r_sptr;",
                    "    st.shared.u16 [%r_sptr], %h_v;",
                ]
            )
        # Load X[b, cQ + j_base + j_loc, h, p0 + ploc] -> sB[ploc, j_loc] (coalesced along p!)
        lines.extend(
            [
                f"    and.b32 %r_ploc, %r_tid, {x_p_mask};",
                f"    shr.u32 %r_j0_ld, %r_tid, {x_p_shift};",
                f"    mul.lo.u32 %r_sb_row, %r_ploc, {S2_bytes};",
                "    add.u32 %r_sb_row, %r_base_sb, %r_sb_row;",
            ]
        )
        for it in range(x_j_iters):
            j_off = it * x_j_step
            lines.extend(
                [
                    f"    add.u32 %r_jloc, %r_j0_ld, {j_off};" if j_off else "    mov.u32 %r_jloc, %r_j0_ld;",
                    f"    add.u32 %r_jabs, %r_jloc, {j_base};" if j_base else "    mov.u32 %r_jabs, %r_jloc;",
                    "    add.u32 %r_t, %r_t0, %r_jabs;",
                    "    setp.lt.u32 %p_inb, %r_t, %r_T;",
                    "    mov.b16 %h_v, 0;",
                    f"    @!%p_inb bra P2_SKIPX_{tag}_{it};",
                    "    cvt.u64.u32 %rd_tmp, %r_jabs;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_x_tstr;",
                    "    add.u64 %rd_ptr, %rd_x_ploc, %rd_tmp;",
                    "    ld.global.u16 %h_v, [%rd_ptr];",
                    f"P2_SKIPX_{tag}_{it}:",
                    "    shl.b32 %r_tmp, %r_jloc, 1;",
                    "    add.u32 %r_sptr, %r_sb_row, %r_tmp;",
                    "    st.shared.u16 [%r_sptr], %h_v;",
                ]
            )
        lines.append("    bar.sync 0;")
        # 2 K=16 MMA steps (stride S2_bytes)
        for ks in (0, 1):
            kbyte = ks * 32
            o0 = kbyte
            o1 = 8 * S2_bytes + kbyte
            o2 = o0 + 16
            o3 = o1 + 16
            lines.append(
                f"    ld.shared.b32 %ra0, [%r_sa_lane+{o0}];" if o0 else "    ld.shared.b32 %ra0, [%r_sa_lane];"
            )
            lines.append(f"    ld.shared.b32 %ra1, [%r_sa_lane+{o1}];")
            lines.append(f"    ld.shared.b32 %ra2, [%r_sa_lane+{o2}];")
            lines.append(f"    ld.shared.b32 %ra3, [%r_sa_lane+{o3}];")
            for ni in range(N_rep):
                bo0 = ni * 8 * S2_bytes + kbyte
                bo1 = bo0 + 16
                lines.append(
                    f"    ld.shared.b32 %rb0, [%r_sb_lane+{bo0}];"
                    if bo0
                    else "    ld.shared.b32 %rb0, [%r_sb_lane];"
                )
                lines.append(f"    ld.shared.b32 %rb1, [%r_sb_lane+{bo1}];")
                lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%acc_{ni}_0, %acc_{ni}_1, %acc_{ni}_2, %acc_{ni}_3}};"
                )
        return lines

    phase2_setup: list[str] = [
        # CB[bcg, 0, 0] base pointer
        f"    mul.wide.u32 %rd_tmp, %r_bcg, {Q * Q};",
        "    shl.b64 %rd_tmp, %rd_tmp, 2;",
        "    ld.param.u64 %rd_cb_base, [p_CB];",
        "    add.u64 %rd_cb_base, %rd_cb_base, %rd_tmp;",
        # X[b, t0, h, p0 + ploc] base pointer for this thread's ploc
        f"    and.b32 %r_ploc, %r_tid, {x_p_mask};",
        "    add.u32 %r_pabs, %r_p0, %r_ploc;",
        "    mul.wide.u32 %rd_tmp, %r_b, %r_T;",
        "    cvt.u64.u32 %rd_p, %r_t0;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_p, %r_H;",
        "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    cvt.u64.u32 %rd_h, %r_h;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_h;",
        f"    mul.lo.u64 %rd_tmp, %rd_tmp, {P};",
        "    cvt.u64.u32 %rd_p, %r_pabs;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_p;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        "    ld.param.u64 %rd_x_ploc, [p_x];",
        "    add.u64 %rd_x_ploc, %rd_x_ploc, %rd_tmp;",
        f"    mul.wide.u32 %rd_x_tstr, %r_H, {P * 2};",
        # MMA lane pointers for Phase 2 (stride S2_bytes)
        "    shl.b32 %r_tmp, %r_wm, 4;",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sa_lane, %r_tmp, {S2_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sa_lane, %r_sa_lane, %r_tmp;",
        "    add.u32 %r_sa_lane, %r_base_sa, %r_sa_lane;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_tmp, %r_tmp, %r_gid;",
        f"    mul.lo.u32 %r_sb_lane, %r_tmp, {S2_bytes};",
        "    shl.b32 %r_tmp, %r_tig, 2;",
        "    add.u32 %r_sb_lane, %r_sb_lane, %r_tmp;",
        "    add.u32 %r_sb_lane, %r_base_sb, %r_sb_lane;",
    ]
    phase2_lines = phase2_setup + _emit_intra_stage("S0", 0)
    if Q == 64:
        phase2_lines.extend(
            [
                "    setp.eq.u32 %p_inb, %r_mt, 0;",
                "    @%p_inb bra P2_DONE;",
                "    bar.sync 0;",
                *_emit_intra_stage("S1", 32),
                "P2_DONE:",
            ]
        )

    # --- Epilogue: optional + D * x (from sB!), optional * silu(z), BF16x2 store ---
    epi_lines: list[str] = [
        "    add.u32 %r_t0_out, %r_t0, %r_r0;",
        "    add.u32 %r_t1_out, %r_t0, %r_r1;",
        "    setp.lt.u32 %p_t0, %r_t0_out, %r_T;",
        "    setp.lt.u32 %p_t1, %r_t1_out, %r_T;",
        f"    mul.lo.u32 %r_tmp, %r_wn, {BN // 2};",
        "    add.u32 %r_pcol_loc, %r_tmp, %r_tig;",
        "    add.u32 %r_pcol_loc, %r_pcol_loc, %r_tig;",  # wn*(BN//2) + 2*tig
        "    add.u32 %r_pcol_abs, %r_p0, %r_pcol_loc;",
    ]
    if has_D:
        epi_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_D];",
                "    cvt.u64.u32 %rd_h, %r_h;",
                f"    shl.b64 %rd_tmp, %rd_h, {_elem_shift(d_norm)};",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                *_emit_load_scalar_f32("%f_D", "%rd_ptr", d_norm, "%h_v"),
                # In sB[p_loc, i_loc], i_loc for r0 is wm*16 + gid, for r1 is +8!
                "    shl.b32 %r_tmp, %r_wm, 4;",
                "    add.u32 %r_iloc, %r_tmp, %r_gid;",
                "    shl.b32 %r_iloc, %r_iloc, 1;",  # byte offset along j_loc
                f"    mul.lo.u32 %r_sb_d, %r_pcol_loc, {S2_bytes};",
                "    add.u32 %r_sb_d, %r_sb_d, %r_iloc;",
                "    add.u32 %r_sb_d, %r_base_sb, %r_sb_d;",
            ]
        )
        for ni in range(N_rep):
            o00 = ni * 8 * S2_bytes
            o01 = (ni * 8 + 1) * S2_bytes
            o10 = o00 + 16  # +8 BF16 along j_loc
            o11 = o01 + 16
            a00 = f"[%r_sb_d+{o00}]" if o00 else "[%r_sb_d]"
            epi_lines.extend(
                [
                    f"    ld.shared.u16 %h_v, {a00};",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_0, %f_D, %f_t0, %acc_{ni}_0;",
                    f"    ld.shared.u16 %h_v, [%r_sb_d+{o01}];",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_1, %f_D, %f_t0, %acc_{ni}_1;",
                    f"    ld.shared.u16 %h_v, [%r_sb_d+{o10}];",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_2, %f_D, %f_t0, %acc_{ni}_2;",
                    f"    ld.shared.u16 %h_v, [%r_sb_d+{o11}];",
                    "    cvt.f32.bf16 %f_t0, %h_v;",
                    f"    fma.rn.f32 %acc_{ni}_3, %f_D, %f_t0, %acc_{ni}_3;",
                ]
            )

    # Row byte offsets for out (and z if present): ((b*T + t_out)*H + h)*P + pcol_abs, * 2
    epi_lines.extend(
        [
            "    mul.wide.u32 %rd_off0, %r_b, %r_T;",
            "    cvt.u64.u32 %rd_p, %r_t0_out;",
            "    add.u64 %rd_off0, %rd_off0, %rd_p;",
            "    cvt.u64.u32 %rd_p, %r_H;",
            "    mul.lo.u64 %rd_off0, %rd_off0, %rd_p;",
            "    cvt.u64.u32 %rd_h, %r_h;",
            "    add.u64 %rd_off0, %rd_off0, %rd_h;",
            f"    mul.lo.u64 %rd_off0, %rd_off0, {P};",
            "    cvt.u64.u32 %rd_p, %r_pcol_abs;",
            "    add.u64 %rd_off0, %rd_off0, %rd_p;",
            "    shl.b64 %rd_off0, %rd_off0, 1;",
            f"    mul.wide.u32 %rd_tmp, %r_H, {8 * P * 2};",
            "    add.u64 %rd_off1, %rd_off0, %rd_tmp;",
        ]
    )
    if has_z:
        epi_lines.extend(
            [
                "    ld.param.u64 %rd_z0, [p_z];",
                "    add.u64 %rd_z1, %rd_z0, %rd_off1;",
                "    add.u64 %rd_z0, %rd_z0, %rd_off0;",
            ]
        )
        for ni in range(N_rep):
            col_b = ni * 16
            az0 = f"[%rd_z0+{col_b}]" if col_b else "[%rd_z0]"
            az1 = f"[%rd_z1+{col_b}]" if col_b else "[%rd_z1]"
            epi_lines.extend(
                [
                    "    mov.b32 %r_val, 0;",
                    f"    @%p_t0 ld.global.b32 %r_val, {az0};",
                    "    shl.b32 %r_lo, %r_val, 16;",
                    "    and.b32 %r_hi, %r_val, 0xFFFF0000;",
                    "    mov.b32 %f_t0, %r_lo;",
                    "    mov.b32 %f_t1, %r_hi;",
                    *_emit_silu_f32("%f_t0", "%f_t0"),
                    *_emit_silu_f32("%f_t1", "%f_t1"),
                    f"    mul.f32 %acc_{ni}_0, %acc_{ni}_0, %f_t0;",
                    f"    mul.f32 %acc_{ni}_1, %acc_{ni}_1, %f_t1;",
                    "    mov.b32 %r_val, 0;",
                    f"    @%p_t1 ld.global.b32 %r_val, {az1};",
                    "    shl.b32 %r_lo, %r_val, 16;",
                    "    and.b32 %r_hi, %r_val, 0xFFFF0000;",
                    "    mov.b32 %f_t0, %r_lo;",
                    "    mov.b32 %f_t1, %r_hi;",
                    *_emit_silu_f32("%f_t0", "%f_t0"),
                    *_emit_silu_f32("%f_t1", "%f_t1"),
                    f"    mul.f32 %acc_{ni}_2, %acc_{ni}_2, %f_t0;",
                    f"    mul.f32 %acc_{ni}_3, %acc_{ni}_3, %f_t1;",
                ]
            )

    epi_lines.extend(
        [
            "    ld.param.u64 %rd_o0, [p_out];",
            "    add.u64 %rd_o1, %rd_o0, %rd_off1;",
            "    add.u64 %rd_o0, %rd_o0, %rd_off0;",
        ]
    )
    for ni in range(N_rep):
        col_b = ni * 16
        ao0 = f"[%rd_o0+{col_b}]" if col_b else "[%rd_o0]"
        ao1 = f"[%rd_o1+{col_b}]" if col_b else "[%rd_o1]"
        epi_lines.extend(
            [
                f"    cvt.rn.bf16x2.f32 %r_val, %acc_{ni}_1, %acc_{ni}_0;",
                f"    @%p_t0 st.global.b32 {ao0}, %r_val;",
                f"    cvt.rn.bf16x2.f32 %r_val, %acc_{ni}_3, %acc_{ni}_2;",
                f"    @%p_t1 st.global.b32 {ao1}, %r_val;",
            ]
        )

    d_decls = "    .reg .u32 %r_sb_d;\n    .reg .f32 %f_D;" if has_D else ""
    z_decls = (
        "    .reg .pred %p_sz;\n    .reg .b32 %r_lo, %r_hi;\n    .reg .u64 %rd_z0, %rd_z1;\n    .reg .f32 %f_sz0, %f_sz1;"
        if has_z
        else ""
    )

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_x,
    .param .u64 p_C,
    .param .u64 p_dt_eff,
    .param .u64 p_dA_cs,
    .param .u64 p_states,
    .param .u64 p_CB,
    .param .u64 p_D,
    .param .u64 p_z,
    .param .u64 p_out,
    .param .u32 p_T,
    .param .u32 p_H,
    .param .u32 p_G,
    .param .u32 p_grp_sz,
    .param .u32 p_nchunks
)
.maxntid 128, 1, 1
{{
    .shared .align 16 .f32 sDA[{Q}];
    .shared .align 16 .f32 sDT[{Q}];
    .shared .align 16 .b8 sA[{sA_bytes}];
    .shared .align 16 .b8 sB[{sB_bytes}];

    .reg .pred %p_w, %p_inb, %p_t0, %p_t1;
    .reg .b16 %h_v;
    .reg .u32 %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_bch, %r_mt, %r_pt, %r_T, %r_H, %r_G, %r_gsz, %r_nc;
    .reg .u32 %r_h, %r_bc, %r_c, %r_b, %r_g, %r_bcg, %r_t0, %r_ti0, %r_i0, %r_p0;
    .reg .u32 %r_base_da, %r_base_dt, %r_base_sa, %r_base_sb, %r_sptr, %r_sa_lane, %r_sb_lane;
    .reg .u32 %r_wloc, %r_r0_ld, %r_wbyte, %r_fbyte, %r_row, %r_t, %r_r0, %r_r1;
    .reg .u32 %r_jloc, %r_iloc0, %r_iloc, %r_iabs, %r_jabs, %r_ploc, %r_pabs, %r_j0_ld, %r_sb_row;
    .reg .u32 %r_t0_out, %r_t1_out, %r_pcol_loc, %r_pcol_abs, %r_tmp;
    .reg .b32 %r_val, %ra0, %ra1, %ra2, %ra3, %rb0, %rb1;
    .reg .u64 %rd_c_base, %rd_c_tstr, %rd_h_base, %rd_cb_base, %rd_x_ploc, %rd_x_tstr;
    .reg .u64 %rd_wbyte, %rd_fbyte, %rd_ptr, %rd_tmp, %rd_g, %rd_h, %rd_p, %rd_off0, %rd_off1, %rd_o0, %rd_o1;
    .reg .f32 %f_t0, %f_t1, %f_dai, %f_daj, %f_dtj, %f_cb;
    .reg .f32 {acc_regs};
{d_decls}
{z_decls}

    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u32 %r_T, [p_T];
    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_gsz, [p_grp_sz];
    ld.param.u32 %r_nc, [p_nchunks];

{chr(10).join(decode_lines)}
    rem.u32 %r_h, %r_bch, %r_H;
    div.u32 %r_bc, %r_bch, %r_H;
    rem.u32 %r_c, %r_bc, %r_nc;
    div.u32 %r_b, %r_bc, %r_nc;
    div.u32 %r_g, %r_h, %r_gsz;
    mad.lo.u32 %r_bcg, %r_bc, %r_G, %r_g;

    shl.b32 %r_t0, %r_c, {q_shift};
    shl.b32 %r_i0, %r_mt, 5;
    mul.lo.u32 %r_p0, %r_pt, {BN};

    mov.u32 %r_base_da, sDA;
    mov.u32 %r_base_dt, sDT;
    mov.u32 %r_base_sa, sA;
    mov.u32 %r_base_sb, sB;

    // Load dA_cumsum[bch, 0..Q-1] and dt_eff[bch, 0..Q-1] into SMEM
    setp.lt.u32 %p_w, %r_tid, {Q};
    @!%p_w bra SKIP_META;
    cvt.u64.u32 %rd_tmp, %r_bch;
    shl.b64 %rd_tmp, %rd_tmp, {q_shift + 2};
    shl.b32 %r_tmp, %r_tid, 2;
    cvt.u64.u32 %rd_p, %r_tmp;
    add.u64 %rd_tmp, %rd_tmp, %rd_p;
    ld.param.u64 %rd_ptr, [p_dA_cs];
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_t0, [%rd_ptr];
    add.u32 %r_sptr, %r_base_da, %r_tmp;
    st.shared.f32 [%r_sptr], %f_t0;
    ld.param.u64 %rd_ptr, [p_dt_eff];
    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;
    ld.global.f32 %f_t1, [%rd_ptr];
    add.u32 %r_sptr, %r_base_dt, %r_tmp;
    st.shared.f32 [%r_sptr], %f_t1;
SKIP_META:

{zero_acc}
{chr(10).join(phase1_lines)}

{chr(10).join(scale_inter_lines)}

{chr(10).join(phase2_lines)}

{chr(10).join(epi_lines)}
    ret;
}}
"""


def ssd_step_ptx(
    target: str,
    *,
    headdim: int = 64,
    dstate: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_z: bool = False,
) -> str:
    """Emit pure-PTX zero-spill single-token fused recurrent Mamba-2 SSD decode kernel.

    Updates ``state[B, H, P, N]`` in-place in FP32 and writes ``out[B, H, P]`` in BF16 with
    0 shared memory, 0 barriers, 100% coalesced 128-byte state transactions, and 0-bit determinism.
    """
    tgt = _validate_target(target)
    P = _validate_headdim(headdim, "ssd_step_ptx")
    N = _validate_dstate(dstate, "ssd_step_ptx")
    dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", "ssd_step_ptx")
    bias_norm = _validate_f32_or_bf16(dt_bias_dtype, "dt_bias_dtype", "ssd_step_ptx")
    d_norm = _validate_f32_or_bf16(d_dtype, "d_dtype", "ssd_step_ptx")

    b_tag = f"_b{bias_norm[0]}" if has_dt_bias else ""
    sp_tag = "_sp" if dt_softplus else ""
    lim_tag = "_lim" if has_dt_limit else ""
    d_tag = f"_d{d_norm[0]}" if has_D else ""
    z_tag = "_z" if has_z else ""
    entry_name = f"sleek_ssd_step_p{P}_n{N}_{dt_norm}{b_tag}{sp_tag}{lim_tag}{d_tag}{z_tag}"

    P_chunks = P // 32  # 1, 2, or 4 (each CTA processes 32 rows of P)
    p_shift = 0 if P_chunks == 1 else (1 if P_chunks == 2 else 2)

    # Thread mapping for block=(256, 1, 1) (8 warps) over 32 rows of P:
    # - N == 16: 16 threads/row -> 2 rows/warp -> 16 rows/iter -> 2 iters
    # - N in (32, 64, 128): 32 threads/row -> 1 row/warp -> 8 rows/iter -> 4 iters, N//32 elems/lane
    if N == 16:
        n_per_lane = 1
        row_step = 16
        row_iters = 2
        bfly_offs = (8, 4, 2, 1)
        lane_map = """    and.b32 %r_nidx, %r_lane, 15;
    shr.u32 %r_tmp, %r_lane, 4;
    shl.b32 %r_row0, %r_warp, 1;
    add.u32 %r_row0, %r_row0, %r_tmp;"""
    else:
        n_per_lane = N // 32  # 1, 2, or 4
        row_step = 8
        row_iters = 4
        bfly_offs = (16, 8, 4, 2, 1)
        lane_map = """    mov.u32 %r_nidx, %r_lane;
    mov.u32 %r_row0, %r_warp;"""

    if p_shift == 0:
        cta_decode = """    mov.u32 %r_p0, 0;
    mov.u32 %r_bh, %r_cta;"""
    else:
        cta_decode = f"""    and.b32 %r_p0, %r_cta, {P_chunks - 1};
    shl.b32 %r_p0, %r_p0, 5;
    shr.u32 %r_bh, %r_cta, {p_shift};"""

    # Compute dt_eff and decay = exp(dt_eff * A[h])
    dt_lines = [
        "    ld.param.u64 %rd_ptr, [p_dt];",
        "    cvt.u64.u32 %rd_tmp, %r_bh;",
        f"    shl.b64 %rd_tmp, %rd_tmp, {_elem_shift(dt_norm)};",
        "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
        *_emit_load_scalar_f32("%f_dt", "%rd_ptr", dt_norm, "%h_tmp"),
    ]
    if has_dt_bias:
        dt_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_dt_bias];",
                "    cvt.u64.u32 %rd_tmp, %r_h;",
                f"    shl.b64 %rd_tmp, %rd_tmp, {_elem_shift(bias_norm)};",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                *_emit_load_scalar_f32("%f_bias", "%rd_ptr", bias_norm, "%h_tmp"),
                "    add.f32 %f_dt, %f_dt, %f_bias;",
            ]
        )
    if dt_softplus:
        dt_lines.extend(_emit_softplus_f32("%f_dt"))
    if has_dt_limit:
        dt_lines.extend(
            [
                "    ld.param.f32 %f_dt_min, [p_dt_min];",
                "    ld.param.f32 %f_dt_max, [p_dt_max];",
                "    max.NaN.f32 %f_dt, %f_dt, %f_dt_min;",
                "    min.NaN.f32 %f_dt, %f_dt, %f_dt_max;",
            ]
        )
    dt_lines.extend(
        [
            "    ld.param.u64 %rd_ptr, [p_A];",
            "    cvt.u64.u32 %rd_tmp, %r_h;",
            "    shl.b64 %rd_tmp, %rd_tmp, 2;",
            "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
            "    ld.global.f32 %f_A, [%rd_ptr];",
            "    mul.f32 %f_dec, %f_dt, %f_A;",
            f"    mul.f32 %f_dec, %f_dec, {_LOG2E_HEX};",
            "    ex2.approx.ftz.f32 %f_dec, %f_dec;",
        ]
    )
    if has_D:
        dt_lines.extend(
            [
                "    ld.param.u64 %rd_ptr, [p_D];",
                "    cvt.u64.u32 %rd_tmp, %r_h;",
                f"    shl.b64 %rd_tmp, %rd_tmp, {_elem_shift(d_norm)};",
                "    add.u64 %rd_ptr, %rd_ptr, %rd_tmp;",
                *_emit_load_scalar_f32("%f_D", "%rd_ptr", d_norm, "%h_tmp"),
            ]
        )

    # Load thread's N_per_lane elements of B[b, g, n] and C[b, g, n] into registers ONCE
    bc_regs = ", ".join(f"%fb{k}, %fc{k}" for k in range(n_per_lane))
    bc_load_lines: list[str] = [
        f"    mul.wide.u32 %rd_tmp, %r_bg, {N};",
        "    cvt.u64.u32 %rd_n, %r_nidx;",
        "    add.u64 %rd_tmp, %rd_tmp, %rd_n;",
        "    shl.b64 %rd_tmp, %rd_tmp, 1;",
        "    ld.param.u64 %rd_B, [p_B];",
        "    add.u64 %rd_B, %rd_B, %rd_tmp;",
        "    ld.param.u64 %rd_C, [p_C];",
        "    add.u64 %rd_C, %rd_C, %rd_tmp;",
    ]
    for k in range(n_per_lane):
        off = k * 32 * 2
        ab = f"[%rd_B+{off}]" if off else "[%rd_B]"
        ac = f"[%rd_C+{off}]" if off else "[%rd_C]"
        bc_load_lines.extend(
            [
                f"    ld.global.u16 %h_tmp, {ab};",
                f"    cvt.f32.bf16 %fb{k}, %h_tmp;",
                f"    ld.global.u16 %h_tmp, {ac};",
                f"    cvt.f32.bf16 %fc{k}, %h_tmp;",
            ]
        )

    # Row loop over 32 P-rows assigned to CTA
    row_loop_lines: list[str] = [
        "    add.u32 %r_p, %r_p0, %r_row0;",
        # Base pointers for p = p0 + row0:
        # x/z/out offset = (bh * P + p) * 2
        f"    mul.wide.u32 %rd_xp_off, %r_bh, {P};",
        "    cvt.u64.u32 %rd_tmp, %r_p;",
        "    add.u64 %rd_xp_off, %rd_xp_off, %rd_tmp;",
        "    shl.b64 %rd_xp_off, %rd_xp_off, 1;",
        "    ld.param.u64 %rd_x, [p_x];",
        "    add.u64 %rd_x, %rd_x, %rd_xp_off;",
        "    ld.param.u64 %rd_out, [p_out];",
        "    add.u64 %rd_out, %rd_out, %rd_xp_off;",
        # state offset = ((bh * P + p) * N + nidx) * 4
        f"    mul.wide.u32 %rd_st_off, %r_bh, {P};",
        "    add.u64 %rd_st_off, %rd_st_off, %rd_tmp;",
        f"    mul.lo.u64 %rd_st_off, %rd_st_off, {N};",
        "    add.u64 %rd_st_off, %rd_st_off, %rd_n;",
        "    shl.b64 %rd_st_off, %rd_st_off, 2;",
        "    ld.param.u64 %rd_st, [p_state];",
        "    add.u64 %rd_st, %rd_st, %rd_st_off;",
    ]
    if has_z:
        row_loop_lines.extend(
            [
                "    ld.param.u64 %rd_z, [p_z];",
                "    add.u64 %rd_z, %rd_z, %rd_xp_off;",
            ]
        )
    row_loop_lines.append("    setp.eq.u32 %p_wout, %r_nidx, 0;")

    for it in range(row_iters):
        x_off = it * row_step * 2
        s_off_base = it * row_step * N * 4
        ax = f"[%rd_x+{x_off}]" if x_off else "[%rd_x]"
        ao = f"[%rd_out+{x_off}]" if x_off else "[%rd_out]"
        row_loop_lines.extend(
            [
                f"    ld.global.u16 %h_tmp, {ax};",
                "    cvt.f32.bf16 %f_x, %h_tmp;",
                "    mul.f32 %f_dtx, %f_dt, %f_x;",
                "    mov.f32 %f_y, 0f00000000;",
            ]
        )
        for k in range(n_per_lane):
            soff = s_off_base + k * 32 * 4
            ast = f"[%rd_st+{soff}]" if soff else "[%rd_st]"
            row_loop_lines.extend(
                [
                    f"    ld.global.f32 %f_s, {ast};",
                    f"    mul.f32 %f_u, %f_dtx, %fb{k};",
                    "    fma.rn.f32 %f_s, %f_dec, %f_s, %f_u;",
                    f"    st.global.f32 {ast}, %f_s;",
                    f"    fma.rn.f32 %f_y, %f_s, %fc{k}, %f_y;",
                ]
            )
        for off in bfly_offs:
            row_loop_lines.append(f"    shfl.sync.bfly.b32 %f_shf, %f_y, {off}, 0x1F, 0xFFFFFFFF;")
            row_loop_lines.append("    add.f32 %f_y, %f_y, %f_shf;")
        if has_D:
            row_loop_lines.append("    fma.rn.f32 %f_y, %f_D, %f_x, %f_y;")
        if has_z:
            az = f"[%rd_z+{x_off}]" if x_off else "[%rd_z]"
            row_loop_lines.extend(
                [
                    "    @!%p_wout bra SKIP_Z_" + str(it) + ";",
                    f"    ld.global.u16 %h_tmp, {az};",
                    "    cvt.f32.bf16 %f_z, %h_tmp;",
                    *_emit_silu_f32("%f_z", "%f_z"),
                    "    mul.f32 %f_y, %f_y, %f_z;",
                    "    cvt.rn.bf16.f32 %h_tmp, %f_y;",
                    f"    st.global.u16 {ao}, %h_tmp;",
                    "SKIP_Z_" + str(it) + ":",
                ]
            )
        else:
            row_loop_lines.extend(
                [
                    "    cvt.rn.bf16.f32 %h_tmp, %f_y;",
                    f"    @%p_wout st.global.u16 {ao}, %h_tmp;",
                ]
            )

    bias_decls = "    .reg .f32 %f_bias;" if has_dt_bias else ""
    sp_decls = (
        "    .reg .pred %p_sp_hi, %p_sp_lo;\n    .reg .f32 %f_sp_c, %f_sp_e, %f_sp_t, %f_sp_l;"
        if dt_softplus
        else ""
    )
    lim_decls = "    .reg .f32 %f_dt_min, %f_dt_max;" if has_dt_limit else ""
    d_decls = "    .reg .f32 %f_D;" if has_D else ""
    z_decls = "    .reg .pred %p_sz;\n    .reg .u64 %rd_z;\n    .reg .f32 %f_z, %f_sz0, %f_sz1;" if has_z else ""

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_x,
    .param .u64 p_dt,
    .param .u64 p_A,
    .param .u64 p_B,
    .param .u64 p_C,
    .param .u64 p_state,
    .param .u64 p_D,
    .param .u64 p_z,
    .param .u64 p_dt_bias,
    .param .u64 p_out,
    .param .u32 p_H,
    .param .u32 p_G,
    .param .u32 p_grp_sz,
    .param .f32 p_dt_min,
    .param .f32 p_dt_max
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_wout;
    .reg .b16 %h_tmp;
    .reg .u32 %r_cta, %r_tid, %r_warp, %r_lane, %r_nidx, %r_row0, %r_p0, %r_p;
    .reg .u32 %r_bh, %r_H, %r_G, %r_gsz, %r_h, %r_b, %r_g, %r_bg, %r_tmp;
    .reg .u64 %rd_ptr, %rd_tmp, %rd_n, %rd_B, %rd_C, %rd_x, %rd_out, %rd_st, %rd_xp_off, %rd_st_off;
    .reg .f32 %f_dt, %f_A, %f_dec, %f_x, %f_dtx, %f_s, %f_u, %f_y, %f_shf;
    .reg .f32 {bc_regs};
{bias_decls}
{sp_decls}
{lim_decls}
{d_decls}
{z_decls}

    mov.u32 %r_cta, %ctaid.x;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u32 %r_H, [p_H];
    ld.param.u32 %r_G, [p_G];
    ld.param.u32 %r_gsz, [p_grp_sz];

{cta_decode}
    rem.u32 %r_h, %r_bh, %r_H;
    div.u32 %r_b, %r_bh, %r_H;
    div.u32 %r_g, %r_h, %r_gsz;
    mad.lo.u32 %r_bg, %r_b, %r_G, %r_g;

{lane_map}

{chr(10).join(dt_lines)}

{chr(10).join(bc_load_lines)}

{chr(10).join(row_loop_lines)}
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 2. Cached NativeKernel Compilation Helpers (0 B spills + fence_lint enforced)
# ---------------------------------------------------------------------------


def _get_cumsum_kernel(
    target: str,
    chunk_size: int,
    dt_dtype: str,
    has_dt_bias: bool,
    dt_bias_dtype: str,
    dt_softplus: bool,
    has_dt_limit: bool,
) -> NativeKernel:
    b_tag = f"_b{dt_bias_dtype[0]}" if has_dt_bias else ""
    sp_tag = "_sp" if dt_softplus else ""
    lim_tag = "_lim" if has_dt_limit else ""
    kname = f"sleek_ssd_chunk_cumsum_q{chunk_size}_{dt_dtype}{b_tag}{sp_tag}{lim_tag}"

    def _compile() -> bytes:
        ptx = ssd_chunk_cumsum_ptx(
            target,
            chunk_size=chunk_size,
            dt_dtype=dt_dtype,
            has_dt_bias=has_dt_bias,
            dt_bias_dtype=dt_bias_dtype,
            dt_softplus=dt_softplus,
            has_dt_limit=has_dt_limit,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm",
        ("cumsum", target, chunk_size, dt_dtype, has_dt_bias, dt_bias_dtype, dt_softplus, has_dt_limit),
        kname,
        _compile,
    )


def _get_chunk_state_kernel(target: str, chunk_size: int, headdim: int, dstate: int) -> NativeKernel:
    kname = f"sleek_ssd_chunk_state_q{chunk_size}_p{headdim}_n{dstate}"

    def _compile() -> bytes:
        ptx = ssd_chunk_state_ptx(target, chunk_size=chunk_size, headdim=headdim, dstate=dstate)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm", ("chunk_state", target, chunk_size, headdim, dstate), kname, _compile)


def _get_state_passing_kernel(target: str) -> NativeKernel:
    kname = "sleek_ssd_state_passing_f32"

    def _compile() -> bytes:
        ptx = ssd_state_passing_ptx(target)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm", ("state_passing", target), kname, _compile)


def _get_chunk_cb_kernel(target: str, chunk_size: int, dstate: int) -> NativeKernel:
    kname = f"sleek_ssd_chunk_cb_q{chunk_size}_n{dstate}"

    def _compile() -> bytes:
        ptx = ssd_chunk_cb_ptx(target, chunk_size=chunk_size, dstate=dstate)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("ssm", ("chunk_cb", target, chunk_size, dstate), kname, _compile)


def _get_chunk_scan_out_kernel(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_D: bool,
    d_dtype: str,
    has_z: bool,
) -> NativeKernel:
    d_tag = f"_d{d_dtype[0]}" if has_D else ""
    z_tag = "_z" if has_z else ""
    kname = f"sleek_ssd_chunk_scan_out_q{chunk_size}_p{headdim}_n{dstate}{d_tag}{z_tag}"

    def _compile() -> bytes:
        ptx = ssd_chunk_scan_output_ptx(
            target,
            chunk_size=chunk_size,
            headdim=headdim,
            dstate=dstate,
            has_D=has_D,
            d_dtype=d_dtype,
            has_z=has_z,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm",
        ("chunk_scan_out", target, chunk_size, headdim, dstate, has_D, d_dtype, has_z),
        kname,
        _compile,
    )


def _get_step_kernel(
    target: str,
    headdim: int,
    dstate: int,
    dt_dtype: str,
    has_dt_bias: bool,
    dt_bias_dtype: str,
    dt_softplus: bool,
    has_dt_limit: bool,
    has_D: bool,
    d_dtype: str,
    has_z: bool,
) -> NativeKernel:
    b_tag = f"_b{dt_bias_dtype[0]}" if has_dt_bias else ""
    sp_tag = "_sp" if dt_softplus else ""
    lim_tag = "_lim" if has_dt_limit else ""
    d_tag = f"_d{d_dtype[0]}" if has_D else ""
    z_tag = "_z" if has_z else ""
    kname = f"sleek_ssd_step_p{headdim}_n{dstate}_{dt_dtype}{b_tag}{sp_tag}{lim_tag}{d_tag}{z_tag}"

    def _compile() -> bytes:
        ptx = ssd_step_ptx(
            target,
            headdim=headdim,
            dstate=dstate,
            dt_dtype=dt_dtype,
            has_dt_bias=has_dt_bias,
            dt_bias_dtype=dt_bias_dtype,
            dt_softplus=dt_softplus,
            has_dt_limit=has_dt_limit,
            has_D=has_D,
            d_dtype=d_dtype,
            has_z=has_z,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "ssm",
        (
            "step",
            target,
            headdim,
            dstate,
            dt_dtype,
            has_dt_bias,
            dt_bias_dtype,
            dt_softplus,
            has_dt_limit,
            has_D,
            d_dtype,
            has_z,
        ),
        kname,
        _compile,
    )


# ---------------------------------------------------------------------------
# 3. Pre-allocated CUDAGraph-Safe SSDWorkspace
# ---------------------------------------------------------------------------


def _validate_ssd_dims(
    batch_size: int,
    seq_len: int,
    nheads: int,
    ngroups: int,
    headdim: int,
    dstate: int,
    chunk_size: int,
    fn_name: str,
) -> tuple[int, int, int, int, int, int, int, int]:
    B = _require_int_dim(batch_size, "batch_size", fn_name)
    T = _require_int_dim(seq_len, "seq_len", fn_name)
    H = _require_int_dim(nheads, "nheads", fn_name)
    G = _require_int_dim(ngroups, "ngroups", fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    Q = _validate_chunk_size(chunk_size, fn_name)
    if B <= 0 or T <= 0 or H <= 0 or G <= 0:
        raise ValueError(f"{fn_name}: B, T, H, G must all be >= 1, got B={B}, T={T}, H={H}, G={G}")
    if T > _MAX_SEQ_LEN:
        raise ValueError(f"{fn_name}: seq_len ({T}) exceeds maximum supported length {_MAX_SEQ_LEN}")
    if (H % G) != 0:
        raise ValueError(f"{fn_name}: nheads ({H}) must be divisible by ngroups ({G})")
    nchunks = (T + Q - 1) // Q
    return B, T, H, G, P, N, Q, nchunks


class SSDWorkspace:
    """Pre-allocated FP32 intermediate workspace for zero-allocation ``mamba2_ssd_chunk_scan``.

    Holds the 4 intermediate FP32 buffers (``dt_eff``, ``dA_cumsum``, ``chunk_states``, ``cb``)
    so ``mamba2_ssd_chunk_scan(..., out=..., workspace=ws)`` performs 0 dynamic allocations and
    0 host syncs during ``sleek.cuda.CUDAGraph`` or ``torch.cuda.CUDAGraph`` capture and replay.
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        chunk_size: int,
        dt_eff: Any,
        dA_cumsum: Any,
        chunk_states: Any,
        cb: Any,
    ) -> None:
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDWorkspace"
        )
        self.batch_size = B
        self.seq_len = T
        self.nheads = H
        self.ngroups = G
        self.headdim = P
        self.dstate = N
        self.chunk_size = Q
        self.nchunks = nchunks
        self.dt_eff = dt_eff
        self.dA_cumsum = dA_cumsum
        self.chunk_states = chunk_states
        self.cb = cb
        self.validate(B, T, H, G, P, N, chunk_size=Q)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        chunk_size: int = 64,
        ref: Any = None,
    ) -> "SSDWorkspace":
        """Allocate a fresh ``SSDWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor`` if ``ref=None``)."""
        if _capture.depth:
            raise CaptureError(
                "SSDWorkspace.allocate: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate SSDWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDWorkspace.allocate"
        )
        if ref is None:
            from .._dtype import float32 as _f32
            from .._tensor import empty as _empty

            def _alloc(shape: tuple[int, ...]) -> Any:
                return _empty(shape, dtype=_f32, device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("SSDWorkspace.allocate: ref tensor must live on CUDA")
            ref_dev = _check_same_cuda_device([("ref", ref)], "SSDWorkspace.allocate")
            _check_primary_cuda_device(ref_dev, "SSDWorkspace.allocate")

            def _alloc(shape: tuple[int, ...]) -> Any:
                return alloc_like(ref, shape, dtype="float32")

        return cls(
            batch_size=B,
            seq_len=T,
            nheads=H,
            ngroups=G,
            headdim=P,
            dstate=N,
            chunk_size=Q,
            dt_eff=_alloc((B, nchunks, H, Q)),
            dA_cumsum=_alloc((B, nchunks, H, Q)),
            chunk_states=_alloc((B, nchunks, H, P, N)),
            cb=_alloc((B, nchunks, G, Q, Q)),
        )

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        chunk_size: int = 64,
    ) -> None:
        """Validate workspace buffer shapes, dtypes, CUDA residency, device match, writability, aliasing, and alignment."""
        B, _T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDWorkspace.validate"
        )
        expected = (
            ("dt_eff", self.dt_eff, (B, nchunks, H, Q)),
            ("dA_cumsum", self.dA_cumsum, (B, nchunks, H, Q)),
            ("chunk_states", self.chunk_states, (B, nchunks, H, P, N)),
            ("cb", self.cb, (B, nchunks, G, Q, Q)),
        )
        for name, buf, want_shape in expected:
            _check_cuda_tensor(f"workspace.{name}", buf, ("float32",), "SSDWorkspace.validate")
            _check_writable(f"workspace.{name}", buf, "SSDWorkspace.validate")
            got_shape = tuple(int(x) for x in buf.shape)
            if got_shape != want_shape:
                raise ValueError(
                    f"SSDWorkspace.validate: workspace.{name} shape {got_shape} != expected {want_shape}"
                )
        ws_items = tuple((f"workspace.{name}", buf) for name, buf, _ in expected)
        ws_dev = _check_same_cuda_device(ws_items, "SSDWorkspace.validate")
        _check_primary_cuda_device(ws_dev, "SSDWorkspace.validate")
        for i in range(len(ws_items)):
            n1, b1 = ws_items[i]
            for j in range(i + 1, len(ws_items)):
                n2, b2 = ws_items[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(
                        f"SSDWorkspace.validate: {n1} and {n2} must not alias or overlap in memory"
                    )
        if (int(self.dt_eff.data_ptr()) % 4) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.dt_eff pointer must be 4-byte aligned")
        if (int(self.dA_cumsum.data_ptr()) % 4) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.dA_cumsum pointer must be 4-byte aligned")
        if (int(self.chunk_states.data_ptr()) % 16) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.chunk_states pointer must be 16-byte aligned")
        if (int(self.cb.data_ptr()) % 8) != 0:
            raise ValueError("SSDWorkspace.validate: workspace.cb pointer must be 8-byte aligned")

    @property
    def nbytes(self) -> int:
        total = 0
        for buf in (self.dt_eff, self.dA_cumsum, self.chunk_states, self.cb):
            total += int(buf.numel()) * int(buf.element_size())
        return total

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"SSDWorkspace(B={self.batch_size}, T={self.seq_len}, nchunks={self.nchunks}, "
            f"H={self.nheads}, G={self.ngroups}, P={self.headdim}, N={self.dstate}, "
            f"Q={self.chunk_size}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Points (Chunk-Scan Prefill & Recurrent Decode Step)
# ---------------------------------------------------------------------------


def mamba2_ssd_chunk_scan(
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    *,
    chunk_size: int = 64,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: Any = None,
    return_final_states: bool = False,
    out: Any = None,
    final_states_out: Any = None,
    workspace: SSDWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run exact 4-stage Blackwell Tensor-Core Mamba-2 SSD chunked scan.

    Arguments:
      - ``x``: ``[B, T, H, P]`` (``bfloat16``) input sequence.
      - ``dt``: ``[B, T, H]`` (``float32`` or ``bfloat16``) discretization step sizes.
      - ``A``: ``[H]`` (``float32``) diagonal state transition parameters (typically negative).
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
      - ``out`` / ``final_states_out`` / ``workspace``: optional pre-allocated buffers for
        0-allocation ``CUDAGraph`` capture and replay.
    """
    fn = "mamba2_ssd_chunk_scan"
    if len(x.shape) != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {tuple(x.shape)}")
    B, T, H, P = (int(v) for v in x.shape)
    if len(dt.shape) != 3 or tuple(int(v) for v in dt.shape) != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or int(A.shape[0]) != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 4 or len(C_ssm.shape) != 4:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 4-D [B, T, G, N], got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, Tb, G, N = (int(v) for v in B_ssm.shape)
    if (Bb, Tb) != (B, T) or tuple(int(v) for v in C_ssm.shape) != (B, T, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, T, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(B, T, H, G, P, N, chunk_size, fn)
    group_size = H // G

    p_tiles_cs = P // min(P, 64)
    n_tiles_cs = N // min(N, 64)
    pn = P * N
    if (pn % 512) != 0:
        raise ValueError(f"{fn}: P * N ({pn}) must be divisible by 512")
    pn_blocks = pn // 512
    cb_tiles = 1 if Q == 32 else 3
    m_tiles_out = Q // 32
    p_tiles_out = P // min(P, 64)

    grid_cumsum = B * nchunks * H
    grid_cstate = B * nchunks * H * p_tiles_cs * n_tiles_cs
    grid_spass = B * H * pn_blocks
    grid_cb = B * nchunks * G * cb_tiles
    grid_out = B * nchunks * H * m_tiles_out * p_tiles_out
    _validate_grid_x(grid_cumsum, "cumsum", fn)
    _validate_grid_x(grid_cstate, "chunk_state", fn)
    _validate_grid_x(grid_spass, "state_passing", fn)
    _validate_grid_x(grid_cb, "chunk_cb", fn)
    _validate_grid_x(grid_out, "chunk_scan_out", fn)

    _check_cuda_tensor("x", x, ("bfloat16",), fn)
    dt_dt = _check_cuda_tensor("dt", dt, _FP32_OR_BF16, fn)
    _check_cuda_tensor("A", A, ("float32",), fn)
    _check_cuda_tensor("B_ssm", B_ssm, ("bfloat16",), fn)
    _check_cuda_tensor("C_ssm", C_ssm, ("bfloat16",), fn)
    if (int(B_ssm.data_ptr()) % 4) != 0 or (int(C_ssm.data_ptr()) % 4) != 0:
        raise ValueError(f"{fn}: B_ssm and C_ssm pointers must be 4-byte aligned")

    dt_lo, dt_hi, has_dt_limit = _validate_dt_limit(dt_limit, fn)

    read_inputs: list[tuple[str, Any]] = [
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
    ]

    has_dt_bias = dt_bias is not None
    dt_bias_dt = "float32"
    if has_dt_bias:
        if len(dt_bias.shape) != 1 or int(dt_bias.shape[0]) != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        dt_bias_dt = _check_cuda_tensor("dt_bias", dt_bias, _FP32_OR_BF16, fn)
        read_inputs.append(("dt_bias", dt_bias))

    has_D = D is not None
    d_dt = "float32"
    if has_D:
        if len(D.shape) != 1 or int(D.shape[0]) != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        d_dt = _check_cuda_tensor("D", D, _FP32_OR_BF16, fn)
        read_inputs.append(("D", D))

    has_z = z is not None
    if has_z:
        if tuple(int(v) for v in z.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {tuple(z.shape)}")
        _check_cuda_tensor("z", z, ("bfloat16",), fn)
        if (int(z.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")
        read_inputs.append(("z", z))

    if initial_states is not None:
        if tuple(int(v) for v in initial_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: initial_states must have shape {(B, H, P, N)}, got {tuple(initial_states.shape)}"
            )
        _check_cuda_tensor("initial_states", initial_states, ("float32",), fn)
        read_inputs.append(("initial_states", initial_states))

    # Validate caller-supplied outputs and workspace before any allocation or launch
    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, T, H, P)}")
        _check_cuda_tensor("out", out, ("bfloat16",), fn)
        _check_writable("out", out, fn)
        if (int(out.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: out pointer must be 4-byte aligned")

    if final_states_out is not None:
        if tuple(int(v) for v in final_states_out.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: final_states_out shape {tuple(final_states_out.shape)} != expected {(B, H, P, N)}"
            )
        _check_cuda_tensor("final_states_out", final_states_out, ("float32",), fn)
        _check_writable("final_states_out", final_states_out, fn)

    if workspace is not None:
        if not isinstance(workspace, SSDWorkspace):
            raise TypeError(f"{fn}: workspace must be an SSDWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, H, G, P, N, chunk_size=Q)

    provided_written: list[tuple[str, Any]] = []
    if out is not None:
        provided_written.append(("out", out))
    if final_states_out is not None:
        provided_written.append(("final_states_out", final_states_out))
    if workspace is not None:
        provided_written.extend(
            [
                ("workspace.dt_eff", workspace.dt_eff),
                ("workspace.dA_cumsum", workspace.dA_cumsum),
                ("workspace.chunk_states", workspace.chunk_states),
                ("workspace.cb", workspace.cb),
            ]
        )

    dev_idx = _check_same_cuda_device([*read_inputs, *provided_written], fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(provided_written)):
        wn1, wb1 = provided_written[i]
        for j in range(i + 1, len(provided_written)):
            wn2, wb2 = provided_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                if wn1 == "final_states_out" and rn == "initial_states" and _is_exact_same_buffer(wb1, rb):
                    continue
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref([*read_inputs, *provided_written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    need_out = out is None
    need_fin = final_states_out is None and return_final_states
    need_ws = workspace is None
    if need_out or need_fin or need_ws:
        if _capture.depth:
            if need_out:
                raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
            if need_fin:
                raise CaptureError(
                    f"{fn}: 'final_states_out' must be pre-allocated during CUDA Graph capture "
                    "when return_final_states=True"
                )
            raise CaptureError(f"{fn}: 'workspace' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            if need_out:
                out = alloc_like(alloc_ref, (B, T, H, P), dtype="bfloat16")
                _record_foreign_stream(out, foreign_ext)
            if need_fin:
                final_states_out = alloc_like(alloc_ref, (B, H, P, N), dtype="float32")
                _record_foreign_stream(final_states_out, foreign_ext)
            if need_ws:
                workspace = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=alloc_ref)
                for ws_b in (workspace.dt_eff, workspace.dA_cumsum, workspace.chunk_states, workspace.cb):
                    _record_foreign_stream(ws_b, foreign_ext)

    _launch_fwd_intermediates(
        x=x,
        dt=dt,
        A=A,
        B_ssm=B_ssm,
        C_ssm=C_ssm,
        workspace=workspace,
        B=B,
        T=T,
        H=H,
        G=G,
        P=P,
        N=N,
        Q=Q,
        nchunks=nchunks,
        dt_dt=dt_dt,
        dt_bias=dt_bias,
        dt_bias_dt=dt_bias_dt,
        dt_softplus=bool(dt_softplus),
        dt_lo=dt_lo,
        dt_hi=dt_hi,
        has_dt_limit=has_dt_limit,
        initial_states=initial_states,
        final_states_out=final_states_out,
        eff_target=eff_target,
        eff_stream=eff_stream,
    )

    # Stage 4b: Fused inter + intra + D + SiLU(z) -> out (Tensor Core m16n8k16)
    k_out = _get_chunk_scan_out_kernel(eff_target, Q, P, N, has_D, d_dt, has_z)
    null_ptr = ("u64", 0)
    k_out.launch(
        grid=(grid_out, 1, 1),
        block=(128, 1, 1),
        args=[
            x,
            C_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            workspace.chunk_states,
            workspace.cb,
            D if has_D else null_ptr,
            z if has_z else null_ptr,
            out,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    _bump_version(out)
    if final_states_out is not None:
        _bump_version(final_states_out)

    return (out, final_states_out) if return_final_states else out


def _launch_fwd_intermediates(
    *,
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    workspace: SSDWorkspace,
    B: int,
    T: int,
    H: int,
    G: int,
    P: int,
    N: int,
    Q: int,
    nchunks: int,
    dt_dt: str,
    dt_bias: Any,
    dt_bias_dt: str,
    dt_softplus: bool,
    dt_lo: float,
    dt_hi: float,
    has_dt_limit: bool,
    initial_states: Any,
    final_states_out: Any,
    eff_target: str,
    eff_stream: Any,
) -> None:
    """Launch forward Stages 1, 2, 3, 4a populating ``workspace`` (shared by forward and backward)."""
    group_size = H // G
    p_tiles_cs = P // min(P, 64)
    n_tiles_cs = N // min(N, 64)
    pn = P * N
    pn_blocks = pn // 512
    cb_tiles = 1 if Q == 32 else 3

    grid_cumsum = B * nchunks * H
    grid_cstate = B * nchunks * H * p_tiles_cs * n_tiles_cs
    grid_spass = B * H * pn_blocks
    grid_cb = B * nchunks * G * cb_tiles

    has_dt_bias = dt_bias is not None
    k_cumsum = _get_cumsum_kernel(eff_target, Q, dt_dt, has_dt_bias, dt_bias_dt, dt_softplus, has_dt_limit)
    k_cstate = _get_chunk_state_kernel(eff_target, Q, P, N)
    k_spass = _get_state_passing_kernel(eff_target)
    k_cb = _get_chunk_cb_kernel(eff_target, Q, N)

    null_ptr = ("u64", 0)
    dt_bias_arg = dt_bias if has_dt_bias else null_ptr
    init_arg = initial_states if initial_states is not None else null_ptr
    final_arg = final_states_out if final_states_out is not None else null_ptr

    # Stage 1: Chunk cumsum -> workspace.dt_eff, workspace.dA_cumsum
    k_cumsum.launch(
        grid=(grid_cumsum, 1, 1),
        block=(Q, 1, 1),
        args=[
            dt,
            A,
            dt_bias_arg,
            workspace.dt_eff,
            workspace.dA_cumsum,
            int(T),
            int(H),
            int(nchunks),
            float(dt_lo),
            float(dt_hi),
        ],
        stream=eff_stream,
    )

    # Stage 2: Local chunk states -> workspace.chunk_states (Tensor Core m16n8k16)
    k_cstate.launch(
        grid=(grid_cstate, 1, 1),
        block=(128, 1, 1),
        args=[
            x,
            B_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            workspace.chunk_states,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    # Stage 3: Sequential FP32 inter-chunk state passing (in-place -> chunk_in_states + optional final_states)
    k_spass.launch(
        grid=(grid_spass, 1, 1),
        block=(128, 1, 1),
        args=[
            workspace.chunk_states,
            workspace.dA_cumsum,
            init_arg,
            final_arg,
            int(nchunks),
            int(H),
            int(pn),
            int(Q),
            int(pn_blocks),
        ],
        stream=eff_stream,
    )

    # Stage 4a: Shared-across-group causal Gram CB = C @ B^T (Tensor Core m16n8k16)
    k_cb.launch(
        grid=(grid_cb, 1, 1),
        block=(128, 1, 1),
        args=[
            C_ssm,
            B_ssm,
            workspace.cb,
            int(T),
            int(G),
            int(nchunks),
        ],
        stream=eff_stream,
    )

    _bump_version(workspace.dt_eff)
    _bump_version(workspace.dA_cumsum)
    _bump_version(workspace.chunk_states)
    _bump_version(workspace.cb)


def mamba2_ssd_step(
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    state: Any,
    *,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run single-token fused Mamba-2 SSD recurrent decode (updates ``state`` IN-PLACE).

    Arguments:
      - ``x``: ``[B, H, P]`` (``bfloat16``) current token input.
      - ``dt``: ``[B, H]`` (``float32`` or ``bfloat16``) current step size.
      - ``A``: ``[H]`` (``float32``) diagonal state transition parameters.
      - ``B_ssm``: ``[B, G, N]`` (``bfloat16``) input projection (``H % G == 0``).
      - ``C_ssm``: ``[B, G, N]`` (``bfloat16``) output projection.
      - ``state``: ``[B, H, P, N]`` (``float32``) recurrent hidden state (mutated IN-PLACE).
      - ``D``: optional ``[H]`` (``float32`` or ``bfloat16``) skip connection.
      - ``z``: optional ``[B, H, P]`` (``bfloat16``) SiLU output gate.
      - ``dt_bias``: optional ``[H]`` (``float32`` or ``bfloat16``) bias added before softplus/clamp.
      - ``dt_softplus``: apply numerically stable ``softplus`` to ``dt``.
      - ``dt_limit``: ``(lo, hi)`` clamping bounds applied when ``dt_limit != (0.0, inf)``.
      - ``out``: optional pre-allocated ``[B, H, P]`` (``bfloat16``) output (0 allocs -> CUDAGraph-safe).
    """
    fn = "mamba2_ssd_step"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, H, P], got {tuple(x.shape)}")
    B, H, P = (int(v) for v in x.shape)
    if len(dt.shape) != 2 or tuple(int(v) for v in dt.shape) != (B, H):
        raise ValueError(f"{fn}: dt must have shape {(B, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or int(A.shape[0]) != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 3 or len(C_ssm.shape) != 3:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 3-D [B, G, N], got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, G, N = (int(v) for v in B_ssm.shape)
    if Bb != B or tuple(int(v) for v in C_ssm.shape) != (B, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, H, P)}: B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    if len(state.shape) != 4 or tuple(int(v) for v in state.shape) != (B, H, P, N):
        raise ValueError(f"{fn}: state must have shape {(B, H, P, N)}, got {tuple(state.shape)}")
    B, _T, H, G, P, N, _Q, _nc = _validate_ssd_dims(B, 1, H, G, P, N, 64, fn)
    group_size = H // G
    p_chunks = P // 32
    grid_step = B * H * p_chunks
    _validate_grid_x(grid_step, "step", fn)

    _check_cuda_tensor("x", x, ("bfloat16",), fn)
    dt_dt = _check_cuda_tensor("dt", dt, _FP32_OR_BF16, fn)
    _check_cuda_tensor("A", A, ("float32",), fn)
    _check_cuda_tensor("B_ssm", B_ssm, ("bfloat16",), fn)
    _check_cuda_tensor("C_ssm", C_ssm, ("bfloat16",), fn)
    _check_cuda_tensor("state", state, ("float32",), fn)
    _check_writable("state", state, fn)

    dt_lo, dt_hi, has_dt_limit = _validate_dt_limit(dt_limit, fn)

    step_inputs: list[tuple[str, Any]] = [
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
    ]

    has_dt_bias = dt_bias is not None
    dt_bias_dt = "float32"
    if has_dt_bias:
        if len(dt_bias.shape) != 1 or int(dt_bias.shape[0]) != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        dt_bias_dt = _check_cuda_tensor("dt_bias", dt_bias, _FP32_OR_BF16, fn)
        step_inputs.append(("dt_bias", dt_bias))

    has_D = D is not None
    d_dt = "float32"
    if has_D:
        if len(D.shape) != 1 or int(D.shape[0]) != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        d_dt = _check_cuda_tensor("D", D, _FP32_OR_BF16, fn)
        step_inputs.append(("D", D))

    has_z = z is not None
    if has_z:
        if tuple(int(v) for v in z.shape) != (B, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, H, P)}, got {tuple(z.shape)}")
        _check_cuda_tensor("z", z, ("bfloat16",), fn)
        step_inputs.append(("z", z))

    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, H, P):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, H, P)}")
        _check_cuda_tensor("out", out, ("bfloat16",), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*step_inputs, ("state", state)]
    if out is not None:
        dev_items.append(("out", out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    for name, buf in step_inputs:
        if _ranges_overlap(state, buf):
            raise ValueError(f"{fn}: state must not alias or overlap {name} in memory")
    if out is not None:
        if _ranges_overlap(state, out):
            raise ValueError(f"{fn}: state and out must not alias or overlap in memory")
        for name, buf in step_inputs:
            if _ranges_overlap(out, buf):
                if name in ("x", "z") and _is_exact_same_buffer(out, buf):
                    continue
                raise ValueError(f"{fn}: out must not alias or partially overlap {name} in memory")

    alloc_ref = _pick_stream_ref(step_inputs)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    if out is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (B, H, P), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)
    nk = _get_step_kernel(
        eff_target,
        P,
        N,
        dt_dt,
        has_dt_bias,
        dt_bias_dt,
        bool(dt_softplus),
        has_dt_limit,
        has_D,
        d_dt,
        has_z,
    )

    null_ptr = ("u64", 0)
    nk.launch(
        grid=(grid_step, 1, 1),
        block=(256, 1, 1),
        args=[
            x,
            dt,
            A,
            B_ssm,
            C_ssm,
            state,
            D if has_D else null_ptr,
            z if has_z else null_ptr,
            dt_bias if has_dt_bias else null_ptr,
            out,
            int(H),
            int(G),
            int(group_size),
            float(dt_lo),
            float(dt_hi),
        ],
        stream=eff_stream,
    )
    _bump_version(state)
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# 5. Independent Pure-NumPy Float64 Sequential Recurrence Reference Oracle
# ---------------------------------------------------------------------------


def mamba2_ssd_reference_f64(
    x: np.ndarray,
    dt: np.ndarray,
    A: np.ndarray,
    B_ssm: np.ndarray,
    C_ssm: np.ndarray,
    *,
    D: np.ndarray | None = None,
    z: np.ndarray | None = None,
    dt_bias: np.ndarray | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: np.ndarray | None = None,
    return_final_states: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Exact unchunked ``float64`` sequential recurrence oracle for Mamba-2 SSD.

    Independently verifies both ``mamba2_ssd_chunk_scan`` (for arbitrary ``T >= 1``) and
    ``mamba2_ssd_step`` (for ``T == 1`` or repeated sequential steps) without using chunking.
    """
    fn = "mamba2_ssd_reference_f64"
    x_arr = np.asarray(x, dtype=np.float64)
    dt_arr = np.asarray(dt, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B_ssm, dtype=np.float64)
    C_arr = np.asarray(C_ssm, dtype=np.float64)

    if x_arr.ndim != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {x_arr.shape}")
    B, T, H, P = x_arr.shape
    if dt_arr.shape != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {dt_arr.shape}")
    if A_arr.shape != (H,):
        raise ValueError(f"{fn}: A must have shape {(H,)}, got {A_arr.shape}")
    if B_arr.ndim != 4 or B_arr.shape[:2] != (B, T) or C_arr.shape != B_arr.shape:
        raise ValueError(f"{fn}: B_ssm/C_ssm shape mismatch: B={B_arr.shape}, C={C_arr.shape}")
    G, N = B_arr.shape[2], B_arr.shape[3]
    if B <= 0 or T <= 0 or H <= 0 or G <= 0 or P <= 0 or N <= 0 or (H % G) != 0:
        raise ValueError(
            f"{fn}: invalid dimensions B={B}, T={T}, H={H}, G={G}, P={P}, N={N} (H % G must be 0)"
        )

    dt_eff = dt_arr.copy()
    if dt_bias is not None:
        bias_arr = np.asarray(dt_bias, dtype=np.float64)
        if bias_arr.shape != (H,):
            raise ValueError(f"{fn}: dt_bias must have shape {(H,)}, got {bias_arr.shape}")
        dt_eff = dt_eff + bias_arr[None, None, :]
    if dt_softplus:
        dt_eff = np.maximum(dt_eff, 0.0) + np.log1p(np.exp(-np.abs(dt_eff)))
    lo, hi, has_limit = _validate_dt_limit(dt_limit, fn)
    if has_limit:
        dt_eff = np.clip(dt_eff, lo, hi)

    if initial_states is None:
        state = np.zeros((B, H, P, N), dtype=np.float64)
    else:
        state = np.asarray(initial_states, dtype=np.float64).copy()
        if state.shape != (B, H, P, N):
            raise ValueError(f"{fn}: initial_states must have shape {(B, H, P, N)}, got {state.shape}")

    group_size = H // G
    B_exp = np.repeat(B_arr, group_size, axis=2)  # [B, T, H, N]
    C_exp = np.repeat(C_arr, group_size, axis=2)  # [B, T, H, N]

    out = np.empty((B, T, H, P), dtype=np.float64)
    for t in range(T):
        dt_t = dt_eff[:, t, :]  # [B, H]
        decay = np.exp(dt_t * A_arr[None, :])  # [B, H]
        dtx = dt_t[:, :, None] * x_arr[:, t, :, :]  # [B, H, P]
        state = decay[:, :, None, None] * state + dtx[:, :, :, None] * B_exp[:, t, :, None, :]
        out[:, t, :, :] = np.einsum("bhpn,bhn->bhp", state, C_exp[:, t, :, :])

    if D is not None:
        D_arr = np.asarray(D, dtype=np.float64)
        if D_arr.shape != (H,):
            raise ValueError(f"{fn}: D must have shape {(H,)}, got {D_arr.shape}")
        out = out + x_arr * D_arr[None, None, :, None]

    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {z_arr.shape}")
        with np.errstate(over="ignore", invalid="ignore"):
            e = np.exp(-np.abs(z_arr))
            inv = 1.0 / (1.0 + e)
            sig = np.where(np.isnan(z_arr), z_arr, np.where(z_arr >= 0.0, inv, e * inv))
            silu_z = np.where(np.isneginf(z_arr), 0.0, z_arr * sig)
        out = out * silu_z

    return (out, state) if return_final_states else out
