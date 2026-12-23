# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Split-K GEMM Engine (BF16 & DeepSeek FP8 Blockwise).

Implements high-occupancy Split-K matrix multiplication for low-M / large-K LLM decode
(``M in 1..64``, ``K in 1024..16384+``) in pure PTX 8.8+ with ``0 B`` local-memory stack
spills and ``sleek_ptx.fence_lint`` compliance across ``sm_120a``, ``sm_100f``, ``sm_103f``,
and Vera Rubin ``sm_107f``:

  - ``SplitKWorkspace``: pre-allocated FP32 partial-sum workspace (``[split_k, M, N]`` for
    ``mode="deterministic"``, or ``[1, M, N]`` / ``partials[0]`` reusable as FP32 accumulation
    buffer for ``mode="tma_reduce"`` with ``out_dtype="bfloat16"``) enabling 0-allocation
    ``CUDAGraph`` capture and replay.
  - ``choose_split_k(...)``: deterministic Blackwell SM-saturation heuristic choosing aligned
    ``split_k`` (64-element chunks for BF16, 128-element chunks for DeepSeek FP8 blockwise).
  - ``splitk_bf16_gemm(...)``: 2-stage ``cp.async``-pipelined, XOR-swizzled Blackwell Tensor Core
    ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` Split-K GEMM (``tile_m in {16, 64}``,
    ``BN=64``, ``BK=64``) supporting:
      * ``split_k == 1`` fast path (1 kernel, 0 workspace),
      * ``mode="deterministic"`` (strict ascending ``k_split = 0..split_k-1`` FP32 reduction,
        0-bit deterministic & 3-way bit-exact across RTX 5070 Ti / B200 / B300), and
      * ``mode="tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store via
        ``cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group`` +
        ``fence.proxy.async.shared::cta``; 0 workspace bytes for ``out_dtype="float32"``).
  - ``splitk_fp8_blockwise_gemm(...)``: DeepSeek ``1x128 x 128x128`` FP8 blockwise Split-K GEMM
    using 2-stage ``cp.async``-pipelined, XOR-swizzled
    ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` (``tile_m in {16, 64}``, ``BN=64``,
    ``BK=128``) with exact per-128-K-block FP32 scale promotion, supporting ``split_k == 1``,
    ``mode="deterministic"``, and ``mode="tma_reduce"``.
"""
from __future__ import annotations

import contextlib
import sys
from typing import Any

import numpy as np

from . import _capture, _dtype, _native, cuda
from ._errors import CaptureError
from ._hosted_launch import _is_foreign_cuda_tensor
from .ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    encode_tma_2d_f32,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "SplitKWorkspace",
    "choose_split_k",
    "f32_to_bf16_ptx",
    "splitk_bf16_gemm",
    "splitk_bf16_gemm_ptx",
    "splitk_bf16_reference_f64",
    "splitk_fp8_blockwise_gemm",
    "splitk_fp8_blockwise_gemm_ptx",
    "splitk_fp8_blockwise_reference_f64",
    "splitk_reduce_ptx",
]

_MAX_GRID_X = (1 << 31) - 1
_MAX_DIM = (1 << 31) - 1
_MAX_GRID_YZ = 65535
_VALID_MODES = ("deterministic", "tma_reduce")
_VALID_OUT_DTYPES = ("bfloat16", "float32")
_VALID_TILE_MS = (16, 64)
_VALID_EPILOGUES = ("direct_bf16", "direct_f32", "partials_f32", "tma_reduce_f32")
_FP8_VALID_DTYPES = ("float8_e4m3fn", "uint8")


def _build_e4m3fn_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float64)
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


_E4M3FN_LUT_F64 = _build_e4m3fn_lut()


# ---------------------------------------------------------------------------
# 1. Hardened Validation & Device Helpers
# ---------------------------------------------------------------------------


def _validate_target(target: str) -> str:
    if not isinstance(target, str):
        raise TypeError(f"target must be a string, got {type(target).__name__}")
    tgt = target.strip()
    if not tgt:
        raise ValueError("target must be a non-empty SM architecture string")
    return tgt


def _resolve_optional_target(target: str | None, *, fallback: str | None = "sm_100f") -> str:
    if target is not None:
        return _validate_target(target)
    return _validate_target(str(resolve_target(None, fallback=fallback)))


def _ptx_version(target: str) -> str:
    tgt = _validate_target(target)
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def _require_int_dim(val: Any, name: str, fn_name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{fn_name}: {name} must be an integer, got {type(val).__name__} ({val!r})")
    return int(val)


def _validate_tile_m(tile_m: Any, fn_name: str) -> int:
    tm = _require_int_dim(tile_m, "tile_m", fn_name)
    if tm not in _VALID_TILE_MS:
        raise ValueError(f"{fn_name}: tile_m must be in {_VALID_TILE_MS}, got {tile_m!r}")
    return tm


def _validate_epilogue(epilogue: str, fn_name: str) -> str:
    norm = str(epilogue).strip().lower()
    if norm not in _VALID_EPILOGUES:
        raise ValueError(f"{fn_name}: epilogue must be in {_VALID_EPILOGUES}, got {epilogue!r}")
    return norm


def _validate_mode(mode: Any, fn_name: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_MODES}, got {mode!r}")
    norm = mode.strip().lower()
    if norm not in _VALID_MODES:
        raise ValueError(f"{fn_name}: mode must be one of {_VALID_MODES}, got {mode!r}")
    return norm


def _validate_out_dtype(out_dtype: Any, fn_name: str) -> str:
    norm = dtype_name(out_dtype)
    if norm not in _VALID_OUT_DTYPES:
        raise TypeError(f"{fn_name}: out_dtype must be 'bfloat16' or 'float32', got {norm!r}")
    return norm


def _validate_grid(gx: int, gy: int, gz: int, stage: str, fn_name: str) -> None:
    if gx <= 0 or gy <= 0 or gz <= 0 or gx > _MAX_GRID_X or gy > _MAX_GRID_YZ or gz > _MAX_GRID_YZ:
        raise ValueError(
            f"{fn_name}: {stage} launch grid ({gx}, {gy}, {gz}) exceeds CUDA limits "
            f"({_MAX_GRID_X}, {_MAX_GRID_YZ}, {_MAX_GRID_YZ})"
        )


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


def _async_zero_f32(buf: Any, num_elems: int, eff_stream: cuda.Stream | None) -> None:
    """Zero ``num_elems`` contiguous FP32 elements asynchronously on ``eff_stream`` (CUDAGraph-safe)."""
    if num_elems <= 0:
        return
    if _capture.depth:
        _capture.keep(buf)
    raw_stream = None if eff_stream is None else int(eff_stream.cuda_stream)
    _native.memset(int(buf.data_ptr()), 0, 4, int(num_elems), stream=raw_stream)
    _bump_version(buf)


# ---------------------------------------------------------------------------
# 2. Split-K Workspace & SM-Saturation Heuristic
# ---------------------------------------------------------------------------


def _choose_tile_m(M: int, *, batch_invariant: bool = False) -> int:
    """Select tile_m; locks ``tile_m=64`` independent of ``M`` when ``batch_invariant=True``."""
    if batch_invariant:
        return 64
    return 16 if M <= 16 else 64


def choose_split_k(
    M: int,
    N: int,
    K: int,
    *,
    precision: str = "bf16",
    target: str | None = None,
    max_split_k: int = 16,
    batch_invariant: bool = False,
) -> int:
    """Choose a deterministic Split-K factor saturating Blackwell SMs for ``[M, K] @ [N, K]^T``.

    Ensures every split processes at least 1 aligned K-block (``64`` elements for BF16, ``128`` for
    DeepSeek FP8 blockwise) and never exceeds ``min(K // step, max_split_k)``.

    When ``batch_invariant=True``, locks ``(tile_m=64, split_k)`` strictly as a deterministic
    function of ``(N, K, precision, target, max_split_k)`` independent of batch size ``M`` so
    varying ``M`` never alters K-reduction boundaries or floating-point rounding.
    """
    fn = "choose_split_k"
    m = _require_int_dim(M, "M", fn)
    n = _require_int_dim(N, "N", fn)
    k = _require_int_dim(K, "K", fn)
    max_sk = _require_int_dim(max_split_k, "max_split_k", fn)
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"{fn}: M, N, K must all be >= 1, got {(m, n, k)}")
    if m > _MAX_DIM or n > _MAX_DIM or k > _MAX_DIM:
        raise ValueError(f"{fn}: M, N, K must be <= {_MAX_DIM}, got {(m, n, k)}")
    if max_sk <= 0 or max_sk > _MAX_GRID_YZ:
        raise ValueError(f"{fn}: max_split_k must be in 1..{_MAX_GRID_YZ}, got {max_sk}")

    prec = str(precision).strip().lower()
    if prec in ("bf16", "bfloat16"):
        k_step = 64
    elif prec in ("fp8", "float8_e4m3fn", "e4m3", "fp8_blockwise"):
        k_step = 128
    else:
        raise ValueError(f"{fn}: precision must be 'bf16' or 'fp8', got {precision!r}")
    if (k % k_step) != 0:
        raise ValueError(f"{fn}: K={k} must be divisible by {k_step} for precision={precision!r}")

    k_blocks = k // k_step
    eff_target = _resolve_optional_target(target, fallback="sm_100f")
    if eff_target.startswith(("sm_100", "sm_103", "sm_107", "sm_110")):
        sm_count = 148
    elif eff_target.startswith(("sm_120", "sm_121")):
        sm_count = 70
    else:
        sm_count = 108

    bi = bool(batch_invariant)
    tile_m = _choose_tile_m(m, batch_invariant=bi)
    tile_n = 64
    n_tiles = (n + tile_n - 1) // tile_n
    # When batch_invariant=True, compute SM saturation from canonical 1 M-tile so split_k is independent of M
    m_tiles_est = 1 if bi else ((m + tile_m - 1) // tile_m)
    base_ctas = m_tiles_est * n_tiles

    # Minimum K-blocks per split prevents reduction overhead from dominating tiny K
    min_blocks_per_split = 4
    max_by_k = max(1, k_blocks // min_blocks_per_split)
    upper = min(max_sk, k_blocks, max_by_k)
    if upper <= 1:
        return 1

    # Target >= 2 waves on tile_m=64 (32 KiB SMEM) and >= 4 waves on lightweight tile_m=16 (20 KiB SMEM)
    wave_mult = 4 if tile_m == 16 else 2
    target_ctas = sm_count * wave_mult
    if base_ctas >= target_ctas:
        return 1

    raw_want = (target_ctas + base_ctas - 1) // base_ctas
    want = max(1, min(raw_want, upper))
    # Prefer balanced power-of-2 splits when they already saturate SMs (avoids uneven K-block tails)
    pow2_lo = 1 << (want.bit_length() - 1)
    min_sat = sm_count * 3 if tile_m == 16 else (sm_count * 3) // 2
    if pow2_lo < want and pow2_lo * base_ctas >= min_sat:
        want = pow2_lo
    return int(want)


def _resolve_split_k(
    split_k: str | int,
    M: int,
    N: int,
    K: int,
    *,
    precision: str,
    target: str,
    fn_name: str,
    batch_invariant: bool = False,
) -> int:
    k_step = 64 if precision == "bf16" else 128
    k_blocks = K // k_step
    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn_name}: split_k must be 'auto' or an integer >= 1, got {split_k!r}")
        return choose_split_k(M, N, K, precision=precision, target=target, batch_invariant=batch_invariant)
    sk = _require_int_dim(split_k, "split_k", fn_name)
    if sk <= 0 or sk > _MAX_GRID_YZ:
        raise ValueError(f"{fn_name}: split_k must be in 1..{_MAX_GRID_YZ}, got {sk}")
    if sk > k_blocks:
        raise ValueError(
            f"{fn_name}: split_k={sk} exceeds available K-blocks ({k_blocks} = K//{k_step}); "
            f"use split_k <= {k_blocks} or split_k='auto'"
        )
    return sk


class SplitKWorkspace:
    """Pre-allocated FP32 partial-sum workspace for zero-allocation Split-K GEMMs.

    Holds a contiguous 3-D FP32 buffer ``partials: [split_k, M, N]``:
      - Used directly by ``mode="deterministic"`` to accumulate ``split_k`` independent partials.
      - Reusable (via ``partials[0]``, or allocated with ``split_k=1``) as the ``[M, N]`` FP32
        accumulation buffer for ``mode="tma_reduce"`` with ``out_dtype="bfloat16"``.
    """

    def __init__(self, *, M: int, N: int, split_k: int, partials: Any) -> None:
        m = _require_int_dim(M, "M", "SplitKWorkspace")
        n = _require_int_dim(N, "N", "SplitKWorkspace")
        sk = _require_int_dim(split_k, "split_k", "SplitKWorkspace")
        if m <= 0 or n <= 0 or sk <= 0:
            raise ValueError(f"SplitKWorkspace: M, N, split_k must all be >= 1, got {(m, n, sk)}")
        self.M = m
        self.N = n
        self.split_k = sk
        self.partials = partials
        self.validate(m, n, sk)

    @classmethod
    def allocate(
        cls,
        M: int,
        N: int,
        split_k: int,
        *,
        ref: Any = None,
    ) -> "SplitKWorkspace":
        """Allocate a fresh ``SplitKWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor`` if ``ref=None``)."""
        if _capture.depth:
            raise CaptureError(
                "SplitKWorkspace.allocate: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate SplitKWorkspace outside sleek.cuda.graph(...)"
            )
        m = _require_int_dim(M, "M", "SplitKWorkspace.allocate")
        n = _require_int_dim(N, "N", "SplitKWorkspace.allocate")
        sk = _require_int_dim(split_k, "split_k", "SplitKWorkspace.allocate")
        if m <= 0 or n <= 0 or sk <= 0:
            raise ValueError(f"SplitKWorkspace.allocate: M, N, split_k must all be >= 1, got {(m, n, sk)}")
        if ref is None:
            from ._tensor import empty as _empty

            buf = _empty((sk, m, n), dtype=_dtype.float32, device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("SplitKWorkspace.allocate: ref tensor must live on CUDA")
            buf = alloc_like(ref, (sk, m, n), dtype="float32")
        return cls(M=m, N=n, split_k=sk, partials=buf)

    def validate(self, M: int, N: int, split_k: int, *, ref: Any = None) -> None:
        """Validate shape capacity, FP32 dtype, CUDA residency, device match, writability, and 16B alignment."""
        fn = "SplitKWorkspace.validate"
        m = _require_int_dim(M, "M", fn)
        n = _require_int_dim(N, "N", fn)
        sk = _require_int_dim(split_k, "split_k", fn)
        if m <= 0 or n <= 0 or sk <= 0:
            raise ValueError(f"{fn}: M, N, split_k must all be >= 1, got {(m, n, sk)}")
        if m > _MAX_DIM or n > _MAX_DIM:
            raise ValueError(f"{fn}: M, N must be <= {_MAX_DIM}, got {(m, n)}")
        _check_cuda_tensor("workspace.partials", self.partials, ("float32",), fn)
        _check_writable("workspace.partials", self.partials, fn)
        got_shape = tuple(int(v) for v in self.partials.shape)
        if len(got_shape) != 3 or got_shape[1] != m or got_shape[2] != n or got_shape[0] < sk:
            raise ValueError(
                f"{fn}: workspace.partials shape {got_shape} incompatible with required (>= {sk}, {m}, {n})"
            )
        if (int(self.partials.data_ptr()) % 16) != 0:
            raise ValueError(f"{fn}: workspace.partials pointer must be 16-byte aligned")
        if ref is not None:
            if not getattr(ref, "is_cuda", False):
                raise TypeError(f"{fn}: ref must live on CUDA")
            if hasattr(ref, "is_contiguous") and not ref.is_contiguous():
                raise ValueError(f"{fn}: ref must be contiguous")
            _check_same_cuda_device([("ref", ref), ("workspace.partials", self.partials)], fn)
            if _ranges_overlap(self.partials, ref):
                raise ValueError(f"{fn}: workspace.partials must not alias or overlap ref in memory")

    @property
    def nbytes(self) -> int:
        return int(self.partials.numel()) * int(self.partials.element_size())

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return f"SplitKWorkspace(split_k={self.split_k}, M={self.M}, N={self.N}, vram={mib:.2f} MiB)"

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 3. Shared PTX Building Blocks (cp.async Load, Epilogues, Reductions)
# ---------------------------------------------------------------------------


def _emit_cp_async_stage(
    stage_tag: str,
    call_id: str,
    kb_reg: str,
    *,
    tile_m: int,
    predicate_b: bool,
) -> list[str]:
    """Emit 128-thread coalesced 16B XOR-swizzled ``cp.async.cg`` load for one ``(tile_m x 128B A, 64 x 128B B)``."""
    lines: list[str] = [
        f"    cvt.u64.u32 %rd_kcol, {kb_reg};",
        "    shl.b64 %rd_kcol, %rd_kcol, 7;",
        "    cvt.u64.u32 %rd_tmp, %r_tc_bytes;",
        "    add.u64 %rd_kcol, %rd_kcol, %rd_tmp;",
        f"    add.u32 %r_da_{stage_tag}_{call_id}, %r_base_a{stage_tag}, %r_smem_t0;",
        f"    add.u32 %r_db_{stage_tag}_{call_id}, %r_base_b{stage_tag}, %r_smem_t0;",
    ]
    # Load A: 16 rows per pass (128 threads x 16B = 16 rows x 128B). Offsets 0,16,32,48 preserve row&7 swizzle!
    a_offsets = (0,) if tile_m == 16 else (0, 16, 32, 48)
    for r_off in a_offsets:
        smem_addr = f"[%r_da_{stage_tag}_{call_id}+{r_off * 128}]" if r_off else f"[%r_da_{stage_tag}_{call_id}]"
        rg_line = (
            "    add.u32 %r_rg, %r_m_start, %r_trow;"
            if r_off == 0
            else f"    add.u32 %r_rg, %r_m_start, %r_trow;\n    add.u32 %r_rg, %r_rg, {r_off};"
        )
        lines.extend(
            [
                rg_line,
                "    setp.lt.u32 %p_inb, %r_rg, %r_M;",
                "    selp.u32 %r_sz, 16, 0, %p_inb;",
                "    min.u32 %r_rg_safe, %r_rg, %r_m_last;",
                "    cvt.u64.u32 %rd_tmp, %r_rg_safe;",
                "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_K_bytes;",
                "    add.u64 %rd_src, %rd_A, %rd_tmp;",
                "    add.u64 %rd_src, %rd_src, %rd_kcol;",
                f"    cp.async.cg.shared.global {smem_addr}, [%rd_src], 16, %r_sz;",
            ]
        )
    # Load B: 64 rows x 128B = 4 passes of 16 rows (offsets 0, 16, 32, 48 preserve row&7 swizzle!)
    for r_off in (0, 16, 32, 48):
        smem_addr = f"[%r_db_{stage_tag}_{call_id}+{r_off * 128}]" if r_off else f"[%r_db_{stage_tag}_{call_id}]"
        rg_line = (
            "    add.u32 %r_rg, %r_n_start, %r_trow;"
            if r_off == 0
            else f"    add.u32 %r_rg, %r_n_start, %r_trow;\n    add.u32 %r_rg, %r_rg, {r_off};"
        )
        if predicate_b:
            lines.extend(
                [
                    rg_line,
                    "    setp.lt.u32 %p_inb, %r_rg, %r_N;",
                    "    selp.u32 %r_sz, 16, 0, %p_inb;",
                    "    min.u32 %r_rg_safe, %r_rg, %r_n_last;",
                    "    cvt.u64.u32 %rd_tmp, %r_rg_safe;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_K_bytes;",
                    "    add.u64 %rd_src, %rd_B, %rd_tmp;",
                    "    add.u64 %rd_src, %rd_src, %rd_kcol;",
                    f"    cp.async.cg.shared.global {smem_addr}, [%rd_src], 16, %r_sz;",
                ]
            )
        else:
            lines.extend(
                [
                    rg_line,
                    "    cvt.u64.u32 %rd_tmp, %r_rg;",
                    "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_K_bytes;",
                    "    add.u64 %rd_src, %rd_B, %rd_tmp;",
                    "    add.u64 %rd_src, %rd_src, %rd_kcol;",
                    f"    cp.async.cg.shared.global {smem_addr}, [%rd_src], 16;",
                ]
            )
    lines.append("    cp.async.commit_group;")
    return lines


def _emit_epilogue(
    *,
    tile_m: int,
    epilogue: str,
    acc_prefix: str,
    predicate_col: bool,
    include_fence: bool,
) -> tuple[list[str], str]:
    """Emit direct BF16/FP32, partials FP32, or single-kernel 2-D TMA reduce-store epilogue."""
    m_rep = 1 if tile_m == 16 else 2
    n_rep = 2 if tile_m == 16 else 4
    lines: list[str] = []

    if epilogue == "tma_reduce_f32":
        # Wait until all warps finish reading SMEM from mainloop before staging into sB0 (+ sB1 for tile_m=64)
        lines.extend(
            [
                "    bar.sync 0;",
                "    mov.u32 %r_tid, %tid.x;",
                "    shr.u32 %r_warp, %r_tid, 5;",
                "    and.b32 %r_lane, %r_tid, 31;",
                "    shr.u32 %r_gid, %r_lane, 2;",
                "    and.b32 %r_tig, %r_lane, 3;",
                "    setp.eq.u32 %p_t0, %r_tid, 0;",
                "    cvta.param.u64 %rd_tmap, p_tmap;",
            ]
        )
        if tile_m == 16:
            # All 4 warps stage [16, 64] FP32 = 4096 B into sB0 (8192 B, 128B aligned)
            lines.extend(
                [
                    "    shl.b32 %r_tmp, %r_gid, 6;",
                    "    shl.b32 %r_col_base, %r_warp, 4;",
                    "    add.u32 %r_tmp, %r_tmp, %r_col_base;",
                    "    shl.b32 %r_col_base, %r_tig, 1;",
                    "    add.u32 %r_tmp, %r_tmp, %r_col_base;",
                    "    shl.b32 %r_tmp, %r_tmp, 2;",
                    "    add.u32 %r_sm, %r_base_b0, %r_tmp;",
                    "    add.u32 %r_row0, %r_m_start, %r_gid;",
                    "    add.u32 %r_row1, %r_row0, 8;",
                    "    setp.lt.u32 %p_er0, %r_row0, %r_M;",
                    "    setp.lt.u32 %p_er1, %r_row1, %r_M;",
                    "    shl.b32 %r_col_base, %r_warp, 4;",
                    "    add.u32 %r_col_base, %r_col_base, %r_n_start;",
                    "    shl.b32 %r_tmp, %r_tig, 1;",
                    "    add.u32 %r_col_base, %r_col_base, %r_tmp;",
                ]
            )
            for j in range(n_rep):
                off0 = j * 32
                off1 = 2048 + j * 32
                a0 = f"[%r_sm+{off0}]" if off0 else "[%r_sm]"
                if predicate_col:
                    col_line = (
                        f"    add.u32 %r_c, %r_col_base, {j * 8};" if j else "    mov.u32 %r_c, %r_col_base;"
                    )
                    lines.extend(
                        [
                            col_line,
                            "    setp.lt.u32 %p_ecol, %r_c, %r_N;",
                            "    and.pred %p_st0, %p_er0, %p_ecol;",
                            "    and.pred %p_st1, %p_er1, %p_ecol;",
                        ]
                    )
                    p0, p1 = "%p_st0", "%p_st1"
                else:
                    p0, p1 = "%p_er0", "%p_er1"
                lines.extend(
                    [
                        f"    selp.f32 %f_t0, %{acc_prefix}_0_{j}_0, 0f00000000, {p0};",
                        f"    selp.f32 %f_t1, %{acc_prefix}_0_{j}_1, 0f00000000, {p0};",
                        f"    st.shared.v2.f32 {a0}, {{%f_t0, %f_t1}};",
                        f"    selp.f32 %f_t0, %{acc_prefix}_0_{j}_2, 0f00000000, {p1};",
                        f"    selp.f32 %f_t1, %{acc_prefix}_0_{j}_3, 0f00000000, {p1};",
                        f"    st.shared.v2.f32 [%r_sm+{off1}], {{%f_t0, %f_t1}};",
                    ]
                )
            lines.append("    bar.sync 0;")
            if include_fence:
                lines.append("    fence.proxy.async.shared::cta;")
            lines.extend(
                [
                    "    @%p_t0 cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group "
                    "[%rd_tmap, {%r_n_start, %r_m_start}], [%r_base_b0];",
                    "    @%p_t0 cp.async.bulk.commit_group;",
                    "    @%p_t0 cp.async.bulk.wait_group.read 0;",
                    "    bar.sync 0;",
                ]
            )
            extra_regs = (
                "    .reg .pred %p_t0, %p_er0, %p_er1, %p_ecol, %p_st0, %p_st1;\n"
                "    .reg .u32 %r_sm, %r_c;\n"
                "    .reg .u64 %rd_tmap;\n"
                "    .reg .f32 %f_t0, %f_t1;"
            )
            return lines, extra_regs

        # tile_m == 64: warps 0..1 (warp_m=0) stage rows 0..31 into sB0 (8 KiB);
        #               warps 2..3 (warp_m=1) stage rows 32..63 into sB1 (8 KiB).
        lines.extend(
            [
                "    shr.u32 %r_wm, %r_warp, 1;",
                "    and.b32 %r_wn, %r_warp, 1;",
                "    setp.ne.u32 %p_wm1, %r_wm, 0;",
                "    selp.u32 %r_sm, %r_base_b1, %r_base_b0, %p_wm1;",
                "    shl.b32 %r_tmp, %r_gid, 6;",
                "    shl.b32 %r_col_base, %r_wn, 5;",
                "    add.u32 %r_tmp, %r_tmp, %r_col_base;",
                "    shl.b32 %r_col_base, %r_tig, 1;",
                "    add.u32 %r_tmp, %r_tmp, %r_col_base;",
                "    shl.b32 %r_tmp, %r_tmp, 2;",
                "    add.u32 %r_sm, %r_sm, %r_tmp;",
                "    shl.b32 %r_col_base, %r_wn, 5;",
                "    add.u32 %r_col_base, %r_col_base, %r_n_start;",
                "    shl.b32 %r_tmp, %r_tig, 1;",
                "    add.u32 %r_col_base, %r_col_base, %r_tmp;",
            ]
        )
        for mi in range(m_rep):
            lines.extend(
                [
                    "    shl.b32 %r_tmp, %r_wm, 5;",
                    "    add.u32 %r_row0, %r_m_start, %r_tmp;",
                    f"    add.u32 %r_row0, %r_row0, {mi * 16};" if mi else "    // mi=0",
                    "    add.u32 %r_row0, %r_row0, %r_gid;",
                    "    add.u32 %r_row1, %r_row0, 8;",
                    "    setp.lt.u32 %p_er0, %r_row0, %r_M;",
                    "    setp.lt.u32 %p_er1, %r_row1, %r_M;",
                ]
            )
            for j in range(n_rep):
                off0 = mi * 4096 + j * 32
                off1 = mi * 4096 + 2048 + j * 32
                a0 = f"[%r_sm+{off0}]" if off0 else "[%r_sm]"
                if predicate_col:
                    col_line = (
                        f"    add.u32 %r_c, %r_col_base, {j * 8};" if j else "    mov.u32 %r_c, %r_col_base;"
                    )
                    lines.extend(
                        [
                            col_line,
                            "    setp.lt.u32 %p_ecol, %r_c, %r_N;",
                            "    and.pred %p_st0, %p_er0, %p_ecol;",
                            "    and.pred %p_st1, %p_er1, %p_ecol;",
                        ]
                    )
                    p0, p1 = "%p_st0", "%p_st1"
                else:
                    p0, p1 = "%p_er0", "%p_er1"
                lines.extend(
                    [
                        f"    selp.f32 %f_t0, %{acc_prefix}_{mi}_{j}_0, 0f00000000, {p0};",
                        f"    selp.f32 %f_t1, %{acc_prefix}_{mi}_{j}_1, 0f00000000, {p0};",
                        f"    st.shared.v2.f32 {a0}, {{%f_t0, %f_t1}};",
                        f"    selp.f32 %f_t0, %{acc_prefix}_{mi}_{j}_2, 0f00000000, {p1};",
                        f"    selp.f32 %f_t1, %{acc_prefix}_{mi}_{j}_3, 0f00000000, {p1};",
                        f"    st.shared.v2.f32 [%r_sm+{off1}], {{%f_t0, %f_t1}};",
                    ]
                )
        lines.append("    bar.sync 0;")
        if include_fence:
            lines.append("    fence.proxy.async.shared::cta;")
        lines.extend(
            [
                "    @%p_t0 cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group "
                "[%rd_tmap, {%r_n_start, %r_m_start}], [%r_base_b0];",
                "    add.u32 %r_m_hi, %r_m_start, 32;",
                "    setp.lt.u32 %p_hi, %r_m_hi, %r_M;",
                "    and.pred %p_t0_hi, %p_t0, %p_hi;",
                "    @%p_t0_hi cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group "
                "[%rd_tmap, {%r_n_start, %r_m_hi}], [%r_base_b1];",
                "    @%p_t0 cp.async.bulk.commit_group;",
                "    @%p_t0 cp.async.bulk.wait_group.read 0;",
                "    bar.sync 0;",
            ]
        )
        extra_regs = (
            "    .reg .pred %p_t0, %p_wm1, %p_er0, %p_er1, %p_ecol, %p_st0, %p_st1, %p_hi, %p_t0_hi;\n"
            "    .reg .u32 %r_sm, %r_c, %r_m_hi;\n"
            "    .reg .u64 %rd_tmap;\n"
            "    .reg .f32 %f_t0, %f_t1;"
        )
        return lines, extra_regs

    # Direct BF16 / direct FP32 / partials FP32 global epilogue
    is_bf16 = epilogue == "direct_bf16"
    elem_bytes = 2 if is_bf16 else 4
    lines.extend(
        [
            "    ld.param.u64 %rd_C, [p_out];",
            "    mov.u32 %r_tid, %tid.x;",
            "    shr.u32 %r_warp, %r_tid, 5;",
            "    and.b32 %r_lane, %r_tid, 31;",
            "    shr.u32 %r_gid, %r_lane, 2;",
            "    and.b32 %r_tig, %r_lane, 3;",
        ]
    )
    if epilogue == "partials_f32":
        lines.extend(
            [
                "    mul.wide.u32 %rd_tmp, %r_M, %r_N;",
                "    cvt.u64.u32 %rd_c0, %r_ks;",
                "    mul.lo.u64 %rd_tmp, %rd_tmp, %rd_c0;",
                "    shl.b64 %rd_tmp, %rd_tmp, 2;",
                "    add.u64 %rd_C, %rd_C, %rd_tmp;",
            ]
        )
    if tile_m == 16:
        lines.extend(
            [
                "    mov.u32 %r_wm, 0;",
                "    mov.u32 %r_wn, %r_warp;",
                "    shl.b32 %r_col_base, %r_wn, 4;",
            ]
        )
    else:
        lines.extend(
            [
                "    shr.u32 %r_wm, %r_warp, 1;",
                "    and.b32 %r_wn, %r_warp, 1;",
                "    shl.b32 %r_col_base, %r_wn, 5;",
            ]
        )
    lines.extend(
        [
            "    add.u32 %r_col_base, %r_col_base, %r_n_start;",
            "    shl.b32 %r_tmp, %r_tig, 1;",
            "    add.u32 %r_col_base, %r_col_base, %r_tmp;",
        ]
    )
    for mi in range(m_rep):
        if tile_m == 16:
            lines.append("    add.u32 %r_row0, %r_m_start, %r_gid;")
        else:
            lines.extend(
                [
                    "    shl.b32 %r_tmp, %r_wm, 5;",
                    "    add.u32 %r_row0, %r_m_start, %r_tmp;",
                    f"    add.u32 %r_row0, %r_row0, {mi * 16};" if mi else "    // mi=0",
                    "    add.u32 %r_row0, %r_row0, %r_gid;",
                ]
            )
        lines.extend(
            [
                "    add.u32 %r_row1, %r_row0, 8;",
                "    setp.lt.u32 %p_er0, %r_row0, %r_M;",
                "    setp.lt.u32 %p_er1, %r_row1, %r_M;",
                "    mul.wide.u32 %rd_tmp, %r_row0, %r_N;",
                "    cvt.u64.u32 %rd_c0, %r_col_base;",
                "    add.u64 %rd_c0, %rd_c0, %rd_tmp;",
                f"    mul.lo.u64 %rd_c0, %rd_c0, {elem_bytes};",
                "    add.u64 %rd_c0, %rd_C, %rd_c0;",
                "    mul.wide.u32 %rd_tmp, %r_row1, %r_N;",
                "    cvt.u64.u32 %rd_c1, %r_col_base;",
                "    add.u64 %rd_c1, %rd_c1, %rd_tmp;",
                f"    mul.lo.u64 %rd_c1, %rd_c1, {elem_bytes};",
                "    add.u64 %rd_c1, %rd_C, %rd_c1;",
            ]
        )
        for j in range(n_rep):
            byte_off = j * 8 * elem_bytes
            addr0 = f"[%rd_c0+{byte_off}]" if byte_off else "[%rd_c0]"
            addr1 = f"[%rd_c1+{byte_off}]" if byte_off else "[%rd_c1]"
            if predicate_col:
                col_line = f"    add.u32 %r_c, %r_col_base, {j * 8};" if j else "    mov.u32 %r_c, %r_col_base;"
                lines.extend(
                    [
                        col_line,
                        "    setp.lt.u32 %p_ecol, %r_c, %r_N;",
                        "    and.pred %p_st0, %p_er0, %p_ecol;",
                        "    and.pred %p_st1, %p_er1, %p_ecol;",
                    ]
                )
                p0, p1 = "%p_st0", "%p_st1"
            else:
                p0, p1 = "%p_er0", "%p_er1"
            if is_bf16:
                lines.extend(
                    [
                        f"    cvt.rn.bf16x2.f32 %r_pk, %{acc_prefix}_{mi}_{j}_1, %{acc_prefix}_{mi}_{j}_0;",
                        f"    @{p0} st.global.b32 {addr0}, %r_pk;",
                        f"    cvt.rn.bf16x2.f32 %r_pk, %{acc_prefix}_{mi}_{j}_3, %{acc_prefix}_{mi}_{j}_2;",
                        f"    @{p1} st.global.b32 {addr1}, %r_pk;",
                    ]
                )
            else:
                lines.extend(
                    [
                        f"    @{p0} st.global.v2.f32 {addr0}, {{%{acc_prefix}_{mi}_{j}_0, %{acc_prefix}_{mi}_{j}_1}};",
                        f"    @{p1} st.global.v2.f32 {addr1}, {{%{acc_prefix}_{mi}_{j}_2, %{acc_prefix}_{mi}_{j}_3}};",
                    ]
                )

    pk_decl = "\n    .reg .b32 %r_pk;" if is_bf16 else ""
    extra_regs = (
        "    .reg .pred %p_er0, %p_er1, %p_ecol, %p_st0, %p_st1;\n"
        "    .reg .u32 %r_c;\n"
        "    .reg .u64 %rd_C, %rd_c0, %rd_c1;"
        + pk_decl
    )
    return lines, extra_regs


# ---------------------------------------------------------------------------
# 4. Pure-PTX Zero-Spill Split-K BF16 GEMM Emitter
# ---------------------------------------------------------------------------


def _emit_bf16_compute_stage(stage_tag: str, call_id: str, *, tile_m: int) -> list[str]:
    """Emit 4x k16 ``mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`` over one 64-BF16 K-block."""
    m_rep = 1 if tile_m == 16 else 2
    n_pairs = 1 if tile_m == 16 else 2
    lines: list[str] = []
    for ks in range(4):
        xor_imm = ks * 2
        lda = f"%r_la_{stage_tag}_{call_id}_{ks}"
        ldb = f"%r_lb_{stage_tag}_{call_id}_{ks}"
        lines.extend(
            [
                f"    xor.b32 %r_tmp, %r_swz_a, {xor_imm};",
                "    shl.b32 %r_tmp, %r_tmp, 4;",
                "    add.u32 %r_off_tmp, %r_row_a_off, %r_tmp;",
                f"    add.u32 {lda}, %r_base_a{stage_tag}, %r_off_tmp;",
                f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ra0, %ra1, %ra2, %ra3}}, [{lda}];",
            ]
        )
        if m_rep == 2:
            lines.append(
                f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ra4, %ra5, %ra6, %ra7}}, [{lda}+2048];"
            )
        lines.extend(
            [
                f"    xor.b32 %r_tmp, %r_swz_b, {xor_imm};",
                "    shl.b32 %r_tmp, %r_tmp, 4;",
                "    add.u32 %r_off_tmp, %r_row_b_off, %r_tmp;",
                f"    add.u32 {ldb}, %r_base_b{stage_tag}, %r_off_tmp;",
            ]
        )
        for p in range(n_pairs):
            j0, j1 = 2 * p, 2 * p + 1
            b_addr = f"[{ldb}+{p * 2048}]" if p else f"[{ldb}]"
            lines.append(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, {b_addr};")
            for mi in range(m_rep):
                ra = "{%ra0, %ra1, %ra2, %ra3}" if mi == 0 else "{%ra4, %ra5, %ra6, %ra7}"
                lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{mi}_{j0}_0, %acc_{mi}_{j0}_1, %acc_{mi}_{j0}_2, %acc_{mi}_{j0}_3}}, "
                    f"{ra}, {{%rb0, %rb1}}, "
                    f"{{%acc_{mi}_{j0}_0, %acc_{mi}_{j0}_1, %acc_{mi}_{j0}_2, %acc_{mi}_{j0}_3}};"
                )
                lines.append(
                    f"    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    f"{{%acc_{mi}_{j1}_0, %acc_{mi}_{j1}_1, %acc_{mi}_{j1}_2, %acc_{mi}_{j1}_3}}, "
                    f"{ra}, {{%rb2, %rb3}}, "
                    f"{{%acc_{mi}_{j1}_0, %acc_{mi}_{j1}_1, %acc_{mi}_{j1}_2, %acc_{mi}_{j1}_3}};"
                )
    return lines


def _bf16_entry_name(tile_m: int, epilogue: str) -> str:
    return f"sleek_splitk_bf16_m{tile_m}_{epilogue}"


def splitk_bf16_gemm_ptx(
    target: str,
    *,
    tile_m: int = 16,
    epilogue: str = "partials_f32",
    include_fence: bool = True,
) -> str:
    """Emit pure-PTX 8.8+ zero-spill Blackwell BF16 Split-K GEMM kernel (``m16n8k16``, ``BN=64, BK=64``).

    Parameters:
      - ``tile_m``: ``16`` (20 KiB SMEM, 1x4 warp grid) or ``64`` (32 KiB SMEM, 2x2 warp grid).
      - ``epilogue``: ``"direct_bf16"``, ``"direct_f32"``, ``"partials_f32"``, or ``"tma_reduce_f32"``.
      - ``include_fence``: when ``False`` with ``epilogue="tma_reduce_f32"``, emits an intentionally
        unfenced control proven to fail ``sleek_ptx.lint_text`` (``SLK-FENCE-001``).
    """
    tgt = _validate_target(target)
    tm = _validate_tile_m(tile_m, "splitk_bf16_gemm_ptx")
    epi = _validate_epilogue(epilogue, "splitk_bf16_gemm_ptx")
    entry_name = _bf16_entry_name(tm, epi)

    m_rep = 1 if tm == 16 else 2
    n_rep = 2 if tm == 16 else 4
    sa_bytes = tm * 128  # 2048 B for tile_m=16, 8192 B for tile_m=64
    sb_bytes = 64 * 128  # 8192 B
    m_shift = 4 if tm == 16 else 6

    out_param = ".param .align 64 .b8 p_tmap[128]," if epi == "tma_reduce_f32" else ".param .u64 p_out,"
    acc_regs = ", ".join(
        f"%acc_{mi}_{j}_{c}" for mi in range(m_rep) for j in range(n_rep) for c in range(4)
    )
    zero_acc = "\n".join(
        f"    mov.f32 %acc_{mi}_{j}_{c}, 0f00000000;"
        for mi in range(m_rep)
        for j in range(n_rep)
        for c in range(4)
    )
    ra_decls = (
        "    .reg .b32 %ra0, %ra1, %ra2, %ra3, %ra4, %ra5, %ra6, %ra7, %rb0, %rb1, %rb2, %rb3;"
        if m_rep == 2
        else "    .reg .b32 %ra0, %ra1, %ra2, %ra3, %rb0, %rb1, %rb2, %rb3;"
    )

    if tm == 16:
        warp_setup = """    mov.u32 %r_wm, 0;
    mov.u32 %r_wn, %r_warp;
    // A: a_row = lane & 15
    and.b32 %r_rg, %r_lane, 15;
    shl.b32 %r_row_a_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_a, %r_lane, 4;
    xor.b32 %r_swz_a, %r_swz_a, %r_tmp;
    // B: b_row = warp_n * 16 + ((lane >> 4) << 3) + (lane & 7)
    shl.b32 %r_tmp, %r_wn, 4;
    shr.u32 %r_rg, %r_lane, 4;
    shl.b32 %r_rg, %r_rg, 3;
    add.u32 %r_tmp, %r_tmp, %r_rg;
    and.b32 %r_rg, %r_lane, 7;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_b_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_b, %r_lane, 3;
    and.b32 %r_swz_b, %r_swz_b, 1;
    xor.b32 %r_swz_b, %r_swz_b, %r_tmp;"""
    else:
        warp_setup = """    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    // A: a_row = warp_m * 32 + (lane & 15)
    shl.b32 %r_tmp, %r_wm, 5;
    and.b32 %r_rg, %r_lane, 15;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_a_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_a, %r_lane, 4;
    xor.b32 %r_swz_a, %r_swz_a, %r_tmp;
    // B: b_row = warp_n * 32 + ((lane >> 4) << 3) + (lane & 7)
    shl.b32 %r_tmp, %r_wn, 5;
    shr.u32 %r_rg, %r_lane, 4;
    shl.b32 %r_rg, %r_rg, 3;
    add.u32 %r_tmp, %r_tmp, %r_rg;
    and.b32 %r_rg, %r_lane, 7;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_b_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_b, %r_lane, 3;
    and.b32 %r_swz_b, %r_swz_b, 1;
    xor.b32 %r_swz_b, %r_swz_b, %r_tmp;"""

    load_s0_init = "\n".join(_emit_cp_async_stage("0", "i0", "%r_kb", tile_m=tm, predicate_b=True))
    load_s1_next = "\n".join(_emit_cp_async_stage("1", "n1", "%r_kb_next", tile_m=tm, predicate_b=True))
    load_s0_next = "\n".join(_emit_cp_async_stage("0", "n0", "%r_kb_next", tile_m=tm, predicate_b=True))
    comp_s0 = "\n".join(_emit_bf16_compute_stage("0", "m0", tile_m=tm))
    comp_s1 = "\n".join(_emit_bf16_compute_stage("1", "m1", tile_m=tm))
    comp_s0_last = "\n".join(_emit_bf16_compute_stage("0", "l0", tile_m=tm))
    comp_s1_last = "\n".join(_emit_bf16_compute_stage("1", "l1", tile_m=tm))

    smem_ssa_regs = ", ".join(
        [
            "%r_base_a0", "%r_base_b0", "%r_base_a1", "%r_base_b1", "%r_smem_t0", "%r_off_tmp",
            "%r_da_0_i0", "%r_db_0_i0", "%r_da_1_n1", "%r_db_1_n1", "%r_da_0_n0", "%r_db_0_n0",
            *(
                f"%r_la_{s}_{cid}_{ks}"
                for s, cid in (("0", "m0"), ("1", "m1"), ("0", "l0"), ("1", "l1"))
                for ks in range(4)
            ),
            *(
                f"%r_lb_{s}_{cid}_{ks}"
                for s, cid in (("0", "m0"), ("1", "m1"), ("0", "l0"), ("1", "l1"))
                for ks in range(4)
            ),
        ]
    )

    epi_lines, epi_regs = _emit_epilogue(
        tile_m=tm,
        epilogue=epi,
        acc_prefix="acc",
        predicate_col=True,
        include_fence=include_fence,
    )
    if epi == "tma_reduce_f32":
        zero_acc_before_split = ""
        empty_split_target = "EARLY_EXIT"
        zero_acc_before_loop = f"\n{zero_acc}\n"
    else:
        zero_acc_before_split = f"{zero_acc}\n"
        empty_split_target = "EPILOGUE"
        zero_acc_before_loop = ""

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_a,
    .param .u64 p_b,
    {out_param}
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_k_blocks,
    .param .u32 p_split_k
)
.maxntid 128, 1, 1
{{
    .shared .align 128 .b8 sA0[{sa_bytes}];
    .shared .align 128 .b8 sB0[{sb_bytes}];
    .shared .align 128 .b8 sA1[{sa_bytes}];
    .shared .align 128 .b8 sB1[{sb_bytes}];

    .reg .pred %p_inb, %p_has_next, %p_klt, %p_empty;
    .reg .u32 %r_mb, %r_nb, %r_ks, %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_M, %r_N, %r_K, %r_kbn, %r_sk, %r_m_start, %r_n_start, %r_m_last, %r_n_last;
    .reg .u32 %r_kchunk, %r_krem, %r_kb0, %r_klen, %r_kb_end, %r_kb, %r_kb_next;
    .reg .u32 %r_trow, %r_tchunk, %r_tc_bytes, %r_swz, %r_rg, %r_rg_safe, %r_sz;
    .reg .u32 %r_row_a_off, %r_swz_a, %r_row_b_off, %r_swz_b;
    .reg .u32 {smem_ssa_regs};
    .reg .u32 %r_row0, %r_row1, %r_col_base, %r_tmp;
{ra_decls}
    .reg .u64 %rd_A, %rd_B, %rd_K_bytes, %rd_src, %rd_tmp, %rd_kcol;
    .reg .f32 {acc_regs};
{epi_regs}

    mov.u32 %r_mb, %ctaid.x;
    mov.u32 %r_nb, %ctaid.y;
    mov.u32 %r_ks, %ctaid.z;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;

    ld.param.u64 %rd_A, [p_a];
    ld.param.u64 %rd_B, [p_b];
    ld.param.u32 %r_M, [p_m];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_K, [p_k];
    ld.param.u32 %r_kbn, [p_k_blocks];
    ld.param.u32 %r_sk, [p_split_k];

    shl.b32 %r_m_start, %r_mb, {m_shift};
    shl.b32 %r_n_start, %r_nb, 6;
    setp.ge.u32 %p_empty, %r_m_start, %r_M;
    @%p_empty bra EARLY_EXIT;
    setp.ge.u32 %p_empty, %r_n_start, %r_N;
    @%p_empty bra EARLY_EXIT;

    // Partition [0, k_blocks) across split_k CTAs in maximally balanced ascending chunks
    div.u32 %r_kchunk, %r_kbn, %r_sk;
    rem.u32 %r_krem, %r_kbn, %r_sk;
    setp.lt.u32 %p_klt, %r_ks, %r_krem;
    mul.lo.u32 %r_kb0, %r_ks, %r_kchunk;
    min.u32 %r_tmp, %r_ks, %r_krem;
    add.u32 %r_kb0, %r_kb0, %r_tmp;
    selp.u32 %r_klen, 1, 0, %p_klt;
    add.u32 %r_klen, %r_klen, %r_kchunk;
    add.u32 %r_kb_end, %r_kb0, %r_klen;
{zero_acc_before_split}    setp.ge.u32 %p_empty, %r_kb0, %r_kb_end;
    @%p_empty bra {empty_split_target};

    sub.u32 %r_m_last, %r_M, 1;
    sub.u32 %r_n_last, %r_N, 1;
    cvt.u64.u32 %rd_K_bytes, %r_K;
    shl.b64 %rd_K_bytes, %rd_K_bytes, 1;

    // Precompute cp.async per-thread load coords & XOR-swizzled SMEM base
    shr.u32 %r_trow, %r_tid, 3;
    and.b32 %r_tchunk, %r_tid, 7;
    shl.b32 %r_tc_bytes, %r_tchunk, 4;
    mov.u32 %r_base_a0, sA0;
    mov.u32 %r_base_b0, sB0;
    mov.u32 %r_base_a1, sA1;
    mov.u32 %r_base_b1, sB1;
    and.b32 %r_swz, %r_trow, 7;
    xor.b32 %r_swz, %r_tchunk, %r_swz;
    shl.b32 %r_swz, %r_swz, 4;
    shl.b32 %r_tmp, %r_trow, 7;
    add.u32 %r_smem_t0, %r_tmp, %r_swz;

{warp_setup}
{zero_acc_before_loop}
    // 2-stage ping-pong cp.async mainloop over K-blocks [kb0, kb_end)
    mov.u32 %r_kb, %r_kb0;
{load_s0_init}

K_LOOP_S0:
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_kb_end;
    @!%p_has_next bra LAST_S0;

{load_s1_next}
    cp.async.wait_group 1;
    bar.sync 0;
{comp_s0}
    bar.sync 0;

    mov.u32 %r_kb, %r_kb_next;
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_kb_end;
    @!%p_has_next bra LAST_S1;

{load_s0_next}
    cp.async.wait_group 1;
    bar.sync 0;
{comp_s1}
    bar.sync 0;
    mov.u32 %r_kb, %r_kb_next;
    bra K_LOOP_S0;

LAST_S0:
    cp.async.wait_group 0;
    bar.sync 0;
{comp_s0_last}
    bra EPILOGUE;

LAST_S1:
    cp.async.wait_group 0;
    bar.sync 0;
{comp_s1_last}

EPILOGUE:
{chr(10).join(epi_lines)}

EARLY_EXIT:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 5. Pure-PTX Zero-Spill DeepSeek FP8 Blockwise Split-K GEMM Emitter
# ---------------------------------------------------------------------------


def _emit_fp8_compute_stage(stage_tag: str, call_id: str, kb_reg: str, *, tile_m: int) -> list[str]:
    """Emit 4x k32 ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` + per-128-K-block FP32 scale promotion."""
    m_rep = 1 if tile_m == 16 else 2
    n_rep = 2 if tile_m == 16 else 4
    n_pairs = n_rep // 2

    lines: list[str] = [
        f"    mul.wide.u32 %rd_tmp, {kb_reg}, 4;",
        "    add.u64 %rd_src, %rd_sb_row, %rd_tmp;",
        "    ld.global.f32 %f_sb, [%rd_src];",
    ]
    for mi in range(m_rep):
        lines.extend(
            [
                "    mov.f32 %f_sa0, 0f00000000;",
                "    mov.f32 %f_sa1, 0f00000000;",
                f"    add.u64 %rd_src, %rd_sa_{mi}0, %rd_tmp;",
                f"    @%p_r{mi}0 ld.global.f32 %f_sa0, [%rd_src];",
                f"    add.u64 %rd_src, %rd_sa_{mi}1, %rd_tmp;",
                f"    @%p_r{mi}1 ld.global.f32 %f_sa1, [%rd_src];",
                "    mul.f32 %f_s0, %f_sa0, %f_sb;",
                "    mul.f32 %f_s1, %f_sa1, %f_sb;",
            ]
        )
        for j in range(n_rep):
            for c in range(4):
                lines.append(f"    mov.f32 %in_{j}_{c}, 0f00000000;")

        a_mi_off = mi * 2048
        for ks in range(4):
            xor_imm = ks * 2
            lda = f"%r_la_{stage_tag}_{call_id}_{mi}_{ks}"
            ldb = f"%r_lb_{stage_tag}_{call_id}_{mi}_{ks}"
            a_addr = f"[{lda}+{a_mi_off}]" if a_mi_off else f"[{lda}]"
            lines.extend(
                [
                    f"    xor.b32 %r_tmp, %r_swz_a, {xor_imm};",
                    "    shl.b32 %r_tmp, %r_tmp, 4;",
                    "    add.u32 %r_off_tmp, %r_row_a_off, %r_tmp;",
                    f"    add.u32 {lda}, %r_base_a{stage_tag}, %r_off_tmp;",
                    f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%ra0, %ra1, %ra2, %ra3}}, {a_addr};",
                    f"    xor.b32 %r_tmp, %r_swz_b, {xor_imm};",
                    "    shl.b32 %r_tmp, %r_tmp, 4;",
                    "    add.u32 %r_off_tmp, %r_row_b_off, %r_tmp;",
                    f"    add.u32 {ldb}, %r_base_b{stage_tag}, %r_off_tmp;",
                ]
            )
            for p in range(n_pairs):
                j0, j1 = 2 * p, 2 * p + 1
                b_addr = f"[{ldb}+{p * 2048}]" if p else f"[{ldb}]"
                lines.append(f"    ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%rb0, %rb1, %rb2, %rb3}}, {b_addr};")
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%in_{j0}_0, %in_{j0}_1, %in_{j0}_2, %in_{j0}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb0, %rb1}}, "
                    f"{{%in_{j0}_0, %in_{j0}_1, %in_{j0}_2, %in_{j0}_3}};"
                )
                lines.append(
                    f"    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    f"{{%in_{j1}_0, %in_{j1}_1, %in_{j1}_2, %in_{j1}_3}}, "
                    f"{{%ra0, %ra1, %ra2, %ra3}}, {{%rb2, %rb3}}, "
                    f"{{%in_{j1}_0, %in_{j1}_1, %in_{j1}_2, %in_{j1}_3}};"
                )

        for j in range(n_rep):
            lines.extend(
                [
                    f"    fma.rn.f32 %out_{mi}_{j}_0, %in_{j}_0, %f_s0, %out_{mi}_{j}_0;",
                    f"    fma.rn.f32 %out_{mi}_{j}_1, %in_{j}_1, %f_s0, %out_{mi}_{j}_1;",
                    f"    fma.rn.f32 %out_{mi}_{j}_2, %in_{j}_2, %f_s1, %out_{mi}_{j}_2;",
                    f"    fma.rn.f32 %out_{mi}_{j}_3, %in_{j}_3, %f_s1, %out_{mi}_{j}_3;",
                ]
            )
    return lines


def _fp8_entry_name(tile_m: int, epilogue: str) -> str:
    return f"sleek_splitk_fp8_m{tile_m}_{epilogue}"


def splitk_fp8_blockwise_gemm_ptx(
    target: str,
    *,
    tile_m: int = 16,
    epilogue: str = "partials_f32",
    include_fence: bool = True,
) -> str:
    """Emit pure-PTX 8.8+ zero-spill DeepSeek ``1x128 x 128x128`` FP8 Blockwise Split-K GEMM kernel.

    Uses ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` with ``tile_m in {16, 64}``,
    ``BN=64``, ``BK=128`` (exact per-128-K-block FP32 scale promotion). Supports ``epilogue`` in
    ``{"direct_bf16", "direct_f32", "partials_f32", "tma_reduce_f32"}`` and ``include_fence`` control.
    """
    tgt = _validate_target(target)
    tm = _validate_tile_m(tile_m, "splitk_fp8_blockwise_gemm_ptx")
    epi = _validate_epilogue(epilogue, "splitk_fp8_blockwise_gemm_ptx")
    entry_name = _fp8_entry_name(tm, epi)

    m_rep = 1 if tm == 16 else 2
    n_rep = 2 if tm == 16 else 4
    sa_bytes = tm * 128  # 2048 B for tile_m=16, 8192 B for tile_m=64
    sb_bytes = 64 * 128  # 8192 B
    m_shift = 4 if tm == 16 else 6

    out_param = ".param .align 64 .b8 p_tmap[128]," if epi == "tma_reduce_f32" else ".param .u64 p_out,"
    in_regs = ", ".join(f"%in_{j}_{c}" for j in range(n_rep) for c in range(4))
    out_regs = ", ".join(
        f"%out_{mi}_{j}_{c}" for mi in range(m_rep) for j in range(n_rep) for c in range(4)
    )
    zero_outer = "\n".join(
        f"    mov.f32 %out_{mi}_{j}_{c}, 0f00000000;"
        for mi in range(m_rep)
        for j in range(n_rep)
        for c in range(4)
    )
    sa_pred_decls = (
        "    .reg .pred %p_r00, %p_r01, %p_r10, %p_r11;"
        if m_rep == 2
        else "    .reg .pred %p_r00, %p_r01;"
    )
    sa_ptr_decls = (
        "    .reg .u64 %rd_sa_00, %rd_sa_01, %rd_sa_10, %rd_sa_11;"
        if m_rep == 2
        else "    .reg .u64 %rd_sa_00, %rd_sa_01;"
    )

    if tm == 16:
        warp_and_scale_setup = """    mov.u32 %r_wm, 0;
    mov.u32 %r_wn, %r_warp;
    // A: a_row = lane & 15
    and.b32 %r_rg, %r_lane, 15;
    shl.b32 %r_row_a_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_a, %r_lane, 4;
    xor.b32 %r_swz_a, %r_swz_a, %r_tmp;
    // B: b_row = warp_n * 16 + ((lane >> 4) << 3) + (lane & 7)
    shl.b32 %r_tmp, %r_wn, 4;
    shr.u32 %r_rg, %r_lane, 4;
    shl.b32 %r_rg, %r_rg, 3;
    add.u32 %r_tmp, %r_tmp, %r_rg;
    and.b32 %r_rg, %r_lane, 7;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_b_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_b, %r_lane, 3;
    and.b32 %r_swz_b, %r_swz_b, 1;
    xor.b32 %r_swz_b, %r_swz_b, %r_tmp;

    // scale_a row pointers for this thread's 2 rows (gid, gid+8)
    add.u32 %r_row0, %r_m_start, %r_gid;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p_r00, %r_row0, %r_M;
    setp.lt.u32 %p_r01, %r_row1, %r_M;
    min.u32 %r_rg_safe, %r_row0, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_00, %rd_SA, %rd_tmp;
    min.u32 %r_rg_safe, %r_row1, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_01, %rd_SA, %rd_tmp;"""
    else:
        warp_and_scale_setup = """    shr.u32 %r_wm, %r_warp, 1;
    and.b32 %r_wn, %r_warp, 1;
    // A: a_row = warp_m * 32 + (lane & 15)
    shl.b32 %r_tmp, %r_wm, 5;
    and.b32 %r_rg, %r_lane, 15;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_a_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_a, %r_lane, 4;
    xor.b32 %r_swz_a, %r_swz_a, %r_tmp;
    // B: b_row = warp_n * 32 + ((lane >> 4) << 3) + (lane & 7)
    shl.b32 %r_tmp, %r_wn, 5;
    shr.u32 %r_rg, %r_lane, 4;
    shl.b32 %r_rg, %r_rg, 3;
    add.u32 %r_tmp, %r_tmp, %r_rg;
    and.b32 %r_rg, %r_lane, 7;
    add.u32 %r_rg, %r_tmp, %r_rg;
    shl.b32 %r_row_b_off, %r_rg, 7;
    and.b32 %r_tmp, %r_rg, 7;
    shr.u32 %r_swz_b, %r_lane, 3;
    and.b32 %r_swz_b, %r_swz_b, 1;
    xor.b32 %r_swz_b, %r_swz_b, %r_tmp;

    // scale_a row pointers for this thread's 4 rows (mi=0: +0,+8; mi=1: +16,+24)
    shl.b32 %r_tmp, %r_wm, 5;
    add.u32 %r_row0, %r_m_start, %r_tmp;
    add.u32 %r_row0, %r_row0, %r_gid;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p_r00, %r_row0, %r_M;
    setp.lt.u32 %p_r01, %r_row1, %r_M;
    min.u32 %r_rg_safe, %r_row0, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_00, %rd_SA, %rd_tmp;
    min.u32 %r_rg_safe, %r_row1, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_01, %rd_SA, %rd_tmp;

    add.u32 %r_row0, %r_row0, 16;
    add.u32 %r_row1, %r_row0, 8;
    setp.lt.u32 %p_r10, %r_row0, %r_M;
    setp.lt.u32 %p_r11, %r_row1, %r_M;
    min.u32 %r_rg_safe, %r_row0, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_10, %rd_SA, %rd_tmp;
    min.u32 %r_rg_safe, %r_row1, %r_m_last;
    mul.wide.u32 %rd_tmp, %r_rg_safe, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sa_11, %rd_SA, %rd_tmp;"""

    load_s0_init = "\n".join(_emit_cp_async_stage("0", "i0", "%r_kb", tile_m=tm, predicate_b=False))
    load_s1_next = "\n".join(_emit_cp_async_stage("1", "n1", "%r_kb_next", tile_m=tm, predicate_b=False))
    load_s0_next = "\n".join(_emit_cp_async_stage("0", "n0", "%r_kb_next", tile_m=tm, predicate_b=False))
    comp_s0 = "\n".join(_emit_fp8_compute_stage("0", "m0", "%r_kb", tile_m=tm))
    comp_s1 = "\n".join(_emit_fp8_compute_stage("1", "m1", "%r_kb", tile_m=tm))
    comp_s0_last = "\n".join(_emit_fp8_compute_stage("0", "l0", "%r_kb", tile_m=tm))
    comp_s1_last = "\n".join(_emit_fp8_compute_stage("1", "l1", "%r_kb", tile_m=tm))

    smem_ssa_regs = ", ".join(
        [
            "%r_base_a0", "%r_base_b0", "%r_base_a1", "%r_base_b1", "%r_smem_t0", "%r_off_tmp",
            "%r_da_0_i0", "%r_db_0_i0", "%r_da_1_n1", "%r_db_1_n1", "%r_da_0_n0", "%r_db_0_n0",
            *(
                f"%r_la_{s}_{cid}_{mi}_{ks}"
                for s, cid in (("0", "m0"), ("1", "m1"), ("0", "l0"), ("1", "l1"))
                for mi in range(m_rep)
                for ks in range(4)
            ),
            *(
                f"%r_lb_{s}_{cid}_{mi}_{ks}"
                for s, cid in (("0", "m0"), ("1", "m1"), ("0", "l0"), ("1", "l1"))
                for mi in range(m_rep)
                for ks in range(4)
            ),
        ]
    )

    epi_lines, epi_regs = _emit_epilogue(
        tile_m=tm,
        epilogue=epi,
        acc_prefix="out",
        predicate_col=False,
        include_fence=include_fence,
    )
    if epi == "tma_reduce_f32":
        zero_outer_before_split = ""
        empty_split_target = "EARLY_EXIT"
        zero_outer_before_loop = f"\n{zero_outer}\n"
    else:
        zero_outer_before_split = f"{zero_outer}\n"
        empty_split_target = "EPILOGUE"
        zero_outer_before_loop = ""

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_a,
    .param .u64 p_sa,
    .param .u64 p_b,
    .param .u64 p_sb,
    {out_param}
    .param .u32 p_m,
    .param .u32 p_n,
    .param .u32 p_k,
    .param .u32 p_k_blocks,
    .param .u32 p_split_k
)
.maxntid 128, 1, 1
{{
    .shared .align 128 .b8 sA0[{sa_bytes}];
    .shared .align 128 .b8 sB0[{sb_bytes}];
    .shared .align 128 .b8 sA1[{sa_bytes}];
    .shared .align 128 .b8 sB1[{sb_bytes}];

    .reg .pred %p_inb, %p_has_next, %p_klt, %p_empty;
{sa_pred_decls}
    .reg .u32 %r_mb, %r_nb, %r_ks, %r_tid, %r_warp, %r_lane, %r_wm, %r_wn, %r_gid, %r_tig;
    .reg .u32 %r_M, %r_N, %r_K, %r_kbn, %r_sk, %r_m_start, %r_n_start, %r_m_last, %r_sb_row;
    .reg .u32 %r_kchunk, %r_krem, %r_kb0, %r_klen, %r_kb_end, %r_kb, %r_kb_next;
    .reg .u32 %r_trow, %r_tchunk, %r_tc_bytes, %r_swz, %r_rg, %r_rg_safe, %r_sz;
    .reg .u32 %r_row_a_off, %r_swz_a, %r_row_b_off, %r_swz_b;
    .reg .u32 {smem_ssa_regs};
    .reg .u32 %r_row0, %r_row1, %r_col_base, %r_tmp;
    .reg .b32 %ra0, %ra1, %ra2, %ra3, %rb0, %rb1, %rb2, %rb3;
    .reg .u64 %rd_A, %rd_SA, %rd_B, %rd_SB, %rd_K_bytes, %rd_src, %rd_tmp, %rd_kcol, %rd_sb_row;
{sa_ptr_decls}
    .reg .f32 %f_sb, %f_sa0, %f_sa1, %f_s0, %f_s1;
    .reg .f32 {in_regs};
    .reg .f32 {out_regs};
{epi_regs}

    mov.u32 %r_mb, %ctaid.x;
    mov.u32 %r_nb, %ctaid.y;
    mov.u32 %r_ks, %ctaid.z;
    mov.u32 %r_tid, %tid.x;
    shr.u32 %r_warp, %r_tid, 5;
    and.b32 %r_lane, %r_tid, 31;
    shr.u32 %r_gid, %r_lane, 2;
    and.b32 %r_tig, %r_lane, 3;

    ld.param.u64 %rd_A, [p_a];
    ld.param.u64 %rd_SA, [p_sa];
    ld.param.u64 %rd_B, [p_b];
    ld.param.u64 %rd_SB, [p_sb];
    ld.param.u32 %r_M, [p_m];
    ld.param.u32 %r_N, [p_n];
    ld.param.u32 %r_K, [p_k];
    ld.param.u32 %r_kbn, [p_k_blocks];
    ld.param.u32 %r_sk, [p_split_k];

    shl.b32 %r_m_start, %r_mb, {m_shift};
    shl.b32 %r_n_start, %r_nb, 6;
    setp.ge.u32 %p_empty, %r_m_start, %r_M;
    @%p_empty bra EARLY_EXIT;
    setp.ge.u32 %p_empty, %r_n_start, %r_N;
    @%p_empty bra EARLY_EXIT;

    // Partition [0, k_blocks) across split_k CTAs in maximally balanced ascending chunks
    div.u32 %r_kchunk, %r_kbn, %r_sk;
    rem.u32 %r_krem, %r_kbn, %r_sk;
    setp.lt.u32 %p_klt, %r_ks, %r_krem;
    mul.lo.u32 %r_kb0, %r_ks, %r_kchunk;
    min.u32 %r_tmp, %r_ks, %r_krem;
    add.u32 %r_kb0, %r_kb0, %r_tmp;
    selp.u32 %r_klen, 1, 0, %p_klt;
    add.u32 %r_klen, %r_klen, %r_kchunk;
    add.u32 %r_kb_end, %r_kb0, %r_klen;
{zero_outer_before_split}    setp.ge.u32 %p_empty, %r_kb0, %r_kb_end;
    @%p_empty bra {empty_split_target};

    sub.u32 %r_m_last, %r_M, 1;
    cvt.u64.u32 %rd_K_bytes, %r_K;

    // Precompute cp.async per-thread load coords & XOR-swizzled SMEM base
    shr.u32 %r_trow, %r_tid, 3;
    and.b32 %r_tchunk, %r_tid, 7;
    shl.b32 %r_tc_bytes, %r_tchunk, 4;
    mov.u32 %r_base_a0, sA0;
    mov.u32 %r_base_b0, sB0;
    mov.u32 %r_base_a1, sA1;
    mov.u32 %r_base_b1, sB1;
    and.b32 %r_swz, %r_trow, 7;
    xor.b32 %r_swz, %r_tchunk, %r_swz;
    shl.b32 %r_swz, %r_swz, 4;
    shl.b32 %r_tmp, %r_trow, 7;
    add.u32 %r_smem_t0, %r_tmp, %r_swz;

    // scale_b row for BN=64 tile lies inside 128-row weight block nb >> 1
    shr.u32 %r_sb_row, %r_nb, 1;
    mul.wide.u32 %rd_tmp, %r_sb_row, %r_kbn;
    shl.b64 %rd_tmp, %rd_tmp, 2;
    add.u64 %rd_sb_row, %rd_SB, %rd_tmp;

{warp_and_scale_setup}
{zero_outer_before_loop}
    // 2-stage ping-pong cp.async mainloop over K-blocks [kb0, kb_end)
    mov.u32 %r_kb, %r_kb0;
{load_s0_init}

K_LOOP_S0:
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_kb_end;
    @!%p_has_next bra LAST_S0;

{load_s1_next}
    cp.async.wait_group 1;
    bar.sync 0;
{comp_s0}
    bar.sync 0;

    mov.u32 %r_kb, %r_kb_next;
    add.u32 %r_kb_next, %r_kb, 1;
    setp.lt.u32 %p_has_next, %r_kb_next, %r_kb_end;
    @!%p_has_next bra LAST_S1;

{load_s0_next}
    cp.async.wait_group 1;
    bar.sync 0;
{comp_s1}
    bar.sync 0;
    mov.u32 %r_kb, %r_kb_next;
    bra K_LOOP_S0;

LAST_S0:
    cp.async.wait_group 0;
    bar.sync 0;
{comp_s0_last}
    bra EPILOGUE;

LAST_S1:
    cp.async.wait_group 0;
    bar.sync 0;
{comp_s1_last}

EPILOGUE:
{chr(10).join(epi_lines)}

EARLY_EXIT:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 6. Pure-PTX Zero-Spill Deterministic Reduction & FP32->BF16 Epilogue Emitters
# ---------------------------------------------------------------------------


def splitk_reduce_ptx(target: str, *, out_dtype: str = "bfloat16") -> str:
    """Emit pure-PTX 8.8+ zero-spill deterministic ascending-order Split-K reducer (``v4.f32``).

    Sums ``partials[0 .. split_k-1, idx]`` in strict ascending order into ``out[idx]``
    (``bfloat16`` or ``float32``). Requires ``MN = M * N`` divisible by 4.
    """
    tgt = _validate_target(target)
    norm_out = _validate_out_dtype(out_dtype, "splitk_reduce_ptx")
    entry_name = f"sleek_splitk_reduce_{norm_out}"

    if norm_out == "bfloat16":
        extra_regs = "    .reg .b32 %r_pk0, %r_pk1;"
        store_out = """    shl.b64 %rd_tmp, %rd_elem, 1;
    add.u64 %rd_out, %rd_out, %rd_tmp;
    cvt.rn.bf16x2.f32 %r_pk0, %fa1, %fa0;
    cvt.rn.bf16x2.f32 %r_pk1, %fa3, %fa2;
    st.global.b32 [%rd_out], %r_pk0;
    st.global.b32 [%rd_out+4], %r_pk1;"""
    else:
        extra_regs = ""
        store_out = """    shl.b64 %rd_tmp, %rd_elem, 2;
    add.u64 %rd_out, %rd_out, %rd_tmp;
    st.global.v2.f32 [%rd_out], {%fa0, %fa1};
    st.global.v2.f32 [%rd_out+8], {%fa2, %fa3};"""

    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry {entry_name}(
    .param .u64 p_partials,
    .param .u64 p_out,
    .param .u64 p_mn,
    .param .u32 p_split_k
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob, %p_loop;
    .reg .u32 %r_bx, %r_tx, %r_sk, %r_ks;
    .reg .u64 %rd_src, %rd_out, %rd_mn, %rd_elem, %rd_stride, %rd_tmp;
    .reg .f32 %fa0, %fa1, %fa2, %fa3, %fv0, %fv1, %fv2, %fv3;
{extra_regs}

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tx, %tid.x;
    ld.param.u64 %rd_src, [p_partials];
    ld.param.u64 %rd_out, [p_out];
    ld.param.u64 %rd_mn, [p_mn];
    ld.param.u32 %r_sk, [p_split_k];

    cvt.u64.u32 %rd_elem, %r_bx;
    shl.b64 %rd_elem, %rd_elem, 8;
    cvt.u64.u32 %rd_tmp, %r_tx;
    add.u64 %rd_elem, %rd_elem, %rd_tmp;
    shl.b64 %rd_elem, %rd_elem, 2;

    setp.ge.u64 %p_oob, %rd_elem, %rd_mn;
    @%p_oob bra EXIT;

    shl.b64 %rd_stride, %rd_mn, 2;
    shl.b64 %rd_tmp, %rd_elem, 2;
    add.u64 %rd_src, %rd_src, %rd_tmp;

    mov.f32 %fa0, 0f00000000;
    mov.f32 %fa1, 0f00000000;
    mov.f32 %fa2, 0f00000000;
    mov.f32 %fa3, 0f00000000;
    mov.u32 %r_ks, 0;
    setp.eq.u32 %p_oob, %r_sk, 0;
    @%p_oob bra STORE;

SUM_LOOP:
    ld.global.v4.f32 {{%fv0, %fv1, %fv2, %fv3}}, [%rd_src];
    add.f32 %fa0, %fa0, %fv0;
    add.f32 %fa1, %fa1, %fv1;
    add.f32 %fa2, %fa2, %fv2;
    add.f32 %fa3, %fa3, %fv3;
    add.u64 %rd_src, %rd_src, %rd_stride;
    add.u32 %r_ks, %r_ks, 1;
    setp.lt.u32 %p_loop, %r_ks, %r_sk;
    @%p_loop bra SUM_LOOP;

STORE:
{store_out}
EXIT:
    ret;
}}
"""


def f32_to_bf16_ptx(target: str) -> str:
    """Emit pure-PTX 8.8+ zero-spill coalesced ``float32 -> bfloat16`` converter (``v4.f32``)."""
    tgt = _validate_target(target)
    return f"""
.version {_ptx_version(tgt)}
.target {tgt}
.address_size 64

.visible .entry sleek_splitk_f32_to_bf16(
    .param .u64 p_src,
    .param .u64 p_dst,
    .param .u64 p_mn
)
.maxntid 256, 1, 1
{{
    .reg .pred %p_oob;
    .reg .u32 %r_bx, %r_tx;
    .reg .b32 %r_pk0, %r_pk1;
    .reg .u64 %rd_src, %rd_dst, %rd_mn, %rd_elem, %rd_tmp;
    .reg .f32 %f0, %f1, %f2, %f3;

    mov.u32 %r_bx, %ctaid.x;
    mov.u32 %r_tx, %tid.x;
    ld.param.u64 %rd_src, [p_src];
    ld.param.u64 %rd_dst, [p_dst];
    ld.param.u64 %rd_mn, [p_mn];

    cvt.u64.u32 %rd_elem, %r_bx;
    shl.b64 %rd_elem, %rd_elem, 8;
    cvt.u64.u32 %rd_tmp, %r_tx;
    add.u64 %rd_elem, %rd_elem, %rd_tmp;
    shl.b64 %rd_elem, %rd_elem, 2;

    setp.ge.u64 %p_oob, %rd_elem, %rd_mn;
    @%p_oob bra EXIT;

    shl.b64 %rd_tmp, %rd_elem, 2;
    add.u64 %rd_src, %rd_src, %rd_tmp;
    ld.global.v4.f32 {{%f0, %f1, %f2, %f3}}, [%rd_src];

    cvt.rn.bf16x2.f32 %r_pk0, %f1, %f0;
    cvt.rn.bf16x2.f32 %r_pk1, %f3, %f2;

    shl.b64 %rd_tmp, %rd_elem, 1;
    add.u64 %rd_dst, %rd_dst, %rd_tmp;
    st.global.b32 [%rd_dst], %r_pk0;
    st.global.b32 [%rd_dst+4], %r_pk1;

EXIT:
    ret;
}}
"""


# ---------------------------------------------------------------------------
# 7. Cached NativeKernel Loaders
# ---------------------------------------------------------------------------


def _get_bf16_kernel(target: str, tile_m: int, epilogue: str) -> NativeKernel:
    kname = _bf16_entry_name(tile_m, epilogue)

    def _compile() -> bytes:
        ptx = splitk_bf16_gemm_ptx(target, tile_m=tile_m, epilogue=epilogue, include_fence=True)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("splitk", ("bf16", target, tile_m, epilogue), kname, _compile)


def _get_fp8_kernel(target: str, tile_m: int, epilogue: str) -> NativeKernel:
    kname = _fp8_entry_name(tile_m, epilogue)

    def _compile() -> bytes:
        ptx = splitk_fp8_blockwise_gemm_ptx(target, tile_m=tile_m, epilogue=epilogue, include_fence=True)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("splitk", ("fp8", target, tile_m, epilogue), kname, _compile)


def _get_reduce_kernel(target: str, out_dtype: str) -> NativeKernel:
    norm_out = _validate_out_dtype(out_dtype, "_get_reduce_kernel")
    kname = f"sleek_splitk_reduce_{norm_out}"

    def _compile() -> bytes:
        ptx = splitk_reduce_ptx(target, out_dtype=norm_out)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("splitk", ("reduce", target, norm_out), kname, _compile)


def _get_f32_to_bf16_kernel(target: str) -> NativeKernel:
    kname = "sleek_splitk_f32_to_bf16"

    def _compile() -> bytes:
        ptx = f32_to_bf16_ptx(target)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel("splitk", ("f32_to_bf16", target), kname, _compile)


# ---------------------------------------------------------------------------
# 8. Public Runtime Entry Points (BF16 & DeepSeek FP8 Blockwise Split-K GEMM)
# ---------------------------------------------------------------------------


def _prepare_out_and_workspace(
    *,
    M: int,
    N: int,
    sk: int,
    mode: str,
    out_dtype: Any,
    out: Any,
    workspace: SplitKWorkspace | None,
    read_inputs: list[tuple[str, Any]],
    alloc_ref: Any,
    eff_stream: cuda.Stream | None,
    fn_name: str,
) -> tuple[Any, SplitKWorkspace | None, str]:
    """Validate shapes, devices, alignment, aliasing, and capture guards; allocate missing buffers on ``eff_stream``."""
    req_out = _validate_out_dtype(out_dtype, fn_name) if out_dtype is not None else None
    if out is not None:
        if len(out.shape) != 2 or tuple(int(v) for v in out.shape) != (M, N):
            raise ValueError(f"{fn_name}: out shape {tuple(out.shape)} != expected {(M, N)}")
        norm_out = _validate_out_dtype(out, fn_name)
        if req_out is not None and norm_out != req_out:
            raise ValueError(
                f"{fn_name}: out dtype {norm_out!r} conflicts with explicit out_dtype={req_out!r}"
            )
        _check_cuda_tensor("out", out, (norm_out,), fn_name)
        _check_writable("out", out, fn_name)
        req_align = 16 if (sk > 1 and mode == "tma_reduce" and norm_out == "float32") else (
            8 if norm_out == "float32" else 4
        )
        if (int(out.data_ptr()) % req_align) != 0:
            raise ValueError(f"{fn_name}: out pointer must be {req_align}-byte aligned")
    else:
        norm_out = "bfloat16" if req_out is None else req_out

    need_ws_slices = 0
    if sk > 1:
        if mode == "deterministic":
            need_ws_slices = sk
        elif norm_out == "bfloat16":
            need_ws_slices = 1

    if workspace is not None:
        if not isinstance(workspace, SplitKWorkspace):
            raise TypeError(f"{fn_name}: workspace must be a SplitKWorkspace, got {type(workspace).__name__}")
        workspace.validate(M, N, max(1, need_ws_slices))

    provided_written: list[tuple[str, Any]] = []
    if out is not None:
        provided_written.append(("out", out))
    if workspace is not None:
        provided_written.append(("workspace.partials", workspace.partials))

    dev_idx = _check_same_cuda_device([*read_inputs, *provided_written], fn_name)
    _check_primary_cuda_device(dev_idx, fn_name)

    for i in range(len(provided_written)):
        wn1, wb1 = provided_written[i]
        for j in range(i + 1, len(provided_written)):
            wn2, wb2 = provided_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn_name}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn_name}: {wn1} must not alias or overlap {rn} in memory")

    need_alloc_out = out is None
    need_alloc_ws = need_ws_slices > 0 and workspace is None
    if need_alloc_out or need_alloc_ws:
        if _capture.depth:
            which = "'out'" if need_alloc_out else "'workspace'"
            raise CaptureError(f"{fn_name}: {which} must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            if need_alloc_out:
                out = alloc_like(alloc_ref, (M, N), dtype=norm_out)
                if foreign_ext is not None and hasattr(out, "record_stream"):
                    out.record_stream(foreign_ext)
            if need_alloc_ws:
                workspace = SplitKWorkspace.allocate(M, N, need_ws_slices, ref=alloc_ref)
                if foreign_ext is not None and hasattr(workspace.partials, "record_stream"):
                    workspace.partials.record_stream(foreign_ext)

    return out, workspace, norm_out


def splitk_bf16_gemm(
    a: Any,
    b: Any,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    batch_invariant: bool = False,
):
    """Compute Blackwell Split-K BF16 GEMM ``out = a @ b.T``.

    Arguments:
      - ``a``: ``[M, K]`` contiguous CUDA ``bfloat16`` (arbitrary ``M >= 1``, ``K % 64 == 0``).
      - ``b``: ``[N, K]`` contiguous CUDA ``bfloat16`` (``N % 16 == 0``).
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 64``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``"bfloat16"`` (default when ``out is None``) or ``"float32"``
        (inferred from ``out`` when ``None``; must match ``out`` if both are supplied).
      - ``out`` / ``workspace``: optional pre-allocated buffers for 0-allocation ``CUDAGraph`` capture.
      - ``batch_invariant``: when ``True``, locks ``(tile_m=64, split_k)`` strictly independent of ``M``
        and requires ``mode="deterministic"`` for exact 0-bit batch invariance across varying ``M``.
    """
    fn = "splitk_bf16_gemm"
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError(f"{fn}: expects 2-D a [M, K] and b [N, K], got a={tuple(a.shape)}, b={tuple(b.shape)}")
    M, K = (int(v) for v in a.shape)
    N, Kb = (int(v) for v in b.shape)
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: shape mismatch a={(M, K)}, b={(N, Kb)}")
    if M > _MAX_DIM or N > _MAX_DIM or K > _MAX_DIM:
        raise ValueError(f"{fn}: M, N, K must be <= {_MAX_DIM}, got {(M, N, K)}")
    if (N % 16) != 0:
        raise ValueError(f"{fn}: N must be divisible by 16, got N={N}")
    if (K % 64) != 0:
        raise ValueError(f"{fn}: K must be divisible by 64, got K={K}")

    eff_mode = _validate_mode(mode, fn)
    bi = bool(batch_invariant)
    if bi and eff_mode != "deterministic":
        raise ValueError(
            f"{fn}: batch_invariant=True requires mode='deterministic' (got mode={mode!r}); "
            "hardware TMA reduce-store is non-deterministic across K-splits"
        )
    _check_cuda_tensor("a", a, ("bfloat16",), fn)
    _check_cuda_tensor("b", b, ("bfloat16",), fn)
    if (int(a.data_ptr()) % 16) != 0 or (int(b.data_ptr()) % 16) != 0:
        raise ValueError(f"{fn}: a and b pointers must be 16-byte aligned")

    eff_target = _resolve_optional_target(target)
    sk = _resolve_split_k(split_k, M, N, K, precision="bf16", target=eff_target, fn_name=fn, batch_invariant=bi)
    tile_m = _choose_tile_m(M, batch_invariant=bi)
    m_tiles = (M + tile_m - 1) // tile_m
    n_tiles = (N + 63) // 64
    k_blocks = K // 64
    _validate_grid(m_tiles, n_tiles, sk, "gemm", fn)

    mn = M * N
    red_blocks = ((mn // 4) + 255) // 256
    if sk > 1:
        _validate_grid(red_blocks, 1, 1, "epilogue", fn)

    read_inputs = [("a", a), ("b", b)]
    in_dev = _check_same_cuda_device(read_inputs, fn)
    _check_primary_cuda_device(in_dev, fn)
    stream_ref = _pick_stream_ref(read_inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    out, workspace, norm_out = _prepare_out_and_workspace(
        M=M,
        N=N,
        sk=sk,
        mode=eff_mode,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        read_inputs=read_inputs,
        alloc_ref=stream_ref,
        eff_stream=eff_stream,
        fn_name=fn,
    )

    if sk == 1:
        epi = "direct_bf16" if norm_out == "bfloat16" else "direct_f32"
        nk = _get_bf16_kernel(eff_target, tile_m, epi)
        nk.launch(
            grid=(m_tiles, n_tiles, 1),
            block=(128, 1, 1),
            args=[a, b, out, ("u32", M), ("u32", N), ("u32", K), ("u32", k_blocks), ("u32", 1)],
            stream=eff_stream,
        )
        _bump_version(out)
        return out

    if eff_mode == "deterministic":
        assert workspace is not None
        nk_gemm = _get_bf16_kernel(eff_target, tile_m, "partials_f32")
        nk_gemm.launch(
            grid=(m_tiles, n_tiles, sk),
            block=(128, 1, 1),
            args=[a, b, workspace.partials, ("u32", M), ("u32", N), ("u32", K), ("u32", k_blocks), ("u32", sk)],
            stream=eff_stream,
        )
        nk_red = _get_reduce_kernel(eff_target, norm_out)
        nk_red.launch(
            grid=(red_blocks, 1, 1),
            block=(256, 1, 1),
            args=[workspace.partials, out, ("u64", mn), ("u32", sk)],
            stream=eff_stream,
        )
        _bump_version(workspace.partials)
        _bump_version(out)
        return out

    # mode == "tma_reduce": single-kernel 2-D hardware TMA reduce-store
    accum_buf = out if norm_out == "float32" else workspace.partials[0]  # type: ignore[union-attr]
    _async_zero_f32(accum_buf, mn, eff_stream)
    box_m = 16 if tile_m == 16 else 32
    tmap_bytes = encode_tma_2d_f32(accum_buf, box_m=box_m, box_n=64, rows=M, cols=N)
    if _capture.depth:
        _capture.keep(accum_buf)
        if workspace is not None:
            _capture.keep(workspace.partials)

    nk_tma = _get_bf16_kernel(eff_target, tile_m, "tma_reduce_f32")
    nk_tma.launch(
        grid=(m_tiles, n_tiles, sk),
        block=(128, 1, 1),
        args=[a, b, ("bytes", tmap_bytes), ("u32", M), ("u32", N), ("u32", K), ("u32", k_blocks), ("u32", sk)],
        stream=eff_stream,
    )
    if norm_out == "bfloat16":
        assert workspace is not None
        nk_cvt = _get_f32_to_bf16_kernel(eff_target)
        nk_cvt.launch(
            grid=(red_blocks, 1, 1),
            block=(256, 1, 1),
            args=[accum_buf, out, ("u64", mn)],
            stream=eff_stream,
        )
        _bump_version(workspace.partials)
    _bump_version(out)
    return out


def splitk_fp8_blockwise_gemm(
    a_fp8: Any,
    scale_a: Any,
    b_fp8: Any,
    scale_b: Any,
    *,
    split_k: str | int = "auto",
    mode: str = "deterministic",
    out_dtype: str | None = None,
    out: Any = None,
    workspace: SplitKWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    batch_invariant: bool = False,
):
    """Compute Blackwell Split-K DeepSeek ``1x128 x 128x128`` FP8 Blockwise GEMM ``out = A @ B^T``.

    Arguments:
      - ``a_fp8``: ``[M, K]`` contiguous CUDA ``float8_e4m3fn`` or ``uint8`` (arbitrary ``M >= 1``, ``K % 128 == 0``).
      - ``scale_a``: ``[M, K // 128]`` contiguous CUDA ``float32``.
      - ``b_fp8``: ``[N, K]`` contiguous CUDA ``float8_e4m3fn`` or ``uint8`` (``N % 128 == 0``).
      - ``scale_b``: ``[N // 128, K // 128]`` contiguous CUDA ``float32``.
      - ``split_k``: ``"auto"`` (SM-saturation heuristic) or integer ``1 <= split_k <= K // 128``.
      - ``mode``: ``"deterministic"`` (0-bit deterministic ascending FP32 reduction, default) or
        ``"tma_reduce"`` (single-kernel 2-D hardware TMA reduce-store).
      - ``out_dtype``: ``"bfloat16"`` (default when ``out is None``) or ``"float32"``
        (inferred from ``out`` when ``None``; must match ``out`` if both are supplied).
      - ``out`` / ``workspace``: optional pre-allocated buffers for 0-allocation ``CUDAGraph`` capture.
      - ``batch_invariant``: when ``True``, locks ``(tile_m=64, split_k)`` strictly independent of ``M``
        and requires ``mode="deterministic"`` for exact 0-bit batch invariance across varying ``M``.
    """
    fn = "splitk_fp8_blockwise_gemm"
    if len(a_fp8.shape) != 2 or len(b_fp8.shape) != 2:
        raise ValueError(
            f"{fn}: expects 2-D a_fp8 [M, K] and b_fp8 [N, K], "
            f"got a={tuple(a_fp8.shape)}, b={tuple(b_fp8.shape)}"
        )
    M, K = (int(v) for v in a_fp8.shape)
    N, Kb = (int(v) for v in b_fp8.shape)
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: shape mismatch a={(M, K)}, b={(N, Kb)}")
    if M > _MAX_DIM or N > _MAX_DIM or K > _MAX_DIM:
        raise ValueError(f"{fn}: M, N, K must be <= {_MAX_DIM}, got {(M, N, K)}")
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"{fn}: N and K must be divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks_128 = N // 128

    if tuple(int(v) for v in scale_a.shape) != (M, k_blocks):
        raise ValueError(f"{fn}: scale_a shape {tuple(scale_a.shape)} != expected {(M, k_blocks)}")
    if tuple(int(v) for v in scale_b.shape) != (n_blocks_128, k_blocks):
        raise ValueError(f"{fn}: scale_b shape {tuple(scale_b.shape)} != expected {(n_blocks_128, k_blocks)}")

    eff_mode = _validate_mode(mode, fn)
    bi = bool(batch_invariant)
    if bi and eff_mode != "deterministic":
        raise ValueError(
            f"{fn}: batch_invariant=True requires mode='deterministic' (got mode={mode!r}); "
            "hardware TMA reduce-store is non-deterministic across K-splits"
        )
    _check_cuda_tensor("a_fp8", a_fp8, _FP8_VALID_DTYPES, fn)
    _check_cuda_tensor("scale_a", scale_a, ("float32",), fn)
    _check_cuda_tensor("b_fp8", b_fp8, _FP8_VALID_DTYPES, fn)
    _check_cuda_tensor("scale_b", scale_b, ("float32",), fn)
    if (int(a_fp8.data_ptr()) % 16) != 0 or (int(b_fp8.data_ptr()) % 16) != 0:
        raise ValueError(f"{fn}: a_fp8 and b_fp8 pointers must be 16-byte aligned")
    if (int(scale_a.data_ptr()) % 4) != 0 or (int(scale_b.data_ptr()) % 4) != 0:
        raise ValueError(f"{fn}: scale_a and scale_b pointers must be 4-byte aligned")

    eff_target = _resolve_optional_target(target)
    sk = _resolve_split_k(split_k, M, N, K, precision="fp8", target=eff_target, fn_name=fn, batch_invariant=bi)
    tile_m = _choose_tile_m(M, batch_invariant=bi)
    m_tiles = (M + tile_m - 1) // tile_m
    n_tiles = N // 64
    _validate_grid(m_tiles, n_tiles, sk, "gemm", fn)

    mn = M * N
    red_blocks = ((mn // 4) + 255) // 256
    if sk > 1:
        _validate_grid(red_blocks, 1, 1, "epilogue", fn)

    read_inputs = [("a_fp8", a_fp8), ("scale_a", scale_a), ("b_fp8", b_fp8), ("scale_b", scale_b)]
    in_dev = _check_same_cuda_device(read_inputs, fn)
    _check_primary_cuda_device(in_dev, fn)
    stream_ref = _pick_stream_ref(read_inputs)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    out, workspace, norm_out = _prepare_out_and_workspace(
        M=M,
        N=N,
        sk=sk,
        mode=eff_mode,
        out_dtype=out_dtype,
        out=out,
        workspace=workspace,
        read_inputs=read_inputs,
        alloc_ref=stream_ref,
        eff_stream=eff_stream,
        fn_name=fn,
    )

    if sk == 1:
        epi = "direct_bf16" if norm_out == "bfloat16" else "direct_f32"
        nk = _get_fp8_kernel(eff_target, tile_m, epi)
        nk.launch(
            grid=(m_tiles, n_tiles, 1),
            block=(128, 1, 1),
            args=[
                a_fp8,
                scale_a,
                b_fp8,
                scale_b,
                out,
                ("u32", M),
                ("u32", N),
                ("u32", K),
                ("u32", k_blocks),
                ("u32", 1),
            ],
            stream=eff_stream,
        )
        _bump_version(out)
        return out

    if eff_mode == "deterministic":
        assert workspace is not None
        nk_gemm = _get_fp8_kernel(eff_target, tile_m, "partials_f32")
        nk_gemm.launch(
            grid=(m_tiles, n_tiles, sk),
            block=(128, 1, 1),
            args=[
                a_fp8,
                scale_a,
                b_fp8,
                scale_b,
                workspace.partials,
                ("u32", M),
                ("u32", N),
                ("u32", K),
                ("u32", k_blocks),
                ("u32", sk),
            ],
            stream=eff_stream,
        )
        nk_red = _get_reduce_kernel(eff_target, norm_out)
        nk_red.launch(
            grid=(red_blocks, 1, 1),
            block=(256, 1, 1),
            args=[workspace.partials, out, ("u64", mn), ("u32", sk)],
            stream=eff_stream,
        )
        _bump_version(workspace.partials)
        _bump_version(out)
        return out

    # mode == "tma_reduce": single-kernel 2-D hardware TMA reduce-store
    accum_buf = out if norm_out == "float32" else workspace.partials[0]  # type: ignore[union-attr]
    _async_zero_f32(accum_buf, mn, eff_stream)
    box_m = 16 if tile_m == 16 else 32
    tmap_bytes = encode_tma_2d_f32(accum_buf, box_m=box_m, box_n=64, rows=M, cols=N)
    if _capture.depth:
        _capture.keep(accum_buf)
        if workspace is not None:
            _capture.keep(workspace.partials)

    nk_tma = _get_fp8_kernel(eff_target, tile_m, "tma_reduce_f32")
    nk_tma.launch(
        grid=(m_tiles, n_tiles, sk),
        block=(128, 1, 1),
        args=[
            a_fp8,
            scale_a,
            b_fp8,
            scale_b,
            ("bytes", tmap_bytes),
            ("u32", M),
            ("u32", N),
            ("u32", K),
            ("u32", k_blocks),
            ("u32", sk),
        ],
        stream=eff_stream,
    )
    if norm_out == "bfloat16":
        assert workspace is not None
        nk_cvt = _get_f32_to_bf16_kernel(eff_target)
        nk_cvt.launch(
            grid=(red_blocks, 1, 1),
            block=(256, 1, 1),
            args=[accum_buf, out, ("u64", mn)],
            stream=eff_stream,
        )
        _bump_version(workspace.partials)
    _bump_version(out)
    return out


# ---------------------------------------------------------------------------
# 9. Independent Pure-NumPy Float64 Reference Oracles
# ---------------------------------------------------------------------------


def splitk_bf16_reference_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact ``float64`` reference oracle computing ``a @ b.T`` for BF16 Split-K GEMM.

    Accepts ``float32``/``float64`` arrays (or raw BF16 ``uint16`` bit-pattern arrays).
    """
    fn = "splitk_bf16_reference_f64"
    a_raw = np.asarray(a)
    b_raw = np.asarray(b)
    if a_raw.ndim != 2 or b_raw.ndim != 2:
        raise ValueError(f"{fn}: expects 2-D arrays [M, K] and [N, K], got a={a_raw.shape}, b={b_raw.shape}")
    M, K = a_raw.shape
    N, Kb = b_raw.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: invalid shapes a={(M, K)}, b={(N, Kb)}")
    a_f64 = _dtype.bf16_u16_to_f32(a_raw).astype(np.float64) if a_raw.dtype == np.uint16 else a_raw.astype(np.float64)
    b_f64 = _dtype.bf16_u16_to_f32(b_raw).astype(np.float64) if b_raw.dtype == np.uint16 else b_raw.astype(np.float64)
    return a_f64 @ b_f64.T


def splitk_fp8_blockwise_reference_f64(
    a_fp8: np.ndarray,
    scale_a: np.ndarray,
    b_fp8: np.ndarray,
    scale_b: np.ndarray,
) -> np.ndarray:
    """Exact ``float64`` reference oracle for DeepSeek ``1x128 x 128x128`` FP8 blockwise GEMM.

    Accepts ``a_fp8``/``b_fp8`` as raw OCP FP8 E4M3FN ``uint8`` bit patterns (or already-decoded
    floating arrays) and FP32/FP64 ``scale_a: [M, K//128]``, ``scale_b: [N//128, K//128]``.
    """
    fn = "splitk_fp8_blockwise_reference_f64"
    a_raw = np.asarray(a_fp8)
    b_raw = np.asarray(b_fp8)
    sa = np.asarray(scale_a, dtype=np.float64)
    sb = np.asarray(scale_b, dtype=np.float64)
    if a_raw.ndim != 2 or b_raw.ndim != 2:
        raise ValueError(f"{fn}: expects 2-D a_fp8 [M, K] and b_fp8 [N, K], got a={a_raw.shape}, b={b_raw.shape}")
    M, K = a_raw.shape
    N, Kb = b_raw.shape
    if M <= 0 or N <= 0 or K <= 0 or K != Kb:
        raise ValueError(f"{fn}: invalid shapes a={(M, K)}, b={(N, Kb)}")
    if (N % 128) != 0 or (K % 128) != 0:
        raise ValueError(f"{fn}: N and K must be divisible by 128, got N={N}, K={K}")
    k_blocks = K // 128
    n_blocks = N // 128
    if sa.shape != (M, k_blocks):
        raise ValueError(f"{fn}: scale_a shape {sa.shape} != expected {(M, k_blocks)}")
    if sb.shape != (n_blocks, k_blocks):
        raise ValueError(f"{fn}: scale_b shape {sb.shape} != expected {(n_blocks, k_blocks)}")

    a_f64 = _E4M3FN_LUT_F64[a_raw] if a_raw.dtype == np.uint8 else a_raw.astype(np.float64)
    b_f64 = _E4M3FN_LUT_F64[b_raw] if b_raw.dtype == np.uint8 else b_raw.astype(np.float64)

    out = np.zeros((M, N), dtype=np.float64)
    for kb in range(k_blocks):
        k0, k1 = kb * 128, (kb + 1) * 128
        inner = a_f64[:, k0:k1] @ b_f64[:, k0:k1].T
        sb_expanded = np.repeat(sb[:, kb], 128)[None, :]
        out += inner * (sa[:, kb : kb + 1] * sb_expanded)
    return out
