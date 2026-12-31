# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell CuTe-DSL AOT Causal Depthwise 1-D Convolution (Forward, Backward & Decode).

Implements channel-last ``[B, T, D]`` causal depthwise 1-D convolution compiled through
Layer-2 CuTe DSL AOT (``sleek._aot.compile_cute_factory_aot`` + ``load_aot_cobject``) with
``0 B`` local-memory stack spills, ``sleek_ptx.fence_lint`` and ``pdl_lint`` compliance across
``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, 100% 0-bit determinism
(zero floating-point atomics anywhere), Hardware Programmatic Dependent Launch (PDL
``griddepcontrol.wait`` / ``griddepcontrol.launch_dependents``), optional packed-sequence
document isolation (``doc_id``), optional fused SiLU activation, and zero-allocation
``sleek.cuda.CUDAGraph`` capture and replay:

  - ``causal_conv1d(...)``: coalesced tiled-``T`` shift-register ``[B, T, D]`` forward pass
    supporting ``K in {2, 3, 4}``, ``bfloat16`` / ``float16`` / ``float32`` inputs/weights/bias
    (with ``b32`` / ``v2.f32`` ``D``-vectorized loads/stores when ``D % 2 == 0`` and aligned),
    optional fused SiLU, and optional ``doc_id: int32[B, T]`` (zeroing masked tail positions
    ``doc_id < 0`` and preventing cross-document tap leakage).
  - ``Conv1dBwdWorkspace`` & ``causal_conv1d_bwd(...)``: coalesced ``D``-vectorized Split-T
    fused ``dx``/``dw``/``dbias`` backward (Stage 1) + deterministic PDL-chained partial
    reduction (Stage 2) reading ``x`` and ``dy`` once and computing ``dsilu`` once per token
    with zero ``div.u32`` in inner loops and zero atomics. Also supports legacy
    ``Conv1dBwdWorkspace`` instances constructed without partial buffers via zero-scratch
    coalesced shift-register kernels.
  - ``causal_conv1d_step(...)``: O(1) single-token recurrent decode operating in-place on
    coalesced ``conv_state: [B, K - 1, D]`` with optional ``reset_flag: int32[B]`` for
    mid-stream document boundaries, 0 dynamic allocations when ``out`` is provided, and full
    ``CUDAGraph`` capture compatibility.
  - ``causal_conv1d_l2norm_step(...)``, ``l2_normalize_strided(...)``, ``copy_col_slice(...)``,
    and ``causal_conv1d_extract_state(...)``: fused decode & strided helper primitives.
  - ``causal_conv1d_reference_f64``, ``causal_conv1d_bwd_reference_f64``, and
    ``causal_conv1d_step_reference_f64``: independent pure-NumPy ``float64`` reference oracles.
"""
from __future__ import annotations

import ctypes
import math
import sys
import threading
from typing import Any

from .. import _capture, _native
from .._aot import AotArtifact, load_aot_cobject
from .._errors import CaptureError
from .._hosted_launch import (
    _is_torch_tensor,
    _record_torch_tensors_stream,
    _stream_handle_or_none,
)
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_target,
    supports_pdl,
)
from ._conv1d_aot import (
    _BLOCK_D as _BLOCK_D,
    _FP32_BF16_F16 as _FP32_BF16_F16,
    _L2_WARP_DIMS as _L2_WARP_DIMS,
    _MAX_CHANNELS_2D as _MAX_CHANNELS_2D,
    _MAX_GRID_Y as _MAX_GRID_Y,
    _MAX_GRID_Z as _MAX_GRID_Z,
    _MIN_WARP_TILE_T as _MIN_WARP_TILE_T,
    _VALID_KERNEL_SIZES as _VALID_KERNEL_SIZES,
    _WARPS_T as _WARPS_T,
    _bwd_dw_aot_spec,
    _bwd_dx_aot_spec,
    _bwd_fused_aot_spec,
    _bwd_reduce_aot_spec,
    _compile_conv1d_aot,
    _copy_col_slice_aot_spec,
    _elem_bytes as _elem_bytes,
    _elem_shift as _elem_shift,
    _extract_state_aot_spec,
    _fwd_aot_spec,
    _l2_normalize_strided_aot_spec,
    _l2norm_step_aot_spec,
    _pdl_tag as _pdl_tag,
    _step_aot_spec,
    _validate_conv_dtype as _validate_conv_dtype,
    _validate_kernel_size as _validate_kernel_size,
)
from ._conv1d_ref import (
    _compute_preact_f64 as _compute_preact_f64,
    _validate_doc_id_np as _validate_doc_id_np,
    causal_conv1d_bwd_reference_f64 as causal_conv1d_bwd_reference_f64,
    causal_conv1d_reference_f64 as causal_conv1d_reference_f64,
    causal_conv1d_step_reference_f64 as causal_conv1d_step_reference_f64,
)
from ._fwd import (
    _MAX_GRID_X,
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _is_exact_same_buffer,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
    _require_int_dim,
    _resolve_consistent_stream,
    _tensor_byte_range,
    _validate_grid_x,
)

__all__ = [
    "Conv1dBwdWorkspace",
    "causal_conv1d",
    "causal_conv1d_bwd",
    "causal_conv1d_bwd_reference_f64",
    "causal_conv1d_extract_state",
    "causal_conv1d_l2norm_step",
    "causal_conv1d_reference_f64",
    "causal_conv1d_step",
    "causal_conv1d_step_reference_f64",
    "copy_col_slice",
    "l2_normalize_strided",
]

_PREFER_VEC2_FWD = True
_PREFER_VEC2_BWD = True
_WARMED_VEC2_FWD: set[tuple[Any, ...]] = set()
_WARMED_VEC2_FUSED: set[tuple[Any, ...]] = set()
_WARMED_VEC2_DX: set[tuple[Any, ...]] = set()

_PARAM_CTYPE: dict[str, type] = {
    "int64_t": ctypes.c_int64,
    "uint64_t": ctypes.c_uint64,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "cudaStream_t": ctypes.c_void_p,
}

_FWD_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
    "int32_t",
)

_FWD_DOC_STATE_EXPECTED_PARAM_TYPES: tuple[str, ...] = _FWD_EXPECTED_PARAM_TYPES + (
    "uint64_t",
    "uint32_t",
    "uint32_t",
)

_BWD_FUSED_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
    "int32_t",
)

_BWD_REDUCE_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
)

_BWD_DX_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
    "int32_t",
)

_BWD_DW_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
)

_STEP_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "int32_t",
    "int32_t",
)

_STEP_SLOTS_EXPECTED_PARAM_TYPES: tuple[str, ...] = _STEP_EXPECTED_PARAM_TYPES + (
    "uint64_t",
    "uint32_t",
)

_EXTRACT_STATE_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
)

_EXTRACT_STATE_DOC_EXPECTED_PARAM_TYPES: tuple[str, ...] = _EXTRACT_STATE_EXPECTED_PARAM_TYPES + (
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
)

_L2NORM_STEP_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "float",
    "int32_t",
    "int32_t",
)

_L2NORM_STEP_SLOTS_EXPECTED_PARAM_TYPES: tuple[str, ...] = _L2NORM_STEP_EXPECTED_PARAM_TYPES + (
    "uint64_t",
    "uint32_t",
)

_L2_NORMALIZE_STRIDED_WARP_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "float",
    "int32_t",
)

_L2_NORMALIZE_STRIDED_CTA_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "float",
    "int32_t",
    "int32_t",
)

_COPY_COL_SLICE_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
)

_RUNNER_CACHE_LOCK = threading.Lock()
_RUNNER_CACHE: dict[tuple[Any, ...], "_Conv1dAotLauncher"] = {}


def _check_ptr_align(name: str, t: Any, align: int, fn_name: str) -> None:
    if t is None:
        return
    numel_fn = getattr(t, "numel", None)
    if callable(numel_fn):
        n_el = int(numel_fn())
    else:
        n_el = math.prod(int(d) for d in getattr(t, "shape", ()))
    if n_el > 0 and (int(t.data_ptr()) % align) != 0:
        raise ValueError(f"{fn_name}: {name} pointer must be {align}-byte aligned")


def _parse_param_kinds(params: list[str]) -> tuple[tuple[str, type], ...]:
    out: list[tuple[str, type]] = []
    for raw in params:
        tokens = raw.strip().split()
        if not tokens:
            continue
        c_ty = " ".join(tokens[:-1]) if len(tokens) > 1 else tokens[0]
        ct = _PARAM_CTYPE.get(c_ty)
        if ct is None:
            raise RuntimeError(f"Unsupported Layer-2 CuTe AOT C parameter type: {raw!r}")
        out.append((c_ty, ct))
    return tuple(out)


def _stream_handle(eff_stream: Any) -> int:
    if eff_stream is None:
        return int(_native.current_stream_handle())
    h = _stream_handle_or_none(eff_stream)
    return 0 if h is None else int(h)


def _ptr_u64(t: Any) -> int:
    if t is None:
        return 0
    return int(t.data_ptr())


def _is_same_state_buffer(a: Any, b: Any) -> bool:
    return _tensor_byte_range(a) == _tensor_byte_range(b) and dtype_name(a) == dtype_name(b)


class _Conv1dAotLauncher:
    """Zero-allocation thread-local C-ABI launcher for a Layer-2 CuTe-AOT compiled kernel."""

    __slots__ = (
        "artifact",
        "name",
        "target",
        "_cobj",
        "_entry",
        "_param_specs",
        "_n_user_args",
        "_n_total_args",
        "_tls",
        "_pdl_safe",
        "_pdl_reason",
    )

    def __init__(
        self,
        artifact: AotArtifact,
        cobj: Any,
        *,
        expected_param_types: tuple[str, ...] | None = None,
    ) -> None:
        self.artifact = artifact
        self.name = artifact.name
        self.target = artifact.target
        self._cobj = cobj
        self._entry = cobj.entry
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj, artifact)
        specs = _parse_param_kinds(list(cobj.params))
        if not specs or specs[-1][0] != "cudaStream_t":
            raise RuntimeError(f"Expected trailing cudaStream_t param in {artifact.name}, got {cobj.params!r}")
        if expected_param_types is not None:
            got_types = tuple(c_ty for c_ty, _ in specs[:-1])
            if got_types != expected_param_types:
                raise RuntimeError(
                    f"CuTe AOT C-ABI mismatch for {artifact.name}: expected param types "
                    f"{expected_param_types!r}, got {got_types!r}"
                )
        self._param_specs = specs
        self._n_user_args = len(specs) - 1
        self._n_total_args = len(specs) + 1  # [&arg0, ..., &stream, &ret]
        self._tls = threading.local()

    def _get_tls_slot(self):
        slot = getattr(self._tls, "slot", None)
        if slot is not None:
            return slot
        holders = tuple(ct() for _, ct in self._param_specs)
        ret = ctypes.c_int32(0)
        n_total = self._n_total_args
        arr = (ctypes.c_void_p * n_total)()
        for i, h in enumerate(holders):
            arr[i] = ctypes.addressof(h)
        arr[n_total - 1] = ctypes.addressof(ret)
        addr = ctypes.addressof(arr)
        slot = (holders, ret, arr, addr)
        self._tls.slot = slot
        return slot

    def launch(
        self,
        stream_handle: int,
        *args: Any,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        """Invoke the compiled AOT wrapper on ``stream_handle`` with zero heap allocations."""
        if len(args) != self._n_user_args:
            raise TypeError(
                f"{self.name}: expected {self._n_user_args} arguments before stream, got {len(args)}"
            )
        if _capture.depth > 0:
            _capture.keep(self._cobj)
            for t in keep_tensors:
                if t is not None:
                    _capture.keep(t)
        holders, ret, _arr, addr = self._get_tls_slot()
        for i, val in enumerate(args):
            holders[i].value = val
        st_h = int(stream_handle) if stream_handle else 0
        holders[self._n_user_args].value = st_h
        ret.value = 0
        self._entry(addr, self._n_total_args)
        rc = int(ret.value)
        if rc:
            raise RuntimeError(f"CuTe AOT kernel {self.name} launch failed with cudaError {rc}")
        if _capture.depth > 0:
            _capture.record_kernel_launch(
                self.name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )
        if sys.modules.get("torch") is not None:
            torch_tensors: list[Any] | None = None
            seen_ids: set[int] | None = None
            for cand in keep_tensors:
                if cand is not None and _is_torch_tensor(cand) and getattr(cand, "is_cuda", True) is not False:
                    cid = id(cand)
                    if torch_tensors is None:
                        torch_tensors = [cand]
                        seen_ids = {cid}
                    elif cid not in seen_ids:  # type: ignore[operator]
                        seen_ids.add(cid)  # type: ignore[union-attr]
                        torch_tensors.append(cand)
            if torch_tensors is not None:
                _record_torch_tensors_stream(
                    tuple(torch_tensors),
                    st_h,
                    getattr(torch_tensors[0], "device", None),
                )


def _device_ordinal() -> int:
    if hasattr(_native, "primary_device_ordinal"):
        return int(_native.primary_device_ordinal())
    return 0


def _get_runner(
    cache_key: tuple[Any, ...],
    tgt: str,
    qualname: str,
    factory_kwargs: dict[str, Any],
    export_name: str,
    *,
    expected_param_types: tuple[str, ...] | None = None,
) -> _Conv1dAotLauncher:
    full_key = (_device_ordinal(), *cache_key)
    runner = _RUNNER_CACHE.get(full_key)
    if runner is not None:
        if expected_param_types is not None:
            got_types = tuple(c_ty for c_ty, _ in runner._param_specs[:-1])
            if got_types != expected_param_types:
                raise RuntimeError(
                    f"CuTe AOT C-ABI mismatch for {runner.name}: expected param types "
                    f"{expected_param_types!r}, got {got_types!r}"
                )
        return runner
    if _capture.depth > 0:
        raise CaptureError(
            f"CuTe AOT kernel {export_name!r} ({tgt}) is not cached during CUDA Graph capture; "
            "warm up outside sleek.cuda.graph(...) first"
        )
    with _RUNNER_CACHE_LOCK:
        runner = _RUNNER_CACHE.get(full_key)
        if runner is not None:
            if expected_param_types is not None:
                got_types = tuple(c_ty for c_ty, _ in runner._param_specs[:-1])
                if got_types != expected_param_types:
                    raise RuntimeError(
                        f"CuTe AOT C-ABI mismatch for {runner.name}: expected param types "
                        f"{expected_param_types!r}, got {got_types!r}"
                    )
            return runner
        art = _compile_conv1d_aot(
            qualname,
            factory_kwargs=factory_kwargs,
            target=tgt,
            name=export_name,
        )
        cobj = load_aot_cobject(art)
        runner = _Conv1dAotLauncher(art, cobj, expected_param_types=expected_param_types)
        _RUNNER_CACHE[full_key] = runner
        return runner


def _validate_conv_dims(
    batch_size: int,
    seq_len: int,
    channels: int,
    kernel_size: int,
    fn_name: str,
) -> tuple[int, int, int, int]:
    B = _require_int_dim(batch_size, "batch_size", fn_name)
    T = _require_int_dim(seq_len, "seq_len", fn_name)
    D = _require_int_dim(channels, "channels", fn_name)
    K = _validate_kernel_size(kernel_size, fn_name)
    if B <= 0:
        raise ValueError(f"{fn_name}: batch_size must be >= 1, got {B}")
    if T <= 0:
        raise ValueError(f"{fn_name}: seq_len must be >= 1, got {T}")
    if D <= 0:
        raise ValueError(f"{fn_name}: channels must be >= 1, got {D}")
    if B * T > _MAX_GRID_X:
        raise ValueError(f"{fn_name}: B * T ({B * T}) exceeds CUDA launch limit {_MAX_GRID_X}")
    if D > _MAX_CHANNELS_2D:
        raise ValueError(f"{fn_name}: channels ({D}) exceeds 2-D grid limit {_MAX_CHANNELS_2D}")
    return B, T, D, K


def _choose_fwd_split_t(B: int, T: int, D: int, block_d: int = _BLOCK_D) -> tuple[int, int]:
    """Choose ``(split_t_cta, tile_t_warp)`` for 4-warp-per-CTA tiled coalesced forward/bwd_dx."""
    grid_d = (D + block_d - 1) // block_d
    # 4 warps/CTA: 2048 CTAs = 8192 warps -> saturates 70-SM RTX 5070 Ti (2.4 waves) & 148-SM B200 (0.9 wave)
    target_ctas = 2048
    need_split = max(1, (target_ctas + grid_d * B - 1) // max(1, grid_d * B))
    max_by_t = max(1, T // (_WARPS_T * _MIN_WARP_TILE_T))
    split_t = min(need_split, max_by_t, _MAX_GRID_Y)
    split_t = max(1, int(split_t))
    total_warp_tiles = _WARPS_T * split_t
    tile_t_warp = (T + total_warp_tiles - 1) // total_warp_tiles
    return split_t, tile_t_warp


def _choose_bwd_split_t(B: int, T: int, D: int, block_d: int = _BLOCK_D) -> int:
    """Choose ``split_t`` (CTAs along ``T``, each with 4 ``T``-warps) for fused Split-T backward."""
    grid_d = (D + block_d - 1) // block_d
    target_ctas = 2048
    need_split = max(1, (target_ctas + grid_d * B - 1) // max(1, grid_d * B))
    max_by_t = max(1, T // (_WARPS_T * _MIN_WARP_TILE_T))
    max_by_part = max(1, 256 // max(1, B))
    split_t = min(need_split, max_by_t, max_by_part, _MAX_GRID_Y)
    return max(1, int(split_t))


def _can_use_vec2(D: int, x_dt: str, ptrs: list[int], extra_f32_ptrs: list[int] | tuple[int, ...] = ()) -> bool:
    if (D & 1) != 0:
        return False
    req_align = 8 if x_dt == "float32" else 4
    for p in ptrs:
        if (p % req_align) != 0:
            return False
    for p in extra_f32_ptrs:
        if (p % 8) != 0:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Cached Layer-2 CuTe-AOT Launcher Helpers (0 B spills + lint enforced)
# ---------------------------------------------------------------------------


def _get_fwd_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_doc_id: bool,
    vec2: bool = False,
    has_state_in: bool = False,
    state_in_dtype: str | None = None,
) -> _Conv1dAotLauncher:
    eff_b_dt = b_dt if has_bias else w_dt
    use_state_in = bool(has_state_in)
    tgt, qual, kw, ename = _fwd_aot_spec(
        target,
        kernel_size=kernel_size,
        dtype=x_dt,
        weight_dtype=w_dt,
        has_bias=has_bias,
        bias_dtype=eff_b_dt,
        silu=silu,
        has_doc_id=has_doc_id,
        has_state_in=use_state_in,
        state_in_dtype=state_in_dtype,
        vec2=vec2,
        allow_f16=True,
    )
    eff_st_in_dt = str(kw["state_in_dtype"])
    ckey = (
        "fwd_cute",
        tgt,
        kernel_size,
        x_dt,
        w_dt,
        bool(has_bias),
        eff_b_dt,
        bool(silu),
        bool(has_doc_id),
        use_state_in,
        eff_st_in_dt,
        bool(vec2),
    )
    runner = _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=(
            _FWD_DOC_STATE_EXPECTED_PARAM_TYPES
            if (has_doc_id and use_state_in)
            else _FWD_EXPECTED_PARAM_TYPES
        ),
    )
    if vec2:
        _WARMED_VEC2_FWD.add(
            (
                _device_ordinal(),
                tgt,
                kernel_size,
                x_dt,
                w_dt,
                bool(has_bias),
                eff_b_dt,
                bool(silu),
                bool(has_doc_id),
                use_state_in,
                eff_st_in_dt,
            )
        )
    return runner


def _get_bwd_fused_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_doc_id: bool,
    vec2: bool = False,
) -> _Conv1dAotLauncher:
    eff_b_dt = b_dt if has_bias else w_dt
    tgt, qual, kw, ename = _bwd_fused_aot_spec(
        target,
        kernel_size=kernel_size,
        dtype=x_dt,
        weight_dtype=w_dt,
        has_bias=has_bias,
        bias_dtype=eff_b_dt,
        silu=silu,
        has_doc_id=has_doc_id,
        vec2=vec2,
    )
    ckey = ("bwd_fused_cute", tgt, kernel_size, x_dt, w_dt, bool(has_bias), eff_b_dt, bool(silu), bool(has_doc_id), bool(vec2))
    runner = _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=_BWD_FUSED_EXPECTED_PARAM_TYPES,
    )
    if vec2:
        _WARMED_VEC2_FUSED.add(
            (tgt, kernel_size, x_dt, w_dt, bool(has_bias), eff_b_dt, bool(silu), bool(has_doc_id))
        )
    return runner


def _get_bwd_reduce_kernel(
    target: str,
    kernel_size: int,
    has_bias: bool,
    dw_dt: str,
    db_dt: str,
) -> _Conv1dAotLauncher:
    eff_db_dt = db_dt if has_bias else "float32"
    tgt, qual, kw, ename = _bwd_reduce_aot_spec(
        target,
        kernel_size=kernel_size,
        has_bias=has_bias,
        dw_dtype=dw_dt,
        dbias_dtype=eff_db_dt,
    )
    ckey = ("bwd_reduce_cute", tgt, kernel_size, bool(has_bias), dw_dt, eff_db_dt)
    return _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=_BWD_REDUCE_EXPECTED_PARAM_TYPES,
    )


def _get_bwd_dx_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_doc_id: bool,
    vec2: bool = False,
) -> _Conv1dAotLauncher:
    eff_has_bias = bool(has_bias) and bool(silu)
    eff_b_dt = b_dt if eff_has_bias else w_dt
    tgt, qual, kw, ename = _bwd_dx_aot_spec(
        target,
        kernel_size=kernel_size,
        dtype=x_dt,
        weight_dtype=w_dt,
        has_bias=eff_has_bias,
        bias_dtype=eff_b_dt,
        silu=silu,
        has_doc_id=has_doc_id,
        vec2=vec2,
        allow_f16=True,
    )
    ckey = ("bwd_dx_cute", tgt, kernel_size, x_dt, w_dt, eff_has_bias, eff_b_dt, bool(silu), bool(has_doc_id), bool(vec2))
    runner = _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=_BWD_DX_EXPECTED_PARAM_TYPES,
    )
    if vec2:
        _WARMED_VEC2_DX.add((tgt, kernel_size, x_dt, w_dt, eff_has_bias, eff_b_dt, bool(silu), bool(has_doc_id)))
    return runner


def _get_bwd_dw_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_doc_id: bool,
    dw_dt: str,
    db_dt: str,
) -> _Conv1dAotLauncher:
    eff_w_dt = w_dt if silu else x_dt
    eff_b_dt = b_dt if (has_bias and silu) else eff_w_dt
    eff_db_dt = db_dt if has_bias else "float32"
    tgt, qual, kw, ename = _bwd_dw_aot_spec(
        target,
        kernel_size=kernel_size,
        dtype=x_dt,
        weight_dtype=eff_w_dt,
        has_bias=has_bias,
        bias_dtype=eff_b_dt,
        silu=silu,
        has_doc_id=has_doc_id,
        dw_dtype=dw_dt,
        dbias_dtype=eff_db_dt,
    )
    ckey = ("bwd_dw_cute", tgt, kernel_size, x_dt, eff_w_dt, bool(has_bias), eff_b_dt, bool(silu), bool(has_doc_id), dw_dt, eff_db_dt)
    return _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=_BWD_DW_EXPECTED_PARAM_TYPES,
    )


def _get_step_kernel(
    target: str,
    kernel_size: int,
    x_dt: str,
    st_dt: str,
    w_dt: str,
    has_bias: bool,
    b_dt: str,
    silu: bool,
    has_reset: bool,
    commit_state: bool = True,
    pdl: bool = True,
    has_slot_ids: bool = False,
) -> _Conv1dAotLauncher:
    eff_b_dt = b_dt if has_bias else w_dt
    slots_f = bool(has_slot_ids)
    tgt, qual, kw, ename = _step_aot_spec(
        target,
        kernel_size=kernel_size,
        dtype=x_dt,
        state_dtype=st_dt,
        weight_dtype=w_dt,
        has_bias=has_bias,
        bias_dtype=eff_b_dt,
        silu=silu,
        has_reset=has_reset,
        commit_state=commit_state,
        has_slot_ids=slots_f,
        pdl=pdl,
    )
    base_key: tuple[Any, ...] = ("step_cute", tgt, kernel_size, x_dt, st_dt, w_dt, bool(has_bias), eff_b_dt, bool(silu), bool(has_reset), bool(commit_state), bool(kw["pdl"]))
    ckey = (*base_key, True) if slots_f else base_key
    exp_types = _STEP_SLOTS_EXPECTED_PARAM_TYPES if slots_f else _STEP_EXPECTED_PARAM_TYPES
    return _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=exp_types,
    )


def _get_extract_state_kernel(
    target: str,
    x_dt: str,
    st_dt: str,
    pdl: bool,
    has_state_in: bool = False,
    state_in_dtype: str | None = None,
    has_doc_id: bool = False,
) -> _Conv1dAotLauncher:
    use_doc = bool(has_doc_id)
    use_state_in = bool(has_state_in)
    tgt, qual, kw, ename = _extract_state_aot_spec(
        target,
        dtype=x_dt,
        state_dtype=st_dt,
        has_doc_id=use_doc,
        has_state_in=use_state_in,
        state_in_dtype=state_in_dtype,
        pdl=pdl,
    )
    eff_st_in_dt = str(kw["state_in_dtype"])
    base_key: tuple[Any, ...] = ("extract_state_cute", tgt, x_dt, st_dt, use_state_in, eff_st_in_dt, bool(kw["pdl"]))
    ckey = (*base_key, True) if use_doc else base_key
    return _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=(
            _EXTRACT_STATE_DOC_EXPECTED_PARAM_TYPES if use_doc else _EXTRACT_STATE_EXPECTED_PARAM_TYPES
        ),
    )


def _get_conv1d_l2norm_step_kernel(
    target: str,
    kernel_size: int,
    dk: int,
    silu: bool,
    pdl: bool,
    has_slot_ids: bool = False,
) -> _Conv1dAotLauncher:
    slots_f = bool(has_slot_ids)
    tgt, qual, kw, ename = _l2norm_step_aot_spec(
        target, kernel_size=kernel_size, dk=dk, silu=silu, has_slot_ids=slots_f, pdl=pdl
    )
    base_key: tuple[Any, ...] = ("conv1d_l2norm_step_cute", tgt, kernel_size, dk, bool(silu), bool(kw["pdl"]))
    ckey = (*base_key, True) if slots_f else base_key
    exp_types = _L2NORM_STEP_SLOTS_EXPECTED_PARAM_TYPES if slots_f else _L2NORM_STEP_EXPECTED_PARAM_TYPES
    return _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=exp_types,
    )


def _get_l2_normalize_strided_kernel(
    target: str,
    in_dt: str,
    out_dt: str,
    head_dim: int | None,
    pdl: bool,
) -> _Conv1dAotLauncher:
    tgt, qual, kw, ename = _l2_normalize_strided_aot_spec(
        target, dtype=in_dt, out_dtype=out_dt, head_dim=head_dim, pdl=pdl
    )
    ckey = ("l2_normalize_strided_cute", tgt, in_dt, out_dt, head_dim, bool(kw["pdl"]))
    expected_param_types = (
        _L2_NORMALIZE_STRIDED_WARP_EXPECTED_PARAM_TYPES
        if head_dim is not None
        else _L2_NORMALIZE_STRIDED_CTA_EXPECTED_PARAM_TYPES
    )
    return _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=expected_param_types,
    )


def _get_copy_col_slice_kernel(
    target: str,
    dt: str,
    pdl: bool,
) -> _Conv1dAotLauncher:
    tgt, qual, kw, ename = _copy_col_slice_aot_spec(target, dtype=dt, pdl=pdl)
    ckey = ("copy_col_slice_cute", tgt, dt, bool(kw["pdl"]))
    return _get_runner(
        ckey,
        tgt,
        qual,
        kw,
        ename,
        expected_param_types=_COPY_COL_SLICE_EXPECTED_PARAM_TYPES,
    )


# ---------------------------------------------------------------------------
# 3. Pre-allocated CUDAGraph-Safe Conv1dBwdWorkspace
# ---------------------------------------------------------------------------


class Conv1dBwdWorkspace:
    """Pre-allocated gradient & partial-reduction workspace for 0-alloc ``causal_conv1d_bwd``.

    Holds gradient output buffers (``dx``, ``dw``, and optional ``dbias``) plus optional
    Split-T FP32 partial-reduction buffers (``dw_part: float32[B * split_t, K, D]`` and
    optional ``db_part: float32[B * split_t, D]``) allocated automatically by
    ``Conv1dBwdWorkspace.allocate(...)``. When ``dw_part`` is supplied, ``causal_conv1d_bwd``
    runs the fused Split-T ``dx+dw+dbias`` + Stage-2 reduce pipeline; legacy workspaces
    constructed without ``dw_part`` seamlessly execute the zero-scratch coalesced fallback
    with 0 dynamic allocations during ``CUDAGraph`` capture and replay.
    """

    dw_part: Any = None
    db_part: Any = None
    split_t: int = 0

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        channels: int,
        kernel_size: int,
        x_dtype: str = "bfloat16",
        has_bias: bool = False,
        dw_dtype: str = "float32",
        dbias_dtype: str = "float32",
        dx: Any,
        dw: Any,
        dbias: Any = None,
        dw_part: Any = None,
        db_part: Any = None,
        split_t: int | None = None,
    ) -> None:
        fn = "Conv1dBwdWorkspace"
        B, T, D, K = _validate_conv_dims(batch_size, seq_len, channels, kernel_size, fn)
        x_norm = _validate_conv_dtype(x_dtype, "x_dtype", fn)
        dw_norm = _validate_conv_dtype(dw_dtype, "dw_dtype", fn)
        db_norm = _validate_conv_dtype(dbias_dtype, "dbias_dtype", fn)

        self.batch_size = B
        self.seq_len = T
        self.channels = D
        self.kernel_size = K
        self.x_dtype = x_norm
        self.has_bias = bool(has_bias)
        self.dw_dtype = dw_norm
        self.dbias_dtype = db_norm
        self.dx = dx
        self.dw = dw
        self.dbias = dbias
        self.dw_part = dw_part
        self.db_part = db_part
        self.split_t = int(split_t) if split_t is not None else 0

        self.validate(
            B,
            T,
            D,
            K,
            x_dtype=x_norm,
            has_bias=self.has_bias,
            dw_dtype=dw_norm,
            dbias_dtype=db_norm,
        )

    @classmethod
    def choose_split_t(cls, batch_size: int, seq_len: int, channels: int) -> int:
        """Return the recommended Split-T factor for ``(B, T, D)``."""
        B = _require_int_dim(batch_size, "batch_size", "Conv1dBwdWorkspace.choose_split_t")
        T = _require_int_dim(seq_len, "seq_len", "Conv1dBwdWorkspace.choose_split_t")
        D = _require_int_dim(channels, "channels", "Conv1dBwdWorkspace.choose_split_t")
        return _choose_bwd_split_t(B, T, D)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        channels: int,
        kernel_size: int,
        *,
        x_dtype: str = "bfloat16",
        has_bias: bool = False,
        dw_dtype: str = "float32",
        dbias_dtype: str = "float32",
        ref: Any = None,
    ) -> "Conv1dBwdWorkspace":
        """Allocate a fresh ``Conv1dBwdWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor``)."""
        fn = "Conv1dBwdWorkspace.allocate"
        if _capture.depth:
            raise CaptureError(
                f"{fn}: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate Conv1dBwdWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, D, K = _validate_conv_dims(batch_size, seq_len, channels, kernel_size, fn)
        x_norm = _validate_conv_dtype(x_dtype, "x_dtype", fn)
        dw_norm = _validate_conv_dtype(dw_dtype, "dw_dtype", fn)
        db_norm = _validate_conv_dtype(dbias_dtype, "dbias_dtype", fn)
        split_t = _choose_bwd_split_t(B, T, D)

        if ref is None:
            from .._dtype import by_name as _dt_by_name
            from .._tensor import empty as _empty

            def _alloc(shape: tuple[int, ...], dt: str) -> Any:
                return _empty(shape, dtype=_dt_by_name(dt), device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError(f"{fn}: ref tensor must live on CUDA")
            ref_dev = _check_same_cuda_device([("ref", ref)], fn)
            _check_primary_cuda_device(ref_dev, fn)

            def _alloc(shape: tuple[int, ...], dt: str) -> Any:
                return alloc_like(ref, shape, dtype=dt)

        return cls(
            batch_size=B,
            seq_len=T,
            channels=D,
            kernel_size=K,
            x_dtype=x_norm,
            has_bias=bool(has_bias),
            dw_dtype=dw_norm,
            dbias_dtype=db_norm,
            dx=_alloc((B, T, D), x_norm),
            dw=_alloc((D, K), dw_norm),
            dbias=_alloc((D,), db_norm) if has_bias else None,
            dw_part=_alloc((B * split_t, K, D), "float32"),
            db_part=_alloc((B * split_t, D), "float32") if has_bias else None,
            split_t=split_t,
        )

    def _named_buffers(self) -> list[tuple[str, Any]]:
        fields = (
            ("dx", self.dx),
            ("dw", self.dw),
            ("dbias", self.dbias),
            ("dw_part", self.dw_part),
            ("db_part", self.db_part),
        )
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def _active_written_buffers(self, *, has_bias: bool) -> list[tuple[str, Any]]:
        fields: list[tuple[str, Any]] = [("dx", self.dx), ("dw", self.dw)]
        if self.dw_part is not None:
            fields.append(("dw_part", self.dw_part))
        if has_bias:
            fields.append(("dbias", self.dbias))
            if self.db_part is not None:
                fields.append(("db_part", self.db_part))
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def _can_use_fused(self, B: int, has_bias: bool) -> int:
        """Return positive ``split_t`` if workspace has valid partial buffers for fused Split-T, else 0."""
        if self.dw_part is None:
            return 0
        if has_bias and self.db_part is None:
            return 0
        if B > _MAX_GRID_Z:
            return 0
        p_total = int(self.dw_part.shape[0])
        if p_total <= 0 or (p_total % B) != 0:
            return 0
        split_t = p_total // B
        if split_t <= 0 or split_t > _MAX_GRID_Y:
            return 0
        return split_t

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        channels: int,
        kernel_size: int,
        *,
        x_dtype: str,
        has_bias: bool,
        dw_dtype: str | None = None,
        dbias_dtype: str | None = None,
    ) -> None:
        fn = "Conv1dBwdWorkspace.validate"
        B, T, D, K = _validate_conv_dims(batch_size, seq_len, channels, kernel_size, fn)
        x_norm = _validate_conv_dtype(x_dtype, "x_dtype", fn)
        want_dw_dts = (
            (_validate_conv_dtype(dw_dtype, "dw_dtype", fn),)
            if dw_dtype is not None
            else _FP32_BF16_F16
        )
        want_db_dts = (
            (_validate_conv_dtype(dbias_dtype, "dbias_dtype", fn),)
            if dbias_dtype is not None
            else _FP32_BF16_F16
        )

        if self.dx is None or self.dw is None:
            raise ValueError(f"{fn}: bwd_workspace.dx and bwd_workspace.dw must be non-None")
        if has_bias and self.dbias is None:
            raise ValueError(f"{fn}: bwd_workspace.dbias is required when bias is provided")

        specs: list[tuple[str, Any, tuple[int, ...], tuple[str, ...]]] = [
            ("dx", self.dx, (B, T, D), (x_norm,)),
            ("dw", self.dw, (D, K), want_dw_dts),
        ]
        if has_bias:
            specs.append(("dbias", self.dbias, (D,), want_db_dts))

        if self.dw_part is not None or self.db_part is not None:
            if self.dw_part is None:
                raise ValueError(f"{fn}: bwd_workspace.dw_part is required when db_part is provided")
            if len(self.dw_part.shape) != 3:
                raise ValueError(
                    f"{fn}: bwd_workspace.dw_part must be 3-D [B * split_t, K, D], got {tuple(self.dw_part.shape)}"
                )
            p_total = int(self.dw_part.shape[0])
            if p_total <= 0 or (p_total % B) != 0:
                raise ValueError(
                    f"{fn}: bwd_workspace.dw_part.shape[0] ({p_total}) must be a positive multiple of B ({B})"
                )
            inferred_split = p_total // B
            if inferred_split > _MAX_GRID_Y:
                raise ValueError(
                    f"{fn}: bwd_workspace split_t ({inferred_split}) exceeds gridDim.y limit {_MAX_GRID_Y}"
                )
            if self.split_t and self.split_t != inferred_split:
                raise ValueError(
                    f"{fn}: bwd_workspace.split_t ({self.split_t}) != dw_part split_t ({inferred_split})"
                )
            self.split_t = inferred_split
            specs.append(("dw_part", self.dw_part, (p_total, K, D), ("float32",)))
            if has_bias and self.db_part is not None:
                specs.append(("db_part", self.db_part, (p_total, D), ("float32",)))
            elif self.db_part is not None:
                specs.append(("db_part", self.db_part, (p_total, D), ("float32",)))

        checked: list[tuple[str, Any]] = []
        for name, buf, shape, want_dts in specs:
            buf_dt = _check_cuda_tensor(f"bwd_workspace.{name}", buf, want_dts, fn)
            _check_ptr_align(f"bwd_workspace.{name}", buf, _elem_bytes(buf_dt), fn)
            _check_writable(f"bwd_workspace.{name}", buf, fn)
            if tuple(int(v) for v in buf.shape) != shape:
                raise ValueError(
                    f"{fn}: bwd_workspace.{name} shape {tuple(buf.shape)} != expected {shape}"
                )
            checked.append((f"bwd_workspace.{name}", buf))

        ws_dev = _check_same_cuda_device(checked, fn)
        _check_primary_cuda_device(ws_dev, fn)
        for i in range(len(checked)):
            n1, b1 = checked[i]
            for j in range(i + 1, len(checked)):
                n2, b2 = checked[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(f"{fn}: {n1} and {n2} must not alias or overlap in memory")

    @property
    def nbytes(self) -> int:
        total = 0
        for _, buf in self._named_buffers():
            total += int(buf.numel()) * int(buf.element_size())
        return total

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"Conv1dBwdWorkspace(B={self.batch_size}, T={self.seq_len}, D={self.channels}, "
            f"K={self.kernel_size}, x_dtype={self.x_dtype}, dw_dtype={self.dw_dtype}, "
            f"has_bias={self.has_bias}, split_t={self.split_t}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Points (Forward, Backward & O(1) Recurrent Step)
# ---------------------------------------------------------------------------


def _choose_extract_doc_split_t(T: int) -> tuple[int, int]:
    """Choose ``(split_t, tile_t)`` for varlen ``doc_id`` tail-state extraction."""
    if T <= 0:
        return 1, 1
    split_t = min(max(1, (T + 63) // 64), _MAX_GRID_Y)
    tile_t = (T + split_t - 1) // split_t
    return int(split_t), int(tile_t)


def causal_conv1d(
    x: Any,
    weight: Any,
    bias: Any = None,
    *,
    silu: bool = True,
    doc_id: Any = None,
    doc_slot_ids: Any = None,
    conv_state_in: Any = None,
    conv_state_out: Any = None,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Run channel-last ``[B, T, D]`` CuTe-DSL AOT causal depthwise 1-D convolution forward.

    Arguments:
      - ``x``: ``[B, T, D]`` (``float32``, ``bfloat16``, or ``float16``) contiguous CUDA input.
      - ``weight``: ``[D, K]`` (``float32``, ``bfloat16``, or ``float16``) causal filter with ``K in {2, 3, 4}``.
      - ``bias``: optional ``[D]`` (``float32``, ``bfloat16``, or ``float16``) additive channel bias.
      - ``silu``: apply fused numerically stable SiLU activation ``u * sigmoid(u)`` (default ``True``).
      - ``doc_id``: optional ``int32[B, T]`` packed document IDs; positions with ``doc_id < 0``
        output ``0.0`` and taps crossing ``doc_id`` boundaries are treated as ``0.0`` (or pull
        from ``conv_state_in[slot]`` when ``conv_state_in`` is provided).
      - ``doc_slot_ids``: optional contiguous ``int32[num_docs]`` mapping ``doc_id -> slot`` in
        ``[num_slots, K - 1, D]`` when ``doc_id`` is passed alongside ``conv_state_in`` /
        ``conv_state_out`` (active slot IDs per call must be unique; negative/OOB slots skip
        state I/O).
      - ``conv_state_in``: optional ``[B, K - 1, D]`` (or ``[K - 1, D]`` when ``B == 1``), or
        ``[num_slots, K - 1, D]`` when ``doc_id`` is provided.
      - ``conv_state_out``: optional pre-allocated state buffer populated via sequential Stage-2
        ``causal_conv1d_extract_state`` (race-free even when ``conv_state_out is conv_state_in``
        and ``doc_len < K - 1``; active slot IDs must be unique per call).
      - ``out``: optional pre-allocated ``[B, T, D]`` output matching ``x.dtype`` (0 allocs ->
        ``CUDAGraph``-capturable).
    """
    fn = "causal_conv1d"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, T, D = (int(v) for v in x.shape)
    Dw, K = (int(v) for v in weight.shape)
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x channels ({D})")
    B, T, D, K = _validate_conv_dims(B, T, D, K, fn)
    if B > _MAX_GRID_Z:
        raise ValueError(f"{fn}: batch_size ({B}) exceeds CUDA gridDim.z limit {_MAX_GRID_Z}")

    x_dt = _check_cuda_tensor("x", x, _FP32_BF16_F16, fn)
    _check_ptr_align("x", x, _elem_bytes(x_dt), fn)
    w_dt = _check_cuda_tensor("weight", weight, _FP32_BF16_F16, fn)
    _check_ptr_align("weight", weight, _elem_bytes(w_dt), fn)

    read_inputs: list[tuple[str, Any]] = [("x", x), ("weight", weight)]

    has_bias = bias is not None
    b_dt = w_dt
    if has_bias:
        if len(bias.shape) != 1 or int(bias.shape[0]) != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        b_dt = _check_cuda_tensor("bias", bias, _FP32_BF16_F16, fn)
        _check_ptr_align("bias", bias, _elem_bytes(b_dt), fn)
        read_inputs.append(("bias", bias))

    has_doc_id = doc_id is not None
    if has_doc_id:
        if len(doc_id.shape) != 2 or tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        _check_ptr_align("doc_id", doc_id, 4, fn)
        read_inputs.append(("doc_id", doc_id))

    has_state_in = conv_state_in is not None
    has_state_out = conv_state_out is not None
    has_doc_slots = doc_slot_ids is not None
    num_docs = 0
    if has_doc_slots:
        if not has_doc_id:
            raise ValueError(f"{fn}: doc_slot_ids requires doc_id")
        if not has_state_in and not has_state_out:
            raise ValueError(f"{fn}: doc_slot_ids requires conv_state_in or conv_state_out")
        _check_cuda_tensor("doc_slot_ids", doc_slot_ids, ("int32",), fn)
        _check_ptr_align("doc_slot_ids", doc_slot_ids, 4, fn)
        ds_shape = tuple(int(v) for v in doc_slot_ids.shape)
        if len(ds_shape) != 1 or ds_shape[0] <= 0 or ds_shape[0] > 0xFFFFFFFF:
            raise ValueError(
                f"{fn}: doc_slot_ids must be 1-D (num_docs,) with 1 <= num_docs <= 2**32-1, got {ds_shape}"
            )
        num_docs = ds_shape[0]
        read_inputs.append(("doc_slot_ids", doc_slot_ids))

    valid_st_shapes = ((B, K - 1, D), (K - 1, D)) if B == 1 else ((B, K - 1, D),)
    expected_st_desc = f"{(B, K - 1, D)} or {(K - 1, D)}" if B == 1 else f"{(B, K - 1, D)}"

    num_slots_in = 0
    st_in_dt = x_dt
    if has_state_in:
        st_in_shape = tuple(int(v) for v in conv_state_in.shape)
        if has_doc_id:
            if (
                len(st_in_shape) != 3
                or st_in_shape[1:] != (K - 1, D)
                or st_in_shape[0] <= 0
                or st_in_shape[0] > 0xFFFFFFFF
            ):
                raise ValueError(
                    f"{fn}: with doc_id, conv_state_in shape {st_in_shape} must be "
                    f"(num_slots, {K - 1}, {D}) with 1 <= num_slots <= 2**32-1"
                )
            num_slots_in = st_in_shape[0]
        elif st_in_shape not in valid_st_shapes:
            raise ValueError(
                f"{fn}: conv_state_in shape {st_in_shape} != expected {expected_st_desc}"
            )
        st_in_dt = _check_cuda_tensor("conv_state_in", conv_state_in, _FP32_BF16_F16, fn)
        _check_ptr_align("conv_state_in", conv_state_in, _elem_bytes(st_in_dt), fn)
        read_inputs.append(("conv_state_in", conv_state_in))

    num_slots_out = 0
    st_out_dt = x_dt
    if has_state_out:
        st_shape = tuple(int(v) for v in conv_state_out.shape)
        if has_doc_id:
            if (
                len(st_shape) != 3
                or st_shape[1:] != (K - 1, D)
                or st_shape[0] <= 0
                or st_shape[0] > 0xFFFFFFFF
            ):
                raise ValueError(
                    f"{fn}: with doc_id, conv_state_out shape {st_shape} must be "
                    f"(num_slots, {K - 1}, {D}) with 1 <= num_slots <= 2**32-1"
                )
            num_slots_out = st_shape[0]
            if has_state_in and num_slots_out != num_slots_in:
                raise ValueError(
                    f"{fn}: conv_state_in num_slots ({num_slots_in}) != conv_state_out num_slots ({num_slots_out})"
                )
        elif st_shape not in valid_st_shapes:
            raise ValueError(
                f"{fn}: conv_state_out shape {st_shape} != expected {expected_st_desc}"
            )
        st_out_dt = _check_cuda_tensor("conv_state_out", conv_state_out, _FP32_BF16_F16, fn)
        _check_ptr_align("conv_state_out", conv_state_out, _elem_bytes(st_out_dt), fn)
        _check_writable("conv_state_out", conv_state_out, fn)

    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, T, D):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, T, D)}")
        _check_cuda_tensor("out", out, (x_dt,), fn)
        _check_ptr_align("out", out, _elem_bytes(x_dt), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*read_inputs]
    if out is not None:
        dev_items.append(("out", out))
    if has_state_out:
        dev_items.append(("conv_state_out", conv_state_out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if out is not None:
        for name, buf in read_inputs:
            if _ranges_overlap(out, buf):
                raise ValueError(f"{fn}: out must not alias or overlap {name} in memory")
    if has_state_out:
        for name, buf in read_inputs:
            if _ranges_overlap(conv_state_out, buf):
                if name == "conv_state_in" and _is_same_state_buffer(conv_state_in, conv_state_out):
                    continue
                raise ValueError(f"{fn}: conv_state_out must not alias or overlap {name} in memory")
        if out is not None and _ranges_overlap(conv_state_out, out):
            raise ValueError(f"{fn}: conv_state_out and out must not alias or overlap in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    if out is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (B, T, D), dtype=x_dt)
            _record_foreign_stream(out, foreign_ext)

    eff_b_dt = b_dt if has_bias else w_dt
    eff_st_in_dt = st_in_dt if has_state_in else x_dt
    fwd_v2_key = (
        _device_ordinal(),
        eff_target,
        K,
        x_dt,
        w_dt,
        has_bias,
        eff_b_dt,
        bool(silu),
        has_doc_id,
        has_state_in,
        eff_st_in_dt,
    )
    st_in_aligned = (not has_state_in) or (
        (int(conv_state_in.data_ptr()) % (8 if st_in_dt == "float32" else 4)) == 0
    )
    use_vec2 = (
        _PREFER_VEC2_FWD
        and ((not _capture.depth) or (fwd_v2_key in _WARMED_VEC2_FWD))
        and st_in_aligned
        and _can_use_vec2(D, x_dt, [int(x.data_ptr()), int(out.data_ptr())])
    )
    block_d = 64 if use_vec2 else _BLOCK_D
    grid_d = (D + block_d - 1) // block_d
    split_t, tile_t = _choose_fwd_split_t(B, T, D, block_d=block_d)
    _validate_grid_x(grid_d, "fwd", fn)

    ext_grid_x = 0
    ext_split_t = 1
    ext_tile_t = 1
    if has_state_out:
        ext_grid_x = (D + 255) // 256
        _validate_grid_x(ext_grid_x, "extract_state", fn)
        if has_doc_id:
            ext_split_t, ext_tile_t = _choose_extract_doc_split_t(T)

    # Pre-resolve BOTH Stage-1 and Stage-2 runners before launching Stage 1 so a cold
    # Stage-2 miss during CUDA Graph capture fails atomically with zero partial nodes.
    fwd_runner = _get_fwd_kernel(
        eff_target,
        K,
        x_dt,
        w_dt,
        has_bias,
        b_dt,
        bool(silu),
        has_doc_id,
        vec2=use_vec2,
        has_state_in=has_state_in,
        state_in_dtype=eff_st_in_dt,
    )
    ext_runner = None
    if has_state_out:
        ext_runner = _get_extract_state_kernel(
            eff_target,
            x_dt,
            st_out_dt,
            supports_pdl(eff_target),
            has_state_in=has_state_in,
            state_in_dtype=(st_in_dt if has_state_in else st_out_dt),
            has_doc_id=has_doc_id,
        )

    sh = _stream_handle(eff_stream)
    fwd_args: tuple[Any, ...] = (
        _ptr_u64(x),
        _ptr_u64(weight),
        _ptr_u64(bias) if has_bias else 0,
        _ptr_u64(doc_id) if has_doc_id else 0,
        _ptr_u64(conv_state_in) if has_state_in else 0,
        _ptr_u64(out),
        int(T),
        int(D),
        int(tile_t),
        int(grid_d),
        int(split_t),
        int(B),
    )
    fwd_keep: tuple[Any, ...] = (
        x,
        weight,
        bias if has_bias else None,
        doc_id if has_doc_id else None,
        conv_state_in if has_state_in else None,
        out,
    )
    if has_doc_id and has_state_in:
        fwd_args = (*fwd_args, _ptr_u64(doc_slot_ids) if has_doc_slots else 0, int(num_docs), int(num_slots_in))
        fwd_keep = (*fwd_keep, doc_slot_ids if has_doc_slots else None)
    fwd_runner.launch(sh, *fwd_args, keep_tensors=fwd_keep)
    _bump_version(out)
    if ext_runner is not None:
        ext_args: tuple[Any, ...] = (
            _ptr_u64(x),
            _ptr_u64(conv_state_in) if has_state_in else 0,
            _ptr_u64(conv_state_out),
            int(B),
            int(T),
            int(D),
            int(K - 1),
            int(ext_grid_x),
            int(B),
        )
        ext_keep: tuple[Any, ...] = (x, conv_state_in if has_state_in else None, conv_state_out)
        if has_doc_id:
            ext_args = (
                *ext_args,
                _ptr_u64(doc_id),
                _ptr_u64(doc_slot_ids) if has_doc_slots else 0,
                int(num_docs),
                int(num_slots_out),
                int(ext_tile_t),
                int(ext_split_t),
            )
            ext_keep = (*ext_keep, doc_id, doc_slot_ids if has_doc_slots else None)
        ext_runner.launch(sh, *ext_args, keep_tensors=ext_keep)
        _bump_version(conv_state_out)
    return out


def causal_conv1d_bwd(
    dy: Any,
    x: Any,
    weight: Any,
    bias: Any = None,
    *,
    silu: bool = True,
    doc_id: Any = None,
    bwd_workspace: Conv1dBwdWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Run exact 0-bit deterministic CuTe-DSL AOT analytic backward for ``causal_conv1d``.

    Returns a dictionary with exact gradients:
      - ``"dx"``: ``[B, T, D]`` matching ``x.dtype`` (``float32``, ``bfloat16``, or ``float16``).
      - ``"dw"``: ``[D, K]`` (``float32`` by default, or ``bwd_workspace.dw.dtype``).
      - ``"dbias"``: ``[D]`` (``float32`` by default, or ``bwd_workspace.dbias.dtype``) if
        ``bias is not None`` else ``None``.

    Zero floating-point atomics and 0 dynamic allocations when ``bwd_workspace`` is pre-allocated
    for ``CUDAGraph`` capture and replay. Uses fused Split-T ``dx+dw+dbias`` + deterministic
    Stage-2 partial reduction when partial buffers are present, and zero-scratch coalesced
    kernels for legacy workspaces constructed without partial buffers.
    """
    fn = "causal_conv1d_bwd"
    if len(x.shape) != 3:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    if len(dy.shape) != 3 or tuple(int(v) for v in dy.shape) != tuple(int(v) for v in x.shape):
        raise ValueError(f"{fn}: dy must have shape {tuple(x.shape)}, got {tuple(dy.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, T, D = (int(v) for v in x.shape)
    Dw, K = (int(v) for v in weight.shape)
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x channels ({D})")
    B, T, D, K = _validate_conv_dims(B, T, D, K, fn)
    if B > _MAX_GRID_Z:
        raise ValueError(f"{fn}: batch_size ({B}) exceeds CUDA gridDim.z limit {_MAX_GRID_Z}")

    x_dt = _check_cuda_tensor("x", x, _FP32_BF16_F16, fn)
    _check_ptr_align("x", x, _elem_bytes(x_dt), fn)
    _check_cuda_tensor("dy", dy, (x_dt,), fn)
    _check_ptr_align("dy", dy, _elem_bytes(x_dt), fn)
    w_dt = _check_cuda_tensor("weight", weight, _FP32_BF16_F16, fn)
    _check_ptr_align("weight", weight, _elem_bytes(w_dt), fn)

    read_inputs: list[tuple[str, Any]] = [("dy", dy), ("x", x), ("weight", weight)]

    has_bias = bias is not None
    b_dt = w_dt
    if has_bias:
        if len(bias.shape) != 1 or int(bias.shape[0]) != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        b_dt = _check_cuda_tensor("bias", bias, _FP32_BF16_F16, fn)
        _check_ptr_align("bias", bias, _elem_bytes(b_dt), fn)
        read_inputs.append(("bias", bias))

    has_doc_id = doc_id is not None
    if has_doc_id:
        if len(doc_id.shape) != 2 or tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        _check_ptr_align("doc_id", doc_id, 4, fn)
        read_inputs.append(("doc_id", doc_id))

    provided_written: list[tuple[str, Any]] = []
    if bwd_workspace is not None:
        if not isinstance(bwd_workspace, Conv1dBwdWorkspace):
            raise TypeError(
                f"{fn}: bwd_workspace must be a Conv1dBwdWorkspace, got {type(bwd_workspace).__name__}"
            )
        bwd_workspace.validate(B, T, D, K, x_dtype=x_dt, has_bias=has_bias)
        provided_written.extend(bwd_workspace._active_written_buffers(has_bias=has_bias))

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
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref([*read_inputs, *provided_written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    if bwd_workspace is None:
        if _capture.depth:
            raise CaptureError(
                f"{fn}: 'bwd_workspace' must be pre-allocated during CUDA Graph capture"
            )
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            bwd_workspace = Conv1dBwdWorkspace.allocate(
                B,
                T,
                D,
                K,
                x_dtype=x_dt,
                has_bias=has_bias,
                dw_dtype="float32",
                dbias_dtype="float32",
                ref=alloc_ref,
            )
            for _, bws_b in bwd_workspace._named_buffers():
                _record_foreign_stream(bws_b, foreign_ext)

    dw_dt = dtype_name(bwd_workspace.dw)
    db_dt = dtype_name(bwd_workspace.dbias) if has_bias else "float32"
    sh = _stream_handle(eff_stream)

    fused_split_t = bwd_workspace._can_use_fused(B, has_bias)
    if fused_split_t > 0:
        extra_f32 = [int(bwd_workspace.dw_part.data_ptr())]
        if has_bias:
            extra_f32.append(int(bwd_workspace.db_part.data_ptr()))
        eff_b_dt_f = b_dt if has_bias else w_dt
        fused_v2_key = (eff_target, K, x_dt, w_dt, has_bias, eff_b_dt_f, bool(silu), has_doc_id)
        use_vec2 = (
            _PREFER_VEC2_BWD
            and ((not _capture.depth) or (fused_v2_key in _WARMED_VEC2_FUSED))
            and _can_use_vec2(
                D,
                x_dt,
                [int(dy.data_ptr()), int(x.data_ptr()), int(bwd_workspace.dx.data_ptr())],
                extra_f32,
            )
        )
        block_d = 64 if use_vec2 else _BLOCK_D
        grid_d = (D + block_d - 1) // block_d
        _validate_grid_x(grid_d, "bwd_fused", fn)
        grid_d_s2 = (D + 31) // 32
        _validate_grid_x(grid_d_s2, "bwd_reduce", fn)
        total_warp_tiles = _WARPS_T * fused_split_t
        tile_t = (T + total_warp_tiles - 1) // total_warp_tiles
        # Stage 1: Fused coalesced Split-T dx + CTA-reduced partial dw/dbias
        k_s1 = _get_bwd_fused_kernel(
            eff_target, K, x_dt, w_dt, has_bias, b_dt, bool(silu), has_doc_id, vec2=use_vec2
        )
        k_s2 = _get_bwd_reduce_kernel(eff_target, K, has_bias, dw_dt, db_dt)
        k_s1.launch(
            sh,
            _ptr_u64(dy),
            _ptr_u64(x),
            _ptr_u64(weight),
            _ptr_u64(bias) if has_bias else 0,
            _ptr_u64(doc_id) if has_doc_id else 0,
            _ptr_u64(bwd_workspace.dx),
            _ptr_u64(bwd_workspace.dw_part),
            _ptr_u64(bwd_workspace.db_part) if has_bias else 0,
            int(T),
            int(D),
            int(tile_t),
            int(fused_split_t),
            int(grid_d),
            int(fused_split_t),
            int(B),
            keep_tensors=(
                dy,
                x,
                weight,
                bias if has_bias else None,
                doc_id if has_doc_id else None,
                bwd_workspace.dx,
                bwd_workspace.dw_part,
                bwd_workspace.db_part if has_bias else None,
            ),
        )
        # Stage 2: Deterministic PDL-chained coalesced partial reduce -> dw[D, K], dbias[D]
        k_s2.launch(
            sh,
            _ptr_u64(bwd_workspace.dw_part),
            _ptr_u64(bwd_workspace.db_part) if has_bias else 0,
            _ptr_u64(bwd_workspace.dw),
            _ptr_u64(bwd_workspace.dbias) if has_bias else 0,
            int(B * fused_split_t),
            int(D),
            int(grid_d_s2),
            int(K + (1 if has_bias else 0)),
            keep_tensors=(
                bwd_workspace.dw_part,
                bwd_workspace.db_part if has_bias else None,
                bwd_workspace.dw,
                bwd_workspace.dbias if has_bias else None,
            ),
        )
    else:
        # Zero-scratch coalesced fallback for legacy Conv1dBwdWorkspace without partial buffers
        eff_has_bias_dx = has_bias and bool(silu)
        eff_b_dt_dx = b_dt if eff_has_bias_dx else w_dt
        dx_v2_key = (eff_target, K, x_dt, w_dt, eff_has_bias_dx, eff_b_dt_dx, bool(silu), has_doc_id)
        use_vec2_dx = (
            _PREFER_VEC2_BWD
            and ((not _capture.depth) or (dx_v2_key in _WARMED_VEC2_DX))
            and _can_use_vec2(
                D,
                x_dt,
                [int(dy.data_ptr()), int(x.data_ptr()), int(bwd_workspace.dx.data_ptr())],
            )
        )
        block_d_dx = 64 if use_vec2_dx else _BLOCK_D
        grid_d = (D + block_d_dx - 1) // block_d_dx
        split_t_dx, tile_t_dx = _choose_fwd_split_t(B, T, D, block_d=block_d_dx)
        _validate_grid_x(grid_d, "bwd_dx", fn)
        grid_dw = (D + 15) // 16
        _validate_grid_x(grid_dw, "bwd_dw", fn)
        slices_per_b = max(1, min(T, (32 + B - 1) // B))
        tile_t_dw = (T + slices_per_b - 1) // slices_per_b
        k_dx = _get_bwd_dx_kernel(
            eff_target, K, x_dt, w_dt, has_bias, b_dt, bool(silu), has_doc_id, vec2=use_vec2_dx
        )
        k_dw = _get_bwd_dw_kernel(
            eff_target, K, x_dt, w_dt, has_bias, b_dt, bool(silu), has_doc_id, dw_dt, db_dt
        )
        k_dx.launch(
            sh,
            _ptr_u64(dy),
            _ptr_u64(x),
            _ptr_u64(weight),
            _ptr_u64(bias) if has_bias else 0,
            _ptr_u64(doc_id) if has_doc_id else 0,
            _ptr_u64(bwd_workspace.dx),
            int(T),
            int(D),
            int(tile_t_dx),
            int(grid_d),
            int(split_t_dx),
            int(B),
            keep_tensors=(
                dy,
                x,
                weight,
                bias if has_bias else None,
                doc_id if has_doc_id else None,
                bwd_workspace.dx,
            ),
        )
        k_dw.launch(
            sh,
            _ptr_u64(dy),
            _ptr_u64(x),
            _ptr_u64(weight),
            _ptr_u64(bias) if has_bias else 0,
            _ptr_u64(doc_id) if has_doc_id else 0,
            _ptr_u64(bwd_workspace.dw),
            _ptr_u64(bwd_workspace.dbias) if has_bias else 0,
            int(B),
            int(T),
            int(D),
            int(slices_per_b),
            int(tile_t_dw),
            int(grid_dw),
            keep_tensors=(
                dy,
                x,
                weight,
                bias if has_bias else None,
                doc_id if has_doc_id else None,
                bwd_workspace.dw,
                bwd_workspace.dbias if has_bias else None,
            ),
        )

    for _, buf in bwd_workspace._active_written_buffers(has_bias=has_bias):
        _bump_version(buf)

    return {
        "dx": bwd_workspace.dx,
        "dw": bwd_workspace.dw,
        "dbias": bwd_workspace.dbias if has_bias else None,
    }


def causal_conv1d_step(
    x_t: Any,
    weight: Any,
    conv_state: Any,
    bias: Any = None,
    *,
    silu: bool = True,
    reset_flag: Any = None,
    commit_state: bool = True,
    state_slot_ids: Any = None,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Run O(1) single-token causal depthwise 1-D convolution decode.

    When ``state_slot_ids`` (contiguous ``int32[B]``) is supplied, ``conv_state`` may have shape
    ``(num_slots, K - 1, D)``; masked/OOB entries (``slot < 0`` or ``slot >= num_slots``) skip
    state reads/writes and zero ``out[b]``. Active slot IDs in a single call must be distinct.
    """
    fn = "causal_conv1d_step"
    if len(x_t.shape) != 2:
        raise ValueError(f"{fn}: x_t must be 2-D [B, D], got {tuple(x_t.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, D = (int(v) for v in x_t.shape)
    Dw, K = (int(v) for v in weight.shape)
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x_t channels ({D})")
    B, _T, D, K = _validate_conv_dims(B, 1, D, K, fn)
    has_slots = state_slot_ids is not None
    st_shape = tuple(int(v) for v in conv_state.shape)
    if has_slots:
        if len(st_shape) != 3 or st_shape[1:] != (K - 1, D) or st_shape[0] <= 0 or st_shape[0] > 0xFFFFFFFF:
            raise ValueError(
                f"{fn}: with state_slot_ids, conv_state shape {st_shape} must be (num_slots, {K - 1}, {D}) "
                "with 1 <= num_slots <= 2**32-1"
            )
        num_slots = st_shape[0]
    else:
        if len(st_shape) != 3 or st_shape != (B, K - 1, D):
            raise ValueError(
                f"{fn}: conv_state must have shape {(B, K - 1, D)}, got {st_shape}"
            )
        num_slots = B

    commit_f = bool(commit_state)
    x_dt = _check_cuda_tensor("x_t", x_t, _FP32_BF16_F16, fn)
    _check_ptr_align("x_t", x_t, _elem_bytes(x_dt), fn)
    w_dt = _check_cuda_tensor("weight", weight, _FP32_BF16_F16, fn)
    _check_ptr_align("weight", weight, _elem_bytes(w_dt), fn)
    st_dt = _check_cuda_tensor("conv_state", conv_state, _FP32_BF16_F16, fn)
    _check_ptr_align("conv_state", conv_state, _elem_bytes(st_dt), fn)
    if commit_f:
        _check_writable("conv_state", conv_state, fn)

    step_inputs: list[tuple[str, Any]] = [("x_t", x_t), ("weight", weight)]
    if has_slots:
        _check_cuda_tensor("state_slot_ids", state_slot_ids, ("int32",), fn)
        _check_ptr_align("state_slot_ids", state_slot_ids, 4, fn)
        if tuple(int(v) for v in state_slot_ids.shape) != (B,):
            raise ValueError(
                f"{fn}: state_slot_ids must be 1-D ({B},), got {tuple(state_slot_ids.shape)}"
            )
        step_inputs.append(("state_slot_ids", state_slot_ids))

    has_bias = bias is not None
    b_dt = w_dt
    if has_bias:
        if len(bias.shape) != 1 or int(bias.shape[0]) != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        b_dt = _check_cuda_tensor("bias", bias, _FP32_BF16_F16, fn)
        _check_ptr_align("bias", bias, _elem_bytes(b_dt), fn)
        step_inputs.append(("bias", bias))

    has_reset = reset_flag is not None
    if has_reset:
        if len(reset_flag.shape) != 1 or int(reset_flag.shape[0]) != B:
            raise ValueError(
                f"{fn}: reset_flag must have shape ({B},), got {tuple(reset_flag.shape)}"
            )
        _check_cuda_tensor("reset_flag", reset_flag, ("int32",), fn)
        _check_ptr_align("reset_flag", reset_flag, 4, fn)
        step_inputs.append(("reset_flag", reset_flag))

    if out is not None:
        if tuple(int(v) for v in out.shape) != (B, D):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, D)}")
        _check_cuda_tensor("out", out, (x_dt,), fn)
        _check_ptr_align("out", out, _elem_bytes(x_dt), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*step_inputs, ("conv_state", conv_state)]
    if out is not None:
        dev_items.append(("out", out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    if commit_f:
        for name, buf in step_inputs:
            if _ranges_overlap(conv_state, buf):
                raise ValueError(f"{fn}: conv_state must not alias or overlap {name} in memory")
    if out is not None:
        if _ranges_overlap(conv_state, out):
            raise ValueError(f"{fn}: conv_state and out must not alias or overlap in memory")
        for name, buf in step_inputs:
            if _ranges_overlap(out, buf):
                if name == "x_t" and _is_exact_same_buffer(out, buf):
                    continue
                raise ValueError(
                    f"{fn}: out must not alias or partially overlap {name} in memory"
                )

    alloc_ref = _pick_stream_ref(step_inputs)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if out is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            out = alloc_like(alloc_ref, (B, D), dtype=x_dt)
            _record_foreign_stream(out, foreign_ext)

    grid_y = (D + 255) // 256
    _validate_grid_x(B, "step", fn)

    runner = _get_step_kernel(
        eff_target,
        K,
        x_dt,
        st_dt,
        w_dt,
        has_bias,
        b_dt,
        bool(silu),
        has_reset,
        commit_f,
        use_pdl,
        has_slot_ids=has_slots,
    )
    launch_args: tuple[Any, ...] = (
        _ptr_u64(x_t),
        _ptr_u64(conv_state),
        _ptr_u64(weight),
        _ptr_u64(bias) if has_bias else 0,
        _ptr_u64(reset_flag) if has_reset else 0,
        _ptr_u64(out),
        int(D),
        int(B),
        int(grid_y),
    )
    keep_t: tuple[Any, ...] = (
        x_t,
        conv_state,
        weight,
        bias if has_bias else None,
        reset_flag if has_reset else None,
        out,
    )
    if has_slots:
        launch_args = (*launch_args, _ptr_u64(state_slot_ids), int(num_slots))
        keep_t = (*keep_t, state_slot_ids)
    runner.launch(_stream_handle(eff_stream), *launch_args, keep_tensors=keep_t)
    if commit_f:
        _bump_version(conv_state)
    _bump_version(out)
    return out


def causal_conv1d_extract_state(
    x: Any,
    conv_state: Any = None,
    *,
    conv_state_in: Any = None,
    doc_id: Any = None,
    doc_slot_ids: Any = None,
    kernel_size: int | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Extract the last ``K - 1`` pre-conv rows of ``x[B, T, D]`` (or ``[T, D]``) into ``conv_state``.

    When ``conv_state_in`` is provided and ``T < K - 1`` (or ``doc_len < K - 1`` with ``doc_id``),
    shifts ``conv_state_in`` left and appends ``x`` (race-free even when ``conv_state`` aliases
    ``conv_state_in``; active slot IDs per call must be unique).
    When ``T == 0`` with ``conv_state_in`` (without ``doc_id``), copies ``conv_state_in`` into ``conv_state``.
    """
    fn = "causal_conv1d_extract_state"
    x_dt = _check_cuda_tensor("x", x, _FP32_BF16_F16, fn)
    _check_ptr_align("x", x, _elem_bytes(x_dt), fn)
    x_shape = tuple(int(v) for v in x.shape)
    if len(x_shape) == 3:
        B, T, D = x_shape
    elif len(x_shape) == 2:
        B = 1
        T, D = x_shape
    else:
        raise ValueError(f"{fn}: x must be 3-D [B, T, D] or 2-D [T, D], got {x_shape}")
    if B <= 0 or T < 0 or D <= 0:
        raise ValueError(f"{fn}: invalid x shape {x_shape}")
    if B > _MAX_GRID_Z:
        raise ValueError(f"{fn}: batch_size ({B}) exceeds CUDA gridDim.z limit {_MAX_GRID_Z}")
    if T > 0x7FFFFFFF:
        raise ValueError(f"{fn}: seq_len ({T}) exceeds int32 limit {0x7FFFFFFF}")
    if D > 0x7FFFFFFF:
        raise ValueError(f"{fn}: channels ({D}) exceeds int32 limit {0x7FFFFFFF}")

    has_doc_id = doc_id is not None
    has_doc_slots = doc_slot_ids is not None
    if has_doc_slots and not has_doc_id:
        raise ValueError(f"{fn}: doc_slot_ids requires doc_id")

    if has_doc_id and T == 0:
        raise ValueError(f"{fn}: seq_len must be >= 1 when doc_id is provided")

    if kernel_size is None:
        if conv_state is not None:
            st_src_name, st_src = "conv_state", conv_state
        elif conv_state_in is not None:
            st_src_name, st_src = "conv_state_in", conv_state_in
        else:
            raise ValueError(
                f"{fn}: kernel_size is required when both conv_state and conv_state_in are None"
            )
        st_shape_raw = tuple(int(v) for v in st_src.shape)
        if len(st_shape_raw) not in (2, 3):
            raise ValueError(
                f"{fn}: {st_src_name} must be 3-D [B|num_slots, K-1, D] (or 2-D for B=1), got {st_shape_raw}"
            )
        K = _validate_kernel_size(st_shape_raw[-2] + 1, fn)
    else:
        K = _validate_kernel_size(kernel_size, fn)
    km1 = K - 1
    valid_shapes = ((B, km1, D), (km1, D)) if B == 1 else ((B, km1, D),)
    expected_st_desc = f"{(B, km1, D)} or {(km1, D)}" if B == 1 else f"{(B, km1, D)}"

    dev_items: list[tuple[str, Any]] = [("x", x)]
    if has_doc_id:
        if tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        _check_ptr_align("doc_id", doc_id, 4, fn)
        dev_items.append(("doc_id", doc_id))

    num_docs = 0
    if has_doc_slots:
        _check_cuda_tensor("doc_slot_ids", doc_slot_ids, ("int32",), fn)
        _check_ptr_align("doc_slot_ids", doc_slot_ids, 4, fn)
        ds_shape = tuple(int(v) for v in doc_slot_ids.shape)
        if len(ds_shape) != 1 or ds_shape[0] <= 0 or ds_shape[0] > 0xFFFFFFFF:
            raise ValueError(
                f"{fn}: doc_slot_ids must be 1-D (num_docs,) with 1 <= num_docs <= 2**32-1, got {ds_shape}"
            )
        num_docs = ds_shape[0]
        dev_items.append(("doc_slot_ids", doc_slot_ids))

    has_state_in = conv_state_in is not None
    st_in_dt = x_dt
    num_slots = 0
    if has_state_in:
        st_in_dt = _check_cuda_tensor("conv_state_in", conv_state_in, _FP32_BF16_F16, fn)
        _check_ptr_align("conv_state_in", conv_state_in, _elem_bytes(st_in_dt), fn)
        st_in_shape = tuple(int(v) for v in conv_state_in.shape)
        if has_doc_id:
            if (
                len(st_in_shape) != 3
                or st_in_shape[1:] != (km1, D)
                or st_in_shape[0] <= 0
                or st_in_shape[0] > 0xFFFFFFFF
            ):
                raise ValueError(
                    f"{fn}: with doc_id, conv_state_in shape {st_in_shape} must be "
                    f"(num_slots, {km1}, {D}) with 1 <= num_slots <= 2**32-1"
                )
            num_slots = st_in_shape[0]
        elif st_in_shape not in valid_shapes:
            raise ValueError(f"{fn}: conv_state_in shape {st_in_shape} != expected {expected_st_desc}")
        dev_items.append(("conv_state_in", conv_state_in))

    st_dt = st_in_dt if has_state_in else x_dt
    if conv_state is not None:
        st_dt = _check_cuda_tensor("conv_state", conv_state, _FP32_BF16_F16, fn)
        _check_ptr_align("conv_state", conv_state, _elem_bytes(st_dt), fn)
        _check_writable("conv_state", conv_state, fn)
        st_shape = tuple(int(v) for v in conv_state.shape)
        if has_doc_id:
            if (
                len(st_shape) != 3
                or st_shape[1:] != (km1, D)
                or st_shape[0] <= 0
                or st_shape[0] > 0xFFFFFFFF
            ):
                raise ValueError(
                    f"{fn}: with doc_id, conv_state shape {st_shape} must be "
                    f"(num_slots, {km1}, {D}) with 1 <= num_slots <= 2**32-1"
                )
            if has_state_in and st_shape[0] != num_slots:
                raise ValueError(
                    f"{fn}: conv_state_in num_slots ({num_slots}) != conv_state num_slots ({st_shape[0]})"
                )
            num_slots = st_shape[0]
        elif st_shape not in valid_shapes:
            raise ValueError(f"{fn}: conv_state shape {st_shape} != expected {expected_st_desc}")
        dev_items.append(("conv_state", conv_state))
    elif has_doc_id and not has_state_in:
        raise ValueError(f"{fn}: with doc_id, conv_state (or conv_state_in) is required to determine num_slots")

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if conv_state is not None:
        if _ranges_overlap(x, conv_state):
            raise ValueError(f"{fn}: conv_state must not alias or overlap x in memory")
        if has_doc_id and _ranges_overlap(doc_id, conv_state):
            raise ValueError(f"{fn}: conv_state must not alias or overlap doc_id in memory")
        if has_doc_slots and _ranges_overlap(doc_slot_ids, conv_state):
            raise ValueError(f"{fn}: conv_state must not alias or overlap doc_slot_ids in memory")
        if has_state_in and _ranges_overlap(conv_state_in, conv_state):
            if not _is_same_state_buffer(conv_state_in, conv_state):
                raise ValueError(
                    f"{fn}: conv_state must not alias or partially overlap conv_state_in in memory"
                )

    alloc_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(alloc_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    grid_x = (D + 255) // 256
    _validate_grid_x(grid_x, "extract_state", fn)
    runner = _get_extract_state_kernel(
        eff_target,
        x_dt,
        st_dt,
        use_pdl,
        has_state_in=has_state_in,
        state_in_dtype=(st_in_dt if has_state_in else st_dt),
        has_doc_id=has_doc_id,
    )

    if conv_state is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'conv_state' must be pre-allocated during CUDA Graph capture")
        alloc_shape = (num_slots, km1, D) if has_doc_id else (B, km1, D)
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            conv_state = alloc_like(alloc_ref, alloc_shape, dtype=st_dt)
            _record_foreign_stream(conv_state, foreign_ext)
            if has_doc_id and has_state_in:
                _record_foreign_stream(conv_state_in, foreign_ext)
                st_nbytes = int(conv_state_in.numel()) * int(conv_state_in.element_size())
                if st_nbytes > 0:
                    _native.memcpy(
                        _ptr_u64(conv_state),
                        _ptr_u64(conv_state_in),
                        st_nbytes,
                        False,
                        int(_stream_handle(eff_stream)),
                    )
    launch_args: tuple[Any, ...] = (
        _ptr_u64(x),
        _ptr_u64(conv_state_in) if has_state_in else 0,
        _ptr_u64(conv_state),
        int(B),
        int(T),
        int(D),
        int(km1),
        int(grid_x),
        int(B),
    )
    keep_t: tuple[Any, ...] = (x, conv_state_in if has_state_in else None, conv_state)
    if has_doc_id:
        split_t, tile_t = _choose_extract_doc_split_t(T)
        launch_args = (
            *launch_args,
            _ptr_u64(doc_id),
            _ptr_u64(doc_slot_ids) if has_doc_slots else 0,
            int(num_docs),
            int(num_slots),
            int(tile_t),
            int(split_t),
        )
        keep_t = (*keep_t, doc_id, doc_slot_ids if has_doc_slots else None)
    runner.launch(_stream_handle(eff_stream), *launch_args, keep_tensors=keep_t)
    _bump_version(conv_state)
    return conv_state


def causal_conv1d_l2norm_step(
    vkq_in: Any,
    conv_w: Any,
    conv_state: Any,
    v_out: Any,
    k_out: Any,
    q_out: Any,
    *,
    dk: int = 64,
    eps: float = 1e-6,
    commit_state: bool = True,
    silu: bool = True,
    state_slot_ids: Any = None,
    vd: int | None = None,
    kd: int | None = None,
    qd: int | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any, Any]:
    """Fused batched (``B >= 1``) causal depthwise conv1d step (+ SiLU) + warp-shuffle L2-norm for ``k`` and ``q``.

    When ``state_slot_ids`` (contiguous ``int32[B]``) is supplied, ``conv_state`` may have shape
    ``(num_slots, K - 1, conv_dim)``; masked/OOB entries (``slot < 0`` or ``slot >= num_slots``)
    skip state reads/writes and zero ``v_out[b]``, ``k_out[b]``, and ``q_out[b]``. Active slot IDs
    in a single call must be distinct.
    """
    fn = "causal_conv1d_l2norm_step"
    _check_cuda_tensor("vkq_in", vkq_in, ("bfloat16",), fn)
    _check_ptr_align("vkq_in", vkq_in, 2, fn)
    _check_cuda_tensor("conv_w", conv_w, ("bfloat16",), fn)
    _check_ptr_align("conv_w", conv_w, 2, fn)
    _check_cuda_tensor("conv_state", conv_state, ("bfloat16",), fn)
    _check_ptr_align("conv_state", conv_state, 2, fn)
    _check_cuda_tensor("v_out", v_out, ("bfloat16",), fn)
    _check_ptr_align("v_out", v_out, 2, fn)
    _check_cuda_tensor("k_out", k_out, ("bfloat16",), fn)
    _check_ptr_align("k_out", k_out, 2, fn)
    _check_cuda_tensor("q_out", q_out, ("bfloat16",), fn)
    _check_ptr_align("q_out", q_out, 2, fn)

    commit_f = bool(commit_state)
    if commit_f:
        _check_writable("conv_state", conv_state, fn)
    _check_writable("v_out", v_out, fn)
    _check_writable("k_out", k_out, fn)
    _check_writable("q_out", q_out, fn)

    w_shape = tuple(int(v) for v in conv_w.shape)
    if len(w_shape) == 2:
        D_conv, K_raw = w_shape
    elif len(w_shape) == 3 and w_shape[1] == 1:
        D_conv, K_raw = w_shape[0], w_shape[2]
    else:
        raise ValueError(f"{fn}: conv_w must be 2-D [D_conv, K] or 3-D [D_conv, 1, K], got {w_shape}")
    K = _validate_kernel_size(K_raw, fn)
    DK = _require_int_dim(dk, "dk", fn)
    if DK not in (32, 64):
        raise ValueError(f"{fn}: dk must be 32 or 64, got {dk!r}")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"{fn}: eps must be finite and >= 0, got {eps!r}")
    if K == 4 and (int(conv_w.data_ptr()) & 7) != 0:
        raise ValueError(f"{fn}: conv_w must be 8-byte aligned for K=4 vectorized loads")
    if K == 2 and (int(conv_w.data_ptr()) & 3) != 0:
        raise ValueError(f"{fn}: conv_w must be 4-byte aligned for K=2 vectorized loads")

    vkq_shape = tuple(int(v) for v in vkq_in.shape)
    if len(vkq_shape) == 1:
        B, in_dim = 1, vkq_shape[0]
    elif len(vkq_shape) == 2:
        B, in_dim = vkq_shape
    else:
        raise ValueError(f"{fn}: vkq_in must be 1-D [conv_dim] or 2-D [B, conv_dim], got {vkq_shape}")
    if in_dim != D_conv:
        raise ValueError(f"{fn}: vkq_in last dim {in_dim} != conv_w.shape[0] ({D_conv})")
    has_slots = state_slot_ids is not None
    if has_slots:
        _check_cuda_tensor("state_slot_ids", state_slot_ids, ("int32",), fn)
        _check_ptr_align("state_slot_ids", state_slot_ids, 4, fn)
        if tuple(int(v) for v in state_slot_ids.shape) != (B,):
            raise ValueError(
                f"{fn}: state_slot_ids must be 1-D ({B},), got {tuple(state_slot_ids.shape)}"
            )
    if B == 0:
        return v_out, k_out, q_out
    if B > _MAX_GRID_Y:
        raise ValueError(f"{fn}: batch_size ({B}) exceeds CUDA gridDim.y limit {_MAX_GRID_Y}")

    st_shape = tuple(int(v) for v in conv_state.shape)
    if has_slots:
        if len(st_shape) != 3 or st_shape[1:] != (K - 1, D_conv) or st_shape[0] <= 0 or st_shape[0] > 0xFFFFFFFF:
            raise ValueError(
                f"{fn}: with state_slot_ids, conv_state shape {st_shape} must be (num_slots, {K - 1}, {D_conv}) "
                "with 1 <= num_slots <= 2**32-1"
            )
        num_slots = st_shape[0]
    elif len(st_shape) == 3:
        if st_shape != (B, K - 1, D_conv):
            raise ValueError(f"{fn}: conv_state shape {st_shape} != expected {(B, K - 1, D_conv)}")
        num_slots = B
    elif len(st_shape) == 2:
        if B != 1 or st_shape != (K - 1, D_conv):
            raise ValueError(f"{fn}: 2-D conv_state {st_shape} requires B == 1 and shape {(K - 1, D_conv)}")
        num_slots = B
    else:
        raise ValueError(f"{fn}: conv_state must be 3-D [B, K-1, conv_dim] (or 2-D for B=1), got {st_shape}")

    def _resolve_part_dim(name: str, t: Any, explicit: int | None) -> int:
        if explicit is None:
            if (int(t.numel()) % B) != 0:
                raise ValueError(f"{fn}: {name} numel {int(t.numel())} not divisible by B={B}")
            return int(t.numel()) // B
        val = _require_int_dim(explicit, name, fn)
        if val < 0 or int(t.numel()) != B * val:
            raise ValueError(f"{fn}: {name} numel {int(t.numel())} != B * {val} = {B * val}")
        return val

    vd_val = _resolve_part_dim("v_out", v_out, vd)
    kd_val = _resolve_part_dim("k_out", k_out, kd)
    qd_val = _resolve_part_dim("q_out", q_out, qd)

    if vd_val + kd_val + qd_val != D_conv:
        raise ValueError(
            f"{fn}: vd({vd_val}) + kd({kd_val}) + qd({qd_val}) != conv_w.shape[0]({D_conv})"
        )
    if (kd_val % DK) != 0 or (qd_val % DK) != 0:
        raise ValueError(f"{fn}: kd({kd_val}) and qd({qd_val}) must be divisible by dk({DK})")

    read_bufs: list[tuple[str, Any]] = [("vkq_in", vkq_in), ("conv_w", conv_w)]
    if has_slots:
        read_bufs.append(("state_slot_ids", state_slot_ids))
    written_bufs: list[tuple[str, Any]] = [("v_out", v_out), ("k_out", k_out), ("q_out", q_out)]
    if commit_f:
        written_bufs.append(("conv_state", conv_state))
    else:
        read_bufs.append(("conv_state", conv_state))

    dev_items = [*read_bufs, *written_bufs]
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(written_bufs)):
        wn1, wb1 = written_bufs[i]
        for j in range(i + 1, len(written_bufs)):
            wn2, wb2 = written_bufs[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_bufs:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    n_v_ctas = (vd_val + 255) // 256
    n_k_heads = kd_val // DK
    n_kq_heads = (kd_val + qd_val) // DK
    n_kq_ctas = (n_kq_heads + 7) // 8
    total_ctas = n_v_ctas + n_kq_ctas
    if total_ctas == 0:
        return v_out, k_out, q_out
    _validate_grid_x(total_ctas, "conv1d_l2norm_step", fn)

    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(_pick_stream_ref(dev_items), stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    runner = _get_conv1d_l2norm_step_kernel(eff_target, K, DK, bool(silu), use_pdl, has_slot_ids=has_slots)
    launch_args: tuple[Any, ...] = (
        _ptr_u64(vkq_in),
        _ptr_u64(conv_w),
        _ptr_u64(conv_state),
        _ptr_u64(v_out),
        _ptr_u64(k_out),
        _ptr_u64(q_out),
        int(B),
        int(vd_val),
        int(D_conv),
        int(n_v_ctas),
        int(n_k_heads),
        int(n_kq_heads),
        1 if commit_f else 0,
        float(eps_f),
        int(total_ctas),
        int(B),
    )
    keep_t: tuple[Any, ...] = (vkq_in, conv_w, conv_state, v_out, k_out, q_out)
    if has_slots:
        launch_args = (*launch_args, _ptr_u64(state_slot_ids), int(num_slots))
        keep_t = (*keep_t, state_slot_ids)
    runner.launch(_stream_handle(eff_stream), *launch_args, keep_tensors=keep_t)
    if commit_f:
        _bump_version(conv_state)
    _bump_version(v_out)
    _bump_version(k_out)
    _bump_version(q_out)
    return v_out, k_out, q_out


def l2_normalize_strided(
    src: Any,
    dst: Any = None,
    *,
    num_heads: int,
    head_dim: int,
    col_offset: int = 0,
    eps: float = 1e-6,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """L2-normalize ``num_heads`` slices of length ``head_dim`` from ``src[..., col_offset : col_offset + H*D]``."""
    fn = "l2_normalize_strided"
    in_dt = _check_cuda_tensor("src", src, _FP32_BF16_F16, fn)
    _check_ptr_align("src", src, _elem_bytes(in_dt), fn)
    src_shape = tuple(int(v) for v in src.shape)
    if len(src_shape) < 2:
        raise ValueError(f"{fn}: src must be at least 2-D [..., src_stride], got {src_shape}")
    ss = src_shape[-1]
    M = int(math.prod(src_shape[:-1]))
    H = _require_int_dim(num_heads, "num_heads", fn)
    D = _require_int_dim(head_dim, "head_dim", fn)
    off = _require_int_dim(col_offset, "col_offset", fn)
    if H <= 0 or D <= 0:
        raise ValueError(f"{fn}: num_heads and head_dim must be >= 1, got H={H}, D={D}")
    if off < 0 or off + H * D > ss:
        raise ValueError(
            f"{fn}: slice [{off}, {off + H * D}) out of bounds for src last dim {ss}"
        )
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f < 0.0:
        raise ValueError(f"{fn}: eps must be finite and >= 0, got {eps!r}")

    dev_items: list[tuple[str, Any]] = [("src", src)]
    out_dt = in_dt
    if dst is not None:
        out_dt = _check_cuda_tensor("dst", dst, _FP32_BF16_F16, fn)
        _check_ptr_align("dst", dst, _elem_bytes(out_dt), fn)
        _check_writable("dst", dst, fn)
        if int(dst.numel()) != M * H * D:
            raise ValueError(f"{fn}: dst numel {int(dst.numel())} != M * H * D = {M * H * D}")
        dev_items.append(("dst", dst))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if dst is not None and _ranges_overlap(src, dst):
        if not (off == 0 and ss == H * D and in_dt == out_dt and _is_exact_same_buffer(src, dst)):
            raise ValueError(f"{fn}: dst must not alias or partially overlap src in memory")

    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(_pick_stream_ref(dev_items), stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if dst is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'dst' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(src, eff_stream) as foreign_ext:
            dst = alloc_like(src, (*src_shape[:-1], H, D), dtype=in_dt)
            _record_foreign_stream(dst, foreign_ext)

    if M == 0:
        return dst

    use_warp = False
    if D in _L2_WARP_DIMS:
        epl = D // 32
        in_align = min(16, epl * _elem_bytes(in_dt))
        out_align = min(16, epl * _elem_bytes(out_dt))
        if (
            (ss % epl) == 0
            and (off % epl) == 0
            and (int(src.data_ptr()) % in_align) == 0
            and (int(dst.data_ptr()) % out_align) == 0
            and (M * H) <= 0xFFFFFFFF
            and ((M * H + 7) // 8) <= _MAX_GRID_X
        ):
            use_warp = True

    sh = _stream_handle(eff_stream)
    if use_warp:
        grid_x = (M * H + 7) // 8
        _validate_grid_x(grid_x, "l2_normalize_strided_w32", fn)
        runner = _get_l2_normalize_strided_kernel(eff_target, in_dt, out_dt, D, use_pdl)
        runner.launch(
            sh,
            _ptr_u64(src),
            _ptr_u64(dst),
            int(M),
            int(H),
            int(ss),
            int(off),
            float(eps_f),
            int(grid_x),
            keep_tensors=(src, dst),
        )
    else:
        _validate_grid_x(M, "l2_normalize_strided", fn)
        if H > _MAX_GRID_Y:
            raise ValueError(f"{fn}: num_heads ({H}) exceeds CUDA gridDim.y limit {_MAX_GRID_Y}")
        runner = _get_l2_normalize_strided_kernel(eff_target, in_dt, out_dt, None, use_pdl)
        runner.launch(
            sh,
            _ptr_u64(src),
            _ptr_u64(dst),
            int(M),
            int(H),
            int(D),
            int(ss),
            int(off),
            float(eps_f),
            int(M),
            int(H),
            keep_tensors=(src, dst),
        )
    _bump_version(dst)
    return dst


def copy_col_slice(
    src: Any,
    dst: Any = None,
    *,
    col_offset: int,
    width: int,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Copy contiguous column slice ``src[..., col_offset : col_offset + width] -> dst[..., :width]``."""
    fn = "copy_col_slice"
    dt = _check_cuda_tensor("src", src, _FP32_BF16_F16, fn)
    _check_ptr_align("src", src, _elem_bytes(dt), fn)
    src_shape = tuple(int(v) for v in src.shape)
    if len(src_shape) < 2:
        raise ValueError(f"{fn}: src must be at least 2-D [..., src_stride], got {src_shape}")
    ss = src_shape[-1]
    M = int(math.prod(src_shape[:-1]))
    off = _require_int_dim(col_offset, "col_offset", fn)
    w = _require_int_dim(width, "width", fn)
    if off < 0 or w < 0 or off + w > ss:
        raise ValueError(f"{fn}: slice [{off}, {off + w}) out of bounds for src last dim {ss}")

    dev_items: list[tuple[str, Any]] = [("src", src)]
    if dst is not None:
        _check_cuda_tensor("dst", dst, (dt,), fn)
        _check_ptr_align("dst", dst, _elem_bytes(dt), fn)
        _check_writable("dst", dst, fn)
        if int(dst.numel()) != M * w:
            raise ValueError(f"{fn}: dst numel {int(dst.numel())} != M * width = {M * w}")
        dev_items.append(("dst", dst))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if dst is not None and _ranges_overlap(src, dst):
        raise ValueError(f"{fn}: dst must not alias or overlap src in memory")

    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(_pick_stream_ref(dev_items), stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if dst is None:
        if _capture.depth:
            raise CaptureError(f"{fn}: 'dst' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(src, eff_stream) as foreign_ext:
            dst = alloc_like(src, (*src_shape[:-1], w), dtype=dt)
            _record_foreign_stream(dst, foreign_ext)

    if M == 0 or w == 0:
        return dst

    grid_y = (w + 255) // 256
    _validate_grid_x(M, "copy_col_slice", fn)
    if grid_y > _MAX_GRID_Y:
        raise ValueError(f"{fn}: width ({w}) exceeds CUDA gridDim.y limit {_MAX_GRID_Y * 256}")
    runner = _get_copy_col_slice_kernel(eff_target, dt, use_pdl)
    runner.launch(
        _stream_handle(eff_stream),
        _ptr_u64(src),
        _ptr_u64(dst),
        int(M),
        int(ss),
        int(off),
        int(w),
        int(M),
        int(grid_y),
        keep_tensors=(src, dst),
    )
    _bump_version(dst)
    return dst
