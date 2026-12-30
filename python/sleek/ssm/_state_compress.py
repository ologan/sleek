# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Layer-2 CuTe-AOT symmetric INT8 recurrent state compression.

Provides ``pack_state_int8`` and ``unpack_state_int8`` for 4-D ``[num_slots, H_v, d_k, d_v]``
FP32 or BF16 recurrent state tensors with default ``scale_axis="v"`` (per-``(slot, head, dv)``
FP32 scale reducing ``max_abs`` across ``d_k``), optional ``"k"`` and ``"head"``, and optional
indirect ``slot_ids: int32[B]`` indexing (masked/OOB ``slot < 0`` or ``slot >= num_slots`` no-op).
"""
from __future__ import annotations

import ctypes
import threading
from pathlib import Path
from typing import Any

from .. import _capture, _native
from .._aot import ScalarAotLauncher, compile_cute_factory_aot, load_aot_cobject, resolve_stream_handle
from .._errors import CaptureError
from ..ptx import alloc_like, dtype_name, resolve_target, supports_pdl
from ._fwd import (
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
    _resolve_consistent_stream,
    _validate_grid_x,
    _validate_target,
)

_MAX_GRID_Y = 65535
_COMPRESS_CUTE_MOD = "sleek.ssm._state_compress_cute"
_COMPRESS_CUTE_FILE = str(Path(__file__).with_name("_state_compress_cute.py"))

_STATE_DTYPES = ("float32", "bfloat16")
_SCALE_AXES = ("v", "k", "head")

_U64 = ctypes.c_uint64
_U32 = ctypes.c_uint32
_I32 = ctypes.c_int32

_ARG_COMPRESS = (_U64,) * 3 + (_U32,) * 3 + (_I32,) * 2
_COMPRESS_EXPECTED_PARAM_TYPES = (
    "uint64_t",
    "uint64_t",
    "uint64_t",
    "uint32_t",
    "uint32_t",
    "uint32_t",
    "int32_t",
    "int32_t",
)
_ARG_COMPRESS_SLOTS = _ARG_COMPRESS + (_U32, _U64, _U32)
_COMPRESS_SLOTS_EXPECTED_PARAM_TYPES = _COMPRESS_EXPECTED_PARAM_TYPES + (
    "uint32_t",
    "uint64_t",
    "uint32_t",
)

_COMPRESS_CACHE_LOCK = threading.Lock()
_COMPRESS_CACHE: dict[tuple[Any, ...], ScalarAotLauncher] = {}

__all__ = [
    "_COMPRESS_CUTE_FILE",
    "_COMPRESS_CUTE_MOD",
    "_pack_state_int8_aot_spec",
    "_unpack_state_int8_aot_spec",
    "pack_state_int8",
    "unpack_state_int8",
]


def _device_ordinal() -> int:
    if hasattr(_native, "primary_device_ordinal"):
        return int(_native.primary_device_ordinal())
    return 0


def _norm_state_dt(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _STATE_DTYPES:
        raise TypeError(f"{fn_name}: {name} must be float32 or bfloat16, got {norm}")
    return norm


def _norm_axis(axis: Any, fn_name: str) -> str:
    if not isinstance(axis, str):
        raise TypeError(f"{fn_name}: scale_axis must be a string in {_SCALE_AXES}, got {type(axis).__name__}")
    s = axis.strip().lower()
    if s not in _SCALE_AXES:
        raise ValueError(f"{fn_name}: scale_axis must be one of {_SCALE_AXES}, got {axis!r}")
    return s


def _dt_tag(dt: str) -> str:
    return "f32" if dt == "float32" else "bf16"


def _pdl_tag(pdl: bool) -> str:
    return "" if pdl else "_nopdl"


def _ptr(t: Any) -> int:
    dp = getattr(t, "data_ptr", None)
    if dp is not None:
        return int(dp())
    cai = getattr(t, "__cuda_array_interface__", None)
    if cai is not None:
        return int(cai["data"][0])
    raise TypeError(f"Expected CUDA tensor with data_ptr(), got {type(t).__name__}")


def _check_align(name: str, t: Any, align: int, fn_name: str) -> None:
    if align > 1 and int(t.numel()) > 0 and (_ptr(t) % align) != 0:
        raise ValueError(f"{fn_name}: {name} pointer must be {align}-byte aligned")


def _scale_shape(N: int, H: int, DK: int, DV: int, axis: str) -> tuple[int, ...]:
    if axis == "v":
        return (N, H, DV)
    if axis == "k":
        return (N, H, DK)
    return (N, H)


def _grid_for_axis(NH: int, DK: int, DV: int, axis: str, fn_name: str) -> tuple[int, int]:
    _validate_grid_x(NH, fn_name, fn_name)
    if axis == "v":
        gy = (DV + 63) // 64
    elif axis == "k":
        gy = (DK + 3) // 4
    else:
        gy = 1
    if gy > _MAX_GRID_Y:
        raise ValueError(f"{fn_name}: gridDim.y ({gy}) exceeds CUDA limit {_MAX_GRID_Y}")
    return NH, gy


def _verify_cabi(cobj: Any, expected: tuple[str, ...], name: str) -> None:
    params = list(getattr(cobj, "params", ()))
    toks = [p.strip().split() for p in params if p.strip()]
    tys = tuple(" ".join(t[:-1]) if len(t) > 1 else t[0] for t in toks)
    if not tys or tys[-1] != "cudaStream_t":
        raise RuntimeError(f"Expected trailing cudaStream_t param in {name}, got {params!r}")
    got = tys[:-1]
    if got != expected:
        raise RuntimeError(
            f"CuTe AOT C-ABI mismatch for {name}: expected param types {expected!r}, got {got!r}"
        )


def _pack_state_int8_aot_spec(
    target: str,
    *,
    dtype: str = "float32",
    scale_axis: str = "v",
    has_slot_ids: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "state_compress_aot_spec('pack_int8')"
    tgt = _validate_target(target)
    st_dt = _norm_state_dt(dtype, "dtype", fn)
    axis = _norm_axis(scale_axis, fn)
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    slots_tag = "_slots" if slots_f else ""
    name = f"ssm_pack_state_int8_{_dt_tag(st_dt)}_ax{axis}{slots_tag}{_pdl_tag(use_pdl)}"
    fk: dict[str, Any] = {"dtype": st_dt, "scale_axis": axis, "pdl": use_pdl}
    if slots_f:
        fk["has_slot_ids"] = True
    spec: dict[str, Any] = {
        "mod_name": _COMPRESS_CUTE_MOD,
        "qualname": "make_pack_state_int8_kernel",
        "factory_kwargs": fk,
        "target": tgt,
        "name": name,
        "allow_spill": False,
        "mod_file": _COMPRESS_CUTE_FILE,
    }
    if cache_dir is not None:
        spec["cache_dir"] = str(cache_dir)
    return spec


def _unpack_state_int8_aot_spec(
    target: str,
    *,
    out_dtype: str = "float32",
    scale_axis: str = "v",
    has_slot_ids: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "state_compress_aot_spec('unpack_int8')"
    tgt = _validate_target(target)
    out_dt = _norm_state_dt(out_dtype, "out_dtype", fn)
    axis = _norm_axis(scale_axis, fn)
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    slots_tag = "_slots" if slots_f else ""
    name = f"ssm_unpack_state_int8_{_dt_tag(out_dt)}_ax{axis}{slots_tag}{_pdl_tag(use_pdl)}"
    fk: dict[str, Any] = {"out_dtype": out_dt, "scale_axis": axis, "pdl": use_pdl}
    if slots_f:
        fk["has_slot_ids"] = True
    spec: dict[str, Any] = {
        "mod_name": _COMPRESS_CUTE_MOD,
        "qualname": "make_unpack_state_int8_kernel",
        "factory_kwargs": fk,
        "target": tgt,
        "name": name,
        "allow_spill": False,
        "mod_file": _COMPRESS_CUTE_FILE,
    }
    if cache_dir is not None:
        spec["cache_dir"] = str(cache_dir)
    return spec


def _get_compress_launcher(
    spec: dict[str, Any],
    key: tuple[Any, ...],
    *,
    has_slot_ids: bool = False,
) -> ScalarAotLauncher:
    arg_types = _ARG_COMPRESS_SLOTS if has_slot_ids else _ARG_COMPRESS
    expected = _COMPRESS_SLOTS_EXPECTED_PARAM_TYPES if has_slot_ids else _COMPRESS_EXPECTED_PARAM_TYPES
    full_key = (_device_ordinal(), *key)
    hit = _COMPRESS_CACHE.get(full_key)
    if hit is not None:
        _verify_cabi(hit._cobj, expected, spec["name"])
        return hit
    if _capture.depth > 0:
        raise CaptureError(
            f"{spec['name']}: CuTe AOT kernel is not loaded before CUDA Graph capture; "
            "run one eager warmup call outside sleek.cuda.graph(...)"
        )
    with _COMPRESS_CACHE_LOCK:
        hit = _COMPRESS_CACHE.get(full_key)
        if hit is not None:
            _verify_cabi(hit._cobj, expected, spec["name"])
            return hit
        kw = dict(spec)
        mod_name = kw.pop("mod_name")
        qualname = kw.pop("qualname")
        art = compile_cute_factory_aot(mod_name, qualname, **kw)
        cobj = load_aot_cobject(art)
        _verify_cabi(cobj, expected, spec["name"])
        launcher = ScalarAotLauncher(cobj, arg_types, name=spec["name"])
        _COMPRESS_CACHE[full_key] = launcher
        return launcher


def pack_state_int8(
    state: Any,
    packed_out: Any = None,
    scale_out: Any = None,
    *,
    scale_axis: str = "v",
    slot_ids: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any]:
    """Quantize 4-D recurrent ``state[num_slots, H_v, d_k, d_v]`` symmetrically to ``int8`` (``[-127, 127]``).

    Args:
      state: Contiguous 4-D CUDA tensor (``float32`` or ``bfloat16``).
      packed_out: Optional pre-allocated ``int8`` tensor of shape ``(B, H_v, d_k, d_v)``
        (where ``B = len(slot_ids)`` if ``slot_ids`` is given else ``num_slots``).
      scale_out: Optional pre-allocated ``float32`` scale tensor:
        - ``scale_axis="v"`` (default): ``(B, H_v, d_v)`` reducing ``max_abs`` across ``d_k``.
        - ``scale_axis="k"``: ``(B, H_v, d_k)`` reducing ``max_abs`` across ``d_v``.
        - ``scale_axis="head"``: ``(B, H_v)`` reducing ``max_abs`` across ``(d_k, d_v)``.
      scale_axis: Reduction axis policy (``"v" | "k" | "head"``).
      slot_ids: Optional contiguous 1-D ``int32[B]`` indirect slot table into ``state``;
        entries ``< 0`` or ``>= num_slots`` are masked no-ops.
      target: Optional SM target override.
      stream: Optional CUDA stream.
      pdl: Enable Blackwell Programmatic Dependent Launch when supported.

    Returns:
      ``(packed_out, scale_out)``. Zero dynamic allocations when both outputs are supplied
      (``CUDAGraph``-capturable).
    """
    fn = "pack_state_int8"
    axis = _norm_axis(scale_axis, fn)
    st_dt = _check_cuda_tensor("state", state, _STATE_DTYPES, fn)
    _check_align("state", state, 2 if st_dt == "bfloat16" else 4, fn)
    shape = tuple(int(v) for v in state.shape)
    if len(shape) != 4:
        raise ValueError(f"{fn}: state must be 4-D [num_slots, H_v, d_k, d_v], got {shape}")
    num_slots, H, DK, DV = shape
    if num_slots <= 0 or H <= 0 or DK <= 0 or DV <= 0:
        raise ValueError(f"{fn}: all state dimensions must be >= 1, got {shape}")
    if num_slots > 0xFFFFFFFF or H > 0xFFFFFFFF or DK > 0xFFFFFFFF or DV > 0xFFFFFFFF:
        raise ValueError(f"{fn}: state dimensions exceed uint32 limit: {shape}")

    has_slots = slot_ids is not None
    read_items: list[tuple[str, Any]] = [("state", state)]
    if has_slots:
        _check_cuda_tensor("slot_ids", slot_ids, ("int32",), fn)
        _check_align("slot_ids", slot_ids, 4, fn)
        sl_shape = tuple(int(v) for v in slot_ids.shape)
        if len(sl_shape) != 1 or sl_shape[0] <= 0 or sl_shape[0] > 0xFFFFFFFF:
            raise ValueError(f"{fn}: slot_ids must be 1-D (B,) with B >= 1, got {sl_shape}")
        B = sl_shape[0]
        read_items.append(("slot_ids", slot_ids))
    else:
        B = num_slots

    NH = B * H
    if NH > 0xFFFFFFFF:
        raise ValueError(f"{fn}: B * H_v ({NH}) exceeds uint32 limit")
    pk_shape = (B, H, DK, DV)
    sc_shape = _scale_shape(B, H, DK, DV, axis)

    dev_items: list[tuple[str, Any]] = [*read_items]
    written: list[tuple[str, Any]] = []
    if packed_out is not None:
        _check_cuda_tensor("packed_out", packed_out, ("int8",), fn)
        _check_writable("packed_out", packed_out, fn)
        if tuple(int(v) for v in packed_out.shape) != pk_shape:
            raise ValueError(f"{fn}: packed_out shape {tuple(packed_out.shape)} != expected {pk_shape}")
        dev_items.append(("packed_out", packed_out))
        written.append(("packed_out", packed_out))
    if scale_out is not None:
        _check_cuda_tensor("scale_out", scale_out, ("float32",), fn)
        _check_align("scale_out", scale_out, 4, fn)
        _check_writable("scale_out", scale_out, fn)
        if tuple(int(v) for v in scale_out.shape) != sc_shape:
            raise ValueError(f"{fn}: scale_out shape {tuple(scale_out.shape)} != expected {sc_shape}")
        dev_items.append(("scale_out", scale_out))
        written.append(("scale_out", scale_out))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    for i, (wn1, wb1) in enumerate(written):
        for rn, rb in read_items:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")
        for wn2, wb2 in written[i + 1 :]:
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")

    grid_x, grid_y = _grid_for_axis(NH, DK, DV, axis, fn)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if (packed_out is None or scale_out is None) and _capture.depth > 0:
        raise CaptureError(f"{fn}: 'packed_out' and 'scale_out' must be pre-allocated during CUDA Graph capture")

    spec = _pack_state_int8_aot_spec(
        eff_target, dtype=st_dt, scale_axis=axis, has_slot_ids=has_slots, pdl=use_pdl
    )
    key = ("pack_int8", eff_target, st_dt, axis, use_pdl) + ((True,) if has_slots else ())
    launcher = _get_compress_launcher(spec, key, has_slot_ids=has_slots)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if packed_out is None:
            packed_out = alloc_like(stream_ref, pk_shape, dtype="int8")
        if scale_out is None:
            scale_out = alloc_like(stream_ref, sc_shape, dtype="float32")
        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        args: tuple[Any, ...] = (
            _ptr(state), _ptr(packed_out), _ptr(scale_out), NH, DK, DV, grid_x, grid_y
        )
        keep_t: tuple[Any, ...] = (state, packed_out, scale_out)
        if has_slots:
            args = (*args, H, _ptr(slot_ids), num_slots)
            keep_t = (*keep_t, slot_ids)
        launcher.launch(stream_h, *args, keep_tensors=keep_t)
        _bump_version(packed_out)
        _bump_version(scale_out)
        if foreign_ext is not None:
            for t in keep_t:
                _record_foreign_stream(t, foreign_ext)
    return packed_out, scale_out


def unpack_state_int8(
    packed: Any,
    scale: Any,
    state_out: Any = None,
    *,
    scale_axis: str = "v",
    slot_ids: Any = None,
    out_dtype: str | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Dequantize 4-D symmetric ``int8`` ``packed[B, H_v, d_k, d_v]`` back to ``float32`` or ``bfloat16``.

    Args:
      packed: Contiguous 4-D ``int8`` CUDA tensor.
      scale: Contiguous ``float32`` scale tensor matching ``scale_axis``.
      state_out: Optional pre-allocated ``float32`` or ``bfloat16`` output tensor of shape
        ``(num_slots, H_v, d_k, d_v)`` (required when ``slot_ids`` is given).
      scale_axis: Reduction axis policy (``"v" | "k" | "head"``; default ``"v"``).
      slot_ids: Optional contiguous 1-D ``int32[B]`` indirect destination slot table into
        ``state_out``; entries ``< 0`` or ``>= num_slots`` are masked no-ops. Active slot IDs
        in a single call must be distinct.
      out_dtype: Output dtype (``"float32"`` or ``"bfloat16"``); defaults to ``state_out.dtype`` if
        provided, else ``"float32"``.
      target: Optional SM target override.
      stream: Optional CUDA stream.
      pdl: Enable Blackwell Programmatic Dependent Launch when supported.

    Returns:
      ``state_out``. Zero dynamic allocations when ``state_out`` is supplied (``CUDAGraph``-capturable).
    """
    fn = "unpack_state_int8"
    axis = _norm_axis(scale_axis, fn)
    _check_cuda_tensor("packed", packed, ("int8",), fn)
    _check_cuda_tensor("scale", scale, ("float32",), fn)
    _check_align("scale", scale, 4, fn)
    pk_shape = tuple(int(v) for v in packed.shape)
    if len(pk_shape) != 4:
        raise ValueError(f"{fn}: packed must be 4-D [B, H_v, d_k, d_v], got {pk_shape}")
    B, H, DK, DV = pk_shape
    if B <= 0 or H <= 0 or DK <= 0 or DV <= 0:
        raise ValueError(f"{fn}: all packed dimensions must be >= 1, got {pk_shape}")
    NH = B * H
    if NH > 0xFFFFFFFF or H > 0xFFFFFFFF or DK > 0xFFFFFFFF or DV > 0xFFFFFFFF:
        raise ValueError(f"{fn}: packed dimensions exceed uint32 limit: {pk_shape}")
    sc_shape = _scale_shape(B, H, DK, DV, axis)
    if tuple(int(v) for v in scale.shape) != sc_shape:
        raise ValueError(f"{fn}: scale shape {tuple(scale.shape)} != expected {sc_shape} for scale_axis={axis!r}")

    has_slots = slot_ids is not None
    read_items: list[tuple[str, Any]] = [("packed", packed), ("scale", scale)]
    if has_slots:
        if state_out is None:
            raise ValueError(f"{fn}: state_out is required when slot_ids is provided")
        _check_cuda_tensor("slot_ids", slot_ids, ("int32",), fn)
        _check_align("slot_ids", slot_ids, 4, fn)
        if tuple(int(v) for v in slot_ids.shape) != (B,):
            raise ValueError(f"{fn}: slot_ids must be 1-D ({B},), got {tuple(slot_ids.shape)}")
        read_items.append(("slot_ids", slot_ids))

    dev_items: list[tuple[str, Any]] = [*read_items]
    num_slots = B
    if state_out is not None:
        got_out_dt = _check_cuda_tensor("state_out", state_out, _STATE_DTYPES, fn)
        if out_dtype is not None:
            want_out_dt = _norm_state_dt(out_dtype, "out_dtype", fn)
            if got_out_dt != want_out_dt:
                raise TypeError(f"{fn}: state_out dtype ({got_out_dt}) != out_dtype ({want_out_dt})")
        eff_out_dt = got_out_dt
        _check_align("state_out", state_out, 2 if eff_out_dt == "bfloat16" else 4, fn)
        _check_writable("state_out", state_out, fn)
        out_shape = tuple(int(v) for v in state_out.shape)
        if has_slots:
            if len(out_shape) != 4 or out_shape[1:] != (H, DK, DV) or out_shape[0] <= 0 or out_shape[0] > 0xFFFFFFFF:
                raise ValueError(
                    f"{fn}: with slot_ids, state_out shape {out_shape} must be (num_slots, {H}, {DK}, {DV}) "
                    "with 1 <= num_slots <= 2**32-1"
                )
            num_slots = out_shape[0]
        elif out_shape != pk_shape:
            raise ValueError(f"{fn}: state_out shape {out_shape} != expected {pk_shape}")
        dev_items.append(("state_out", state_out))
    else:
        eff_out_dt = "float32" if out_dtype is None else _norm_state_dt(out_dtype, "out_dtype", fn)

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if state_out is not None:
        for rn, rb in read_items:
            if _ranges_overlap(state_out, rb):
                raise ValueError(f"{fn}: state_out must not alias or overlap {rn} in memory")

    grid_x, grid_y = _grid_for_axis(NH, DK, DV, axis, fn)
    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if state_out is None and _capture.depth > 0:
        raise CaptureError(f"{fn}: 'state_out' must be pre-allocated during CUDA Graph capture")

    spec = _unpack_state_int8_aot_spec(
        eff_target, out_dtype=eff_out_dt, scale_axis=axis, has_slot_ids=has_slots, pdl=use_pdl
    )
    key = ("unpack_int8", eff_target, eff_out_dt, axis, use_pdl) + ((True,) if has_slots else ())
    launcher = _get_compress_launcher(spec, key, has_slot_ids=has_slots)

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if state_out is None:
            state_out = alloc_like(stream_ref, pk_shape, dtype=eff_out_dt)
        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        args: tuple[Any, ...] = (
            _ptr(packed), _ptr(scale), _ptr(state_out), NH, DK, DV, grid_x, grid_y
        )
        keep_t: tuple[Any, ...] = (packed, scale, state_out)
        if has_slots:
            args = (*args, H, _ptr(slot_ids), num_slots)
            keep_t = (*keep_t, slot_ids)
        launcher.launch(stream_h, *args, keep_tensors=keep_t)
        _bump_version(state_out)
        if foreign_ext is not None:
            for t in keep_t:
                _record_foreign_stream(t, foreign_ext)
    return state_out
