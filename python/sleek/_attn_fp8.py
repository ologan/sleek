# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-5 runtime launchers for CuTe AOT Blackwell FP8 (``E4M3``) attention (``sm_10x`` & ``sm_12x``)."""
from __future__ import annotations

import ctypes
import math
import threading
from collections.abc import Sequence
from typing import Any

from . import _capture, _native
from ._errors import CaptureError
from ._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from .dsl._core.base import EmitError, Where
from .ptx import (
    alloc_like,
    dtype_name,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "launch_fp8_attn_sm12x",
    "launch_fp8_attn_tcgen05",
    "precompile_fp8_attn_kernels",
    "resolve_fp8_scale_arg",
]


def resolve_fp8_scale_arg(
    scale_obj: Any,
    *,
    name: str,
    B: int,
    H: int,
    D: int = 1,
    n_kv_blk: int = 1,
    granularity: str = "per_head",
    causal: bool = False,
    allow_causal_scale_leak: bool = False,
) -> tuple[Any, float, int, int]:
    """Normalize a Q/K/V FP8 scale argument into ``(ptr_arg, scalar_mult, b_stride, h_stride)`` (zero-copy)."""
    if scale_obj is None:
        return ("u64", 0), 1.0, 0, 0
    if isinstance(scale_obj, (int, float)) and not isinstance(scale_obj, bool):
        sc_f = float(scale_obj)
        if (
            name == "v_scale"
            and sc_f != 1.0
            and bool(causal)
            and granularity in ("per_channel", "per_block")
            and not bool(allow_causal_scale_leak)
        ):
            raise EmitError(
                "E-ATTN-CAUSAL-SCALE-LEAK",
                f"causal FP8 attention with v_scale_granularity={granularity!r} refuses non-1.0 scalar "
                f"v_scale={sc_f!r}: a single scalar acts as a shared per-tensor V scale across future keys",
                Where.here(),
                "pass a proper per-channel/per-block CUDA float32 v_scale tensor, use v_scale=None/1.0, "
                "set causal=False, or explicitly opt in with allow_causal_scale_leak=True "
                "(OPT_CONTRACT('attn_fp8_shared_v_scale'))",
            )
        return ("u64", 0), sc_f, 0, 0
    if not getattr(scale_obj, "is_cuda", False):
        raise TypeError(f"{name} must be None, float, or a CUDA float32 tensor, got {type(scale_obj).__name__}")
    if dtype_name(scale_obj) != "float32":
        raise TypeError(f"{name} must have dtype float32, got {dtype_name(scale_obj)}")
    if hasattr(scale_obj, "is_contiguous") and not scale_obj.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    shp = tuple(int(x) for x in scale_obj.shape)
    if granularity == "per_tensor":
        if shp in ((), (1,), (1, 1), (1, 1, 1), (1, 1, 1, 1)):
            return scale_obj, 1.0, 0, 0
        raise ValueError(f"{name} (per_tensor) expects shape (1,), got {shp}")
    if granularity == "per_head":
        if shp in ((), (1,)):
            return scale_obj, 1.0, 0, 0
        if shp == (H,):
            return scale_obj, 1.0, 0, 1
        if shp in ((B, H), (B, H, 1), (B, H, 1, 1)):
            return scale_obj, 1.0, H, 1
        raise ValueError(f"{name} (per_head) expects shape (1,), ({H},), or ({B}, {H}), got {shp}")
    if granularity == "per_channel":
        if shp == (D,):
            return scale_obj, 1.0, 0, 0
        if shp == (H, D):
            return scale_obj, 1.0, 0, D
        if shp in ((B, H, D), (B, H, 1, D)):
            return scale_obj, 1.0, H * D, D
        raise ValueError(f"{name} (per_channel) expects shape ({D},), ({H}, {D}), or ({B}, {H}, {D}), got {shp}")
    if granularity == "per_block":
        if shp == (H, n_kv_blk):
            return scale_obj, 1.0, 0, n_kv_blk
        if shp == (B, H, n_kv_blk):
            return scale_obj, 1.0, H * n_kv_blk, n_kv_blk
        raise ValueError(
            f"{name} (per_block) expects shape ({H}, {n_kv_blk}) or ({B}, {H}, {n_kv_blk}), got {shp}"
        )
    raise ValueError(f"unsupported scale granularity={granularity!r}")


class _Tcgen05AttnTensorStruct(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("dynamic_shapes", ctypes.c_int32 * 2),
        ("dynamic_strides", ctypes.c_int64 * 2),
    ]


_TCGEN05_SCALAR_TYPES = (
    ctypes.c_int64,   # o_ptr
    ctypes.c_int64,   # lse_ptr
    ctypes.c_int64,   # q_scale_ptr
    ctypes.c_int64,   # k_scale_ptr
    ctypes.c_int64,   # v_scale_ptr
    ctypes.c_int64,   # v_bf16_ptr
    ctypes.c_int32,   # T
    ctypes.c_int32,   # TKV
    ctypes.c_int32,   # Hq
    ctypes.c_int32,   # Hkv
    ctypes.c_int32,   # gqa_group
    ctypes.c_int32,   # q_offset
    ctypes.c_float,   # sm_scale
    ctypes.c_float,   # v_scale_scalar
    ctypes.c_int32,   # qs_bs
    ctypes.c_int32,   # qs_hs
    ctypes.c_int32,   # ks_bs
    ctypes.c_int32,   # ks_hs
    ctypes.c_int32,   # vs_bs
    ctypes.c_int32,   # vs_hs
    ctypes.c_int32,   # n_q_tiles
    ctypes.c_int32,   # B
)


class _Tcgen05AttnLauncher:
    """Thread-safe zero-allocation C-ABI launcher for SM10x ``tcgen05`` FP8 attention ``_CObject``."""

    __slots__ = ("_cobj", "_entry", "_n_args", "_name", "_tls", "_pdl_safe", "_pdl_reason")

    def __init__(self, cobj: Any, *, name: str) -> None:
        self._cobj = cobj
        self._entry = cobj.entry
        self._n_args = 3 + len(_TCGEN05_SCALAR_TYPES) + 2
        self._name = str(name)
        self._tls = threading.local()
        self._pdl_safe, self._pdl_reason = _capture.pdl_verdict_for_cobject(cobj)

    def _slots(self):
        tls = self._tls
        st = getattr(tls, "state", None)
        if st is None:
            tq = _Tcgen05AttnTensorStruct()
            tk = _Tcgen05AttnTensorStruct()
            tv = _Tcgen05AttnTensorStruct()
            scalars = [ct(0) for ct in _TCGEN05_SCALAR_TYPES]
            stream_slot = ctypes.c_void_p(0)
            ret_slot = ctypes.c_int32(0)
            ptrs = [
                ctypes.addressof(tq),
                ctypes.addressof(tk),
                ctypes.addressof(tv),
                *(ctypes.addressof(s) for s in scalars),
                ctypes.addressof(stream_slot),
                ctypes.addressof(ret_slot),
            ]
            arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
            st = (tq, tk, tv, scalars, stream_slot, ret_slot, arr, ctypes.addressof(arr))
            tls.state = st
        return st

    def launch(
        self,
        stream_handle: int | None,
        *,
        q_ptr: int,
        q_shapes: tuple[int, int],
        q_strides: tuple[int, int],
        k_ptr: int,
        k_shapes: tuple[int, int],
        k_strides: tuple[int, int],
        v_ptr: int,
        v_shapes: tuple[int, int],
        v_strides: tuple[int, int],
        scalars: tuple[Any, ...],
    ) -> None:
        tq, tk, tv, sc_slots, stream_slot, ret_slot, _arr, arr_addr = self._slots()
        tq.data = int(q_ptr)
        tq.dynamic_shapes[0], tq.dynamic_shapes[1] = int(q_shapes[0]), int(q_shapes[1])
        tq.dynamic_strides[0], tq.dynamic_strides[1] = int(q_strides[0]), int(q_strides[1])
        tk.data = int(k_ptr)
        tk.dynamic_shapes[0], tk.dynamic_shapes[1] = int(k_shapes[0]), int(k_shapes[1])
        tk.dynamic_strides[0], tk.dynamic_strides[1] = int(k_strides[0]), int(k_strides[1])
        tv.data = int(v_ptr)
        tv.dynamic_shapes[0], tv.dynamic_shapes[1] = int(v_shapes[0]), int(v_shapes[1])
        tv.dynamic_strides[0], tv.dynamic_strides[1] = int(v_strides[0]), int(v_strides[1])
        for slot, val in zip(sc_slots, scalars, strict=True):
            slot.value = val
        st_h = int(stream_handle) if stream_handle else 0
        stream_slot.value = st_h
        ret_slot.value = 0
        self._entry(arr_addr, self._n_args)
        rc = int(ret_slot.value)
        if rc:
            raise RuntimeError(f"{self._name}: CuTe AOT launch failed (cudaError {rc})")
        if _capture.depth > 0:
            _capture.record_kernel_launch(
                self._name,
                pdl_safe=getattr(self, "_pdl_safe", False),
                reason=getattr(self, "_pdl_reason", "no pdl_lint metadata"),
                stream_handle=st_h,
            )


_LAUNCHER_LOCK = threading.Lock()
_SM10X_LAUNCHERS: dict[tuple[Any, ...], _Tcgen05AttnLauncher] = {}


def _capture_keep_args(*objs: Any) -> None:
    if _capture.depth > 0:
        live = tuple(
            o for o in objs if o is not None and not isinstance(o, (tuple, int, float, str, bool))
        )
        if live:
            _capture.keep(*live)


def _get_fp8_tcgen05_launcher(
    target: str,
    *,
    head_dim: int,
    causal: bool,
    batched: bool,
    kv_stages: int,
    v_scale_granularity: str,
    bf16_diagonal_band: bool,
) -> _Tcgen05AttnLauncher:
    from ._aot import load_aot_cobject
    from .dsl._core.emit.sm10x.attn.fp8 import validate_fp8_attn_tcgen05
    from .dsl._device._fp8_attn_sm10x_cute import fp8_attn_tcgen05_aot_artifact

    eff_target, bd, stages, use_diag = validate_fp8_attn_tcgen05(
        "" if target is None else target,
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        kv_stages=kv_stages,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
    )
    ckey = (eff_target, bd, bool(causal), bool(batched), stages, str(v_scale_granularity), use_diag)
    cached = _SM10X_LAUNCHERS.get(ckey)
    if cached is not None:
        return cached
    if _capture.depth > 0:
        raise CaptureError(
            "launch_fp8_attn_tcgen05: cannot compile/load FP8 attention kernel during CUDA Graph capture; "
            "warm up eagerly before capture"
        )
    with _LAUNCHER_LOCK:
        cached = _SM10X_LAUNCHERS.get(ckey)
        if cached is not None:
            return cached
        if _capture.depth > 0:
            raise CaptureError(
                "launch_fp8_attn_tcgen05: cannot compile/load FP8 attention kernel during CUDA Graph capture; "
                "warm up eagerly before capture"
            )
        art = fp8_attn_tcgen05_aot_artifact(
            eff_target,
            head_dim=bd,
            causal=causal,
            batched=batched,
            kv_stages=stages,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=use_diag,
        )
        cobj = load_aot_cobject(art)
        launcher = _Tcgen05AttnLauncher(cobj, name=art.name)
        _SM10X_LAUNCHERS[ckey] = launcher
        return launcher


def _is_cuda_tensor(obj: Any) -> bool:
    return obj is not None and not (isinstance(obj, tuple) and len(obj) == 2) and hasattr(obj, "data_ptr")


def _validate_fp8_devices_and_aliasing(
    *,
    q: Any,
    k: Any,
    v: Any,
    out_t: Any,
    lse_t: Any,
    qs_arg: Any,
    ks_arg: Any,
    vs_arg: Any,
    vbf_arg: Any,
    fn_name: str,
) -> None:
    """Enforce single primary CUDA device and non-overlapping output buffers."""
    read_items: list[tuple[str, Any]] = [("q", q), ("k", k), ("v", v)]
    for nm, arg in (("q_scale", qs_arg), ("k_scale", ks_arg), ("v_scale", vs_arg), ("v_bf16", vbf_arg)):
        if _is_cuda_tensor(arg):
            read_items.append((nm, arg))
    write_items: list[tuple[str, Any]] = [("out", out_t)]
    if lse_t is not None:
        write_items.append(("lse", lse_t))

    dev_idx = _check_same_cuda_device(read_items + write_items, fn_name)
    _check_primary_cuda_device(dev_idx, fn_name)

    if lse_t is not None and _ranges_overlap(out_t, lse_t):
        raise ValueError(f"{fn_name}: out and lse buffers must not overlap")
    for w_nm, w_t in write_items:
        for r_nm, r_t in read_items:
            if _ranges_overlap(w_t, r_t):
                raise ValueError(f"{fn_name}: {w_nm} must not overlap input {r_nm}")


def _validate_fp8_alignment(
    *,
    q: Any,
    k: Any,
    v: Any,
    out_t: Any,
    lse_t: Any,
    vs_arg: Any,
    vbf_arg: Any,
    v_scale_granularity: str,
    vbf_align: int,
    fn_name: str,
) -> None:
    """Enforce base-pointer alignment for vector/TMA/cp.async loads and stores."""
    for nm, t in (("q", q), ("k", k), ("v", v)):
        ptr = _ptr_i64(t)
        if (ptr % 16) != 0:
            raise ValueError(f"{fn_name}: {nm} data_ptr {ptr:#x} must be 16-byte aligned")
    out_ptr = _ptr_i64(out_t)
    if (out_ptr % 4) != 0:
        raise ValueError(f"{fn_name}: out data_ptr {out_ptr:#x} must be 4-byte aligned")
    if lse_t is not None:
        lse_ptr = _ptr_i64(lse_t)
        if (lse_ptr % 4) != 0:
            raise ValueError(f"{fn_name}: lse data_ptr {lse_ptr:#x} must be 4-byte aligned")
    if _is_cuda_tensor(vs_arg) and v_scale_granularity == "per_channel":
        vs_ptr = _ptr_i64(vs_arg)
        if (vs_ptr % 8) != 0:
            raise ValueError(f"{fn_name}: per_channel v_scale data_ptr {vs_ptr:#x} must be 8-byte aligned")
    if _is_cuda_tensor(vbf_arg) and vbf_align > 1:
        vbf_ptr = _ptr_i64(vbf_arg)
        if (vbf_ptr % vbf_align) != 0:
            raise ValueError(f"{fn_name}: v_bf16 data_ptr {vbf_ptr:#x} must be {vbf_align}-byte aligned")


def _prepare_fp8_attn_io(
    q: Any,
    k: Any,
    v: Any,
    *,
    out: Any,
    lse: Any,
    return_lse: bool,
    bf16_diagonal_band: bool,
    causal: bool,
    v_bf16: Any,
    fn_name: str,
    alloc_ref: Any = None,
    validate_fn: Any = None,
) -> tuple[bool, int, int, int, int, int, int, Any, Any, Any, bool]:
    """Validate FP8 attention layouts, contiguity, dtypes, and pre-allocate/validate ``out`` & ``lse``."""
    ndim = len(q.shape)
    if ndim not in (3, 4) or len(k.shape) != ndim or len(v.shape) != ndim:
        raise ValueError(
            f"{fn_name}: expects matching 4-D (B, H, T, D) or 3-D (T, H, D) q/k/v tensors, "
            f"got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    q_shp = tuple(int(x) for x in q.shape)
    k_shp = tuple(int(x) for x in k.shape)
    v_shp = tuple(int(x) for x in v.shape)
    if k_shp != v_shp:
        raise ValueError(f"{fn_name}: k and v shapes must match, got k={k_shp}, v={v_shp}")

    batched = ndim == 4
    if batched:
        B, Hq, T, D = q_shp
        Bk, Hkv, TKV, Dk = k_shp
        if B != Bk:
            raise ValueError(f"{fn_name}: batch mismatch q={q_shp} vs k={k_shp}")
        if D != Dk:
            raise ValueError(f"{fn_name}: head_dim mismatch q={q_shp} vs k={k_shp}")
        out_shape: tuple[int, ...] = (B, Hq, T, D)
        lse_shape: tuple[int, ...] = (B, Hq, T)
    else:
        B = 1
        T, Hq, D = q_shp
        TKV, Hkv, Dk = k_shp
        if D != Dk:
            raise ValueError(f"{fn_name}: head_dim mismatch q={q_shp} vs k={k_shp}")
        out_shape = (T, Hq, D)
        lse_shape = (T, Hq)

    if B < 0 or T < 0 or TKV < 0:
        raise ValueError(f"{fn_name}: negative dimension in B={B}, T={T}, TKV={TKV}")
    if Hq <= 0 or Hkv <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"{fn_name}: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    for nm, tens in (("q", q), ("k", k), ("v", v)):
        if not getattr(tens, "is_cuda", False):
            raise TypeError(f"{fn_name}: {nm} must live on CUDA")
        if dtype_name(tens) != "float8_e4m3fn":
            raise TypeError(f"{fn_name}: {nm} must have dtype float8_e4m3fn, got {dtype_name(tens)}")
        if hasattr(tens, "is_contiguous") and not tens.is_contiguous():
            raise ValueError(f"{fn_name}: {nm} must be contiguous")

    use_diag = bool(bf16_diagonal_band and causal)
    if use_diag:
        if v_bf16 is None:
            raise ValueError(f"{fn_name}: bf16_diagonal_band=True requires v_bf16 tensor")
        if not getattr(v_bf16, "is_cuda", False):
            raise TypeError(f"{fn_name}: v_bf16 must live on CUDA")
        if tuple(int(x) for x in v_bf16.shape) != v_shp:
            raise ValueError(f"{fn_name}: v_bf16 shape {tuple(v_bf16.shape)} != v shape {v_shp}")
        if dtype_name(v_bf16) != "bfloat16":
            raise TypeError(f"{fn_name}: v_bf16 must have dtype bfloat16, got {dtype_name(v_bf16)}")
        if hasattr(v_bf16, "is_contiguous") and not v_bf16.is_contiguous():
            raise ValueError(f"{fn_name}: v_bf16 must be contiguous")

    if validate_fn is not None:
        validate_fn(batched, B, Hq, Hkv, T, TKV, D, use_diag)

    eff_alloc_ref = q if alloc_ref is None else alloc_ref
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn_name}: 'out' must be pre-allocated during CUDA Graph capture")
        out_t = alloc_like(eff_alloc_ref, out_shape, dtype="bfloat16")
    else:
        if not getattr(out, "is_cuda", False):
            raise TypeError(f"{fn_name}: out must live on CUDA")
        if tuple(int(x) for x in out.shape) != out_shape:
            raise ValueError(f"{fn_name}: out shape {tuple(out.shape)} != expected {out_shape}")
        if dtype_name(out) != "bfloat16":
            raise TypeError(f"{fn_name}: out must have dtype bfloat16, got {dtype_name(out)}")
        if hasattr(out, "is_contiguous") and not out.is_contiguous():
            raise ValueError(f"{fn_name}: out must be contiguous")
        _check_writable("out", out, fn_name)
        out_t = out

    if return_lse:
        if lse is None:
            if _capture.depth > 0:
                raise CaptureError(
                    f"{fn_name}: 'lse' must be pre-allocated when return_lse=True during CUDA Graph capture"
                )
            lse_t = alloc_like(eff_alloc_ref, lse_shape, dtype="float32")
        else:
            if not getattr(lse, "is_cuda", False):
                raise TypeError(f"{fn_name}: lse must live on CUDA")
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"{fn_name}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            if dtype_name(lse) != "float32":
                raise TypeError(f"{fn_name}: lse must have dtype float32, got {dtype_name(lse)}")
            if hasattr(lse, "is_contiguous") and not lse.is_contiguous():
                raise ValueError(f"{fn_name}: lse must be contiguous")
            _check_writable("lse", lse, fn_name)
            lse_t = lse
        lse_arg: Any = lse_t
    elif lse is not None:
        if not getattr(lse, "is_cuda", False):
            raise TypeError(f"{fn_name}: lse must live on CUDA")
        if tuple(int(x) for x in lse.shape) != lse_shape:
            raise ValueError(f"{fn_name}: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        if dtype_name(lse) != "float32":
            raise TypeError(f"{fn_name}: lse must have dtype float32, got {dtype_name(lse)}")
        if hasattr(lse, "is_contiguous") and not lse.is_contiguous():
            raise ValueError(f"{fn_name}: lse must be contiguous")
        _check_writable("lse", lse, fn_name)
        lse_t = lse
        lse_arg = lse_t
    else:
        lse_t = None
        lse_arg = ("u64", 0)

    return batched, B, Hq, Hkv, T, TKV, D, out_t, lse_t, lse_arg, use_diag


def launch_fp8_attn_tcgen05(
    q: Any,
    k: Any,
    v: Any,
    *,
    q_scale: Any = None,
    k_scale: Any = None,
    v_scale: Any = None,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    v_bf16: Any = None,
    allow_causal_scale_leak: bool = False,
    causal: bool = True,
    scale: float | None = None,
    q_offset: int = 0,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    kv_stages: int = 2,
    target: str | None = None,
    stream: Any = None,
):
    """Launch CuTe AOT ``sm_100*``/``sm_103*``/``sm_107*`` FP8 (``E4M3``) ``tcgen05`` attention forward."""
    from ._aot import resolve_stream_handle
    from .dsl._core.emit.sm10x.attn.fp8 import validate_fp8_attn_tcgen05

    eff_target = (
        str(resolve_target(None, fallback="sm_100f") or "sm_100f").strip().lower()
        if target is None
        else str(target).strip().lower()
    )
    req_diag = bool(bf16_diagonal_band and causal)
    stream_ref = _pick_stream_ref([
        ("q", q),
        ("k", k),
        ("v", v),
        ("out", out),
        ("lse", lse),
        ("q_scale", q_scale if hasattr(q_scale, "data_ptr") else None),
        ("k_scale", k_scale if hasattr(k_scale, "data_ptr") else None),
        ("v_scale", v_scale if hasattr(v_scale, "data_ptr") else None),
        ("v_bf16", v_bf16 if req_diag else None),
    ])
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    validated: dict[str, Any] = {}

    def _validate_tcgen05(batched_v, B_v, Hq_v, Hkv_v, T_v, TKV_v, D_v, use_diag_v):
        t_norm, _bd, st_norm, _ud = validate_fp8_attn_tcgen05(
            eff_target,
            head_dim=D_v,
            causal=causal,
            batched=batched_v,
            kv_stages=kv_stages,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=use_diag_v,
        )
        n_kv_blk = (TKV_v + 127) // 128
        validated["target"] = t_norm
        validated["kv_stages"] = st_norm
        validated["qs"] = resolve_fp8_scale_arg(q_scale, name="q_scale", B=B_v, H=Hq_v, granularity="per_head")
        validated["ks"] = resolve_fp8_scale_arg(k_scale, name="k_scale", B=B_v, H=Hkv_v, granularity="per_head")
        validated["vs"] = resolve_fp8_scale_arg(
            v_scale,
            name="v_scale",
            B=B_v,
            H=Hkv_v,
            D=D_v,
            n_kv_blk=max(1, n_kv_blk),
            granularity=v_scale_granularity,
            causal=causal,
            allow_causal_scale_leak=allow_causal_scale_leak,
        )

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        batched, B, Hq, Hkv, T, TKV, D, out_t, lse_t, lse_arg, use_diag = _prepare_fp8_attn_io(
            q,
            k,
            v,
            out=out,
            lse=lse,
            return_lse=return_lse,
            bf16_diagonal_band=bf16_diagonal_band,
            causal=causal,
            v_bf16=v_bf16,
            fn_name="launch_fp8_attn_tcgen05",
            alloc_ref=stream_ref,
            validate_fn=_validate_tcgen05,
        )

        eff_target = validated["target"]
        eff_kv_stages = validated["kv_stages"]
        qs_arg, qs_sc, qs_bs, qs_hs = validated["qs"]
        ks_arg, ks_sc, ks_bs, ks_hs = validated["ks"]
        vs_arg, vs_sc, vs_bs, vs_hs = validated["vs"]
        vbf_arg: Any = v_bf16 if (use_diag and v_bf16 is not None) else ("u64", 0)

        _validate_fp8_devices_and_aliasing(
            q=q,
            k=k,
            v=v,
            out_t=out_t,
            lse_t=lse_t,
            qs_arg=qs_arg,
            ks_arg=ks_arg,
            vs_arg=vs_arg,
            vbf_arg=vbf_arg,
            fn_name="launch_fp8_attn_tcgen05",
        )

        if B == 0 or T == 0 or TKV == 0:
            if B > 0 and T > 0:
                stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
                _capture_keep_args(out_t, lse_t)
                _native.memset(_ptr_i64(out_t), 0, 2, B * Hq * T * D, stream_h)
                _bump_version(out_t)
                if lse_t is not None:
                    _native.memset(_ptr_i64(lse_t), 0xFF800000, 4, B * Hq * T, stream_h)
                    _bump_version(lse_t)
            if foreign_ext is not None:
                _record_foreign_stream(out_t, foreign_ext)
                _record_foreign_stream(lse_t, foreign_ext)
            return (out_t, lse_t) if return_lse else out_t

        _validate_fp8_alignment(
            q=q,
            k=k,
            v=v,
            out_t=out_t,
            lse_t=lse_t,
            vs_arg=vs_arg,
            vbf_arg=vbf_arg,
            v_scale_granularity=v_scale_granularity,
            vbf_align=8,
            fn_name="launch_fp8_attn_tcgen05",
        )

        eff_scale = ((1.0 / math.sqrt(float(D))) if scale is None else float(scale)) * qs_sc * ks_sc
        launcher = _get_fp8_tcgen05_launcher(
            eff_target,
            head_dim=D,
            causal=causal,
            batched=batched,
            kv_stages=eff_kv_stages,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
        )
        n_q_tiles = (T + 127) // 128
        if n_q_tiles > 0:
            stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
            if batched:
                q_shapes = (T, B * Hq)
                q_strides = (D, T * D)
                k_shapes = (TKV, B * Hkv)
                k_strides = (D, TKV * D)
            else:
                q_shapes = (T, Hq)
                q_strides = (Hq * D, D)
                k_shapes = (TKV, Hkv)
                k_strides = (Hkv * D, D)
            _capture_keep_args(launcher._cobj, q, k, v, out_t, lse_t, qs_arg, ks_arg, vs_arg, vbf_arg)
            launcher.launch(
                stream_h,
                q_ptr=_ptr_i64(q),
                q_shapes=q_shapes,
                q_strides=q_strides,
                k_ptr=_ptr_i64(k),
                k_shapes=k_shapes,
                k_strides=k_strides,
                v_ptr=_ptr_i64(v),
                v_shapes=k_shapes,
                v_strides=k_strides,
                scalars=(
                    _ptr_i64(out_t),
                    _ptr_i64(lse_arg),
                    _ptr_i64(qs_arg),
                    _ptr_i64(ks_arg),
                    _ptr_i64(vs_arg),
                    _ptr_i64(vbf_arg),
                    T,
                    TKV,
                    Hq,
                    Hkv,
                    Hq // Hkv,
                    int(q_offset),
                    float(eff_scale),
                    float(vs_sc),
                    int(qs_bs),
                    int(qs_hs),
                    int(ks_bs),
                    int(ks_hs),
                    int(vs_bs),
                    int(vs_hs),
                    n_q_tiles,
                    B,
                ),
            )
            _bump_version(out_t)
            if lse_t is not None:
                _bump_version(lse_t)
            if foreign_ext is not None:
                for t in (q, k, v, out_t, lse_t, qs_arg, ks_arg, vs_arg, vbf_arg):
                    _record_foreign_stream(t, foreign_ext)
    return (out_t, lse_t) if return_lse else out_t


def precompile_fp8_attn_kernels(
    target: str | None = None,
    *,
    backend: str = "auto",
    head_dims: tuple[int, ...] = (128,),
    causal_modes: tuple[bool, ...] = (True,),
    batched_modes: tuple[bool, ...] = (True,),
    v_scale_granularities: tuple[str, ...] = ("per_channel",),
    bf16_diagonal_bands: tuple[bool, ...] = (False,),
    kv_stages: int | Sequence[int] = 2,
    cache_dir: Any = None,
    max_workers: int | None = None,
) -> list[Any]:
    """Parallel CPU AOT warmup of Blackwell FP8 attention kernels for offline/remote execution."""
    from .dsl._device.fp8_cute import precompile_fp8_attention_kernels

    return precompile_fp8_attention_kernels(
        target,
        backend=backend,
        head_dims=head_dims,
        causal_modes=causal_modes,
        batched_modes=batched_modes,
        v_scale_granularities=v_scale_granularities,
        bf16_diagonal_bands=bf16_diagonal_bands,
        kv_stages=kv_stages,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )


def _ptr_i64(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, tuple) and len(obj) == 2 and obj[0] == "u64":
        return int(obj[1])
    if isinstance(obj, int):
        return int(obj)
    dp = getattr(obj, "data_ptr", None)
    if callable(dp):
        return int(dp())
    cai = getattr(obj, "__cuda_array_interface__", None)
    if cai is not None:
        return int(cai["data"][0])
    raise TypeError(f"cannot extract CUDA device pointer from {type(obj).__name__}")


_SM12X_LAUNCHERS: dict[tuple[Any, ...], Any] = {}


def _get_fp8_sm12x_launcher(
    target: str,
    *,
    head_dim: int,
    causal: bool,
    batched: bool,
    v_scale_granularity: str,
    bf16_diagonal_band: bool,
):
    from ._aot import ScalarAotLauncher, compile_cute_factory_aot, load_aot_cobject
    from .dsl._core.emit.sm12x.attn_fp8 import validate_fp8_attn_sm12x
    from .dsl._device._fp8_attn_sm12x_cute import (
        _THIS_FILE,
        _THIS_MOD,
        SM12X_FP8_ATTN_ARG_TYPES,
        fp8_attn_sm12x_export_name,
        fp8_attn_sm12x_factory_kwargs,
    )

    eff_target, bd, use_diag = validate_fp8_attn_sm12x(
        "" if target is None else target,
        head_dim=head_dim,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
        allow_racy=False,
    )
    assert eff_target is not None
    ckey = (eff_target, bd, bool(causal), bool(batched), str(v_scale_granularity), use_diag)
    cached = _SM12X_LAUNCHERS.get(ckey)
    if cached is not None:
        return cached
    if _capture.depth > 0:
        raise CaptureError(
            "launch_fp8_attn_sm12x: cannot compile/load FP8 attention kernel during CUDA Graph capture; "
            "warm up eagerly before capture"
        )
    with _LAUNCHER_LOCK:
        cached = _SM12X_LAUNCHERS.get(ckey)
        if cached is not None:
            return cached
        if _capture.depth > 0:
            raise CaptureError(
                "launch_fp8_attn_sm12x: cannot compile/load FP8 attention kernel during CUDA Graph capture; "
                "warm up eagerly before capture"
            )
        export_name = fp8_attn_sm12x_export_name(
            head_dim=bd,
            causal=causal,
            batched=batched,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=use_diag,
            allow_racy=False,
        )
        art = compile_cute_factory_aot(
            _THIS_MOD,
            "make_fp8_attn_sm12x_kernel",
            factory_kwargs=fp8_attn_sm12x_factory_kwargs(
                target=eff_target,
                head_dim=bd,
                causal=bool(causal),
                batched=bool(batched),
                v_scale_granularity=str(v_scale_granularity),
                bf16_diagonal_band=use_diag,
                allow_racy=False,
            ),
            target=eff_target,
            name=export_name,
            allow_spill=False,
            mod_file=_THIS_FILE,
        )
        cobj = load_aot_cobject(art)
        launcher = ScalarAotLauncher(cobj, SM12X_FP8_ATTN_ARG_TYPES, name=export_name)
        _SM12X_LAUNCHERS[ckey] = launcher
        return launcher


def launch_fp8_attn_sm12x(
    q: Any,
    k: Any,
    v: Any,
    *,
    q_scale: Any = None,
    k_scale: Any = None,
    v_scale: Any = None,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    v_bf16: Any = None,
    allow_causal_scale_leak: bool = False,
    causal: bool = True,
    scale: float | None = None,
    q_offset: int = 0,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Launch CuTe AOT Blackwell FP8 (``E4M3``) warp-MMA attention forward (native QMMA on ``sm_120*``/``sm_121*``, portable in-place ``HMMA.16816`` unpack on ``sm_100*``/``sm_103*``/``sm_107*``)."""
    from ._aot import resolve_stream_handle
    from .dsl._core.emit.sm12x.attn_fp8 import validate_fp8_attn_sm12x

    eff_target = (
        str(resolve_target(None, fallback="sm_120a") or "sm_120a").strip().lower()
        if target is None
        else str(target).strip().lower()
    )
    req_diag = bool(bf16_diagonal_band and causal)
    stream_ref = _pick_stream_ref([
        ("q", q),
        ("k", k),
        ("v", v),
        ("out", out),
        ("lse", lse),
        ("q_scale", q_scale if hasattr(q_scale, "data_ptr") else None),
        ("k_scale", k_scale if hasattr(k_scale, "data_ptr") else None),
        ("v_scale", v_scale if hasattr(v_scale, "data_ptr") else None),
        ("v_bf16", v_bf16 if req_diag else None),
    ])
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    validated: dict[str, Any] = {}

    def _validate_sm12x(batched_v, B_v, Hq_v, Hkv_v, T_v, TKV_v, D_v, use_diag_v):
        t_norm, _bd, _ud = validate_fp8_attn_sm12x(
            eff_target,
            head_dim=D_v,
            causal=causal,
            batched=batched_v,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=use_diag_v,
            allow_racy=False,
        )
        assert t_norm is not None
        n_kv_blk = (TKV_v + 63) // 64
        validated["target"] = t_norm
        validated["qs"] = resolve_fp8_scale_arg(q_scale, name="q_scale", B=B_v, H=Hq_v, granularity="per_head")
        validated["ks"] = resolve_fp8_scale_arg(k_scale, name="k_scale", B=B_v, H=Hkv_v, granularity="per_head")
        validated["vs"] = resolve_fp8_scale_arg(
            v_scale,
            name="v_scale",
            B=B_v,
            H=Hkv_v,
            D=D_v,
            n_kv_blk=max(1, n_kv_blk),
            granularity=v_scale_granularity,
            causal=causal,
            allow_causal_scale_leak=allow_causal_scale_leak,
        )

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        batched, B, Hq, Hkv, T, TKV, D, out_t, lse_t, lse_arg, use_diag = _prepare_fp8_attn_io(
            q,
            k,
            v,
            out=out,
            lse=lse,
            return_lse=return_lse,
            bf16_diagonal_band=bf16_diagonal_band,
            causal=causal,
            v_bf16=v_bf16,
            fn_name="launch_fp8_attn_sm12x",
            alloc_ref=stream_ref,
            validate_fn=_validate_sm12x,
        )

        eff_target = validated["target"]
        qs_arg, qs_sc, qs_bs, qs_hs = validated["qs"]
        ks_arg, ks_sc, ks_bs, ks_hs = validated["ks"]
        vs_arg, vs_sc, vs_bs, vs_hs = validated["vs"]
        vbf_arg: Any = v_bf16 if (use_diag and v_bf16 is not None) else ("u64", 0)

        _validate_fp8_devices_and_aliasing(
            q=q,
            k=k,
            v=v,
            out_t=out_t,
            lse_t=lse_t,
            qs_arg=qs_arg,
            ks_arg=ks_arg,
            vs_arg=vs_arg,
            vbf_arg=vbf_arg,
            fn_name="launch_fp8_attn_sm12x",
        )

        if B == 0 or T == 0 or TKV == 0:
            if B > 0 and T > 0:
                stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
                _capture_keep_args(out_t, lse_t)
                _native.memset(_ptr_i64(out_t), 0, 2, B * Hq * T * D, stream_h)
                _bump_version(out_t)
                if lse_t is not None:
                    _native.memset(_ptr_i64(lse_t), 0xFF800000, 4, B * Hq * T, stream_h)
                    _bump_version(lse_t)
            if foreign_ext is not None:
                _record_foreign_stream(out_t, foreign_ext)
                _record_foreign_stream(lse_t, foreign_ext)
            return (out_t, lse_t) if return_lse else out_t

        _validate_fp8_alignment(
            q=q,
            k=k,
            v=v,
            out_t=out_t,
            lse_t=lse_t,
            vs_arg=vs_arg,
            vbf_arg=vbf_arg,
            v_scale_granularity=v_scale_granularity,
            vbf_align=2,
            fn_name="launch_fp8_attn_sm12x",
        )

        eff_scale = ((1.0 / math.sqrt(float(D))) if scale is None else float(scale)) * qs_sc * ks_sc
        launcher = _get_fp8_sm12x_launcher(
            eff_target,
            head_dim=D,
            causal=causal,
            batched=batched,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
        )
        n_q_tiles = (T + 63) // 64
        if n_q_tiles > 0:
            stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
            _capture_keep_args(launcher._cobj, q, k, v, out_t, lse_t, qs_arg, ks_arg, vs_arg, vbf_arg)
            launcher.launch(
                stream_h,
                _ptr_i64(q),
                _ptr_i64(k),
                _ptr_i64(v),
                _ptr_i64(out_t),
                _ptr_i64(lse_arg),
                _ptr_i64(qs_arg),
                _ptr_i64(ks_arg),
                _ptr_i64(vs_arg),
                _ptr_i64(vbf_arg),
                T,
                TKV,
                Hq,
                Hkv,
                Hq // Hkv,
                int(q_offset),
                float(eff_scale),
                float(vs_sc),
                int(qs_bs),
                int(qs_hs),
                int(ks_bs),
                int(ks_hs),
                int(vs_bs),
                int(vs_hs),
                n_q_tiles,
                B,
            )
            _bump_version(out_t)
            if lse_t is not None:
                _bump_version(lse_t)
            if foreign_ext is not None:
                for t in (q, k, v, out_t, lse_t, qs_arg, ks_arg, vs_arg, vbf_arg):
                    _record_foreign_stream(t, foreign_ext)
    return (out_t, lse_t) if return_lse else out_t
