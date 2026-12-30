# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared validation helpers & Layer-2 CuTe AOT launchers for Gated DeltaNet & Gated DeltaProduct.

Unifies GDN (``n_h=1, gqa=1``) and GDP (``n_h=1..4, gqa>=1``) onto a single Layer-2 CuTe AOT
compilation & zero-allocation C-ABI launcher layer backed by ``_delta_cute.py`` and
``_delta_cute_bwd.py``. Zero raw PTX templates; zero ``torch``/``cutlass``/``cuda`` imports.
"""
from __future__ import annotations

import ctypes
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture, _native
from .._aot import ScalarAotLauncher, compile_cute_factory_aot, load_aot_cobject
from .._errors import CaptureError
from ..ptx import dtype_name, supports_pdl

_VALID_GDN_DIMS = (64, 128)
_VALID_CHUNK_SIZES = (32, 64)
_VALID_GDP_DK = (64, 128)
_VALID_GDP_DV = (32, 64, 128)
_VALID_GDP_NH = (1, 2, 3, 4)
_VALID_GDP_STEP_DK = (32, 64, 128)
_VALID_GDP_STEP_DV = (16, 32, 64, 128)
_VALID_STATE_REC_BV_TILES = (16, 32)
_IO_DTYPES = ("bfloat16", "float16")
_FP32_OR_BF16 = ("float32", "bfloat16", "float16")
_STEP_STATE_DTYPES = ("float32", "bfloat16")

_DELTA_CUTE_MOD = "sleek.ssm._delta_cute"
_DELTA_CUTE_FILE = str(Path(__file__).with_name("_delta_cute.py"))
_DELTA_CUTE_BWD_MOD = "sleek.ssm._delta_cute_bwd"
_DELTA_CUTE_BWD_FILE = str(Path(__file__).with_name("_delta_cute_bwd.py"))

_U64 = ctypes.c_uint64
_U32 = ctypes.c_uint32
_F32 = ctypes.c_float

_LAUNCHER_CACHE: dict[tuple[Any, ...], ScalarAotLauncher] = {}
_LAUNCHER_LOCK = threading.Lock()

# Pre-built C-ABI scalar argument tuples matching the unified CuTe DSL @cute.jit launchers
_ARG_STEP = (_U64,) * 13 + (_F32,) * 3 + (_U32,) * 4
_STEP_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    ("uint64_t",) * 13 + ("float",) * 3 + ("uint32_t",) * 4
)
_ARG_STEP_SLOTS = (_U64,) * 13 + (_F32,) * 3 + (_U32,) * 4 + (_U64, _U32)
_STEP_SLOTS_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    ("uint64_t",) * 13 + ("float",) * 3 + ("uint32_t",) * 4 + ("uint64_t", "uint32_t")
)
_ARG_GATES = (_U64,) * 6 + (_U32,) * 3 + (_F32,) + (_U32,) * 2
_ARG_PACK_VKQ = (_U64,) * 4 + (_U32,) * 6
_ARG_CUMSUM = (_U64,) * 5 + (_U32,) * 4
_CUMSUM_EXPECTED_PARAM_TYPES: tuple[str, ...] = ("uint64_t",) * 5 + ("uint32_t",) * 4
_ARG_CHUNK_A = (_U64,) * 5 + (_U32,) * 6
_ARG_TRI_INV = (_U64, _U32)
_ARG_CHUNK_TX = (_U64,) * 9 + (_U32,) * 6
_ARG_STATE_REC = (_U64,) * 8 + (_U32,) * 6
_STATE_REC_EXPECTED_PARAM_TYPES: tuple[str, ...] = ("uint64_t",) * 8 + ("uint32_t",) * 6
_ARG_STATE_REC_SLOTS = (_U64,) * 8 + (_U32,) * 6 + (_U64, _U32, _U32)
_STATE_REC_SLOTS_EXPECTED_PARAM_TYPES: tuple[str, ...] = (
    ("uint64_t",) * 8 + ("uint32_t",) * 6 + ("uint64_t", "uint32_t", "uint32_t")
)
_ARG_CHUNK_OUT = (_U64,) * 7 + (_F32,) + (_U32,) * 6
_ARG_BWD_DU = (_U64,) * 7 + (_F32,) + (_U32,) * 6
_ARG_BWD_REC = (_U64,) * 10 + (_U32,) * 6
_ARG_BWD_DMDA = (_U64,) * 7 + (_F32,) + (_U32,) * 4
_ARG_BWD_DQ = (_U64,) * 9 + (_F32,) + (_U32,) * 6
_ARG_BWD_DK = (_U64,) * 15 + (_U32,) * 6
_ARG_BWD_DG = (_U64,) * 10 + (_U32,) * 4
_ARG_BWD_GQA = (_U64,) * 3 + (_U32,) * 3

__all__ = [
    "_DELTA_CUTE_BWD_FILE",
    "_DELTA_CUTE_BWD_MOD",
    "_DELTA_CUTE_FILE",
    "_DELTA_CUTE_MOD",
    "_VALID_GDN_DIMS",
    "_VALID_GDP_DK",
    "_VALID_GDP_DV",
    "_VALID_GDP_NH",
    "_VALID_GDP_STEP_DK",
    "_VALID_GDP_STEP_DV",
    "_VALID_STATE_REC_BV_TILES",
    "_bwd_dg_dbeta_aot_spec",
    "_bwd_dk_aot_spec",
    "_bwd_dm_da_aot_spec",
    "_bwd_dq_aot_spec",
    "_bwd_du_intra_aot_spec",
    "_bwd_reduce_gqa_aot_spec",
    "_bwd_state_rec_aot_spec",
    "_check_ptr_align",
    "_chunk_a_aot_spec",
    "_chunk_cumsum_aot_spec",
    "_chunk_out_aot_spec",
    "_chunk_tx_aot_spec",
    "_compile_bwd_dg_dbeta_aot",
    "_compile_bwd_dk_aot",
    "_compile_bwd_dm_da_aot",
    "_compile_bwd_dq_aot",
    "_compile_bwd_du_intra_aot",
    "_compile_bwd_reduce_gqa_aot",
    "_compile_bwd_state_rec_aot",
    "_compile_chunk_a_aot",
    "_compile_chunk_cumsum_aot",
    "_compile_chunk_out_aot",
    "_compile_chunk_tx_aot",
    "_compile_delta_step_aot",
    "_compile_gdp_gates_aot",
    "_compile_pack_vkq_aot",
    "_compile_state_rec_aot",
    "_compile_tri_inv_aot",
    "_delta_step_aot_spec",
    "_dt_tag",
    "_gdp_gates_aot_spec",
    "_gdp_step_k_slices",
    "_get_bwd_dg_dbeta_launcher",
    "_get_bwd_dk_launcher",
    "_get_bwd_dm_da_launcher",
    "_get_bwd_dq_launcher",
    "_get_bwd_du_intra_launcher",
    "_get_bwd_reduce_gqa_launcher",
    "_get_bwd_state_rec_launcher",
    "_get_chunk_a_launcher",
    "_get_chunk_cumsum_launcher",
    "_get_chunk_out_launcher",
    "_get_chunk_tx_launcher",
    "_get_delta_step_launcher",
    "_get_gdp_gates_launcher",
    "_get_pack_vkq_launcher",
    "_get_state_rec_launcher",
    "_get_tri_inv_launcher",
    "_io_tag",
    "_pack_vkq_aot_spec",
    "_pdl_tag",
    "_ptr",
    "_require_int_dim",
    "_select_state_rec_bv_tile",
    "_state_rec_aot_spec",
    "_tri_inv_aot_spec",
    "_validate_chunk_size",
    "_validate_f32_or_bf16",
    "_validate_gdn_dim",
    "_validate_gdp_dk",
    "_validate_gdp_dv",
    "_validate_gdp_nh_val",
    "_validate_gdp_step_dk",
    "_validate_gdp_step_dv",
    "_validate_io_dtype",
    "_validate_state_rec_bv_tile",
    "_validate_step_state_dtype",
    "_validate_target",
]


def _validate_target(target: str) -> str:
    if not isinstance(target, str):
        raise TypeError(
            f"target must be a non-empty SM architecture string, got {type(target).__name__} ({target!r})"
        )
    tgt = target.strip()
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


def _validate_f32_or_bf16(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _FP32_OR_BF16:
        raise TypeError(f"{fn_name}: {name} must be float32, bfloat16, or float16, got {norm}")
    return norm


def _validate_io_dtype(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _IO_DTYPES:
        raise TypeError(f"{fn_name}: {name} must be bfloat16 or float16, got {norm}")
    return norm


def _validate_step_state_dtype(dt: Any, name: str, fn_name: str) -> str:
    norm = dtype_name(dt)
    if norm not in _STEP_STATE_DTYPES:
        raise TypeError(f"{fn_name}: {name} must be float32 or bfloat16, got {norm}")
    return norm


def _validate_gdn_dim(val: int, name: str, fn_name: str) -> int:
    d = _require_int_dim(val, name, fn_name)
    if d not in _VALID_GDN_DIMS:
        raise ValueError(f"{fn_name}: {name} must be in {_VALID_GDN_DIMS}, got {val!r}")
    return d


def _validate_gdp_dk(val: int, name: str, fn_name: str) -> int:
    d = _require_int_dim(val, name, fn_name)
    if d not in _VALID_GDP_DK:
        raise ValueError(f"{fn_name}: {name} must be in {_VALID_GDP_DK}, got {val!r}")
    return d


def _validate_gdp_dv(val: int, name: str, fn_name: str) -> int:
    d = _require_int_dim(val, name, fn_name)
    if d not in _VALID_GDP_DV:
        raise ValueError(f"{fn_name}: {name} must be in {_VALID_GDP_DV}, got {val!r}")
    return d


def _validate_gdp_step_dk(val: int, name: str, fn_name: str) -> int:
    d = _require_int_dim(val, name, fn_name)
    if d not in _VALID_GDP_STEP_DK:
        raise ValueError(f"{fn_name}: {name} must be in {_VALID_GDP_STEP_DK}, got {val!r}")
    return d


def _validate_gdp_step_dv(val: int, name: str, fn_name: str) -> int:
    d = _require_int_dim(val, name, fn_name)
    if d not in _VALID_GDP_STEP_DV:
        raise ValueError(f"{fn_name}: {name} must be in {_VALID_GDP_STEP_DV}, got {val!r}")
    return d


def _validate_gdp_nh_val(val: int, fn_name: str) -> int:
    nh = _require_int_dim(val, "n_h", fn_name)
    if nh not in _VALID_GDP_NH:
        raise ValueError(f"{fn_name}: n_h must be in {_VALID_GDP_NH}, got {val!r}")
    return nh


def _validate_state_rec_bv_tile(val: int, fn_name: str) -> int:
    bv = _require_int_dim(val, "bv_tile", fn_name)
    if bv not in _VALID_STATE_REC_BV_TILES:
        raise ValueError(f"{fn_name}: bv_tile must be in {_VALID_STATE_REC_BV_TILES}, got {val!r}")
    return bv


def _select_state_rec_bv_tile(B: int, Hv: int, DV: int) -> int:
    """Select forward state-recurrence V-tile width (16 or 32) deterministically without driver queries."""
    if DV >= 64 and (B * Hv * (DV // 32)) <= 128:
        return 16
    return 32


def _gdp_step_k_slices(d_k: int, d_v: int) -> int:
    """Return ``k_slices`` ensuring ``k_slices * d_v >= d_k`` and ``d_k // k_slices <= 32``."""
    if d_v == 16:
        return 8 if d_k == 128 else 4
    if d_v == 32:
        return 2 if d_k == 32 else 4
    return 4 if d_k == 128 else 2


def _dt_tag(dt_norm: str) -> str:
    if dt_norm == "float32":
        return "f"
    if dt_norm == "bfloat16":
        return "b"
    if dt_norm == "float16":
        return "h"
    return dt_norm[0]


def _io_tag(io_norm: str) -> str:
    return "_f16" if io_norm == "float16" else ""


def _pdl_tag(pdl: bool) -> str:
    return "" if pdl else "_nopdl"


def _doc_tag(has_doc_id: bool, pad_resets_state: bool) -> str:
    if not has_doc_id:
        return ""
    return "_docr" if pad_resets_state else "_doc"


def _ptr(t: Any) -> int:
    if t is None:
        return 0
    dp = getattr(t, "data_ptr", None)
    if dp is not None:
        return int(dp())
    cai = getattr(t, "__cuda_array_interface__", None)
    if cai is not None:
        return int(cai["data"][0])
    raise TypeError(f"Expected CUDA tensor with data_ptr(), got {type(t).__name__}")


def _check_ptr_align(name: str, buf: Any, align: int, fn_name: str) -> None:
    if align <= 1 or buf is None:
        return
    numel_fn = getattr(buf, "numel", None)
    if callable(numel_fn) and int(numel_fn()) == 0:
        return
    if (_ptr(buf) % align) != 0:
        raise ValueError(f"{fn_name}: {name} pointer must be {align}-byte aligned")


def _device_ordinal() -> int:
    if hasattr(_native, "primary_device_ordinal"):
        return int(_native.primary_device_ordinal())
    return 0


def _verify_expected_param_types(cobj: Any, expected_param_types: tuple[str, ...], name: str) -> None:
    params = list(getattr(cobj, "params", ()))
    toks = [p.strip().split() for p in params if p.strip()]
    tys = tuple(" ".join(t[:-1]) if len(t) > 1 else t[0] for t in toks)
    if not tys or tys[-1] != "cudaStream_t":
        raise RuntimeError(f"Expected trailing cudaStream_t param in {name}, got {params!r}")
    got = tys[:-1]
    if got != expected_param_types:
        raise RuntimeError(
            f"CuTe AOT C-ABI mismatch for {name}: expected param types "
            f"{expected_param_types!r}, got {got!r}"
        )


def _get_launcher(
    key: tuple[Any, ...],
    *,
    compile_fn: Any,
    arg_types: tuple[type, ...],
    name: str,
    expected_param_types: tuple[str, ...] | None = None,
) -> ScalarAotLauncher:
    full_key = (_device_ordinal(), *key)
    hit = _LAUNCHER_CACHE.get(full_key)
    if hit is not None:
        if expected_param_types is not None:
            _verify_expected_param_types(hit._cobj, expected_param_types, name)
        return hit
    if _capture.depth:
        raise CaptureError(
            f"{name}: CuTe AOT kernel is not loaded before CUDA Graph capture; "
            "run one eager warmup call outside sleek.cuda.graph(...)"
        )
    with _LAUNCHER_LOCK:
        hit = _LAUNCHER_CACHE.get(full_key)
        if hit is not None:
            if expected_param_types is not None:
                _verify_expected_param_types(hit._cobj, expected_param_types, name)
            return hit
        art = compile_fn()
        cobj = load_aot_cobject(art)
        if expected_param_types is not None:
            _verify_expected_param_types(cobj, expected_param_types, name)
        launcher = ScalarAotLauncher(cobj, arg_types, name=name)
        _LAUNCHER_CACHE[full_key] = launcher
        return launcher


# ---------------------------------------------------------------------------
# Unified Layer-2 CuTe AOT Spec & Artifact Builders (16 parameterized kernels)
# ---------------------------------------------------------------------------


def _make_delta_spec(
    mod_name: str,
    qualname: str,
    factory_kwargs: dict[str, Any],
    *,
    target: str,
    name: str,
    mod_file: str,
    max_regs: int | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "mod_name": mod_name,
        "qualname": qualname,
        "factory_kwargs": factory_kwargs,
        "target": target,
        "name": name,
        "allow_spill": False,
        "mod_file": mod_file,
    }
    if max_regs is not None:
        spec["max_regs"] = int(max_regs)
    if cache_dir is not None:
        spec["cache_dir"] = str(cache_dir)
    return spec


def _compile_delta_spec(spec: dict[str, Any]):
    kw = dict(spec)
    mod_name = kw.pop("mod_name")
    qualname = kw.pop("qualname")
    return compile_cute_factory_aot(mod_name, qualname, **kw)


def _chunk_cumsum_aot_spec(
    target: str,
    *,
    C: int,
    nh: int,
    g_dt: str,
    b_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    keep_start_gate: bool = False,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    ksg = bool(keep_start_gate)
    if ksg and pr:
        raise ValueError("_chunk_cumsum_aot_spec: keep_start_gate=True is incompatible with pad_resets_state=True")
    ksg_eff = ksg and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    ksg_tag = "_ksg" if ksg_eff else ""
    name = f"delta_cumsum_c{C}_nh{nh}_g{_dt_tag(g_dt)}_b{_dt_tag(b_dt)}{_doc_tag(doc_f, pr)}{ksg_tag}{_pdl_tag(use_pdl)}"
    fk: dict[str, Any] = {
        "chunk_size": C,
        "n_h": nh,
        "g_dtype": g_dt,
        "beta_dtype": b_dt,
        "has_doc_id": doc_f,
        "pad_resets_state": pr,
        "pdl": use_pdl,
    }
    if ksg_eff:
        fk["keep_start_gate"] = True
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_delta_chunk_cumsum_kernel",
        fk,
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_chunk_cumsum_aot(
    target: str,
    *,
    C: int,
    nh: int,
    g_dt: str,
    b_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    keep_start_gate: bool = False,
):
    return _compile_delta_spec(
        _chunk_cumsum_aot_spec(
            target,
            C=C,
            nh=nh,
            g_dt=g_dt,
            b_dt=b_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
            keep_start_gate=keep_start_gate,
        )
    )


def _chunk_a_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_chunk_a_c{C}_k{DK}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_delta_chunk_a_kernel",
        {
            "chunk_size": C,
            "d_k": DK,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_chunk_a_aot(
    target: str,
    *,
    C: int,
    DK: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _chunk_a_aot_spec(
            target,
            C=C,
            DK=DK,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _tri_inv_aot_spec(
    target: str,
    *,
    C: int,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_tri_inv_c{C}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_delta_tri_inv_kernel",
        {"chunk_size": C, "pdl": use_pdl},
        target=target,
        name=name,
        max_regs=(32 if C == 32 else 48),
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_tri_inv_aot(target: str, *, C: int, pdl: bool):
    return _compile_delta_spec(_tri_inv_aot_spec(target, C=C, pdl=pdl))


def _chunk_tx_aot_spec(
    target: str,
    *,
    C: int,
    dim: int,
    mode: str,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_tx_{mode}_c{C}_d{dim}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_delta_chunk_tx_kernel",
        {
            "chunk_size": C,
            "dim": dim,
            "mode": mode,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_chunk_tx_aot(
    target: str,
    *,
    C: int,
    dim: int,
    mode: str,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _chunk_tx_aot_spec(
            target,
            C=C,
            dim=dim,
            mode=mode,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _state_rec_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    bv_tile: int = 32,
    has_slot_ids: bool = False,
    doc_state: bool = False,
    state_dtype: str = "float32",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    slots_f = bool(has_slot_ids)
    ds_f = bool(doc_state)
    if ds_f and (not doc_f or pr):
        raise ValueError("_state_rec_aot_spec: doc_state=True requires has_doc_id=True and pad_resets_state=False")
    st_norm = _validate_step_state_dtype(state_dtype, "state_dtype", "_state_rec_aot_spec")
    use_pdl = bool(pdl) and supports_pdl(target)
    bv = _validate_state_rec_bv_tile(bv_tile, "_state_rec_aot_spec")
    bv_tag = "" if bv == 32 else f"_bv{bv}"
    st_tag = "_sbf16" if st_norm == "bfloat16" else ""
    ds_tag = "_doc_state" if ds_f else ""
    slots_tag = "_slots" if slots_f else ""
    name = (
        f"delta_rec_c{C}_k{DK}_v{DV}_nh{nh}{bv_tag}{_io_tag(io_dt)}"
        f"{_doc_tag(doc_f, pr)}{st_tag}{ds_tag}{slots_tag}{_pdl_tag(use_pdl)}"
    )
    fk: dict[str, Any] = {
        "chunk_size": C,
        "d_k": DK,
        "d_v": DV,
        "n_h": nh,
        "io_dtype": io_dt,
        "has_doc_id": doc_f,
        "pad_resets_state": pr,
        "pdl": use_pdl,
        "bv_tile": bv,
    }
    if slots_f:
        fk["has_slot_ids"] = True
    if ds_f:
        fk["doc_state"] = True
    if st_norm != "float32":
        fk["state_dtype"] = st_norm
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_delta_state_recurrence_kernel",
        fk,
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_state_rec_aot(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    bv_tile: int = 32,
    has_slot_ids: bool = False,
    doc_state: bool = False,
    state_dtype: str = "float32",
):
    return _compile_delta_spec(
        _state_rec_aot_spec(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
            bv_tile=bv_tile,
            has_slot_ids=has_slot_ids,
            doc_state=doc_state,
            state_dtype=state_dtype,
        )
    )


def _chunk_out_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_out_c{C}_k{DK}_v{DV}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_delta_chunk_output_kernel",
        {
            "chunk_size": C,
            "d_k": DK,
            "d_v": DV,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_chunk_out_aot(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _chunk_out_aot_spec(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _delta_step_aot_spec(
    target: str,
    *,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    g_dt: str,
    b_dt: str,
    commit_state: bool,
    fused_gates: bool,
    gate_param_dt: str,
    gated_norm: bool,
    norm_before_gate: bool,
    norm_w_dt: str,
    pdl: bool,
    has_slot_ids: bool = False,
    state_dtype: str = "float32",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    commit_f = bool(commit_state)
    fused_f = bool(fused_gates)
    gnorm_f = bool(gated_norm)
    nbg_f = bool(norm_before_gate) and gnorm_f
    slots_f = bool(has_slot_ids)
    st_norm = _validate_step_state_dtype(state_dtype, "state_dtype", "_delta_step_aot_spec")
    use_pdl = bool(pdl) and supports_pdl(target)
    eff_gp = gate_param_dt if fused_f else "float32"
    eff_nw = norm_w_dt if gnorm_f else "bfloat16"
    mtag = (
        ("f" if fused_f else "")
        + (("gn" if nbg_f else "g") if gnorm_f else "")
        + ("" if commit_f else "_ro")
    )
    slots_tag = "_slots" if slots_f else ""
    st_tag = "_sbf16" if st_norm == "bfloat16" else ""
    name = (
        f"delta_step_{mtag}_k{DK}_v{DV}_nh{nh}{_io_tag(io_dt)}"
        f"_g{_dt_tag(g_dt)}_b{_dt_tag(b_dt)}_gp{_dt_tag(eff_gp)}_nw{_dt_tag(eff_nw)}"
        f"{st_tag}{slots_tag}{_pdl_tag(use_pdl)}"
    )
    fk: dict[str, Any] = {
        "d_k": DK,
        "d_v": DV,
        "n_h": nh,
        "io_dtype": io_dt,
        "g_dtype": g_dt,
        "beta_dtype": b_dt,
        "commit_state": commit_f,
        "fused_gates": fused_f,
        "gate_param_dtype": eff_gp,
        "gated_norm": gnorm_f,
        "norm_before_gate": nbg_f,
        "norm_w_dtype": eff_nw,
        "pdl": use_pdl,
    }
    if slots_f:
        fk["has_slot_ids"] = True
    if st_norm != "float32":
        fk["state_dtype"] = st_norm
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_delta_step_kernel",
        fk,
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_delta_step_aot(
    target: str,
    *,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    g_dt: str,
    b_dt: str,
    commit_state: bool,
    fused_gates: bool,
    gate_param_dt: str,
    gated_norm: bool,
    norm_before_gate: bool,
    norm_w_dt: str,
    pdl: bool,
    has_slot_ids: bool = False,
    state_dtype: str = "float32",
):
    return _compile_delta_spec(
        _delta_step_aot_spec(
            target,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            g_dt=g_dt,
            b_dt=b_dt,
            commit_state=commit_state,
            fused_gates=fused_gates,
            gate_param_dt=gate_param_dt,
            gated_norm=gated_norm,
            norm_before_gate=norm_before_gate,
            norm_w_dt=norm_w_dt,
            pdl=pdl,
            has_slot_ids=has_slot_ids,
            state_dtype=state_dtype,
        )
    )


def _gdp_gates_aot_spec(
    target: str,
    *,
    in_dt: str,
    param_dt: str,
    out_dt: str,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_gates_{_dt_tag(in_dt)}{_dt_tag(param_dt)}{_dt_tag(out_dt)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_gdp_gates_kernel",
        {
            "io_dtype": in_dt,
            "param_dtype": param_dt,
            "out_dtype": out_dt,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_gdp_gates_aot(target: str, *, in_dt: str, param_dt: str, out_dt: str, pdl: bool):
    return _compile_delta_spec(
        _gdp_gates_aot_spec(target, in_dt=in_dt, param_dt=param_dt, out_dt=out_dt, pdl=pdl)
    )


def _pack_vkq_aot_spec(
    target: str,
    *,
    dt: str,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_pack_vkq_{_dt_tag(dt)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_MOD,
        "make_pack_vkq_kernel",
        {"dtype": dt, "pdl": use_pdl},
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_FILE,
        cache_dir=cache_dir,
    )


def _compile_pack_vkq_aot(target: str, *, dt: str, pdl: bool):
    return _compile_delta_spec(_pack_vkq_aot_spec(target, dt=dt, pdl=pdl))


def _bwd_du_intra_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_bwd_du_c{C}_k{DK}_v{DV}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_BWD_MOD,
        "make_delta_bwd_du_intra_kernel",
        {
            "chunk_size": C,
            "d_k": DK,
            "d_v": DV,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_BWD_FILE,
        cache_dir=cache_dir,
    )


def _compile_bwd_du_intra_aot(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _bwd_du_intra_aot_spec(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _bwd_state_rec_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_bwd_rec_c{C}_k{DK}_v{DV}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_BWD_MOD,
        "make_delta_bwd_state_recurrence_kernel",
        {
            "chunk_size": C,
            "d_k": DK,
            "d_v": DV,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_BWD_FILE,
        cache_dir=cache_dir,
    )


def _compile_bwd_state_rec_aot(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _bwd_state_rec_aot_spec(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _bwd_dm_da_aot_spec(
    target: str,
    *,
    C: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_bwd_dmda_c{C}_v{DV}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_BWD_MOD,
        "make_delta_bwd_dm_da_kernel",
        {
            "chunk_size": C,
            "d_v": DV,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_BWD_FILE,
        cache_dir=cache_dir,
    )


def _compile_bwd_dm_da_aot(
    target: str,
    *,
    C: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _bwd_dm_da_aot_spec(
            target,
            C=C,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _bwd_dq_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_bwd_dq_c{C}_k{DK}_v{DV}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_BWD_MOD,
        "make_delta_bwd_dq_kernel",
        {
            "chunk_size": C,
            "d_k": DK,
            "d_v": DV,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_BWD_FILE,
        cache_dir=cache_dir,
    )


def _compile_bwd_dq_aot(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _bwd_dq_aot_spec(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _bwd_dk_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_bwd_dk_c{C}_k{DK}_v{DV}_nh{nh}{_io_tag(io_dt)}{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_BWD_MOD,
        "make_delta_bwd_dk_kernel",
        {
            "chunk_size": C,
            "d_k": DK,
            "d_v": DV,
            "n_h": nh,
            "io_dtype": io_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_BWD_FILE,
        cache_dir=cache_dir,
    )


def _compile_bwd_dk_aot(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _bwd_dk_aot_spec(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _bwd_dg_dbeta_aot_spec(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    g_dt: str,
    b_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    name = (
        f"delta_bwd_dg_c{C}_k{DK}_v{DV}_nh{nh}_g{_dt_tag(g_dt)}_b{_dt_tag(b_dt)}"
        f"{_doc_tag(doc_f, pr)}{_pdl_tag(use_pdl)}"
    )
    return _make_delta_spec(
        _DELTA_CUTE_BWD_MOD,
        "make_delta_bwd_dg_dbeta_kernel",
        {
            "chunk_size": C,
            "d_k": DK,
            "d_v": DV,
            "n_h": nh,
            "g_dtype": g_dt,
            "beta_dtype": b_dt,
            "has_doc_id": doc_f,
            "pad_resets_state": pr,
            "pdl": use_pdl,
        },
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_BWD_FILE,
        cache_dir=cache_dir,
    )


def _compile_bwd_dg_dbeta_aot(
    target: str,
    *,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    g_dt: str,
    b_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
):
    return _compile_delta_spec(
        _bwd_dg_dbeta_aot_spec(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            g_dt=g_dt,
            b_dt=b_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pad_resets_state,
            pdl=pdl,
        )
    )


def _bwd_reduce_gqa_aot_spec(
    target: str,
    *,
    DK: int,
    io_dt: str,
    pdl: bool,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"delta_bwd_gqa_k{DK}{_io_tag(io_dt)}{_pdl_tag(use_pdl)}"
    return _make_delta_spec(
        _DELTA_CUTE_BWD_MOD,
        "make_delta_bwd_reduce_gqa_kernel",
        {"d_k": DK, "io_dtype": io_dt, "pdl": use_pdl},
        target=target,
        name=name,
        mod_file=_DELTA_CUTE_BWD_FILE,
        cache_dir=cache_dir,
    )


def _compile_bwd_reduce_gqa_aot(target: str, *, DK: int, io_dt: str, pdl: bool):
    return _compile_delta_spec(_bwd_reduce_gqa_aot_spec(target, DK=DK, io_dt=io_dt, pdl=pdl))


# ---------------------------------------------------------------------------
# Unified Cached Zero-Alloc ScalarAotLauncher Getters (shared by GDN & GDP)
# ---------------------------------------------------------------------------


def _get_chunk_cumsum_launcher(
    target: str,
    C: int,
    nh: int,
    g_dt: str,
    b_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    *,
    keep_start_gate: bool = False,
) -> ScalarAotLauncher:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    ksg = bool(keep_start_gate)
    if ksg and pr:
        raise ValueError("_get_chunk_cumsum_launcher: keep_start_gate=True is incompatible with pad_resets_state=True")
    ksg_eff = ksg and doc_f
    use_pdl = bool(pdl) and supports_pdl(target)
    base_key: tuple[Any, ...] = ("cumsum", target, C, nh, g_dt, b_dt, doc_f, pr, use_pdl)
    key = (*base_key, True) if ksg_eff else base_key
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_chunk_cumsum_aot(
            target,
            C=C,
            nh=nh,
            g_dt=g_dt,
            b_dt=b_dt,
            has_doc_id=doc_f,
            pad_resets_state=pr,
            pdl=use_pdl,
            keep_start_gate=ksg_eff,
        ),
        arg_types=_ARG_CUMSUM,
        name=("delta_chunk_cumsum_ksg" if ksg_eff else "delta_chunk_cumsum"),
        expected_param_types=_CUMSUM_EXPECTED_PARAM_TYPES,
    )


def _get_chunk_a_launcher(
    target: str, C: int, DK: int, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("chunk_a", target, C, DK, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_chunk_a_aot(
            target, C=C, DK=DK, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_CHUNK_A,
        name="delta_chunk_a",
    )


def _get_tri_inv_launcher(target: str, C: int, pdl: bool) -> ScalarAotLauncher:
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("tri_inv", target, C, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_tri_inv_aot(target, C=C, pdl=use_pdl),
        arg_types=_ARG_TRI_INV,
        name="delta_tri_inv",
    )


def _get_chunk_tx_launcher(
    target: str, C: int, dim: int, mode: str, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("chunk_tx", target, C, dim, mode, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_chunk_tx_aot(
            target, C=C, dim=dim, mode=mode, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_CHUNK_TX,
        name=f"delta_chunk_tx_{mode}",
    )


def _get_state_rec_launcher(
    target: str,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
    bv_tile: int = 32,
    *,
    has_slot_ids: bool = False,
    doc_state: bool = False,
    state_dtype: str = "float32",
) -> ScalarAotLauncher:
    doc_f = bool(has_doc_id)
    pr = bool(pad_resets_state) and doc_f
    slots_f = bool(has_slot_ids)
    ds_f = bool(doc_state)
    if ds_f and (not doc_f or pr):
        raise ValueError("_get_state_rec_launcher: doc_state=True requires has_doc_id=True and pad_resets_state=False")
    st_norm = _validate_step_state_dtype(state_dtype, "state_dtype", "_get_state_rec_launcher")
    use_pdl = bool(pdl) and supports_pdl(target)
    bv = _validate_state_rec_bv_tile(bv_tile, "_get_state_rec_launcher")
    use_ext_abi = slots_f or ds_f
    base_key: tuple[Any, ...] = ("state_rec", target, C, DK, DV, nh, io_dt, doc_f, pr, use_pdl, bv)
    key = (
        base_key
        if (not slots_f and not ds_f and st_norm == "float32")
        else (*base_key, slots_f, ds_f, st_norm)
    )
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_state_rec_aot(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            has_doc_id=doc_f,
            pad_resets_state=pr,
            pdl=use_pdl,
            bv_tile=bv,
            has_slot_ids=slots_f,
            doc_state=ds_f,
            state_dtype=st_norm,
        ),
        arg_types=(_ARG_STATE_REC_SLOTS if use_ext_abi else _ARG_STATE_REC),
        name=("delta_state_recurrence_varlen" if use_ext_abi else "delta_state_recurrence"),
        expected_param_types=(
            _STATE_REC_SLOTS_EXPECTED_PARAM_TYPES if use_ext_abi else _STATE_REC_EXPECTED_PARAM_TYPES
        ),
    )


def _get_chunk_out_launcher(
    target: str, C: int, DK: int, DV: int, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("chunk_out", target, C, DK, DV, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_chunk_out_aot(
            target, C=C, DK=DK, DV=DV, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_CHUNK_OUT,
        name="delta_chunk_output",
    )


def _get_delta_step_launcher(
    target: str,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    g_dt: str,
    b_dt: str,
    commit_state: bool,
    pdl: bool,
    *,
    fused_gates: bool = False,
    gate_param_dt: str | None = None,
    gated_norm: bool = False,
    norm_before_gate: bool = False,
    norm_w_dt: str | None = None,
    has_slot_ids: bool = False,
    state_dtype: str = "float32",
) -> ScalarAotLauncher:
    fused_f = bool(fused_gates)
    gnorm_f = bool(gated_norm)
    nbg_f = bool(norm_before_gate) and gnorm_f
    slots_f = bool(has_slot_ids)
    st_norm = _validate_step_state_dtype(state_dtype, "state_dtype", "_get_delta_step_launcher")
    use_pdl = bool(pdl) and supports_pdl(target)
    eff_gp = (io_dt if gate_param_dt is None else gate_param_dt) if fused_f else "float32"
    eff_nw = (io_dt if norm_w_dt is None else norm_w_dt) if gnorm_f else "bfloat16"
    base_key: tuple[Any, ...] = (
        "step",
        target,
        DK,
        DV,
        nh,
        io_dt,
        g_dt,
        b_dt,
        bool(commit_state),
        fused_f,
        eff_gp,
        gnorm_f,
        nbg_f,
        eff_nw,
        use_pdl,
    )
    key = base_key if (not slots_f and st_norm == "float32") else (*base_key, slots_f, st_norm)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_delta_step_aot(
            target,
            DK=DK,
            DV=DV,
            nh=nh,
            io_dt=io_dt,
            g_dt=g_dt,
            b_dt=b_dt,
            commit_state=commit_state,
            fused_gates=fused_f,
            gate_param_dt=eff_gp,
            gated_norm=gnorm_f,
            norm_before_gate=nbg_f,
            norm_w_dt=eff_nw,
            pdl=use_pdl,
            has_slot_ids=slots_f,
            state_dtype=st_norm,
        ),
        arg_types=(_ARG_STEP_SLOTS if slots_f else _ARG_STEP),
        name=("delta_step_slots" if slots_f else "delta_step"),
        expected_param_types=(_STEP_SLOTS_EXPECTED_PARAM_TYPES if slots_f else _STEP_EXPECTED_PARAM_TYPES),
    )


def _get_gdp_gates_launcher(target: str, in_dt: str, param_dt: str, out_dt: str, pdl: bool) -> ScalarAotLauncher:
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("gates", target, in_dt, param_dt, out_dt, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_gdp_gates_aot(target, in_dt=in_dt, param_dt=param_dt, out_dt=out_dt, pdl=use_pdl),
        arg_types=_ARG_GATES,
        name="gdp_gates",
    )


def _get_pack_vkq_launcher(target: str, dt: str, pdl: bool) -> ScalarAotLauncher:
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("pack_vkq", target, dt, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_pack_vkq_aot(target, dt=dt, pdl=use_pdl),
        arg_types=_ARG_PACK_VKQ,
        name="pack_vkq",
    )


def _get_bwd_du_intra_launcher(
    target: str, C: int, DK: int, DV: int, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("bwd_du_intra", target, C, DK, DV, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_bwd_du_intra_aot(
            target, C=C, DK=DK, DV=DV, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_BWD_DU,
        name="delta_bwd_du_intra",
    )


def _get_bwd_state_rec_launcher(
    target: str, C: int, DK: int, DV: int, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("bwd_state_rec", target, C, DK, DV, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_bwd_state_rec_aot(
            target, C=C, DK=DK, DV=DV, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_BWD_REC,
        name="delta_bwd_state_recurrence",
    )


def _get_bwd_dm_da_launcher(
    target: str, C: int, DV: int, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("bwd_dm_da", target, C, DV, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_bwd_dm_da_aot(
            target, C=C, DV=DV, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_BWD_DMDA,
        name="delta_bwd_dm_da",
    )


def _get_bwd_dq_launcher(
    target: str, C: int, DK: int, DV: int, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("bwd_dq", target, C, DK, DV, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_bwd_dq_aot(
            target, C=C, DK=DK, DV=DV, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_BWD_DQ,
        name="delta_bwd_dq",
    )


def _get_bwd_dk_launcher(
    target: str, C: int, DK: int, DV: int, nh: int, io_dt: str, has_doc_id: bool, pad_resets_state: bool, pdl: bool
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("bwd_dk", target, C, DK, DV, nh, io_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_bwd_dk_aot(
            target, C=C, DK=DK, DV=DV, nh=nh, io_dt=io_dt, has_doc_id=has_doc_id, pad_resets_state=pr, pdl=use_pdl
        ),
        arg_types=_ARG_BWD_DK,
        name="delta_bwd_dk",
    )


def _get_bwd_dg_dbeta_launcher(
    target: str,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    g_dt: str,
    b_dt: str,
    has_doc_id: bool,
    pad_resets_state: bool,
    pdl: bool,
) -> ScalarAotLauncher:
    pr = bool(pad_resets_state) and bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("bwd_dg_dbeta", target, C, DK, DV, nh, g_dt, b_dt, bool(has_doc_id), pr, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_bwd_dg_dbeta_aot(
            target,
            C=C,
            DK=DK,
            DV=DV,
            nh=nh,
            g_dt=g_dt,
            b_dt=b_dt,
            has_doc_id=has_doc_id,
            pad_resets_state=pr,
            pdl=use_pdl,
        ),
        arg_types=_ARG_BWD_DG,
        name="delta_bwd_dg_dbeta",
    )


def _get_bwd_reduce_gqa_launcher(target: str, DK: int, io_dt: str, pdl: bool) -> ScalarAotLauncher:
    use_pdl = bool(pdl) and supports_pdl(target)
    key = ("bwd_reduce_gqa", target, DK, io_dt, use_pdl)
    return _get_launcher(
        key,
        compile_fn=lambda: _compile_bwd_reduce_gqa_aot(target, DK=DK, io_dt=io_dt, pdl=use_pdl),
        arg_types=_ARG_BWD_GQA,
        name="delta_bwd_reduce_gqa",
    )
