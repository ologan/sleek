# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-pickle ``.npz`` checkpoint save/load helpers for ``sleek.autograd`` (CUDAGraph-safe)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def _param_to_host_array(val: Any) -> tuple[np.ndarray, str]:
    """Convert a NumPy array or GPU ``sleek.Tensor`` to a contiguous bit-faithful host NumPy array + dtype name."""
    if isinstance(val, np.ndarray):
        return np.ascontiguousarray(val).copy(), str(val.dtype.name)
    dt_name = str(val.dtype.name)
    return np.ascontiguousarray(val.cpu().numpy()).copy(), dt_name


def _copy_host_array_into_param(target: Any, arr: np.ndarray, *, name: str) -> None:
    """Restore a host NumPy array in-place into a NumPy array or GPU ``sleek.Tensor`` (preserving GPU address)."""
    want_shape = tuple(int(d) for d in target.shape)
    if tuple(arr.shape) != want_shape:
        raise ValueError(f"load_checkpoint: parameter {name!r} shape {arr.shape} != expected {want_shape}")
    if isinstance(target, np.ndarray):
        target[...] = arr.astype(target.dtype, copy=False)
        return
    import sleek

    dt_name = str(target.dtype.name)
    if dt_name == "bfloat16":
        if arr.dtype != np.uint16:
            raise ValueError(f"load_checkpoint: bfloat16 parameter {name!r} expects uint16 bit array, got {arr.dtype}")
        src = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.uint16)).to("cuda").view(sleek.bfloat16).view(*want_shape)
    else:
        np_dt = {
            "float32": np.float32,
            "float16": np.float16,
            "float64": np.float64,
            "int32": np.int32,
            "int64": np.int64,
            "uint8": np.uint8,
            "uint16": np.uint16,
            "uint32": np.uint32,
        }.get(dt_name)
        if np_dt is None:
            raise TypeError(f"load_checkpoint: unsupported parameter dtype {dt_name!r} for {name!r}")
        src = sleek.from_numpy(np.ascontiguousarray(arr, dtype=np_dt)).to("cuda")
    target.copy_(src)


def save_checkpoint(
    path: str | Path,
    params: dict[str, Any],
    opt: Any | None = None,
    *,
    meta: dict[str, Any] | None = None,
) -> Path:
    """Save parameters and optional optimizer state to a safe, zero-pickle ``.npz`` checkpoint.

    All tensors are stored as raw NumPy arrays (bit-exact ``uint16`` for ``bfloat16``) and metadata is
    JSON-encoded as UTF-8 bytes so ``load_checkpoint`` always uses ``allow_pickle=False``.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    has_gpu = any(not isinstance(v, np.ndarray) for v in params.values())
    if has_gpu:
        import sleek

        sleek.cuda.synchronize()

    payload: dict[str, np.ndarray] = {}
    param_dtypes: dict[str, str] = {}
    for nm, val in params.items():
        arr, dt_name = _param_to_host_array(val)
        payload[f"param.{nm}"] = arr
        param_dtypes[nm] = dt_name

    if opt is not None:
        for k, v in opt.state_dict().items():
            payload[f"opt.{k}"] = np.ascontiguousarray(v)

    meta_doc = {
        "schema": 1,
        "param_dtypes": param_dtypes,
        "has_optimizer": opt is not None,
        "meta": dict(meta or {}),
    }
    meta_bytes = json.dumps(meta_doc, sort_keys=True).encode("utf-8")
    payload["__meta_json__"] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()

    with open(out_path, "wb") as f:
        np.savez(f, **payload)
    return out_path


def load_checkpoint(
    path: str | Path,
    params: dict[str, Any],
    opt: Any | None = None,
) -> dict[str, Any]:
    """Load a zero-pickle ``.npz`` checkpoint in-place into ``params`` (and optional ``opt``).

    Restores GPU tensors directly into their existing device buffers (zero reallocations), so any
    previously captured ``CUDAGraph`` resumes bit-identically without recapture. Returns the saved ``meta`` dict.
    """
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as npz:
        keys = set(npz.files)
        meta_out: dict[str, Any] = {}
        if "__meta_json__" in keys:
            raw = bytes(np.asarray(npz["__meta_json__"], dtype=np.uint8).tobytes())
            doc = json.loads(raw.decode("utf-8"))
            if int(doc.get("schema", 0)) != 1:
                raise ValueError(f"load_checkpoint: unsupported checkpoint schema {doc.get('schema')!r}")
            meta_out = dict(doc.get("meta") or {})

        for nm, target in params.items():
            pk = f"param.{nm}"
            if pk not in keys:
                raise ValueError(f"load_checkpoint: missing parameter {pk!r} in {in_path}")
            _copy_host_array_into_param(target, np.asarray(npz[pk]), name=nm)

        if opt is not None:
            opt_state = {k[4:]: np.asarray(npz[k]) for k in keys if k.startswith("opt.")}
            if not opt_state:
                raise ValueError(f"load_checkpoint: checkpoint {in_path} does not contain optimizer state")
            opt.load_state_dict(opt_state)

    if any(not isinstance(v, np.ndarray) for v in params.values()):
        import sleek

        sleek.cuda.synchronize()
    return meta_out


__all__ = [
    "load_checkpoint",
    "save_checkpoint",
]
