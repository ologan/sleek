# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""JSON kernel-argument specification loader for ``sleek verify-port --spec PATH``.

Allows ``sleek verify-port --live`` (both local and cross-card Modal B200/B300) to launch real
multi-argument GEMM, attention, and reduction kernels with explicit tensor roles, symbolic
dimensions (``M``, ``N``, ``K``, ``B``, ``H``, ``D``, ...), dtypes, scalar arguments, launch
``grid``/``block`` geometry, and dynamic shared memory bytes instead of relying on 1-D heuristics.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._probes import InputSpec, _canonical_dtype_name

_VALID_ROLES = frozenset({"input", "output", "inout", "workspace", "scalar"})
_VALID_SCALAR_CTYPES = frozenset({"u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "s32", "s64", "f32", "f64"})
_SCALAR_CTYPE_ALIASES = {
    "uint8": "u8",
    "uint16": "u16",
    "uint32": "u32",
    "uint64": "u64",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "s32": "i32",
    "s64": "i64",
    "float32": "f32",
    "float64": "f64",
}


@dataclass(frozen=True)
class KernelArgSpec:
    """One positional kernel parameter entry in a ``PortKernelSpec``."""

    name: str
    role: str  # "input" | "output" | "inout" | "workspace" | "scalar"
    shape: tuple[int, ...] = ()
    dtype: str = "float32"
    ctype: str = ""
    value: int | float | None = None
    include_nonfinite: bool = False

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "role": self.role}
        if self.role == "scalar":
            d["ctype"] = self.ctype
            d["value"] = self.value
        else:
            d["shape"] = list(self.shape)
            d["dtype"] = self.dtype
            if self.include_nonfinite:
                d["include_nonfinite"] = True
        return d


@dataclass(frozen=True)
class PortKernelSpec:
    """Parsed JSON kernel launch and argument contract for ``sleek verify-port --spec``."""

    args: tuple[KernelArgSpec, ...]
    dims: dict[str, int]
    entry: str | None = None
    ref_entry: str | None = None
    port_entry: str | None = None
    grid: tuple[int, int, int] | None = None
    block: tuple[int, int, int] | None = None
    shared_mem_bytes: int = 0
    cluster_dim: tuple[int, int, int] | None = None
    source_path: str | None = None

    @property
    def input_specs(self) -> list[InputSpec]:
        return [
            InputSpec(a.name, a.shape, a.dtype, include_nonfinite=a.include_nonfinite)
            for a in self.args
            if a.role in ("input", "inout")
        ]

    @property
    def output_specs(self) -> list[KernelArgSpec]:
        return [a for a in self.args if a.role in ("output", "inout")]

    @property
    def output_dtypes(self) -> dict[str, str]:
        return {a.name: a.dtype for a in self.output_specs}

    def resolve_grid(self, default_block: tuple[int, int, int] = (256, 1, 1)) -> tuple[int, int, int]:
        if self.grid is not None:
            return self.grid
        blk = self.block or default_block
        outs = self.output_specs
        ref_shape = outs[0].shape if outs else (self.input_specs[0].shape if self.input_specs else (1,))
        numel = max(int(math.prod(ref_shape)), 1)
        return ((numel + blk[0] - 1) // blk[0], 1, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": 1,
            "entry": self.entry,
            "ref_entry": self.ref_entry,
            "port_entry": self.port_entry,
            "dims": dict(self.dims),
            "grid": list(self.grid) if self.grid is not None else None,
            "block": list(self.block) if self.block is not None else None,
            "shared_mem_bytes": self.shared_mem_bytes,
            "cluster_dim": list(self.cluster_dim) if self.cluster_dim is not None else None,
            "args": [a.to_dict() for a in self.args],
            "source_path": self.source_path,
        }


def _resolve_int_dim(raw: Any, dims: Mapping[str, int], *, field_label: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{field_label}: boolean is not a valid integer dimension")
    if isinstance(raw, int):
        if raw <= 0:
            raise ValueError(f"{field_label}: dimension must be > 0 (got {raw})")
        return raw
    if isinstance(raw, str):
        tok = raw.strip()
        if tok in dims:
            return int(dims[tok])
        try:
            v = int(tok)
        except ValueError as exc:
            raise ValueError(f"{field_label}: unknown symbolic dimension {raw!r} (available: {sorted(dims)})") from exc
        if v <= 0:
            raise ValueError(f"{field_label}: dimension must be > 0 (got {v})")
        return v
    raise ValueError(f"{field_label}: expected positive int or symbolic dim string, got {raw!r}")


def _resolve_dim3_opt(raw: Any, dims: Mapping[str, int], *, field_label: str) -> tuple[int, int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if not raw or len(raw) > 3:
            raise ValueError(f"{field_label}: expected 1..3 entries, got {raw!r}")
        vals = [_resolve_int_dim(x, dims, field_label=field_label) for x in raw]
        while len(vals) < 3:
            vals.append(1)
        return (vals[0], vals[1], vals[2])
    if isinstance(raw, int) and not isinstance(raw, bool):
        return (_resolve_int_dim(raw, dims, field_label=field_label), 1, 1)
    raise ValueError(f"{field_label}: expected [x, y, z] list or int, got {raw!r}")


def _parse_arg_entry(item: Any, dims: Mapping[str, int], *, idx: int) -> KernelArgSpec:
    if not isinstance(item, Mapping):
        raise ValueError(f"args[{idx}]: expected object, got {type(item).__name__}")
    name = str(item.get("name") or "").strip()
    if not name:
        raise ValueError(f"args[{idx}]: missing non-empty 'name'")
    role = str(item.get("role") or "input").strip().lower()
    if role not in _VALID_ROLES:
        raise ValueError(f"args[{idx}] ({name!r}): unsupported role {role!r}; expected one of {sorted(_VALID_ROLES)}")

    if role == "scalar":
        raw_ct = str(item.get("ctype") or item.get("dtype") or "u32").strip().lower()
        ct = _SCALAR_CTYPE_ALIASES.get(raw_ct, raw_ct)
        if ct not in _VALID_SCALAR_CTYPES:
            raise ValueError(f"args[{idx}] ({name!r}): unsupported scalar ctype {raw_ct!r}")
        if "value" not in item:
            raise ValueError(f"args[{idx}] ({name!r}): scalar arg requires 'value'")
        raw_val = item["value"]
        if isinstance(raw_val, bool):
            raise ValueError(f"args[{idx}] ({name!r}): boolean is not a valid scalar value")
        if isinstance(raw_val, str):
            tok = raw_val.strip()
            if tok in dims:
                val: int | float = int(dims[tok])
            elif ct in ("f32", "f64"):
                val = float(tok)
            else:
                val = int(tok, 0)
        elif ct in ("f32", "f64"):
            val = float(raw_val)
        else:
            val = int(raw_val)
        return KernelArgSpec(name=name, role="scalar", ctype=ct, value=val)

    raw_shape = item.get("shape")
    if not isinstance(raw_shape, (list, tuple)) or not raw_shape:
        raise ValueError(f"args[{idx}] ({name!r}): tensor arg requires non-empty 'shape' list")
    shape = tuple(_resolve_int_dim(d, dims, field_label=f"args[{idx}].shape") for d in raw_shape)
    dtype = _canonical_dtype_name(str(item.get("dtype") or "float32"))
    inc_nf = bool(item.get("include_nonfinite", False))
    return KernelArgSpec(name=name, role=role, shape=shape, dtype=dtype, include_nonfinite=inc_nf)


def parse_kernel_spec_dict(raw: Mapping[str, Any], *, source_path: str | None = None) -> PortKernelSpec:
    """Validate and construct a ``PortKernelSpec`` from a parsed JSON mapping."""
    if not isinstance(raw, Mapping):
        raise ValueError("kernel spec must be a JSON object")

    raw_dims = raw.get("dims") or {}
    if not isinstance(raw_dims, Mapping):
        raise ValueError("'dims' must be an object mapping symbol names to positive integers")
    dims: dict[str, int] = {}
    for k, v in raw_dims.items():
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ValueError(f"dims[{k!r}] must be a positive integer (got {v!r})")
        dims[str(k)] = int(v)

    arg_items: list[Any] = []
    if "args" in raw and raw["args"] is not None:
        if not isinstance(raw["args"], list) or not raw["args"]:
            raise ValueError("'args' must be a non-empty list")
        arg_items = list(raw["args"])
    else:
        # Shorthand form: inputs + outputs + optional workspace + optional scalars
        for key, default_role in (("inputs", "input"), ("outputs", "output"), ("workspaces", "workspace")):
            for entry in raw.get(key) or ():
                if isinstance(entry, Mapping):
                    merged = dict(entry)
                    merged.setdefault("role", default_role)
                    arg_items.append(merged)
                else:
                    raise ValueError(f"{key} entries must be objects")
        raw_scalars = raw.get("scalars")
        if isinstance(raw_scalars, Mapping):
            for sname, sval in raw_scalars.items():
                if isinstance(sval, Mapping):
                    merged = dict(sval)
                    merged.setdefault("name", str(sname))
                    merged["role"] = "scalar"
                    arg_items.append(merged)
                else:
                    ctype = "f32" if isinstance(sval, float) else "u32"
                    arg_items.append({"name": str(sname), "role": "scalar", "ctype": ctype, "value": sval})

    if not arg_items:
        raise ValueError("kernel spec must define 'args' (or 'inputs'/'outputs')")

    parsed_args: list[KernelArgSpec] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(arg_items):
        spec = _parse_arg_entry(item, dims, idx=idx)
        if spec.name in seen_names:
            raise ValueError(f"duplicate kernel arg name {spec.name!r}")
        seen_names.add(spec.name)
        parsed_args.append(spec)

    if not any(a.role in ("input", "inout") for a in parsed_args):
        raise ValueError("kernel spec must include at least one 'input' or 'inout' tensor argument")
    if not any(a.role in ("output", "inout") for a in parsed_args):
        raise ValueError("kernel spec must include at least one 'output' or 'inout' tensor argument")

    grid = _resolve_dim3_opt(raw.get("grid"), dims, field_label="grid")
    block = _resolve_dim3_opt(raw.get("block"), dims, field_label="block")
    cluster_dim = _resolve_dim3_opt(raw.get("cluster_dim"), dims, field_label="cluster_dim")

    smem = raw.get("shared_mem_bytes", 0)
    if isinstance(smem, bool) or not isinstance(smem, int) or smem < 0:
        raise ValueError(f"shared_mem_bytes must be a non-negative integer (got {smem!r})")

    return PortKernelSpec(
        args=tuple(parsed_args),
        dims=dims,
        entry=str(raw["entry"]).strip() if raw.get("entry") else None,
        ref_entry=str(raw["ref_entry"]).strip() if raw.get("ref_entry") else None,
        port_entry=str(raw["port_entry"]).strip() if raw.get("port_entry") else None,
        grid=grid,
        block=block,
        shared_mem_bytes=smem,
        cluster_dim=cluster_dim,
        source_path=source_path,
    )


def load_kernel_spec(path: str | Path) -> PortKernelSpec:
    """Load and validate a JSON ``PortKernelSpec`` file from ``path``."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"kernel spec file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in kernel spec {p}: {exc}") from exc
    return parse_kernel_spec_dict(raw, source_path=str(p))


__all__ = [
    "KernelArgSpec",
    "PortKernelSpec",
    "load_kernel_spec",
    "parse_kernel_spec_dict",
]
