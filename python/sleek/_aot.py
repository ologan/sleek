# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 Unified CPU-AOT Compilation, Content-Addressed Cache, and Persistent Worker Pool.

Compiles both declarative Sleek ``Program``s and hand-written ``@cute.jit`` factories on CPU
(``CUDA_VISIBLE_DEVICES=""``) through a persistent warm ``--worker`` pool, links portable C-ABI
shared libraries (``GLIBC <= 2.39``), runs ``sleek-ptx`` ``fence_lint`` / ``pdl_lint`` and static
``cuobjdump``/``nvdisasm`` register & stack-spill inspection, and persists ``.so``, ``.h``,
``.ptx``, ``.manifest.json``, and ``aot_meta.json`` atomically under
``$SLEEK_HOME/cache/aot/<target>/<name>_<cache_key>/``.

Hard invariants:
  - ZERO top-level ``cutlass``, ``cuda``, ``numpy``, or ``torch`` imports.
  - Content-addressed cache keys NEVER depend on repo-wide ``source_hash()`` (``source_hash`` is
    recorded strictly as informational metadata).
  - Checks disk cache FIRST before ever touching workers or importing ``cutlass``, and honors
    ``SLEEK_AOT_OFFLINE=1`` / ``SLEEK_PRECOMPILED_ONLY=1``.
"""
from __future__ import annotations

import atexit
import base64
import contextlib
import ctypes
import dataclasses
import enum
import functools
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import operator
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import tokenize
import types
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from . import _cpu_budget

__all__ = [
    "AotArtifact",
    "_WorkerHandle",
    "_AotWorkerPool",
    "_AOT_WORKER_POOL",
    "shutdown_aot_worker_pool",
    "check_glibc_max",
    "default_aot_cache_dir",
    "parse_program_spec",
    "resolve_program",
    "resolve_target_max_regs",
    "compile_program_aot",
    "compile_cute_factory_aot",
    "load_aot_cobject",
    "ScalarAotLauncher",
    "CuteAotLauncher",
    "get_cached_aot_launcher",
    "resolve_stream_handle",
    "precompile_cute_factories",
    "dsl_ptx_for",
    "list_aot_cache",
    "prune_aot_cache",
    "clear_toolchain_cache",
    "offline_index_path",
    "pin_offline_index",
    "resolve_portable_target",
]

_DYNAMIC_WORKER_ENV_KEYS = (
    "SLEEK_DSL_CUBIN_CACHE_DIR",
    "SLEEK_DSL_NO_CUBIN_CACHE",
    "SLEEK_PTXAS_ACF",
    "SLEEK_CUTE_DIVMOD_SEMANTICS",
)

_C_IDENT_RE = re.compile(r"[^A-Za-z0-9_]+")
_CUTLASS_SUBSTR_RE = re.compile(r"cutlass", re.IGNORECASE)

_AOT_INPROC_LOCKS_GUARD = threading.Lock()
_AOT_INPROC_LOCKS: dict[str, threading.Lock] = {}

_COBJECT_CACHE_LOCK = threading.Lock()
_COBJECT_CACHE: dict[tuple[str, int, int], Any] = {}


def _is_offline_mode() -> tuple[bool, str]:
    """Return ``(is_offline, reason_flag)`` honoring ``SLEEK_AOT_OFFLINE=1`` and ``SLEEK_PRECOMPILED_ONLY=1``."""
    v_aot = os.environ.get("SLEEK_AOT_OFFLINE", "").strip().lower()
    if v_aot in ("1", "true", "yes"):
        return True, "SLEEK_AOT_OFFLINE=1"
    v_pre = os.environ.get("SLEEK_PRECOMPILED_ONLY", "").strip().lower()
    if v_pre in ("1", "true", "yes"):
        return True, "SLEEK_PRECOMPILED_ONLY=1"
    return False, ""


_TC_LOCK = threading.Lock()
_CUTLASS_VER_CACHE: dict[tuple[str, ...], str] = {}
_TC_INFO_CACHE: dict[tuple[Any, ...], tuple[str, str, str, str]] = {}

_AOT_RECORD_LOCK = threading.Lock()
_OFFLINE_INDEX_SCHEMA = "sleek.aot.offline_index.v1"
_AOT_RECORD_SCHEMA = "sleek.aot.record.v1"


def clear_toolchain_cache() -> None:
    """Clear process-local toolchain version/signature caches (for tests or toolchain changes)."""
    from .ptx import clear_ptxas_version_cache

    with _TC_LOCK:
        _CUTLASS_VER_CACHE.clear()
        _TC_INFO_CACHE.clear()
    clear_ptxas_version_cache()
    comp_mod = sys.modules.get("sleek.dsl._device.compile")
    clear_fn = getattr(comp_mod, "clear_toolchain_cache", None) if comp_mod is not None else None
    if callable(clear_fn):
        clear_fn()


def _cutlass_ver_no_import() -> str:
    """Read installed ``nvidia-cutlass-dsl`` version via metadata (memoized per ``sys.path`` + dir mtime)."""
    sp_sig: list[tuple[str, int]] = []
    for p in sys.path:
        try:
            mt = int(os.stat(p or ".").st_mtime_ns)
        except OSError:
            mt = -1
        sp_sig.append((p, mt))
    sp_key = tuple(sp_sig)
    with _TC_LOCK:
        cached = _CUTLASS_VER_CACHE.get(sp_key)
        if cached is not None:
            return cached
    ver = "unknown"
    for pkg in ("nvidia-cutlass-dsl", "nvidia_cutlass_dsl", "cutlass"):
        try:
            ver = importlib.metadata.version(pkg)
            break
        except importlib.metadata.PackageNotFoundError:
            continue
    with _TC_LOCK:
        _CUTLASS_VER_CACHE[sp_key] = ver
    return ver


def _acf_tag_no_import() -> str:
    """Return short ACF digest when ``SLEEK_PTXAS_ACF`` is active, else empty string."""
    from .ptx import resolve_acf_provenance

    _path, full_sha = resolve_acf_provenance()
    return full_sha[:12] if full_sha else ""


def _toolchain_info_no_import() -> tuple[str, str, str, str]:
    """Return ``(cutlass_ver, ptxas_ver_raw, toolchain_sig, acf_tag)`` memoized on live binary/env keys."""
    from .ptx import parse_ptxas_version

    cver = _cutlass_ver_no_import()
    pv = parse_ptxas_version()
    acf_tag = _acf_tag_no_import()
    p_path = pv.get("path")
    stat_key: tuple[str, int, int] | None = None
    if p_path:
        try:
            st = os.stat(p_path)
            stat_key = (os.path.realpath(p_path), int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            stat_key = None
    cache_key = (cver, stat_key, acf_tag)
    if stat_key is not None:
        with _TC_LOCK:
            cached = _TC_INFO_CACHE.get(cache_key)
        if cached is not None:
            return cached
    pver = str(pv["raw"]) if pv.get("found") and pv.get("raw") else "unknown"
    parts: list[str] = []
    if cver != "unknown":
        parts.append(f"cutlass={cver}")
    if pv.get("found") and pv.get("short") and pv["short"] != "unknown":
        parts.append(f"ptxas={pv['short']}")
    base = "|".join(parts) or "unknown"
    tc_sig = f"{base}|acf={acf_tag}" if acf_tag else base
    info = (cver, pver, tc_sig, acf_tag)
    if stat_key is not None:
        with _TC_LOCK:
            _TC_INFO_CACHE[cache_key] = info
    return info


def _ptxas_ver_str() -> str:
    """Read ``ptxas --version`` summary without importing ``cutlass`` (memoized)."""
    return _toolchain_info_no_import()[1]


def _toolchain_sig_no_import() -> str:
    """Compute compiler toolchain signature without importing ``cutlass`` (memoized)."""
    return _toolchain_info_no_import()[2]


def _resolve_with_sass(with_sass: bool | None) -> bool:
    """Return True iff full ``nvdisasm`` SASS disassembly is requested (default False)."""
    if with_sass is not None:
        return bool(with_sass)
    return os.environ.get("SLEEK_AOT_SASS", "").strip().lower() in ("1", "true", "yes")


def resolve_portable_target(
    ptx_text: str,
    *,
    requested_target: str | None = None,
    block_scaled: bool | None = None,
) -> str:
    """Route ``ptx_text`` to its minimum compatible Blackwell SM target via ``sleek_ptx``.

    Defaults portable datacenter PTX to ``sm_100f`` and strictly preserves ``sm_103f -> sm_103a``
    (and ``sm_107f -> sm_107a``, ``sm_110f -> sm_110a``) block-scaled resolution.
    """
    from sleek_ptx import min_target_for_ptx

    return str(
        min_target_for_ptx(
            ptx_text,
            requested_target=requested_target,
            block_scaled=block_scaled,
        )
    )


def _cas_mirror_entry(
    *,
    logical_key: str,
    kind: str,
    name: str,
    target: str,
    meta: Mapping[str, Any],
    so_path: Path,
    hdr_path: Path,
    man_path: Path,
    ptx_path: Path | None,
    max_regs: int | None,
    nofma: bool,
    min_blocks_per_mp: int | None,
    acf_sha: str = "",
) -> None:
    """Mirror a published AOT entry into the unified 2-level CAS (no-op when disabled)."""
    try:
        from ._cas import CasStore, cas_enabled, level2_key, ptx_norm_sha256

        if not cas_enabled():
            return
        sb = meta.get("stack_bytes")
        if not (isinstance(sb, int) and not isinstance(sb, bool)):
            return
        p_sha = ""
        if ptx_path is not None and ptx_path.is_file():
            p_sha = ptx_norm_sha256(ptx_path.read_text(encoding="utf-8", errors="replace"))
        else:
            p_sha = str(meta.get("ptx_norm") or "")
        if not p_sha:
            return
        tc_sig = str(meta.get("toolchain_sig") or "")
        ptxas_ver = tc_sig.split("ptxas=", 1)[1].split("|", 1)[0] if "ptxas=" in tc_sig else "unknown"
        flags: list[str] = []
        if nofma:
            flags.append("--fmad=false")
        if max_regs is not None:
            flags.append(f"--maxrregcount={int(max_regs)}")
        k2 = level2_key(
            ptx_norm_sha=p_sha,
            ptxas_flags=flags,
            max_regs=max_regs,
            fmad=not bool(nofma),
            target=target,
            ptxas_ver=ptxas_ver,
            acf_sha=acf_sha,
            min_blocks_per_mp=min_blocks_per_mp,
        )
        files: dict[str, Path] = {"so": so_path, "h": hdr_path, "manifest": man_path}
        if ptx_path is not None and ptx_path.is_file():
            files["ptx"] = ptx_path
        cs = CasStore()
        cs.put_l2(
            k2,
            blob_files=files,
            target=target,
            ptx_norm_sha=p_sha,
            regs=meta.get("regs"),
            stack_bytes=sb,
            ptxas_flags=flags,
            max_regs=max_regs,
            fmad=not bool(nofma),
            ptxas_ver=ptxas_ver,
            acf_sha=acf_sha,
            min_blocks_per_mp=min_blocks_per_mp,
            lint=meta.get("lint") if isinstance(meta.get("lint"), Mapping) else None,
            max_glibc=str(meta.get("max_glibc") or ""),
        )
        cs.put_l1(
            logical_key,
            ptx_norm_sha=p_sha,
            l2_key=k2,
            target=target,
            kind=kind,
            name=name,
            meta={"cache_key": meta.get("cache_key", "")},
        )
    except Exception:
        pass


def _record_aot_event(record: Mapping[str, Any]) -> None:
    """Append one JSONL record to ``SLEEK_AOT_RECORD`` when set (zero overhead when unset)."""
    rec_path = os.environ.get("SLEEK_AOT_RECORD", "").strip()
    if not rec_path:
        return
    payload = dict(record)
    payload.setdefault("schema", _AOT_RECORD_SCHEMA)
    line = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    p = Path(rec_path).expanduser()
    with _AOT_RECORD_LOCK:
        p.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                view = memoryview(line)
                written = 0
                while written < len(view):
                    written += os.write(fd, view[written:])
            finally:
                if fcntl is not None:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
        finally:
            os.close(fd)


def offline_index_path(cache_dir: str | Path | None, target: str) -> Path:
    """Return path to the pinned offline index file for ``target`` under ``cache_dir``."""
    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    target_dir = _safe_entry_dir(root, str(target), "offline_index.target")
    return target_dir / "offline_index.json"


_SAFE_ENTRY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _safe_entry_dir(base_dir: Path, name: str, label: str) -> Path:
    s = str(name)
    if not s or s in (".", "..") or "\x00" in s or "/" in s or "\\" in s or not _SAFE_ENTRY_RE.match(s):
        raise ValueError(f"unsafe {label} segment {name!r}")
    base_res = base_dir.resolve()
    cand_res = (base_res / s).resolve()
    if not cand_res.is_relative_to(base_res):
        raise ValueError(f"{label} escapes {base_res}: {name!r}")
    return cand_res


def _factory_logical_key(
    *,
    name: str,
    mod_name: str,
    qualname: str,
    factory_kwargs_json: str,
    arg_specs_json: str,
    target: str,
    max_regs: int | None,
    min_blocks_per_mp: int | None,
    nofma: bool,
    frontend_next: bool,
    spill_free_candidates: Sequence[int | None] | None = None,
    acf_tag: str = "",
    divmod_semantics_mode: str = "",
    disable_ext_compile: bool = False,
) -> str:
    payload: dict[str, Any] = {
        "kind": "cute_factory",
        "name": str(name),
        "mod_name": str(mod_name),
        "qualname": str(qualname),
        "factory_kwargs_json": str(factory_kwargs_json),
        "arg_specs_json": str(arg_specs_json),
        "target": str(target),
        "max_regs": int(max_regs) if max_regs is not None else None,
        "min_blocks_per_mp": int(min_blocks_per_mp) if min_blocks_per_mp is not None else None,
        "nofma": bool(nofma),
        "frontend_next": bool(frontend_next),
    }
    if spill_free_candidates is not None:
        payload["spill_free_candidates"] = [int(c) if c is not None else None for c in spill_free_candidates]
    if acf_tag:
        payload["acf_tag"] = str(acf_tag)
    if divmod_semantics_mode:
        payload["divmod_semantics"] = str(divmod_semantics_mode)
    if disable_ext_compile:
        payload["disable_ext_compile"] = True
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def _program_logical_key(
    *,
    name: str,
    target: str,
    program_hash: str,
    plan_hash: str,
    max_regs: int | None,
    min_blocks_per_mp: int | None,
    nofma: bool,
) -> str:
    payload: dict[str, Any] = {
        "kind": "program",
        "name": str(name),
        "target": str(target),
        "program_hash": str(program_hash),
        "plan_hash": str(plan_hash),
        "max_regs": int(max_regs) if max_regs is not None else None,
        "min_blocks_per_mp": int(min_blocks_per_mp) if min_blocks_per_mp is not None else None,
        "nofma": bool(nofma),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def _external_logical_key(*, name: str, target: str, spec_hash: str) -> str:
    """Stable offline lookup key for ``ExternalKernel`` (zero ``cutlass``/``ptxas``/``source_hash``)."""
    payload = {
        "kind": "external",
        "name": str(name),
        "target": str(target),
        "spec_hash": str(spec_hash),
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def _external_aot_cache_key(
    *,
    name: str,
    target: str,
    spec_hash: str,
    allow_spill: bool,
    cutlass_ver: str,
    ptxas_ver: str,
    divmod_semantics_mode: str | None = None,
    disable_ext_compile: bool = False,
    acf_tag: str = "",
) -> str:
    """Content-addressed online cache key for ``ExternalKernel`` (never uses ``source_hash()``)."""
    payload: dict[str, Any] = {
        "schema": "aot-ext-v1",
        "name": str(name),
        "target": str(target),
        "spec_hash": str(spec_hash),
        "allow_spill": bool(allow_spill),
        "cutlass_ver": str(cutlass_ver),
        "ptxas_ver": str(ptxas_ver),
    }
    if divmod_semantics_mode:
        payload["divmod_semantics"] = str(divmod_semantics_mode)
    if disable_ext_compile:
        payload["disable_ext_compile"] = True
    if acf_tag:
        payload["acf"] = str(acf_tag)
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def _code_obj_sig(code: types.CodeType, *, include_bytecode: bool = True) -> dict[str, Any]:
    """Deterministic structural hash payload for a Python code object (excluding line numbers)."""
    consts: list[Any] = []
    for c in code.co_consts:
        if isinstance(c, types.CodeType):
            consts.append({"code": _code_obj_sig(c, include_bytecode=include_bytecode)})
        elif c is None or isinstance(c, (bool, int, float, str)):
            consts.append(c)
        elif isinstance(c, (bytes, bytearray)):
            consts.append({"bytes": bytes(c).hex()})
        elif isinstance(c, complex):
            consts.append({"complex": [c.real, c.imag]})
        elif isinstance(c, tuple):
            consts.append({"tuple": _safe_spec_value(c)})
        elif isinstance(c, frozenset):
            consts.append({"frozenset": sorted(_canonical_json(_safe_spec_value(x)) for x in c)})
        else:
            consts.append({"type": f"{type(c).__module__}.{type(c).__qualname__}"})
    out: dict[str, Any] = {
        "co_consts": consts,
        "co_names": list(code.co_names),
    }
    if include_bytecode:
        out["co_code"] = code.co_code.hex()
        out["co_varnames"] = list(code.co_varnames)
        out["co_freevars"] = list(code.co_freevars)
        out["co_cellvars"] = list(code.co_cellvars)
        out["co_argcount"] = int(code.co_argcount)
        out["co_posonlyargcount"] = int(code.co_posonlyargcount)
        out["co_kwonlyargcount"] = int(code.co_kwonlyargcount)
    return out


def _safe_spec_value(val: Any, _seen: frozenset[int] = frozenset()) -> Any:
    """Convert arbitrary spec metadata to deterministic JSON-safe data (no memory addresses)."""
    if isinstance(val, enum.Enum):
        vid = id(val)
        if vid in _seen:
            return {"__cycle__": type(val).__qualname__}
        return {
            "__enum__": f"{type(val).__module__}.{type(val).__qualname__}.{val.name}",
            "value": _safe_spec_value(val.value, _seen | {vid}),
        }
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (bytes, bytearray)):
        return {"__bytes__": bytes(val).hex()}
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, complex):
        return {"__complex__": [val.real, val.imag]}
    vid = id(val)
    if vid in _seen:
        return {"__cycle__": type(val).__qualname__}
    next_seen = _seen | {vid}
    if isinstance(val, Mapping):
        return {
            str(k): _safe_spec_value(v, next_seen)
            for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(val, (list, tuple)):
        return [_safe_spec_value(x, next_seen) for x in val]
    if isinstance(val, (set, frozenset)):
        items = [_canonical_json(_safe_spec_value(x, next_seen)) for x in val]
        return {"__set__": sorted(items)}
    if isinstance(val, type):
        return {"__type__": f"{val.__module__}.{val.__qualname__}"}
    if callable(val):
        return _external_callable_source_sig(val, _seen)
    if type(val).__module__.startswith("numpy"):
        with contextlib.suppress(TypeError, ValueError):
            return operator.index(val)
        with contextlib.suppress(TypeError, ValueError):
            return float(val)
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        fields_sig: dict[str, Any] = {}
        for f in sorted(dataclasses.fields(val), key=lambda fld: fld.name):
            if hasattr(val, f.name):
                fields_sig[f.name] = _safe_spec_value(getattr(val, f.name), next_seen)
        return {
            "__dataclass__": f"{type(val).__module__}.{type(val).__qualname__}",
            "fields": fields_sig,
        }
    if isinstance(val, types.SimpleNamespace) or (
        not type(val).__module__.startswith("builtins")
        and (hasattr(val, "__dict__") or hasattr(val, "__slots__"))
    ):
        state = _instance_state_sig(val, next_seen)
        return {
            "__instance__": f"{type(val).__module__}.{type(val).__qualname__}",
            "state": state,
        }
    return {"__obj__": f"{type(val).__module__}.{type(val).__qualname__}"}


def _instance_state_sig(obj: Any, _seen: frozenset[int]) -> dict[str, Any]:
    """Extract deterministic attribute state from ``__dict__`` and ``__slots__``."""
    state: dict[str, Any] = {}
    inst_dict = getattr(obj, "__dict__", None)
    if isinstance(inst_dict, Mapping):
        for k, v in sorted(inst_dict.items(), key=lambda kv: str(kv[0])):
            sk = str(k)
            if sk == "__doc__":
                continue
            state[sk] = _safe_spec_value(v, _seen)
    for cls in type(obj).__mro__:
        raw_slots = cls.__dict__.get("__slots__")
        if not raw_slots:
            continue
        slot_names = (raw_slots,) if isinstance(raw_slots, str) else raw_slots
        for sn in slot_names:
            if sn in ("__dict__", "__weakref__", "__doc__"):
                continue
            attr_name = (
                f"_{cls.__name__.lstrip('_')}{sn}"
                if (sn.startswith("__") and not sn.endswith("__"))
                else sn
            )
            if attr_name in state:
                continue
            if hasattr(obj, attr_name):
                state[str(attr_name)] = _safe_spec_value(getattr(obj, attr_name), _seen)
    return state


def _canonical_ast_text(node: Any) -> str:
    """Serialize an AST node canonically across Python versions via ``ast.unparse``."""
    import ast

    return ast.unparse(node)


def _ast_callable_node_sha256(
    raw_bytes: bytes,
    filename: str,
    code_obj: types.CodeType | None,
    qualname: str,
) -> str | None:
    """Extract and hash the normalized AST node for a file-backed callable (Python-version-invariant)."""
    import ast

    if not isinstance(code_obj, types.CodeType):
        return None
    try:
        tree = ast.parse(raw_bytes.decode("utf-8", errors="replace"), filename=filename)
    except SyntaxError:
        return None

    target_line = int(code_obj.co_firstlineno)
    is_lambda = qualname.endswith("<lambda>")
    if is_lambda:
        cands = [n for n in ast.walk(tree) if isinstance(n, ast.Lambda) and getattr(n, "lineno", -1) == target_line]
        if not cands:
            return None
        chosen: ast.AST | None = None
        if len(cands) == 1:
            chosen = cands[0]
        else:
            # Drop empty spans (e.g. CPython RESUME at (target_line, target_line, 0, 0)) and match 2D containment.
            body_positions = [
                (int(p[0]), int(p[2]), int(p[1]), int(p[3]))
                for p in code_obj.co_positions()
                if p[0] is not None
                and p[1] is not None
                and p[2] is not None
                and p[3] is not None
                and (int(p[0]), int(p[2])) < (int(p[1]), int(p[3]))
            ]

            def _match_span(use_body: bool) -> list[tuple[tuple[int, int], ast.Lambda]]:
                found: list[tuple[tuple[int, int], ast.Lambda]] = []
                for lam in cands:
                    sp = lam.body if use_body else lam
                    s_ln = getattr(sp, "lineno", None)
                    s_col = getattr(sp, "col_offset", None)
                    e_ln = getattr(sp, "end_lineno", None)
                    e_col = getattr(sp, "end_col_offset", None)
                    if None in (s_ln, s_col, e_ln, e_col):
                        continue
                    sp_start = (int(s_ln), int(s_col))
                    sp_end = (int(e_ln), int(e_col))
                    if all(sp_start <= (p0, p2) and (p1, p3) <= sp_end for p0, p2, p1, p3 in body_positions):
                        found.append(((sp_end[0] - sp_start[0], sp_end[1] - sp_start[1]), lam))
                return found

            if body_positions:
                matches = _match_span(use_body=True) or _match_span(use_body=False)
                if matches:
                    matches.sort(key=lambda item: item[0])
                    chosen = matches[0][1]
        if chosen is None:
            return None
        return hashlib.sha256(_canonical_ast_text(chosen).encode("utf-8")).hexdigest()

    cands_fn = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and n.name == code_obj.co_name
        and (
            getattr(n, "lineno", -1) == target_line
            or (bool(n.decorator_list) and getattr(n.decorator_list[0], "lineno", -1) == target_line)
        )
    ]
    if len(cands_fn) != 1:
        return None
    fn_node = cands_fn[0]
    if not _uses_dunder_doc(fn_node):
        _strip_docstrings(fn_node)
    return hashlib.sha256(_canonical_ast_text(fn_node).encode("utf-8")).hexdigest()


def _resolve_callable_file_bytes(fn: Any) -> tuple[bytes, str] | None:
    """Locate and read module source bytes for ``fn`` without importing ``cutlass``."""
    code_obj = getattr(fn, "__code__", None)
    co_filename = code_obj.co_filename if isinstance(code_obj, types.CodeType) else None
    if co_filename is not None:
        if not co_filename or (co_filename.startswith("<") and co_filename.endswith(">")):
            return None
    co_real = os.path.realpath(co_filename) if (co_filename and os.path.isfile(co_filename)) else None

    def _matches_co(path: str) -> bool:
        if co_filename is None:
            return True
        if co_real is None:
            return False
        return os.path.realpath(path) == co_real

    mod_name = str(getattr(fn, "__module__", "") or "")
    cand_file: str | None = None
    if mod_name:
        loaded = sys.modules.get(mod_name)
        if loaded is not None:
            lf = getattr(loaded, "__file__", None)
            if isinstance(lf, str) and os.path.isfile(lf) and _matches_co(lf):
                cand_file = lf
        if cand_file is None:
            with contextlib.suppress(ValueError, ImportError, ModuleNotFoundError):
                spec = importlib.util.find_spec(mod_name)
                if spec is not None and spec.origin and os.path.isfile(spec.origin) and _matches_co(spec.origin):
                    cand_file = spec.origin
    if cand_file is None:
        with contextlib.suppress(TypeError, OSError):
            sf = inspect.getsourcefile(fn)
            if sf and os.path.isfile(sf) and _matches_co(sf):
                cand_file = sf
    if cand_file is None:
        return None
    try:
        p = Path(cand_file).resolve()
        return p.read_bytes(), str(p)
    except OSError:
        return None


def _external_callable_source_sig(fn: Any, _seen: frozenset[int] = frozenset()) -> dict[str, Any]:
    """Build a stable, normalized source signature for an ``ExternalKernel`` builder/callable."""
    vid = id(fn)
    if vid in _seen:
        return {"__cycle__": type(fn).__qualname__}
    next_seen = _seen | {vid}

    if isinstance(fn, functools.partial):
        return {
            "kind": "partial",
            "func": _external_callable_source_sig(fn.func, next_seen),
            "args": _safe_spec_value(fn.args, next_seen),
            "keywords": _safe_spec_value(fn.keywords or {}, next_seen),
        }
    if isinstance(fn, types.MethodType):
        return {
            "kind": "method",
            "func": _external_callable_source_sig(fn.__func__, next_seen),
            "self": _safe_spec_value(fn.__self__, next_seen),
        }

    # Stateful callable class instance (incl. functools.update_wrapper wrappers):
    # always preserve class, unbound __call__, instance state, and optional __wrapped__.
    if callable(fn) and not isinstance(
        fn,
        (
            types.FunctionType,
            types.BuiltinFunctionType,
            types.BuiltinMethodType,
            types.MethodDescriptorType,
            types.WrapperDescriptorType,
            type,
        ),
    ):
        call_impl = type(fn).__call__
        inst_sig: dict[str, Any] = {
            "kind": "callable_instance",
            "class": f"{type(fn).__module__}.{type(fn).__qualname__}",
            "state": _instance_state_sig(fn, next_seen),
        }
        if callable(call_impl):
            inst_sig["call"] = _external_callable_source_sig(call_impl, next_seen)
        wrapped_attr = getattr(fn, "__wrapped__", None)
        if wrapped_attr is not None:
            inst_sig["wrapped"] = _external_callable_source_sig(wrapped_attr, next_seen)
        return inst_sig

    target_fn = fn
    wrapped = getattr(fn, "__wrapped__", None)
    if wrapped is not None and not hasattr(fn, "__code__"):
        target_fn = wrapped
        if id(target_fn) in next_seen:
            return {"__cycle__": type(target_fn).__qualname__}
        next_seen = next_seen | {id(target_fn)}

    mod_name = str(getattr(target_fn, "__module__", "") or "")
    qualname = str(
        getattr(target_fn, "__qualname__", "")
        or getattr(target_fn, "__name__", "")
        or f"{type(target_fn).__module__}.{type(target_fn).__qualname__}"
    )
    sig: dict[str, Any] = {"qualname": qualname}
    code_obj = getattr(target_fn, "__code__", None)
    is_lambda = qualname.endswith("<lambda>")

    fb = _resolve_callable_file_bytes(target_fn)
    if fb is not None:
        raw_bytes, resolved_path = fb
        if mod_name and mod_name != "__main__" and not mod_name.startswith("_sleek_user_"):
            sig["module"] = mod_name
        sig["mod_sha256"] = _normalized_source_sha256(raw_bytes, filename=resolved_path)
        _deps, deps_sha = _resolve_ast_deps(resolved_path, root_bytes=raw_bytes)
        if deps_sha:
            sig["deps_sha256"] = deps_sha
        if is_lambda:
            ast_sha = _ast_callable_node_sha256(raw_bytes, resolved_path, code_obj, qualname)
            if ast_sha is not None:
                sig["ast_sha256"] = ast_sha
            elif isinstance(code_obj, types.CodeType):
                sig["code_sha256"] = hashlib.sha256(
                    _canonical_json(_code_obj_sig(code_obj, include_bytecode=True)).encode("utf-8")
                ).hexdigest()
        else:
            src_ok = False
            with contextlib.suppress(OSError, TypeError, IndentationError, SyntaxError, tokenize.TokenError):
                src = textwrap.dedent(inspect.getsource(target_fn))
                sig["src_sha256"] = _normalized_source_sha256(src.encode("utf-8"), filename=qualname)
                src_ok = True
            if not src_ok:
                ast_sha = _ast_callable_node_sha256(raw_bytes, resolved_path, code_obj, qualname)
                if ast_sha is not None:
                    sig["ast_sha256"] = ast_sha
                elif isinstance(code_obj, types.CodeType):
                    sig["code_sha256"] = hashlib.sha256(
                        _canonical_json(_code_obj_sig(code_obj, include_bytecode=True)).encode("utf-8")
                    ).hexdigest()
    else:
        if mod_name:
            sig["module"] = mod_name
        src_hashed = False
        with contextlib.suppress(OSError, TypeError, IndentationError, SyntaxError, tokenize.TokenError):
            src = textwrap.dedent(inspect.getsource(target_fn))
            sig["src_sha256"] = _normalized_source_sha256(src.encode("utf-8"), filename=qualname)
            src_hashed = True
        if (not src_hashed) or is_lambda:
            if isinstance(code_obj, types.CodeType):
                sig["code_sha256"] = hashlib.sha256(
                    _canonical_json(_code_obj_sig(code_obj, include_bytecode=True)).encode("utf-8")
                ).hexdigest()
            elif not src_hashed:
                sig["type"] = f"{type(target_fn).__module__}.{type(target_fn).__qualname__}"

    defaults = getattr(target_fn, "__defaults__", None)
    if defaults is not None:
        sig["defaults"] = _safe_spec_value(defaults, next_seen)
    kwdefaults = getattr(target_fn, "__kwdefaults__", None)
    if kwdefaults is not None:
        sig["kwdefaults"] = _safe_spec_value(kwdefaults, next_seen)

    closure = getattr(target_fn, "__closure__", None)
    if closure:
        cells: list[Any] = []
        for cell in closure:
            try:
                cv = cell.cell_contents
            except ValueError:
                cells.append({"__empty_cell__": True})
            else:
                cells.append(_safe_spec_value(cv, next_seen))
        sig["closure"] = cells
    return sig


def _external_spec_hash(ext: Any, *, target: str, allow_spill: bool) -> str:
    """Hash canonical ``ExternalKernel`` spec metadata & builder source (never calls ``source_hash()``)."""
    from .dsl.external import _CuteFactoryCompiler

    comp = getattr(ext, "compile_fn", None)
    is_factory = isinstance(comp, _CuteFactoryCompiler)
    decl = getattr(ext, "contract", None)
    contract_sig: dict[str, Any] | None = None
    if decl is not None:
        contract_sig = {
            "key": str(getattr(decl, "key", "")),
            "symbol": str(getattr(decl, "symbol", "")),
            "note": str(getattr(decl, "note", "")),
            "arguments": [
                {
                    "name": str(a.name),
                    "dtype": [str(x) for x in a.dtype] if isinstance(a.dtype, tuple) else str(a.dtype),
                    "dims": [d if isinstance(d, int) else str(d) for d in a.dims],
                    "role": str(a.role),
                    "note": str(a.note),
                }
                for a in (getattr(decl, "arguments", ()) or ())
            ],
            "extents": [
                {
                    "dim": str(e.dim),
                    "rule": str(e.rule),
                    "value": _safe_spec_value(e.value),
                    "why": str(e.why),
                }
                for e in (getattr(decl, "extents", ()) or ())
            ],
            "preconditions": [
                {
                    "name": str(p.name),
                    "where": str(p.where),
                    "why": str(p.why),
                    "check": _external_callable_source_sig(p.check) if callable(p.check) else None,
                }
                for p in (getattr(decl, "preconditions", ()) or ())
            ],
        }

    builder_fn = comp.host_factory if is_factory else comp
    ctl_fn = getattr(ext, "control_compile_fn", None)
    payload: dict[str, Any] = {
        "schema": "sleek.ext.spec.v1",
        "name": str(ext.name),
        "target": str(target),
        "allow_spill": bool(allow_spill),
        "symbol": str(getattr(ext, "symbol", "") or ""),
        "family": str(getattr(ext, "family", "external") or "external"),
        "contract": contract_sig,
        "default_dims": _safe_spec_value(getattr(ext, "default_dims", None)),
        "default_scalars": _safe_spec_value(getattr(ext, "default_scalars", None)),
        "checks": _safe_spec_value(getattr(ext, "checks", None)),
        "is_cute_factory": bool(is_factory),
        "compile_options": str(comp.compile_options) if is_factory else "",
        "factory_default_scalars": _safe_spec_value(comp.default_scalars) if is_factory else None,
        "builder": _external_callable_source_sig(builder_fn) if builder_fn is not None else None,
        "control_builder": _external_callable_source_sig(ctl_fn) if ctl_fn is not None else None,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _load_offline_index(idx_path: Path) -> dict[str, dict[str, Any]]:
    if not idx_path.is_file():
        return {}
    try:
        doc = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return {}
    if not isinstance(doc, dict) or doc.get("schema") != _OFFLINE_INDEX_SCHEMA:
        return {}
    entries = doc.get("entries")
    return entries if isinstance(entries, dict) else {}


def _update_offline_index(root: Path, target: str, logical_key: str, entry: Mapping[str, Any]) -> None:
    idx_path = offline_index_path(root, target)
    with _aot_entry_lock(idx_path.parent / ".offline_index"):
        entries = _load_offline_index(idx_path)
        entries[str(logical_key)] = dict(entry)
        doc = {"schema": _OFFLINE_INDEX_SCHEMA, "target": str(target), "entries": entries}
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = idx_path.parent / f"{idx_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, idx_path)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise


def pin_offline_index(
    cache_dir: str | Path,
    target: str,
    entries: Mapping[str, Mapping[str, Any]],
) -> Path:
    """Atomically write/merge a pinned ``offline_index.json`` for ``target`` under ``cache_dir``."""
    root = Path(cache_dir)
    target_dir = _safe_entry_dir(root, str(target), "offline_index.target")
    idx_path = target_dir / "offline_index.json"
    with _aot_entry_lock(idx_path.parent / ".offline_index"):
        merged = _load_offline_index(idx_path)
        for lk, val in entries.items():
            merged[str(lk)] = dict(val)
        doc = {"schema": _OFFLINE_INDEX_SCHEMA, "target": str(target), "entries": merged}
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = idx_path.parent / f"{idx_path.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            tmp.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")
            os.replace(tmp, idx_path)
        except BaseException:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise
    return idx_path


def _sanitize_export_name(raw_name: str) -> str:
    """Sanitize a factory/export name into a clean C identifier without any ``cutlass`` substring (#3389)."""
    cleaned = _C_IDENT_RE.sub("_", str(raw_name)).strip("_") or "kernel"
    if cleaned[0].isdigit():
        cleaned = f"k_{cleaned}"
    return _CUTLASS_SUBSTR_RE.sub("slk", cleaned)


def _canonical_json(obj: Any) -> str:
    """Serialize JSON-compatible kwargs/specs deterministically (normalizing tuples to lists)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


_DEFAULT_SPILL_FREE_LADDER: tuple[int | None, ...] = (64, 80, 96, 128, None)
_MAX_REGS_KEY_RE = re.compile(r"^(?:default|sm_[1-9]\d{2,}[af]?|sm_[1-9]\dx)$")
_SM_BASE_ARCH_RE = re.compile(r"^(sm_\d+)[a-z]+$")
_SM_GEN_FAMILY_RE = re.compile(r"^sm_(\d{2})\d[a-z]*$")


def _validate_max_regs_value(value: Any, *, context: str = "max_regs") -> int | None:
    """Validate a single register-budget value (``None`` or ``int`` in ``[16, 255]``, rejecting ``bool``)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{context}: max_regs must be an int in [16, 255] or None, got bool ({value!r})")
    try:
        iv = operator.index(value)
    except TypeError as exc:
        raise TypeError(
            f"{context}: max_regs must be an int in [16, 255] or None, got {type(value).__name__} ({value!r})"
        ) from exc
    if not (16 <= iv <= 255):
        raise ValueError(f"{context}: max_regs must be in [16, 255], got {value!r}")
    return int(iv)


def _validate_min_blocks_per_mp(value: Any, *, context: str = "min_blocks_per_mp") -> int | None:
    """Validate optional ``min_blocks_per_mp`` launch bound (``None`` or ``int`` in ``[1, 32]``, rejecting ``bool``)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise TypeError(f"{context}: min_blocks_per_mp must be an int in [1, 32] or None, got bool ({value!r})")
    try:
        iv = operator.index(value)
    except TypeError as exc:
        raise TypeError(
            f"{context}: min_blocks_per_mp must be an int in [1, 32] or None, got {type(value).__name__} ({value!r})"
        ) from exc
    if not (1 <= iv <= 32):
        raise ValueError(f"{context}: min_blocks_per_mp must be in [1, 32], got {value!r}")
    return int(iv)


def resolve_target_max_regs(
    max_regs: int | Mapping[str, int | None] | None,
    target: str | None,
) -> int | None:
    """Resolve ``max_regs`` (scalar ``int | None`` or target-keyed ``Mapping``) for ``target``.

    Mapping resolution order (case-insensitive keys):
      1. Exact target (e.g. ``"sm_107f"``, ``"sm_100f"``, ``"sm_120a"``)
      2. Base SM prefix without feature suffix (e.g. ``"sm_107"``, ``"sm_100"``, ``"sm_120"``)
      3. Generation family wildcard (e.g. ``"sm_10x"``, ``"sm_12x"``)
      4. ``"default"``
      5. ``None`` when unmatched.

    Validates every mapping key/value up front, rejecting ``bool`` / non-integers with
    ``TypeError`` and budgets outside ``[16, 255]`` with ``ValueError``.
    """
    if max_regs is None:
        return None
    if not isinstance(max_regs, Mapping):
        return _validate_max_regs_value(max_regs, context="resolve_target_max_regs")

    norm: dict[str, int | None] = {}
    for raw_k, raw_v in max_regs.items():
        if not isinstance(raw_k, str):
            raise TypeError(
                f"resolve_target_max_regs: mapping key must be str, got {type(raw_k).__name__} ({raw_k!r})"
            )
        nk = raw_k.strip().lower()
        if not nk or _MAX_REGS_KEY_RE.match(nk) is None:
            raise ValueError(
                f"resolve_target_max_regs: invalid Blackwell+ target key {raw_k!r} "
                "(expected 'default', 'sm_10x'/'sm_12x', or 'sm_100[a|f]'/'sm_103[a|f]'/'sm_107[a|f]'/'sm_120[a|f]'/'sm_121[a|f]')"
            )
        val = _validate_max_regs_value(raw_v, context=f"resolve_target_max_regs[{raw_k!r}]")
        if nk in norm and norm[nk] != val:
            raise ValueError(
                f"resolve_target_max_regs: conflicting values for normalized key {nk!r}: {norm[nk]!r} vs {val!r}"
            )
        norm[nk] = val

    tgt = str(target or "").strip().lower()
    if tgt:
        if tgt in norm:
            return norm[tgt]
        m_base = _SM_BASE_ARCH_RE.match(tgt)
        if m_base is not None:
            base = m_base.group(1)
            if base in norm:
                return norm[base]
        m_gen = _SM_GEN_FAMILY_RE.match(tgt)
        if m_gen is not None:
            fam = f"sm_{m_gen.group(1)}x"
            if fam in norm:
                return norm[fam]
    if "default" in norm:
        return norm["default"]
    return None


def _is_zero_spill(sb: Any) -> bool:
    """Return True iff ``sb`` is a verified integer 0 B stack measurement (rejecting bool/None)."""
    return isinstance(sb, int) and not isinstance(sb, bool) and sb == 0


def _has_spill(sb: Any) -> bool:
    """Return True iff ``sb`` is a verified positive integer local-memory spill."""
    return isinstance(sb, int) and not isinstance(sb, bool) and sb > 0


def _resolve_spill_free_candidates(
    initial_max_regs: int | None,
    spill_free_fallback: bool | Sequence[int | None],
) -> tuple[tuple[int | None, ...], bool, tuple[int | None, ...] | bool]:
    """Return ``(candidates, require_zero_spill, normalized_fallback_arg)`` for ``spill_free_fallback``."""
    if isinstance(spill_free_fallback, bool):
        if not spill_free_fallback:
            return (initial_max_regs,), False, False
        raw_ladder = _DEFAULT_SPILL_FREE_LADDER
        norm_arg: tuple[int | None, ...] | bool = True
    else:
        if isinstance(spill_free_fallback, (str, bytes, bytearray)) or not isinstance(spill_free_fallback, Sequence):
            raise TypeError(
                "spill_free_fallback must be bool or a sequence of int/None register budgets, "
                f"got {type(spill_free_fallback).__name__}"
            )
        raw_ladder = tuple(
            _validate_max_regs_value(v, context="spill_free_fallback") for v in spill_free_fallback
        )
        if not raw_ladder:
            return (initial_max_regs,), False, False
        norm_arg = raw_ladder

    cands: list[int | None] = [initial_max_regs]
    if initial_max_regs is not None:
        for cand in raw_ladder:
            if cand is not None and cand <= initial_max_regs:
                continue
            if cand not in cands:
                cands.append(cand)
    return tuple(cands), True, norm_arg


def _resolve_module_source_bytes(mod_name: str, mod_file: str | Path | None = None) -> tuple[bytes, str | None]:
    """Read raw source bytes of ``mod_name`` without importing ``cutlass``."""
    if mod_file is not None:
        p = Path(mod_file).expanduser().resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Module source file not found: {p}")
        return p.read_bytes(), str(p)
    loaded = sys.modules.get(mod_name)
    if loaded is not None:
        lf = getattr(loaded, "__file__", None)
        if lf and os.path.isfile(lf):
            p = Path(lf).resolve()
            return p.read_bytes(), str(p)
    spec = importlib.util.find_spec(mod_name)
    if spec is not None and spec.origin and os.path.isfile(spec.origin):
        p = Path(spec.origin).resolve()
        return p.read_bytes(), str(p)
    raise ModuleNotFoundError(f"Cannot locate source file for module {mod_name!r}")


# ---------------------------------------------------------------------------
# Pruned, Stat-Memoized, Normalized & Symbol-Level AST-Transitive Dep Hashing
# ---------------------------------------------------------------------------

_SLEEK_PKG_ROOT: Path = Path(__file__).resolve().parent

_AST_DEP_EXACT_PRUNE: frozenset[str] = frozenset({"sleek", "sleek.quant"})

_AST_DEP_PREFIX_PRUNE: tuple[str, ...] = (
    "sleek._aot",
    "sleek._hosted_launch",
    "sleek._capture",
    "sleek._native",
    "sleek._errors",
    "sleek._tensor",
    "sleek._tensor_checks",
    "sleek.cuda",
    "sleek.ptx",
    "sleek.hosted",
    "sleek.kernels",
    "sleek._compile",
    "sleek.dsl._core.artefacts",
    "sleek.dsl._core.catalog",
    "sleek.dsl._device.compile",
    "sleek.dsl._core.ws.verify",
    "sleek.dsl._core.ws.skeleton",
    "sleek.dsl._core.plan",
    "sleek.dsl._core.graph",
    "sleek.dsl._core.lfam",
    "sleek.dsl.external",
    "sleek.dsl.inspect",
    "sleek.dsl._verify",
    "sleek.dsl._oracle",
)

# High-blast shared helper modules eligible for sound per-symbol transitive intra-file closure.
_HIGH_BLAST_SHARED_RELPATHS: frozenset[str] = frozenset(
    {
        "dsl/_core/base.py",
        "dsl/_core/target_caps.py",
        "dsl/_core/arch_ops.py",
        "dsl/_core/emit/_ptx_intrinsics.py",
        "dsl/_device/arch_ops.py",
    }
)

_DYNAMIC_GLOBAL_CALLS: frozenset[str] = frozenset(
    {"exec", "eval", "globals", "locals", "vars", "__import__", "import_module"}
)

_AST_DEP_STAT_LOCK = threading.Lock()
# (pkg_root_str, abs_path_str) -> (raw_sha256, _ParsedAstDepEntry)
_AST_DEP_STAT_CACHE: dict[tuple[str, str], tuple[str, Any]] = {}
# raw_sha256 -> normalized_ast_sha256
_NORM_SOURCE_SHA_CACHE: dict[str, str] = {}


def _is_docstring_stmt(stmt: Any) -> bool:
    import ast

    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _strip_docstrings(tree: Any) -> Any:
    """Strip leading docstrings in place (call only when ``__doc__`` is not referenced)."""
    import ast

    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and _is_docstring_stmt(node.body[0]):
                if len(node.body) > 1:
                    node.body = node.body[1:]
                elif isinstance(node, ast.Module):
                    node.body = []
                else:
                    node.body = [ast.Pass()]
    return tree


def _uses_dunder_doc(tree: Any) -> bool:
    import ast

    return any(isinstance(n, ast.Name) and n.id == "__doc__" for n in ast.walk(tree))


def _normalized_source_sha256(raw: bytes, filename: str = "<module>") -> str:
    """Hash normalized Python AST (comments, whitespace, line numbers, and unused docstrings stripped).

    Falls back cleanly to raw SHA-256 on ``SyntaxError``. Memoized by raw SHA-256.
    """
    import ast

    raw_sha = hashlib.sha256(raw).hexdigest()
    with _AST_DEP_STAT_LOCK:
        hit = _NORM_SOURCE_SHA_CACHE.get(raw_sha)
    if hit is not None:
        return hit
    try:
        tree = ast.parse(raw.decode("utf-8", errors="replace"), filename=filename)
        if not _uses_dunder_doc(tree):
            _strip_docstrings(tree)
        norm_sha = hashlib.sha256(
            _canonical_ast_text(tree).encode("utf-8")
        ).hexdigest()
    except SyntaxError:
        norm_sha = raw_sha
    with _AST_DEP_STAT_LOCK:
        _NORM_SOURCE_SHA_CACHE[raw_sha] = norm_sha
    return norm_sha


def _is_pruned_sleek_mod(mod: str) -> bool:
    if mod in _AST_DEP_EXACT_PRUNE:
        return True
    for pfx in _AST_DEP_PREFIX_PRUNE:
        if mod == pfx or mod.startswith(pfx + "."):
            return True
    return False


def _resolve_sleek_mod_to_file(mod: str, pkg_root: Path, *, allow_init: bool = False) -> Path | None:
    """Map an absolute ``sleek.*`` module name to its ``.py`` path (``__init__.py`` only when ``allow_init=True``)."""
    if not mod or not mod.startswith("sleek.") or _is_pruned_sleek_mod(mod):
        return None
    parts = mod.split(".")[1:]
    if not parts or any(not part or part in (".", "..") for part in parts):
        return None
    cand = pkg_root.joinpath(*parts[:-1], parts[-1] + ".py")
    if cand.is_file():
        resolved = cand.resolve()
        if resolved.name != "__init__.py":
            return resolved
    if allow_init:
        init_cand = pkg_root.joinpath(*parts, "__init__.py")
        if init_cand.is_file():
            return init_cand.resolve()
    return None


def _is_shared_high_blast_file(path: Path, pkg_root: Path) -> bool:
    try:
        rel = path.relative_to(pkg_root).as_posix()
    except ValueError:
        return False
    return rel in _HIGH_BLAST_SHARED_RELPATHS


def _ast_import_bindings(
    node: Any,
    pkg_parts: list[str] | None,
    pkg_root: Path,
    self_path: Path,
) -> tuple[list[tuple[str, Path, str | None]], dict[str, Path], bool]:
    """Extract ``(local_name, dep_path, imported_sym_or_None)`` bindings and module aliases."""
    import ast

    sym_bindings: list[tuple[str, Path, str | None]] = []
    mod_aliases: dict[str, Path] = {}
    has_star = False
    if isinstance(node, ast.Import):
        for alias in node.names:
            resolved = _resolve_sleek_mod_to_file(alias.name, pkg_root)
            if resolved is not None and resolved != self_path:
                bound = alias.asname or alias.name.split(".")[0]
                if alias.asname:
                    mod_aliases[alias.asname] = resolved
                elif "." not in alias.name:
                    mod_aliases[alias.name] = resolved
                sym_bindings.append((bound, resolved, None))
    elif isinstance(node, ast.ImportFrom):
        base: str | None = None
        if node.level == 0:
            base = node.module or ""
            if not (base == "sleek" or base.startswith("sleek.")):
                return [], {}, False
        elif pkg_parts is not None:
            up = node.level - 1
            if up < len(pkg_parts):
                parent = ".".join(pkg_parts[: len(pkg_parts) - up])
                base = f"{parent}.{node.module}" if node.module else parent
        if base is None:
            return [], {}, False
        base_file = _resolve_sleek_mod_to_file(base, pkg_root) if base.startswith("sleek.") else None
        base_init = (
            _resolve_sleek_mod_to_file(base, pkg_root, allow_init=True)
            if (base_file is None and base.startswith("sleek."))
            else None
        )
        if base_file == self_path:
            base_file = None
        if base_init == self_path:
            base_init = None
        for alias in node.names:
            if alias.name == "*":
                has_star = True
                target_f = base_file if base_file is not None else base_init
                if target_f is not None:
                    sym_bindings.append(("*", target_f, None))
                continue
            sub_mod = f"{base}.{alias.name}" if base else alias.name
            sub_file = _resolve_sleek_mod_to_file(sub_mod, pkg_root)
            if sub_file is not None and sub_file != self_path:
                local_name = alias.asname or alias.name
                mod_aliases[local_name] = sub_file
                sym_bindings.append((local_name, sub_file, None))
            elif base_file is not None:
                local_name = alias.asname or alias.name
                sym_bindings.append((local_name, base_file, alias.name))
            elif base_init is not None:
                # Only attribute to package __init__.py when alias is not a subpackage directory.
                sub_parts = sub_mod.split(".")[1:]
                subpkg_init = pkg_root.joinpath(*sub_parts, "__init__.py")
                if not subpkg_init.is_file():
                    local_name = alias.asname or alias.name
                    sym_bindings.append((local_name, base_init, alias.name))
    return sym_bindings, mod_aliases, has_star


def _collect_dep_sym_reqs_in_nodes(
    nodes: Sequence[Any],
    pkg_parts: list[str] | None,
    pkg_root: Path,
    self_path: Path,
    *,
    extra_mod_aliases: Mapping[str, Path] | None = None,
) -> tuple[dict[Path, frozenset[str] | None], bool]:
    """Collect ``{dep_path: frozenset(used_syms) | None}`` from ``nodes`` (``None`` = whole module)."""
    import ast

    reqs: dict[Path, set[str] | None] = {}
    mod_aliases: dict[str, Path] = dict(extra_mod_aliases or {})
    dyn_aliases: set[str] = set()
    sys_aliases: set[str] = {"sys"}
    sys_modules_aliases: set[str] = set()
    dyn_mod_aliases: set[str] = {"builtins", "importlib"}
    has_dynamic = False

    def _add_req(dep_p: Path, sym: str | None) -> None:
        if dep_p == self_path:
            return
        if sym is None:
            reqs[dep_p] = None
            return
        cur = reqs.get(dep_p, set())
        if cur is not None:
            cur.add(sym)
            reqs[dep_p] = cur

    def _ensure_dep(dep_p: Path) -> None:
        if dep_p != self_path and dep_p not in reqs:
            reqs[dep_p] = set()

    for root_node in nodes:
        for n in ast.walk(root_node):
            if isinstance(n, ast.Import):
                for alias in n.names:
                    local = alias.asname or alias.name.split(".")[0]
                    if alias.name == "sys":
                        sys_aliases.add(local)
                    elif alias.name in ("builtins", "importlib"):
                        dyn_mod_aliases.add(local)
            elif isinstance(n, ast.ImportFrom) and n.level == 0:
                mod = n.module or ""
                for alias in n.names:
                    local = alias.asname or alias.name
                    if alias.name in _DYNAMIC_GLOBAL_CALLS:
                        dyn_aliases.add(local)
                    elif mod == "sys" and alias.name == "modules":
                        sys_modules_aliases.add(local)
                    elif mod in ("builtins", "importlib") and alias.name == "*":
                        has_dynamic = True

    # Propagate aliases of sys.modules (e.g. `m = sys.modules; m["sleek.sub"]`).
    _alias_changed = True
    while _alias_changed:
        _alias_changed = False
        for root_node in nodes:
            for n in ast.walk(root_node):
                if isinstance(n, ast.Assign):
                    val = n.value
                    tgt_list = n.targets
                elif isinstance(n, ast.AnnAssign) and n.value is not None:
                    val = n.value
                    tgt_list = [n.target]
                else:
                    continue
                is_sys_mods = (isinstance(val, ast.Name) and val.id in sys_modules_aliases) or (
                    isinstance(val, ast.Attribute)
                    and val.attr == "modules"
                    and isinstance(val.value, ast.Name)
                    and val.value.id in sys_aliases
                )
                if not is_sys_mods:
                    continue
                for tgt in tgt_list:
                    if isinstance(tgt, ast.Name) and tgt.id not in sys_modules_aliases:
                        sys_modules_aliases.add(tgt.id)
                        _alias_changed = True

    for root_node in nodes:
        for n in ast.walk(root_node):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                binds, aliases, star = _ast_import_bindings(n, pkg_parts, pkg_root, self_path)
                if star:
                    has_dynamic = True
                for _local, dp, sym in binds:
                    if sym is None:
                        _ensure_dep(dp)
                        if star:
                            _add_req(dp, None)
                    else:
                        _add_req(dp, sym)
                mod_aliases.update(aliases)
            elif isinstance(n, ast.Subscript):
                val = n.value
                if isinstance(val, ast.Name) and val.id in sys_modules_aliases:
                    has_dynamic = True
                elif isinstance(val, ast.Attribute) and val.attr == "modules" and isinstance(val.value, ast.Name) and val.value.id in sys_aliases:
                    has_dynamic = True
            elif isinstance(n, ast.Call):
                fn = n.func
                if isinstance(fn, ast.Name):
                    nm: str | None = fn.id
                    if nm in _DYNAMIC_GLOBAL_CALLS or nm in dyn_aliases:
                        has_dynamic = True
                elif isinstance(fn, ast.Attribute):
                    nm = fn.attr
                    if nm in _DYNAMIC_GLOBAL_CALLS:
                        has_dynamic = True
                    elif isinstance(fn.value, ast.Name) and fn.value.id in dyn_mod_aliases and nm in _DYNAMIC_GLOBAL_CALLS:
                        has_dynamic = True
                else:
                    nm = None
                if nm in ("getattr", "setattr") and n.args:
                    a0 = n.args[0]
                    if isinstance(a0, ast.Name) and (a0.id in mod_aliases or a0.id in sys_modules_aliases):
                        if a0.id in mod_aliases:
                            _add_req(mod_aliases[a0.id], None)
                        else:
                            has_dynamic = True
                    elif isinstance(a0, ast.Attribute) and a0.attr == "modules":
                        has_dynamic = True

    if mod_aliases:
        attr_value_ids: set[int] = set()
        for root_node in nodes:
            for n in ast.walk(root_node):
                if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                    dep_p = mod_aliases.get(n.value.id)
                    if dep_p is not None:
                        attr_value_ids.add(id(n.value))
                        _add_req(dep_p, n.attr)
        for root_node in nodes:
            for n in ast.walk(root_node):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in mod_aliases:
                    if id(n) not in attr_value_ids:
                        _add_req(mod_aliases[n.id], None)

    out: dict[Path, frozenset[str] | None] = {}
    for dp, val in sorted(reqs.items(), key=lambda kv: kv[0]):
        if val is None or has_dynamic:
            out[dp] = None
        elif val:
            out[dp] = frozenset(val)
        else:
            out[dp] = None
    return out, has_dynamic


def _target_names_of(target: Any) -> list[str]:
    import ast

    out: list[str] = []
    if isinstance(target, ast.Name):
        out.append(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            out.extend(_target_names_of(elt))
    elif isinstance(target, ast.Starred):
        out.extend(_target_names_of(target.value))
    return out


def _has_non_name_target(target: Any) -> bool:
    import ast

    if isinstance(target, ast.Name):
        return False
    if isinstance(target, (ast.Tuple, ast.List)):
        return any(_has_non_name_target(elt) for elt in target.elts)
    if isinstance(target, ast.Starred):
        return _has_non_name_target(target.value)
    return True


@dataclass
class _ParsedAstDepEntry:
    raw_sha: str
    norm_sha: str
    direct_deps: tuple[Path, ...]
    direct_sym_reqs: dict[Path, frozenset[str] | None]
    is_shared_symbol_eligible: bool
    is_dynamic_full: bool
    sym_ast_sha: dict[str, str]
    sym_refs: dict[str, frozenset[str]]
    sym_dep_reqs: dict[str, dict[Path, frozenset[str] | None]]
    sym_reexports: dict[str, tuple[Path, str | None]]
    always_syms: frozenset[str]
    closure_cache: dict[Any, tuple[str, dict[Path, frozenset[str] | None]]]


def _parse_ast_dep_entry(
    raw: bytes,
    file_path: Path,
    pkg_root: Path,
) -> _ParsedAstDepEntry:
    """Parse ``raw`` once into normalized AST digest, direct deps, and (if eligible) per-symbol tables."""
    import ast

    raw_sha = hashlib.sha256(raw).hexdigest()
    try:
        rel = file_path.relative_to(pkg_root)
        pkg_parts: list[str] | None = ["sleek", *rel.parent.parts]
    except ValueError:
        pkg_parts = None

    try:
        tree = ast.parse(raw.decode("utf-8", errors="replace"), filename=str(file_path))
    except SyntaxError:
        return _ParsedAstDepEntry(
            raw_sha=raw_sha,
            norm_sha=raw_sha,
            direct_deps=(),
            direct_sym_reqs={},
            is_shared_symbol_eligible=False,
            is_dynamic_full=True,
            sym_ast_sha={},
            sym_refs={},
            sym_dep_reqs={},
            sym_reexports={},
            always_syms=frozenset(),
            closure_cache={},
        )

    if not _uses_dunder_doc(tree):
        _strip_docstrings(tree)
    norm_sha = hashlib.sha256(
        _canonical_ast_text(tree).encode("utf-8")
    ).hexdigest()

    direct_sym_reqs, has_dynamic = _collect_dep_sym_reqs_in_nodes(
        [tree], pkg_parts, pkg_root, file_path
    )
    direct_deps = tuple(sorted(direct_sym_reqs.keys()))

    eligible = _is_shared_high_blast_file(file_path, pkg_root) and (not has_dynamic)
    if not eligible:
        return _ParsedAstDepEntry(
            raw_sha=raw_sha,
            norm_sha=norm_sha,
            direct_deps=direct_deps,
            direct_sym_reqs=direct_sym_reqs,
            is_shared_symbol_eligible=False,
            is_dynamic_full=has_dynamic,
            sym_ast_sha={},
            sym_refs={},
            sym_dep_reqs={},
            sym_reexports={},
            always_syms=frozenset(),
            closure_cache={},
        )

    sym_nodes: dict[str, list[Any]] = {}
    sym_reexports: dict[str, tuple[Path, str | None]] = {}
    top_mod_aliases: dict[str, Path] = {}
    always_nodes: list[Any] = []
    dyn_full = False

    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            binds, aliases, star = _ast_import_bindings(stmt, pkg_parts, pkg_root, file_path)
            if star:
                dyn_full = True
            top_mod_aliases.update(aliases)
            for local_name, dp, imp_sym in binds:
                sym_reexports[local_name] = (dp, imp_sym)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            sym_nodes.setdefault(stmt.name, []).append(stmt)
        elif isinstance(stmt, ast.Assign):
            names: list[str] = []
            mixed_non_name = False
            for t in stmt.targets:
                names.extend(_target_names_of(t))
                if _has_non_name_target(t):
                    mixed_non_name = True
            if not names or mixed_non_name:
                always_nodes.append(stmt)
            for nm in names:
                sym_nodes.setdefault(nm, []).append(stmt)
        elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
            names = _target_names_of(stmt.target)
            if not names or _has_non_name_target(stmt.target):
                always_nodes.append(stmt)
            for nm in names:
                sym_nodes.setdefault(nm, []).append(stmt)
        elif isinstance(stmt, ast.Pass):
            continue
        elif isinstance(stmt, ast.Expr):
            always_nodes.append(stmt)
        else:
            always_nodes.append(stmt)
            dyn_full = True

    if dyn_full:
        return _ParsedAstDepEntry(
            raw_sha=raw_sha,
            norm_sha=norm_sha,
            direct_deps=direct_deps,
            direct_sym_reqs=direct_sym_reqs,
            is_shared_symbol_eligible=True,
            is_dynamic_full=True,
            sym_ast_sha={},
            sym_refs={},
            sym_dep_reqs={},
            sym_reexports={},
            always_syms=frozenset(),
            closure_cache={},
        )

    always_syms: set[str] = set()
    if always_nodes:
        sym_nodes["__top__"] = always_nodes
        always_syms.add("__top__")

    sym_ast_sha: dict[str, str] = {}
    sym_refs: dict[str, frozenset[str]] = {}
    sym_dep_reqs: dict[str, dict[Path, frozenset[str] | None]] = {}

    for sym_name, s_nodes in sym_nodes.items():
        h = hashlib.sha256()
        refs: set[str] = set()
        for sn in s_nodes:
            h.update(_canonical_ast_text(sn).encode("utf-8"))
            h.update(b"\n")
            for sub in ast.walk(sn):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    refs.add(sub.id)
        sym_ast_sha[sym_name] = h.hexdigest()
        sym_refs[sym_name] = frozenset(refs)

        local_aliases = {k: v for k, v in top_mod_aliases.items() if k in refs}
        sub_reqs, sub_dyn = _collect_dep_sym_reqs_in_nodes(
            s_nodes, pkg_parts, pkg_root, file_path, extra_mod_aliases=local_aliases
        )
        merged_reqs: dict[Path, set[str] | None] = {
            dp: (None if v is None else set(v)) for dp, v in sub_reqs.items()
        }
        for ref_name in refs:
            rx = sym_reexports.get(ref_name)
            if rx is None:
                continue
            dp, imp_sym = rx
            if dp == file_path:
                continue
            if sub_dyn:
                merged_reqs[dp] = None
            elif imp_sym is not None:
                cur = merged_reqs.get(dp, set())
                if cur is not None:
                    cur.add(imp_sym)
                    merged_reqs[dp] = cur
            elif dp not in merged_reqs:
                merged_reqs[dp] = None
        sym_dep_reqs[sym_name] = {
            dp: (None if v is None else frozenset(v)) for dp, v in sorted(merged_reqs.items(), key=lambda kv: kv[0])
        }

    return _ParsedAstDepEntry(
        raw_sha=raw_sha,
        norm_sha=norm_sha,
        direct_deps=direct_deps,
        direct_sym_reqs=direct_sym_reqs,
        is_shared_symbol_eligible=True,
        is_dynamic_full=False,
        sym_ast_sha=sym_ast_sha,
        sym_refs=sym_refs,
        sym_dep_reqs=sym_dep_reqs,
        sym_reexports=sym_reexports,
        always_syms=frozenset(always_syms),
        closure_cache={},
    )


def _compute_symbol_closure(
    entry: _ParsedAstDepEntry,
    requested_syms: frozenset[str] | None,
) -> tuple[str, dict[Path, frozenset[str] | None]]:
    """Return ``(digest_hex, downstream_dep_sym_reqs)`` for ``requested_syms`` on ``entry``."""
    if (not entry.is_shared_symbol_eligible) or entry.is_dynamic_full or requested_syms is None:
        return entry.norm_sha, entry.direct_sym_reqs

    ckey = requested_syms
    with _AST_DEP_STAT_LOCK:
        hit = entry.closure_cache.get(ckey)
    if hit is not None:
        return hit

    closed: set[str] = set()
    queue: list[str] = sorted(requested_syms | entry.always_syms)
    downstream: dict[Path, set[str] | None] = {}

    def _merge_down(dp: Path, syms: frozenset[str] | None) -> None:
        if syms is None:
            downstream[dp] = None
            return
        cur = downstream.get(dp, set())
        if cur is not None:
            cur.update(syms)
            downstream[dp] = cur

    while queue:
        sym = queue.pop()
        if sym in closed:
            continue
        if sym in entry.sym_ast_sha:
            closed.add(sym)
            for dp, syms in entry.sym_dep_reqs.get(sym, {}).items():
                _merge_down(dp, syms)
            for ref in entry.sym_refs.get(sym, ()):
                if ref not in closed and (ref in entry.sym_ast_sha or ref in entry.sym_reexports):
                    queue.append(ref)
        elif sym in entry.sym_reexports:
            closed.add(sym)
            dp, imp_sym = entry.sym_reexports[sym]
            _merge_down(dp, None if imp_sym is None else frozenset((imp_sym,)))
        else:
            res = (entry.norm_sha, entry.direct_sym_reqs)
            with _AST_DEP_STAT_LOCK:
                entry.closure_cache[ckey] = res
            return res

    h = hashlib.sha256()
    h.update(b"sym-v1\n")
    for sym in sorted(closed):
        h.update(sym.encode("utf-8"))
        h.update(b"\0")
        if sym in entry.sym_ast_sha:
            h.update(entry.sym_ast_sha[sym].encode("ascii"))
        else:
            dp, imp_sym = entry.sym_reexports[sym]
            h.update(f"reexport:{dp.name}:{imp_sym or '*'}".encode("utf-8"))
        h.update(b"\n")
    final_down: dict[Path, frozenset[str] | None] = {
        dp: (None if v is None else frozenset(v)) for dp, v in sorted(downstream.items(), key=lambda kv: kv[0])
    }
    res = (h.hexdigest(), final_down)
    with _AST_DEP_STAT_LOCK:
        entry.closure_cache[ckey] = res
    return res


def _extract_direct_ast_deps(raw: bytes, file_path: Path, pkg_root: Path) -> tuple[Path, ...]:
    """Parse ``raw`` Python source and return sorted direct ``sleek.*`` dependency file paths."""
    return _parse_ast_dep_entry(raw, file_path, pkg_root).direct_deps


def _scan_ast_dep_entry(
    path: Path,
    *,
    pkg_root: Path,
    pkg_root_str: str,
    raw_bytes: bytes | None = None,
    already_resolved: bool = False,
) -> _ParsedAstDepEntry:
    resolved = path if already_resolved else path.resolve()
    res_str = str(resolved)
    ckey = (pkg_root_str, res_str)
    raw = raw_bytes if raw_bytes is not None else resolved.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    with _AST_DEP_STAT_LOCK:
        hit = _AST_DEP_STAT_CACHE.get(ckey)
        if hit is not None and hit[0] == raw_sha:
            return hit[1]
    entry = _parse_ast_dep_entry(raw, resolved, pkg_root)
    with _AST_DEP_STAT_LOCK:
        _AST_DEP_STAT_CACHE[ckey] = (raw_sha, entry)
    return entry


def _scan_ast_deps_file(
    path: Path,
    *,
    pkg_root: Path,
    pkg_root_str: str,
    raw_bytes: bytes | None = None,
    already_resolved: bool = False,
) -> tuple[str, tuple[Path, ...]]:
    """Return ``(norm_sha256_hex, direct_dep_paths)`` for ``path`` using a content-SHA256-keyed AST cache."""
    entry = _scan_ast_dep_entry(
        path,
        pkg_root=pkg_root,
        pkg_root_str=pkg_root_str,
        raw_bytes=raw_bytes,
        already_resolved=already_resolved,
    )
    return entry.norm_sha, entry.direct_deps


def _resolve_ast_deps(
    root_file: str | Path | None,
    *,
    dep_files: Sequence[str | Path] | None = None,
    root_bytes: bytes | None = None,
    pkg_root: Path | None = None,
) -> tuple[tuple[Path, ...], str]:
    """Resolve pruned, normalized, symbol-level AST-transitive ``sleek.*`` deps + explicit ``dep_files``.

    - Comments, whitespace, line numbers, and unused docstrings are stripped via ``ast.unparse``.
    - For the 5 high-blast shared helper modules, hashes only the transitive intra-file closure of
      referenced top-level symbols (falling back cleanly to the full normalized module hash on any
      dynamic construct, ``import *``, escaping module alias, unknown symbol, or ``SyntaxError``).
    - Returns ``((), "")`` when no transitive or explicit dependencies exist.
    """
    eff_root = _SLEEK_PKG_ROOT if pkg_root is None else Path(pkg_root).resolve()
    eff_root_str = str(eff_root)
    explicit_paths: list[Path] = []
    if dep_files is not None:
        if isinstance(dep_files, (str, bytes, os.PathLike)):
            raise TypeError(
                f"compile_cute_factory_aot: dep_files must be a sequence of file paths, got {type(dep_files).__name__}"
            )
        for item in dep_files:
            dp = Path(item).expanduser().resolve()
            if not dp.is_file():
                raise FileNotFoundError(f"compile_cute_factory_aot: dep_file not found: {dp}")
            explicit_paths.append(dp)

    explicit_set = set(explicit_paths)
    root_p = Path(root_file).expanduser().resolve() if root_file is not None else None

    req_syms: dict[Path, set[str] | None] = {}
    parent_of: dict[Path, Path] = {}
    queue: list[Path] = []

    def _enqueue_dep(dp: Path, syms: frozenset[str] | None, parent: Path | None) -> None:
        if dp == root_p:
            return
        if dp.name == "__init__.py" and syms is not None and len(syms) == 0:
            return
        if dp not in req_syms:
            req_syms[dp] = None if syms is None else set(syms)
            if parent is not None:
                parent_of[dp] = parent
            queue.append(dp)
            return
        existing = req_syms[dp]
        if existing is None:
            return
        if syms is None:
            req_syms[dp] = None
            queue.append(dp)
        elif not syms.issubset(existing):
            existing.update(syms)
            queue.append(dp)

    if root_p is not None and root_p.is_file():
        root_entry = _scan_ast_dep_entry(
            root_p,
            pkg_root=eff_root,
            pkg_root_str=eff_root_str,
            raw_bytes=root_bytes,
            already_resolved=True,
        )
        for d, syms in root_entry.direct_sym_reqs.items():
            _enqueue_dep(d, syms, root_p)

    for dp in explicit_paths:
        _enqueue_dep(dp, None, None)

    dep_digests: dict[Path, str] = {}
    while queue:
        cur = queue.pop()
        if cur not in req_syms:
            continue
        try:
            cur_entry = _scan_ast_dep_entry(
                cur,
                pkg_root=eff_root,
                pkg_root_str=eff_root_str,
                already_resolved=True,
            )
        except FileNotFoundError:
            if cur in explicit_set:
                raise
            with _AST_DEP_STAT_LOCK:
                _AST_DEP_STAT_CACHE.pop((eff_root_str, str(cur)), None)
                par = parent_of.get(cur)
                if par is not None:
                    _AST_DEP_STAT_CACHE.pop((eff_root_str, str(par)), None)
            req_syms.pop(cur, None)
            dep_digests.pop(cur, None)
            continue
        wanted = req_syms[cur]
        wanted_frozen = None if wanted is None else frozenset(wanted)
        cur_digest, downstream = _compute_symbol_closure(cur_entry, wanted_frozen)
        dep_digests[cur] = cur_digest
        for d, syms in downstream.items():
            _enqueue_dep(d, syms, cur)

    if not dep_digests:
        return (), ""

    labeled: list[tuple[tuple[int, str], Path, str]] = []
    for dep_path, dep_sha in dep_digests.items():
        try:
            rel_label = dep_path.relative_to(eff_root).as_posix()
            sort_key = (0, rel_label)
        except ValueError:
            rel_label = dep_path.as_posix()
            sort_key = (1, rel_label)
        labeled.append((sort_key, dep_path, dep_sha))
    labeled.sort(key=lambda item: item[0])

    h = hashlib.sha256()
    ordered_paths: list[Path] = []
    for (_grp, label), dep_path, dep_sha in labeled:
        h.update(label.encode("utf-8"))
        h.update(b"\0")
        h.update(dep_sha.encode("ascii"))
        h.update(b"\n")
        ordered_paths.append(dep_path)
    return tuple(ordered_paths), h.hexdigest()


# ---------------------------------------------------------------------------
# Artifact Record & GLIBC Check
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AotArtifact:
    """Cached ahead-of-time compiled kernel artifact ready for local or remote execution."""

    name: str
    target: str
    card: str
    program_hash: str
    plan_hash: str
    toolchain_sig: str
    cache_key: str
    so_path: Path
    header_path: Path
    manifest_path: Path
    ptx_norm: str
    ptx_bag: str
    lint: dict[str, Any] | None
    max_glibc: str
    compile_s: float
    cached: bool
    dsl_version: str = ""
    source_hash: str = ""
    regs: int | None = None
    stack_bytes: int | None = None
    insn_counts: dict[str, int] | None = None
    requested_target: str = ""
    total_instructions: int = 0
    device_elfs: int = 0
    sass_available: bool = False
    ptx_path: Path | None = None
    effective_max_regs: int | None = None
    min_blocks_per_mp: int | None = None

    def load_manifest(self) -> dict[str, Any]:
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def read_ptx(self) -> str:
        """Read the persisted compiled PTX text for this artifact from disk (zero worker/cutlass import)."""
        return dsl_ptx_for(self)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["so_path"] = str(self.so_path)
        d["header_path"] = str(self.header_path)
        d["manifest_path"] = str(self.manifest_path)
        if self.ptx_path is not None:
            d["ptx_path"] = str(self.ptx_path)
        return d


def default_aot_cache_dir() -> Path:
    """Default root directory for content-addressed AOT ``.so`` artifacts."""
    from .dsl._core.paths import sleek_home

    return Path(sleek_home()) / "cache" / "aot"


def check_glibc_max(binary_path: str | Path, *, max_ver: tuple[int, int] = (2, 39)) -> str:
    """Verify every GLIBC symbol in ``binary_path`` is <= ``max_ver`` (Ubuntu 24.04 = 2.39)."""
    out = subprocess.check_output(["objdump", "-T", str(binary_path)], text=True, stderr=subprocess.DEVNULL)
    vers = [tuple(int(x) for x in m.split(".")) for m in re.findall(r"GLIBC_([0-9]+\.[0-9]+)", out)]
    if not vers:
        return "none"
    hi = max(vers)
    if hi > max_ver:
        raise RuntimeError(
            f"{binary_path}: requires GLIBC_{hi[0]}.{hi[1]} > target GLIBC_{max_ver[0]}.{max_ver[1]} (Modal Ubuntu 24.04)"
        )
    return f"GLIBC_{hi[0]}.{hi[1]}"


# ---------------------------------------------------------------------------
# Program Spec & Pin Helpers
# ---------------------------------------------------------------------------


def _unwrap_pins(raw_pins: dict[str, Any] | None) -> dict[str, Any]:
    """Unwrap ``Program.pins`` ``(val, why)`` 2-tuples (or JSON ``[val, why]``) into plain ``{k: val}``."""
    out: dict[str, Any] = {}
    for k, v in (raw_pins or {}).items():
        if (
            isinstance(v, (tuple, list))
            and len(v) == 2
            and isinstance(v[1], str)
            and not (k in ("rewrite.rules", "contracts") and isinstance(v[0], str))
        ):
            v = v[0]
        out[k] = v
    return out


def _extract_prog_pins(prog: Any, target: str) -> dict[str, Any]:
    """Extract active plain ``{field: value}`` pins from ``prog`` for ``target``."""
    graph = getattr(prog, "graph", None)
    if graph is not None and hasattr(graph, "active_pin_items_for"):
        return {k: v for k, (v, _why) in graph.active_pin_items_for(target).items()}
    return _unwrap_pins(getattr(prog, "pins", None))


def parse_program_spec(spec: str) -> tuple[Path, str | None] | None:
    """Parse ``path/to/kernel.py[:symbol]`` into ``(path, symbol)``, or return ``None`` for catalog names."""
    if not isinstance(spec, str):
        return None
    raw = spec.strip()
    if not raw:
        return None
    if ":" in raw:
        left, right = raw.rsplit(":", 1)
        if left.endswith(".py"):
            return Path(left).expanduser().resolve(), (right.strip() or None)
    if raw.endswith(".py"):
        return Path(raw).expanduser().resolve(), None
    return None


def _is_program_obj(obj: Any) -> bool:
    from .dsl._core.lang import Program

    return isinstance(obj, Program)


def _is_external_kernel_obj(obj: Any) -> bool:
    from .dsl.external import ExternalKernel

    return isinstance(obj, ExternalKernel)


def _is_attention_variant_obj(obj: Any) -> bool:
    from .dsl.attention import AttentionVariant

    return isinstance(obj, AttentionVariant)


def _is_supported_user_obj(obj: Any) -> bool:
    return _is_program_obj(obj) or _is_external_kernel_obj(obj) or _is_attention_variant_obj(obj)


def _load_program_from_file(file_path: Path, symbol: str | None = None):
    """Load a Sleek ``Program`` from a user Python file (``file.py`` or ``file.py:symbol``)."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Kernel file not found: {file_path}")
    mod_name = f"_sleek_user_{hashlib.sha256(str(file_path).encode('utf-8')).hexdigest()[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load Python module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    parent_str = str(file_path.parent)
    added_path = False
    if parent_str not in sys.path:
        sys.path.insert(0, parent_str)
        added_path = True
    try:
        spec.loader.exec_module(mod)
    finally:
        if added_path and parent_str in sys.path:
            sys.path.remove(parent_str)

    if symbol is not None:
        if not hasattr(mod, symbol):
            raise AttributeError(f"Symbol {symbol!r} not found in {file_path}")
        obj = getattr(mod, symbol)
        if _is_supported_user_obj(obj):
            return obj
        if callable(obj):
            res = obj()
            if _is_supported_user_obj(res):
                return res
        raise TypeError(
            f"{file_path}:{symbol} must be a Sleek @kernel Program, AttentionVariant, ExternalKernel, "
            f"or 0-arg callable returning one, got {type(obj).__name__}"
        )

    found = [
        (nm, val)
        for nm, val in vars(mod).items()
        if not nm.startswith("_") and _is_supported_user_obj(val)
    ]
    if len(found) == 1:
        return found[0][1]
    if not found:
        raise ValueError(
            f"No Sleek @kernel Program, AttentionVariant, or ExternalKernel found in {file_path}. "
            f"Define one or specify `{file_path}:<symbol>`."
        )
    candidates = ", ".join(f"{file_path.name}:{nm}" for nm, _ in found)
    raise ValueError(f"Multiple Sleek Programs found in {file_path}; pick one explicitly: {candidates}")


def resolve_program(prog_or_name: Any, *, catalog: str | Path | None = None, target: str | None = None):
    """Resolve a Sleek ``Program`` or ``ExternalKernel`` from an object, ``file.py[:symbol]``, or catalog name."""
    if _is_attention_variant_obj(prog_or_name):
        return prog_or_name.program(target=target or "sm_100f", catalog=str(catalog) if catalog else None), None
    if isinstance(prog_or_name, str):
        fspec = parse_program_spec(prog_or_name)
        if fspec is not None:
            fpath, sym = fspec
            obj = _load_program_from_file(fpath, sym)
            if _is_attention_variant_obj(obj):
                return obj.program(target=target or "sm_100f", catalog=str(catalog) if catalog else None), None
            return obj, None
        from .dsl._core.catalog import load_catalog

        cat = load_catalog(str(catalog) if catalog is not None else None)
        return cat.program(prog_or_name), getattr(cat, "__file__", None)
    return prog_or_name, (str(catalog) if catalog is not None else None)


# ---------------------------------------------------------------------------
# Persistent Warm Worker Pool
# ---------------------------------------------------------------------------


class _WorkerHandle:
    """One persistent ``python -m sleek.dsl._device.compile --worker`` subprocess."""

    def __init__(self, proc: subprocess.Popen[str], err_fh: Any) -> None:
        self.proc = proc
        self.err_fh = err_fh
        self.jobs_done = 0

    def is_alive(self) -> bool:
        return self.proc.poll() is None

    def read_stderr_tail(self, limit: int = 2000) -> str:
        try:
            self.err_fh.flush()
            self.err_fh.seek(0)
            return str(self.err_fh.read() or "")[-limit:].strip()
        except Exception:
            return ""

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        try:
            self.err_fh.close()
        except Exception:
            pass


class _AotWorkerPool:
    """Thread-safe, fork-safe pool of persistent warm ``--worker`` processes keyed by compile arch/flags."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._pools: dict[tuple[str, bool, bool], dict[str, Any]] = {}
        self._pid = os.getpid()
        self._atexit_registered = False

    def _reset_if_forked_locked(self) -> None:
        cur_pid = os.getpid()
        if cur_pid != self._pid:
            self._pools = {}
            self._pid = cur_pid

    def _spawn_worker(self, eff_arch: str) -> _WorkerHandle:
        from .dsl._device.compile import compile_subprocess_env

        base_env = dict(os.environ)
        sp = [p for p in sys.path if p]
        if base_env.get("PYTHONPATH"):
            sp.append(base_env["PYTHONPATH"])
        if sp:
            base_env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(sp))
        env = compile_subprocess_env(eff_arch, base_env=base_env, fresh=False)
        err_fh = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
        cmd = [sys.executable, "-m", "sleek.dsl._device.compile", "--worker"]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_fh,
            text=True,
            env=env,
        )
        return _WorkerHandle(proc, err_fh)

    def _checkout(self, key: tuple[str, bool, bool], eff_arch: str) -> _WorkerHandle:
        limit = _cpu_budget.max_workers()
        with self._cond:
            self._reset_if_forked_locked()
            if not self._atexit_registered:
                atexit.register(self.shutdown)
                self._atexit_registered = True
            bucket = self._pools.setdefault(key, {"idle": [], "active": 0})
            while True:
                idle: list[_WorkerHandle] = bucket["idle"]
                while idle:
                    cand = idle.pop()
                    if cand.is_alive():
                        bucket["active"] += 1
                        return cand
                    cand.close()
                if bucket["active"] < limit:
                    bucket["active"] += 1
                    break
                self._cond.wait(timeout=0.5)
                limit = _cpu_budget.max_workers()
        try:
            return self._spawn_worker(eff_arch)
        except BaseException:
            with self._cond:
                bucket = self._pools.get(key)
                if bucket is not None and bucket["active"] > 0:
                    bucket["active"] -= 1
                self._cond.notify()
            raise

    def _checkin(self, key: tuple[str, bool, bool], handle: _WorkerHandle, *, keep: bool) -> None:
        to_close: _WorkerHandle | None = None
        limit = _cpu_budget.max_workers()
        with self._cond:
            self._reset_if_forked_locked()
            bucket = self._pools.get(key)
            if bucket is not None:
                if bucket["active"] > 0:
                    bucket["active"] -= 1
                if keep and handle.is_alive() and len(bucket["idle"]) < limit:
                    bucket["idle"].append(handle)
                else:
                    to_close = handle
            else:
                to_close = handle
            self._cond.notify()
        if to_close is not None:
            to_close.close()

    def submit(self, target: str, task: dict[str, Any]) -> None:
        from .dsl._device.compile import (
            _lineinfo_enabled,
            cute_ext_compile_disabled,
            resolve_compile_arch,
        )

        eff_arch = resolve_compile_arch(target)
        key = (eff_arch, _lineinfo_enabled(), cute_ext_compile_disabled())
        payload = dict(task)
        payload["env"] = {k: os.environ.get(k) for k in _DYNAMIC_WORKER_ENV_KEYS}
        line_out = json.dumps(payload) + "\n"
        label = task.get("tag") or task.get("export_name") or task.get("name") or "aot"

        for attempt in range(2):
            handle = self._checkout(key, eff_arch)
            was_reused = handle.jobs_done > 0
            keep = False
            try:
                assert handle.proc.stdin is not None and handle.proc.stdout is not None
                handle.proc.stdin.write(line_out)
                handle.proc.stdin.flush()
                reply = handle.proc.stdout.readline()
                if not reply:
                    tail = handle.read_stderr_tail()
                    if was_reused and attempt == 0:
                        continue
                    raise RuntimeError(
                        f"AOT compile worker exited unexpectedly for {label} ({eff_arch}):\n"
                        f"{tail or 'no stderr output'}"
                    )
                _tag, ok, err = json.loads(reply)
                handle.jobs_done += 1
                keep = True
                if not ok:
                    raise RuntimeError(f"CPU cross-compile failed for {label} ({eff_arch}):\n{err}")
                return
            except (BrokenPipeError, OSError):
                if was_reused and attempt == 0:
                    continue
                tail = handle.read_stderr_tail()
                raise RuntimeError(f"AOT compile worker pipe error for {label} ({eff_arch}):\n{tail}") from None
            finally:
                self._checkin(key, handle, keep=keep)

    def shutdown(self) -> None:
        handles: list[_WorkerHandle] = []
        with self._cond:
            if os.getpid() != self._pid:
                self._pools = {}
                self._pid = os.getpid()
                return
            for bucket in self._pools.values():
                handles.extend(bucket["idle"])
                bucket["idle"].clear()
            self._pools.clear()
        for h in handles:
            h.close()


_AOT_WORKER_POOL = _AotWorkerPool()


def shutdown_aot_worker_pool() -> None:
    """Terminate all idle persistent AOT compile worker subprocesses and clear AST dependency caches."""
    _AOT_WORKER_POOL.shutdown()
    with _AST_DEP_STAT_LOCK:
        _AST_DEP_STAT_CACHE.clear()
        _NORM_SOURCE_SHA_CACHE.clear()


# ---------------------------------------------------------------------------
# Worker / Subprocess Compilation Dispatch
# ---------------------------------------------------------------------------


def _compile_catalog_via_worker(
    prog_name: str,
    catalog_path: str | None,
    target: str,
    kdir: Path,
    pins: dict[str, Any] | None = None,
    *,
    fresh: bool = False,
) -> dict[str, Any]:
    """Compile a catalog program using the persistent warm ``--worker`` pool."""
    kdir.mkdir(parents=True, exist_ok=True)
    task = {
        "kind": "catalog",
        "tag": prog_name,
        "name": prog_name,
        "catalog": catalog_path or "",
        "target": str(target),
        "out_dir": str(kdir),
        "pins": _unwrap_pins(pins),
        "fresh": bool(fresh),
        "check_lock": False,
        "with_control": True,
    }
    _AOT_WORKER_POOL.submit(str(target), task)
    return json.loads((kdir / f"{prog_name}.manifest.json").read_text(encoding="utf-8"))


def _compile_program_via_worker(
    prog: Any,
    target: str,
    kdir: Path,
    *,
    catalog_path: str | None = None,
    fresh: bool = False,
) -> dict[str, Any]:
    """Compile an in-memory ``Program`` using the persistent warm ``--worker`` pool."""
    kdir.mkdir(parents=True, exist_ok=True)
    prog_b64 = base64.b64encode(pickle.dumps(prog)).decode("ascii")
    task = {
        "kind": "program",
        "tag": str(getattr(prog, "name", "program")),
        "name": str(getattr(prog, "name", "program")),
        "prog_b64": prog_b64,
        "catalog": catalog_path or "",
        "target": str(target),
        "out_dir": str(kdir),
        "fresh": bool(fresh),
        "check_lock": False,
        "with_control": True,
    }
    _AOT_WORKER_POOL.submit(str(target), task)
    return json.loads((kdir / f"{prog.name}.manifest.json").read_text(encoding="utf-8"))


def _compile_cute_factory_via_worker(
    mod_name: str,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any] | None,
    target: str,
    out_dir: Path,
    export_name: str,
    max_regs: int | None = None,
    min_blocks_per_mp: int | None = None,
    nofma: bool = False,
    control: bool = False,
    mod_file: str | None = None,
    frontend_next: bool = True,
) -> dict[str, Any]:
    """Compile a hand-written ``@cute.jit`` factory using the persistent warm ``--worker`` pool."""
    out_dir.mkdir(parents=True, exist_ok=True)
    task: dict[str, Any] = {
        "kind": "cute_factory",
        "tag": export_name,
        "mod_name": str(mod_name),
        "qualname": str(qualname),
        "factory_kwargs": dict(factory_kwargs or {}),
        "target": str(target),
        "max_regs": int(max_regs) if max_regs is not None else None,
        "nofma": bool(nofma),
        "out_dir": str(out_dir),
        "export_name": str(export_name),
        "control": bool(control),
        "frontend_next": bool(frontend_next),
    }
    if min_blocks_per_mp is not None:
        task["min_blocks_per_mp"] = int(min_blocks_per_mp)
    if mod_file is not None:
        task["mod_file"] = str(mod_file)
    _AOT_WORKER_POOL.submit(str(target), task)
    if control:
        return {}
    return json.loads((out_dir / f"{export_name}.manifest.json").read_text(encoding="utf-8"))


def _compile_one_subprocess(
    prog_name: str,
    catalog_path: str | None,
    target: str,
    kdir: Path,
    pins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile one Sleek program in a fresh CPU-only subprocess (isolates ``cutlass`` dump dir & arch)."""
    code = (
        "import json, sys\n"
        "from sleek.dsl._core.catalog import load_catalog\n"
        "from sleek.dsl._device import compile as dcomp\n"
        "cat_path, name, target, out_dir, pins_json = sys.argv[1:6]\n"
        "cat = load_catalog(None if cat_path == '' else cat_path)\n"
        "p = cat.program(name)\n"
        "p.target = target\n"
        "pins = json.loads(pins_json)\n"
        "if pins:\n"
        "    norm = {}\n"
        "    for k, v in pins.items():\n"
        "        if isinstance(v, list) and len(v) == 2 and isinstance(v[1], str) and not (k in ('rewrite.rules', 'contracts') and isinstance(v[0], str)):\n"
        "            v = v[0]\n"
        "        norm[k] = tuple(v) if isinstance(v, list) else v\n"
        "    p.pin(norm, 'sleek._aot bundle')\n"
        "dcomp.build(p, out_dir, check_lock=False)\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUTE_DSL_ARCH"] = target
    cmd = [
        sys.executable,
        "-c",
        code,
        catalog_path or "",
        prog_name,
        target,
        str(kdir),
        json.dumps(_unwrap_pins(pins)),
    ]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"CPU cross-compile failed for {prog_name} ({target}):\n{proc.stderr or proc.stdout}")
    return json.loads((kdir / f"{prog_name}.manifest.json").read_text(encoding="utf-8"))


def _compile_file_spec_subprocess(
    file_path: Path,
    symbol: str | None,
    target: str,
    out_dir: Path,
    *,
    pins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compile a user ``file.py[:symbol]`` kernel in a clean CPU-only subprocess (``CUDA_VISIBLE_DEVICES=""``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUTE_DSL_ARCH"] = target
    spec_str = f"{file_path}:{symbol}" if symbol else str(file_path)
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from sleek._aot import resolve_program\n"
        "from sleek.dsl._device import compile as dcomp\n"
        "spec, target, out_dir, pins_json = sys.argv[1:5]\n"
        "prog, _ = resolve_program(spec)\n"
        "prog.target = target\n"
        "pins = json.loads(pins_json)\n"
        "if pins: prog.pins.update(pins)\n"
        "dcomp.build(prog, out_dir, check_lock=False)\n"
        "print((Path(out_dir) / f'{prog.name}.manifest.json').read_text(encoding='utf-8'))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, spec_str, target, str(out_dir), json.dumps(pins or {})],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CPU AOT compile failed for {spec_str} ({target}):\n{proc.stderr.strip() or proc.stdout.strip()}"
        )
    man_files = sorted(out_dir.glob("*.manifest.json"))
    if not man_files:
        raise RuntimeError(f"CPU AOT compile produced no manifest in {out_dir}")
    return json.loads(man_files[0].read_text(encoding="utf-8"))


def _compile_in_process_cpu(prog, target: str, out_dir: Path) -> dict[str, Any]:
    """Compile an in-memory user ``Program`` in an isolated CPU-only subprocess (thread-safe)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = pickle.dumps(prog)
    code = (
        "import pickle, sys\n"
        "from sleek.dsl._device import compile as dcomp\n"
        "target, out_dir = sys.argv[1:3]\n"
        "prog = pickle.loads(sys.stdin.buffer.read())\n"
        "prog.target = target\n"
        "dcomp.build(prog, out_dir, check_lock=False)\n"
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["CUTE_DSL_ARCH"] = str(target)
    proc = subprocess.run(
        [sys.executable, "-c", code, str(target), str(out_dir)],
        input=payload,
        env=env,
        capture_output=True,
    )
    if proc.returncode != 0:
        err_txt = (proc.stderr or proc.stdout or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"CPU AOT compile failed for in-memory Program {getattr(prog, 'name', '?')!r} ({target}):\n{err_txt}"
        )
    return json.loads((out_dir / f"{prog.name}.manifest.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Locking, Atomic Publishing, SASS Inspection & Cache Keys
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _aot_entry_lock(entry_dir: Path):
    """Acquire cross-process ``flock`` + intra-process lock around an AOT cache entry directory."""
    lock_path = entry_dir.parent / f".{entry_dir.name}.lock"
    key = str(lock_path)
    with _AOT_INPROC_LOCKS_GUARD:
        inproc = _AOT_INPROC_LOCKS.get(key)
        if inproc is None:
            inproc = threading.Lock()
            _AOT_INPROC_LOCKS[key] = inproc
    with inproc:
        fh = None
        if fcntl is not None:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            fh = open(lock_path, "a+")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fh is not None:
                try:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    fh.close()
                except OSError:
                    pass


def _atomic_publish_entry(
    entry_dir: Path,
    file_pairs: tuple[tuple[Path, Path], ...],
    meta_file: Path,
    meta: dict[str, Any],
) -> None:
    """Atomically publish `.so`/`.h`/`.ptx`/`.manifest.json` followed by `aot_meta.json` using temp+os.replace."""
    entry_dir.mkdir(parents=True, exist_ok=True)
    tid_tag = f".tmp.{os.getpid()}.{threading.get_ident()}"
    pending_tmps: list[Path] = []
    try:
        for src, dst in file_pairs:
            tmp = dst.parent / f"{dst.name}{tid_tag}"
            pending_tmps.append(tmp)
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
            pending_tmps.remove(tmp)
        tmp_meta = entry_dir / f"{meta_file.name}{tid_tag}"
        pending_tmps.append(tmp_meta)
        tmp_meta.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp_meta, meta_file)
        pending_tmps.remove(tmp_meta)
    except BaseException:
        for tmp in pending_tmps:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _has_cuobjdump() -> bool:
    """Return True iff ``cuobjdump`` is discoverable via the exact lookup ``sleek_ptx.sass_stats`` uses."""
    return bool(shutil.which("cuobjdump"))


def _inspect_so_resources(
    so_path: Path,
    *,
    with_sass: bool | None = None,
) -> tuple[int | None, int | None, dict[str, int] | None, int, int, bool]:
    """Collect static REG/STACK stats (and opt-in ``nvdisasm`` SASS stats) on CPU.

    I6 invariant: ``with_sass=False`` (the default; opt in via ``with_sass=True`` or
    ``SLEEK_AOT_SASS=1``) skips the slow ``nvdisasm -c`` disassembly while ALWAYS running
    ``cuobjdump --dump-resource-usage`` when ``cuobjdump`` is available and validating
    strict non-``bool`` ``int`` register and stack-byte counts. When ``cuobjdump`` is
    absent (toolkit-free CPU hosts), embedded CUDA device ELFs are still counted in pure
    Python while ``regs``/``stack_bytes`` remain ``None`` (healed on hit once ``cuobjdump``
    is available).
    """
    eff_sass = _resolve_with_sass(with_sass)
    try:
        from sleek_ptx import sass_stats as _ss
    except Exception:
        return None, None, None, 0, 0, False

    def _strict_int(rep_obj: Mapping[str, Any], field: str) -> int:
        val = rep_obj.get(field)
        if not (isinstance(val, int) and not isinstance(val, bool)):
            raise RuntimeError(
                f"_inspect_so_resources({so_path}): missing or non-integer {field}={val!r}"
            )
        return val

    try:
        rep = _ss.inspect_object(so_path, with_sass=eff_sass)
    except FileNotFoundError as exc:
        if eff_sass and "nvdisasm" in str(exc) and _has_cuobjdump():
            try:
                rep = _ss.inspect_object(so_path, with_sass=False)
            except Exception:
                return None, None, None, 0, 0, False
            return (
                _strict_int(rep, "max_reg"),
                _strict_int(rep, "max_stack"),
                None,
                0,
                int(rep.get("device_elfs", 0)),
                False,
            )
        if not _has_cuobjdump():
            try:
                dev_elfs = len(_ss.extract_device_elfs(so_path))
            except Exception:
                dev_elfs = 0
            return None, None, None, 0, dev_elfs, False
        return None, None, None, 0, 0, False
    except Exception:
        return None, None, None, 0, 0, False

    regs = _strict_int(rep, "max_reg")
    stack = _strict_int(rep, "max_stack")
    dev_elfs = int(rep.get("device_elfs", 0))
    if not eff_sass:
        return regs, stack, None, 0, dev_elfs, False
    return (
        regs,
        stack,
        {str(k): int(v) for k, v in (rep.get("tracked") or {}).items()} or None,
        int(rep.get("total_instructions", 0)),
        dev_elfs,
        True,
    )


def _meta_needs_resource_heal(meta_obj: Mapping[str, Any]) -> bool:
    """Return True if cached metadata lacks valid non-bool integer ``stack_bytes`` or ``device_elfs > 0``."""
    sb = meta_obj.get("stack_bytes")
    de = meta_obj.get("device_elfs", 0)
    return (
        (not isinstance(sb, int))
        or isinstance(sb, bool)
        or (not isinstance(de, int))
        or isinstance(de, bool)
        or de <= 0
    )


def _inspect_so_resources_for_publish(
    so_path: Path,
    *,
    with_sass: bool = False,
    raise_on_invalid: bool = True,
) -> tuple[int | None, int | None, dict[str, int] | None, int, int, bool]:
    """Inspect resources for publishing, retrying once on transient failure and refusing poisoned metadata."""
    has_cuobjdump = _has_cuobjdump()
    res: tuple[int | None, int | None, dict[str, int] | None, int, int, bool] = (None, None, None, 0, 0, False)
    for _attempt in range(2):
        res = (
            _inspect_so_resources(so_path, with_sass=True)
            if with_sass
            else _inspect_so_resources(so_path)
        )
        _regs, sb, _ic, _ti, de, _sa = res
        de_ok = isinstance(de, int) and not isinstance(de, bool) and de > 0
        sb_ok = isinstance(sb, int) and not isinstance(sb, bool)
        if de_ok and (sb_ok or (not has_cuobjdump and sb is None)):
            return res
    if raise_on_invalid:
        raise RuntimeError(
            f"_inspect_so_resources({so_path}): refused to persist poisoned AOT metadata "
            f"(stack_bytes={res[1]!r}, device_elfs={res[4]!r})"
        )
    return res


def _heal_meta_resources(
    meta_obj: dict[str, Any],
    sf_path: Path,
    mf_path: Path | None = None,
    *,
    with_sass: bool = False,
    holds_lock: bool = False,
) -> dict[str, Any]:
    """Re-inspect ``sf_path`` when cached metadata is poisoned or lacks requested SASS stats."""
    needs_heal = _meta_needs_resource_heal(meta_obj)
    needs_sass = bool(with_sass) and not meta_obj.get("sass_available")
    if not (needs_heal or needs_sass):
        return meta_obj
    if not sf_path.is_file():
        return meta_obj
    for _attempt in range(2 if needs_heal else 1):
        r_s, st_s, ic_s, ti_s, de_s, sa_s = (
            _inspect_so_resources(sf_path, with_sass=True)
            if with_sass
            else _inspect_so_resources(sf_path)
        )
        valid_res = (
            isinstance(st_s, int)
            and not isinstance(st_s, bool)
            and isinstance(de_s, int)
            and not isinstance(de_s, bool)
            and de_s > 0
        )
        if valid_res and (not needs_sass or sa_s):
            patched = dict(meta_obj)
            patched["regs"] = r_s if isinstance(r_s, int) and not isinstance(r_s, bool) else meta_obj.get("regs")
            patched["stack_bytes"] = st_s
            patched["device_elfs"] = de_s
            if sa_s:
                patched["insn_counts"] = ic_s
                patched["total_instructions"] = ti_s
                patched["sass_available"] = True
            if needs_heal and mf_path is not None:
                def _persist_healed(
                    _r_s: Any = r_s,
                    _st_s: Any = st_s,
                    _ic_s: Any = ic_s,
                    _ti_s: Any = ti_s,
                    _de_s: Any = de_s,
                    _sa_s: Any = sa_s,
                ) -> dict[str, Any]:
                    cur_obj = meta_obj
                    if mf_path.is_file():
                        with contextlib.suppress(OSError, ValueError, TypeError):
                            disk_obj = json.loads(mf_path.read_text(encoding="utf-8"))
                            if isinstance(disk_obj, dict):
                                cur_obj = disk_obj
                    if _meta_needs_resource_heal(cur_obj) or (bool(with_sass) and not cur_obj.get("sass_available")):
                        merged = dict(cur_obj)
                        merged["regs"] = _r_s if isinstance(_r_s, int) and not isinstance(_r_s, bool) else cur_obj.get("regs")
                        merged["stack_bytes"] = _st_s
                        merged["device_elfs"] = _de_s
                        if _sa_s:
                            merged["insn_counts"] = _ic_s
                            merged["total_instructions"] = _ti_s
                            merged["sass_available"] = True
                        tmp = mf_path.parent / f"{mf_path.name}.heal.{os.getpid()}.{threading.get_ident()}"
                        try:
                            tmp.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
                            os.replace(tmp, mf_path)
                        except OSError:
                            with contextlib.suppress(OSError):
                                tmp.unlink(missing_ok=True)
                        return merged
                    return cur_obj

                if holds_lock:
                    return _persist_healed()
                try:
                    with _aot_entry_lock(mf_path.parent):
                        return _persist_healed()
                except OSError:
                    pass
            return patched
    return meta_obj


def _materialize_stage_ptx(stage: Path, name: str) -> Path | None:
    """Collect dumped PTX file(s) from ``<stage>/<name>.ptx/*.ptx`` into a single ``<stage>/<name>.ptx.file``."""
    ptx_dir = stage / f"{name}.ptx"
    if not ptx_dir.is_dir():
        return None
    files = sorted(ptx_dir.glob("*.ptx"))
    if not files:
        return None
    if len(files) == 1:
        return files[0]
    merged = stage / f"{name}.merged.ptx"
    merged.write_text("\n\n".join(p.read_text(encoding="utf-8", errors="replace") for p in files), encoding="utf-8")
    return merged


def _aot_cache_key(name: str, target: str, program_hash: str, plan_hash: str, tc_sig: str, src_hash: str = "") -> str:
    """Legacy external-kernel content key (never uses repo-wide ``source_hash`` when ``src_hash=''``)."""
    payload = f"aot-v2|{name}|{target}|{program_hash}|{plan_hash}|{tc_sig}|{src_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _program_aot_cache_key(
    *,
    name: str,
    module_py_text: str,
    target: str,
    fake_args_sig: Any,
    nofma: bool,
    max_regs: int | None,
    cutlass_ver: str,
    ptxas_ver: str,
    divmod_semantics_mode: str | None = None,
    disable_ext_compile: bool = False,
    acf_tag: str = "",
    min_blocks_per_mp: int | None = None,
) -> str:
    """Content-addressed cache key for declarative ``Program``s (immune to unrelated ``source_hash()`` edits)."""
    payload: dict[str, Any] = {
        "schema": "aot-prog-v3",
        "name": str(name),
        "module_sha256": hashlib.sha256(module_py_text.encode("utf-8")).hexdigest(),
        "target": str(target),
        "fake_args_sig": fake_args_sig,
        "nofma": bool(nofma),
        "max_regs": int(max_regs) if max_regs is not None else None,
        "cutlass_ver": str(cutlass_ver),
        "ptxas_ver": str(ptxas_ver),
    }
    if divmod_semantics_mode:
        payload["divmod_semantics"] = str(divmod_semantics_mode)
    if disable_ext_compile:
        payload["disable_ext_compile"] = True
    if acf_tag:
        payload["acf"] = str(acf_tag)
    if min_blocks_per_mp is not None:
        payload["min_blocks_per_mp"] = int(min_blocks_per_mp)
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def _cute_factory_aot_cache_key(
    *,
    mod_source_bytes: bytes,
    qualname: str,
    factory_kwargs_json: str,
    arg_specs_json: str,
    target: str,
    max_regs: int | None,
    nofma: bool,
    cutlass_ver: str,
    ptxas_ver: str,
    divmod_semantics_mode: str | None = None,
    disable_ext_compile: bool = False,
    frontend_next: bool = True,
    acf_tag: str = "",
    deps_sha256: str = "",
    min_blocks_per_mp: int | None = None,
    spill_free_candidates: Sequence[int | None] | None = None,
) -> str:
    """Content-addressed cache key for hand-written ``@cute.jit`` factories (zero ``source_hash()`` dependency)."""
    mod_sha256 = _normalized_source_sha256(mod_source_bytes, filename=f"{qualname}.py")
    payload: dict[str, Any] = {
        "schema": "aot-factory-v2",
        "mod_sha256": mod_sha256,
        "qualname": str(qualname),
        "factory_kwargs_json": factory_kwargs_json,
        "arg_specs_json": arg_specs_json,
        "target": str(target),
        "max_regs": int(max_regs) if max_regs is not None else None,
        "nofma": bool(nofma),
        "frontend_next": bool(frontend_next),
        "cutlass_ver": str(cutlass_ver),
        "ptxas_ver": str(ptxas_ver),
    }
    if divmod_semantics_mode:
        payload["divmod_semantics"] = str(divmod_semantics_mode)
    if disable_ext_compile:
        payload["disable_ext_compile"] = True
    if acf_tag:
        payload["acf"] = str(acf_tag)
    if deps_sha256:
        payload["deps_sha256"] = str(deps_sha256)
    if min_blocks_per_mp is not None:
        payload["min_blocks_per_mp"] = int(min_blocks_per_mp)
    if spill_free_candidates is not None:
        payload["spill_free_candidates"] = [int(c) if c is not None else None for c in spill_free_candidates]
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def _artifact_from_meta(
    *,
    meta: dict[str, Any],
    name: str,
    target: str,
    program_hash: str,
    plan_hash: str,
    toolchain_sig: str,
    cache_key: str,
    so_path: Path,
    header_path: Path,
    manifest_path: Path,
    requested_target: str,
    ptx_path: Path | None = None,
) -> AotArtifact:
    from .dsl._core.base import default_card_for

    eff_ptx = ptx_path
    if eff_ptx is None:
        cand_ptx = so_path.parent / f"{name}.ptx"
        if cand_ptx.is_file():
            eff_ptx = cand_ptx
    return AotArtifact(
        name=name,
        target=target,
        card=meta.get("card", default_card_for(target)),
        program_hash=program_hash,
        plan_hash=plan_hash,
        toolchain_sig=str(meta.get("toolchain_sig", toolchain_sig)),
        cache_key=str(meta.get("cache_key", cache_key)),
        so_path=so_path,
        header_path=header_path,
        manifest_path=manifest_path,
        ptx_norm=meta.get("ptx_norm", ""),
        ptx_bag=meta.get("ptx_bag", ""),
        lint=meta.get("lint"),
        max_glibc=meta.get("max_glibc", ""),
        compile_s=0.0,
        cached=True,
        dsl_version=meta.get("dsl_version", ""),
        source_hash=meta.get("source_hash", ""),
        regs=meta.get("regs"),
        stack_bytes=meta.get("stack_bytes"),
        insn_counts=meta.get("insn_counts"),
        requested_target=(requested_target if requested_target != target else ""),
        total_instructions=int(meta.get("total_instructions", 0) or 0),
        device_elfs=int(meta.get("device_elfs", 0) or 0),
        sass_available=bool(meta.get("sass_available", False)),
        ptx_path=eff_ptx,
        effective_max_regs=(
            meta.get("effective_max_regs")
            if "effective_max_regs" in meta
            else meta.get("max_regs")
        ),
        min_blocks_per_mp=meta.get("min_blocks_per_mp"),
    )


def _extract_lint_info(manifest: dict[str, Any]) -> dict[str, Any] | None:
    lm = manifest.get("lint") or {}
    if not lm:
        return None
    return {
        "lint": lm.get("kernel", lm.get("lint", "")),
        "control_lint": lm.get("unfenced_control", lm.get("control_lint", "not built")),
        "releases": int(lm.get("releases", 0) or 0),
        "fenced": int(lm.get("fenced", 0) or 0),
        "async_free": bool(lm.get("async_free", False)),
        "pdl_wait_count": int(lm.get("pdl_wait_count", 0) or 0),
        "pdl_launch_count": int(lm.get("pdl_launch_count", 0) or 0),
        "pdl_lint": str(lm.get("pdl_lint", "inactive") or "inactive"),
    }


# ---------------------------------------------------------------------------
# ExternalKernel & Program AOT Compilation
# ---------------------------------------------------------------------------


def _compile_external_aot(
    ext: Any,
    *,
    target: str,
    cache_dir: str | Path | None = None,
    fresh: bool = False,
    max_glibc: tuple[int, int] = (2, 39),
    with_sass: bool | None = None,
    allow_spill: bool = False,
) -> AotArtifact:
    """Compile (or fetch from disk cache / ``offline_index.json``) an ``ExternalKernel`` on CPU.

    Cache keys are purely content-addressed from canonical spec metadata and normalized builder
    source (plus ``cutlass`` / ``ptxas`` versions when online) — never calling ``source_hash()``.
    Under ``SLEEK_AOT_OFFLINE=1`` / ``SLEEK_PRECOMPILED_ONLY=1``, resolves exclusively via
    ``offline_index.json`` with zero ``cutlass`` imports, zero ``ptxas`` calls, and zero builds.
    """
    from . import _capture
    from ._errors import CaptureError
    from .dsl._core.base import default_card_for
    from .dsl.external import ExternalKernel

    pname = str(ext.name)
    eff_target = str(target)
    eff_allow_spill = bool(allow_spill)
    eff_with_sass = _resolve_with_sass(with_sass)
    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    target_dir = _safe_entry_dir(root, eff_target, "external.target")
    _safe_entry_dir(target_dir, pname, "external.name")

    spec_hash = _external_spec_hash(ext, target=eff_target, allow_spill=eff_allow_spill)
    logical_key = _external_logical_key(name=pname, target=eff_target, spec_hash=spec_hash)

    def _entry_paths(edir: Path) -> tuple[Path, Path, Path, Path, Path]:
        return (
            edir / "aot_meta.json",
            edir / f"{pname}.so",
            edir / f"{pname}.h",
            edir / f"{pname}.manifest.json",
            edir / f"{pname}.ptx",
        )

    def _check_ext_spill(meta_obj: Mapping[str, Any]) -> None:
        if eff_allow_spill:
            return
        sb = meta_obj.get("stack_bytes")
        if not _is_zero_spill(sb):
            raise RuntimeError(
                f"_compile_external_aot({pname!r}, {eff_target}): cached artifact is not "
                f"verified 0 B-spill (STACK={sb!r}; pass allow_spill=True only if intentionally permitted)"
            )

    def _record_ext(res_art: AotArtifact) -> AotArtifact:
        _record_aot_event(
            {
                "kind": "external",
                "name": pname,
                "target": eff_target,
                "cache_key": res_art.cache_key,
                "logical_key": logical_key,
                "spec_hash": spec_hash,
                "entry_dir": res_art.so_path.parent.name,
                "so_path": str(res_art.so_path),
                "cached": bool(res_art.cached),
                "program_hash": res_art.program_hash,
                "plan_hash": res_art.plan_hash,
                "toolchain_sig": res_art.toolchain_sig,
                "regs": res_art.regs,
                "stack_bytes": res_art.stack_bytes,
                "allow_spill": eff_allow_spill,
            }
        )
        return res_art

    def _meta_matches(meta_obj: Any, expected_ckey: str) -> bool:
        return (
            isinstance(meta_obj, dict)
            and meta_obj.get("kind") == "external"
            and meta_obj.get("name") == pname
            and meta_obj.get("target") == eff_target
            and meta_obj.get("cache_key") == expected_ckey
            and meta_obj.get("spec_hash") == spec_hash
            and isinstance(meta_obj.get("allow_spill"), bool)
            and meta_obj["allow_spill"] is eff_allow_spill
        )

    def _load_hit(
        edir: Path,
        meta_obj: dict[str, Any],
        expected_ckey: str,
        *,
        is_offline: bool = False,
        holds_lock: bool = False,
    ) -> AotArtifact:
        cm, cs, ch, cf, cp = _entry_paths(edir)
        _check_ext_spill(meta_obj)
        if (not is_offline) and _capture.depth == 0 and eff_with_sass and not meta_obj.get("sass_available"):
            meta_obj = _heal_meta_resources(meta_obj, cs, cm, with_sass=True, holds_lock=holds_lock)
        return _record_ext(
            _artifact_from_meta(
                meta=meta_obj,
                name=pname,
                target=eff_target,
                program_hash=str(meta_obj.get("program_hash", f"ext:{spec_hash[:16]}")),
                plan_hash=str(meta_obj.get("plan_hash", f"ext:{expected_ckey[:16]}")),
                toolchain_sig=str(meta_obj.get("toolchain_sig", "unknown")),
                cache_key=expected_ckey,
                so_path=cs,
                header_path=ch,
                manifest_path=cf,
                requested_target=eff_target,
                ptx_path=(cp if cp.is_file() else None),
            )
        )

    # 1. Offline / precompiled-only path: resolve strictly via offline_index.json
    #    (ZERO cutlass imports, ZERO ptxas calls, ZERO source_hash(), ZERO subprocess spawns).
    offline, offline_flag = _is_offline_mode()
    if offline:
        if fresh:
            raise RuntimeError(
                f"{offline_flag}: cannot force fresh=True recompile for external kernel "
                f"name={pname!r}, target={eff_target!r}, cache_dir={root}"
            )
        idx_path = offline_index_path(root, eff_target)
        idx_entries = _load_offline_index(idx_path)
        pinned = idx_entries.get(logical_key)
        if isinstance(pinned, dict):
            pinned_kind = str(pinned.get("kind") or "")
            pinned_name = str(pinned.get("name") or "")
            pinned_spec = str(pinned.get("spec_hash") or "")
            if pinned_kind == "external" and pinned_name == pname:
                if pinned_spec != spec_hash:
                    raise RuntimeError(
                        f"{offline_flag}: pinned offline_index entry for {pname!r} ({eff_target}) "
                        f"in {idx_path} does not match current spec_hash "
                        f"(expected={spec_hash[:12]}, pinned={pinned_spec[:12] or 'none'}); "
                        "refusing to load stale kernel"
                    )
                p_dir_name = str(pinned.get("entry_dir") or "")
                p_ckey = str(pinned.get("cache_key") or "")
                if p_dir_name and p_ckey:
                    cand_dir = _safe_entry_dir(target_dir, p_dir_name, "offline_index.entry_dir")
                    cm, cs, ch, cf, _cp = _entry_paths(cand_dir)
                    if cm.is_file() and cs.is_file() and ch.is_file() and cf.is_file():
                        try:
                            meta = json.loads(cm.read_text(encoding="utf-8"))
                        except (OSError, ValueError, TypeError):
                            meta = None
                        if _meta_matches(meta, p_ckey):
                            return _load_hit(cand_dir, meta, p_ckey, is_offline=True)
        if _capture.depth > 0:
            raise CaptureError(
                f"cannot compile/load external kernel {pname!r} ({eff_target}): "
                "not cached during CUDA Graph capture; warm up outside sleek.cuda.graph(...) first"
            )
        raise RuntimeError(
            f"{offline_flag}: precompiled external AOT artifact not found for name={pname!r}, "
            f"target={eff_target!r}, cache_dir={root} (spec={spec_hash[:12]})"
        )

    # 2. Online mode: include toolchain versions in cache_key (never source_hash()).
    from .dsl._device.compile import cute_ext_compile_disabled, divmod_semantics

    cver, pver, tc_sig, acf_tag = _toolchain_info_no_import()
    eff_divmod = divmod_semantics()
    ext_disabled = cute_ext_compile_disabled()
    ckey = _external_aot_cache_key(
        name=pname,
        target=eff_target,
        spec_hash=spec_hash,
        allow_spill=eff_allow_spill,
        cutlass_ver=cver,
        ptxas_ver=pver,
        divmod_semantics_mode=eff_divmod,
        disable_ext_compile=ext_disabled,
        acf_tag=acf_tag,
    )
    entry_dir = _safe_entry_dir(target_dir, f"{pname}_{ckey}", "external.entry_dir")
    meta_file, so_file, hdr_file, man_file, ptx_file = _entry_paths(entry_dir)

    def _try_load_cached(*, holds_lock: bool = False) -> AotArtifact | None:
        if not (meta_file.is_file() and so_file.is_file() and hdr_file.is_file() and man_file.is_file()):
            return None
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if not _meta_matches(meta, ckey):
            return None
        return _load_hit(entry_dir, meta, ckey, holds_lock=holds_lock)

    # Fast lock-free cache hit BEFORE touching workers or importing cutlass
    if not fresh:
        hit = _try_load_cached()
        if hit is not None:
            return hit

    if _capture.depth > 0:
        raise CaptureError(
            f"cannot compile/load external kernel {pname!r} ({eff_target}): "
            "not cached during CUDA Graph capture; warm up outside sleek.cuda.graph(...) first"
        )

    def _compile_and_publish(t0: float, *, holds_lock: bool) -> AotArtifact:
        stage = Path(tempfile.mkdtemp(prefix=f"sleek_ext_aot_{pname}_"))
        try:
            ext_for_tgt = ExternalKernel(
                ext.name,
                ext.compile_fn,
                target=eff_target,
                contract=ext.contract,
                symbol=ext.symbol,
                oracle_fn=None,
                control_compile_fn=ext.control_compile_fn,
                family=ext.family,
                inputs_fn=getattr(ext, "inputs_fn", None),
                default_dims=getattr(ext, "default_dims", None),
                default_scalars=getattr(ext, "default_scalars", None),
                checks=getattr(ext, "checks", None),
            )
            b = ext_for_tgt.build(stage)
            so_src = b.so_path
            hdr_src = b.hdr_path
            man_src = stage / f"{pname}.manifest.json"
            if so_src is None or not Path(so_src).is_file():
                if b.obj_path is not None and Path(b.obj_path).is_file():
                    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
                    if not cc:
                        raise RuntimeError("No C linker (cc/gcc/clang) found to link ExternalKernel .so")
                    so_src = stage / f"{pname}.so"
                    subprocess.run([cc, "-shared", "-o", str(so_src), str(b.obj_path)], check=True, capture_output=True)
                else:
                    raise RuntimeError(
                        f"ExternalKernel({pname!r}).compile_fn must return 'so' (or 'obj') + 'hdr' via compile_cute_to_so() "
                        "to run on sleek.remote"
                    )
            if hdr_src is None or not Path(hdr_src).is_file():
                raise RuntimeError(f"ExternalKernel({pname!r}): missing exported C header ('hdr') for sleek.remote")
            if not man_src.is_file():
                raise RuntimeError(
                    f"ExternalKernel({pname!r}): missing {man_src.name} (use sleek.dsl.external.compile_cute_to_so)"
                )

            if getattr(b, "lint", None) == "fail":
                raise RuntimeError(
                    f"_compile_external_aot({pname!r}, {eff_target}): sleek-ptx fence_lint FAILED "
                    f"({getattr(b, 'fenced', 0)}/{getattr(b, 'releases', 0)} fenced)"
                )
            if getattr(b, "pdl_lint", None) == "fail":
                raise RuntimeError(
                    f"_compile_external_aot({pname!r}, {eff_target}): sleek-ptx pdl_lint FAILED "
                    f"(waits={getattr(b, 'pdl_wait_count', 0)}, launches={getattr(b, 'pdl_launch_count', 0)})"
                )
            glibc_str = check_glibc_max(so_src, max_ver=max_glibc)
            regs, stack_bytes, insn_counts, total_insns, dev_elfs, sass_avail = _inspect_so_resources_for_publish(
                Path(so_src), with_sass=eff_with_sass
            )
            if (not eff_allow_spill) and (not _is_zero_spill(stack_bytes)):
                raise RuntimeError(
                    f"_compile_external_aot({pname!r}, {eff_target}): local-memory stack spill or unverified stack "
                    f"(STACK={stack_bytes!r} B; requires verified 0 B stack or pass allow_spill=True)"
                )

            prog_hash = f"ext:{b.norm[:16]}"
            plan_hash = f"ext:{b.bag[:16]}"
            ptx_src = _materialize_stage_ptx(stage, pname)
            if ptx_src is None:
                bp = getattr(b, "ptx_path", None)
                if bp is not None and Path(bp).is_file():
                    ptx_src = Path(bp)
                elif getattr(b, "ptx_paths", None):
                    p0 = Path(b.ptx_paths[0])
                    if p0.is_file():
                        ptx_src = p0

            card = default_card_for(eff_target)
            meta: dict[str, Any] = {
                "schema": "sleek.aot.v2",
                "kind": "external",
                "name": pname,
                "target": eff_target,
                "card": card,
                "program_hash": prog_hash,
                "plan_hash": plan_hash,
                "toolchain_sig": tc_sig,
                "cache_key": ckey,
                "logical_key": logical_key,
                "spec_hash": spec_hash,
                "allow_spill": eff_allow_spill,
                "ptx_norm": b.norm,
                "ptx_bag": b.bag,
                "lint": b.lint_dict,
                "max_glibc": glibc_str,
                "dsl_version": "external",
                "source_hash": "",
                "regs": regs,
                "stack_bytes": stack_bytes,
                "insn_counts": insn_counts,
                "total_instructions": total_insns,
                "device_elfs": dev_elfs,
                "sass_available": sass_avail,
            }
            pairs: list[tuple[Path, Path]] = [
                (Path(so_src), so_file),
                (Path(hdr_src), hdr_file),
                (man_src, man_file),
            ]
            if ptx_src is not None and ptx_src.is_file():
                pairs.append((ptx_src, ptx_file))
            idx_entry = {
                "kind": "external",
                "name": pname,
                "cache_key": ckey,
                "entry_dir": entry_dir.name,
                "spec_hash": spec_hash,
                "allow_spill": eff_allow_spill,
                "stack_bytes": stack_bytes,
            }
            if holds_lock:
                _atomic_publish_entry(entry_dir, tuple(pairs), meta_file, meta)
                _update_offline_index(root, eff_target, logical_key, idx_entry)
            else:
                with _aot_entry_lock(entry_dir):
                    _atomic_publish_entry(entry_dir, tuple(pairs), meta_file, meta)
                    _update_offline_index(root, eff_target, logical_key, idx_entry)

            elapsed = round(time.perf_counter() - t0, 3)
            art_out = AotArtifact(
                name=pname,
                target=eff_target,
                card=card,
                program_hash=prog_hash,
                plan_hash=plan_hash,
                toolchain_sig=tc_sig,
                cache_key=ckey,
                so_path=so_file,
                header_path=hdr_file,
                manifest_path=man_file,
                ptx_norm=b.norm,
                ptx_bag=b.bag,
                lint=b.lint_dict,
                max_glibc=glibc_str,
                compile_s=elapsed,
                cached=False,
                dsl_version="external",
                source_hash="",
                regs=regs,
                stack_bytes=stack_bytes,
                insn_counts=insn_counts,
                total_instructions=total_insns,
                device_elfs=dev_elfs,
                sass_available=sass_avail,
                ptx_path=(ptx_file if ptx_file.is_file() else None),
            )
            return _record_ext(art_out)
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    t0 = time.perf_counter()
    if not fresh:
        with _aot_entry_lock(entry_dir):
            hit = _try_load_cached(holds_lock=True)
            if hit is not None:
                return hit
            if _capture.depth > 0:
                raise CaptureError(
                    f"cannot compile/load external kernel {pname!r} ({eff_target}): "
                    "not cached during CUDA Graph capture; warm up outside sleek.cuda.graph(...) first"
                )
            return _compile_and_publish(t0, holds_lock=True)

    return _compile_and_publish(t0, holds_lock=False)


def compile_program_aot(
    prog_or_name: Any,
    *,
    target: str = "sm_100f",
    pins: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None,
    fresh: bool = False,
    max_glibc: tuple[int, int] = (2, 39),
    catalog: str | Path | None = None,
    with_sass: bool | None = None,
    allow_spill: bool = False,
) -> AotArtifact:
    """Compile (or fetch from cache) a portable C-ABI ``.so`` artifact for ``prog_or_name`` on CPU.

    Content-addressed by emitted module text, target arch, fake-args ABI signature, compile options
    (including ``compile.fmad`` and ``compile.max_regs``), ``cutlass`` version, and ``ptxas`` version —
    never invalidated by unrelated ``source_hash()`` changes. Checks disk cache BEFORE touching any
    worker or importing ``cutlass``, and honors ``SLEEK_AOT_OFFLINE=1`` / ``SLEEK_PRECOMPILED_ONLY=1``.
    Full ``nvdisasm`` SASS disassembly is opt-in (``with_sass=True`` or ``SLEEK_AOT_SASS=1``).
    """
    from .dsl._core.artefacts import artefacts
    from .dsl._core.base import default_card_for, resolve_compile_target
    from .dsl._core.paths import LOCKS, source_hash
    from .dsl._device.compile import (
        _fake_args_signature,
        cute_ext_compile_disabled,
        divmod_semantics,
    )

    eff_with_sass = _resolve_with_sass(with_sass)
    file_spec = parse_program_spec(prog_or_name) if isinstance(prog_or_name, str) else None
    is_catalog_name = isinstance(prog_or_name, str) and file_spec is None
    requested_target = str(target)
    prog, cat_file = resolve_program(prog_or_name, catalog=catalog, target=requested_target)
    if _is_external_kernel_obj(prog):
        return _compile_external_aot(
            prog,
            target=requested_target,
            cache_dir=cache_dir,
            fresh=fresh,
            max_glibc=max_glibc,
            with_sass=with_sass,
            allow_spill=allow_spill,
        )
    target = resolve_compile_target(prog, requested_target)
    if _is_program_obj(prog):
        from .dsl._verify.autotune_core import clone_program_with_pins

        prog = clone_program_with_pins(prog, target, dict(pins) if pins else {})
    else:
        prog.target = target
        if pins:
            prog.pin(pins, "sleek._aot pin")

    # Pure-Python emission (zero cutlass import) to derive content-addressed cache key without source_hash()
    art = artefacts(prog, lock_dir=LOCKS, check_lock=False)
    plan = art.plan
    pname = prog.name
    prog_hash = str(plan["program.core"])
    plan_hash = plan.hash()
    nofma = plan.get("compile.fmad") is False
    max_regs = plan.get("compile.max_regs")
    min_blocks_per_mp = _validate_min_blocks_per_mp(
        plan.get("compile.min_blocks_per_mp"), context="compile.min_blocks_per_mp"
    )
    cver, pver, tc_sig, acf_tag = _toolchain_info_no_import()
    eff_divmod = divmod_semantics()
    ext_disabled = cute_ext_compile_disabled()
    ckey = _program_aot_cache_key(
        name=pname,
        module_py_text=art.module,
        target=target,
        fake_args_sig=_fake_args_signature(prog, plan),
        nofma=nofma,
        max_regs=max_regs,
        cutlass_ver=cver,
        ptxas_ver=pver,
        divmod_semantics_mode=eff_divmod,
        disable_ext_compile=ext_disabled,
        acf_tag=acf_tag,
        min_blocks_per_mp=min_blocks_per_mp,
    )
    prog_logical_key = _program_logical_key(
        name=pname,
        target=target,
        program_hash=prog_hash,
        plan_hash=plan_hash,
        max_regs=max_regs,
        min_blocks_per_mp=min_blocks_per_mp,
        nofma=nofma,
    )

    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    entry_dir = root / target / f"{pname}_{ckey}"
    meta_file = entry_dir / "aot_meta.json"
    so_file = entry_dir / f"{pname}.so"
    hdr_file = entry_dir / f"{pname}.h"
    man_file = entry_dir / f"{pname}.manifest.json"
    ptx_file = entry_dir / f"{pname}.ptx"

    def _enrich_sass_if_needed(
        meta_obj: dict[str, Any],
        sf_path: Path,
        mf_path: Path | None = None,
        *,
        holds_lock: bool = False,
    ) -> dict[str, Any]:
        return _heal_meta_resources(meta_obj, sf_path, mf_path, with_sass=eff_with_sass, holds_lock=holds_lock)

    def _record_prog(res_art: AotArtifact) -> AotArtifact:
        _record_aot_event(
            {
                "kind": "program",
                "name": pname,
                "target": target,
                "cache_key": res_art.cache_key,
                "logical_key": prog_logical_key,
                "entry_dir": res_art.so_path.parent.name,
                "so_path": str(res_art.so_path),
                "cached": bool(res_art.cached),
                "program_hash": prog_hash,
                "plan_hash": plan_hash,
                "toolchain_sig": tc_sig,
                "max_regs": max_regs,
                "min_blocks_per_mp": min_blocks_per_mp,
                "nofma": bool(nofma),
                "regs": res_art.regs,
                "stack_bytes": res_art.stack_bytes,
            }
        )
        return res_art

    # 1. Fast disk-cache lookup BEFORE touching workers or importing cutlass
    if (not fresh) and meta_file.is_file() and so_file.is_file() and hdr_file.is_file() and man_file.is_file():
        meta = _enrich_sass_if_needed(json.loads(meta_file.read_text(encoding="utf-8")), so_file, meta_file)
        return _record_prog(
            _artifact_from_meta(
                meta=meta,
                name=pname,
                target=target,
                program_hash=prog_hash,
                plan_hash=plan_hash,
                toolchain_sig=tc_sig,
                cache_key=ckey,
                so_path=so_file,
                header_path=hdr_file,
                manifest_path=man_file,
                requested_target=requested_target,
                ptx_path=(ptx_file if ptx_file.is_file() else None),
            )
        )

    # 2. Offline / precompiled-only guard: exact pinned offline index first, then exact hash match only
    offline, offline_flag = _is_offline_mode()
    if offline:
        idx_entries = _load_offline_index(offline_index_path(root, target))
        pinned = idx_entries.get(prog_logical_key)
        if isinstance(pinned, dict):
            p_dir_name = str(pinned.get("entry_dir") or "")
            p_ckey = str(pinned.get("cache_key") or "")
            if (
                p_dir_name
                and pinned.get("program_hash") == prog_hash
                and pinned.get("plan_hash") == plan_hash
            ):
                cand_dir = _safe_entry_dir(root / target, p_dir_name, "offline_index.entry_dir")
                cm = cand_dir / "aot_meta.json"
                cs = cand_dir / f"{pname}.so"
                ch = cand_dir / f"{pname}.h"
                cf = cand_dir / f"{pname}.manifest.json"
                cp = cand_dir / f"{pname}.ptx"
                if cm.is_file() and cs.is_file() and ch.is_file() and cf.is_file():
                    try:
                        meta = json.loads(cm.read_text(encoding="utf-8"))
                    except (OSError, ValueError, TypeError):
                        meta = None
                    if (
                        isinstance(meta, dict)
                        and meta.get("target") == target
                        and meta.get("program_hash") == prog_hash
                        and meta.get("plan_hash") == plan_hash
                        and (not p_ckey or meta.get("cache_key") == p_ckey)
                    ):
                        meta = _enrich_sass_if_needed(meta, cs, cm)
                        return _record_prog(
                            _artifact_from_meta(
                                meta=meta,
                                name=pname,
                                target=target,
                                program_hash=prog_hash,
                                plan_hash=plan_hash,
                                toolchain_sig=tc_sig,
                                cache_key=str(meta.get("cache_key") or p_ckey),
                                so_path=cs,
                                header_path=ch,
                                manifest_path=cf,
                                requested_target=requested_target,
                                ptx_path=(cp if cp.is_file() else None),
                            )
                        )
        raise RuntimeError(
            f"{offline_flag}: precompiled AOT artifact not found for name={pname!r}, "
            f"target={target!r}, cache_dir={root} (prog={prog_hash[:12]}, plan={plan_hash[:12]})"
        )

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("No C linker (cc/gcc/clang) found to link AOT .so")

    def _compile_stage_and_build_meta(stage: Path) -> tuple[tuple[tuple[Path, Path], ...], dict[str, Any]]:
        cat_str = str(cat_file) if cat_file is not None else None
        if is_catalog_name:
            manifest = _compile_catalog_via_worker(pname, cat_str, target, stage, pins=pins, fresh=fresh)
        elif _is_program_obj(prog):
            try:
                manifest = _compile_program_via_worker(prog, target, stage, catalog_path=cat_str, fresh=fresh)
            except (pickle.PicklingError, TypeError):
                if file_spec is not None:
                    manifest = _compile_file_spec_subprocess(file_spec[0], file_spec[1], target, stage, pins=pins)
                else:
                    manifest = _compile_in_process_cpu(prog, target, stage)
        elif file_spec is not None:
            manifest = _compile_file_spec_subprocess(file_spec[0], file_spec[1], target, stage, pins=pins)
        else:
            manifest = _compile_in_process_cpu(prog, target, stage)

        obj_src = stage / manifest["object"]["file"]
        hdr_src = stage / manifest["object"]["header"]
        man_src = stage / f"{pname}.manifest.json"
        so_stage = stage / f"{pname}.so"
        subprocess.run([cc, "-shared", "-o", str(so_stage), str(obj_src)], check=True, capture_output=True)
        glibc_str = check_glibc_max(so_stage, max_ver=max_glibc)
        regs, stack_bytes, insn_counts, total_insns, dev_elfs, sass_avail = _inspect_so_resources_for_publish(
            so_stage,
            with_sass=eff_with_sass,
            raise_on_invalid=True,
        )

        ptx_m = manifest.get("ptx") or {}
        ptx_norm = str(ptx_m.get("norm") or "")
        ptx_bag = str(ptx_m.get("bag") or "")
        lint_info = _extract_lint_info(manifest)
        card = manifest.get("card", default_card_for(target))
        sh = source_hash()  # Informational metadata ONLY — never part of cache_key
        dsl_ver = str((manifest.get("toolchain") or {}).get("cutlass_dsl") or cver)
        meta = {
            "schema": "sleek.aot.v2",
            "kind": "program",
            "name": pname,
            "target": target,
            "card": card,
            "program_hash": prog_hash,
            "plan_hash": plan_hash,
            "toolchain_sig": tc_sig,
            "cache_key": ckey,
            "ptx_norm": ptx_norm,
            "ptx_bag": ptx_bag,
            "lint": lint_info,
            "max_glibc": glibc_str,
            "dsl_version": dsl_ver,
            "source_hash": sh,
            "regs": regs,
            "stack_bytes": stack_bytes,
            "insn_counts": insn_counts,
            "total_instructions": total_insns,
            "device_elfs": dev_elfs,
            "sass_available": sass_avail,
            "max_regs": max_regs,
            "effective_max_regs": max_regs,
            "nofma": nofma,
        }
        if min_blocks_per_mp is not None:
            meta["min_blocks_per_mp"] = min_blocks_per_mp
        pairs: list[tuple[Path, Path]] = [(so_stage, so_file), (hdr_src, hdr_file), (man_src, man_file)]
        ptx_src = _materialize_stage_ptx(stage, pname)
        if ptx_src is not None and ptx_src.is_file():
            pairs.append((ptx_src, ptx_file))
        return tuple(pairs), meta

    def _finish_fresh_artifact(meta: dict[str, Any], elapsed_s: float) -> AotArtifact:
        return AotArtifact(
            name=pname,
            target=target,
            card=meta["card"],
            program_hash=prog_hash,
            plan_hash=plan_hash,
            toolchain_sig=tc_sig,
            cache_key=ckey,
            so_path=so_file,
            header_path=hdr_file,
            manifest_path=man_file,
            ptx_norm=meta["ptx_norm"],
            ptx_bag=meta["ptx_bag"],
            lint=meta["lint"],
            max_glibc=meta["max_glibc"],
            compile_s=elapsed_s,
            cached=False,
            dsl_version=meta["dsl_version"],
            source_hash=meta["source_hash"],
            regs=meta["regs"],
            stack_bytes=meta["stack_bytes"],
            insn_counts=meta["insn_counts"],
            requested_target=(requested_target if requested_target != target else ""),
            total_instructions=int(meta.get("total_instructions", 0) or 0),
            device_elfs=int(meta.get("device_elfs", 0) or 0),
            sass_available=bool(meta.get("sass_available", False)),
            ptx_path=(ptx_file if ptx_file.is_file() else None),
            effective_max_regs=meta.get("effective_max_regs"),
            min_blocks_per_mp=meta.get("min_blocks_per_mp"),
        )

    def _publish_prog_index(meta: dict[str, Any]) -> None:
        _update_offline_index(
            root,
            target,
            prog_logical_key,
            {
                "kind": "program",
                "name": pname,
                "cache_key": ckey,
                "entry_dir": entry_dir.name,
                "program_hash": prog_hash,
                "plan_hash": plan_hash,
                "max_regs": max_regs,
                "min_blocks_per_mp": min_blocks_per_mp,
                "nofma": bool(nofma),
                "stack_bytes": meta.get("stack_bytes"),
            },
        )
        _cas_mirror_entry(
            logical_key=prog_logical_key,
            kind="program",
            name=pname,
            target=target,
            meta=meta,
            so_path=so_file,
            hdr_path=hdr_file,
            man_path=man_file,
            ptx_path=(ptx_file if ptx_file.is_file() else None),
            max_regs=max_regs,
            nofma=bool(nofma),
            min_blocks_per_mp=min_blocks_per_mp,
            acf_sha=acf_tag,
        )

    t0 = time.perf_counter()
    if not fresh:
        with _aot_entry_lock(entry_dir):
            if meta_file.is_file() and so_file.is_file() and hdr_file.is_file() and man_file.is_file():
                meta = _enrich_sass_if_needed(
                    json.loads(meta_file.read_text(encoding="utf-8")), so_file, meta_file, holds_lock=True
                )
                return _record_prog(
                    _artifact_from_meta(
                        meta=meta,
                        name=pname,
                        target=target,
                        program_hash=prog_hash,
                        plan_hash=plan_hash,
                        toolchain_sig=tc_sig,
                        cache_key=ckey,
                        so_path=so_file,
                        header_path=hdr_file,
                        manifest_path=man_file,
                        requested_target=requested_target,
                        ptx_path=(ptx_file if ptx_file.is_file() else None),
                    )
                )
            stage = Path(tempfile.mkdtemp(prefix=f"sleek_aot_{pname}_"))
            try:
                file_pairs, meta = _compile_stage_and_build_meta(stage)
                _atomic_publish_entry(entry_dir, file_pairs, meta_file, meta)
                _publish_prog_index(meta)
                return _record_prog(_finish_fresh_artifact(meta, round(time.perf_counter() - t0, 3)))
            finally:
                shutil.rmtree(stage, ignore_errors=True)

    stage = Path(tempfile.mkdtemp(prefix=f"sleek_aot_{pname}_"))
    try:
        file_pairs, meta = _compile_stage_and_build_meta(stage)
        with _aot_entry_lock(entry_dir):
            _atomic_publish_entry(entry_dir, file_pairs, meta_file, meta)
            _publish_prog_index(meta)
        return _record_prog(_finish_fresh_artifact(meta, round(time.perf_counter() - t0, 3)))
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# ---------------------------------------------------------------------------
# Hand-Written @cute.jit Factory AOT Engine & Layer-2 Runtime Helpers
# ---------------------------------------------------------------------------


def compile_cute_factory_aot(
    mod_name: str,
    qualname: str,
    *,
    factory_kwargs: dict[str, Any] | None = None,
    arg_specs: Any = None,
    target: str | None = None,
    max_regs: int | Mapping[str, int | None] | None = None,
    min_blocks_per_mp: int | None = None,
    spill_free_fallback: bool | Sequence[int | None] = False,
    nofma: bool = False,
    name: str | None = None,
    allow_spill: bool = False,
    cache_dir: str | Path | None = None,
    fresh: bool = False,
    max_glibc: tuple[int, int] = (2, 39),
    mod_file: str | Path | None = None,
    dep_files: Sequence[str | Path] | None = None,
    frontend_next: bool = True,
    with_sass: bool | None = None,
) -> AotArtifact:
    """Compile (or fetch from disk cache) a hand-written ``@cute.jit`` factory on CPU via persistent workers.

    Cache key is purely content-addressed from the factory module's source bytes, pruned AST-transitive
    ``sleek.*`` helper dependencies (plus optional explicit ``dep_files``), ``qualname``, canonical
    ``factory_kwargs`` JSON, ``arg_specs`` JSON, ``target``, resolved ``max_regs``, optional
    ``min_blocks_per_mp``, ``nofma``, ``cutlass`` version, and ``ptxas`` version (immune to unrelated
    ``source_hash()`` changes).

    ``max_regs`` accepts ``int | None`` or a target-keyed ``Mapping[str, int | None]`` resolved via
    :func:`resolve_target_max_regs`. When ``spill_free_fallback`` is enabled (``True`` for default
    ladder ``(64, 80, 96, 128, None)`` or an explicit budget sequence) and ``allow_spill=False``,
    a spilling initial cap retries strictly looser budgets until finding the tightest verified
    ``0 B``-spill build (recording ``effective_max_regs`` in the manifest and cache).
    """
    from . import _capture
    from ._errors import CaptureError
    from .dsl._core.base import default_card_for
    from .dsl._core.paths import source_hash
    from .dsl._device.compile import cute_ext_compile_disabled, divmod_semantics
    from .ptx import resolve_target

    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    export_name = _sanitize_export_name(name or f"{qualname.replace('.', '_')}")
    fk_dict = dict(factory_kwargs or {})
    fk_json = _canonical_json(fk_dict)
    as_json = _canonical_json(arg_specs) if arg_specs is not None else "null"
    initial_max_regs = resolve_target_max_regs(max_regs, eff_target)
    eff_min_blocks = _validate_min_blocks_per_mp(
        min_blocks_per_mp, context="compile_cute_factory_aot(min_blocks_per_mp)"
    )
    candidates, require_zero_spill, _norm_fb = _resolve_spill_free_candidates(
        initial_max_regs, spill_free_fallback
    )
    fallback_enabled = (not allow_spill) and len(candidates) > 1
    enforce_verified_zero = (not allow_spill) and require_zero_spill

    eff_with_sass = _resolve_with_sass(with_sass)
    mod_bytes, resolved_mod_file = _resolve_module_source_bytes(mod_name, mod_file=mod_file)
    mod_norm_sha = _normalized_source_sha256(mod_bytes, filename=resolved_mod_file or f"{qualname}.py")
    _dep_paths, deps_sha256 = _resolve_ast_deps(
        resolved_mod_file,
        dep_files=dep_files,
        root_bytes=mod_bytes,
    )
    cver, pver, tc_sig, acf_tag = _toolchain_info_no_import()
    eff_divmod = divmod_semantics()
    ext_disabled = cute_ext_compile_disabled()

    def _cand_ckey(
        cand_regs: int | None,
        *,
        fb_cands: Sequence[int | None] | None = None,
    ) -> str:
        return _cute_factory_aot_cache_key(
            mod_source_bytes=mod_bytes,
            qualname=qualname,
            factory_kwargs_json=fk_json,
            arg_specs_json=as_json,
            target=eff_target,
            max_regs=cand_regs,
            nofma=bool(nofma),
            cutlass_ver=cver,
            ptxas_ver=pver,
            divmod_semantics_mode=eff_divmod,
            disable_ext_compile=ext_disabled,
            frontend_next=bool(frontend_next),
            acf_tag=acf_tag,
            deps_sha256=deps_sha256,
            min_blocks_per_mp=eff_min_blocks,
            spill_free_candidates=fb_cands,
        )

    init_ckey = _cand_ckey(initial_max_regs)
    prog_hash = f"factory:{mod_norm_sha[:16]}"
    logical_key = _factory_logical_key(
        name=export_name,
        mod_name=mod_name,
        qualname=qualname,
        factory_kwargs_json=fk_json,
        arg_specs_json=as_json,
        target=eff_target,
        max_regs=initial_max_regs,
        min_blocks_per_mp=eff_min_blocks,
        nofma=bool(nofma),
        frontend_next=bool(frontend_next),
        spill_free_candidates=(candidates if fallback_enabled else None),
        acf_tag=acf_tag,
        divmod_semantics_mode=eff_divmod,
        disable_ext_compile=ext_disabled,
    )

    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    init_dir = root / eff_target / f"{export_name}_{init_ckey}"
    fb_ckey = _cand_ckey(initial_max_regs, fb_cands=candidates) if fallback_enabled else ""
    fb_dir = (root / eff_target / f"{export_name}_{fb_ckey}") if fallback_enabled else init_dir

    def _entry_paths(edir: Path) -> tuple[Path, Path, Path, Path, Path]:
        return (
            edir / "aot_meta.json",
            edir / f"{export_name}.so",
            edir / f"{export_name}.h",
            edir / f"{export_name}.manifest.json",
            edir / f"{export_name}.ptx",
        )

    def _enrich_factory_sass(
        meta_obj: dict[str, Any],
        sf_path: Path,
        mf_path: Path | None = None,
        *,
        holds_lock: bool = False,
    ) -> dict[str, Any]:
        return _heal_meta_resources(meta_obj, sf_path, mf_path, with_sass=eff_with_sass, holds_lock=holds_lock)

    def _record_factory(res_art: AotArtifact) -> AotArtifact:
        _record_aot_event(
            {
                "kind": "cute_factory",
                "name": export_name,
                "mod_name": mod_name,
                "qualname": qualname,
                "factory_kwargs_json": fk_json,
                "arg_specs_json": as_json,
                "target": eff_target,
                "cache_key": res_art.cache_key,
                "logical_key": logical_key,
                "entry_dir": res_art.so_path.parent.name,
                "so_path": str(res_art.so_path),
                "cached": bool(res_art.cached),
                "mod_sha256": mod_norm_sha,
                "deps_sha256": deps_sha256,
                "max_regs": initial_max_regs,
                "effective_max_regs": res_art.effective_max_regs,
                "min_blocks_per_mp": eff_min_blocks,
                "nofma": bool(nofma),
                "frontend_next": bool(frontend_next),
                "regs": res_art.regs,
                "stack_bytes": res_art.stack_bytes,
            }
        )
        return res_art

    def _check_cached_spill(meta_obj: dict[str, Any]) -> None:
        sb = meta_obj.get("stack_bytes")
        if allow_spill:
            return
        if enforce_verified_zero:
            if not _is_zero_spill(sb):
                raise RuntimeError(
                    f"compile_cute_factory_aot({export_name!r}, {eff_target}): cached artifact is not "
                    f"verified 0 B-spill (STACK={sb!r})"
                )
        elif _has_spill(sb):
            raise RuntimeError(
                f"compile_cute_factory_aot({export_name!r}, {eff_target}): local-memory stack spill detected "
                f"(STACK={int(sb)} B > 0 B; pass allow_spill=True only if intentionally permitted)"
            )

    def _try_load_cached_dir(
        edir: Path,
        expected_ckey: str,
        *,
        skip_on_spill: bool,
        holds_lock: bool = False,
    ) -> AotArtifact | None:
        mf, sf, hf, manf, pf = _entry_paths(edir)
        if not (mf.is_file() and sf.is_file() and hf.is_file() and manf.is_file()):
            return None
        try:
            meta = json.loads(mf.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(meta, dict):
            return None
        meta = _enrich_factory_sass(meta, sf, mf, holds_lock=holds_lock)
        if skip_on_spill:
            if not _is_zero_spill(meta.get("stack_bytes")):
                return None
        else:
            _check_cached_spill(meta)
        return _record_factory(
            _artifact_from_meta(
                meta=meta,
                name=export_name,
                target=eff_target,
                program_hash=str(meta.get("program_hash", prog_hash)),
                plan_hash=str(meta.get("plan_hash", f"opts:{expected_ckey[:16]}")),
                toolchain_sig=tc_sig,
                cache_key=expected_ckey,
                so_path=sf,
                header_path=hf,
                manifest_path=manf,
                requested_target=eff_target,
                ptx_path=(pf if pf.is_file() else None),
            )
        )

    # 1. Fast disk-cache hit BEFORE touching workers or importing cutlass
    if not fresh:
        hit = _try_load_cached_dir(init_dir, init_ckey, skip_on_spill=fallback_enabled)
        if hit is not None:
            return hit
        if fallback_enabled:
            hit = _try_load_cached_dir(fb_dir, fb_ckey, skip_on_spill=True)
            if hit is not None:
                return hit

    # 2. Fail closed during CUDA Graph capture on any cache miss / fresh rebuild
    if _capture.depth > 0:
        raise CaptureError(
            f"cannot compile/load kernel {export_name!r} ({eff_target}): "
            "not cached during CUDA Graph capture; warm up outside sleek.cuda.graph(...) first"
        )

    # 3. Offline / precompiled-only guard: exact pinned offline_index.json ONLY (never glob or mtime fallback!)
    offline, offline_flag = _is_offline_mode()
    if offline:
        idx_path = offline_index_path(root, eff_target)
        idx_entries = _load_offline_index(idx_path)
        pinned = idx_entries.get(logical_key)
        if isinstance(pinned, dict):
            pinned_mod_sha = str(pinned.get("mod_sha256") or "")
            pinned_deps_sha = str(pinned.get("deps_sha256") or "")
            if pinned_mod_sha != mod_norm_sha or pinned_deps_sha != deps_sha256:
                raise RuntimeError(
                    f"{offline_flag}: pinned offline_index entry for {export_name!r} ({eff_target}) "
                    f"in {idx_path} does not match current source/dependency hashes "
                    f"(expected mod={mod_norm_sha[:12]}/deps={deps_sha256[:12] or 'none'}, "
                    f"pinned mod={pinned_mod_sha[:12]}/deps={pinned_deps_sha[:12] or 'none'}); "
                    "refusing to load stale kernel"
                )
            p_dir_name = str(pinned.get("entry_dir") or "")
            p_ckey = str(pinned.get("cache_key") or "")
            if p_dir_name and p_ckey:
                cand_dir = _safe_entry_dir(root / eff_target, p_dir_name, "offline_index.entry_dir")
                cm, cs, ch, cf, cp = _entry_paths(cand_dir)
                if cm.is_file() and cs.is_file() and ch.is_file() and cf.is_file():
                    try:
                        meta = json.loads(cm.read_text(encoding="utf-8"))
                    except (OSError, ValueError, TypeError):
                        meta = None
                    if (
                        isinstance(meta, dict)
                        and meta.get("target") == eff_target
                        and meta.get("cache_key") == p_ckey
                        and meta.get("kind") == "cute_factory"
                        and meta.get("mod_name") == mod_name
                        and meta.get("qualname") == qualname
                        and meta.get("factory_kwargs_json") == fk_json
                        and meta.get("arg_specs_json") == as_json
                        and meta.get("min_blocks_per_mp") == eff_min_blocks
                        and bool(meta.get("nofma", False)) == bool(nofma)
                        and (meta.get("frontend_next") is None or bool(meta.get("frontend_next")) == bool(frontend_next))
                    ):
                        meta = _enrich_factory_sass(meta, cs, cm)
                        _check_cached_spill(meta)
                        return _record_factory(
                            _artifact_from_meta(
                                meta=meta,
                                name=export_name,
                                target=eff_target,
                                program_hash=str(meta.get("program_hash", prog_hash)),
                                plan_hash=str(meta.get("plan_hash", f"opts:{p_ckey[:16]}")),
                                toolchain_sig=tc_sig,
                                cache_key=p_ckey,
                                so_path=cs,
                                header_path=ch,
                                manifest_path=cf,
                                requested_target=eff_target,
                                ptx_path=(cp if cp.is_file() else None),
                            )
                        )
        raise RuntimeError(
            f"{offline_flag}: precompiled AOT artifact not found for name={export_name!r}, "
            f"target={eff_target!r}, cache_dir={root} ({mod_name}:{qualname})"
        )

    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if not cc:
        raise RuntimeError("No C linker (cc/gcc/clang) found to link AOT .so")

    def _build_meta_dict(
        *,
        manifest: dict[str, Any],
        target_ckey: str,
        cand_regs: int | None,
        glibc_str: str,
        lint_info: dict[str, Any] | None,
        regs: int | None,
        stack_bytes: int | None,
        insn_counts: dict[str, int] | None,
        total_insns: int,
        dev_elfs: int,
        sass_avail: bool,
        requested_regs: int | None = None,
        include_requested: bool = False,
        fallback_attempts: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        ptx_m = manifest.get("ptx") or {}
        ptx_norm = str(ptx_m.get("norm") or "")
        ptx_bag = str(ptx_m.get("bag") or "")
        card = manifest.get("card", default_card_for(eff_target))
        sh = source_hash()  # Informational metadata ONLY — never part of cache_key
        dsl_ver = str((manifest.get("toolchain") or {}).get("cutlass_dsl") or cver)
        meta: dict[str, Any] = {
            "schema": "sleek.aot.v2",
            "kind": "cute_factory",
            "name": export_name,
            "mod_name": mod_name,
            "qualname": qualname,
            "factory_kwargs_json": fk_json,
            "arg_specs_json": as_json,
            "target": eff_target,
            "card": card,
            "program_hash": prog_hash,
            "plan_hash": f"opts:{target_ckey[:16]}",
            "toolchain_sig": tc_sig,
            "cache_key": target_ckey,
            "ptx_norm": ptx_norm,
            "ptx_bag": ptx_bag,
            "lint": lint_info,
            "max_glibc": glibc_str,
            "dsl_version": dsl_ver,
            "source_hash": sh,
            "regs": regs,
            "stack_bytes": stack_bytes,
            "insn_counts": insn_counts,
            "total_instructions": total_insns,
            "device_elfs": dev_elfs,
            "sass_available": sass_avail,
            "max_regs": cand_regs,
            "effective_max_regs": cand_regs,
            "nofma": bool(nofma),
            "frontend_next": bool(frontend_next),
        }
        if eff_min_blocks is not None:
            meta["min_blocks_per_mp"] = eff_min_blocks
        if include_requested:
            meta["requested_max_regs"] = requested_regs
        if fallback_attempts:
            meta["spill_free_fallback_attempts"] = list(fallback_attempts)
        if deps_sha256:
            meta["deps_sha256"] = deps_sha256
        meta["mod_sha256"] = mod_norm_sha
        return meta

    def _finish_fresh(edir: Path, target_ckey: str, meta: dict[str, Any], elapsed_s: float) -> AotArtifact:
        _mf, sf, hf, manf, pf = _entry_paths(edir)
        _update_offline_index(
            root,
            eff_target,
            logical_key,
            {
                "kind": "cute_factory",
                "name": export_name,
                "mod_name": mod_name,
                "qualname": qualname,
                "cache_key": target_ckey,
                "entry_dir": edir.name,
                "mod_sha256": mod_norm_sha,
                "deps_sha256": deps_sha256,
                "max_regs": initial_max_regs,
                "effective_max_regs": meta.get("effective_max_regs"),
                "min_blocks_per_mp": eff_min_blocks,
                "nofma": bool(nofma),
                "frontend_next": bool(frontend_next),
                "stack_bytes": meta.get("stack_bytes"),
            },
        )
        _cas_mirror_entry(
            logical_key=logical_key,
            kind="cute_factory",
            name=export_name,
            target=eff_target,
            meta=meta,
            so_path=sf,
            hdr_path=hf,
            man_path=manf,
            ptx_path=(pf if pf.is_file() else None),
            max_regs=meta.get("effective_max_regs"),
            nofma=bool(nofma),
            min_blocks_per_mp=eff_min_blocks,
            acf_sha=acf_tag,
        )
        return _record_factory(
            AotArtifact(
                name=export_name,
                target=eff_target,
                card=meta["card"],
                program_hash=str(meta.get("program_hash", prog_hash)),
                plan_hash=str(meta.get("plan_hash", f"opts:{target_ckey[:16]}")),
                toolchain_sig=tc_sig,
                cache_key=target_ckey,
                so_path=sf,
                header_path=hf,
                manifest_path=manf,
                ptx_norm=meta["ptx_norm"],
                ptx_bag=meta["ptx_bag"],
                lint=meta["lint"],
                max_glibc=meta["max_glibc"],
                compile_s=elapsed_s,
                cached=False,
                dsl_version=meta["dsl_version"],
                source_hash=meta["source_hash"],
                regs=meta["regs"],
                stack_bytes=meta["stack_bytes"],
                insn_counts=meta["insn_counts"],
                requested_target="",
                total_instructions=int(meta.get("total_instructions", 0) or 0),
                device_elfs=int(meta.get("device_elfs", 0) or 0),
                sass_available=bool(meta.get("sass_available", False)),
                ptx_path=(pf if pf.is_file() else None),
                effective_max_regs=meta.get("effective_max_regs"),
                min_blocks_per_mp=meta.get("min_blocks_per_mp"),
            )
        )

    def _compile_one_budget(
        stage: Path,
        cand_regs: int | None,
    ) -> tuple[
        dict[str, Any],
        Path,
        Path,
        Path | None,
        int | None,
        int | None,
        dict[str, int] | None,
        int,
        int,
        bool,
        str,
        dict[str, Any] | None,
    ]:
        manifest = _compile_cute_factory_via_worker(
            mod_name,
            qualname,
            factory_kwargs=fk_dict,
            target=eff_target,
            out_dir=stage,
            export_name=export_name,
            max_regs=cand_regs,
            min_blocks_per_mp=eff_min_blocks,
            nofma=bool(nofma),
            control=False,
            mod_file=resolved_mod_file,
            frontend_next=bool(frontend_next),
        )
        obj_src = stage / manifest["object"]["file"]
        hdr_src = stage / manifest["object"]["header"]
        so_stage = stage / f"{export_name}.so"
        subprocess.run([cc, "-shared", "-o", str(so_stage), str(obj_src)], check=True, capture_output=True)
        glibc_str = check_glibc_max(so_stage, max_ver=max_glibc)
        regs, stack_bytes, insn_counts, total_insns, dev_elfs, sass_avail = _inspect_so_resources_for_publish(
            so_stage,
            with_sass=eff_with_sass,
            raise_on_invalid=not enforce_verified_zero,
        )

        lint_info = _extract_lint_info(manifest)
        if lint_info is not None:
            if lint_info.get("lint") == "fail":
                raise RuntimeError(
                    f"compile_cute_factory_aot({export_name!r}, {eff_target}): sleek-ptx fence_lint FAILED "
                    f"({lint_info.get('fenced', 0)}/{lint_info.get('releases', 0)} fenced)"
                )
            if lint_info.get("pdl_lint") == "fail":
                raise RuntimeError(
                    f"compile_cute_factory_aot({export_name!r}, {eff_target}): sleek-ptx pdl_lint FAILED "
                    f"(waits={lint_info.get('pdl_wait_count', 0)}, launches={lint_info.get('pdl_launch_count', 0)})"
                )
        ptx_src = _materialize_stage_ptx(stage, export_name)
        return (
            manifest,
            so_stage,
            hdr_src,
            ptx_src,
            regs,
            stack_bytes,
            insn_counts,
            total_insns,
            dev_elfs,
            sass_avail,
            glibc_str,
            lint_info,
        )

    def _publish_to_dir(
        edir: Path,
        *,
        so_src: Path,
        hdr_src: Path,
        man_src: Path,
        ptx_src: Path | None,
        meta_obj: dict[str, Any],
        already_locked: bool,
    ) -> None:
        mf, sf, hf, manf, pf = _entry_paths(edir)
        pairs: list[tuple[Path, Path]] = [(so_src, sf), (hdr_src, hf), (man_src, manf)]
        if ptx_src is not None and ptx_src.is_file():
            pairs.append((ptx_src, pf))
        if already_locked:
            _atomic_publish_entry(edir, tuple(pairs), mf, meta_obj)
        else:
            with _aot_entry_lock(edir):
                _atomic_publish_entry(edir, tuple(pairs), mf, meta_obj)

    def _execute_compile_ladder(t0: float, *, holds_primary_lock: bool) -> AotArtifact:
        attempts: list[dict[str, Any]] = []
        for cand_regs in candidates:
            is_initial = cand_regs == initial_max_regs
            cand_ckey = init_ckey if is_initial else _cand_ckey(cand_regs)
            cand_dir = init_dir if is_initial else (root / eff_target / f"{export_name}_{cand_ckey}")

            # Reuse an existing verified 0 B-spill cached build for a fallback step when not fresh
            if (not fresh) and fallback_enabled and (not is_initial):
                c_mf, c_sf, c_hf, c_manf, c_pf = _entry_paths(cand_dir)
                if c_mf.is_file() and c_sf.is_file() and c_hf.is_file() and c_manf.is_file():
                    try:
                        c_meta = json.loads(c_mf.read_text(encoding="utf-8"))
                    except (OSError, ValueError, TypeError):
                        c_meta = None
                    if isinstance(c_meta, dict) and _is_zero_spill(c_meta.get("stack_bytes")):
                        try:
                            c_man = json.loads(c_manf.read_text(encoding="utf-8"))
                        except (OSError, ValueError, TypeError):
                            c_man = None
                        if isinstance(c_man, dict):
                            fb_man = dict(c_man)
                            fb_man["effective_max_regs"] = cand_regs
                            fb_man["requested_max_regs"] = initial_max_regs
                            if eff_min_blocks is not None:
                                fb_man["min_blocks_per_mp"] = eff_min_blocks
                            win_attempts = attempts + [
                                {
                                    "max_regs": cand_regs,
                                    "regs": c_meta.get("regs"),
                                    "stack_bytes": c_meta.get("stack_bytes"),
                                }
                            ]
                            fb_meta = dict(c_meta)
                            fb_meta["cache_key"] = fb_ckey
                            fb_meta["plan_hash"] = f"opts:{fb_ckey[:16]}"
                            fb_meta["max_regs"] = cand_regs
                            fb_meta["effective_max_regs"] = cand_regs
                            fb_meta["requested_max_regs"] = initial_max_regs
                            fb_meta["spill_free_fallback_attempts"] = win_attempts
                            if eff_min_blocks is not None:
                                fb_meta["min_blocks_per_mp"] = eff_min_blocks
                            stage_fb = Path(tempfile.mkdtemp(prefix=f"sleek_fb_{export_name}_"))
                            try:
                                fb_man_path = stage_fb / f"{export_name}.manifest.json"
                                fb_man_path.write_text(
                                    json.dumps(fb_man, indent=1, sort_keys=True), encoding="utf-8"
                                )
                                _publish_to_dir(
                                    fb_dir,
                                    so_src=c_sf,
                                    hdr_src=c_hf,
                                    man_src=fb_man_path,
                                    ptx_src=(c_pf if c_pf.is_file() else None),
                                    meta_obj=fb_meta,
                                    already_locked=holds_primary_lock,
                                )
                            finally:
                                shutil.rmtree(stage_fb, ignore_errors=True)
                            return _finish_fresh(fb_dir, fb_ckey, fb_meta, round(time.perf_counter() - t0, 3))

            stage = Path(tempfile.mkdtemp(prefix=f"sleek_cf_{export_name}_"))
            try:
                (
                    manifest,
                    so_stage,
                    hdr_src,
                    ptx_src,
                    regs,
                    stack_bytes,
                    insn_counts,
                    total_insns,
                    dev_elfs,
                    sass_avail,
                    glibc_str,
                    lint_info,
                ) = _compile_one_budget(stage, cand_regs)

                if not allow_spill:
                    if enforce_verified_zero:
                        if not _is_zero_spill(stack_bytes):
                            attempts.append({"max_regs": cand_regs, "regs": regs, "stack_bytes": stack_bytes})
                            continue
                    elif _has_spill(stack_bytes):
                        raise RuntimeError(
                            f"compile_cute_factory_aot({export_name!r}, {eff_target}): local-memory stack spill detected "
                            f"(STACK={stack_bytes} B > 0 B; pass allow_spill=True only if intentionally permitted)"
                        )

                cand_man = dict(manifest)
                cand_man["effective_max_regs"] = cand_regs
                if eff_min_blocks is not None:
                    cand_man["min_blocks_per_mp"] = eff_min_blocks
                cand_man_path = stage / f"{export_name}.cand.manifest.json"
                cand_man_path.write_text(json.dumps(cand_man, indent=1, sort_keys=True), encoding="utf-8")

                cand_meta = _build_meta_dict(
                    manifest=cand_man,
                    target_ckey=cand_ckey,
                    cand_regs=cand_regs,
                    glibc_str=glibc_str,
                    lint_info=lint_info,
                    regs=regs,
                    stack_bytes=stack_bytes,
                    insn_counts=insn_counts,
                    total_insns=total_insns,
                    dev_elfs=dev_elfs,
                    sass_avail=sass_avail,
                )

                if is_initial:
                    _publish_to_dir(
                        init_dir,
                        so_src=so_stage,
                        hdr_src=hdr_src,
                        man_src=cand_man_path,
                        ptx_src=ptx_src,
                        meta_obj=cand_meta,
                        already_locked=(holds_primary_lock and not fallback_enabled),
                    )
                    return _finish_fresh(init_dir, init_ckey, cand_meta, round(time.perf_counter() - t0, 3))

                # Winning looser budget: publish clean concrete entry AND isolated fallback cache entry
                _publish_to_dir(
                    cand_dir,
                    so_src=so_stage,
                    hdr_src=hdr_src,
                    man_src=cand_man_path,
                    ptx_src=ptx_src,
                    meta_obj=cand_meta,
                    already_locked=False,
                )
                win_attempts = attempts + [{"max_regs": cand_regs, "regs": regs, "stack_bytes": stack_bytes}]
                fb_man = dict(cand_man)
                fb_man["requested_max_regs"] = initial_max_regs
                fb_man_path = stage / f"{export_name}.fb.manifest.json"
                fb_man_path.write_text(json.dumps(fb_man, indent=1, sort_keys=True), encoding="utf-8")
                fb_meta = _build_meta_dict(
                    manifest=fb_man,
                    target_ckey=fb_ckey,
                    cand_regs=cand_regs,
                    glibc_str=glibc_str,
                    lint_info=lint_info,
                    regs=regs,
                    stack_bytes=stack_bytes,
                    insn_counts=insn_counts,
                    total_insns=total_insns,
                    dev_elfs=dev_elfs,
                    sass_avail=sass_avail,
                    requested_regs=initial_max_regs,
                    include_requested=True,
                    fallback_attempts=win_attempts,
                )
                _publish_to_dir(
                    fb_dir,
                    so_src=so_stage,
                    hdr_src=hdr_src,
                    man_src=fb_man_path,
                    ptx_src=ptx_src,
                    meta_obj=fb_meta,
                    already_locked=holds_primary_lock,
                )
                return _finish_fresh(fb_dir, fb_ckey, fb_meta, round(time.perf_counter() - t0, 3))
            finally:
                shutil.rmtree(stage, ignore_errors=True)

        tried_summary = ", ".join(
            f"max_regs={a['max_regs']!r}->regs={a['regs']!r}/stack={a['stack_bytes']!r}B"
            for a in attempts
        )
        raise RuntimeError(
            f"compile_cute_factory_aot({export_name!r}, {eff_target}): spill_free_fallback found no "
            f"verified 0 B-spill build (requested_max_regs={initial_max_regs!r}; tried: {tried_summary})"
        )

    t0 = time.perf_counter()
    if not fresh:
        primary_lock_dir = fb_dir if fallback_enabled else init_dir
        with _aot_entry_lock(primary_lock_dir):
            hit = _try_load_cached_dir(
                init_dir,
                init_ckey,
                skip_on_spill=fallback_enabled,
                holds_lock=(not fallback_enabled),
            )
            if hit is not None:
                return hit
            if fallback_enabled:
                hit = _try_load_cached_dir(fb_dir, fb_ckey, skip_on_spill=True, holds_lock=True)
                if hit is not None:
                    return hit
            if _capture.depth > 0:
                raise CaptureError(
                    f"cannot compile/load kernel {export_name!r} ({eff_target}): "
                    "not cached during CUDA Graph capture; warm up outside sleek.cuda.graph(...) first"
                )
            return _execute_compile_ladder(t0, holds_primary_lock=True)

    return _execute_compile_ladder(t0, holds_primary_lock=False)


def load_aot_cobject(
    artifact_or_so_path: AotArtifact | str | Path,
    *,
    header_path: str | Path | None = None,
    header_text: str | None = None,
):
    """Load and per-process cache a Layer-2 ``_CObject`` for an ``AotArtifact`` or ``.so`` path."""
    from ._hosted_launch import _CObject

    if isinstance(artifact_or_so_path, AotArtifact):
        so_p = Path(artifact_or_so_path.so_path).resolve()
        hdr_p = Path(header_path).resolve() if header_path is not None else Path(artifact_or_so_path.header_path).resolve()
    else:
        so_p = Path(artifact_or_so_path).resolve()
        hdr_p = Path(header_path).resolve() if header_path is not None else so_p.with_suffix(".h")

    st = so_p.stat()
    ckey = (str(so_p), st.st_mtime_ns, st.st_size)
    with _COBJECT_CACHE_LOCK:
        cached = _COBJECT_CACHE.get(ckey)
        if cached is not None:
            if isinstance(artifact_or_so_path, AotArtifact) and getattr(cached, "_aot_artifact", None) is None:
                cached._aot_artifact = artifact_or_so_path
            return cached
    htxt = header_text if header_text is not None else hdr_p.read_text(encoding="utf-8")
    obj = _CObject(so_p, htxt)
    if isinstance(artifact_or_so_path, AotArtifact):
        obj._aot_artifact = artifact_or_so_path
    with _COBJECT_CACHE_LOCK:
        existing = _COBJECT_CACHE.get(ckey)
        if existing is not None:
            if isinstance(artifact_or_so_path, AotArtifact) and getattr(existing, "_aot_artifact", None) is None:
                existing._aot_artifact = artifact_or_so_path
            return existing
        _COBJECT_CACHE[ckey] = obj
        return obj


def _aot_pdl_audit_verdict(artifact: Any) -> tuple[bool, str]:
    """Strict fail-closed PDL safety check for an AOT artifact (never trusts bare bool flags)."""
    from . import _capture

    lint = getattr(artifact, "lint", None) if artifact is not None else None
    return _capture.eval_pdl_lint_dict(lint, missing_reason="no pdl_lint metadata")


class ScalarAotLauncher:
    """Invoke an exported scalar-argument CuTe AOT ``_CObject`` with zero per-call allocations.

    Expects the compiled ``@cute.jit`` wrapper signature to consist solely of scalar C arguments
    matching ``arg_types``, followed by ``cudaStream_t stream`` (and the wrapper's trailing
    ``int32_t ret`` slot).
    """

    __slots__ = (
        "_arg_types",
        "_capture_mod",
        "_cobj",
        "_entry",
        "_n_args",
        "_name",
        "_pdl_reason",
        "_pdl_safe",
        "_tls",
    )

    def __init__(
        self,
        cobj: Any,
        arg_types: tuple[type, ...],
        *,
        name: str = "aot",
    ) -> None:
        from . import _capture

        self._cobj = cobj
        self._entry = cobj.entry
        self._arg_types = tuple(arg_types)
        self._n_args = len(self._arg_types) + 2
        self._name = str(name)
        self._tls = threading.local()
        self._capture_mod = _capture
        self._pdl_safe, self._pdl_reason = _aot_pdl_audit_verdict(getattr(cobj, "_aot_artifact", None))

    def _slots(self):
        tls = self._tls
        st = getattr(tls, "state", None)
        if st is None:
            slots = [ct(0) for ct in self._arg_types]
            stream_slot = ctypes.c_void_p(0)
            ret_slot = ctypes.c_int32(0)
            ptrs = [ctypes.addressof(s) for s in slots]
            ptrs.append(ctypes.addressof(stream_slot))
            ptrs.append(ctypes.addressof(ret_slot))
            arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
            st = (slots, stream_slot, ret_slot, arr, ctypes.addressof(arr))
            tls.state = st
        return st

    def launch(
        self,
        stream_handle: int | None,
        *values: Any,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        """Launch the compiled kernel on ``stream_handle`` with positional scalar or tensor ``values``."""
        slots, stream_slot, ret_slot, _arr, arr_addr = self._slots()
        if len(values) != len(slots):
            raise ValueError(
                f"{self._name}: expected {len(slots)} scalar args, got {len(values)}"
            )
        cap = self._capture_mod
        capturing = cap.depth > 0
        if capturing:
            cap.keep(self._cobj)
            for t in keep_tensors:
                if t is not None:
                    cap.keep(t)
        for slot, val in zip(slots, values, strict=True):
            if isinstance(val, int):
                slot.value = val
            elif hasattr(val, "data_ptr"):
                if capturing:
                    cap.keep(val)
                slot.value = int(val.data_ptr())
            else:
                slot.value = val
        exec_stream = int(stream_handle) if stream_handle else 0
        stream_slot.value = exec_stream
        ret_slot.value = 0
        self._entry(arr_addr, self._n_args)
        rc = int(ret_slot.value)
        if rc:
            raise RuntimeError(f"{self._name}: CuTe AOT launch failed (cudaError {rc})")
        if capturing:
            cap.record_kernel_launch(
                self._name,
                pdl_safe=self._pdl_safe,
                reason=self._pdl_reason,
                stream_handle=exec_stream,
            )


def resolve_stream_handle(ref: Any = None, stream: Any = None) -> int:
    """Resolve ``stream`` (or ``ref``'s active stream) into a raw ``CUstream`` integer handle."""
    from . import _native
    from ._hosted_launch import _stream_handle_or_none
    from .ptx import resolve_stream

    eff = resolve_stream(ref=ref, stream=stream)
    if eff is None:
        return int(_native.current_stream_handle())
    h = _stream_handle_or_none(eff)
    return 0 if h is None else int(h)


_AOT_C_SCALAR_MAP: dict[str, type] = {
    "bool": ctypes.c_bool,
    "int8_t": ctypes.c_int8,
    "uint8_t": ctypes.c_uint8,
    "int16_t": ctypes.c_int16,
    "uint16_t": ctypes.c_uint16,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "int64_t": ctypes.c_int64,
    "uint64_t": ctypes.c_uint64,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "void *": ctypes.c_void_p,
    "cudaStream_t": ctypes.c_void_p,
    "CUstream": ctypes.c_void_p,
}

_AOT_STREAM_TYPES: frozenset[str] = frozenset({"cudaStream_t", "CUstream"})
_AOT_PTR_CTYPES: tuple[type, ...] = (ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64)
_AOT_FLOAT_CTYPES: tuple[type, ...] = (ctypes.c_float, ctypes.c_double)
_AOT_VOIDP_MAX: int = (1 << (ctypes.sizeof(ctypes.c_void_p) * 8)) - 1
_AOT_INT_BOUNDS: dict[type, tuple[int, int]] = {
    ctypes.c_int8: (-(1 << 7), (1 << 7) - 1),
    ctypes.c_uint8: (0, (1 << 8) - 1),
    ctypes.c_int16: (-(1 << 15), (1 << 15) - 1),
    ctypes.c_uint16: (0, (1 << 16) - 1),
    ctypes.c_int32: (-(1 << 31), (1 << 31) - 1),
    ctypes.c_uint32: (0, (1 << 32) - 1),
    ctypes.c_int64: (-(1 << 63), (1 << 63) - 1),
    ctypes.c_uint64: (0, (1 << 64) - 1),
    ctypes.c_void_p: (0, _AOT_VOIDP_MAX),
}
_KIND_SCALAR = 0
_KIND_TENSOR = 1


def _parse_c_param_type(raw: str) -> str:
    """Parse a C wrapper parameter declaration into its normalized type token string.

    Folds any leading ``*`` attached to the parameter name into the type string so
    ``"void *ptr"`` normalizes to ``"void *"`` instead of failing lookup on ``"void"``.
    """
    tokens = raw.strip().split()
    if not tokens:
        return ""
    if tokens[0] == "const" and len(tokens) > 1:
        tokens = tokens[1:]
    if len(tokens) == 1:
        c_ty = tokens[0]
    else:
        name_tok = tokens[-1]
        type_tokens = list(tokens[:-1])
        n_stars = len(name_tok) - len(name_tok.lstrip("*"))
        if n_stars:
            type_tokens.append("*" * n_stars)
        c_ty = " ".join(type_tokens)
    if c_ty.endswith("*"):
        stripped = c_ty.rstrip("*")
        stars = c_ty[len(stripped) :]
        if stripped and not stripped.endswith(" "):
            c_ty = f"{stripped} {stars}"
    return c_ty


def _introspect_tensor_struct(struct_cls: type[ctypes.Structure]) -> tuple[int, int, int, int]:
    """Return ``(n_shapes, n_strides, shape_max, stride_max)`` for an exported CuTe tensor ``ctypes.Structure``."""
    has_data = False
    n_shapes = 0
    n_strides = 0
    shape_max = 0
    stride_max = 0
    for fname, ftype in struct_cls._fields_:
        if fname == "data":
            has_data = True
        elif fname == "dynamic_shapes":
            if not (isinstance(ftype, type) and issubclass(ftype, ctypes.Array)):
                raise RuntimeError(
                    f"Unsupported non-array dynamic_shapes field in CuTe AOT struct: {struct_cls._fields_!r}"
                )
            n_shapes = int(ftype._length_)
            elem_bounds = _AOT_INT_BOUNDS.get(ftype._type_)
            if elem_bounds is None:
                raise RuntimeError(
                    f"Unsupported dynamic_shapes element type {ftype._type_!r} in {struct_cls._fields_!r}"
                )
            shape_max = elem_bounds[1]
        elif fname == "dynamic_strides":
            if not (isinstance(ftype, type) and issubclass(ftype, ctypes.Array)):
                raise RuntimeError(
                    f"Unsupported non-array dynamic_strides field in CuTe AOT struct: {struct_cls._fields_!r}"
                )
            n_strides = int(ftype._length_)
            elem_bounds = _AOT_INT_BOUNDS.get(ftype._type_)
            if elem_bounds is None:
                raise RuntimeError(
                    f"Unsupported dynamic_strides element type {ftype._type_!r} in {struct_cls._fields_!r}"
                )
            stride_max = elem_bounds[1]
        else:
            raise RuntimeError(
                f"Unsupported field {fname!r} in CuTe AOT tensor struct: {struct_cls._fields_!r}"
            )
    if not has_data:
        raise RuntimeError(f"CuTe AOT tensor struct missing 'data' field: {struct_cls._fields_!r}")
    if not ((n_shapes == 0 and n_strides == 0) or (n_shapes >= 1 and n_strides in (0, n_shapes - 1, n_shapes))):
        raise RuntimeError(
            f"Unsupported CuTe AOT tensor struct rank (dynamic_shapes={n_shapes}, dynamic_strides={n_strides})"
        )
    return n_shapes, n_strides, shape_max, stride_max


def _is_contiguous_strides(shape: tuple[int, ...], strides: tuple[int, ...]) -> bool:
    """Return True iff ``(shape, strides)`` describes a contiguous row-major (C-order) layout."""
    if len(shape) != len(strides):
        return False
    total = 1
    for d in shape:
        if d == 0:
            return True
        total *= d
    if total <= 1:
        return True
    expected = 1
    for d, s in zip(reversed(shape), reversed(strides), strict=True):
        if d > 1:
            if s != expected:
                return False
        expected *= d
    return True


def _check_nonneg_int(val: Any, label: str, kernel_name: str, *, max_val: int = _AOT_VOIDP_MAX) -> int:
    if isinstance(val, bool):
        raise TypeError(f"{kernel_name}: {label} must be an integer, got bool")
    try:
        iv = operator.index(val)
    except TypeError as exc:
        raise TypeError(
            f"{kernel_name}: {label} must be an integer, got {type(val).__name__}"
        ) from exc
    if iv < 0 or iv > max_val:
        raise ValueError(f"{kernel_name}: {label}={iv} out of range [0, {max_val}]")
    return iv


def _check_tensor_contiguous(t: Any, shape: tuple[int, ...], kernel_name: str, arg_idx: int) -> None:
    checked = False
    is_contig_fn = getattr(t, "is_contiguous", None)
    if callable(is_contig_fn):
        checked = True
        if not is_contig_fn():
            raise ValueError(f"{kernel_name}: arg {arg_idx} must be contiguous, got shape {shape}")
    stride_fn = getattr(t, "stride", None)
    if callable(stride_fn):
        checked = True
        strides = tuple(int(s) for s in stride_fn())
        if not _is_contiguous_strides(shape, strides):
            raise ValueError(
                f"{kernel_name}: arg {arg_idx} must be contiguous, got shape={shape}, stride={strides}"
            )
    if len(shape) > 1 and not checked:
        raise TypeError(
            f"{kernel_name}: arg {arg_idx} multi-D tensor (shape={shape}) must expose is_contiguous() or stride()"
        )


def _tensor_numel(t: Any, shape: tuple[int, ...]) -> int:
    numel_fn = getattr(t, "numel", None)
    if callable(numel_fn):
        return int(numel_fn())
    n = 1
    for d in shape:
        n *= d
    return n


class CuteAotLauncher:
    """Canonical zero-allocation TLS C-ABI launcher for Layer-2 CuTe AOT ``_CObject``s.

    Supports arbitrary-rank CuTe tensor structs ``(n_shapes, n_strides)`` (including ``(2, 1)``
    2-D row-major tensors, ``(1, 0)`` 1-D or contiguous multi-D scale buffers, ``(0, 0)`` static
    ``dscalar`` structs, and arbitrary N-D compact/row-major/fully-strided tensors), zero-alloc
    ``(ptr, rows, cols)`` tuples, and all C scalar/pointer parameter types.
    """

    __slots__ = (
        "artifact",
        "name",
        "target",
        "pdl",
        "_cobj",
        "_entry",
        "_specs",
        "_n_user_args",
        "_n_total_args",
        "_tls",
        "_capture",
        "_native",
        "_hosted_launch",
        "_cuda_stream_cls",
        "_pdl_safe",
        "_pdl_reason",
    )

    def __init__(self, artifact: Any, cobj: Any, *, pdl: bool = False) -> None:
        from . import _capture, _hosted_launch, _native, cuda
        from ._hosted_launch import _struct_type

        self.artifact = artifact
        self.name = str(artifact.name)
        self.target = str(artifact.target)
        self.pdl = bool(pdl)
        self._cobj = cobj
        self._entry = cobj.entry
        self._pdl_safe, self._pdl_reason = _aot_pdl_audit_verdict(artifact)

        raw_params = [str(p).strip() for p in cobj.params if str(p).strip()]
        if not raw_params or _parse_c_param_type(raw_params[-1]) not in _AOT_STREAM_TYPES:
            raise RuntimeError(
                f"Expected trailing cudaStream_t/CUstream param in {self.name}, got {cobj.params!r}"
            )

        structs = getattr(cobj, "structs", None) or {}
        specs: list[tuple[int, type, int, int, int, int]] = []
        for raw in raw_params[:-1]:
            c_ty = _parse_c_param_type(raw)
            struct_key = c_ty[:-2] if c_ty.endswith(" *") else c_ty
            if struct_key in structs and c_ty in (struct_key, f"{struct_key} *"):
                raw_struct = structs[struct_key]
                if isinstance(raw_struct, type) and issubclass(raw_struct, ctypes.Structure):
                    struct_cls = raw_struct
                else:
                    struct_cls = _struct_type(raw_struct)
                n_shapes, n_strides, shape_max, stride_max = _introspect_tensor_struct(struct_cls)
                specs.append((_KIND_TENSOR, struct_cls, n_shapes, n_strides, shape_max, stride_max))
                continue
            ct = _AOT_C_SCALAR_MAP.get(c_ty)
            if ct is None or c_ty in _AOT_STREAM_TYPES:
                raise RuntimeError(f"Unsupported Layer-2 CuTe AOT C parameter type in {self.name}: {raw!r}")
            specs.append((_KIND_SCALAR, ct, 0, 0, 0, 0))

        self._specs = tuple(specs)
        self._n_user_args = len(self._specs)
        self._n_total_args = self._n_user_args + 2  # [&arg0, ..., &stream, &ret]
        self._tls = threading.local()
        self._capture = _capture
        self._native = _native
        self._hosted_launch = _hosted_launch
        self._cuda_stream_cls = cuda.Stream

    def _get_tls_slot(self):
        slot = getattr(self._tls, "slot", None)
        if slot is not None:
            return slot
        holders = tuple(
            cls() if kind == _KIND_TENSOR else cls(0)
            for kind, cls, _, _, _, _ in self._specs
        )
        c_stream = ctypes.c_void_p(0)
        c_ret = ctypes.c_int32(0)
        n_total = self._n_total_args
        arr = (ctypes.c_void_p * n_total)()
        for i, h in enumerate(holders):
            arr[i] = ctypes.addressof(h)
        arr[n_total - 2] = ctypes.addressof(c_stream)
        arr[n_total - 1] = ctypes.addressof(c_ret)
        addr = ctypes.addressof(arr)
        slot = (holders, c_stream, c_ret, arr, addr)
        self._tls.slot = slot
        return slot

    def _pack_tensor_slot(
        self,
        slot: Any,
        val: Any,
        n_shapes: int,
        n_strides: int,
        shape_max: int,
        stride_max: int,
        idx: int,
    ) -> None:
        if isinstance(val, tuple):
            # Zero-alloc tuple forms: splitk (ptr, rows, cols), (ptr, n), (ptr,), or (ptr, shapes[, strides])
            if (
                n_shapes == 2
                and n_strides in (0, 1)
                and len(val) == 3
                and not isinstance(val[1], (tuple, list))
            ):
                ptr, rows, cols = val
                pi = _check_nonneg_int(ptr, f"arg {idx} ptr", self.name, max_val=_AOT_VOIDP_MAX)
                ri = _check_nonneg_int(rows, f"arg {idx} rows", self.name, max_val=shape_max)
                col_max = min(shape_max, stride_max) if n_strides == 1 else shape_max
                ci = _check_nonneg_int(cols, f"arg {idx} cols", self.name, max_val=col_max)
                slot.data = pi
                slot.dynamic_shapes[0] = ri
                slot.dynamic_shapes[1] = ci
                if n_strides == 1:
                    slot.dynamic_strides[0] = ci
                return
            if (
                n_shapes == 1
                and n_strides == 0
                and len(val) == 2
                and not isinstance(val[1], (tuple, list))
            ):
                ptr, length = val
                slot.data = _check_nonneg_int(ptr, f"arg {idx} ptr", self.name, max_val=_AOT_VOIDP_MAX)
                slot.dynamic_shapes[0] = _check_nonneg_int(
                    length, f"arg {idx} length", self.name, max_val=shape_max
                )
                return
            if n_shapes == 0 and n_strides == 0 and len(val) == 1:
                slot.data = _check_nonneg_int(val[0], f"arg {idx} ptr", self.name, max_val=_AOT_VOIDP_MAX)
                return
            if len(val) in (2, 3) and isinstance(val[1], (tuple, list)):
                ptr = _check_nonneg_int(val[0], f"arg {idx} ptr", self.name, max_val=_AOT_VOIDP_MAX)
                shapes_seq = val[1]
                if len(val) == 3:
                    strides_seq = val[2]
                    if not isinstance(strides_seq, (tuple, list)):
                        raise TypeError(
                            f"{self.name}: arg {idx} tuple strides must be a tuple or list, "
                            f"got {type(strides_seq).__name__}"
                        )
                else:
                    strides_seq = ()
                if len(shapes_seq) != n_shapes:
                    raise ValueError(
                        f"{self.name}: arg {idx} tuple shape length {len(shapes_seq)} != {n_shapes}"
                    )
                if len(strides_seq) != n_strides:
                    raise ValueError(
                        f"{self.name}: arg {idx} tuple stride length {len(strides_seq)} != {n_strides}"
                    )
                slot.data = ptr
                for i in range(n_shapes):
                    slot.dynamic_shapes[i] = _check_nonneg_int(
                        shapes_seq[i], f"arg {idx} shape[{i}]", self.name, max_val=shape_max
                    )
                for i in range(n_strides):
                    slot.dynamic_strides[i] = _check_nonneg_int(
                        strides_seq[i], f"arg {idx} stride[{i}]", self.name, max_val=stride_max
                    )
                return
            raise ValueError(
                f"{self.name}: arg {idx} invalid pointer tuple of length {len(val)} "
                f"for tensor struct ({n_shapes}, {n_strides})"
            )

        if not hasattr(val, "data_ptr"):
            raise TypeError(
                f"{self.name}: arg {idx} expects a CUDA tensor or pointer tuple for tensor struct "
                f"({n_shapes}, {n_strides}), got {type(val).__name__}"
            )
        if getattr(val, "is_cuda", True) is False:
            raise ValueError(f"{self.name}: arg {idx} must be a CUDA tensor, got CPU tensor")

        slot.data = _check_nonneg_int(val.data_ptr(), f"arg {idx} data_ptr", self.name, max_val=_AOT_VOIDP_MAX)
        if n_shapes == 0:
            if hasattr(val, "shape"):
                shape0 = tuple(int(d) for d in val.shape)
                if len(shape0) >= 1 and (
                    callable(getattr(val, "is_contiguous", None))
                    or callable(getattr(val, "stride", None))
                ):
                    _check_tensor_contiguous(val, shape0, self.name, idx)
            return

        shape = tuple(_check_nonneg_int(d, f"arg {idx} shape", self.name, max_val=shape_max) for d in val.shape)
        if n_shapes == 1 and n_strides == 0:
            if len(shape) < 1:
                raise ValueError(f"{self.name}: arg {idx} expects >= 1-D tensor for (1, 0) struct, got shape {shape}")
            _check_tensor_contiguous(val, shape, self.name, idx)
            flat_n = _tensor_numel(val, shape) if len(shape) > 1 else shape[0]
            slot.dynamic_shapes[0] = _check_nonneg_int(flat_n, f"arg {idx} numel", self.name, max_val=shape_max)
            return

        if len(shape) != n_shapes:
            raise ValueError(
                f"{self.name}: arg {idx} expects {n_shapes}-D tensor for ({n_shapes}, {n_strides}) struct, "
                f"got shape {shape}"
            )

        if n_strides == 0:
            _check_tensor_contiguous(val, shape, self.name, idx)
            for i in range(n_shapes):
                slot.dynamic_shapes[i] = shape[i]
            return

        stride_fn = getattr(val, "stride", None)
        if not callable(stride_fn):
            raise TypeError(f"{self.name}: arg {idx} tensor must expose stride() for ({n_shapes}, {n_strides}) struct")
        raw_strides = tuple(stride_fn())
        if len(raw_strides) != n_shapes:
            raise ValueError(
                f"{self.name}: arg {idx} expected {n_shapes} strides, got {raw_strides} for shape {shape}"
            )
        strides = tuple(
            _check_nonneg_int(s, f"arg {idx} stride[{j}]", self.name, max_val=stride_max if j < n_strides else _AOT_VOIDP_MAX)
            for j, s in enumerate(raw_strides)
        )
        if n_strides == n_shapes - 1:
            if shape[-1] > 1 and strides[-1] != 1:
                raise ValueError(
                    f"{self.name}: arg {idx} must be row-major contiguous along last dim "
                    f"(shape[-1] <= 1 or stride[-1] == 1), got shape={shape}, stride={strides}"
                )
        for i in range(n_shapes):
            slot.dynamic_shapes[i] = shape[i]
        for i in range(n_strides):
            slot.dynamic_strides[i] = strides[i]

    def _launch_impl(
        self,
        stream_handle: int,
        args: tuple[Any, ...],
        keep_tensors: tuple[Any, ...],
        ref: Any,
    ) -> None:
        if len(args) != self._n_user_args:
            raise TypeError(
                f"{self.name}: expected {self._n_user_args} arguments before stream, got {len(args)}"
            )
        if stream_handle < 0 or stream_handle > _AOT_VOIDP_MAX:
            raise ValueError(f"{self.name}: stream_handle={stream_handle} out of range [0, {_AOT_VOIDP_MAX}]")
        holders, c_stream, c_ret, _arr, addr = self._get_tls_slot()
        for i, ((kind, ct, n_shapes, n_strides, shape_max, stride_max), slot, val) in enumerate(
            zip(self._specs, holders, args, strict=True)
        ):
            if kind == _KIND_SCALAR:
                if hasattr(val, "data_ptr"):
                    if ct not in _AOT_PTR_CTYPES:
                        raise TypeError(
                            f"{self.name}: arg {i} cannot bind tensor {type(val).__name__} to scalar {ct.__name__}"
                        )
                    if getattr(val, "is_cuda", True) is False:
                        raise ValueError(f"{self.name}: arg {i} must be a CUDA tensor, got CPU tensor")
                    slot.value = _check_nonneg_int(
                        val.data_ptr(), f"arg {i} data_ptr", self.name, max_val=_AOT_INT_BOUNDS[ct][1]
                    )
                elif val is None and ct is ctypes.c_void_p:
                    slot.value = 0
                elif ct is ctypes.c_bool:
                    if not isinstance(val, bool) and not (isinstance(val, int) and val in (0, 1)):
                        raise TypeError(f"{self.name}: arg {i} expects bool for c_bool, got {type(val).__name__}")
                    slot.value = bool(val)
                else:
                    if isinstance(val, bool):
                        raise TypeError(f"{self.name}: arg {i} expects {ct.__name__}, got bool")
                    bounds = _AOT_INT_BOUNDS.get(ct)
                    if bounds is not None:
                        lo, hi = bounds
                        try:
                            iv = operator.index(val)
                        except TypeError as exc:
                            raise TypeError(
                                f"{self.name}: arg {i} expects integer for {ct.__name__}, got {type(val).__name__}"
                            ) from exc
                        if iv < lo or iv > hi:
                            raise ValueError(
                                f"{self.name}: arg {i}={iv} out of range [{lo}, {hi}] for {ct.__name__}"
                            )
                        slot.value = iv
                    elif ct in _AOT_FLOAT_CTYPES:
                        if isinstance(val, (str, bytes)):
                            raise TypeError(
                                f"{self.name}: arg {i} expects real number for {ct.__name__}, got {type(val).__name__}"
                            )
                        try:
                            slot.value = float(val)
                        except (TypeError, ValueError) as exc:
                            raise TypeError(
                                f"{self.name}: arg {i} expects real number for {ct.__name__}, got {type(val).__name__}"
                            ) from exc
                    else:
                        slot.value = val
            else:
                self._pack_tensor_slot(slot, val, n_shapes, n_strides, shape_max, stride_max, i)

        if self._capture.depth > 0:
            keep = self._capture.keep
            keep(self._cobj)
            for val in args:
                if hasattr(val, "data_ptr"):
                    keep(val)
            if keep_tensors:
                for t in keep_tensors:
                    if t is not None:
                        keep(t)
            elif ref is not None:
                keep(ref)

        c_stream.value = stream_handle
        c_ret.value = 0
        self._entry(addr, self._n_total_args)
        rc = int(c_ret.value)
        if rc:
            raise RuntimeError(f"{self.name}: CuTe AOT launch failed with cudaError {rc}")
        if self._capture.depth > 0:
            self._capture.record_kernel_launch(
                self.name,
                pdl_safe=self._pdl_safe,
                reason=self._pdl_reason,
                stream_handle=stream_handle,
            )

        if sys.modules.get("torch") is not None:
            hl = self._hosted_launch
            is_torch = hl._is_torch_tensor
            torch_tensors: list[Any] | None = None
            seen_ids: set[int] | None = None
            for cand in args:
                if is_torch(cand) and getattr(cand, "is_cuda", True) is not False:
                    cid = id(cand)
                    if torch_tensors is None:
                        torch_tensors = [cand]
                        seen_ids = {cid}
                    elif cid not in seen_ids:  # type: ignore[operator]
                        seen_ids.add(cid)  # type: ignore[union-attr]
                        torch_tensors.append(cand)
            for cand in keep_tensors:
                if is_torch(cand) and getattr(cand, "is_cuda", True) is not False:
                    cid = id(cand)
                    if torch_tensors is None:
                        torch_tensors = [cand]
                        seen_ids = {cid}
                    elif cid not in seen_ids:  # type: ignore[operator]
                        seen_ids.add(cid)  # type: ignore[union-attr]
                        torch_tensors.append(cand)
            if ref is not None and is_torch(ref) and getattr(ref, "is_cuda", True) is not False:
                cid = id(ref)
                if torch_tensors is None:
                    torch_tensors = [ref]
                elif cid not in seen_ids:  # type: ignore[operator]
                    torch_tensors.append(ref)
            if torch_tensors is not None:
                hl._record_torch_tensors_stream(
                    tuple(torch_tensors),
                    stream_handle,
                    getattr(torch_tensors[0], "device", None),
                )

    def _resolve_ambient_stream_handle(
        self,
        args: tuple[Any, ...],
        keep_tensors: tuple[Any, ...],
        ref: Any,
    ) -> int:
        sleek_h = int(self._native.current_stream_handle())
        if sleek_h != 0 or self._capture.depth > 0 or sys.modules.get("torch") is None:
            return sleek_h
        hl = self._hosted_launch
        is_torch = hl._is_torch_tensor
        stream_ref: Any = None
        if ref is not None and is_torch(ref) and getattr(ref, "is_cuda", True) is not False:
            stream_ref = ref
        else:
            for cand in args:
                if is_torch(cand) and getattr(cand, "is_cuda", True) is not False:
                    stream_ref = cand
                    break
            if stream_ref is None:
                for cand in keep_tensors:
                    if is_torch(cand) and getattr(cand, "is_cuda", True) is not False:
                        stream_ref = cand
                        break
        if stream_ref is None:
            return 0
        torch_h = hl._torch_current_stream_handle(getattr(stream_ref, "device", None))
        return 0 if torch_h is None else int(torch_h)

    def _resolve_stream_arg(
        self,
        stream: Any,
        args: tuple[Any, ...],
        keep_tensors: tuple[Any, ...],
        ref: Any,
    ) -> int:
        if stream is None:
            return self._resolve_ambient_stream_handle(args, keep_tensors, ref)
        if isinstance(stream, bool):
            raise TypeError(f"{self.name}: stream cannot be bool, got {stream!r}")
        if isinstance(stream, int):
            return stream
        if isinstance(stream, self._cuda_stream_cls):
            return int(stream.cuda_stream)
        if isinstance(getattr(stream, "cuda_stream", None), bool) or isinstance(getattr(stream, "handle", None), bool):
            raise TypeError(f"{self.name}: stream handle attribute cannot be bool, got {stream!r}")
        h = self._hosted_launch._stream_handle_or_none(stream)
        if h is None:
            return self._resolve_ambient_stream_handle(args, keep_tensors, ref)
        if isinstance(h, bool):
            raise TypeError(f"{self.name}: stream handle cannot be bool, got {h!r}")
        return int(h)

    def launch(
        self,
        stream_handle: int | Any | None,
        *args: Any,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        """Invoke the compiled AOT wrapper on ``stream_handle`` with zero heap allocations."""
        st_h = self._resolve_stream_arg(stream_handle, args, keep_tensors, None)
        self._launch_impl(st_h, args, keep_tensors, None)

    def call(
        self,
        *args: Any,
        stream: Any = None,
        ref: Any = None,
        keep_tensors: tuple[Any, ...] = (),
    ) -> None:
        """Resolve ``stream``/``ref`` and invoke the compiled AOT wrapper with zero heap allocations."""
        st_h = self._resolve_stream_arg(stream, args, keep_tensors, ref)
        self._launch_impl(st_h, args, keep_tensors, ref)


_LAUNCHER_CACHE_LOCK = threading.Lock()
_LAUNCHER_CACHE: dict[Any, CuteAotLauncher] = {}


def get_cached_aot_launcher(
    cache_key: Any,
    mod_name: str,
    qualname: str,
    factory_kwargs: dict[str, Any] | None = None,
    *,
    target: str,
    export_name: str,
    max_regs: int | Mapping[str, int | None] | None = None,
    min_blocks_per_mp: int | None = None,
    spill_free_fallback: bool | Sequence[int | None] = False,
    nofma: bool = False,
    allow_spill: bool = False,
    mod_file: str | Path | None = None,
    dep_files: Sequence[str | Path] | None = None,
    frontend_next: bool = True,
    pdl: bool = False,
    cache_dir: str | Path | None = None,
    cache: dict[Any, Any] | None = None,
    lock: Any | None = None,
    compile_fn: Any | None = None,
    load_fn: Any | None = None,
) -> CuteAotLauncher:
    """Return a cached :class:`CuteAotLauncher`, compiling & loading via Layer-2 CuTe AOT on miss.

    Accepts optional caller-owned ``cache``, ``lock``, ``compile_fn``, and ``load_fn`` hooks.
    Supports target-keyed ``max_regs`` mappings via :func:`resolve_target_max_regs`, optional
    ``min_blocks_per_mp`` launch bounds, and optional ``spill_free_fallback``.
    Raises :class:`CaptureError` on an uncached miss during CUDA Graph capture (double-checked
    under ``lock``).
    """
    from . import _capture
    from ._errors import CaptureError

    eff_max_regs = resolve_target_max_regs(max_regs, target)
    eff_min_blocks = _validate_min_blocks_per_mp(
        min_blocks_per_mp, context="get_cached_aot_launcher(min_blocks_per_mp)"
    )
    fb_cands, fb_req_zero, norm_fb = _resolve_spill_free_candidates(eff_max_regs, spill_free_fallback)

    dep_files_seq: tuple[str | Path, ...] | None = None
    norm_dep_files: tuple[str, ...] | None = None
    if dep_files is not None:
        if isinstance(dep_files, (str, bytes, os.PathLike)):
            raise TypeError(
                f"get_cached_aot_launcher: dep_files must be a sequence of file paths, got {type(dep_files).__name__}"
            )
        dep_files_seq = tuple(dep_files)
        norm_dep_files = tuple(str(Path(item).expanduser().resolve()) for item in dep_files_seq)

    eff_lock = _LAUNCHER_CACHE_LOCK if lock is None else lock
    eff_compile = compile_cute_factory_aot if compile_fn is None else compile_fn
    eff_load = load_aot_cobject if load_fn is None else load_fn

    if cache is not None:
        eff_cache = cache
        eff_key: Any = cache_key
    else:
        eff_cache = _LAUNCHER_CACHE
        resolved_mod_file = str(Path(mod_file).expanduser().resolve()) if mod_file is not None else None
        resolved_cache_dir = str(Path(cache_dir).expanduser().resolve()) if cache_dir is not None else None
        eff_key = (
            cache_key,
            str(mod_name),
            str(qualname),
            str(target),
            str(export_name),
            _canonical_json(dict(factory_kwargs or {})),
            bool(pdl),
            eff_max_regs,
            eff_min_blocks,
            fb_cands if fb_req_zero else False,
            bool(nofma),
            bool(allow_spill),
            bool(frontend_next),
            resolved_mod_file,
            resolved_cache_dir,
            norm_dep_files,
        )

    runner = eff_cache.get(eff_key)
    if runner is not None:
        return runner
    if _capture.depth > 0:
        raise CaptureError(
            f"cannot compile/load kernel {export_name!r} ({target}): "
            "not cached during CUDA Graph capture; warm up outside sleek.cuda.graph(...) first"
        )
    with eff_lock:
        runner = eff_cache.get(eff_key)
        if runner is not None:
            return runner
        if _capture.depth > 0:
            raise CaptureError(
                f"cannot compile/load kernel {export_name!r} ({target}): "
                "not cached during CUDA Graph capture; warm up outside sleek.cuda.graph(...) first"
            )
        compile_kw: dict[str, Any] = {
            "factory_kwargs": factory_kwargs,
            "target": target,
            "name": export_name,
            "allow_spill": allow_spill,
            "mod_file": mod_file,
        }
        if eff_max_regs is not None:
            compile_kw["max_regs"] = eff_max_regs
        if eff_min_blocks is not None:
            compile_kw["min_blocks_per_mp"] = eff_min_blocks
        if fb_req_zero:
            compile_kw["spill_free_fallback"] = norm_fb
        if nofma:
            compile_kw["nofma"] = True
        if dep_files_seq is not None:
            compile_kw["dep_files"] = dep_files_seq
        if not frontend_next:
            compile_kw["frontend_next"] = False
        if cache_dir is not None:
            compile_kw["cache_dir"] = cache_dir
        art = eff_compile(mod_name, qualname, **compile_kw)
        cobj = eff_load(art)
        runner = CuteAotLauncher(art, cobj, pdl=pdl)
        eff_cache[eff_key] = runner
        return runner


def precompile_cute_factories(
    specs: Iterable[dict[str, Any] | tuple[Any, ...]],
    *,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Parallel CPU warmup of ``compile_cute_factory_aot`` specs (longest-first, bounded by ``_cpu_budget``).

    When ``SLEEK_USE_DAEMON=1`` and offline mode is inactive, dispatches dict specs through
    the machine-wide ``sleekd`` Unix-socket compile daemon.
    """
    from ._cas import load_build_times, record_build_time

    spec_list = list(specs)
    if not spec_list:
        return []

    def _duration_key(item: dict[str, Any] | tuple[Any, ...]) -> str:
        if isinstance(item, dict):
            return f"{item.get('mod_name', '')}:{item.get('qualname', '')}@{item.get('target', '')}"
        if isinstance(item, tuple) and len(item) >= 2:
            tgt = item[3].get("target", "") if len(item) == 4 and isinstance(item[3], dict) else ""
            return f"{item[0]}:{item[1]}@{tgt}"
        return ""

    # Opt-in routing through sleekd when explicitly enabled and NOT offline.
    use_daemon = os.environ.get("SLEEK_USE_DAEMON", "").strip().lower() in ("1", "true", "yes")
    offline, _ = _is_offline_mode()
    if use_daemon and (not offline) and all(isinstance(s, dict) for s in spec_list):
        from ._compile_daemon import is_running, submit_batch

        if is_running():
            daemon_specs = []
            for s in spec_list:
                assert isinstance(s, dict)
                daemon_specs.append({k: (str(v) if isinstance(v, Path) else v) for k, v in s.items()})
            resp = submit_batch(daemon_specs)
            if not resp.get("ok"):
                errs = [r.get("error") for r in (resp.get("results") or []) if not r.get("ok")]
                raise RuntimeError(f"sleekd batch compile failed: {errs[:3]}")
            return [_run_one_factory_spec(s) for s in spec_list]

    build_times = load_build_times()
    # Longest-first ordering (unknown specs prioritized first to avoid tail stragglers).
    order = sorted(
        range(len(spec_list)),
        key=lambda i: (-build_times.get(_duration_key(spec_list[i]), 1e9), i),
    )

    def _run_one(item: dict[str, Any] | tuple[Any, ...]) -> AotArtifact:
        art = _run_one_factory_spec(item)
        if not art.cached and art.compile_s > 0.0:
            record_build_time(_duration_key(item), float(art.compile_s))
        return art

    eff_workers = min(_cpu_budget.max_workers(max_workers), len(spec_list))
    if eff_workers <= 1 or len(spec_list) <= 1:
        results: dict[int, AotArtifact] = {i: _run_one(spec_list[i]) for i in order}
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            mapped = list(pool.map(lambda i: _run_one(spec_list[i]), order))
        results = dict(zip(order, mapped, strict=True))
    return [results[i] for i in range(len(spec_list))]


def _run_one_factory_spec(item: dict[str, Any] | tuple[Any, ...]) -> AotArtifact:
    if isinstance(item, dict):
        kw = dict(item)
        mod_name = kw.pop("mod_name")
        qualname = kw.pop("qualname")
        return compile_cute_factory_aot(mod_name, qualname, **kw)
    if isinstance(item, tuple):
        if len(item) == 2:
            return compile_cute_factory_aot(item[0], item[1])
        if len(item) == 3:
            return compile_cute_factory_aot(item[0], item[1], factory_kwargs=item[2])
        if len(item) == 4 and isinstance(item[3], dict):
            return compile_cute_factory_aot(item[0], item[1], factory_kwargs=item[2], **item[3])
    raise TypeError(f"Unsupported precompile_cute_factories spec: {item!r}")


def dsl_ptx_for(
    artifact_or_program: Any,
    target: str | None = None,
    *,
    cache_dir: str | Path | None = None,
    pins: dict[str, Any] | None = None,
    catalog: str | Path | None = None,
) -> str:
    """Return compiled PTX text for an ``AotArtifact``, ``.ptx`` path, ``Program``, or catalog name.

    On cache hit this reads the persisted ``.ptx`` file directly from disk in ``<1 ms`` without
    importing ``cutlass`` or spawning any worker.
    """
    if isinstance(artifact_or_program, AotArtifact):
        if artifact_or_program.ptx_path is not None and artifact_or_program.ptx_path.is_file():
            return artifact_or_program.ptx_path.read_text(encoding="utf-8", errors="replace")
        sib = artifact_or_program.so_path.parent / f"{artifact_or_program.name}.ptx"
        if sib.is_file():
            return sib.read_text(encoding="utf-8", errors="replace")
        raise FileNotFoundError(
            f"dsl_ptx_for: cached .ptx missing for AotArtifact({artifact_or_program.name!r}, "
            f"target={artifact_or_program.target!r}) in {artifact_or_program.so_path.parent}"
        )

    if isinstance(artifact_or_program, Path) and artifact_or_program.suffix == ".ptx" and artifact_or_program.is_file():
        return artifact_or_program.read_text(encoding="utf-8", errors="replace")

    from .ptx import resolve_target

    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")
    art = compile_program_aot(
        artifact_or_program,
        target=eff_target,
        pins=pins,
        cache_dir=cache_dir,
        catalog=catalog,
    )
    if art.ptx_path is not None and art.ptx_path.is_file():
        return art.ptx_path.read_text(encoding="utf-8", errors="replace")
    sib = art.so_path.parent / f"{art.name}.ptx"
    if sib.is_file():
        return sib.read_text(encoding="utf-8", errors="replace")
    offline, offline_flag = _is_offline_mode()
    if offline:
        raise FileNotFoundError(
            f"{offline_flag}: cached .ptx missing for {art.name!r} ({art.target}) in {art.so_path.parent}"
        )
    art = compile_program_aot(
        artifact_or_program,
        target=eff_target,
        pins=pins,
        cache_dir=cache_dir,
        fresh=True,
        catalog=catalog,
    )
    if art.ptx_path is not None and art.ptx_path.is_file():
        return art.ptx_path.read_text(encoding="utf-8", errors="replace")
    raise FileNotFoundError(f"dsl_ptx_for: compile produced no .ptx for {art.name!r} ({art.target})")


# ---------------------------------------------------------------------------
# Cache Inspection & Pruning
# ---------------------------------------------------------------------------


def list_aot_cache(cache_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """List cached content-addressed AOT ``.so`` entries under ``cache_dir``."""
    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for meta_file in sorted(root.glob("*/*/aot_meta.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        edir = meta_file.parent
        size_bytes = sum(p.stat().st_size for p in edir.rglob("*") if p.is_file())
        mtime = meta_file.stat().st_mtime
        entries.append(
            {
                "name": meta.get("name", edir.name),
                "target": meta.get("target", edir.parent.name),
                "cache_key": meta.get("cache_key", ""),
                "max_glibc": meta.get("max_glibc", ""),
                "ptx_norm": meta.get("ptx_norm", ""),
                "size_bytes": size_bytes,
                "mtime": mtime,
                "dir": str(edir),
            }
        )
    entries.sort(key=lambda e: (e["target"], e["name"], e["cache_key"]))
    return entries


def prune_aot_cache(
    cache_dir: str | Path | None = None,
    *,
    keep_days: float | None = None,
    all_entries: bool = False,
) -> dict[str, Any]:
    """Remove cached AOT entries older than ``keep_days`` (or all entries if ``all_entries=True``)."""
    root = Path(cache_dir) if cache_dir is not None else default_aot_cache_dir()
    entries = list_aot_cache(root)
    now = time.time()
    cutoff = None if all_entries else (now - float(keep_days) * 86400.0 if keep_days is not None else None)
    removed = 0
    freed_bytes = 0
    for ent in entries:
        should_rm = all_entries or (cutoff is not None and ent["mtime"] < cutoff)
        if should_rm:
            shutil.rmtree(ent["dir"], ignore_errors=True)
            removed += 1
            freed_bytes += int(ent["size_bytes"])
    return {
        "cache_dir": str(root),
        "removed": removed,
        "remaining": len(entries) - removed,
        "freed_bytes": freed_bytes,
    }
