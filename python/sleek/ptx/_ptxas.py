# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Thread-safe ``ptxas -v`` compiler, cubin cache, and namespaced ``NativeKernel`` cache."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .. import _cpu_budget
from ..target import _SM_RE
from ._native_kernel import NativeKernel

_CUBIN_MEM_CACHE: dict[tuple[Any, ...], tuple[bytes, dict[str, int]]] = {}
_CUBIN_LOCK = threading.RLock()
_CUBIN_KEY_LOCKS: dict[str, threading.Lock] = {}

_NATIVE_KERNEL_CACHE: dict[tuple[str, int, tuple[Any, ...]], NativeKernel] = {}
_NATIVE_KERNEL_LOCK = threading.RLock()

_PTXAS_GUARD_TRUTHY = frozenset({"1", "true", "yes", "on"})


def _is_ptxas_guarded() -> bool:
    return os.environ.get("SLEEK_PTXAS_GUARD", "").strip().lower() in _PTXAS_GUARD_TRUTHY


def _strict_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_cas_integrity_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in ("corrupt", "sha-256", "spilled", "hash mismatch", "missing referenced blob", "blob sha")
    )


def _active_device_ordinal() -> int:
    try:
        from .. import cuda

        return int(cuda.current_device())
    except (ImportError, OSError, RuntimeError, AttributeError):
        return 0


def find_ptxas() -> str:
    """Locate the ``ptxas`` executable (fails loud immediately when ``SLEEK_PTXAS_GUARD=1``)."""
    if _is_ptxas_guarded():
        raise RuntimeError("SLEEK_PTXAS_GUARD=1: ptxas invocation is forbidden in offline/air-gapped mode")
    found = shutil.which("ptxas")
    if found:
        return found
    cands: list[str] = []
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        base = os.environ.get(env_var, "").strip()
        if base:
            cands.append(os.path.join(base, "bin", "ptxas"))
    cands.extend(("/usr/local/cuda/bin/ptxas", "/usr/bin/ptxas"))
    for cand in cands:
        if os.path.exists(cand):
            return cand
    raise RuntimeError("ptxas not found on PATH; CUDA toolkit required to compile PTX kernels")


_PTXAS_VER_LOCK = threading.Lock()
_PTXAS_VER_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}


def clear_ptxas_version_cache() -> None:
    """Clear the process-local ``parse_ptxas_version`` cache (for tests or toolchain changes)."""
    with _PTXAS_VER_LOCK:
        _PTXAS_VER_CACHE.clear()


def _pkg_attr(name: str, default: Any) -> Any:
    pkg = sys.modules.get("sleek.ptx")
    return getattr(pkg, name, default) if pkg is not None else default


def _resolve_find_ptxas():
    pkg = sys.modules.get("sleek.ptx")
    fn = getattr(pkg, "find_ptxas", None) if pkg is not None else None
    return fn if callable(fn) else find_ptxas


def parse_ptxas_version(ptxas_bin: str | os.PathLike | None = None) -> dict[str, Any]:
    """Query and parse ``ptxas --version`` into a structured version dictionary.

    Results are memoized per process keyed by ``(realpath, st_mtime_ns, st_size)`` so repeated
    AOT cache-hit checks avoid spawning ``ptxas --version`` while invalidating immediately if
    ``PATH`` or the binary on disk changes.

    Keys:
      - ``found`` (``bool``): whether the binary was found and returned cleanly.
      - ``path`` (``str | None``): resolved binary path.
      - ``release`` (``str``): CUDA release string, e.g. ``"13.5"`` (``""`` if unknown).
      - ``build`` (``str``): build identifier after ``V``, e.g. ``"13.5.123"`` (``""`` if unknown).
      - ``tuple`` (``tuple[int, ...] | None``): parsed numeric release tuple, e.g. ``(13, 5)``.
      - ``display`` (``str``): CLI display string, e.g. ``"13.5 (V13.5.123)"``, ``"not found"``, or ``"unknown"``.
      - ``short`` (``str``): compact signature string, e.g. ``"13.5/13.5.123"`` or ``"unknown"``.
      - ``raw`` (``str``): raw stripped output of ``--version``.
    """
    path: str | None
    if ptxas_bin is None:
        try:
            path = _resolve_find_ptxas()()
        except RuntimeError:
            path = None
    else:
        cand = str(ptxas_bin)
        path = cand if os.path.exists(cand) else shutil.which(cand)

    if not path:
        return {
            "found": False,
            "path": None,
            "release": "",
            "build": "",
            "tuple": None,
            "display": "not found",
            "short": "unknown",
            "raw": "",
        }
    cache_key: tuple[str, int, int] | None = None
    try:
        st = os.stat(path)
        cache_key = (os.path.realpath(path), int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        cache_key = None
    if cache_key is not None:
        with _PTXAS_VER_LOCK:
            cached = _PTXAS_VER_CACHE.get(cache_key)
        if cached is not None:
            out = dict(cached)
            out["path"] = path
            return out
    try:
        raw = subprocess.check_output([path, "--version"], text=True, stderr=subprocess.STDOUT, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return {
            "found": False,
            "path": path,
            "release": "",
            "build": "",
            "tuple": None,
            "display": "unknown",
            "short": "unknown",
            "raw": "",
        }
    m = re.search(r"release\s+([\d.]+),\s*V([\d.]+)", raw)
    if m:
        rel, bld = m.group(1), m.group(2)
        ver_tuple: tuple[int, ...] | None = tuple(int(p) for p in rel.split(".") if p.isdigit()) or None
        parsed: dict[str, Any] = {
            "found": True,
            "path": path,
            "release": rel,
            "build": bld,
            "tuple": ver_tuple,
            "display": f"{rel} (V{bld})",
            "short": f"{rel}/{bld}",
            "raw": raw,
        }
    else:
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        tail = lines[-1] if lines else "unknown"
        parsed = {
            "found": True,
            "path": path,
            "release": "",
            "build": "",
            "tuple": None,
            "display": tail,
            "short": tail,
            "raw": raw,
        }
    if cache_key is not None:
        with _PTXAS_VER_LOCK:
            _PTXAS_VER_CACHE[cache_key] = dict(parsed)
    return parsed


def parse_ptxas_verbose(stderr: str) -> dict[str, int]:
    """Parse ``ptxas -v`` output into exact register, stack/spill, smem, and cmem byte counts."""
    regs = 0
    stack_bytes = 0
    spill_stores = 0
    spill_loads = 0
    smem_bytes = 0
    cmem_bytes = 0
    m_reg = re.search(r"Used\s+(\d+)\s+registers", stderr)
    if m_reg:
        regs = int(m_reg.group(1))
    m_stk = re.search(
        r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
        stderr,
    )
    if m_stk:
        stack_bytes = int(m_stk.group(1))
        spill_stores = int(m_stk.group(2))
        spill_loads = int(m_stk.group(3))
    m_smem = re.search(r"(\d+)\s+bytes\s+smem", stderr)
    if m_smem:
        smem_bytes = int(m_smem.group(1))
    for m_cmem in re.finditer(r"(\d+)\s+bytes\s+cmem\[\d+\]", stderr):
        cmem_bytes += int(m_cmem.group(1))
    return {
        "regs": regs,
        "stack_bytes": stack_bytes,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "smem_bytes": smem_bytes,
        "cmem_bytes": cmem_bytes,
    }


def resolve_acf_provenance(acf_path: str | os.PathLike | None = None) -> tuple[str | None, str]:
    """Resolve an optional CompileIQ Advanced Controls File (ACF) path and its SHA-256 provenance digest."""
    raw = str(acf_path).strip() if acf_path is not None else os.environ.get("SLEEK_PTXAS_ACF", "").strip()
    if not raw:
        return None, ""
    expanded = os.path.abspath(os.path.expanduser(raw))
    if not os.path.isfile(expanded):
        raise FileNotFoundError(f"CompileIQ ACF file not found: {expanded!r}")
    with open(expanded, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()
    return expanded, digest


def _check_spill_guard(stats: dict[str, int], *, target: str, allow_spill: bool, cached: bool = False) -> None:
    if allow_spill:
        return
    prefix = "Cached Sleek PTX kernel" if cached else "Sleek PTX kernel"
    for field in ("stack_bytes", "spill_stores", "spill_loads"):
        val = stats.get(field)
        if not _strict_non_bool_int(val):
            raise RuntimeError(
                f"{prefix} missing or invalid {field}={val!r} on {target} (expected strict non-bool int)"
            )
    stack = int(stats["stack_bytes"])
    spill_stores = int(stats["spill_stores"])
    spill_loads = int(stats["spill_loads"])
    if stack > 0 or spill_stores > 0 or spill_loads > 0:
        raise RuntimeError(
            f"{prefix} spilled on {target}: stack={stack} B, "
            f"spill_stores={spill_stores} B, spill_loads={spill_loads} B"
        )


_PTX_CACHE_DISABLED_VALUES = frozenset({"", "0", "off", "none", "false", "no"})


def _resolve_ptx_cubin_cache_dir() -> tuple[str, bool]:
    """Return ``(cache_dir, explicit)``; defaults to ``<SLEEK_CACHE_DIR|SLEEK_HOME|~/.cache/sleek>/ptx_cubins``."""
    if "SLEEK_PTX_CUBIN_CACHE" in os.environ:
        raw = os.environ["SLEEK_PTX_CUBIN_CACHE"].strip()
        if raw.lower() in _PTX_CACHE_DISABLED_VALUES:
            return "", True
        return os.path.abspath(os.path.expanduser(raw)), True
    base = (
        os.environ.get("SLEEK_CACHE_DIR", "").strip()
        or os.environ.get("SLEEK_HOME", "").strip()
        or os.path.expanduser("~/.cache/sleek")
    )
    return os.path.join(os.path.abspath(os.path.expanduser(base)), "ptx_cubins"), False


def _get_inproc_key_lock(cache_key: str) -> threading.Lock:
    with _CUBIN_LOCK:
        lk = _CUBIN_KEY_LOCKS.get(cache_key)
        if lk is None:
            lk = threading.Lock()
            _CUBIN_KEY_LOCKS[cache_key] = lk
        return lk


@contextlib.contextmanager
def _ptx_cache_key_lock(cache_dir: str, cache_key: str, *, strict: bool = False):
    """Acquire cross-process ``flock`` (plus intra-process lock) on ``<cache_dir>/<cache_key>.lock``."""
    inproc = _get_inproc_key_lock(cache_key)
    with inproc:
        if not cache_dir or fcntl is None:
            yield
            return
        fh = None
        try:
            os.makedirs(cache_dir, exist_ok=True)
            lock_path = os.path.join(cache_dir, f"{cache_key}.lock")
            fh = open(lock_path, "a+")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        except OSError:
            if fh is not None:
                try:
                    fh.close()
                except OSError:
                    pass
                fh = None
            if strict:
                raise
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


def _try_read_cubin_cache(cache_dir: str, cache_key: str) -> tuple[bytes, dict[str, int]] | None:
    """Attempt unlocked atomic read of ``<cache_key>.json`` + ``<cache_key>.cubin`` (returns ``None`` on miss/race)."""
    c_meta = os.path.join(cache_dir, f"{cache_key}.json")
    c_bin = os.path.join(cache_dir, f"{cache_key}.cubin")
    if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
        return None
    try:
        with open(c_meta, encoding="utf-8") as mf:
            raw_stats = json.load(mf)
        if not isinstance(raw_stats, dict):
            return None
        stats: dict[str, int] = {}
        for k, v in raw_stats.items():
            if not _strict_non_bool_int(v):
                return None
            stats[str(k)] = v
        for req_k in ("stack_bytes", "spill_stores", "spill_loads"):
            if req_k not in stats:
                return None
        with open(c_bin, "rb") as bf:
            cubin = bf.read()
        if not cubin:
            return None
        return cubin, stats
    except (OSError, ValueError, TypeError):
        return None


_HEX24_RE = re.compile(r"^[0-9a-f]{24}\Z")


def _write_cubin_content_ref(
    cache_dir: str,
    content_key: str,
    cache_key: str,
    ptxas_ver: str,
    *,
    strict: bool = False,
) -> None:
    """Atomically record ``<content_key>.ref.json`` pointing to the latest online version-keyed cubin."""
    tmp = ""
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tag = f".tmp.{os.getpid()}.{threading.get_ident()}"
        tmp = os.path.join(cache_dir, f"{content_key}.ref.json{tag}")
        with open(tmp, "w", encoding="utf-8") as rf:
            json.dump({"content_key": content_key, "cache_key": cache_key, "ptxas_ver": ptxas_ver}, rf, sort_keys=True)
        os.replace(tmp, os.path.join(cache_dir, f"{content_key}.ref.json"))
        tmp = ""
    except OSError:
        if tmp:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        if strict:
            raise


def _resolve_content_ref(cache_dir: str, content_key: str) -> tuple[str, str] | None:
    """Return ``(cache_key, ptxas_ver)`` from ``<content_key>.ref.json`` if present and valid."""
    ref_path = os.path.join(cache_dir, f"{content_key}.ref.json")
    if not os.path.isfile(ref_path):
        return None
    try:
        with open(ref_path, encoding="utf-8") as rf:
            doc = json.load(rf)
        if not isinstance(doc, dict) or doc.get("content_key") != content_key:
            return None
        ck = doc.get("cache_key")
        pv = doc.get("ptxas_ver")
        if not (isinstance(ck, str) and _HEX24_RE.match(ck)) or not isinstance(pv, str) or not pv:
            return None
        return ck, pv
    except (OSError, ValueError, TypeError):
        return None


def compile_ptx_to_cubin(
    ptx_src: str,
    target: str,
    *,
    allow_spill: bool = False,
    acf_path: str | os.PathLike | None = None,
    lint: bool = False,
    extra_flags: tuple[str, ...] = (),
    ptxas_ver: str | None = None,
) -> tuple[bytes, dict[str, int]]:
    """Compile PTX to cubin via ``ptxas -v`` with ``0 B`` spill enforcement, caching, and ACF provenance.

    Honors:
      - Thread-safe in-memory cubin cache (when ``SLEEK_PTX_OFFLINE`` is unset).
      - Persistent on-disk cubin cache with per-key ``flock`` + atomic replace (defaults to
        ``<SLEEK_CACHE_DIR|SLEEK_HOME|~/.cache/sleek>/ptx_cubins`` when ``SLEEK_PTX_CUBIN_CACHE``
        is unset; set ``SLEEK_PTX_CUBIN_CACHE=off`` or ``""`` to disable).
      - ``SLEEK_PTX_OFFLINE=1`` to forbid live ``ptxas`` invocation on disk-cache misses.
      - Optional CompileIQ Advanced Controls Files via ``acf_path`` or ``SLEEK_PTXAS_ACF`` (folding
        the ACF SHA-256 into both in-memory and disk cache keys).
      - ``lint=True`` to run ``sleek_ptx.lint_text`` / ``verdict`` before returning.
    """
    if lint:
        import sleek_ptx

        reports = sleek_ptx.lint_text(ptx_src)
        verdict = sleek_ptx.verdict(reports)
        if verdict not in ("pass", "vacuous"):
            why = sleek_ptx.reasons(reports)
            raise RuntimeError(f"Sleek PTX kernel failed fence_lint ({verdict!r}): {why}")

    eff_flags = tuple(str(f) for f in extra_flags)
    eff_acf, acf_sha = resolve_acf_provenance(acf_path)
    cache_dir, explicit_cache = _resolve_ptx_cubin_cache_dir()
    offline = os.environ.get("SLEEK_PTX_OFFLINE") == "1"
    guarded = _is_ptxas_guarded()

    content_parts: list[str] = [str(target)]
    if acf_sha:
        content_parts.append(acf_sha)
    if eff_flags:
        content_parts.append("\x1f".join(eff_flags))
    content_parts.append(ptx_src)
    content_key = hashlib.sha256("\n".join(content_parts).encode("utf-8")).hexdigest()[:24]

    def _mk_version_key(pv_str: str) -> str:
        parts: list[str] = [str(target), f"ptxas={pv_str}"]
        if acf_sha:
            parts.append(acf_sha)
        if eff_flags:
            parts.append("\x1f".join(eff_flags))
        parts.append(ptx_src)
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:24]

    # In offline/guarded mode without an explicit ptxas_ver, resolve via the ptxas-independent
    # content ref index written during online compilation (never call find_ptxas() to get "unknown").
    if ptxas_ver is not None:
        pver = str(ptxas_ver)
        cache_key = _mk_version_key(pver)
    elif offline or guarded:
        ref_hit = _resolve_content_ref(cache_dir, content_key) if cache_dir else None
        if ref_hit is not None:
            cache_key, pver = ref_hit
            expected_key = _mk_version_key(pver)
            if cache_key != expected_key:
                raise RuntimeError(
                    f"tampered PTX cache ref for content_key={content_key}: "
                    f"ref cache_key={cache_key!r} != expected {expected_key!r} for ptxas_ver={pver!r}"
                )
            disk_hit = _try_read_cubin_cache(cache_dir, cache_key)
            if disk_hit is not None:
                cubin_disk, stats_disk = disk_hit
                _check_spill_guard(stats_disk, target=target, allow_spill=allow_spill, cached=True)
                with _CUBIN_LOCK:
                    _CUBIN_MEM_CACHE[(str(target), pver, acf_sha, eff_flags, ptx_src)] = (cubin_disk, dict(stats_disk))
                return cubin_disk, stats_disk
        if offline:
            raise RuntimeError(
                f"SLEEK_PTX_OFFLINE=1: precompiled PTX cubin not found for target={target!r} "
                f"(content_key={content_key}, cache_dir={cache_dir!r})"
            )
        # Guarded live miss -> fail loud in find_ptxas().
        find_ptxas()
        raise AssertionError("unreachable")
    else:
        pv = parse_ptxas_version()
        pver = str(pv.get("short") or pv.get("raw") or "unknown")
        cache_key = _mk_version_key(pver)

    def _cas_l2_lookup() -> tuple[bytes, dict[str, int]] | None:
        from .._cas import CasStore, cas_enabled, extract_ptxas_flags_profile, level2_key, ptx_norm_sha256

        if not cas_enabled():
            return None
        try:
            norm_flags, eff_mr, eff_fmad = extract_ptxas_flags_profile(eff_flags)
            k2 = level2_key(
                ptx_norm_sha=ptx_norm_sha256(ptx_src),
                ptxas_flags=norm_flags,
                max_regs=eff_mr,
                fmad=eff_fmad,
                target=str(target),
                ptxas_ver=pver,
                acf_sha=acf_sha,
            )
            store = CasStore()
            doc = store.get_l2(k2, touch=True, require_blobs=True)
            if doc is None or "cubin" not in (doc.get("blobs") or {}):
                return None
            raw_cubin = store.get_blob(doc["blobs"]["cubin"])
            if raw_cubin is None:
                return None
            ex = doc.get("extra") or {}
            st = {
                "regs": int(doc.get("regs") or 0),
                "stack_bytes": doc["stack_bytes"],
                "spill_stores": ex.get("spill_stores"),
                "spill_loads": ex.get("spill_loads"),
                "smem_bytes": int(ex.get("smem_bytes", 0)),
                "cmem_bytes": int(ex.get("cmem_bytes", 0)),
            }
            return raw_cubin, st
        except (RuntimeError, ValueError) as exc:
            if _is_cas_integrity_error(exc):
                raise
            return None
        except Exception:
            return None

    def _cas_l2_store(cubin_bytes: bytes, st: dict[str, int]) -> None:
        from .._cas import CasStore, cas_enabled, extract_ptxas_flags_profile, level2_key, ptx_norm_sha256

        if not cas_enabled():
            return
        try:
            sb = st.get("stack_bytes")
            if not _strict_non_bool_int(sb):
                return
            norm_flags, eff_mr, eff_fmad = extract_ptxas_flags_profile(eff_flags)
            p_sha = ptx_norm_sha256(ptx_src)
            k2 = level2_key(
                ptx_norm_sha=p_sha,
                ptxas_flags=norm_flags,
                max_regs=eff_mr,
                fmad=eff_fmad,
                target=str(target),
                ptxas_ver=pver,
                acf_sha=acf_sha,
            )
            CasStore().put_l2(
                k2,
                blob_bytes={"cubin": cubin_bytes, "ptx": ptx_src.encode("utf-8")},
                target=str(target),
                ptx_norm_sha=p_sha,
                regs=int(st.get("regs", 0)),
                stack_bytes=sb,
                ptxas_flags=norm_flags,
                max_regs=eff_mr,
                fmad=eff_fmad,
                ptxas_ver=pver,
                acf_sha=acf_sha,
                extra={
                    "spill_stores": int(st.get("spill_stores", 0)),
                    "spill_loads": int(st.get("spill_loads", 0)),
                    "smem_bytes": int(st.get("smem_bytes", 0)),
                    "cmem_bytes": int(st.get("cmem_bytes", 0)),
                },
            )
        except (RuntimeError, ValueError) as exc:
            if _is_cas_integrity_error(exc):
                raise
        except Exception:
            pass

    if offline:
        if cache_dir:
            disk_hit = _try_read_cubin_cache(cache_dir, cache_key)
            if disk_hit is not None:
                cubin_disk, stats_disk = disk_hit
                _check_spill_guard(stats_disk, target=target, allow_spill=allow_spill, cached=True)
                return cubin_disk, stats_disk
        raise RuntimeError(
            f"SLEEK_PTX_OFFLINE=1: precompiled PTX cubin not found for target={target!r} "
            f"(key={cache_key if cache_dir else 'no-cache-dir'}, cache_dir={cache_dir!r})"
        )

    mem_key = (str(target), pver, acf_sha, eff_flags, ptx_src)
    with _CUBIN_LOCK:
        hit = _CUBIN_MEM_CACHE.get(mem_key)
    if hit is not None:
        cubin_cached, stats_cached = hit
        _check_spill_guard(stats_cached, target=target, allow_spill=allow_spill, cached=True)
        if cache_dir:
            c_meta = os.path.join(cache_dir, f"{cache_key}.json")
            c_bin = os.path.join(cache_dir, f"{cache_key}.cubin")
            if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
                with _ptx_cache_key_lock(cache_dir, cache_key, strict=explicit_cache):
                    if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
                        _write_cubin_cache(cache_dir, cache_key, cubin_cached, stats_cached, strict=explicit_cache)
            _write_cubin_content_ref(cache_dir, content_key, cache_key, pver, strict=False)
        return cubin_cached, dict(stats_cached)

    if cache_dir:
        disk_hit = _try_read_cubin_cache(cache_dir, cache_key)
        if disk_hit is not None:
            cubin_disk, stats_disk = disk_hit
            _check_spill_guard(stats_disk, target=target, allow_spill=allow_spill, cached=True)
            _write_cubin_content_ref(cache_dir, content_key, cache_key, pver, strict=False)
            with _CUBIN_LOCK:
                _CUBIN_MEM_CACHE[mem_key] = (cubin_disk, dict(stats_disk))
            return cubin_disk, stats_disk

    # Level-2 CAS early-cutoff check before invoking ptxas.
    if not explicit_cache:
        cas_hit = _cas_l2_lookup()
        if cas_hit is not None:
            cubin_cas, stats_cas = cas_hit
            _check_spill_guard(stats_cas, target=target, allow_spill=allow_spill, cached=True)
            if cache_dir:
                _write_cubin_cache(cache_dir, cache_key, cubin_cas, stats_cas, strict=False)
                _write_cubin_content_ref(cache_dir, content_key, cache_key, pver, strict=False)
            with _CUBIN_LOCK:
                _CUBIN_MEM_CACHE[mem_key] = (cubin_cas, dict(stats_cas))
            return cubin_cas, stats_cas

    with _ptx_cache_key_lock(cache_dir, cache_key, strict=explicit_cache):
        with _CUBIN_LOCK:
            hit = _CUBIN_MEM_CACHE.get(mem_key)
        if hit is not None:
            cubin_cached, stats_cached = hit
            _check_spill_guard(stats_cached, target=target, allow_spill=allow_spill, cached=True)
            if cache_dir:
                c_meta = os.path.join(cache_dir, f"{cache_key}.json")
                c_bin = os.path.join(cache_dir, f"{cache_key}.cubin")
                if not (os.path.isfile(c_meta) and os.path.isfile(c_bin)):
                    _write_cubin_cache(cache_dir, cache_key, cubin_cached, stats_cached, strict=explicit_cache)
                _write_cubin_content_ref(cache_dir, content_key, cache_key, pver, strict=False)
            return cubin_cached, dict(stats_cached)

        if cache_dir:
            disk_hit = _try_read_cubin_cache(cache_dir, cache_key)
            if disk_hit is not None:
                cubin_disk, stats_disk = disk_hit
                _check_spill_guard(stats_disk, target=target, allow_spill=allow_spill, cached=True)
                _write_cubin_content_ref(cache_dir, content_key, cache_key, pver, strict=False)
                with _CUBIN_LOCK:
                    _CUBIN_MEM_CACHE[mem_key] = (cubin_disk, dict(stats_disk))
                return cubin_disk, stats_disk

        ptxas = find_ptxas()
        with tempfile.TemporaryDirectory(prefix="sleek_ptx_") as td:
            ptx_path = os.path.join(td, "k.ptx")
            cubin_path = os.path.join(td, "k.cubin")
            with open(ptx_path, "w", encoding="utf-8") as f:
                f.write(ptx_src)
            cmd = [ptxas, "-v", "-O3", f"-arch={target}"]
            if eff_acf is not None:
                cmd.append(f"--apply-controls={eff_acf}")
            cmd.extend(eff_flags)
            cmd.extend([ptx_path, "-o", cubin_path])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"ptxas failed for target {target!r}:\n{proc.stderr}\n{proc.stdout}")
            out_txt = proc.stderr + "\n" + proc.stdout
            stats = parse_ptxas_verbose(out_txt)
            _check_spill_guard(stats, target=target, allow_spill=allow_spill, cached=False)
            with open(cubin_path, "rb") as f:
                cubin = f.read()

        if cache_dir:
            _write_cubin_cache(cache_dir, cache_key, cubin, stats, strict=explicit_cache)
            _write_cubin_content_ref(cache_dir, content_key, cache_key, pver, strict=explicit_cache)
        if not explicit_cache:
            _cas_l2_store(cubin, stats)
        with _CUBIN_LOCK:
            _CUBIN_MEM_CACHE[mem_key] = (cubin, dict(stats))
        return cubin, dict(stats)


def _write_cubin_cache(
    cache_dir: str,
    cache_key: str,
    cubin: bytes,
    stats: dict[str, int],
    *,
    strict: bool = True,
) -> None:
    tmp_b = ""
    tmp_m = ""
    try:
        os.makedirs(cache_dir, exist_ok=True)
        tag = f".tmp.{os.getpid()}.{threading.get_ident()}"
        tmp_b = os.path.join(cache_dir, f"{cache_key}.cubin{tag}")
        tmp_m = os.path.join(cache_dir, f"{cache_key}.json{tag}")
        with open(tmp_b, "wb") as bf:
            bf.write(cubin)
        with open(tmp_m, "w", encoding="utf-8") as mf:
            json.dump(stats, mf, sort_keys=True)
        # Publish cubin BEFORE metadata json so unlocked readers seeing json always see complete cubin.
        os.replace(tmp_b, os.path.join(cache_dir, f"{cache_key}.cubin"))
        tmp_b = ""
        os.replace(tmp_m, os.path.join(cache_dir, f"{cache_key}.json"))
        tmp_m = ""
    except OSError:
        for p in (tmp_b, tmp_m):
            if p:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        if strict:
            raise


@dataclass(frozen=True)
class CompilePtxSpec:
    """Normalized compilation request accepted by ``compile_ptx_batch``."""

    ptx_src: str
    target: str
    allow_spill: bool = False
    acf_path: str | os.PathLike | None = None
    lint: bool = False
    extra_flags: tuple[str, ...] = ()


def _looks_like_arch(val: Any) -> bool:
    if not isinstance(val, str):
        return False
    s = val.strip().lower()
    return bool(_SM_RE.fullmatch(s) or s.startswith(("sm_", "compute_")))


def _normalize_ptx_spec(item: Any) -> CompilePtxSpec:
    if isinstance(item, CompilePtxSpec):
        return CompilePtxSpec(
            ptx_src=str(item.ptx_src),
            target=str(item.target),
            allow_spill=bool(item.allow_spill),
            acf_path=item.acf_path,
            lint=bool(item.lint),
            extra_flags=tuple(str(f) for f in item.extra_flags),
        )
    if isinstance(item, Mapping):
        ptx_src = item.get("ptx_src", item.get("ptx"))
        target = item.get("target", item.get("arch"))
        if ptx_src is None or target is None:
            raise ValueError(f"compile_ptx_batch dict spec requires 'ptx_src'/'ptx' and 'target'/'arch', got {list(item)}")
        return CompilePtxSpec(
            ptx_src=str(ptx_src),
            target=str(target),
            allow_spill=bool(item.get("allow_spill", False)),
            acf_path=item.get("acf_path"),
            lint=bool(item.get("lint", False)),
            extra_flags=tuple(str(f) for f in (item.get("extra_flags") or ())),
        )
    if isinstance(item, (tuple, list)):
        n = len(item)
        if n < 2:
            raise ValueError(f"compile_ptx_batch tuple spec requires at least 2 elements, got {n}")
        if n == 2:
            return CompilePtxSpec(ptx_src=str(item[0]), target=str(item[1]))
        if n == 3:
            a, b, c = item
            if isinstance(c, Mapping):
                return _normalize_ptx_spec({"ptx_src": a, "target": b, **c})
            if isinstance(c, bool):
                return CompilePtxSpec(ptx_src=str(a), target=str(b), allow_spill=c)
            if _looks_like_arch(c):
                # (ptx_src, entry, arch)
                return CompilePtxSpec(ptx_src=str(a), target=str(c))
            if _looks_like_arch(b):
                return CompilePtxSpec(ptx_src=str(a), target=str(b), allow_spill=bool(c))
            return CompilePtxSpec(ptx_src=str(a), target=str(c))
        # n >= 4
        if _looks_like_arch(item[2]):
            # (ptx_src, entry, arch, allow_spill_or_kwargs[, ...])
            ptx_src, _entry, arch = str(item[0]), item[1], str(item[2])
            if isinstance(item[3], Mapping):
                return _normalize_ptx_spec({"ptx_src": ptx_src, "target": arch, **item[3]})
            allow_spill = bool(item[3])
            lint = bool(item[4]) if n >= 5 and isinstance(item[4], bool) else False
            acf_path = item[4] if n >= 5 and not isinstance(item[4], bool) else (item[5] if n >= 6 and not isinstance(item[5], (tuple, list)) else None)
            extra_flags: tuple[str, ...] = ()
            if n >= 6 and isinstance(item[5], (tuple, list)):
                extra_flags = tuple(str(f) for f in item[5])
            elif n >= 7 and isinstance(item[6], (tuple, list)):
                extra_flags = tuple(str(f) for f in item[6])
            return CompilePtxSpec(
                ptx_src=ptx_src,
                target=arch,
                allow_spill=allow_spill,
                acf_path=acf_path,
                lint=lint,
                extra_flags=extra_flags,
            )
        # (ptx_src, target, allow_spill, acf_path[, lint[, extra_flags]])
        return CompilePtxSpec(
            ptx_src=str(item[0]),
            target=str(item[1]),
            allow_spill=bool(item[2]),
            acf_path=item[3],
            lint=bool(item[4]) if n >= 5 else False,
            extra_flags=tuple(str(f) for f in (item[5] or ())) if n >= 6 else (),
        )
    raise TypeError(f"compile_ptx_batch: unsupported spec type {type(item).__name__}")


def compile_ptx_batch(
    specs: Iterable[CompilePtxSpec | Mapping[str, Any] | tuple[Any, ...]],
    *,
    max_workers: int | None = None,
) -> list[tuple[bytes, dict[str, int]]]:
    """Compile multiple PTX specs in parallel across CPU threads with deduplication and order preservation.

    Each element of ``specs`` may be a ``CompilePtxSpec``, a mapping of ``compile_ptx_to_cubin``
    kwargs (accepting ``ptx_src``/``ptx`` and ``target``/``arch``), or a tuple such as
    ``(ptx_src, target)`` or ``(ptx_src, entry, arch[, ...])``.
    """
    norm_specs = [_normalize_ptx_spec(s) for s in specs]
    if not norm_specs:
        return []

    unique_specs: list[CompilePtxSpec] = []
    key_to_uidx: dict[tuple[Any, ...], int] = {}
    orig_to_uidx: list[int] = []
    for sp in norm_specs:
        acf_key = str(sp.acf_path) if sp.acf_path is not None else ""
        k = (sp.target, acf_key, sp.extra_flags, sp.ptx_src, sp.allow_spill, sp.lint)
        uidx = key_to_uidx.get(k)
        if uidx is None:
            uidx = len(unique_specs)
            key_to_uidx[k] = uidx
            unique_specs.append(sp)
        orig_to_uidx.append(uidx)

    def _run_one(sp: CompilePtxSpec) -> tuple[bytes, dict[str, int]]:
        return _pkg_attr("compile_ptx_to_cubin", compile_ptx_to_cubin)(
            sp.ptx_src,
            sp.target,
            allow_spill=sp.allow_spill,
            acf_path=sp.acf_path,
            lint=sp.lint,
            extra_flags=sp.extra_flags,
        )

    workers = _cpu_budget.max_workers(max_workers)
    if len(unique_specs) <= 1 or workers <= 1:
        unique_results = [_run_one(sp) for sp in unique_specs]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(unique_specs))) as pool:
            futs = [pool.submit(_run_one, sp) for sp in unique_specs]
            unique_results = [f.result() for f in futs]

    return [(unique_results[u][0], dict(unique_results[u][1])) for u in orig_to_uidx]


def native_kernel_cache_key(namespace: str, key: tuple[Any, ...]) -> tuple[str, int, tuple[Any, ...]]:
    """Build the device-scoped ``_NATIVE_KERNEL_CACHE`` key ``(namespace, device_ordinal, key)``."""
    return (str(namespace), _active_device_ordinal(), tuple(key))


def get_native_kernel(
    namespace: str,
    key: tuple[Any, ...],
    kernel_name: str,
    cubin_or_fn: bytes | str | Callable[[], bytes | str],
) -> NativeKernel:
    """Thread-safe process cache for loaded ``NativeKernel`` objects keyed by ``(namespace, device, key)``.

    ``cubin_or_fn`` may be raw cubin ``bytes`` / PTX ``str``, or a zero-argument callable producing
    them lazily on a cache miss.
    """
    full_key = native_kernel_cache_key(namespace, key)
    cache_map = _pkg_attr("_NATIVE_KERNEL_CACHE", _NATIVE_KERNEL_CACHE)
    nk = cache_map.get(full_key)
    if nk is not None:
        return nk
    with _NATIVE_KERNEL_LOCK:
        nk = cache_map.get(full_key)
        if nk is not None:
            return nk
        image = cubin_or_fn() if callable(cubin_or_fn) else cubin_or_fn
        nk = NativeKernel(image, kernel_name)
        cache_map[full_key] = nk
        return nk


