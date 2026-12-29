# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Two-level content-addressed artifact store for Sleek (pure stdlib, atomic, flock-safe).

Level 2 key invariant: ALWAYS includes ``(ptx_norm_sha, ptxas_flags, max_regs, fmad, target,
ptxas_ver)`` (plus optional ``acf_sha`` and ``min_blocks_per_mp``), because options such as
``compile.fmad=False`` and ``max_regs`` can leave PTX identical while changing SASS and spills.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import tarfile
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from ..dsl._core.paths import sleek_home

CAS_L1_SCHEMA = "sleek.cas.l1.v1"
CAS_L2_SCHEMA = "sleek.cas.l2.v1"
CAS_MANIFEST_SCHEMA = "sleek.cas.closure.v1"

_DISABLED_VALUES = frozenset({"0", "off", "none", "false", "no"})
_LOCK_GUARD = threading.Lock()
_INPROC_LOCKS: dict[str, threading.Lock] = {}
_PTX_COMMENT_RE = re.compile(r"//[^\n]*")
_MAX_REGS_FLAG_RE = re.compile(r"(?:--maxrregcount[= ](\d+))")
_FMAD_FALSE_RE = re.compile(r"--fmad[= ]false\b", re.IGNORECASE)
_FMAD_TRUE_RE = re.compile(r"--fmad[= ]true\b", re.IGNORECASE)


def cas_enabled() -> bool:
    """Return True unless ``SLEEK_CAS_ENABLED`` explicitly disables CAS."""
    raw = os.environ.get("SLEEK_CAS_ENABLED", "").strip().lower()
    if not raw:
        return True
    return raw not in _DISABLED_VALUES


def default_cas_root() -> Path:
    """Return default CAS root (``$SLEEK_CAS_DIR`` or ``<sleek_home()>/cas``)."""
    env = os.environ.get("SLEEK_CAS_DIR", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path(sleek_home()) / "cas").resolve()


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_int(val: Any, label: str) -> int:
    if not (isinstance(val, int) and not isinstance(val, bool)):
        raise ValueError(f"sleek._cas: {label} must be a strict non-bool int, got {val!r} ({type(val).__name__})")
    return val


def normalize_ptx_for_cas(ptx_text: str) -> str:
    """Normalize PTX text for content addressing (strip comments, trailing blanks, empty lines)."""
    no_comments = _PTX_COMMENT_RE.sub("", ptx_text)
    lines = [ln.rstrip() for ln in no_comments.splitlines()]
    return "\n".join(ln for ln in lines if ln.strip()) + "\n"


def ptx_norm_sha256(ptx_text: str) -> str:
    """Return SHA-256 hex digest of normalized PTX text."""
    return _sha256_bytes(normalize_ptx_for_cas(ptx_text).encode("utf-8"))


_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_safe_segment(val: str, label: str) -> str:
    s = str(val)
    if not s or s in (".", "..") or "\x00" in s or "/" in s or "\\" in s or not _SAFE_KEY_RE.match(s):
        raise ValueError(f"sleek._cas: unsafe {label} segment {val!r}")
    return s


def _strict_nonneg_finite(val: Any, label: str) -> float:
    import math

    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ValueError(f"sleek._cas: {label} must be a finite non-bool non-negative number, got {val!r}")
    return float(val)


def extract_ptxas_flags_profile(
    extra_flags: Sequence[str] | str = (),
    *,
    max_regs: int | None = None,
    fmad: bool | None = None,
) -> tuple[tuple[str, ...], int | None, bool]:
    """Normalize ``ptxas`` flags preserving flag-value pairing and extract ``(flags, eff_max_regs, eff_fmad)``."""
    raw_list: list[str]
    if isinstance(extra_flags, str):
        raw_list = extra_flags.split()
    else:
        raw_list = [str(f).strip() for f in extra_flags if str(f).strip()]
    joined = " ".join(raw_list)
    eff_max_regs = _strict_int(max_regs, "max_regs") if max_regs is not None else None
    if eff_max_regs is None:
        matches = _MAX_REGS_FLAG_RE.findall(joined)
        if matches:
            eff_max_regs = int(matches[-1])
    eff_fmad = True if fmad is None else bool(fmad)
    if fmad is None:
        if _FMAD_FALSE_RE.search(joined):
            eff_fmad = False
        elif _FMAD_TRUE_RE.search(joined):
            eff_fmad = True
    # Preserve order for paired flag-value tokens (e.g. `-Xptxas A -D B`) so pairs never collide.
    canon = tuple(raw_list)
    return canon, eff_max_regs, eff_fmad


def level2_key(
    *,
    ptx_norm_sha: str,
    ptxas_flags: Sequence[str] | str = (),
    max_regs: int | None = None,
    fmad: bool = True,
    target: str,
    ptxas_ver: str,
    acf_sha: str = "",
    min_blocks_per_mp: int | None = None,
) -> str:
    """Compute the mandatory Level-2 CAS key covering PTX AND every SASS-affecting compile option.

    Always folds in ``(ptx_norm_sha, ptxas_flags, max_regs, fmad, target, ptxas_ver)``.
    """
    if not ptx_norm_sha:
        raise ValueError("sleek._cas.level2_key: ptx_norm_sha must be non-empty")
    if isinstance(ptxas_flags, str):
        norm_flags = ptxas_flags.split()
    else:
        norm_flags = [str(f).strip() for f in ptxas_flags if str(f).strip()]
    if max_regs is not None:
        max_regs = _strict_int(max_regs, "max_regs")
    if min_blocks_per_mp is not None:
        min_blocks_per_mp = _strict_int(min_blocks_per_mp, "min_blocks_per_mp")
    payload: dict[str, Any] = {
        "schema": CAS_L2_SCHEMA,
        "ptx_norm_sha": str(ptx_norm_sha),
        "ptxas_flags": norm_flags,
        "max_regs": max_regs,
        "fmad": bool(fmad),
        "target": str(target),
        "ptxas_ver": str(ptxas_ver),
    }
    if acf_sha:
        payload["acf_sha"] = str(acf_sha)
    if min_blocks_per_mp is not None:
        payload["min_blocks_per_mp"] = min_blocks_per_mp
    return _sha256_bytes(_canonical_json(payload).encode("utf-8"))[:32]


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(dst: Path, obj: Mapping[str, Any]) -> None:
    _atomic_write_bytes(dst, json.dumps(obj, indent=1, sort_keys=True).encode("utf-8"))


def _hardlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    try:
        try:
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


@contextlib.contextmanager
def _path_lock(lock_path: Path):
    key = str(lock_path.resolve())
    with _LOCK_GUARD:
        lk = _INPROC_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            _INPROC_LOCKS[key] = lk
    with lk:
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


def _dir_size_and_count(path: Path) -> tuple[int, int]:
    if not path.is_dir():
        return 0, 0
    total = 0
    count = 0
    for root, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.stat(os.path.join(root, fn)).st_size
                count += 1
            except OSError:
                pass
    return total, count


def legacy_cache_summary(home: str | Path | None = None) -> dict[str, dict[str, Any]]:
    """Read-only size/file-count summary across legacy caches and unified CAS."""
    base = Path(home).expanduser().resolve() if home is not None else Path(sleek_home()).resolve()
    mapping = {
        "cas": base / "cas",
        "aot": base / "cache" / "aot",
        "ptx_cubins": base / "ptx_cubins",
        "kernels": base / "kernels",
        "dsl_cubin_cache": base / "dsl" / "cubin_cache",
    }
    out: dict[str, dict[str, Any]] = {}
    for name, p in mapping.items():
        size_b, n_files = _dir_size_and_count(p)
        out[name] = {"path": str(p), "exists": p.is_dir(), "size_bytes": size_b, "files": n_files}
    return out


class CasStore:
    """Two-level content-addressed store backed by ``blobs/``, ``l1/``, and ``l2/``."""

    def __init__(self, root: str | Path | None = None, *, generation: int | None = None) -> None:
        self.root = Path(root).expanduser().resolve() if root is not None else default_cas_root()
        self.l1_dir = self.root / "l1"
        self.l2_dir = self.root / "l2"
        self.blobs_dir = self.root / "blobs"
        self.locks_dir = self.root / "locks"
        self._explicit_gen = generation

    def _generation(self) -> int:
        if self._explicit_gen is not None:
            return int(self._explicit_gen)
        gen_file = self.root / "generation.json"
        try:
            doc = json.loads(gen_file.read_text(encoding="utf-8"))
            val = doc.get("current", 1)
            return int(val) if isinstance(val, int) and not isinstance(val, bool) else 1
        except (OSError, ValueError, TypeError):
            return 1

    def bump_generation(self) -> int:
        """Atomically advance the store generation counter (used for GC retention)."""
        gen_file = self.root / "generation.json"
        with _path_lock(self.locks_dir / "generation.lock"):
            cur = self._generation() + 1
            _atomic_write_json(gen_file, {"current": cur, "updated_ns": time.time_ns()})
            return cur

    def blob_path(self, sha256: str) -> Path:
        s = str(sha256).lower()
        if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
            raise ValueError(f"sleek._cas: invalid SHA-256 blob digest {sha256!r}")
        p = (self.blobs_dir / s[:2] / s).resolve()
        if not p.is_relative_to(self.blobs_dir.resolve()):
            raise ValueError(f"sleek._cas: blob path escapes blobs_dir: {sha256!r}")
        return p

    def l1_path(self, logical_key: str) -> Path:
        k = _validate_safe_segment(logical_key, "logical_key")
        prefix = k[:2] if len(k) >= 2 else k
        p = (self.l1_dir / prefix / f"{k}.json").resolve()
        if not p.is_relative_to(self.l1_dir.resolve()):
            raise ValueError(f"sleek._cas: l1_path escapes l1_dir: {logical_key!r}")
        return p

    def l2_path(self, l2_key: str) -> Path:
        k = _validate_safe_segment(l2_key, "l2_key")
        prefix = k[:2] if len(k) >= 2 else k
        p = (self.l2_dir / prefix / f"{k}.json").resolve()
        if not p.is_relative_to(self.l2_dir.resolve()):
            raise ValueError(f"sleek._cas: l2_path escapes l2_dir: {l2_key!r}")
        return p

    def _gc_lock(self):
        return _path_lock(self.locks_dir / "gc.lock")

    def _put_blob_unlocked(self, data: bytes) -> str:
        sha = _sha256_bytes(data)
        dst = self.blob_path(sha)
        if dst.is_file():
            return sha
        _atomic_write_bytes(dst, data)
        return sha

    def _put_blob_file_unlocked(self, src_path: str | Path) -> str:
        return self._put_blob_unlocked(Path(src_path).read_bytes())

    def put_blob(self, data: bytes) -> str:
        """Persist immutable ``data`` by SHA-256 and return its hex digest (guarded against ``gc()``)."""
        with self._gc_lock():
            return self._put_blob_unlocked(data)

    def put_blob_file(self, src_path: str | Path) -> str:
        """Persist file contents from ``src_path`` by SHA-256 (zero TOCTOU, guarded against ``gc()``)."""
        data = Path(src_path).read_bytes()
        with self._gc_lock():
            return self._put_blob_unlocked(data)

    def get_blob(self, sha256: str, *, verify: bool = True) -> bytes | None:
        p = self.blob_path(sha256)
        if not p.is_file():
            return None
        data = p.read_bytes()
        if verify and _sha256_bytes(data) != sha256.lower():
            raise RuntimeError(f"sleek._cas: blob SHA-256 corruption detected at {p}")
        return data

    def has_blob(self, sha256: str) -> bool:
        return self.blob_path(sha256).is_file()

    def put_l2(
        self,
        l2_key: str,
        *,
        blob_files: Mapping[str, str | Path] | None = None,
        blob_bytes: Mapping[str, bytes] | None = None,
        target: str,
        ptx_norm_sha: str,
        regs: int | None,
        stack_bytes: int,
        ptxas_flags: Sequence[str] = (),
        max_regs: int | None = None,
        fmad: bool = True,
        ptxas_ver: str = "",
        acf_sha: str = "",
        min_blocks_per_mp: int | None = None,
        lint: Mapping[str, Any] | None = None,
        max_glibc: str = "",
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically record a Level-2 compiled entry and all backing blobs.

        Strictly requires ``stack_bytes`` to be a non-``bool`` ``int`` (I6 invariant).
        """
        sb = _strict_int(stack_bytes, "stack_bytes")
        eff_regs = _strict_int(regs, "regs") if regs is not None else None
        eff_max_regs = _strict_int(max_regs, "max_regs") if max_regs is not None else None
        eff_min_blocks = _strict_int(min_blocks_per_mp, "min_blocks_per_mp") if min_blocks_per_mp is not None else None
        safe_k2 = _validate_safe_segment(l2_key, "l2_key")
        staged_files: list[tuple[str, bytes]] = []
        for label, fp in sorted((blob_files or {}).items()):
            p = Path(fp)
            if p.is_file():
                staged_files.append((str(label), p.read_bytes()))
        staged_bytes: list[tuple[str, bytes]] = [(str(label), bytes(raw)) for label, raw in sorted((blob_bytes or {}).items())]
        blobs: dict[str, str] = {}
        size_bytes = 0
        # Hold _gc_lock() across BOTH blob writes and L2 JSON commit so gc() cannot sweep live blobs.
        with self._gc_lock(), _path_lock(self.locks_dir / f"l2_{safe_k2}.lock"):
            for label, raw in staged_files:
                blobs[label] = self._put_blob_unlocked(raw)
                size_bytes += len(raw)
            for label, raw in staged_bytes:
                blobs[label] = self._put_blob_unlocked(raw)
                size_bytes += len(raw)
            now_ns = time.time_ns()
            doc: dict[str, Any] = {
                "schema": CAS_L2_SCHEMA,
                "l2_key": safe_k2,
                "target": str(target),
                "ptx_norm_sha": str(ptx_norm_sha),
                "ptxas_flags": list(ptxas_flags),
                "max_regs": eff_max_regs,
                "fmad": bool(fmad),
                "ptxas_ver": str(ptxas_ver),
                "acf_sha": str(acf_sha),
                "min_blocks_per_mp": eff_min_blocks,
                "blobs": blobs,
                "regs": eff_regs,
                "stack_bytes": sb,
                "lint": dict(lint) if isinstance(lint, Mapping) else None,
                "max_glibc": str(max_glibc),
                "size_bytes": size_bytes,
                "generation": self._generation(),
                "created_ns": now_ns,
                "last_access_ns": now_ns,
            }
            if extra:
                doc["extra"] = dict(extra)
            _atomic_write_json(self.l2_path(safe_k2), doc)
        return doc

    def _get_l2_locked(
        self,
        l2_key: str,
        *,
        touch: bool = True,
        require_blobs: bool = True,
    ) -> dict[str, Any] | None:
        """Read and validate an L2 entry while the caller holds ``self._gc_lock()`` (or for read-only snapshot)."""
        safe_k2 = _validate_safe_segment(l2_key, "l2_key")
        p = self.l2_path(safe_k2)
        if not p.is_file():
            return None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(doc, dict) or doc.get("schema") != CAS_L2_SCHEMA:
            return None
        blobs = doc.get("blobs")
        if not isinstance(blobs, dict):
            return None
        if require_blobs and not all(isinstance(v, str) and self.has_blob(v) for v in blobs.values()):
            return None
        sb = doc.get("stack_bytes")
        if not (isinstance(sb, int) and not isinstance(sb, bool)):
            return None
        if touch:
            with _path_lock(self.locks_dir / f"l2_{safe_k2}.lock"):
                doc["last_access_ns"] = time.time_ns()
                with contextlib.suppress(OSError):
                    _atomic_write_json(p, doc)
        return doc

    def get_l2(self, l2_key: str, *, touch: bool = True, require_blobs: bool = True) -> dict[str, Any] | None:
        if touch:
            with self._gc_lock():
                return self._get_l2_locked(l2_key, touch=True, require_blobs=require_blobs)
        return self._get_l2_locked(l2_key, touch=False, require_blobs=require_blobs)

    def materialize_l2(
        self,
        l2_key: str,
        dest_map: Mapping[str, str | Path],
        *,
        allow_spill: bool = False,
        verify: bool = False,
    ) -> dict[str, Any] | None:
        """Hardlink/copy blobs of ``l2_key`` into ``dest_map`` (label -> destination path).

        Holds ``_gc_lock()`` across lookup, validation, link/copy, and touch so concurrent ``gc()``
        cannot unlink referenced blobs mid-materialization (no reentrant lock acquisition).
        Enforces strict non-``bool`` ``int`` ``stack_bytes == 0`` unless ``allow_spill=True``.
        """
        with self._gc_lock():
            doc = self._get_l2_locked(l2_key, touch=False, require_blobs=True)
            if doc is None:
                return None
            sb = _strict_int(doc.get("stack_bytes"), "stack_bytes")
            if (not allow_spill) and sb != 0:
                raise RuntimeError(f"sleek._cas: L2 entry {l2_key} spilled (STACK={sb} B > 0 B)")
            blobs = doc["blobs"]
            for label in dest_map:
                if label not in blobs:
                    return None
            resolved: list[tuple[Path, Path]] = []
            for label, dst in dest_map.items():
                bpath = self.blob_path(blobs[label])
                if verify and _sha256_bytes(bpath.read_bytes()) != blobs[label].lower():
                    raise RuntimeError(f"sleek._cas: corrupted blob for {label!r} in L2 entry {l2_key}")
                resolved.append((bpath, Path(dst)))
            for bpath, dst_path in resolved:
                _hardlink_or_copy(bpath, dst_path)
            safe_k2 = _validate_safe_segment(l2_key, "l2_key")
            with _path_lock(self.locks_dir / f"l2_{safe_k2}.lock"):
                doc["last_access_ns"] = time.time_ns()
                with contextlib.suppress(OSError):
                    _atomic_write_json(self.l2_path(safe_k2), doc)
            return doc

    def put_l1(
        self,
        logical_key: str,
        *,
        ptx_norm_sha: str,
        l2_key: str,
        target: str,
        kind: str = "cute_factory",
        name: str = "",
        meta: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        now_ns = time.time_ns()
        doc: dict[str, Any] = {
            "schema": CAS_L1_SCHEMA,
            "logical_key": str(logical_key),
            "ptx_norm_sha": str(ptx_norm_sha),
            "l2_key": str(l2_key),
            "target": str(target),
            "kind": str(kind),
            "name": str(name),
            "generation": self._generation(),
            "created_ns": now_ns,
            "last_access_ns": now_ns,
        }
        if meta:
            doc["meta"] = dict(meta)
        with self._gc_lock(), _path_lock(self.locks_dir / f"l1_{_validate_safe_segment(logical_key, 'logical_key')}.lock"):
            _atomic_write_json(self.l1_path(logical_key), doc)
        return doc

    def get_l1(self, logical_key: str, *, touch: bool = False) -> dict[str, Any] | None:
        p = self.l1_path(logical_key)
        if not p.is_file():
            return None
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(doc, dict) or doc.get("schema") != CAS_L1_SCHEMA:
            return None
        if touch:
            doc["last_access_ns"] = time.time_ns()
            with contextlib.suppress(OSError):
                _atomic_write_json(p, doc)
        return doc

    def iter_l1(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.l1_dir.is_dir():
            return out
        for p in sorted(self.l1_dir.glob("*/*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict) and doc.get("schema") == CAS_L1_SCHEMA:
                    out.append(doc)
            except (OSError, ValueError, TypeError):
                continue
        return out

    def iter_l2(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if not self.l2_dir.is_dir():
            return out
        for p in sorted(self.l2_dir.glob("*/*.json")):
            try:
                doc = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(doc, dict) and doc.get("schema") == CAS_L2_SCHEMA:
                    out.append(doc)
            except (OSError, ValueError, TypeError):
                continue
        return out

    def status(self, *, include_legacy: bool = True) -> dict[str, Any]:
        l1 = self.iter_l1()
        l2 = self.iter_l2()
        blob_bytes, blob_count = _dir_size_and_count(self.blobs_dir)
        out: dict[str, Any] = {
            "root": str(self.root),
            "generation": self._generation(),
            "l1_entries": len(l1),
            "l2_entries": len(l2),
            "blob_count": blob_count,
            "blob_bytes": blob_bytes,
            "targets": sorted({str(e.get("target", "")) for e in l2 if e.get("target")}),
        }
        if include_legacy:
            out["legacy"] = legacy_cache_summary(self.root.parent)
        return out

    def gc(
        self,
        *,
        max_bytes: int | None = None,
        max_age_days: float | None = None,
        keep_generations: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Generation + age + LRU garbage collection with unreferenced-blob sweep (locked against writers)."""
        with self._gc_lock():
            return self._gc_locked(
                max_bytes=max_bytes,
                max_age_days=max_age_days,
                keep_generations=keep_generations,
                dry_run=dry_run,
            )

    def _gc_locked(
        self,
        *,
        max_bytes: int | None = None,
        max_age_days: float | None = None,
        keep_generations: int | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        eff_max_bytes: int | None = None
        if max_bytes is not None:
            eff_max_bytes = _strict_int(max_bytes, "max_bytes")
            if eff_max_bytes < 0:
                raise ValueError(f"sleek._cas.gc: max_bytes must be >= 0, got {max_bytes!r}")
        eff_max_age: float | None = None
        if max_age_days is not None:
            eff_max_age = _strict_nonneg_finite(max_age_days, "max_age_days")
        eff_keep_gen: int | None = None
        if keep_generations is not None:
            eff_keep_gen = _strict_int(keep_generations, "keep_generations")
            if eff_keep_gen < 0:
                raise ValueError(f"sleek._cas.gc: keep_generations must be >= 0, got {keep_generations!r}")
        now_ns = time.time_ns()
        cutoff_ns = int(now_ns - eff_max_age * 86400.0 * 1e9) if eff_max_age is not None else None
        l2_entries = self.iter_l2()
        l1_entries = self.iter_l1()
        cur_gen = self._generation()
        min_keep_gen = (cur_gen - eff_keep_gen + 1) if eff_keep_gen is not None else None

        drop_l2: set[str] = set()
        kept_l2: list[dict[str, Any]] = []
        for ent in l2_entries:
            k = str(ent.get("l2_key", ""))
            gen = int(ent.get("generation", 0) or 0)
            last_ns = int(ent.get("last_access_ns", ent.get("created_ns", 0)) or 0)
            stale_age = cutoff_ns is not None and last_ns < cutoff_ns
            stale_gen = min_keep_gen is not None and gen < min_keep_gen
            if stale_age or stale_gen:
                drop_l2.add(k)
            else:
                kept_l2.append(ent)

        # Compute blob sizes once for accurate LRU eviction under max_bytes.
        blob_sizes: dict[str, int] = {}
        if self.blobs_dir.is_dir():
            for p in self.blobs_dir.glob("*/*"):
                if p.is_file():
                    with contextlib.suppress(OSError):
                        blob_sizes[p.name] = p.stat().st_size

        def _live_blob_set(entries: Sequence[dict[str, Any]]) -> set[str]:
            live: set[str] = set()
            for e in entries:
                for sha in (e.get("blobs") or {}).values():
                    if isinstance(sha, str):
                        live.add(sha.lower())
            return live

        if eff_max_bytes is not None:
            kept_l2.sort(key=lambda e: int(e.get("last_access_ns", e.get("created_ns", 0)) or 0))
            while kept_l2:
                live = _live_blob_set(kept_l2)
                tot = sum(blob_sizes.get(s, 0) for s in live)
                if tot <= eff_max_bytes:
                    break
                victim = kept_l2.pop(0)
                drop_l2.add(str(victim.get("l2_key", "")))

        live_l2 = {str(e.get("l2_key", "")) for e in kept_l2}
        live_blobs = _live_blob_set(kept_l2)
        drop_l1 = [str(e.get("logical_key", "")) for e in l1_entries if str(e.get("l2_key", "")) not in live_l2]
        drop_blobs = [sha for sha in blob_sizes if sha not in live_blobs]
        freed_bytes = sum(blob_sizes.get(sha, 0) for sha in drop_blobs)
        remaining_bytes = sum(blob_sizes.get(sha, 0) for sha in live_blobs)

        if not dry_run:
            for lk in drop_l1:
                with contextlib.suppress(OSError):
                    self.l1_path(lk).unlink()
            for k2 in drop_l2:
                with contextlib.suppress(OSError):
                    self.l2_path(k2).unlink()
            for sha in drop_blobs:
                with contextlib.suppress(OSError):
                    self.blob_path(sha).unlink()

        return {
            "root": str(self.root),
            "dry_run": bool(dry_run),
            "removed_l1": len(drop_l1),
            "removed_l2": len(drop_l2),
            "removed_blobs": len(drop_blobs),
            "freed_bytes": freed_bytes,
            "remaining_bytes": remaining_bytes,
            "remaining_l2": len(live_l2),
        }

    def closure_keys(
        self,
        *,
        l1_keys: Iterable[str] | None = None,
        l2_keys: Iterable[str] | None = None,
        target: str | None = None,
        record_path: str | Path | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        """Resolve exact closed ``(sorted_l1_keys, sorted_l2_keys, sorted_blob_shas)``."""
        want_l1: set[str] = set(str(k) for k in (l1_keys or ()))
        want_l2: set[str] = set(str(k) for k in (l2_keys or ()))
        if record_path is not None:
            rp = Path(record_path)
            for line in rp.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                lk = rec.get("logical_key")
                k2 = rec.get("l2_key")
                if lk:
                    want_l1.add(str(lk))
                if k2:
                    want_l2.add(str(k2))
        if not want_l1 and not want_l2:
            for e in self.iter_l1():
                if target is None or e.get("target") == target:
                    want_l1.add(str(e["logical_key"]))
            for e in self.iter_l2():
                if target is None or e.get("target") == target:
                    want_l2.add(str(e["l2_key"]))

        sel_l1: set[str] = set()
        for lk in want_l1:
            doc = self.get_l1(lk, touch=False)
            if doc is None:
                continue
            if target is not None and doc.get("target") != target:
                continue
            sel_l1.add(lk)
            want_l2.add(str(doc["l2_key"]))

        sel_l2: set[str] = set()
        sel_blobs: set[str] = set()
        for k2 in want_l2:
            doc = self.get_l2(k2, touch=False, require_blobs=True)
            if doc is None:
                continue
            if target is not None and doc.get("target") != target:
                continue
            sel_l2.add(k2)
            for sha in (doc.get("blobs") or {}).values():
                if isinstance(sha, str):
                    sel_blobs.add(sha.lower())

        return sorted(sel_l1), sorted(sel_l2), sorted(sel_blobs)

    def export_closure(
        self,
        out_path: str | Path,
        *,
        l1_keys: Iterable[str] | None = None,
        l2_keys: Iterable[str] | None = None,
        target: str | None = None,
        record_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Export a self-contained ``.tar.gz`` closure (L1 + L2 + blobs + ``cas_manifest.json``)."""
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        sel_l1, sel_l2, sel_blobs = self.closure_keys(
            l1_keys=l1_keys, l2_keys=l2_keys, target=target, record_path=record_path
        )
        manifest = {
            "schema": CAS_MANIFEST_SCHEMA,
            "l1_keys": sel_l1,
            "l2_keys": sel_l2,
            "blobs": sel_blobs,
            "target": target or "",
            "created_ns": time.time_ns(),
        }
        tmp = out.parent / f".{out.name}.tmp.{os.getpid()}.{threading.get_ident()}"
        try:
            with tarfile.open(tmp, "w:gz") as tf:
                import io

                raw_man = json.dumps(manifest, indent=1, sort_keys=True).encode("utf-8")
                ti = tarfile.TarInfo("cas_manifest.json")
                ti.size = len(raw_man)
                tf.addfile(ti, io.BytesIO(raw_man))
                for lk in sel_l1:
                    tf.add(self.l1_path(lk), arcname=f"l1/{lk[:2]}/{lk}.json")
                for k2 in sel_l2:
                    tf.add(self.l2_path(k2), arcname=f"l2/{k2[:2]}/{k2}.json")
                for sha in sel_blobs:
                    tf.add(self.blob_path(sha), arcname=f"blobs/{sha[:2]}/{sha}")
            os.replace(tmp, out)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp.unlink(missing_ok=True)
            raise
        return {
            "archive": str(out),
            "l1_entries": len(sel_l1),
            "l2_entries": len(sel_l2),
            "blobs": len(sel_blobs),
            "archive_bytes": out.stat().st_size,
        }

    def import_closure(self, archive_path: str | Path, *, verify_sha256: bool = True) -> dict[str, Any]:
        """Import a ``.tar.gz`` CAS closure safely with schema, path, and SHA-256 blob verification."""
        arc = Path(archive_path)
        if not arc.is_file():
            raise FileNotFoundError(f"sleek._cas: closure archive not found: {arc}")
        _MAX_META_BYTES = 16 * 1024 * 1024
        _MAX_BLOB_BYTES = 512 * 1024 * 1024
        n_l1 = 0
        n_l2 = 0
        n_blobs = 0
        staged_blobs: dict[str, bytes] = {}
        staged_l2: list[tuple[str, dict[str, Any], bytes]] = []
        staged_l1: list[tuple[str, dict[str, Any], bytes]] = []
        manifest_obj: dict[str, Any] | None = None
        with tarfile.open(arc, "r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                name = m.name
                if name.startswith("..") or "/.." in name or name.startswith("/") or "\\" in name or "\x00" in name:
                    raise ValueError(f"sleek._cas: unsafe archive member path {name!r}")
                parts = name.split("/")
                fh = tf.extractfile(m)
                if fh is None:
                    continue
                if name == "cas_manifest.json":
                    if m.size > _MAX_META_BYTES:
                        raise ValueError("sleek._cas: cas_manifest.json exceeds size limit")
                    raw = fh.read(_MAX_META_BYTES + 1)
                    if len(raw) > _MAX_META_BYTES:
                        raise ValueError("sleek._cas: cas_manifest.json exceeds size limit")
                    parsed = json.loads(raw.decode("utf-8"))
                    if not isinstance(parsed, dict) or parsed.get("schema") != CAS_MANIFEST_SCHEMA:
                        raise ValueError(f"sleek._cas: invalid closure manifest schema in {arc}")
                    manifest_obj = parsed
                    continue
                if parts[0] == "blobs":
                    if len(parts) != 3:
                        raise ValueError(f"sleek._cas: unexpected blob member path {name!r}")
                    expected = parts[2].lower()
                    self.blob_path(expected)
                    if parts[1].lower() != expected[:2]:
                        raise ValueError(f"sleek._cas: blob prefix mismatch for {name!r}")
                    if m.size > _MAX_BLOB_BYTES:
                        raise ValueError(f"sleek._cas: blob {name!r} exceeds size limit")
                    data = fh.read(_MAX_BLOB_BYTES + 1)
                    if len(data) > _MAX_BLOB_BYTES:
                        raise ValueError(f"sleek._cas: blob {name!r} exceeds size limit")
                    if verify_sha256 and _sha256_bytes(data) != expected:
                        raise RuntimeError(f"sleek._cas: SHA-256 mismatch importing blob {expected}")
                    staged_blobs[expected] = data
                elif parts[0] == "l2" and name.endswith(".json"):
                    if len(parts) != 3:
                        raise ValueError(f"sleek._cas: unexpected l2 member path {name!r}")
                    k2 = parts[2][:-5]
                    self.l2_path(k2)
                    exp_p2 = k2[:2] if len(k2) >= 2 else k2
                    if parts[1] != exp_p2:
                        raise ValueError(f"sleek._cas: l2 prefix mismatch for {name!r}")
                    if m.size > _MAX_META_BYTES:
                        raise ValueError(f"sleek._cas: l2 metadata {name!r} exceeds size limit")
                    data = fh.read(_MAX_META_BYTES + 1)
                    if len(data) > _MAX_META_BYTES:
                        raise ValueError(f"sleek._cas: l2 metadata {name!r} exceeds size limit")
                    doc = json.loads(data.decode("utf-8"))
                    if not isinstance(doc, dict) or doc.get("schema") != CAS_L2_SCHEMA:
                        raise ValueError(f"sleek._cas: invalid L2 schema in {name!r}")
                    if str(doc.get("l2_key", "")) != k2:
                        raise ValueError(f"sleek._cas: L2 key mismatch in {name!r}")
                    _strict_int(doc.get("stack_bytes"), f"l2[{k2}].stack_bytes")
                    blobs = doc.get("blobs")
                    if not isinstance(blobs, dict):
                        raise ValueError(f"sleek._cas: L2 blobs must be dict in {name!r}")
                    for _lbl, bsha in blobs.items():
                        if not isinstance(bsha, str):
                            raise ValueError(f"sleek._cas: invalid blob ref in {name!r}")
                        self.blob_path(bsha)
                    staged_l2.append((k2, doc, data))
                elif parts[0] == "l1" and name.endswith(".json"):
                    if len(parts) != 3:
                        raise ValueError(f"sleek._cas: unexpected l1 member path {name!r}")
                    lk = parts[2][:-5]
                    self.l1_path(lk)
                    exp_p1 = lk[:2] if len(lk) >= 2 else lk
                    if parts[1] != exp_p1:
                        raise ValueError(f"sleek._cas: l1 prefix mismatch for {name!r}")
                    if m.size > _MAX_META_BYTES:
                        raise ValueError(f"sleek._cas: l1 metadata {name!r} exceeds size limit")
                    data = fh.read(_MAX_META_BYTES + 1)
                    if len(data) > _MAX_META_BYTES:
                        raise ValueError(f"sleek._cas: l1 metadata {name!r} exceeds size limit")
                    doc = json.loads(data.decode("utf-8"))
                    if not isinstance(doc, dict) or doc.get("schema") != CAS_L1_SCHEMA:
                        raise ValueError(f"sleek._cas: invalid L1 schema in {name!r}")
                    if str(doc.get("logical_key", "")) != lk:
                        raise ValueError(f"sleek._cas: L1 logical_key mismatch in {name!r}")
                    _validate_safe_segment(str(doc.get("l2_key", "")), f"l1[{lk}].l2_key")
                    staged_l1.append((lk, doc, data))
        if manifest_obj is not None:
            man_blobs = {str(s).lower() for s in (manifest_obj.get("blobs") or ())}
            if man_blobs and not man_blobs.issubset(set(staged_blobs)):
                missing = sorted(man_blobs - set(staged_blobs))
                raise RuntimeError(f"sleek._cas: closure archive missing manifest blobs: {missing[:4]}")
            man_l2 = {str(s) for s in (manifest_obj.get("l2_keys") or ())}
            if man_l2 and not man_l2.issubset({k for k, _d, _b in staged_l2}):
                missing = sorted(man_l2 - {k for k, _d, _b in staged_l2})
                raise RuntimeError(f"sleek._cas: closure archive missing manifest l2_keys: {missing[:4]}")
            man_l1 = {str(s) for s in (manifest_obj.get("l1_keys") or ())}
            if man_l1 and not man_l1.issubset({k for k, _d, _b in staged_l1}):
                missing = sorted(man_l1 - {k for k, _d, _b in staged_l1})
                raise RuntimeError(f"sleek._cas: closure archive missing manifest l1_keys: {missing[:4]}")
        with self._gc_lock():
            for sha, data in staged_blobs.items():
                dst = self.blob_path(sha)
                if not dst.is_file():
                    _atomic_write_bytes(dst, data)
                n_blobs += 1
            for k2, doc, data in staged_l2:
                for bsha in doc["blobs"].values():
                    if not self.has_blob(bsha):
                        raise RuntimeError(f"sleek._cas: L2 entry {k2!r} missing referenced blob {bsha!r}")
                _atomic_write_bytes(self.l2_path(k2), data)
                n_l2 += 1
            for lk, doc, data in staged_l1:
                if not self.l2_path(str(doc["l2_key"])).is_file():
                    raise RuntimeError(f"sleek._cas: L1 entry {lk!r} missing referenced L2 entry {doc['l2_key']!r}")
                _atomic_write_bytes(self.l1_path(lk), data)
                n_l1 += 1
        return {"archive": str(arc), "l1_entries": n_l1, "l2_entries": n_l2, "blobs": n_blobs}


def _build_times_path(root: str | Path | None = None) -> Path:
    base = Path(root).expanduser().resolve() if root is not None else default_cas_root()
    return base / "build_times.json"


def load_build_times(root: str | Path | None = None) -> dict[str, float]:
    """Load persisted per-kernel compile duration EMAs (seconds) for longest-first scheduling."""
    import math

    p = _build_times_path(root)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(doc, dict):
            return {
                str(k): float(v)
                for k, v in doc.items()
                if not isinstance(v, bool)
                and isinstance(v, (int, float))
                and math.isfinite(float(v))
                and float(v) >= 0.0
            }
    except (OSError, ValueError, TypeError):
        pass
    return {}


def record_build_time(key: str, seconds: float, root: str | Path | None = None) -> None:
    """Record an EMA compile duration for ``key`` (seconds) atomically (rejects NaN/Inf/neg/bool)."""
    sec = _strict_nonneg_finite(seconds, "seconds")
    if sec == 0.0:
        return
    p = _build_times_path(root)
    with _path_lock(p.parent / "locks" / "build_times.lock"):
        cur = load_build_times(root)
        prev = cur.get(str(key))
        cur[str(key)] = round(sec if prev is None else (0.6 * sec + 0.4 * prev), 4)
        _atomic_write_json(p, cur)
