# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pluggable remote CAS tiers (local dir, Modal Volume, stdlib HTTP/S3) with SHA-256 verification."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol

from ._store import CasStore, _atomic_write_bytes, _hardlink_or_copy


class RemoteTier(Protocol):
    """Minimal object-store protocol backing CAS read-through and push/pull."""

    name: str

    def exists(self, rel_path: str) -> bool: ...
    def get(self, rel_path: str) -> bytes | None: ...
    def put(self, rel_path: str, data: bytes) -> None: ...
    def list_keys(self, prefix: str = "") -> list[str]: ...


class LocalDirTier:
    """CAS tier backed by a local directory, NFS mount, or mounted Modal Volume path."""

    def __init__(self, root: str | Path, *, name: str | None = None) -> None:
        self.root = Path(root).expanduser().resolve()
        self.name = name or f"file://{self.root}"

    def _resolve(self, rel_path: str) -> Path:
        clean = rel_path.lstrip("/")
        if "\x00" in clean or "\\" in clean or ".." in Path(clean).parts:
            raise ValueError(f"sleek._cas: unsafe tier relative path {rel_path!r}")
        p = (self.root / clean).resolve()
        if not p.is_relative_to(self.root):
            raise ValueError(f"sleek._cas: tier path escapes root: {rel_path!r}")
        return p

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).is_file()

    def get(self, rel_path: str) -> bytes | None:
        p = self._resolve(rel_path)
        return p.read_bytes() if p.is_file() else None

    def put(self, rel_path: str, data: bytes) -> None:
        _atomic_write_bytes(self._resolve(rel_path), data)

    def put_file(self, rel_path: str, src: Path) -> None:
        _hardlink_or_copy(src, self._resolve(rel_path))

    def list_keys(self, prefix: str = "") -> list[str]:
        base = self._resolve(prefix) if prefix else self.root
        if not base.is_dir():
            return []
        out: list[str] = []
        for p in sorted(base.rglob("*")):
            if p.is_file():
                out.append(p.relative_to(self.root).as_posix())
        return out


class ModalVolumeTier:
    """CAS tier targeting a Modal Volume (mounted path fast-path or ``modal volume`` CLI fallback)."""

    def __init__(
        self,
        volume_name: str,
        *,
        mount_path: str | Path | None = None,
        prefix: str = "cas",
    ) -> None:
        self.volume_name = str(volume_name).strip()
        if not self.volume_name:
            raise ValueError("ModalVolumeTier requires a non-empty volume_name")
        self.prefix = prefix.strip("/")
        self.mount_path = Path(mount_path).expanduser() if mount_path is not None else Path(f"/vol/{self.volume_name}")
        self.name = f"modal://{self.volume_name}/{self.prefix}" if self.prefix else f"modal://{self.volume_name}"

    def _remote_rel(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        if "\x00" in clean or "\\" in clean or ".." in Path(clean).parts:
            raise ValueError(f"sleek._cas: unsafe modal relative path {rel_path!r}")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def _is_mounted(self) -> bool:
        return self.mount_path.is_dir()

    def exists(self, rel_path: str) -> bool:
        if self._is_mounted():
            return (self.mount_path / self._remote_rel(rel_path)).is_file()
        return self.get(rel_path) is not None

    def get(self, rel_path: str) -> bytes | None:
        remote_rel = self._remote_rel(rel_path)
        if self._is_mounted():
            p = self.mount_path / remote_rel
            return p.read_bytes() if p.is_file() else None
        modal_bin = shutil.which("modal")
        if not modal_bin:
            raise RuntimeError(
                f"Modal Volume {self.volume_name!r} is not mounted at {self.mount_path} "
                "and `modal` CLI is not installed"
            )
        import tempfile

        with tempfile.TemporaryDirectory(prefix="sleek_cas_mget_") as td:
            dst = Path(td) / Path(remote_rel).name
            proc = subprocess.run(
                [modal_bin, "volume", "get", "--force", self.volume_name, remote_rel, str(dst)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0 or not dst.is_file():
                return None
            return dst.read_bytes()

    def put(self, rel_path: str, data: bytes) -> None:
        remote_rel = self._remote_rel(rel_path)
        if self._is_mounted():
            _atomic_write_bytes(self.mount_path / remote_rel, data)
            return
        modal_bin = shutil.which("modal")
        if not modal_bin:
            raise RuntimeError(
                f"Modal Volume {self.volume_name!r} is not mounted at {self.mount_path} "
                "and `modal` CLI is not installed"
            )
        import tempfile

        with tempfile.TemporaryDirectory(prefix="sleek_cas_mput_") as td:
            src = Path(td) / Path(remote_rel).name
            src.write_bytes(data)
            proc = subprocess.run(
                [modal_bin, "volume", "put", "--force", self.volume_name, str(src), remote_rel],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"modal volume put failed for {remote_rel}: {proc.stderr or proc.stdout}")

    def list_keys(self, prefix: str = "") -> list[str]:
        if self._is_mounted():
            sub = self.mount_path / (self._remote_rel(prefix) if prefix else self.prefix)
            if not sub.is_dir():
                return []
            base = self.mount_path / self.prefix if self.prefix else self.mount_path
            return sorted(p.relative_to(base).as_posix() for p in sub.rglob("*") if p.is_file())
        return []


class HttpS3Tier:
    """Zero-dependency HTTP / S3-compatible CAS tier built on stdlib ``urllib.request``."""

    def __init__(
        self,
        base_url: str,
        *,
        bearer_token: str | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError(f"HttpS3Tier requires http:// or https:// base_url, got {base_url!r}")
        self.bearer_token = bearer_token if bearer_token is not None else (os.environ.get("SLEEK_CAS_TOKEN") or None)
        self.timeout_s = float(timeout_s)
        self.name = self.base_url

    def _url(self, rel_path: str) -> str:
        clean = rel_path.lstrip("/")
        if "\x00" in clean or "\\" in clean or ".." in Path(clean).parts:
            raise ValueError(f"sleek._cas: unsafe remote relative path {rel_path!r}")
        return f"{self.base_url}/{urllib.parse.quote(clean, safe='/')}"

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.bearer_token}"} if self.bearer_token else {}

    def exists(self, rel_path: str) -> bool:
        req = urllib.request.Request(self._url(rel_path), method="HEAD", headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return 200 <= int(resp.status) < 300
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    def get(self, rel_path: str) -> bytes | None:
        req = urllib.request.Request(self._url(rel_path), method="GET", headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                if int(resp.status) == 404:
                    return None
                return bytes(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def put(self, rel_path: str, data: bytes) -> None:
        hdrs = self._headers()
        hdrs["Content-Type"] = "application/octet-stream"
        req = urllib.request.Request(self._url(rel_path), data=data, method="PUT", headers=hdrs)
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            if not (200 <= int(resp.status) < 300):
                raise RuntimeError(f"HTTP PUT {rel_path} failed with status {resp.status}")

    def list_keys(self, prefix: str = "") -> list[str]:
        return []


def tier_from_uri(uri: str) -> RemoteTier:
    """Construct a :class:`RemoteTier` from ``file://``, ``modal://``, ``http(s)://``, or ``s3://`` URI."""
    raw = str(uri).strip()
    if raw.startswith("file://"):
        return LocalDirTier(raw[len("file://") :])
    if raw.startswith("modal://"):
        rest = raw[len("modal://") :].strip("/")
        parts = rest.split("/", 1)
        vol = parts[0]
        pfx = parts[1] if len(parts) > 1 else "cas"
        return ModalVolumeTier(vol, prefix=pfx)
    if raw.startswith(("http://", "https://")):
        return HttpS3Tier(raw)
    if raw.startswith("s3://"):
        endpoint = os.environ.get("SLEEK_CAS_S3_ENDPOINT", "").strip().rstrip("/")
        if not endpoint:
            raise ValueError(
                f"s3:// CAS URI ({raw!r}) requires SLEEK_CAS_S3_ENDPOINT (HTTP/S3-compatible gateway URL) "
                "because sleek._cas has zero boto3 dependency"
            )
        rest = raw[len("s3://") :].strip("/")
        return HttpS3Tier(f"{endpoint}/{rest}")
    # Treat bare filesystem path as LocalDirTier.
    return LocalDirTier(raw)


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def push_to_tier(
    store: CasStore,
    tier: RemoteTier,
    *,
    l1_keys: Iterable[str] | None = None,
    l2_keys: Iterable[str] | None = None,
    target: str | None = None,
    record_path: str | Path | None = None,
) -> dict[str, Any]:
    """Push a closed set of blobs, L2 entries, and L1 entries to ``tier`` (skips existing blobs)."""
    sel_l1, sel_l2, sel_blobs = store.closure_keys(
        l1_keys=l1_keys, l2_keys=l2_keys, target=target, record_path=record_path
    )
    uploaded_blobs = 0
    skipped_blobs = 0
    for sha in sel_blobs:
        rel = f"blobs/{sha[:2]}/{sha}"
        if tier.exists(rel):
            skipped_blobs += 1
            continue
        raw = store.blob_path(sha).read_bytes()
        tier.put(rel, raw)
        uploaded_blobs += 1
    for k2 in sel_l2:
        rel = f"l2/{k2[:2]}/{k2}.json"
        tier.put(rel, store.l2_path(k2).read_bytes())
    for lk in sel_l1:
        rel = f"l1/{lk[:2]}/{lk}.json"
        tier.put(rel, store.l1_path(lk).read_bytes())
    return {
        "tier": tier.name,
        "l1_pushed": len(sel_l1),
        "l2_pushed": len(sel_l2),
        "blobs_uploaded": uploaded_blobs,
        "blobs_skipped": skipped_blobs,
    }


def pull_from_tier(
    store: CasStore,
    tier: RemoteTier,
    *,
    l1_keys: Iterable[str] | None = None,
    l2_keys: Iterable[str] | None = None,
    record_path: str | Path | None = None,
    verify_sha256: bool = True,
) -> dict[str, Any]:
    """Pull requested L1/L2 entries and their blobs from ``tier`` into ``store`` with SHA-256 & safety checks."""
    import json

    from ._store import CAS_L1_SCHEMA, CAS_L2_SCHEMA, _validate_safe_segment

    want_l1: set[str] = {_validate_safe_segment(k, "logical_key") for k in (l1_keys or ())}
    want_l2: set[str] = {_validate_safe_segment(k, "l2_key") for k in (l2_keys or ())}
    if record_path is not None:
        for line in Path(record_path).read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            if rec.get("logical_key"):
                want_l1.add(_validate_safe_segment(str(rec["logical_key"]), "logical_key"))
            if rec.get("l2_key"):
                want_l2.add(_validate_safe_segment(str(rec["l2_key"]), "l2_key"))
    if not want_l1 and not want_l2:
        for rel in tier.list_keys("l1"):
            if rel.endswith(".json"):
                want_l1.add(_validate_safe_segment(Path(rel).stem, "logical_key"))
        for rel in tier.list_keys("l2"):
            if rel.endswith(".json"):
                want_l2.add(_validate_safe_segment(Path(rel).stem, "l2_key"))

    staged_l1: dict[str, tuple[str, bytes]] = {}
    missing: list[str] = []

    for lk in sorted(want_l1):
        rel = f"l1/{lk[:2]}/{lk}.json"
        raw = tier.get(rel)
        if raw is None:
            missing.append(rel)
            continue
        doc = json.loads(raw.decode("utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != CAS_L1_SCHEMA:
            raise RuntimeError(f"sleek._cas: invalid L1 schema pulled for {rel} from {tier.name}")
        if str(doc.get("logical_key", "")) != lk:
            raise RuntimeError(f"sleek._cas: L1 logical_key mismatch in {rel} from {tier.name}")
        ref_l2 = doc.get("l2_key")
        if not isinstance(ref_l2, str):
            raise RuntimeError(f"sleek._cas: missing l2_key in L1 entry {rel} from {tier.name}")
        safe_l2 = _validate_safe_segment(ref_l2, "l2_key")
        want_l2.add(safe_l2)
        staged_l1[lk] = (safe_l2, raw)

    staged_l2: list[tuple[str, list[str], bytes]] = []
    staged_blobs: dict[str, bytes] = {}
    missing_l2_blobs: set[str] = set()

    for k2 in sorted(want_l2):
        rel = f"l2/{k2[:2]}/{k2}.json"
        raw = tier.get(rel)
        if raw is None:
            missing.append(rel)
            continue
        doc = json.loads(raw.decode("utf-8"))
        if not isinstance(doc, dict) or doc.get("schema") != CAS_L2_SCHEMA:
            raise RuntimeError(f"sleek._cas: invalid L2 schema pulled for {rel} from {tier.name}")
        if str(doc.get("l2_key", "")) != k2:
            raise RuntimeError(f"sleek._cas: L2 l2_key mismatch in {rel} from {tier.name}")
        sb = doc.get("stack_bytes")
        if not (isinstance(sb, int) and not isinstance(sb, bool)):
            raise RuntimeError(f"sleek._cas: invalid stack_bytes in L2 entry {rel} from {tier.name}")
        blobs = doc.get("blobs")
        if not isinstance(blobs, dict):
            raise RuntimeError(f"sleek._cas: invalid blobs mapping in L2 entry {rel} from {tier.name}")
        entry_ok = True
        need_shas: list[str] = []
        for sha in blobs.values():
            if not isinstance(sha, str):
                raise RuntimeError(f"sleek._cas: non-string blob digest in L2 entry {rel} from {tier.name}")
            s = sha.lower()
            store.blob_path(s)  # validates exact 64-hex + containment
            need_shas.append(s)
            if s in staged_blobs or store.has_blob(s):
                continue
            brel = f"blobs/{s[:2]}/{s}"
            braw = tier.get(brel)
            if braw is None:
                missing.append(brel)
                missing_l2_blobs.add(k2)
                entry_ok = False
                continue
            if verify_sha256 and _sha256_hex(braw) != s:
                raise RuntimeError(f"sleek._cas: SHA-256 verification failed pulling {brel} from {tier.name}")
            staged_blobs[s] = braw
        if entry_ok and k2 not in missing_l2_blobs:
            staged_l2.append((k2, need_shas, raw))

    pulled_blobs = 0
    pulled_l2 = 0
    pulled_l1 = 0
    complete_l2: set[str] = set()
    # Hold _gc_lock() across ALL blob writes and L2/L1 JSON commits so gc() cannot sweep newly pulled blobs.
    with store._gc_lock():
        for s, braw in staged_blobs.items():
            dst_blob = store.blob_path(s)
            if not dst_blob.is_file():
                _atomic_write_bytes(dst_blob, braw)
                pulled_blobs += 1
        for k2, need_shas, raw in staged_l2:
            if all(store.has_blob(s) for s in need_shas):
                _atomic_write_bytes(store.l2_path(k2), raw)
                complete_l2.add(k2)
                pulled_l2 += 1
        for lk, (ref_l2, raw) in staged_l1.items():
            if ref_l2 in complete_l2:
                _atomic_write_bytes(store.l1_path(lk), raw)
                pulled_l1 += 1

    return {
        "tier": tier.name,
        "l1_pulled": pulled_l1,
        "l2_pulled": pulled_l2,
        "blobs_pulled": pulled_blobs,
        "missing": missing,
    }
