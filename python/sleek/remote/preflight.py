# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-cost CPU preflight guardrails and content-addressed local ``VerdictCache`` for ``sleek.remote``.

Prevents wasted Modal GPU launches by catching local-memory spills, missing async fences,
GLIBC portability issues, and missing verification oracles on CPU before allocating a remote GPU,
and skips redundant remote runs when the compiled `.so`, inputs, oracle, and shape are unchanged.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sleek.dsl._core.paths import sleek_home
from sleek.dsl.inspect import inspect_artifact

from .bundle import Bundle, _is_safe_rel_path, check_glibc_max, verify_bundle_closure
from .runner import Verdict


class PreflightError(RuntimeError):
    """Raised on CPU before launching a GPU container when preflight checks fail."""


@dataclass(frozen=True)
class PreflightResult:
    """Structured result of zero-cost CPU preflight checks on a compiled ``AotArtifact``."""

    name: str
    target: str
    ok: bool
    regs: int | None
    stack_bytes: int | None
    fence_lint: str
    max_glibc: str
    has_oracle: bool
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "target": self.target,
            "ok": self.ok,
            "regs": self.regs,
            "stack_bytes": self.stack_bytes,
            "fence_lint": self.fence_lint,
            "max_glibc": self.max_glibc,
            "has_oracle": self.has_oracle,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


def preflight_artifact(
    art: Any,
    *,
    allow_spill: bool = False,
    allow_lint_fail: bool = False,
    require_oracle: bool = False,
    has_oracle: bool = True,
    max_stack_bytes: int = 0,
    raise_on_fail: bool = True,
) -> PreflightResult:
    """Run zero-cost CPU preflight checks on ``art`` before touching a local or Modal GPU."""
    eff_stack_limit = -1 if allow_spill else int(max_stack_bytes)
    rep = inspect_artifact(
        art.so_path,
        target=art.target,
        max_stack_bytes=eff_stack_limit,
        with_sass=False,
        lint_info=art.lint,
        ptx_norm=art.ptx_norm,
        ptx_bag=art.ptx_bag,
    )
    errors = list(rep.errors)
    warnings = list(rep.warnings)
    if allow_lint_fail:
        errors = [e for e in errors if "fence_lint" not in e]
    # Use cached artifact stack_bytes if cuobjdump wasn't re-run or matches
    regs = rep.regs if rep.regs is not None else getattr(art, "regs", None)
    stack_bytes = rep.stack_bytes if rep.stack_bytes is not None else getattr(art, "stack_bytes", None)
    if not allow_spill:
        if not _is_non_bool_int(stack_bytes):
            msg = f"stack_bytes must be a strict non-bool int, got {stack_bytes!r}"
            if not any("stack_bytes" in e for e in errors):
                errors.append(msg)
        elif int(stack_bytes) > max_stack_bytes:
            msg = (
                f"local-memory stack spill detected: STACK={stack_bytes} B > limit {max_stack_bytes} B "
                "(inspect register pressure or pass --allow-spill)"
            )
            if not any("stack spill" in e for e in errors):
                errors.append(msg)
    if require_oracle and not has_oracle:
        errors.append(
            f"verify requires an oracle for {art.name!r}, but no expected outputs were produced on CPU "
            "(pass oracle_fn=... or use a supported Sleek kernel/AttentionVariant)"
        )
    res = PreflightResult(
        name=art.name,
        target=art.target,
        ok=(len(errors) == 0),
        regs=regs,
        stack_bytes=stack_bytes,
        fence_lint=rep.fence_lint,
        max_glibc=rep.max_glibc or getattr(art, "max_glibc", ""),
        has_oracle=has_oracle,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )
    if raise_on_fail and not res.ok:
        detail = "\n  - ".join(res.errors)
        raise PreflightError(f"CPU preflight blocked GPU launch for {art.name} ({art.target}):\n  - {detail}")
    return res


def default_verdict_cache_dir() -> Path:
    """Default per-user verdict cache directory under ``$SLEEK_HOME/cache/verdicts/``."""
    return Path(sleek_home()) / "cache" / "verdicts"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:24]


class VerdictCache:
    """Content-addressed local cache of verified remote/local GPU ``Verdict`` results.

    Keyed on the compiled `.so` hash, PTX norm, input & expected oracle digests, dims, scalars,
    backend, target, input mode, and repetition count so edits to host code, PTX, inputs, or
    oracles always invalidate stale entries.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self.root = Path(cache_dir) if cache_dir is not None else default_verdict_cache_dir()

    @staticmethod
    def make_key(
        *,
        so_path: str | Path,
        ptx_norm: str,
        dims: dict[str, int],
        scalars: dict[str, int | float] | None,
        backend: str,
        target: str,
        input_mode: str,
        reps: int,
        input_digest: str = "",
        expected_digest: str = "",
    ) -> str:
        so_p = Path(so_path)
        so_hash = _file_sha256(so_p) if so_p.is_file() else "missing"
        payload = json.dumps(
            {
                "v": 1,
                "so": so_hash,
                "ptx": ptx_norm,
                "in": input_digest,
                "exp": expected_digest,
                "dims": {k: int(v) for k, v in sorted((dims or {}).items())},
                "scalars": {k: scalars[k] for k in sorted((scalars or {}).keys())},
                "backend": backend,
                "target": target,
                "mode": input_mode,
                "reps": int(reps),
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _entry_path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def lookup(self, key: str) -> Verdict | None:
        p = self._entry_path(key)
        if not p.is_file():
            return None
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            v = Verdict.from_dict(data)
            if v.status != "ok":
                return None
            return v
        except Exception:
            return None

    def store(self, key: str, verdict: Verdict) -> Path | None:
        if verdict.status != "ok":
            return None
        self.root.mkdir(parents=True, exist_ok=True)
        dst = self._entry_path(key)
        tmp = self.root / f"{key}.json.tmp.{os.getpid()}"
        tmp.write_text(json.dumps(verdict.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, dst)
        return dst

    def clear(self) -> int:
        if not self.root.is_dir():
            return 0
        removed = 0
        for p in self.root.glob("*.json"):
            p.unlink(missing_ok=True)
            removed += 1
        return removed


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_blocked_compiler_bin(name: str) -> bool:
    low = name.lower()
    return low in ("ptxas", "nvcc") or low.startswith(("ptxas.", "ptxas-", "nvcc.", "nvcc-"))


def build_ptxas_stripped_path(path_env: str | None = None) -> tuple[str, Path | None]:
    """Return ``(clean_path, temp_dir)`` with every ``ptxas*`` and ``nvcc*`` binary removed from ``PATH``."""
    raw = os.environ.get("PATH", "") if path_env is None else str(path_env)
    if not raw:
        return "", None
    temp_root: Path | None = None
    out_dirs: list[str] = []
    for idx, entry in enumerate(raw.split(os.pathsep)):
        if not entry:
            continue
        d = Path(entry)
        if not d.is_dir():
            continue
        has_blocked = False
        try:
            for cand in d.iterdir():
                if _is_blocked_compiler_bin(cand.name):
                    has_blocked = True
                    break
        except OSError:
            continue
        if not has_blocked:
            out_dirs.append(entry)
            continue
        if temp_root is None:
            temp_root = Path(tempfile.mkdtemp(prefix="sleek-no-ptxas-"))
        mirror = temp_root / f"bin_{idx}"
        mirror.mkdir(parents=True, exist_ok=True)
        for cand in d.iterdir():
            if _is_blocked_compiler_bin(cand.name):
                continue
            dst = mirror / cand.name
            if not dst.exists() and not dst.is_symlink():
                try:
                    os.symlink(cand, dst)
                except OSError:
                    continue
        out_dirs.append(str(mirror))
    return os.pathsep.join(out_dirs), temp_root


@dataclass(frozen=True)
class ReplayResult:
    """Structured result of ``replay_bundle`` (``sleek remote preflight --replay``)."""

    bundle_id: str
    ok: bool
    closure_ok: bool
    ptxas_stripped: bool
    offline_env: dict[str, str]
    entrypoint_rc: int
    stdout: str
    stderr: str
    per_kernel: tuple[dict[str, Any], ...] = ()
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "bundle_id": self.bundle_id,
            "ok": self.ok,
            "closure_ok": self.closure_ok,
            "ptxas_stripped": self.ptxas_stripped,
            "offline_env": dict(self.offline_env),
            "entrypoint_rc": self.entrypoint_rc,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "per_kernel": list(self.per_kernel),
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


_DEFAULT_REPLAY_CHECK = (
    "import json, os, shutil, sys\n"
    "assert os.environ.get('SLEEK_AOT_OFFLINE') == '1'\n"
    "assert os.environ.get('SLEEK_PTX_OFFLINE') == '1'\n"
    "assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''\n"
    "assert shutil.which('ptxas') is None, 'ptxas leaked into replay PATH'\n"
    "bj = os.environ['SLEEK_BUNDLE_JSON']\n"
    "with open(bj, encoding='utf-8') as fh:\n"
    "    meta = json.load(fh)\n"
    "root = os.environ['SLEEK_REPLAY_DIR']\n"
    "for k in meta.get('kernels', []):\n"
    "    for f in ('so_rel', 'header_rel', 'manifest_rel'):\n"
    "        rel = k.get(f, '')\n"
    "        if rel:\n"
    "            assert os.path.isfile(os.path.join(root, rel)), f'missing {rel}'\n"
    "print(json.dumps({'replay': 'ok', 'isolated': bool(sys.flags.isolated), 'kernels': len(meta.get('kernels', []))}))\n"
)


def _extract_bundle_safe(archive_bytes: bytes, dest: Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:*") as tf:
        for member in tf.getmembers():
            nm = member.name.lstrip("./") if member.name.startswith("./") else member.name
            if not _is_safe_rel_path(nm):
                raise PreflightError(f"Unsafe tar member path in bundle: {member.name!r}")
            if member.issym() or member.islnk():
                raise PreflightError(f"Forbidden link member in bundle: {member.name!r}")
            target = (dest / nm).resolve()
            if not target.is_relative_to(dest.resolve()):
                raise PreflightError(f"Tar member escapes destination dir: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                fh = tf.extractfile(member)
                if fh is not None:
                    target.write_bytes(fh.read())


def _is_elf_file(path: Path) -> bool:
    try:
        return path.read_bytes()[:4] == b"\x7fELF"
    except OSError:
        return False


def replay_bundle(
    bundle_or_path: Bundle | str | Path | bytes,
    *,
    entrypoint: str | Path | None = None,
    entrypoint_args: Sequence[str] = (),
    allow_spill: bool = False,
    allow_lint_fail: bool = False,
    max_stack_bytes: int = 0,
    max_glibc: tuple[int, int] = (2, 39),
    timeout_s: float = 60.0,
    check_ptx_lint: bool = True,
    env_extra: dict[str, str] | None = None,
) -> ReplayResult:
    """Unpack ``bundle_or_path`` into a temp dir and replay under ``python -I`` offline air-gap."""
    if isinstance(bundle_or_path, Bundle):
        raw = bundle_or_path.archive_bytes
        bundle_id = bundle_or_path.bundle_id
    elif isinstance(bundle_or_path, (bytes, bytearray)):
        raw = bytes(bundle_or_path)
        bundle_id = hashlib.sha256(raw).hexdigest()
    else:
        raw = Path(bundle_or_path).read_bytes()
        bundle_id = hashlib.sha256(raw).hexdigest()

    closure = verify_bundle_closure(raw)
    errors = list(closure["errors"])
    warnings = list(closure["warnings"])
    per_kernel: list[dict[str, Any]] = []
    ptxas_tmp: Path | None = None

    with tempfile.TemporaryDirectory(prefix="sleek-replay-") as tmp_str:
        unpack_dir = Path(tmp_str)
        try:
            _extract_bundle_safe(raw, unpack_dir)
        except PreflightError as exc:
            errors.append(str(exc))
            return ReplayResult(
                bundle_id=bundle_id,
                ok=False,
                closure_ok=False,
                ptxas_stripped=False,
                offline_env={},
                entrypoint_rc=-1,
                stdout="",
                stderr="",
                errors=tuple(errors),
                warnings=tuple(warnings),
            )

        bj_path = unpack_dir / "bundle.json"
        meta: dict[str, Any] = json.loads(bj_path.read_text(encoding="utf-8")) if bj_path.is_file() else {}

        for kspec in meta.get("kernels", []):
            kname = str(kspec.get("name", "<unknown>"))
            k_errs: list[str] = []
            sb_val: Any = None
            man_rel = str(kspec.get("manifest_rel") or "")
            if man_rel and (unpack_dir / man_rel).is_file():
                kman = json.loads((unpack_dir / man_rel).read_text(encoding="utf-8"))
                res_obj = kman.get("resources") if isinstance(kman.get("resources"), dict) else {}
                sb_val = kman.get("stack_bytes", res_obj.get("stack_bytes"))
                if not allow_spill:
                    if not _is_non_bool_int(sb_val) or int(sb_val) > int(max_stack_bytes):
                        if isinstance(sb_val, bool):
                            k_errs.append(f"{kname}: stack_bytes must be int, not bool ({sb_val!r})")
                        elif not _is_non_bool_int(sb_val):
                            k_errs.append(f"{kname}: stack_bytes must be a strict non-bool int, got {sb_val!r}")
                        else:
                            k_errs.append(f"{kname}: stack spill {sb_val} B > limit {max_stack_bytes} B")

            so_rel = str(kspec.get("so_rel") or "")
            so_path = (unpack_dir / so_rel) if so_rel else None
            glibc_str = ""
            if so_path is not None and so_path.is_file() and _is_elf_file(so_path):
                try:
                    glibc_str = check_glibc_max(so_path, max_ver=max_glibc)
                except Exception as exc:
                    k_errs.append(f"{kname}: GLIBC check failed: {exc}")

            lint_verdict = "skipped"
            pdl_verdict = "skipped"
            if not man_rel or not (unpack_dir / man_rel).is_file():
                k_errs.append(f"{kname}: missing or empty manifest_rel ({man_rel!r})")
            if check_ptx_lint:
                # Check embedded lint metadata or sibling .ptx file if present.
                lm = kspec.get("lint") if isinstance(kspec.get("lint"), dict) else None
                if lm is not None:
                    lv = str(lm.get("lint", lm.get("kernel", ""))).lower()
                    if lv:
                        lint_verdict = lv
                    if lv != "pass" and not allow_lint_fail:
                        k_errs.append(f"{kname}: fence lint verdict is {lv!r} (expected 'pass')")
                ptx_candidates = []
                if so_path is not None:
                    ptx_candidates.extend(sorted(so_path.parent.glob("*.ptx")))
                if ptx_candidates:
                    from sleek_ptx import check_artifact

                    chk = check_artifact(path=ptx_candidates[0], max_stack=max_stack_bytes if not allow_spill else -1)
                    lint_verdict = str(chk.get("fence_lint", lint_verdict))
                    pdl_verdict = str(chk.get("pdl_lint", pdl_verdict))
                    if (not chk.get("ok", False)) and not allow_lint_fail:
                        k_errs.append(f"{kname}: sleek-ptx check failed ({chk.get('verdict')})")

            errors.extend(k_errs)
            per_kernel.append(
                {
                    "name": kname,
                    "stack_bytes": sb_val,
                    "max_glibc": glibc_str,
                    "fence_lint": lint_verdict,
                    "pdl_lint": pdl_verdict,
                    "ok": len(k_errs) == 0,
                    "errors": k_errs,
                }
            )

        clean_path, ptxas_tmp = build_ptxas_stripped_path(os.environ.get("PATH", ""))
        try:
            ptxas_stripped = shutil.which("ptxas", path=clean_path) is None
            iso_home = unpack_dir / "_isolated_home"
            iso_home.mkdir(parents=True, exist_ok=True)
            _protected_env = frozenset({
                "SLEEK_AOT_OFFLINE",
                "SLEEK_PTX_OFFLINE",
                "SLEEK_PTXAS_GUARD",
                "SLEEK_REPLAY_DIR",
                "SLEEK_BUNDLE_JSON",
                "SLEEK_HOME",
                "SLEEK_CACHE_DIR",
                "SLEEK_AOT_CACHE_DIR",
                "SLEEK_OFFLINE_INDEX",
                "SLEEK_PTX_CUBIN_CACHE",
                "SLEEK_CAS_DIR",
                "XDG_CACHE_HOME",
                "CUDA_HOME",
                "CUDA_PATH",
                "CUDA_VISIBLE_DEVICES",
                "HOME",
                "PATH",
                "LD_PRELOAD",
                "LD_LIBRARY_PATH",
            })
            offline_env = {
                "SLEEK_AOT_OFFLINE": "1",
                "SLEEK_PTX_OFFLINE": "1",
                "SLEEK_PTXAS_GUARD": "1",
                "SLEEK_HOME": str(iso_home),
                "SLEEK_CACHE_DIR": str(iso_home / "cache"),
                "SLEEK_PTX_CUBIN_CACHE": str(iso_home / "ptx_cubins"),
                "SLEEK_CAS_DIR": str(iso_home / "cas"),
                "HOME": str(iso_home),
                "CUDA_VISIBLE_DEVICES": "",
                "SLEEK_REPLAY_DIR": str(unpack_dir),
                "SLEEK_BUNDLE_JSON": str(bj_path),
                "PATH": clean_path,
            }
            if env_extra:
                for k, v in env_extra.items():
                    if k not in _protected_env:
                        offline_env[str(k)] = str(v)

            if entrypoint is None:
                cmd = [sys.executable, "-I", "-c", _DEFAULT_REPLAY_CHECK]
            else:
                ep_path = Path(entrypoint).resolve()
                if not ep_path.is_file():
                    errors.append(f"Replay entrypoint not found: {ep_path}")
                    return ReplayResult(
                        bundle_id=bundle_id,
                        ok=False,
                        closure_ok=bool(closure["ok"]),
                        ptxas_stripped=ptxas_stripped,
                        offline_env={k: offline_env[k] for k in ("SLEEK_AOT_OFFLINE", "SLEEK_PTX_OFFLINE", "CUDA_VISIBLE_DEVICES")},
                        entrypoint_rc=-1,
                        stdout="",
                        stderr="",
                        per_kernel=tuple(per_kernel),
                        warnings=tuple(warnings),
                        errors=tuple(errors),
                    )
                cmd = [sys.executable, "-I", str(ep_path), *list(entrypoint_args)]

            # Strip PYTHONPATH/PYTHONHOME and host cache/loader overrides explicitly in addition to `python -I`.
            _stripped_keys = frozenset({
                "LD_PRELOAD",
                "LD_LIBRARY_PATH",
                "SLEEK_HOME",
                "SLEEK_CACHE_DIR",
                "SLEEK_AOT_CACHE_DIR",
                "SLEEK_OFFLINE_INDEX",
                "SLEEK_PTX_CUBIN_CACHE",
                "SLEEK_CAS_DIR",
                "XDG_CACHE_HOME",
                "CUDA_HOME",
                "CUDA_PATH",
                "HOME",
            })
            sub_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("PYTHON") and k not in _stripped_keys
            }
            sub_env.update(offline_env)

            proc = subprocess.run(
                cmd,
                cwd=str(unpack_dir),
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=float(timeout_s),
                check=False,
            )
            if proc.returncode != 0:
                errors.append(f"Replay entrypoint exited with rc={proc.returncode}: {proc.stderr.strip()[:400]}")
            if not ptxas_stripped:
                errors.append("ptxas was still resolvable on PATH during replay")
            return ReplayResult(
                bundle_id=bundle_id,
                ok=(len(errors) == 0),
                closure_ok=bool(closure["ok"]),
                ptxas_stripped=ptxas_stripped,
                offline_env={
                    "SLEEK_AOT_OFFLINE": offline_env["SLEEK_AOT_OFFLINE"],
                    "SLEEK_PTX_OFFLINE": offline_env["SLEEK_PTX_OFFLINE"],
                    "CUDA_VISIBLE_DEVICES": offline_env["CUDA_VISIBLE_DEVICES"],
                },
                entrypoint_rc=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                per_kernel=tuple(per_kernel),
                warnings=tuple(warnings),
                errors=tuple(errors),
            )
        finally:
            if ptxas_tmp is not None:
                shutil.rmtree(ptxas_tmp, ignore_errors=True)


__all__ = [
    "PreflightError",
    "PreflightResult",
    "ReplayResult",
    "VerdictCache",
    "build_ptxas_stripped_path",
    "default_verdict_cache_dir",
    "preflight_artifact",
    "replay_bundle",
]
