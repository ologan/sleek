# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cross-target CPU verification workflow (``sleek verify --local sm_120a --remote sm_100f``).

Cross-compiles both targets on CPU, runs static PTX port comparison via ``sleek_ptx``,
checks strict non-``bool`` zero-spill invariants, runs an optional local desk-check hook,
and caches verdicts in ``VerdictCache`` so unchanged runs skip redundant work.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .preflight import VerdictCache
from .runner import KernelVerdict, Verdict


def _is_non_bool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


@dataclass(frozen=True)
class CrossTargetVerifyResult:
    """Structured result of ``verify_cross_target``."""

    program: str
    local_target: str
    remote_target: str
    ok: bool
    cache_hit: bool
    cache_key: str
    local_min_target: str
    remote_min_target: str
    local_stack_bytes: int | None
    remote_stack_bytes: int | None
    local_fence_lint: str
    remote_fence_lint: str
    port_diff: dict[str, Any]
    desk_check_ok: bool | None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "program": self.program,
            "local_target": self.local_target,
            "remote_target": self.remote_target,
            "ok": self.ok,
            "cache_hit": self.cache_hit,
            "cache_key": self.cache_key,
            "local_min_target": self.local_min_target,
            "remote_min_target": self.remote_min_target,
            "local_stack_bytes": self.local_stack_bytes,
            "remote_stack_bytes": self.remote_stack_bytes,
            "local_fence_lint": self.local_fence_lint,
            "remote_fence_lint": self.remote_fence_lint,
            "port_diff": dict(self.port_diff),
            "desk_check_ok": self.desk_check_ok,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


def _read_ptx_for_artifact(art: Any) -> str:
    ptx_text = getattr(art, "ptx_text", None)
    if isinstance(ptx_text, str) and ptx_text:
        return ptx_text
    ptx_path = getattr(art, "ptx_path", None)
    if ptx_path is not None and Path(ptx_path).is_file():
        return Path(ptx_path).read_text(encoding="utf-8", errors="replace")
    so_path = getattr(art, "so_path", None)
    if so_path is not None and Path(so_path).is_file():
        from sleek_ptx import extract_ptx

        text = extract_ptx(Path(so_path))
        if not text or not text.strip():
            raise RuntimeError(f"extract_ptx returned empty PTX for {so_path}")
        return text
    raise RuntimeError(f"No PTX source available for artifact {getattr(art, 'name', art)!r}")


def _compute_port_diff(local_ptx: str, remote_ptx: str) -> dict[str, Any]:
    from sleek_ptx import classify_ptx_target, fingerprint_text, lint_text, pdl_lint_text, verdict

    local_cls = classify_ptx_target(local_ptx) if local_ptx else {"min_target": "", "features": []}
    remote_cls = classify_ptx_target(remote_ptx) if remote_ptx else {"min_target": "", "features": []}
    local_feats = sorted(set(local_cls.get("features") or ()))
    remote_feats = sorted(set(remote_cls.get("features") or ()))
    added_feats = sorted(set(remote_feats) - set(local_feats))
    dropped_feats = sorted(set(local_feats) - set(remote_feats))
    local_lint = str(verdict(lint_text(local_ptx))) if local_ptx else "no_ptx"
    remote_lint = str(verdict(lint_text(remote_ptx))) if remote_ptx else "no_ptx"
    local_pdl = str(pdl_lint_text(local_ptx).get("verdict", "inactive")) if local_ptx else "no_ptx"
    remote_pdl = str(pdl_lint_text(remote_ptx).get("verdict", "inactive")) if remote_ptx else "no_ptx"

    # Structural fingerprint comparison (register-erased).
    _, local_norm_raw, _ = fingerprint_text(local_ptx) if local_ptx else ({}, None, None)
    _, remote_norm_raw, _ = fingerprint_text(remote_ptx) if remote_ptx else ({}, None, None)
    local_norm = str(local_norm_raw or "")
    remote_norm = str(remote_norm_raw or "")
    return {
        "local_features": local_feats,
        "remote_features": remote_feats,
        "added_features": added_feats,
        "dropped_features": dropped_feats,
        "local_norm": local_norm,
        "remote_norm": remote_norm,
        "ptx_changed": bool(local_norm and remote_norm and local_norm != remote_norm),
        "local_min_target": str(local_cls.get("min_target", "")),
        "remote_min_target": str(remote_cls.get("min_target", "")),
        "local_fence_lint": local_lint,
        "remote_fence_lint": remote_lint,
        "local_pdl_lint": local_pdl,
        "remote_pdl_lint": remote_pdl,
    }


def verify_cross_target(
    prog_or_name: Any,
    *,
    local_target: str = "sm_120a",
    remote_target: str = "sm_100f",
    dims: dict[str, int] | None = None,
    scalars: dict[str, int | float] | None = None,
    pins: dict[str, Any] | None = None,
    catalog: str | Path | None = None,
    cache_dir: str | Path | None = None,
    verdict_cache_dir: str | Path | None = None,
    use_verdict_cache: bool = True,
    allow_spill: bool = False,
    max_stack_bytes: int = 0,
    compile_fn: Callable[[Any, str], Any] | None = None,
    local_desk_check: Callable[[Any, Any], bool | dict[str, Any]] | None = None,
) -> CrossTargetVerifyResult:
    """Cross-compile ``local_target`` and ``remote_target`` on CPU, diff PTX port, and cache verdict."""
    if compile_fn is not None:
        local_art = compile_fn(prog_or_name, local_target)
        remote_art = compile_fn(prog_or_name, remote_target)
    else:
        from .aot_cache import compile_program_aot

        local_art = compile_program_aot(
            prog_or_name,
            target=local_target,
            pins=pins,
            cache_dir=cache_dir,
            catalog=catalog,
            allow_spill=allow_spill,
        )
        remote_art = compile_program_aot(
            prog_or_name,
            target=remote_target,
            pins=pins,
            cache_dir=cache_dir,
            catalog=catalog,
            allow_spill=allow_spill,
        )

    pname = str(getattr(local_art, "name", None) or (prog_or_name if isinstance(prog_or_name, str) else getattr(prog_or_name, "name", "program")))
    local_so = Path(getattr(local_art, "so_path", "")) if getattr(local_art, "so_path", None) else Path("/nonexistent")
    remote_so = Path(getattr(remote_art, "so_path", "")) if getattr(remote_art, "so_path", None) else Path("/nonexistent")
    local_ptx = _read_ptx_for_artifact(local_art)
    remote_ptx = _read_ptx_for_artifact(remote_art)

    if isinstance(max_stack_bytes, bool) or not _is_non_bool_int(max_stack_bytes) or int(max_stack_bytes) < 0:
        raise ValueError(f"max_stack_bytes must be a non-negative non-bool int, got {max_stack_bytes!r}")
    local_sha = hashlib.sha256(local_so.read_bytes()).hexdigest()[:16] if local_so.is_file() else "missing"
    remote_sha = hashlib.sha256(remote_so.read_bytes()).hexdigest()[:16] if remote_so.is_file() else "missing"
    dc_id = f"{getattr(local_desk_check, '__module__', '')}.{getattr(local_desk_check, '__qualname__', '')}" if local_desk_check is not None else "none"
    local_norm = str(getattr(local_art, "ptx_norm", "") or hashlib.sha256(local_ptx.encode("utf-8")).hexdigest()[:16])
    remote_norm = str(getattr(remote_art, "ptx_norm", "") or hashlib.sha256(remote_ptx.encode("utf-8")).hexdigest()[:16])
    input_dig = hashlib.sha256(
        f"{local_target}:{local_norm}:{local_so.name}:{local_sha}:allow_spill={bool(allow_spill)}:max_sb={int(max_stack_bytes)}:dc={dc_id}".encode("utf-8")
    ).hexdigest()[:16]
    exp_dig = hashlib.sha256(f"{remote_target}:{remote_norm}:{remote_so.name}:{remote_sha}".encode("utf-8")).hexdigest()[:16]

    vcache = VerdictCache(verdict_cache_dir) if use_verdict_cache else None
    cache_key = VerdictCache.make_key(
        so_path=remote_so,
        ptx_norm=f"{local_norm}:{remote_norm}",
        dims=dims or {},
        scalars=scalars,
        backend="verify-port",
        target=f"{local_target}->{remote_target}",
        input_mode="static",
        reps=1,
        input_digest=input_dig,
        expected_digest=exp_dig,
    )
    if vcache is not None:
        cached_v = vcache.lookup(cache_key)
        if cached_v is not None and cached_v.kernels:
            kv = cached_v.kernels[0]
            try:
                pdiff = json.loads(kv.error) if kv.error.startswith("{") else {}
            except json.JSONDecodeError:
                pdiff = {}
            return CrossTargetVerifyResult(
                program=pname,
                local_target=local_target,
                remote_target=remote_target,
                ok=True,
                cache_hit=True,
                cache_key=cache_key,
                local_min_target=str(pdiff.get("local_min_target", "")),
                remote_min_target=str(pdiff.get("remote_min_target", "")),
                local_stack_bytes=getattr(local_art, "stack_bytes", None),
                remote_stack_bytes=getattr(remote_art, "stack_bytes", None),
                local_fence_lint=str(pdiff.get("local_fence_lint", "pass")),
                remote_fence_lint=str(pdiff.get("remote_fence_lint", "pass")),
                port_diff=pdiff,
                desk_check_ok=True if local_desk_check is not None else None,
            )

    errors: list[str] = []
    warnings: list[str] = []

    l_sb = getattr(local_art, "stack_bytes", None)
    r_sb = getattr(remote_art, "stack_bytes", None)
    for label, sb in ((local_target, l_sb), (remote_target, r_sb)):
        if (not allow_spill) and ((not _is_non_bool_int(sb)) or int(sb) > int(max_stack_bytes)):
            errors.append(f"{label} stack spill violation: stack_bytes={sb!r} (expected strict non-bool int <= {max_stack_bytes})")

    pdiff = _compute_port_diff(local_ptx, remote_ptx)
    if pdiff["local_fence_lint"] not in ("pass", "vacuous"):
        errors.append(f"{local_target} fence lint verdict is {pdiff['local_fence_lint']!r}")
    if pdiff["remote_fence_lint"] not in ("pass", "vacuous"):
        errors.append(f"{remote_target} fence lint verdict is {pdiff['remote_fence_lint']!r}")
    if pdiff["local_pdl_lint"] not in ("pass", "inactive"):
        errors.append(f"{local_target} PDL lint verdict is {pdiff['local_pdl_lint']!r}")
    if pdiff["remote_pdl_lint"] not in ("pass", "inactive"):
        errors.append(f"{remote_target} PDL lint verdict is {pdiff['remote_pdl_lint']!r}")

    desk_ok: bool | None = None
    if local_desk_check is not None:
        raw_dc = local_desk_check(local_art, remote_art)
        if isinstance(raw_dc, dict):
            desk_ok = bool(raw_dc.get("ok", False))
            if not desk_ok:
                errors.append(str(raw_dc.get("error", "local desk check failed")))
        else:
            desk_ok = bool(raw_dc)
            if not desk_ok:
                errors.append("local desk check failed")

    ok = len(errors) == 0
    if ok and vcache is not None:
        kv = KernelVerdict(
            name=pname,
            status="ok",
            plan_hash=str(getattr(remote_art, "plan_hash", "")),
            digest=f"{local_norm}:{remote_norm}",
            all_finite=True,
            median_us=None,
            iqr_us=None,
            noise_pct=None,
            regs=int(getattr(remote_art, "regs", 0) or 0),
            lmem_bytes=int(r_sb) if _is_non_bool_int(r_sb) else 0,
            smem_bytes=0,
            error=json.dumps(pdiff, sort_keys=True),
            oracle_checked=(local_desk_check is not None),
            oracle_pass=desk_ok,
        )
        vcache.store(
            cache_key,
            Verdict(
                bundle_id=cache_key,
                target=f"{local_target}->{remote_target}",
                status="ok",
                hardware=None,
                stages_s={},
                kernels=(kv,),
            ),
        )

    return CrossTargetVerifyResult(
        program=pname,
        local_target=local_target,
        remote_target=remote_target,
        ok=ok,
        cache_hit=False,
        cache_key=cache_key,
        local_min_target=str(pdiff["local_min_target"]),
        remote_min_target=str(pdiff["remote_min_target"]),
        local_stack_bytes=l_sb,
        remote_stack_bytes=r_sb,
        local_fence_lint=str(pdiff["local_fence_lint"]),
        remote_fence_lint=str(pdiff["remote_fence_lint"]),
        port_diff=pdiff,
        desk_check_ok=desk_ok,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


__all__ = [
    "CrossTargetVerifyResult",
    "verify_cross_target",
]
