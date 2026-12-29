# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Configuration loader for ``[tool.sleek.lint]`` in ``pyproject.toml`` (ignores ``[tool.ruff]``)."""
from __future__ import annotations

import hashlib
import json
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._rules import PROFILES

DEFAULT_EXCLUDES: tuple[str, ...] = (
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    "venv",
    "node_modules",
    "build",
    "dist",
    "_dsl_data",
    "target",
)

DEFAULT_SPDX_HEADER = (
    "# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.\n"
    "# SPDX-License-Identifier: BSD-3-Clause\n"
)


@dataclass(frozen=True)
class LintConfig:
    """Resolved lint configuration loaded from ``[tool.sleek.lint]`` plus CLI overrides."""

    root_dir: Path = field(default_factory=Path.cwd)
    config_path: Path | None = None
    profile: str = "user"
    select: tuple[str, ...] = ()
    ignore: tuple[str, ...] = ()
    per_file_ignores: tuple[tuple[str, tuple[str, ...]], ...] = ()
    exclude: tuple[str, ...] = DEFAULT_EXCLUDES
    max_stack: int = 0
    target: str = ""
    strict: bool = False
    pdl_entry_wait: bool = False
    pdl_expected: bool = False
    anti_hack: bool = False
    core_root: str = ""
    dsl_root: str = ""
    layers: tuple[tuple[str, int], ...] = ()
    acyclic_layers: tuple[int, ...] = (3, 4)
    symbol_to_pkg: tuple[tuple[str, str], ...] = ()
    core_internal_layers: tuple[tuple[str, int], ...] = ()
    raw_ptx_allowlist: tuple[str, ...] = ()
    inline_ptx_allowlist: tuple[str, ...] = ()
    testing_files: tuple[str, ...] = ()
    forbidden_lib_keywords: tuple[str, ...] = ()
    forbidden_lib_imports: tuple[str, ...] = ()
    forbidden_patterns: tuple[str, ...] = ()
    word_list_file: str = ""
    spdx_header: str = DEFAULT_SPDX_HEADER
    aot_export_prefixes: tuple[str, ...] = ()
    aot_spec_globs: tuple[str, ...] = ("*_spec.py", "*spec*.py")
    cache_dir: str = ""
    no_cache: bool = False

    def layers_map(self) -> dict[str, int]:
        return dict(self.layers)

    def symbol_map(self) -> dict[str, str]:
        return dict(self.symbol_to_pkg)

    def core_internal_map(self) -> dict[str, int]:
        return dict(self.core_internal_layers)

    def per_file_ignores_map(self) -> dict[str, tuple[str, ...]]:
        return dict(self.per_file_ignores)

    def cache_key_hash(self, tool_version: str) -> str:
        """Stable SHA-256 hash over config semantics, rule-affecting flags, and tool version."""
        word_sig = ""
        if self.word_list_file:
            wp = Path(self.word_list_file)
            if not wp.is_absolute():
                wp = self.root_dir / wp
            try:
                word_sig = hashlib.sha256(wp.read_bytes()).hexdigest()[:16]
            except OSError:
                word_sig = "missing"
        try:
            import sleek_ptx

            ptx_ver = str(getattr(sleek_ptx, "__version__", "unknown"))
        except Exception:
            ptx_ver = "unknown"
        payload = {
            "v": tool_version,
            "ptx_v": ptx_ver,
            "spdx_header": self.spdx_header,
            "root": str(self.root_dir),
            "profile": self.profile,
            "select": list(self.select),
            "ignore": list(self.ignore),
            "per_file_ignores": {k: list(vs) for k, vs in self.per_file_ignores},
            "exclude": list(self.exclude),
            "max_stack": self.max_stack,
            "target": self.target,
            "strict": self.strict,
            "pdl_entry_wait": self.pdl_entry_wait,
            "pdl_expected": self.pdl_expected,
            "anti_hack": self.anti_hack,
            "core_root": self.core_root,
            "dsl_root": self.dsl_root,
            "layers": sorted(self.layers),
            "acyclic_layers": sorted(self.acyclic_layers),
            "symbol_to_pkg": sorted(self.symbol_to_pkg),
            "core_internal_layers": sorted(self.core_internal_layers),
            "raw_ptx_allowlist": sorted(self.raw_ptx_allowlist),
            "inline_ptx_allowlist": sorted(self.inline_ptx_allowlist),
            "testing_files": sorted(self.testing_files),
            "forbidden_lib_keywords": sorted(self.forbidden_lib_keywords),
            "forbidden_lib_imports": sorted(self.forbidden_lib_imports),
            "forbidden_patterns": sorted(self.forbidden_patterns),
            "word_list_sig": word_sig,
            "aot_export_prefixes": sorted(self.aot_export_prefixes),
            "aot_spec_globs": sorted(self.aot_spec_globs),
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:24]


def discover_pyproject(start: Path) -> Path | None:
    """Walk upward from ``start`` looking for ``pyproject.toml``."""
    cur = start.resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        cand = parent / "pyproject.toml"
        if cand.is_file():
            return cand
    return None


def _as_str_tuple(val: Any, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    if val is None:
        return default
    if isinstance(val, str):
        return tuple(s.strip() for s in val.split(",") if s.strip())
    if isinstance(val, (list, tuple)):
        return tuple(str(x).strip() for x in val if str(x).strip())
    return default


def _as_int_map(val: Any) -> tuple[tuple[str, int], ...]:
    if not isinstance(val, dict):
        return ()
    return tuple(sorted((str(k), int(v)) for k, v in val.items()))


def load_config(
    *,
    config_path: str | Path | None = None,
    start_path: str | Path | None = None,
    profile: str | None = None,
    select: tuple[str, ...] | list[str] | None = None,
    ignore: tuple[str, ...] | list[str] | None = None,
    max_stack: int | None = None,
    target: str | None = None,
    strict: bool = False,
    pdl_entry_wait: bool = False,
    pdl_expected: bool = False,
    anti_hack: bool = False,
    cache_dir: str | None = None,
    no_cache: bool = False,
) -> LintConfig:
    """Load ``[tool.sleek.lint]`` from ``pyproject.toml`` (ignoring ``[tool.ruff]``) with CLI overrides."""
    pp: Path | None
    if config_path is not None:
        pp = Path(config_path).resolve()
        if not pp.is_file():
            raise FileNotFoundError(f"lint config file not found: {pp}")
    else:
        pp = discover_pyproject(Path(start_path or os.getcwd()))

    raw: dict[str, Any] = {}
    root_dir = Path(start_path or os.getcwd()).resolve()
    if root_dir.is_file():
        root_dir = root_dir.parent
    if pp is not None:
        root_dir = pp.parent
        data = tomllib.loads(pp.read_text(encoding="utf-8"))
        tool = data.get("tool")
        if isinstance(tool, dict) and isinstance(tool.get("sleek"), dict):
            lint_tbl = tool["sleek"].get("lint")
            if isinstance(lint_tbl, dict):
                raw = lint_tbl

    eff_profile = str(profile or raw.get("profile") or "user").strip().lower()
    if eff_profile not in PROFILES:
        raise ValueError(f"unknown lint profile {eff_profile!r} (expected one of {PROFILES})")

    eff_select = (
        tuple(s.strip().upper() for s in select if s.strip())
        if select
        else tuple(s.upper() for s in _as_str_tuple(raw.get("select")))
    )
    cfg_ignore = tuple(s.upper() for s in _as_str_tuple(raw.get("ignore")))
    cli_ignore = tuple(s.strip().upper() for s in ignore if s.strip()) if ignore else ()
    eff_ignore = tuple(dict.fromkeys((*cfg_ignore, *cli_ignore)))

    pfi_raw = raw.get("per-file-ignores") or raw.get("per_file_ignores") or {}
    pfi_items: list[tuple[str, tuple[str, ...]]] = []
    if isinstance(pfi_raw, dict):
        for pat, rules in pfi_raw.items():
            pfi_items.append((str(pat), tuple(r.upper() for r in _as_str_tuple(rules))))

    exc_raw = raw.get("exclude")
    excludes = _as_str_tuple(exc_raw, DEFAULT_EXCLUDES) if exc_raw is not None else DEFAULT_EXCLUDES

    sym_raw = raw.get("symbol-to-pkg") or raw.get("symbol_to_pkg") or {}
    sym_map = tuple(sorted((str(k), str(v)) for k, v in sym_raw.items())) if isinstance(sym_raw, dict) else ()

    acyc_raw = raw.get("acyclic-layers") or raw.get("acyclic_layers")
    acyclic = tuple(int(x) for x in acyc_raw) if isinstance(acyc_raw, list) else (3, 4)

    eff_max_stack = int(max_stack) if max_stack is not None else int(raw.get("max-stack", raw.get("max_stack", 0)))
    eff_cache_dir = str(cache_dir if cache_dir is not None else (raw.get("cache-dir") or raw.get("cache_dir") or ""))
    eff_spdx = str(raw.get("spdx-header") or raw.get("spdx_header") or DEFAULT_SPDX_HEADER)

    return LintConfig(
        root_dir=root_dir,
        config_path=pp,
        profile=eff_profile,
        select=eff_select,
        ignore=eff_ignore,
        per_file_ignores=tuple(pfi_items),
        exclude=excludes,
        max_stack=eff_max_stack,
        target=str(target if target is not None else (raw.get("target") or "")),
        strict=bool(strict or raw.get("strict", False)),
        pdl_entry_wait=bool(pdl_entry_wait or raw.get("pdl-entry-wait", raw.get("pdl_entry_wait", False))),
        pdl_expected=bool(pdl_expected or raw.get("pdl-expected", raw.get("pdl_expected", False))),
        anti_hack=bool(anti_hack or raw.get("anti-hack", raw.get("anti_hack", False))),
        core_root=str(raw.get("core-root") or raw.get("core_root") or ""),
        dsl_root=str(raw.get("dsl-root") or raw.get("dsl_root") or ""),
        layers=_as_int_map(raw.get("layers")),
        acyclic_layers=acyclic,
        symbol_to_pkg=sym_map,
        core_internal_layers=_as_int_map(raw.get("core-internal-layers") or raw.get("core_internal_layers")),
        raw_ptx_allowlist=_as_str_tuple(raw.get("raw-ptx-allowlist") or raw.get("raw_ptx_allowlist")),
        inline_ptx_allowlist=_as_str_tuple(raw.get("inline-ptx-allowlist") or raw.get("inline_ptx_allowlist")),
        testing_files=_as_str_tuple(raw.get("testing-files") or raw.get("testing_files")),
        forbidden_lib_keywords=_as_str_tuple(raw.get("forbidden-lib-keywords") or raw.get("forbidden_lib_keywords")),
        forbidden_lib_imports=_as_str_tuple(raw.get("forbidden-lib-imports") or raw.get("forbidden_lib_imports")),
        forbidden_patterns=_as_str_tuple(raw.get("forbidden-patterns") or raw.get("forbidden_patterns")),
        word_list_file=str(raw.get("word-list-file") or raw.get("word_list_file") or ""),
        spdx_header=eff_spdx,
        aot_export_prefixes=_as_str_tuple(raw.get("aot-export-prefixes") or raw.get("aot_export_prefixes")),
        aot_spec_globs=_as_str_tuple(raw.get("aot-spec-globs") or raw.get("aot_spec_globs"), ("*_spec.py", "*spec*.py")),
        cache_dir=eff_cache_dir,
        no_cache=bool(no_cache),
    )


def default_cache_dir(cfg: LintConfig) -> Path:
    """Resolve the lint disk cache directory (never hardcoded to a private path)."""
    if cfg.cache_dir:
        return Path(cfg.cache_dir)
    env_home = os.environ.get("SLEEK_HOME")
    if env_home:
        return Path(env_home) / "lint_cache"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "sleek" / "lint_cache"
    return Path.home() / ".cache" / "sleek" / "lint_cache"


__all__ = [
    "DEFAULT_EXCLUDES",
    "DEFAULT_SPDX_HEADER",
    "LintConfig",
    "default_cache_dir",
    "discover_pyproject",
    "load_config",
]
