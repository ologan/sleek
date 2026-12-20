#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Stamp a PEP 440 ``.dev<STAMP>`` pre-release version onto Sleek packaging manifests in CI.

Intended for ephemeral CI workspaces when building rolling ``dev`` wheels (never commits changes).
Updates:
  - ``pyproject.toml`` (PEP 440: ``X.Y.Z.dev<STAMP>``)
  - ``packages/sleek-ptx/pyproject.toml`` (PEP 440: ``X.Y.Z.dev<STAMP>``)
  - ``Cargo.toml`` (workspace package SemVer: ``X.Y.Z-dev.<STAMP>``, falling back to ``crates/sleek-native/Cargo.toml``)
  - ``python/sleek/__init__.py`` (``__version__ = "X.Y.Z.dev<STAMP>"``)
  - ``packages/sleek-ptx/src/sleek_ptx/__init__.py`` (``__version__ = "X.Y.Z.dev<STAMP>"``)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import re
import sys
from pathlib import Path

_VERSION_LINE = re.compile(r'^(version\s*=\s*")([0-9]+\.[0-9]+\.[0-9]+)([^"]*)("\s*)$', re.M)
_PY_DUNDER_VERSION_LINE = re.compile(r'^(__version__\s*=\s*")([0-9]+\.[0-9]+\.[0-9]+)([^"]*)("\s*)$', re.M)
_SLEEK_PTX_DEP = re.compile(r'("sleek-ptx>=)([0-9]+\.[0-9]+\.[0-9]+[^"]*)(")')
_STAMP_RE = re.compile(r"^[0-9]{1,20}$")


def _default_stamp() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d%H%M")


def _replace_version(path: Path, new_version: str, *, pattern: re.Pattern[str] = _VERSION_LINE) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    match = pattern.search(text)
    if not match:
        raise ValueError(f"Could not find version assignment in {path}")
    old_version = f"{match.group(2)}{match.group(3)}"
    updated = pattern.sub(rf"\g<1>{new_version}\g<4>", text, count=1)
    path.write_text(updated, encoding="utf-8")
    return old_version, new_version


def read_base_version(pyproject: Path) -> str:
    text = pyproject.read_text(encoding="utf-8")
    match = _VERSION_LINE.search(text)
    if not match:
        raise ValueError(f"Could not find base `version = \"X.Y.Z\"` in {pyproject}")
    return match.group(2)


def stamp_workspace(root: Path, *, stamp: str | None = None, bump_patch: bool = False) -> tuple[str, str]:
    """Stamp ``.dev<stamp>`` onto Python and Rust manifests under ``root``.

    Returns ``(pep440_version, cargo_semver_version)``.
    """
    st = stamp or _default_stamp()
    if not _STAMP_RE.match(st):
        raise ValueError(f"Dev stamp must be digits only (e.g. 202612162300), got {st!r}")

    py_root = root / "pyproject.toml"
    base = read_base_version(py_root)
    if bump_patch:
        major, minor, patch = (int(x) for x in base.split("."))
        base = f"{major}.{minor}.{patch + 1}"

    pep440 = f"{base}.dev{st}"
    semver = f"{base}-dev.{st}"

    targets: list[tuple[Path, str, re.Pattern[str]]] = [
        (py_root, pep440, _VERSION_LINE),
        (root / "packages" / "sleek-ptx" / "pyproject.toml", pep440, _VERSION_LINE),
        (root / "python" / "sleek" / "__init__.py", pep440, _PY_DUNDER_VERSION_LINE),
        (root / "packages" / "sleek-ptx" / "src" / "sleek_ptx" / "__init__.py", pep440, _PY_DUNDER_VERSION_LINE),
    ]
    root_cargo = root / "Cargo.toml"
    crate_cargo = root / "crates" / "sleek-native" / "Cargo.toml"
    if root_cargo.is_file() and _VERSION_LINE.search(root_cargo.read_text(encoding="utf-8")):
        targets.append((root_cargo, semver, _VERSION_LINE))
    elif crate_cargo.is_file():
        targets.append((crate_cargo, semver, _VERSION_LINE))
    for fp, ver, pat in targets:
        if fp.is_file():
            _replace_version(fp, ver, pattern=pat)
    # Keep root pyproject.toml's sleek-ptx>= pin satisfiable by the matching stamped dev wheel
    py_text = py_root.read_text(encoding="utf-8")
    if _SLEEK_PTX_DEP.search(py_text):
        py_root.write_text(_SLEEK_PTX_DEP.sub(rf"\g<1>{pep440}\g<3>", py_text), encoding="utf-8")
    return pep440, semver


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stamp PEP 440 dev version onto Sleek manifests (CI helper)")
    ap.add_argument("--root", type=Path, default=Path("."), help="Repository root (default: .)")
    ap.add_argument("--stamp", default=None, help="Numeric dev stamp (default: UTC YYYYMMDDHHMM)")
    ap.add_argument("--bump-patch", action="store_true", help="Bump patch version before adding .dev<STAMP>")
    ap.add_argument("--print-version", action="store_true", help="Print only the stamped PEP 440 version")
    args = ap.parse_args(argv)

    pep440, semver = stamp_workspace(args.root.resolve(), stamp=args.stamp, bump_patch=args.bump_patch)
    if args.print_version:
        print(pep440)
    else:
        print(f"Stamped dev version: python={pep440} cargo={semver}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
