#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Generate a PEP 503 Simple Repository HTML wheel index and audit built Sleek wheels.

Supports two index-generation modes:
  1. Local directory scan (for offline testing and direct release folders):
       python3 scripts/build_wheel_index.py --from-dir dist --base-url ./files --out site/simple
  2. GitHub Releases API JSON (for GitHub Pages deployment in CI):
       python3 scripts/build_wheel_index.py --from-releases-json releases.json --out site/simple

Also provides a wheel integrity audit shared by local scripts and GitHub Actions:
       python3 scripts/build_wheel_index.py --audit-dist dist
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import urllib.parse
import zipfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_REQUIRES_PYTHON = ">=3.11"
KNOWN_PACKAGES = ("ologan-sleek", "sleek-ptx")

_FORBIDDEN_WHEEL_FRAGMENTS: tuple[str, ...] = (
    "remote/_dev/",
    "dsl/_verify/measure.py",
    "dsl/_verify/gemm_roles.py",
    "_kernel_precompile.py",
    "_kernel_audit.py",
    "remote/b200_runner.py",
    "remote/fa4_harness.py",
    "remote/modal_harness.py",
    "remote/cublas_bar.py",
    "envlock.py",
    "runlog.py",
    "testing.py",
)

_DIST_NAME_RE = re.compile(r"^([A-Za-z0-9._-]+?)-[0-9]")


@dataclass(frozen=True)
class DistAsset:
    package: str
    filename: str
    url: str
    sha256: str = ""
    requires_python: str = DEFAULT_REQUIRES_PYTHON


def normalize_package_name(name: str) -> str:
    """Normalize a Python distribution name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def infer_package_name(filename: str) -> str | None:
    """Infer PEP 503 normalized package name from a ``.whl`` or ``.tar.gz`` filename."""
    if not (filename.endswith(".whl") or filename.endswith(".tar.gz")):
        return None
    if filename.endswith(".whl"):
        head = filename.split("-", 1)[0]
        return normalize_package_name(head)
    match = _DIST_NAME_RE.match(filename)
    if not match:
        return None
    return normalize_package_name(match.group(1))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(text: str) -> dict[str, str]:
    """Parse ``sha256sum`` output lines (``<64-hex>  <filename>``) into ``{basename: digest}``."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0].lower(), parts[1].lstrip("*").strip()
        if re.fullmatch(r"[0-9a-f]{64}", digest):
            out[Path(name).name] = digest
    return out


def collect_from_dir(dist_dir: Path, *, base_url: str) -> tuple[list[DistAsset], list[tuple[str, str]]]:
    """Scan ``dist_dir`` recursively for ``.whl`` and ``.tar.gz`` distributions."""
    dist_dir = dist_dir.resolve()
    base = base_url.rstrip("/")
    seen: dict[str, DistAsset] = {}
    checksums: list[tuple[str, str]] = []

    for fp in sorted(dist_dir.rglob("*")):
        if not fp.is_file():
            continue
        pkg = infer_package_name(fp.name)
        if pkg is None:
            continue
        rel = fp.relative_to(dist_dir).as_posix()
        digest = sha256_file(fp)
        href = f"{base}/{urllib.parse.quote(rel, safe='/')}" if base else urllib.parse.quote(rel, safe="/")
        if fp.name in seen:
            # Prefer top-level file if the exact same filename appears twice (e.g. sleek_ptx in dist/ and dist/aarch64/)
            continue
        seen[fp.name] = DistAsset(package=pkg, filename=fp.name, url=href, sha256=digest)
        checksums.append((digest, fp.name))

    return sorted(seen.values(), key=lambda a: (a.package, a.filename)), checksums


def collect_from_releases_json(
    releases: list[dict],
    *,
    checksums: dict[str, str] | None = None,
) -> list[DistAsset]:
    """Collect wheel and sdist assets from GitHub Releases API JSON objects."""
    ck = dict(checksums or {})
    seen: dict[tuple[str, str], DistAsset] = {}

    for rel in releases:
        if rel.get("draft"):
            continue
        for asset in rel.get("assets") or []:
            fname = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")
            if not fname or not url:
                continue
            pkg = infer_package_name(fname)
            if pkg is None:
                continue
            digest = ck.get(fname, "")
            if not digest:
                raw_digest = str(asset.get("digest") or "")
                if raw_digest.startswith("sha256:"):
                    cand = raw_digest.split(":", 1)[1].strip().lower()
                    if re.fullmatch(r"[0-9a-f]{64}", cand):
                        digest = cand
            key = (pkg, fname)
            if key not in seen:
                seen[key] = DistAsset(package=pkg, filename=fname, url=url, sha256=digest)

    return sorted(seen.values(), key=lambda a: (a.package, a.filename))


def write_simple_index(
    assets: list[DistAsset],
    out_dir: Path,
    *,
    ensure_packages: tuple[str, ...] = KNOWN_PACKAGES,
) -> dict[str, int]:
    """Write a PEP 503 Simple Repository HTML tree into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_pkg: dict[str, list[DistAsset]] = {normalize_package_name(p): [] for p in ensure_packages}
    for asset in assets:
        by_pkg.setdefault(asset.package, []).append(asset)

    pkg_names = sorted(by_pkg)
    root_links = "\n".join(
        f'    <a href="{html.escape(p, quote=True)}/">{html.escape(p)}</a><br>'
        for p in pkg_names
    )
    root_html = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "  <head>\n"
        '    <meta charset="utf-8">\n'
        '    <meta name="pypi:repository-version" content="1.0">\n'
        "    <title>Sleek Simple Package Index</title>\n"
        "  </head>\n"
        "  <body>\n"
        "    <h1>Sleek Simple Package Index</h1>\n"
        f"{root_links}\n"
        "  </body>\n"
        "</html>\n"
    )
    (out_dir / "index.html").write_text(root_html, encoding="utf-8")

    counts: dict[str, int] = {}
    for pkg in pkg_names:
        items = sorted(by_pkg[pkg], key=lambda a: a.filename)
        counts[pkg] = len(items)
        lines = []
        for item in items:
            href = f"{item.url}#sha256={item.sha256}" if item.sha256 else item.url
            req_py = html.escape(item.requires_python, quote=True)
            lines.append(
                f'    <a href="{html.escape(href, quote=True)}" '
                f'data-requires-python="{req_py}">{html.escape(item.filename)}</a><br>'
            )
        body = "\n".join(lines)
        pkg_html = (
            "<!DOCTYPE html>\n"
            '<html lang="en">\n'
            "  <head>\n"
            '    <meta charset="utf-8">\n'
            '    <meta name="pypi:repository-version" content="1.0">\n'
            f"    <title>Links for {html.escape(pkg)}</title>\n"
            "  </head>\n"
            "  <body>\n"
            f"    <h1>Links for {html.escape(pkg)}</h1>\n"
            f"{body}\n"
            "  </body>\n"
            "</html>\n"
        )
        pdir = out_dir / pkg
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "index.html").write_text(pkg_html, encoding="utf-8")

    return counts


def audit_wheel(wheel_path: Path) -> list[str]:
    """Audit a single built ``.whl`` for required bundled data and zero forbidden dev files."""
    errors: list[str] = []
    if not wheel_path.is_file():
        return [f"wheel not found: {wheel_path}"]
    pkg = infer_package_name(wheel_path.name)
    with zipfile.ZipFile(wheel_path, "r") as zf:
        names = zf.namelist()

    for nm in names:
        for bad in _FORBIDDEN_WHEEL_FRAGMENTS:
            if bad in nm:
                errors.append(f"{wheel_path.name}: forbidden dev entry `{nm}` (matched `{bad}`)")

    if pkg in ("ologan-sleek", "sleek"):
        dsl_files = [n for n in names if n.startswith("sleek/_dsl_data/")]
        if "sleek/_dsl_data/catalog.py" not in names:
            errors.append(f"{wheel_path.name}: missing bundled `sleek/_dsl_data/catalog.py` (run stage_dsl_data.py)")
        if len(dsl_files) < 100:
            errors.append(f"{wheel_path.name}: expected >=100 bundled `_dsl_data/` files, found {len(dsl_files)}")
        for skill_name in (
            "sleek-quickstart",
            "sleek-ptx",
            "sleek-kernels",
            "sleek-autograd-runtime",
            "sleek-perf-profiling",
            "sleek-modal-preflight",
            "sleek-adversarial-review",
        ):
            skill_entry = f"sleek/_dsl_data/skills/{skill_name}/SKILL.md"
            if skill_entry not in names:
                errors.append(
                    f"{wheel_path.name}: missing bundled `{skill_entry}` (run stage_dsl_data.py)"
                )
        native_so = [n for n in names if n.startswith("sleek/_native") and n.endswith(".so")]
        if not native_so:
            errors.append(f"{wheel_path.name}: missing compiled `sleek/_native*.so` extension")
        if "sleek/__main__.py" not in names:
            errors.append(f"{wheel_path.name}: missing `sleek/__main__.py` CLI module")
    elif pkg == "sleek-ptx":
        if "sleek_ptx/__main__.py" not in names:
            errors.append(f"{wheel_path.name}: missing `sleek_ptx/__main__.py`")

    return errors


def audit_dist_dir(dist_dir: Path) -> list[str]:
    wheels = sorted(dist_dir.rglob("*.whl"))
    if not wheels:
        return [f"no .whl files found under {dist_dir}"]
    errors: list[str] = []
    for whl in wheels:
        errors.extend(audit_wheel(whl))
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a PEP 503 wheel index or audit Sleek wheels")
    ap.add_argument("--from-dir", type=Path, default=None, help="Directory containing .whl / .tar.gz artifacts")
    ap.add_argument("--base-url", default="", help="URL prefix prepended to relative paths in --from-dir mode")
    ap.add_argument("--from-releases-json", type=Path, default=None, help="GitHub Releases API JSON file")
    ap.add_argument("--checksums", type=Path, action="append", default=[], help="Optional SHA256SUMS.txt file(s)")
    ap.add_argument("--out", type=Path, default=None, help="Output directory for PEP 503 simple/ tree")
    ap.add_argument("--write-sha256sums", type=Path, default=None, help="Write SHA256SUMS.txt in --from-dir mode")
    ap.add_argument("--audit-dist", type=Path, default=None, help="Audit all .whl files under DIR and exit non-zero on error")
    args = ap.parse_args(argv)

    if args.audit_dist is not None:
        errs = audit_dist_dir(args.audit_dist)
        if errs:
            for e in errs:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        wheels = sorted(args.audit_dist.rglob("*.whl"))
        print(f"audit_dist OK: {len(wheels)} wheel(s) verified under {args.audit_dist}")
        return 0

    if args.out is None:
        ap.error("--out is required unless --audit-dist is used")

    if bool(args.from_dir) == bool(args.from_releases_json):
        ap.error("Specify exactly one of --from-dir or --from-releases-json")

    if args.from_dir is not None:
        assets, checksums = collect_from_dir(args.from_dir, base_url=args.base_url)
        if args.write_sha256sums is not None:
            args.write_sha256sums.parent.mkdir(parents=True, exist_ok=True)
            args.write_sha256sums.write_text(
                "".join(f"{d}  {name}\n" for d, name in checksums),
                encoding="utf-8",
            )
    else:
        ck: dict[str, str] = {}
        for cpath in args.checksums:
            if cpath.is_file():
                ck.update(parse_sha256sums(cpath.read_text(encoding="utf-8")))
        raw = json.loads(args.from_releases_json.read_text(encoding="utf-8"))
        releases = raw if isinstance(raw, list) else [raw]
        assets = collect_from_releases_json(releases, checksums=ck)

    counts = write_simple_index(assets, args.out)
    summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    print(f"PEP 503 index written to {args.out}: {summary} ({len(assets)} total distributions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
