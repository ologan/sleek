#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Stage Sleek's shipped catalog, locks, Schema-3 verification records, and Agent Skills into ``python/sleek/_dsl_data/``.

Used during wheel builds (both ``scripts/build-wheels.sh`` inside ``manylinux_2_28`` containers and
``scripts/build_wheel.py`` locally) so the resulting ``sleek`` wheel is self-contained without
depending on ``tests/`` or external repositories.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

_WHEEL_CATALOG_PY = '''# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Bundled Sleek DSL catalog shipped inside the wheel."""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "catalog_src")


def _load_pkg(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(path, "__init__.py"), submodule_search_locations=[path]
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


_load_pkg("sleek_dsl_bundled", SRC)
from sleek_dsl_bundled import programs, programs_t3, programs_t4, sites  # noqa: E402

SITES = {**sites.PROGRAMS, **{n: programs_t3.PROGRAMS[n] for n in programs_t3.SITE_NAMES}, **programs_t4.PROGRAMS}
TESTS = {**programs.PROGRAMS, **{n: f for n, f in programs_t3.PROGRAMS.items() if n not in programs_t3.SITE_NAMES}}
PROGRAMS = {**SITES, **TESTS}


def kind(name):
    return "site" if name in SITES else "test"


def program(name, form=None):
    return PROGRAMS[name]()


def twin(name):
    return programs_t4.twin(name)


def names():
    return list(PROGRAMS)
'''


def stage(repo_root: Path) -> Path:
    stage_dir = repo_root / "python" / "sleek" / "_dsl_data"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    csrc = stage_dir / "catalog_src"
    csrc.mkdir(parents=True, exist_ok=True)
    (csrc / "__init__.py").write_text(
        "# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.\n"
        "# SPDX-License-Identifier: BSD-3-Clause\n",
        encoding="utf-8",
    )
    shutil.copy2(repo_root / "examples" / "dsl" / "sites.py", csrc / "sites.py")
    for mod in ("programs.py", "programs_t3.py", "programs_t4.py"):
        shutil.copy2(repo_root / "tests" / "dsl" / mod, csrc / mod)
    (stage_dir / "catalog.py").write_text(_WHEEL_CATALOG_PY, encoding="utf-8")

    # Discover shipped Sleek-owned program names via the repo's catalog
    sys.path.insert(0, str(repo_root / "python"))
    sys.path.insert(0, str(repo_root / "tests" / "dsl"))
    import catalog as _cat  # noqa: E402

    shipped = set(_cat.PROGRAMS)

    dst_locks = stage_dir / "locks"
    dst_locks.mkdir(parents=True, exist_ok=True)
    lroot = repo_root / "locks"
    if lroot.is_dir():
        for f in sorted(lroot.glob("*.numeric.lock.json")):
            if f.name[: -len(".numeric.lock.json")] in shipped:
                shutil.copy2(f, dst_locks / f.name)
        for f in sorted(lroot.glob("*.lock.json")):
            if not f.name.endswith(".numeric.lock.json") and f.name[: -len(".lock.json")] in shipped:
                shutil.copy2(f, dst_locks / f.name)
        for tdir in sorted(lroot.iterdir()):
            if tdir.is_dir() and tdir.name.startswith("sm_"):
                td = dst_locks / tdir.name
                td.mkdir(parents=True, exist_ok=True)
                for f in sorted(tdir.glob("*.lock.json")):
                    if f.name[: -len(".lock.json")] in shipped:
                        shutil.copy2(f, td / f.name)

    dst_base = stage_dir / "baselines"
    dst_base.mkdir(parents=True, exist_ok=True)
    broot = repo_root / "baselines"
    if broot.is_dir():
        for tdir in sorted(broot.iterdir()):
            if tdir.is_dir() and tdir.name.startswith("sm_"):
                td = dst_base / tdir.name
                td.mkdir(parents=True, exist_ok=True)
                for f in sorted(tdir.glob("*.json")):
                    if f.stem in shipped:
                        shutil.copy2(f, td / f.name)

    sroot = repo_root / ".agents" / "skills"
    if sroot.is_dir():
        dst_skills = stage_dir / "skills"
        dst_skills.mkdir(parents=True, exist_ok=True)
        for sdir in sorted(sroot.iterdir()):
            if not sdir.is_dir() or sdir.name.startswith("."):
                continue
            if not (sdir / "SKILL.md").is_file():
                continue
            shutil.copytree(
                sdir,
                dst_skills / sdir.name,
                ignore=shutil.ignore_patterns("__pycache__", ".DS_Store", ".pytest_cache"),
            )

    return stage_dir


def clean(repo_root: Path) -> None:
    stage_dir = repo_root / "python" / "sleek" / "_dsl_data"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stage or clean python/sleek/_dsl_data for wheel builds")
    ap.add_argument("action", choices=("stage", "clean"))
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = ap.parse_args(argv)
    if args.action == "stage":
        d = stage(args.root)
        print(f"[stage_dsl_data] staged {d}")
    else:
        clean(args.root)
        print("[stage_dsl_data] cleaned")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
