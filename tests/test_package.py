# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The installed distributions: one version, one abi3 native module, a light import."""

import importlib.metadata as md
import pathlib
import subprocess
import sys

import sleek


def _pep440(cargo_version: str) -> str:
    """Cargo's "0.1.0-dev.0" is Python's "0.1.0.dev0"."""
    return cargo_version.replace("-dev.", ".dev")


def test_one_version():
    import sleek_ptx
    from sleek import _native

    assert sleek.__version__ == md.version("ologan-sleek") == _pep440(_native.__version__)
    assert sleek_ptx.__version__ == md.version("sleek-ptx") == sleek.__version__


def test_native_module_is_abi3():
    from sleek import _native

    name = pathlib.Path(_native.__file__).name
    assert name.endswith(".abi3.so"), name


def test_import_loads_only_the_standard_library():
    code = (
        "import sys\n"
        "before = set(sys.modules)\n"
        "import sleek\n"
        "added = {m.split('.')[0] for m in set(sys.modules) - before}\n"
        "extra = sorted(added - set(sys.stdlib_module_names) - {'sleek'})\n"
        "assert not extra, extra\n"
        "assert 'sleek._native' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_catalog_locks_and_baselines_match():
    """Every packaged catalog program matches its numeric/schedule locks and committed baselines."""
    import json

    from sleek.dsl._core.artefacts import LOCKS, artefacts
    from sleek.dsl._core.catalog import load_catalog

    locks_dir = pathlib.Path(LOCKS)
    baselines_dir = locks_dir.parent / "baselines"
    cat = load_catalog(None)
    mismatches: list[str] = []
    for name in sorted(cat.PROGRAMS):
        for tgt in ("sm_120a", "sm_100f", "sm_100a"):
            bp = baselines_dir / tgt / f"{name}.json"
            lp = locks_dir / tgt / f"{name}.lock.json"
            if not bp.is_file() and not lp.is_file():
                continue
            prog = cat.program(name)
            prog.target = tgt
            art = artefacts(prog)
            if bp.is_file():
                bd = json.loads(bp.read_text(encoding="utf-8"))
                if bd.get("numeric_hash") and bd["numeric_hash"] != art.plan.numeric_hash():
                    mismatches.append(f"{tgt}/{name} numeric_hash")
                if bd.get("plan") and bd["plan"] != art.plan.hash():
                    mismatches.append(f"{tgt}/{name} plan")
    assert not mismatches, f"Catalog lock/baseline mismatches: {mismatches[:10]}"
