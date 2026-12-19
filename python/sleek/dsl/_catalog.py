# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""A3: Shipped catalog loader under ``python/sleek/dsl/`` (decoupling library runtime from ``tests/dsl/``).

Loads Sleek's shipped program catalog (``examples/dsl/sites.py`` + shipped model/algorithm programs) directly
from the installed package or repository root; test-only programs in ``tests/dsl/`` remain layered on top by
``tests/dsl/catalog.py``.  Pure Python (Layer 2 ``sleek.dsl`` leaf; zero third-party imports).
"""
from __future__ import annotations

import importlib.util
import os
import sys

from ._core.paths import ROOT


def _load_pkg(name: str, path: str):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(path, "__init__.py"), submodule_search_locations=[path]
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


def load_shipped_sites() -> dict:
    """Return ``{name: builder}`` for Sleek's shipped site/library programs (works from source tree or wheel)."""
    for rel_dir in (os.path.join("catalog_src"), os.path.join("examples", "dsl")):
        ex_dir = os.path.join(ROOT, rel_dir)
        sites_py = os.path.join(ex_dir, "sites.py")
        if os.path.isfile(sites_py):
            _load_pkg("sleek_dsl_examples", ex_dir)
            spec = importlib.util.spec_from_file_location("sleek_dsl_examples.sites", sites_py)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["sleek_dsl_examples.sites"] = mod
            spec.loader.exec_module(mod)
            return dict(mod.PROGRAMS)
    return {}


def shipped_names() -> list[str]:
    return list(load_shipped_sites())
