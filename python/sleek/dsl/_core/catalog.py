# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Loading the program catalog (``catalog.py``: name -> a builder of a fresh core program).  Pure Python."""
import hashlib
import importlib.util
import os
import sys

_LOADED_CATALOGS: dict[str, object] = {}


def load_catalog(path=None):
    from .paths import CATALOG
    if isinstance(path, Catalog):
        return path._mod
    path = path or CATALOG                  # Sleek: tests/dsl/catalog.py
    if not os.path.exists(path):
        raise SystemExit(f"no catalog at {path}: pass --catalog PATH")
    abs_path = os.path.realpath(path)
    mtime_ns = os.stat(abs_path).st_mtime_ns
    cache_key = f"{abs_path}:{mtime_ns}"
    cached = _LOADED_CATALOGS.get(cache_key)
    if cached is not None:
        return cached
    root = os.path.dirname(abs_path)
    mod_name = f"sleek_dsl_catalog_{hashlib.sha256(abs_path.encode('utf-8')).hexdigest()[:12]}"
    added_path = root not in sys.path
    if added_path:
        sys.path.append(root)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, abs_path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
    finally:
        if added_path and root in sys.path:
            sys.path.remove(root)
    _LOADED_CATALOGS[cache_key] = mod
    return mod


class Catalog:
    """First-class object representation of a Sleek program catalog."""

    def __init__(self, path=None):
        self._mod = load_catalog(path)
        self.path = os.path.realpath(getattr(self._mod, "__file__", str(path or "")))

    @property
    def __file__(self) -> str:
        return self.path

    @property
    def LOCKS(self):
        return getattr(self._mod, "LOCKS", None)

    @property
    def BASELINES(self):
        return getattr(self._mod, "BASELINES", None)

    @property
    def PINS(self):
        return getattr(self._mod, "PINS", None)

    @property
    def PROGRAMS(self):
        return getattr(self._mod, "PROGRAMS", {})

    def names(self):
        return self._mod.names()

    def program(self, name: str):
        return self._mod.program(name)

    def __contains__(self, name: str) -> bool:
        return name in self.PROGRAMS

    def __len__(self) -> int:
        return len(self.names())

    def __iter__(self):
        return iter(self.names())

    def __str__(self) -> str:
        return self.path

    def __repr__(self) -> str:
        return f"Catalog({self.path!r}, {len(self)} programs)"
