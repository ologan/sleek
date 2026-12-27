# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Where the package's checked-in records and local caches live.  One place: every layer reads its paths from here.

Set ``SLEEK_HOME`` to relocate all Sleek caches (build artefacts, AOT ``.so`` bundles, and remote spend ledgers).
``SLEEK_DSL_BUILD`` overrides the DSL build directory directly when set.  Pure Python.
"""
import functools
import hashlib
import os


def sleek_home() -> str:
    """Return the root directory for Sleek's local caches (``$SLEEK_HOME`` or ``~/.cache/sleek``)."""
    env = os.environ.get("SLEEK_HOME")
    if env:
        return os.path.abspath(os.path.expanduser(env))
    return os.path.join(os.path.expanduser("~"), ".cache", "sleek")


def _find_root():
    env = os.environ.get("SLEEK_ROOT")
    if env:
        return os.path.abspath(env)
    # realpath: a venv may link the package from the tree
    pkg_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__)))))
    repo = os.path.dirname(pkg_dir)
    if os.path.exists(os.path.join(repo, "tests", "dsl", "catalog.py")):
        return repo
    bundled = os.path.join(pkg_dir, "sleek", "_dsl_data")
    if os.path.exists(os.path.join(bundled, "catalog.py")) or os.path.exists(
        os.path.join(bundled, "tests", "dsl", "catalog.py")
    ):
        return bundled
    cwd = os.getcwd()
    if os.path.exists(os.path.join(cwd, "tests", "dsl", "catalog.py")):
        return cwd
    return repo


ROOT = _find_root()
CATALOG = (
    os.path.join(ROOT, "catalog.py")
    if os.path.exists(os.path.join(ROOT, "catalog.py"))
    else os.path.join(ROOT, "tests", "dsl", "catalog.py")
)
# The package's own files in Sleek: what the package's root holds (walked by the evidence index and its tests).
TREE = ("python/sleek/dsl", "tests/dsl", "examples/dsl", "docs/dsl", "reference", "locks", "baselines", "evidence")
BASELINES = os.path.join(ROOT, "baselines")        # <target>/<program>.json: PTX fingerprint + oracle check
PINS = os.path.join(ROOT, "pins")                  # <target>/<program>.pin.json: CPU-only compile pins (never authorizes launch)
LOCKS = os.path.join(ROOT, "locks")                # <name>.numeric.lock.json & <target>/<name>.lock.json
REFERENCE = os.path.join(ROOT, "reference")        # <program>.py / .plan.txt: the emitted text
EVIDENCE = os.path.join(ROOT, "evidence")          # <id>.md: what a plan reason's [ev:<id>] cites
BUILD = os.environ.get("SLEEK_DSL_BUILD") or os.path.join(sleek_home(), "dsl", "build")


def locks_of(catalog):
    """The lock directory of a catalog module: its ``LOCKS`` when it names one, else the package's ``LOCKS``."""
    return getattr(catalog, "LOCKS", None) or LOCKS


def numeric_lock_path_for(lock_dir, name):
    """Resolve ``<lock_dir>/<name>.numeric.lock.json`` (target-independent numeric plan lock)."""
    return os.path.join(lock_dir, f"{name}.numeric.lock.json")


def lock_path_for(lock_dir, name, target="sm_120a"):
    """Resolve ``<lock_dir>/<target>/<name>.lock.json`` (per-target schedule lock)."""
    return os.path.join(lock_dir, target, f"{name}.lock.json")


def baselines_of(catalog):
    """The baseline directory of a catalog module: its ``BASELINES`` when it names one, else the package's ``BASELINES``."""
    return getattr(catalog, "BASELINES", None) or BASELINES


def pins_of(catalog):
    """The CPU-only pin directory of a catalog module (never read by ``records.find_verified`` or ``sleek.hosted``)."""
    return getattr(catalog, "PINS", None) or PINS


_SOURCE_HASH_EXCLUDED_DIRS = frozenset({"_verify", "_oracle", "__pycache__"})


@functools.lru_cache(maxsize=1)
def _compute_source_hash() -> str:
    pkg = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    h = hashlib.sha256()
    py_files: list[tuple[str, str]] = []
    for root, dirs, files in os.walk(pkg):
        dirs[:] = sorted(d for d in dirs if d not in _SOURCE_HASH_EXCLUDED_DIRS)
        for fname in sorted(files):
            if fname.endswith(".py"):
                fpath = os.path.join(root, fname)
                py_files.append((os.path.relpath(fpath, pkg), fpath))
    py_files.sort(key=lambda item: item[0])
    for rel, fpath in py_files:
        with open(fpath, "rb") as fh:
            h.update(rel.encode("utf-8") + b"\0" + fh.read() + b"\0")
    return h.hexdigest()[:16]


def clear_source_hash_cache() -> None:
    """Clear the per-process memoized ``source_hash()`` value."""
    _compute_source_hash.cache_clear()


def source_hash() -> str:
    """The content hash of the generator's source (``sleek/dsl/**/*.py``, excluding ``_verify/`` and ``_oracle/``).

    Memoized per process via ``functools.lru_cache(maxsize=1)``. Set ``SLEEK_NO_SOURCE_HASH_CACHE=1``
    or call ``clear_source_hash_cache()`` when mutating generator files mid-process.
    """
    if os.environ.get("SLEEK_NO_SOURCE_HASH_CACHE", "").strip().lower() in ("1", "true", "yes"):
        _compute_source_hash.cache_clear()
        val = _compute_source_hash()
        _compute_source_hash.cache_clear()
        return val
    return _compute_source_hash()
