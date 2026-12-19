# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Every program the package builds, checks and verifies: the site programs (examples/sites.py) and the
test programs (tests/programs.py), by name.  ``python -m sleek.dsl`` reads this module (Sleek: from
tests/dsl/catalog.py, or the one ``--catalog`` names).

``program(name)`` returns a fresh graph-backed ``Program`` authored in the ``@kernel`` math form.
"""
import importlib.util
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))      # Sleek's root


def _package(name, path):
    """Sleek (design): examples/dsl and tests/dsl imported as packages under names of their own (the transfer's
    names, ``examples`` and ``tests``, are other projects' packages too: external and reference ``tests``)."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, os.path.join(path, "__init__.py"),
                                                      submodule_search_locations=[path])
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


_package("sleek_dsl_examples", os.path.join(REPO, "examples", "dsl"))
_package("sleek_dsl_tests", os.path.join(REPO, "tests", "dsl"))
from sleek_dsl_examples import sites  # noqa: E402
from sleek_dsl_tests import programs, programs_t3, programs_t4  # noqa: E402

SITES = {**sites.PROGRAMS, **{n: programs_t3.PROGRAMS[n] for n in programs_t3.SITE_NAMES}, **programs_t4.PROGRAMS}
TESTS = {**programs.PROGRAMS, **{n: f for n, f in programs_t3.PROGRAMS.items() if n not in programs_t3.SITE_NAMES}}
PROGRAMS = {**SITES, **TESTS}


def kind(name):
    """'site' or 'test'."""
    return "site" if name in SITES else "test"


def program(name, form=None):
    return PROGRAMS[name]()


def twin(name):
    """The one-image twin of a batched program (no batch dim, no symmetric schedule), for the interpreter (design)."""
    return programs_t4.twin(name, "math")


def names():
    return list(PROGRAMS)


def core_names():
    """All catalog program names (builder-form programs_core.py retired in verified B2)."""
    return list(PROGRAMS)


ROOT = os.path.dirname(os.path.abspath(__file__))


def explain_path(name):
    """Where the reference text of explain(program) lives: examples/explain/ for a site program,
    tests/explain/ for a test program."""
    return os.path.join(REPO, "examples" if name in SITES else "tests", "dsl", "explain", name + ".txt")
