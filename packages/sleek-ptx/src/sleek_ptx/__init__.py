# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PTX checks for GPU kernels, in the Python standard library only.

    fingerprint(path)            per function of a PTX file: instruction classes and three hashes (raw, norm, bag)
    module_fingerprint(*paths)   one (norm, bag) for a compiled module: the key its verification record is found by
    bag_diff(a, b)               which instructions two PTX files do not share (registers erased)
    lint_text(text)              the fence lint's report per function; verdict() and reasons() read it
    inspect_object(path)         registers, stack and SASS instruction counts of a compiled object (needs the CUDA tools)

The command line is ``sleek-ptx`` (``python -m sleek_ptx``): ``lint``, ``check``, ``rules``, ``mcp``, ``fingerprint``, ``diff``, ``sass``, ``symbols``.
"""

import hashlib

from ._check import (
    check_artifact,
    extract_ptx,
    fingerprint_text,
    is_binary_object,
)
from ._rules import RULES, Rule, get_rule, list_rules
from ._sarif import to_sarif
from ._target import classify_ptx_target, min_target_for_ptx
from .fence_lint import async_free, diagnostics, lint_accepts, lint_text, pdl_lint_text, reasons, verdict
from .ptx_fingerprint import bag_diff, fingerprint
from .sass_stats import inspect_object, inspect_symbols, parse_elf_symbols

__version__ = "0.3.1"
__all__ = ["RULES", "Rule", "__version__", "async_free", "bag_diff", "check_artifact", "classify_ptx_target",
           "diagnostics", "extract_ptx", "fingerprint", "fingerprint_text", "get_rule", "inspect_object",
           "inspect_symbols", "is_binary_object", "lint_accepts", "lint_text", "list_rules", "min_target_for_ptx",
           "module_fingerprint", "parse_elf_symbols", "pdl_lint_text", "reasons", "to_sarif", "verdict"]


def module_fingerprint(*paths) -> tuple[str, str]:
    """The (norm, bag) of a compiled module from its PTX files: a module with one kernel entry has that entry's own
    hashes; with several entries (in one file or across files) each hash is the SHA-256 of the sorted entry hashes,
    16 hex digits, so that every kernel of the module is covered. Raises ValueError when there is no kernel entry."""
    entries = [f for p in paths for f in fingerprint(str(p)).values() if f["kind"] == "entry"]
    if not entries:
        raise ValueError(f"no kernel entry in {[str(p) for p in paths]}")
    if len(entries) == 1:
        return entries[0]["hash_norm"], entries[0]["hash_bag"]
    norm = hashlib.sha256("\n".join(sorted(f["hash_norm"] for f in entries)).encode()).hexdigest()[:16]
    bag = hashlib.sha256("\n".join(sorted(f["hash_bag"] for f in entries)).encode()).hexdigest()[:16]
    return norm, bag
