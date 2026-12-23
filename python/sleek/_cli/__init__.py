# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Internal CLI command modules backing ``sleek`` / ``python -m sleek``."""
from __future__ import annotations

from .local import (
    _parse_kv_dims,
    _parse_kv_scalars,
    _parse_pin_value,
    _parse_pins,
    _pkg_version,
    cmd_audit,
    cmd_build,
    cmd_catalog,
    cmd_doctor,
    cmd_explain,
    cmd_init,
    cmd_inspect,
    cmd_skills,
    cmd_synthesize,
)
from .remote import (
    _build_executor,
    cmd_batch,
    cmd_bench,
    cmd_cache,
    cmd_compare,
    cmd_run,
    cmd_spend,
    cmd_tune,
    cmd_verify,
)
from .serve import (
    add_serve_subparser,
    cmd_serve,
)
from .verify_port import (
    add_verify_port_subparser,
    cmd_verify_port,
)

__all__ = [
    "_build_executor",
    "_parse_kv_dims",
    "_parse_kv_scalars",
    "_parse_pin_value",
    "_parse_pins",
    "_pkg_version",
    "add_serve_subparser",
    "add_verify_port_subparser",
    "cmd_audit",
    "cmd_batch",
    "cmd_bench",
    "cmd_build",
    "cmd_cache",
    "cmd_catalog",
    "cmd_compare",
    "cmd_doctor",
    "cmd_explain",
    "cmd_init",
    "cmd_inspect",
    "cmd_run",
    "cmd_serve",
    "cmd_skills",
    "cmd_spend",
    "cmd_synthesize",
    "cmd_tune",
    "cmd_verify",
    "cmd_verify_port",
]
