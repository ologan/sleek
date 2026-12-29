# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Thin L1 compatibility re-export of :mod:`sleek.memory` arena primitives."""
import sys as _sys

from .memory import _arena as _impl

_sys.modules[__name__] = _impl
