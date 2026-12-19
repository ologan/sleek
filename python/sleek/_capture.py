# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Graph captures in progress (`sleek.cuda.graph`), so that the graph being captured keeps alive what its work
touches. The DLPack exchange table notes every Sleek tensor handed to a kernel, in native code; Sleek's own
device copies and fills, and `PreparedCall`s, note themselves here."""
from . import _native

depth = 0                      # captures in progress in this process, any thread (a fast check for the callers)
keep = _native.capture_keep    # keep(*objs): keep objs alive with this thread's capture, if it has one
