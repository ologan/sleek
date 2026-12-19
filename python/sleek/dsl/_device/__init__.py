# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer 3, device: compile, export, the manifest, load, launch and the extent check.  Imports
``cutlass`` and ``cuda``; no tensor library (the compile takes fake tensors, the views any
DLPack device tensor)."""
