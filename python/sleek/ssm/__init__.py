# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Mamba-2 Structured State Space Duality (SSD) Forward, Backward & Decode.

Exports the complete pure-PTX 8.8/9.5 Mamba-2 SSD engine (0 B spills, ``fence_lint`` clean across
``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, 0-bit deterministic, 0-alloc ``CUDAGraph``):

  - Forward & Decode (``_fwd.py``): ``SSDWorkspace``, ``mamba2_ssd_chunk_scan``, ``mamba2_ssd_step``,
    ``mamba2_ssd_reference_f64``, and offline PTX emitters ``ssd_*_ptx``.
  - Analytic Backward (``_bwd.py``): ``SSDBwdWorkspace``, ``mamba2_ssd_chunk_scan_bwd``,
    ``mamba2_ssd_bwd_reference_f64``, and offline PTX emitters ``ssd_bwd_*_ptx``.
"""
from __future__ import annotations

from ._bwd import (
    SSDBwdWorkspace,
    mamba2_ssd_bwd_reference_f64,
    mamba2_ssd_chunk_scan_bwd,
    ssd_bwd_db_ptx,
    ssd_bwd_dc_ptx,
    ssd_bwd_dcb_ptx,
    ssd_bwd_ddt_dA_ptx,
    ssd_bwd_dh_local_ptx,
    ssd_bwd_dx_ptx,
    ssd_bwd_reduce_head_ptx,
    ssd_bwd_state_passing_ptx,
    ssd_bwd_z_gate_ptx,
)
from ._fwd import (
    SSDWorkspace,
    mamba2_ssd_chunk_scan,
    mamba2_ssd_reference_f64,
    mamba2_ssd_step,
    ssd_chunk_cb_ptx,
    ssd_chunk_cumsum_ptx,
    ssd_chunk_scan_output_ptx,
    ssd_chunk_state_ptx,
    ssd_state_passing_ptx,
    ssd_step_ptx,
)

__all__ = [
    "SSDBwdWorkspace",
    "SSDWorkspace",
    "mamba2_ssd_bwd_reference_f64",
    "mamba2_ssd_chunk_scan",
    "mamba2_ssd_chunk_scan_bwd",
    "mamba2_ssd_reference_f64",
    "mamba2_ssd_step",
    "ssd_bwd_db_ptx",
    "ssd_bwd_dc_ptx",
    "ssd_bwd_dcb_ptx",
    "ssd_bwd_ddt_dA_ptx",
    "ssd_bwd_dh_local_ptx",
    "ssd_bwd_dx_ptx",
    "ssd_bwd_reduce_head_ptx",
    "ssd_bwd_state_passing_ptx",
    "ssd_bwd_z_gate_ptx",
    "ssd_chunk_cb_ptx",
    "ssd_chunk_cumsum_ptx",
    "ssd_chunk_scan_output_ptx",
    "ssd_chunk_state_ptx",
    "ssd_state_passing_ptx",
    "ssd_step_ptx",
]
