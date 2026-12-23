# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell State Space Model Primitives (Mamba-2 SSD & Causal Depthwise Conv1d).

Exports pure-PTX 8.8/9.5 Blackwell SSM & sequence-convolution engines (0 B spills, ``fence_lint``
clean across ``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, 0-bit deterministic, 0-alloc
``CUDAGraph``):

  - Mamba-2 SSD Forward & Decode (``_fwd.py``): ``SSDWorkspace``, ``mamba2_ssd_chunk_scan``,
    ``mamba2_ssd_step``, ``mamba2_ssd_reference_f64``, and offline PTX emitters ``ssd_*_ptx``.
  - Mamba-2 SSD Analytic Backward (``_bwd.py``): ``SSDBwdWorkspace``, ``mamba2_ssd_chunk_scan_bwd``,
    ``mamba2_ssd_bwd_reference_f64``, and offline PTX emitters ``ssd_bwd_*_ptx``.
  - Causal Depthwise 1-D Conv (``_conv1d.py``): ``Conv1dBwdWorkspace``, ``causal_conv1d``,
    ``causal_conv1d_bwd``, ``causal_conv1d_step``, ``causal_conv1d_*_reference_f64``, and offline
    PTX emitters ``causal_conv1d_*_ptx``.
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
from ._conv1d import (
    Conv1dBwdWorkspace,
    causal_conv1d,
    causal_conv1d_bwd,
    causal_conv1d_bwd_dw_ptx,
    causal_conv1d_bwd_dx_ptx,
    causal_conv1d_bwd_reference_f64,
    causal_conv1d_fwd_ptx,
    causal_conv1d_reference_f64,
    causal_conv1d_step,
    causal_conv1d_step_ptx,
    causal_conv1d_step_reference_f64,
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
    "Conv1dBwdWorkspace",
    "SSDBwdWorkspace",
    "SSDWorkspace",
    "causal_conv1d",
    "causal_conv1d_bwd",
    "causal_conv1d_bwd_dw_ptx",
    "causal_conv1d_bwd_dx_ptx",
    "causal_conv1d_bwd_reference_f64",
    "causal_conv1d_fwd_ptx",
    "causal_conv1d_reference_f64",
    "causal_conv1d_step",
    "causal_conv1d_step_ptx",
    "causal_conv1d_step_reference_f64",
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
