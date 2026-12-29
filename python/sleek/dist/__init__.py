# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.dist``: Multi-GPU Blackwell foundations (NCCL, CUDA VMM Multicast, allowlisted PTX ``multimem``).

Layer-2 zero-PyTorch distributed package (100% compatible with ``SLEEK_DSL_BLOCK=torch``) with zero
static ``libcuda`` or ``libnccl`` link dependencies. Provides:
  - Topology & capability inspection (``DistTopology``, ``device_count``, ``topology_info``,
    ``nccl_available``, ``nccl_version``, ``multicast_supported``).
  - Dynamic NCCL collectives (``ProcessGroup``, ``nccl_get_unique_id``, ``nccl_group``).
  - Allowlisted PTX 8.8 Blackwell ``multimem`` kernels (0 B local-memory stack spills on ``sm_100f`` &
    ``sm_103f``), including ``graph_barrier=True`` device-side per-CTA epoch barriers for unlimited
    ``CUDAGraph`` replay.
  - Single-process ``MulticastArena`` and cross-process POSIX-FD ``MulticastRank`` + Unix socket
    ``SCM_RIGHTS`` helpers (``send_fd_ipc``, ``recv_fd_ipc``, ``init_multicast_rank_ipc``).
"""
from __future__ import annotations

from ..ptx import resolve_target
from ._multicast import (
    MulticastArena,
    MulticastRank,
    init_multicast_rank_ipc,
    recv_fd_ipc,
    send_fd_ipc,
)
from ._nccl import ProcessGroup, nccl_get_unique_id, nccl_group
from ._ptx import (
    compile_multimem_all_reduce,
    compile_multimem_all_reduce_graph,
    compile_multimem_all_reduce_rms_norm,
    compile_multimem_all_reduce_rms_norm_graph,
    multimem_all_reduce_kernel_name,
    multimem_all_reduce_ptx,
    multimem_all_reduce_rms_norm_kernel_name,
    multimem_all_reduce_rms_norm_ptx,
)
from ._topology import (
    DistTopology,
    _has_native_dist,
    _require_native,
    device_count,
    multicast_supported,
    nccl_available,
    nccl_version,
    topology_info,
)

__all__ = [
    "DistTopology",
    "MulticastArena",
    "MulticastRank",
    "ProcessGroup",
    "compile_multimem_all_reduce",
    "compile_multimem_all_reduce_graph",
    "compile_multimem_all_reduce_rms_norm",
    "compile_multimem_all_reduce_rms_norm_graph",
    "device_count",
    "init_multicast_rank_ipc",
    "multicast_supported",
    "multimem_all_reduce_kernel_name",
    "multimem_all_reduce_ptx",
    "multimem_all_reduce_rms_norm_kernel_name",
    "multimem_all_reduce_rms_norm_ptx",
    "nccl_available",
    "nccl_get_unique_id",
    "nccl_group",
    "nccl_version",
    "recv_fd_ipc",
    "send_fd_ipc",
    "topology_info",
]

# Re-exported internal/helper names preserved for callers & tests
_EXPORTS_COMPAT = (_has_native_dist, _require_native, resolve_target)
