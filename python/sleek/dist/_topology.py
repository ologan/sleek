# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Multi-GPU topology and capability queries for ``sleek.dist``."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .. import _native


def _require_native(name: str) -> Any:
    obj = getattr(_native, name, None)
    if obj is None:
        raise RuntimeError(
            f"sleek._native.{name} is not available in the loaded extension; "
            "rebuild sleek._native to enable sleek.dist native bindings"
        )
    return obj


def _has_native_dist() -> bool:
    return all(
        hasattr(_native, sym)
        for sym in (
            "dist_topology",
            "nccl_available",
            "nccl_get_unique_id",
            "nccl_group_start",
            "nccl_group_end",
            "NcclComm",
            "MulticastGroup",
            "MulticastRank",
            "device_stream_create",
            "device_module_load",
            "device_launch_kernel",
        )
    )


@dataclass(frozen=True)
class DistTopology:
    """Snapshot of visible multi-GPU NVLink/P2P, CUDA VMM Multicast, and dynamic NCCL capabilities."""

    device_count: int
    device_names: tuple[str, ...]
    multicast_supported: tuple[bool, ...]
    unified_addressing: tuple[bool, ...]
    peer_access: tuple[tuple[bool, ...], ...]
    multicast_symbols_available: bool
    nccl_available: bool
    nccl_version: int | None

    @property
    def all_multicast_supported(self) -> bool:
        return self.device_count > 0 and self.multicast_symbols_available and all(self.multicast_supported)

    @property
    def all_peer_connected(self) -> bool:
        if self.device_count <= 1:
            return self.device_count == 1
        return all(all(row) for row in self.peer_access)

    @property
    def nvlink_multimem_ready(self) -> bool:
        """True when at least 2 GPUs are visible and all support hardware CUDA VMM Multicast."""
        return self.device_count >= 2 and self.all_multicast_supported

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_count": self.device_count,
            "device_names": list(self.device_names),
            "multicast_supported": list(self.multicast_supported),
            "unified_addressing": list(self.unified_addressing),
            "peer_access": [list(row) for row in self.peer_access],
            "multicast_symbols_available": self.multicast_symbols_available,
            "all_multicast_supported": self.all_multicast_supported,
            "all_peer_connected": self.all_peer_connected,
            "nvlink_multimem_ready": self.nvlink_multimem_ready,
            "nccl_available": self.nccl_available,
            "nccl_version": self.nccl_version,
        }

    def explain(self) -> str:
        nccl_str = (
            f"available (v{self.nccl_version})"
            if self.nccl_available and self.nccl_version is not None
            else ("available" if self.nccl_available else "unavailable (libnccl.so.2 not found)")
        )
        lines = [
            f"DistTopology(devices={self.device_count}, nvlink_multimem_ready={self.nvlink_multimem_ready}, "
            f"nccl={nccl_str})"
        ]
        lines.append(
            f"  driver symbols: cuMulticast*={self.multicast_symbols_available} | "
            f"full_p2p={self.all_peer_connected}"
        )
        for i in range(self.device_count):
            name = self.device_names[i] if i < len(self.device_names) else f"cuda:{i}"
            mc = self.multicast_supported[i] if i < len(self.multicast_supported) else False
            uva = self.unified_addressing[i] if i < len(self.unified_addressing) else False
            peers = [j for j, ok in enumerate(self.peer_access[i]) if ok and j != i] if i < len(self.peer_access) else []
            lines.append(f"  gpu {i}: {name} | multicast={mc} | uva={uva} | peers={peers}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()


def device_count() -> int:
    """Return the number of visible CUDA devices (``0`` if no driver or GPUs are present)."""
    return int(_native.device_count())


def nccl_available() -> bool:
    """Return ``True`` if ``libnccl.so.2`` (or ``libnccl.so``) is dynamically loadable."""
    fn = getattr(_native, "nccl_available", None)
    if fn is None:
        return False
    return bool(fn())


def nccl_version() -> int | None:
    """Return the dynamically loaded NCCL version code, or ``None`` if unavailable."""
    fn = getattr(_native, "nccl_version", None)
    if fn is None:
        return None
    v = fn()
    return None if v is None else int(v)


def topology_info() -> DistTopology:
    """Inspect multi-GPU topology: devices, NVSwitch multicast support, P2P matrix, and dynamic NCCL."""
    fn = getattr(_native, "dist_topology", None)
    if fn is None:
        n = device_count()
        return DistTopology(
            device_count=n,
            device_names=tuple(f"cuda:{i}" for i in range(n)),
            multicast_supported=tuple(False for _ in range(n)),
            unified_addressing=tuple(False for _ in range(n)),
            peer_access=tuple(tuple(i == j for j in range(n)) for i in range(n)),
            multicast_symbols_available=False,
            nccl_available=False,
            nccl_version=None,
        )
    raw = fn()
    return DistTopology(
        device_count=int(raw["device_count"]),
        device_names=tuple(str(x) for x in raw["device_names"]),
        multicast_supported=tuple(bool(x) for x in raw["multicast_supported"]),
        unified_addressing=tuple(bool(x) for x in raw["unified_addressing"]),
        peer_access=tuple(tuple(bool(v) for v in row) for row in raw["peer_access"]),
        multicast_symbols_available=bool(raw["multicast_symbols_available"]),
        nccl_available=bool(raw["nccl_available"]),
        nccl_version=None if raw["nccl_version"] is None else int(raw["nccl_version"]),
    )


def multicast_supported(device: int | None = None) -> bool:
    """Return whether CUDA VMM Multicast is supported (for one ``device`` or across all visible GPUs)."""
    topo = topology_info()
    if device is None:
        return topo.all_multicast_supported
    idx = int(device)
    if idx < 0 or idx >= topo.device_count:
        raise ValueError(f"device ordinal {idx} out of range for device_count={topo.device_count}")
    return bool(topo.multicast_symbols_available and topo.multicast_supported[idx])
