# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""``sleek.numa``: NUMA topology discovery, GPU-aware placement planning, Linux kernel binding, and transfer probing.

Zero-PyTorch, stdlib-only at import time: importing ``sleek.numa`` never initializes CUDA and never mutates process
CPU affinity or memory policy.

Core roles:
  * ``gpu_feeder`` ("quiet transfer station"): pins CPUs and pinned-host/RAM allocations to the GPU's closest
    RAM-bearing NUMA node (partitioning local cores across sibling GPUs sharing one node).
  * ``cpu_offload`` ("keep GPU node quiet"): excludes GPU transfer-station nodes from both CPUs and RAM whenever
    remote CPUs and remote RAM-bearing nodes exist (handling memoryless compute dies gracefully).
"""
from __future__ import annotations

import ctypes
import datetime as _dt
import errno
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

__all__ = [
    "SCHEMA_VERSION",
    "NumaNodeInfo",
    "GpuLocalityInfo",
    "NumaTopology",
    "NumaPlacement",
    "NodeTransferMeasurement",
    "GpuTransferBenchmark",
    "NumaConfig",
    "AppliedNumaBinding",
    "parse_id_list",
    "format_id_list",
    "default_config_path",
    "current_cpu_affinity",
    "current_mems_allowed",
    "detect_topology",
    "plan_for_device",
    "apply",
    "auto_configure",
    "benchmark_transfers",
    "generate_config",
    "load_config",
    "save_config",
    "doctor_summary",
]

SCHEMA_VERSION = 1

# Linux kernel set_mempolicy(2) mode constants (<linux/mempolicy.h>)
_MPOL_DEFAULT = 0
_MPOL_PREFERRED = 1
_MPOL_BIND = 2
_MPOL_INTERLEAVE = 3

_POLICY_NAME_TO_MODE = {
    "default": _MPOL_DEFAULT,
    "preferred": _MPOL_PREFERRED,
    "bind": _MPOL_BIND,
    "interleave": _MPOL_INTERLEAVE,
}

# Linux syscall numbers for set_mempolicy(2):
#   x86_64: /usr/include/asm/unistd_64.h (__NR_set_mempolicy = 238)
#   aarch64 / riscv64: /usr/include/asm-generic/unistd.h (__NR_set_mempolicy = 237)
_SYS_SET_MEMPOLICY_BY_ARCH = {
    "x86_64": 238,
    "amd64": 238,
    "aarch64": 237,
    "arm64": 237,
    "riscv64": 237,
    "ppc64le": 261,
    "ppc64": 261,
}

_MEMINFO_RE = re.compile(r"Mem(Total|Free):\s*(\d+)\s*([a-zA-Z]*)")
_PCI_BUS_RE = re.compile(r"^(?:([0-9a-fA-F]+):)?([0-9a-fA-F]{1,2}):([0-9a-fA-F]{1,2})\.([0-9a-fA-F])$")

_ROLE_ALIASES = {
    "gpu": "gpu_feeder",
    "feeder": "gpu_feeder",
    "gpu_feeder": "gpu_feeder",
    "cpu": "cpu_offload",
    "offload": "cpu_offload",
    "cpu_offload": "cpu_offload",
}

_DEFAULT_MEM_MULT = {
    "": 1,
    "b": 1,
    "kb": 1024,
    "kib": 1024,
    "mb": 1024**2,
    "mib": 1024**2,
    "gb": 1024**3,
    "gib": 1024**3,
}


# ---------------------------------------------------------------------------
# List & sysfs parsing utilities
# ---------------------------------------------------------------------------


def parse_id_list(text: str) -> tuple[int, ...]:
    """Parse a Linux sysfs/numactl integer list like ``'0-5,24-29'`` into a sorted unique tuple."""
    s = (text or "").strip()
    if not s:
        return ()
    out: set[int] = set()
    for chunk in s.split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, _, hi_s = part.partition("-")
            try:
                lo = int(lo_s.strip())
                hi = int(hi_s.strip())
            except ValueError:
                continue
            if hi < lo:
                lo, hi = hi, lo
            if lo >= 0:
                out.update(range(lo, hi + 1))
        else:
            try:
                val = int(part)
            except ValueError:
                continue
            if val >= 0:
                out.add(val)
    return tuple(sorted(out))


def format_id_list(ids: Iterable[int]) -> str:
    """Format non-negative integers compactly as Linux cpulist/nodelist syntax (e.g. ``'0-5,24-29'``)."""
    uniq = sorted({int(x) for x in ids if int(x) >= 0})
    if not uniq:
        return ""
    ranges: list[str] = []
    start = prev = uniq[0]
    for cur in uniq[1:]:
        if cur == prev + 1:
            prev = cur
        else:
            ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = cur
    ranges.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ",".join(ranges)


def _normalize_pci_bus_id(raw: str) -> str:
    s = (raw or "").strip().lower()
    if not s:
        return ""
    m = _PCI_BUS_RE.match(s)
    if not m:
        return s
    dom_s, bus_s, dev_s, fn_s = m.groups()
    dom = int(dom_s, 16) if dom_s else 0
    bus = int(bus_s, 16)
    dev = int(dev_s, 16)
    fn = int(fn_s, 16)
    if dom <= 0xFFFF:
        return f"{dom:04x}:{bus:02x}:{dev:02x}.{fn:x}"
    return f"{dom:08x}:{bus:02x}:{dev:02x}.{fn:x}"


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _parse_meminfo_bytes(text: str | None) -> tuple[int, int]:
    total = 0
    free = 0
    if not text:
        return (0, 0)
    for line in text.splitlines():
        m = _MEMINFO_RE.search(line)
        if not m:
            continue
        kind, val_s, unit = m.groups()
        mult = _DEFAULT_MEM_MULT.get(unit.lower(), 1024)
        nbytes = int(val_s) * mult
        if kind == "Total":
            total = nbytes
        elif kind == "Free":
            free = nbytes
    return (total, free)


def _parse_distances(text: str | None, all_node_ids: Sequence[int], self_id: int) -> dict[int, int]:
    if text:
        tokens = text.split()
        vals: list[int] = []
        for tok in tokens:
            try:
                vals.append(int(tok))
            except ValueError:
                break
        if len(vals) == len(all_node_ids):
            return {nid: v for nid, v in zip(all_node_ids, vals, strict=True)}
        if vals and len(vals) >= (max(all_node_ids) + 1 if all_node_ids else 0):
            return {nid: vals[nid] for nid in all_node_ids}
    return {nid: (10 if nid == self_id else 20) for nid in all_node_ids}


def _fmt_gib(nbytes: int) -> str:
    if nbytes <= 0:
        return "0 GiB (memoryless)"
    gib = nbytes / float(1 << 30)
    if gib >= 10.0:
        return f"{gib:.1f} GiB"
    return f"{gib:.2f} GiB"


def _normalize_role(role: str) -> str:
    key = str(role or "").strip().lower()
    norm = _ROLE_ALIASES.get(key)
    if norm is None:
        raise ValueError(f"Unknown NUMA placement role {role!r}; expected 'gpu_feeder' or 'cpu_offload'")
    return norm


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NumaNodeInfo:
    """Static and live-memory summary for a single NUMA node."""

    node_id: int
    cpus: tuple[int, ...]
    mem_total_bytes: int
    mem_free_bytes: int
    distances: dict[int, int]

    @property
    def has_memory(self) -> bool:
        return self.mem_total_bytes > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": int(self.node_id),
            "cpus": list(self.cpus),
            "cpulist": format_id_list(self.cpus),
            "cpu_count": len(self.cpus),
            "has_memory": self.has_memory,
            "mem_total_bytes": int(self.mem_total_bytes),
            "mem_free_bytes": int(self.mem_free_bytes),
            "distances": {str(k): int(v) for k, v in sorted(self.distances.items())},
        }

    def explain(self) -> str:
        cpu_s = format_id_list(self.cpus) if self.cpus else "none"
        mem_s = _fmt_gib(self.mem_total_bytes)
        if self.has_memory:
            free_gib = self.mem_free_bytes / float(1 << 30)
            mem_s = f"{mem_s} ({free_gib:.1f} GiB free)"
        dist_s = " ".join(f"{k}:{v}" for k, v in sorted(self.distances.items()))
        return f"node {self.node_id}: cpus=[{cpu_s}] ({len(self.cpus)}) | ram={mem_s} | dist=[{dist_s}]"


@dataclass(frozen=True)
class GpuLocalityInfo:
    """PCIe / NUMA locality summary for one GPU."""

    device_index: int
    name: str
    pci_bus_id: str
    reported_numa_node: int
    local_cpus: tuple[int, ...]
    preferred_mem_nodes: tuple[int, ...]
    effective_node: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_index": int(self.device_index),
            "name": self.name,
            "pci_bus_id": self.pci_bus_id,
            "reported_numa_node": int(self.reported_numa_node),
            "local_cpus": list(self.local_cpus),
            "local_cpulist": format_id_list(self.local_cpus),
            "preferred_mem_nodes": list(self.preferred_mem_nodes),
            "effective_node": self.effective_node,
        }

    def explain(self) -> str:
        bus = self.pci_bus_id or "unknown-pci"
        eff = "none" if self.effective_node is None else str(self.effective_node)
        mem = format_id_list(self.preferred_mem_nodes) if self.preferred_mem_nodes else "none"
        cpus = format_id_list(self.local_cpus) if self.local_cpus else "none"
        return (
            f"GPU {self.device_index}: {self.name} ({bus}) | reported_node={self.reported_numa_node} "
            f"| effective_node={eff} | mem_nodes=[{mem}] | local_cpus=[{cpus}]"
        )


@dataclass(frozen=True)
class NumaTopology:
    """Detected host NUMA topology, GPU locality mapping, and deterministic hardware fingerprint."""

    nodes: tuple[NumaNodeInfo, ...]
    gpus: tuple[GpuLocalityInfo, ...]
    online_cpus: tuple[int, ...]
    platform: str
    fingerprint: str
    warnings: tuple[str, ...] = ()

    def node(self, node_id: int) -> NumaNodeInfo | None:
        for n in self.nodes:
            if n.node_id == node_id:
                return n
        return None

    def gpu(self, device_index: int) -> GpuLocalityInfo | None:
        for g in self.gpus:
            if g.device_index == device_index:
                return g
        return None

    def memory_nodes(self) -> tuple[NumaNodeInfo, ...]:
        return tuple(n for n in self.nodes if n.has_memory)

    def memoryless_nodes(self) -> tuple[NumaNodeInfo, ...]:
        return tuple(n for n in self.nodes if not n.has_memory)

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "fingerprint": self.fingerprint,
            "online_cpus": list(self.online_cpus),
            "online_cpulist": format_id_list(self.online_cpus),
            "nodes": [n.to_dict() for n in self.nodes],
            "gpus": [g.to_dict() for g in self.gpus],
            "warnings": list(self.warnings),
        }

    def explain(self) -> str:
        mem_n = len(self.memory_nodes())
        ml_n = len(self.memoryless_nodes())
        ml_tag = f", {ml_n} memoryless" if ml_n else ""
        lines = [
            f"NUMA Topology ({self.platform}, fingerprint={self.fingerprint}): "
            f"{len(self.nodes)} node(s) ({mem_n} RAM{ml_tag}), "
            f"{len(self.online_cpus)} online CPU(s) [{format_id_list(self.online_cpus)}], "
            f"{len(self.gpus)} GPU(s)"
        ]
        for n in self.nodes:
            lines.append(f"  {n.explain()}")
        if self.gpus:
            for g in self.gpus:
                lines.append(f"  {g.explain()}")
        else:
            lines.append("  GPUs: none detected")
        for w in self.warnings:
            lines.append(f"  WARN: {w}")
        return "\n".join(lines)


@dataclass(frozen=True)
class NumaPlacement:
    """Planned CPU and memory NUMA binding for a ``gpu_feeder`` or ``cpu_offload`` process."""

    role: str
    device_index: int | None
    cpus: tuple[int, ...]
    mem_nodes: tuple[int, ...]
    preferred_node: int | None
    source: str
    numactl_args: tuple[str, ...]
    warnings: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "device_index": self.device_index,
            "cpus": list(self.cpus),
            "cpulist": format_id_list(self.cpus),
            "mem_nodes": list(self.mem_nodes),
            "preferred_node": self.preferred_node,
            "source": self.source,
            "numactl_args": list(self.numactl_args),
            "warnings": list(self.warnings),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NumaPlacement:
        dev = data.get("device_index")
        pref = data.get("preferred_node")
        return cls(
            role=str(data["role"]),
            device_index=(None if dev is None else int(dev)),
            cpus=tuple(int(c) for c in data.get("cpus", ())),
            mem_nodes=tuple(int(n) for n in data.get("mem_nodes", ())),
            preferred_node=(None if pref is None else int(pref)),
            source=str(data.get("source", "config")),
            numactl_args=tuple(str(a) for a in data.get("numactl_args", ())),
            warnings=tuple(str(w) for w in data.get("warnings", ())),
            reason=str(data.get("reason", "")),
        )

    def explain(self) -> str:
        dev_s = f" gpu={self.device_index}" if self.device_index is not None else ""
        cpus_s = format_id_list(self.cpus) if self.cpus else "none"
        mem_s = format_id_list(self.mem_nodes) if self.mem_nodes else "default"
        nc_s = "numactl " + " ".join(self.numactl_args) if self.numactl_args else "(no numactl args)"
        lines = [
            f"NumaPlacement(role={self.role}{dev_s}, source={self.source}): "
            f"cpus=[{cpus_s}] ({len(self.cpus)}), mem_nodes=[{mem_s}], preferred={self.preferred_node}",
            f"  reason:  {self.reason}",
            f"  numactl: {nc_s}",
        ]
        for w in self.warnings:
            lines.append(f"  WARN:    {w}")
        return "\n".join(lines)


@dataclass(frozen=True)
class NodeTransferMeasurement:
    """Empirical pinned host<->GPU transfer performance from one RAM-bearing NUMA node."""

    mem_node: int
    cpu_node: int
    cpus: tuple[int, ...]
    htod_gbps: float
    dtoh_gbps: float
    small_htod_us: float
    small_dtoh_us: float
    samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mem_node": int(self.mem_node),
            "cpu_node": int(self.cpu_node),
            "cpus": list(self.cpus),
            "cpulist": format_id_list(self.cpus),
            "htod_gbps": round(float(self.htod_gbps), 4),
            "dtoh_gbps": round(float(self.dtoh_gbps), 4),
            "small_htod_us": round(float(self.small_htod_us), 3),
            "small_dtoh_us": round(float(self.small_dtoh_us), 3),
            "samples": int(self.samples),
        }

    def explain(self) -> str:
        return (
            f"mem_node={self.mem_node} (cpu_node={self.cpu_node}, cpus=[{format_id_list(self.cpus)}]): "
            f"HtoD={self.htod_gbps:.2f} GB/s | DtoH={self.dtoh_gbps:.2f} GB/s | "
            f"small_HtoD={self.small_htod_us:.2f} us | small_DtoH={self.small_dtoh_us:.2f} us "
            f"(n={self.samples})"
        )


@dataclass(frozen=True)
class GpuTransferBenchmark:
    """Empirical host<->GPU transfer probe across all RAM-bearing NUMA nodes for one GPU."""

    device_index: int
    gpu_name: str
    pci_bus_id: str
    reported_numa_node: int
    best_node: int
    measurements: tuple[NodeTransferMeasurement, ...]
    speedup_htod_vs_worst: float
    speedup_latency_vs_worst: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "device_index": int(self.device_index),
            "gpu_name": self.gpu_name,
            "pci_bus_id": self.pci_bus_id,
            "reported_numa_node": int(self.reported_numa_node),
            "best_node": int(self.best_node),
            "measurements": [m.to_dict() for m in self.measurements],
            "speedup_htod_vs_worst": round(float(self.speedup_htod_vs_worst), 4),
            "speedup_latency_vs_worst": round(float(self.speedup_latency_vs_worst), 4),
        }

    def explain(self) -> str:
        bus = self.pci_bus_id or "unknown-pci"
        lines = [
            f"GPU {self.device_index}: {self.gpu_name} ({bus}) | "
            f"reported_node={self.reported_numa_node} | best_node={self.best_node} | "
            f"HtoD speedup={self.speedup_htod_vs_worst:.2f}x | latency speedup={self.speedup_latency_vs_worst:.2f}x"
        ]
        for m in self.measurements:
            star = " *BEST*" if m.mem_node == self.best_node else ""
            lines.append(f"  {m.explain()}{star}")
        return "\n".join(lines)


@dataclass(frozen=True)
class NumaConfig:
    """Persisted host NUMA placement configuration bound to a topology fingerprint."""

    schema_version: int
    topology_fingerprint: str
    generated_at: str
    gpu_feeders: dict[int, NumaPlacement]
    cpu_offload: NumaPlacement
    measured: bool
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "topology_fingerprint": self.topology_fingerprint,
            "generated_at": self.generated_at,
            "measured": bool(self.measured),
            "gpu_feeders": {str(k): v.to_dict() for k, v in sorted(self.gpu_feeders.items())},
            "cpu_offload": self.cpu_offload.to_dict(),
            "notes": list(self.notes),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NumaConfig:
        ver = int(data.get("schema_version", 0))
        if ver != SCHEMA_VERSION:
            raise ValueError(f"Unsupported sleek NUMA config schema_version={ver} (expected {SCHEMA_VERSION})")
        feeders_raw = data.get("gpu_feeders") or {}
        feeders = {int(k): NumaPlacement.from_dict(v) for k, v in feeders_raw.items()}
        offload = NumaPlacement.from_dict(data["cpu_offload"])
        return cls(
            schema_version=ver,
            topology_fingerprint=str(data["topology_fingerprint"]),
            generated_at=str(data.get("generated_at", "")),
            gpu_feeders=feeders,
            cpu_offload=offload,
            measured=bool(data.get("measured", False)),
            notes=tuple(str(n) for n in data.get("notes", ())),
        )

    def explain(self) -> str:
        mode = "measured" if self.measured else "topology"
        lines = [
            f"NumaConfig(v{self.schema_version}, fingerprint={self.topology_fingerprint}, "
            f"mode={mode}, generated_at={self.generated_at})"
        ]
        for idx, pl in sorted(self.gpu_feeders.items()):
            lines.append(f"  [gpu_feeder:{idx}] {pl.explain().splitlines()[0]}")
        lines.append(f"  [cpu_offload]  {self.cpu_offload.explain().splitlines()[0]}")
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


@dataclass(frozen=True)
class AppliedNumaBinding:
    """Result of ``sleek.numa.apply(...)``; supports ``with`` context manager and ``.restore()``."""

    placement: NumaPlacement
    prev_cpus: tuple[int, ...] | None
    cpu_applied: bool
    mem_applied: bool
    mem_policy: str
    warnings: tuple[str, ...]

    def restore(self) -> None:
        """Restore previous CPU affinity (if changed) and reset NUMA memory policy to ``MPOL_DEFAULT``."""
        if self.cpu_applied and self.prev_cpus is not None and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, set(self.prev_cpus))
            except OSError:
                pass
        if self.mem_applied:
            _syscall_set_mempolicy(_MPOL_DEFAULT, None)

    def __enter__(self) -> AppliedNumaBinding:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.restore()

    def to_dict(self) -> dict[str, Any]:
        return {
            "placement": self.placement.to_dict(),
            "prev_cpus": list(self.prev_cpus) if self.prev_cpus is not None else None,
            "cpu_applied": bool(self.cpu_applied),
            "mem_applied": bool(self.mem_applied),
            "mem_policy": self.mem_policy,
            "warnings": list(self.warnings),
        }

    def explain(self) -> str:
        cpu_st = "applied" if self.cpu_applied else "skipped"
        mem_st = f"applied ({self.mem_policy})" if self.mem_applied else f"skipped ({self.mem_policy})"
        lines = [
            f"AppliedNumaBinding(role={self.placement.role}, cpu={cpu_st}, mem={mem_st})",
            f"  cpus=[{format_id_list(self.placement.cpus)}] | mem_nodes=[{format_id_list(self.placement.mem_nodes)}]",
        ]
        for w in self.warnings:
            lines.append(f"  WARN: {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Process state & Linux kernel binding helpers
# ---------------------------------------------------------------------------


def default_config_path() -> Path:
    """Return default NUMA config path: ``$SLEEK_NUMA_CONFIG`` or ``~/.config/sleek/numa.json``."""
    env = os.environ.get("SLEEK_NUMA_CONFIG", "").strip()
    if env:
        return Path(env).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "sleek" / "numa.json"


def current_cpu_affinity() -> tuple[int, ...] | None:
    """Return the calling thread's allowed CPU IDs, or ``None`` if unsupported on this OS."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    try:
        return tuple(sorted(os.sched_getaffinity(0)))
    except OSError:
        return None


def current_mems_allowed() -> tuple[int, ...] | None:
    """Return NUMA memory nodes allowed by the process's Linux cpuset (``/proc/self/status``), or ``None``."""
    if sys.platform != "linux":
        return None
    txt = _read_text(Path("/proc/self/status"))
    if not txt:
        return None
    for line in txt.splitlines():
        if line.startswith("Mems_allowed_list:"):
            _, _, val = line.partition(":")
            nodes = parse_id_list(val)
            return nodes if nodes else None
    return None


def _build_nodemask(node_ids: Sequence[int]) -> tuple[Any, int]:
    bits = ctypes.sizeof(ctypes.c_ulong) * 8
    max_id = max(node_ids)
    n_words = (max_id // bits) + 1
    mask = (ctypes.c_ulong * n_words)()
    for nid in node_ids:
        if nid < 0:
            raise ValueError(f"NUMA node ID must be >= 0, got {nid}")
        mask[nid // bits] |= 1 << (nid % bits)
    # Linux kernel set_mempolicy decrements maxnode by 1 when sizing the nodemask bitvector.
    maxnode = n_words * bits + 1
    return mask, maxnode


def _syscall_set_mempolicy(mode: int, node_ids: Sequence[int] | None) -> tuple[bool, int]:
    """Invoke Linux ``SYS_set_mempolicy`` directly via ``ctypes`` (zero ``numactl`` dependency).

    Returns ``(ok, err_no)`` where ``err_no == 0`` on success.
    """
    if sys.platform != "linux":
        return (False, errno.ENOSYS)
    arch = platform.machine().lower()
    sysno = _SYS_SET_MEMPOLICY_BY_ARCH.get(arch)
    if sysno is None:
        return (False, errno.ENOSYS)
    try:
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
        except OSError:
            libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return (False, errno.ENOSYS)

    syscall = libc.syscall
    syscall.restype = ctypes.c_long

    if mode == _MPOL_DEFAULT or not node_ids:
        ctypes.set_errno(0)
        ret = syscall(
            ctypes.c_long(sysno),
            ctypes.c_int(_MPOL_DEFAULT),
            ctypes.c_void_p(0),
            ctypes.c_ulong(0),
        )
    else:
        mask, maxnode = _build_nodemask(node_ids)
        ctypes.set_errno(0)
        ret = syscall(
            ctypes.c_long(sysno),
            ctypes.c_int(mode),
            ctypes.byref(mask),
            ctypes.c_ulong(maxnode),
        )
    if int(ret) == 0:
        return (True, 0)
    err = int(ctypes.get_errno())
    return (False, err if err != 0 else errno.EPERM)


# ---------------------------------------------------------------------------
# GPU & sysfs discovery
# ---------------------------------------------------------------------------


def _probe_cuda_gpus_via_libcuda() -> list[tuple[int, str, str]] | None:
    """Query visible CUDA devices via ``libcuda.so.1`` without creating any CUDA context.

    Returns ``[(device_index, name, normalized_pci_bus_id), ...]``, or ``None`` if ``libcuda.so.1``
    cannot be loaded (allowing sysfs fallback).
    """
    lib = None
    for libname in ("libcuda.so.1", "libcuda.so"):
        try:
            lib = ctypes.CDLL(libname)
            break
        except OSError:
            continue
    if lib is None:
        return None
    try:
        cu_init = lib.cuInit
        cu_init.argtypes = [ctypes.c_uint]
        cu_init.restype = ctypes.c_int

        cu_count = lib.cuDeviceGetCount
        cu_count.argtypes = [ctypes.POINTER(ctypes.c_int)]
        cu_count.restype = ctypes.c_int

        cu_get = lib.cuDeviceGet
        cu_get.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
        cu_get.restype = ctypes.c_int

        cu_name = lib.cuDeviceGetName
        cu_name.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu_name.restype = ctypes.c_int

        cu_pci = lib.cuDeviceGetPCIBusId
        cu_pci.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        cu_pci.restype = ctypes.c_int
    except AttributeError:
        return None

    rc = int(cu_init(0))
    if rc == 100:  # CUDA_ERROR_NO_DEVICE
        return []
    if rc != 0:
        return None

    cnt = ctypes.c_int(0)
    if int(cu_count(ctypes.byref(cnt))) != 0:
        return None

    devices: list[tuple[int, str, str]] = []
    name_buf = ctypes.create_string_buffer(256)
    pci_buf = ctypes.create_string_buffer(64)
    for idx in range(max(0, int(cnt.value))):
        dev = ctypes.c_int(0)
        if int(cu_get(ctypes.byref(dev), idx)) != 0:
            continue
        name = f"CUDA GPU {idx}"
        if int(cu_name(name_buf, len(name_buf), dev.value)) == 0:
            raw_name = name_buf.value.decode("utf-8", errors="replace").strip()
            if raw_name:
                name = raw_name
        bus_id = ""
        if int(cu_pci(pci_buf, len(pci_buf), dev.value)) == 0:
            bus_id = _normalize_pci_bus_id(pci_buf.value.decode("utf-8", errors="replace"))
        devices.append((idx, name, bus_id))
    return devices


def _scan_sysfs_nvidia_gpus(sysfs: Path, *, cuda_visible_devices: str | None = None) -> list[tuple[int, str, str]]:
    """Discover NVIDIA VGA/3D PCI GPUs from ``<sysfs>/bus/pci/devices/*`` (skipping audio/USB functions)."""
    if cuda_visible_devices is not None:
        cvd = cuda_visible_devices.strip()
        if cvd == "" or cvd.lower() in ("-1", "nodevfiles"):
            return []

    pci_dir = sysfs / "bus" / "pci" / "devices"
    if not pci_dir.is_dir():
        return []

    found: list[tuple[str, str]] = []
    try:
        entries = sorted(pci_dir.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    for dev_dir in entries:
        vendor = (_read_text(dev_dir / "vendor") or "").lower()
        if vendor != "0x10de":
            continue
        pci_class = (_read_text(dev_dir / "class") or "").lower()
        # Accept 0x0300xx (VGA controller) and 0x0302xx (3D controller); skip 0x0403xx (audio), 0x0c03xx (USB).
        if not (pci_class.startswith("0x0300") or pci_class.startswith("0x0302")):
            continue
        bus_id = _normalize_pci_bus_id(dev_dir.name)
        dev_id = (_read_text(dev_dir / "device") or "").lower()
        label = _read_text(dev_dir / "product_name") or _read_text(dev_dir / "label")
        if label:
            name = label
        elif dev_id:
            name = f"NVIDIA GPU ({dev_id})"
        else:
            name = f"NVIDIA GPU ({bus_id})"
        found.append((name, bus_id))

    if cuda_visible_devices is not None:
        cvd = cuda_visible_devices.strip()
        if cvd:
            remapped: list[tuple[str, str]] = []
            tokens = [t.strip() for t in cvd.split(",") if t.strip()]
            if tokens and all(re.fullmatch(r"\d+", t) for t in tokens):
                for tok in tokens:
                    idx = int(tok)
                    if 0 <= idx < len(found):
                        remapped.append(found[idx])
                found = remapped

    return [(i, name, bus_id) for i, (name, bus_id) in enumerate(found)]


def _closest_memory_nodes(
    origin_node: int,
    nodes_by_id: dict[int, NumaNodeInfo],
    mem_nodes: Sequence[NumaNodeInfo],
) -> tuple[int, ...]:
    """Return RAM-bearing node ID(s) with minimum SLIT distance from ``origin_node``."""
    if not mem_nodes:
        return ()
    origin = nodes_by_id.get(origin_node)
    if origin is None:
        return tuple(n.node_id for n in mem_nodes)
    if origin.has_memory:
        return (origin.node_id,)
    scored = [(origin.distances.get(n.node_id, 255), n.node_id) for n in mem_nodes]
    min_dist = min(d for d, _ in scored)
    return tuple(nid for d, nid in sorted(scored) if d == min_dist)


def _infer_node_from_cpus(
    local_cpus: tuple[int, ...],
    online_cpus: tuple[int, ...],
    nodes: Sequence[NumaNodeInfo],
) -> int | None:
    """When ACPI reports ``numa_node == -1``, infer a node if ``local_cpus`` tightly matches one node."""
    if not local_cpus or not nodes:
        return None
    loc_set = set(local_cpus)
    if online_cpus and loc_set >= set(online_cpus) and len(nodes) > 1:
        # local_cpulist lists every CPU on the machine -> uninformative.
        return None
    overlapping = [n for n in nodes if n.cpus and (set(n.cpus) & loc_set)]
    if len(overlapping) == 1:
        return overlapping[0].node_id
    if overlapping:
        # Pick node with highest fraction of overlap, preferring RAM-bearing ties.
        overlapping.sort(
            key=lambda n: (
                len(set(n.cpus) & loc_set),
                1 if n.has_memory else 0,
                -n.node_id,
            ),
            reverse=True,
        )
        return overlapping[0].node_id
    return None


def _resolve_gpu_locality(
    raw_gpu: tuple[int, str, str] | dict[str, Any] | GpuLocalityInfo,
    *,
    sysfs: Path,
    nodes: tuple[NumaNodeInfo, ...],
    online_cpus: tuple[int, ...],
    warnings_out: list[str],
) -> GpuLocalityInfo:
    if isinstance(raw_gpu, GpuLocalityInfo):
        return raw_gpu

    if isinstance(raw_gpu, dict):
        dev_idx = int(raw_gpu["device_index"])
        name = str(raw_gpu.get("name", f"GPU {dev_idx}"))
        bus_id = _normalize_pci_bus_id(str(raw_gpu.get("pci_bus_id", "")))
        explicit_numa = raw_gpu.get("reported_numa_node")
        explicit_cpus = raw_gpu.get("local_cpus")
    else:
        dev_idx, name, bus_id = int(raw_gpu[0]), str(raw_gpu[1]), _normalize_pci_bus_id(str(raw_gpu[2]))
        explicit_numa = None
        explicit_cpus = None

    nodes_by_id = {n.node_id: n for n in nodes}
    mem_nodes = tuple(n for n in nodes if n.has_memory)

    reported = -1
    pci_dir = (sysfs / "bus" / "pci" / "devices" / bus_id) if bus_id else None
    if explicit_numa is not None:
        reported = int(explicit_numa)
    elif pci_dir is not None and pci_dir.is_dir():
        raw_n = _read_text(pci_dir / "numa_node")
        if raw_n is not None:
            try:
                reported = int(raw_n)
            except ValueError:
                reported = -1

    local_cpus: tuple[int, ...] = ()
    if explicit_cpus is not None:
        local_cpus = (
            parse_id_list(explicit_cpus)
            if isinstance(explicit_cpus, str)
            else tuple(sorted(int(c) for c in explicit_cpus))
        )
    elif pci_dir is not None and pci_dir.is_dir():
        raw_cl = _read_text(pci_dir / "local_cpulist")
        if raw_cl:
            local_cpus = parse_id_list(raw_cl)
    if online_cpus and local_cpus:
        online_set = set(online_cpus)
        filtered = tuple(c for c in local_cpus if c in online_set)
        if filtered:
            local_cpus = filtered

    effective_node: int | None = None
    preferred_mem: tuple[int, ...] = ()

    if reported in nodes_by_id:
        rep_node = nodes_by_id[reported]
        if rep_node.has_memory:
            effective_node = reported
            preferred_mem = (reported,)
        else:
            preferred_mem = _closest_memory_nodes(reported, nodes_by_id, mem_nodes)
            if preferred_mem:
                effective_node = preferred_mem[0]
                dist = rep_node.distances.get(effective_node, -1)
                dist_tag = f" (SLIT distance {dist})" if dist >= 0 else ""
                warnings_out.append(
                    f"GPU {dev_idx} ({bus_id or name}) reported memoryless NUMA node {reported} (0 B RAM); "
                    f"resolved closest RAM-bearing node {effective_node}{dist_tag}"
                )
            else:
                effective_node = reported
                warnings_out.append(
                    f"GPU {dev_idx} ({bus_id or name}) reported node {reported} and no RAM-bearing NUMA nodes were detected"
                )
        if not local_cpus:
            local_cpus = rep_node.cpus
    else:
        # ACPI reported -1 (or unknown node outside detected node list).
        inferred = _infer_node_from_cpus(local_cpus, online_cpus, nodes)
        if inferred is not None and inferred in nodes_by_id:
            inf_node = nodes_by_id[inferred]
            preferred_mem = _closest_memory_nodes(inferred, nodes_by_id, mem_nodes)
            effective_node = preferred_mem[0] if preferred_mem else inferred
            if not inf_node.has_memory and preferred_mem:
                warnings_out.append(
                    f"GPU {dev_idx} ({bus_id or name}) reported ACPI numa_node={reported}; "
                    f"inferred memoryless node {inferred} from PCI local_cpulist and resolved closest RAM node {effective_node}"
                )
            else:
                warnings_out.append(
                    f"GPU {dev_idx} ({bus_id or name}) reported ACPI numa_node={reported}; "
                    f"inferred node {effective_node} from PCI local_cpulist"
                )
        else:
            preferred_mem = tuple(n.node_id for n in mem_nodes)
            if preferred_mem:
                effective_node = preferred_mem[0]
            elif nodes:
                effective_node = nodes[0].node_id
            if len(nodes) > 1:
                warnings_out.append(
                    f"GPU {dev_idx} ({bus_id or name}) reported ACPI numa_node={reported} with no distinguishing "
                    f"local_cpulist; run 'sleek numa probe --save' to measure empirical PCIe/NUMA locality"
                )
            if not local_cpus and effective_node is not None and effective_node in nodes_by_id:
                local_cpus = nodes_by_id[effective_node].cpus

    return GpuLocalityInfo(
        device_index=dev_idx,
        name=name,
        pci_bus_id=bus_id,
        reported_numa_node=reported,
        local_cpus=local_cpus,
        preferred_mem_nodes=preferred_mem,
        effective_node=effective_node,
    )


def _compute_fingerprint(
    plat: str,
    online_cpus: tuple[int, ...],
    nodes: tuple[NumaNodeInfo, ...],
    gpus: tuple[GpuLocalityInfo, ...],
) -> str:
    payload = {
        "platform": plat,
        "online_cpus": list(online_cpus),
        "nodes": [
            {
                "id": n.node_id,
                "cpus": list(n.cpus),
                "mem_mib": n.mem_total_bytes // (1 << 20),
                "has_memory": n.has_memory,
                "distances": sorted(n.distances.items()),
            }
            for n in nodes
        ],
        "gpus": [
            {
                "idx": g.device_index,
                "bus": g.pci_bus_id,
                "name": g.name,
                "reported": g.reported_numa_node,
            }
            for g in gpus
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def detect_topology(
    sysfs_root: str | os.PathLike[str] = "/sys",
    *,
    gpus: Sequence[GpuLocalityInfo | dict[str, Any] | tuple[int, str, str]] | None = None,
    probe_cuda: bool | None = None,
    cuda_visible_devices: str | None = None,
) -> NumaTopology:
    """Detect host NUMA nodes, memoryless dies, SLIT distances, and GPU PCIe locality.

    ``sysfs_root`` can be pointed at a synthetic sysfs directory tree for deterministic pure-CPU tests;
    when ``sysfs_root`` is not ``/sys``, host ``libcuda.so.1`` and host ``CUDA_VISIBLE_DEVICES`` are never consulted
    unless explicitly requested.
    """
    sysfs = Path(sysfs_root)
    is_live_sysfs = str(sysfs) == "/sys"
    plat = f"{sys.platform}-{platform.machine().lower()}"
    warnings_out: list[str] = []

    # 1. Online CPUs
    online_txt = _read_text(sysfs / "devices" / "system" / "cpu" / "online")
    online_cpus = parse_id_list(online_txt) if online_txt else ()
    if not online_cpus:
        if is_live_sysfs:
            aff = current_cpu_affinity()
            if aff:
                online_cpus = aff
            else:
                cnt = os.cpu_count() or 1
                online_cpus = tuple(range(cnt))
        else:
            online_cpus = ()

    # 2. NUMA nodes from <sysfs>/devices/system/node/node*
    node_root = sysfs / "devices" / "system" / "node"
    node_dirs: list[tuple[int, Path]] = []
    if node_root.is_dir():
        try:
            for entry in node_root.iterdir():
                if entry.is_dir() and entry.name.startswith("node"):
                    suffix = entry.name[4:]
                    if suffix.isdigit():
                        node_dirs.append((int(suffix), entry))
        except OSError:
            node_dirs = []
    node_dirs.sort(key=lambda pair: pair[0])
    all_node_ids = [nid for nid, _ in node_dirs]

    nodes_list: list[NumaNodeInfo] = []
    for nid, ndir in node_dirs:
        cpus = parse_id_list(_read_text(ndir / "cpulist") or "")
        mem_total, mem_free = _parse_meminfo_bytes(_read_text(ndir / "meminfo"))
        dists = _parse_distances(_read_text(ndir / "distance"), all_node_ids, nid)
        nodes_list.append(
            NumaNodeInfo(
                node_id=nid,
                cpus=cpus,
                mem_total_bytes=mem_total,
                mem_free_bytes=mem_free,
                distances=dists,
            )
        )

    if not nodes_list:
        # Non-Linux OS or container without sysfs NUMA exposure: synthesize single UMA node 0.
        if not online_cpus:
            online_cpus = tuple(range(os.cpu_count() or 1))
        total_mem = 0
        free_mem = 0
        if is_live_sysfs and sys.platform == "linux":
            total_mem, free_mem = _parse_meminfo_bytes(_read_text(Path("/proc/meminfo")))
        if total_mem == 0:
            try:
                pages = os.sysconf("SC_PHYS_PAGES")
                psize = os.sysconf("SC_PAGE_SIZE")
                if pages > 0 and psize > 0:
                    total_mem = int(pages * psize)
            except (AttributeError, OSError, ValueError):
                total_mem = 0
        warnings_out.append(f"NUMA sysfs not available under {sysfs}; treating host as single UMA node 0")
        nodes_list.append(
            NumaNodeInfo(
                node_id=0,
                cpus=online_cpus,
                mem_total_bytes=total_mem,
                mem_free_bytes=free_mem,
                distances={0: 10},
            )
        )
    elif not online_cpus:
        online_cpus = tuple(sorted({c for n in nodes_list for c in n.cpus}))

    nodes = tuple(nodes_list)

    # 3. GPU discovery
    raw_gpus: Sequence[GpuLocalityInfo | dict[str, Any] | tuple[int, str, str]]
    if gpus is not None:
        raw_gpus = list(gpus)
    else:
        eff_probe_cuda = (is_live_sysfs and sys.platform == "linux") if probe_cuda is None else bool(probe_cuda)
        eff_cvd = (
            os.environ.get("CUDA_VISIBLE_DEVICES")
            if (cuda_visible_devices is None and is_live_sysfs)
            else cuda_visible_devices
        )
        cuda_devs: list[tuple[int, str, str]] | None = None
        if eff_probe_cuda:
            if eff_cvd is not None and eff_cvd.strip() in ("", "-1", "NoDevFiles"):
                cuda_devs = []
            else:
                cuda_devs = _probe_cuda_gpus_via_libcuda()
        if cuda_devs is not None:
            raw_gpus = cuda_devs
        else:
            raw_gpus = _scan_sysfs_nvidia_gpus(sysfs, cuda_visible_devices=eff_cvd)

    resolved_gpus = tuple(
        _resolve_gpu_locality(
            rg,
            sysfs=sysfs,
            nodes=nodes,
            online_cpus=online_cpus,
            warnings_out=warnings_out,
        )
        for rg in raw_gpus
    )

    fp = _compute_fingerprint(plat, online_cpus, nodes, resolved_gpus)
    return NumaTopology(
        nodes=nodes,
        gpus=resolved_gpus,
        online_cpus=online_cpus,
        platform=plat,
        fingerprint=fp,
        warnings=tuple(warnings_out),
    )


# ---------------------------------------------------------------------------
# Placement planning
# ---------------------------------------------------------------------------


def _partition_cpus_for_sibling(cpus: tuple[int, ...], rank: int, count: int) -> tuple[int, ...]:
    """Partition ``cpus`` into ``count`` disjoint slices, respecting symmetric SMT thread runs when present."""
    if count <= 1 or not cpus:
        return cpus
    if len(cpus) < count:
        return cpus

    # Split sorted CPU IDs into consecutive runs (e.g. primary threads 6-11 and SMT siblings 30-35).
    runs: list[list[int]] = []
    cur_run: list[int] = [cpus[0]]
    for c in cpus[1:]:
        if c == cur_run[-1] + 1:
            cur_run.append(c)
        else:
            runs.append(cur_run)
            cur_run = [c]
    runs.append(cur_run)

    # If all consecutive runs have identical length >= count (single contiguous block OR symmetric N-way SMT),
    # slice each run identically so sibling GPUs own disjoint physical cores + their matching SMT threads.
    if len({len(r) for r in runs}) == 1 and len(runs[0]) >= count:
        chosen: list[int] = []
        rlen = len(runs[0])
        lo = (rank * rlen) // count
        hi = ((rank + 1) * rlen) // count
        for r in runs:
            chosen.extend(r[lo:hi])
        return tuple(sorted(chosen))

    # Irregular topology fallback: balanced contiguous slice.
    n = len(cpus)
    lo = (rank * n) // count
    hi = ((rank + 1) * n) // count
    return cpus[lo:hi]


def _build_numactl_args(
    cpus: tuple[int, ...],
    mem_nodes: tuple[int, ...],
    topology: NumaTopology,
) -> tuple[str, ...]:
    args: list[str] = []
    if cpus:
        cpu_set = set(cpus)
        whole_nodes = [n.node_id for n in topology.nodes if n.cpus and set(n.cpus).issubset(cpu_set)]
        whole_union = {c for nid in whole_nodes for c in (topology.node(nid).cpus if topology.node(nid) else ())}
        if whole_nodes and whole_union == cpu_set:
            args.append(f"--cpunodebind={format_id_list(whole_nodes)}")
        else:
            args.append(f"--physcpubind={format_id_list(cpus)}")
    if mem_nodes:
        args.append(f"--membind={format_id_list(mem_nodes)}")
    return tuple(args)


def _plan_from_topology(
    topology: NumaTopology,
    *,
    device: int | None,
    role: str,
    share_gpu_siblings: bool,
    source: str,
    extra_warnings: Sequence[str] = (),
) -> NumaPlacement:
    warnings_out = list(extra_warnings)
    mem_nodes_all = tuple(n.node_id for n in topology.memory_nodes())

    if role == "gpu_feeder":
        dev_idx = 0 if device is None else int(device)
        if not topology.gpus:
            first_mem = topology.memory_nodes()[0] if topology.memory_nodes() else topology.nodes[0]
            cpus = first_mem.cpus or topology.online_cpus
            m_nodes = (first_mem.node_id,) if first_mem.has_memory else mem_nodes_all
            pref = m_nodes[0] if m_nodes else None
            warnings_out.append(f"No GPU detected for device {dev_idx}; falling back to node {first_mem.node_id}")
            return NumaPlacement(
                role="gpu_feeder",
                device_index=dev_idx,
                cpus=cpus,
                mem_nodes=m_nodes,
                preferred_node=pref,
                source=source,
                numactl_args=_build_numactl_args(cpus, m_nodes, topology),
                warnings=tuple(warnings_out),
                reason=f"no GPU detected; defaulted to node {first_mem.node_id}",
            )

        gpu = topology.gpu(dev_idx)
        if gpu is None:
            avail = [g.device_index for g in topology.gpus]
            raise ValueError(f"GPU device {dev_idx} not found in detected topology (available: {avail})")

        eff_node_id = gpu.effective_node
        eff_node = topology.node(eff_node_id) if eff_node_id is not None else None

        # Choose RAM-bearing memory nodes closest to GPU (never a memoryless die).
        m_nodes = tuple(nid for nid in gpu.preferred_mem_nodes if (topology.node(nid) and topology.node(nid).has_memory))
        if not m_nodes:
            m_nodes = mem_nodes_all
        pref = m_nodes[0] if m_nodes else None

        # Choose local CPUs on the GPU's effective local node (fallback to PCI local_cpus / online_cpus).
        if eff_node is not None and eff_node.cpus:
            base_cpus = eff_node.cpus
        elif gpu.local_cpus:
            base_cpus = gpu.local_cpus
        else:
            base_cpus = topology.online_cpus

        # Partition local cores across sibling GPUs sharing the same effective local node.
        siblings = sorted(g.device_index for g in topology.gpus if g.effective_node == eff_node_id and eff_node_id is not None)
        sibling_note = ""
        if share_gpu_siblings and len(siblings) > 1:
            rank = siblings.index(dev_idx)
            if len(base_cpus) >= len(siblings):
                cpus = _partition_cpus_for_sibling(base_cpus, rank, len(siblings))
                sibling_note = f" (partition {rank + 1}/{len(siblings)} among sibling GPUs {siblings})"
            else:
                cpus = base_cpus
                warnings_out.append(
                    f"Node {eff_node_id} has only {len(base_cpus)} CPU(s) for {len(siblings)} sibling GPUs; sharing all local CPUs"
                )
        else:
            cpus = base_cpus

        reason = (
            f"GPU {dev_idx} ({gpu.pci_bus_id or gpu.name}) local transfer station on node {eff_node_id}, "
            f"RAM node(s) [{format_id_list(m_nodes) or 'default'}]{sibling_note}"
        )
        return NumaPlacement(
            role="gpu_feeder",
            device_index=dev_idx,
            cpus=cpus,
            mem_nodes=m_nodes,
            preferred_node=pref,
            source=source,
            numactl_args=_build_numactl_args(cpus, m_nodes, topology),
            warnings=tuple(warnings_out),
            reason=reason,
        )

    # role == "cpu_offload": keep ALL GPU transfer-station nodes quiet whenever remote CPUs/RAM exist.
    gpu_nodes = sorted({g.effective_node for g in topology.gpus if g.effective_node is not None})
    gpu_node_set = set(gpu_nodes)
    remote_cpu_nodes = [n for n in topology.nodes if n.node_id not in gpu_node_set and n.cpus]
    remote_mem_nodes = [n for n in topology.nodes if n.node_id not in gpu_node_set and n.has_memory]

    if len(topology.nodes) <= 1:
        cpus = topology.online_cpus
        m_nodes = mem_nodes_all
        pref = m_nodes[0] if m_nodes else None
        return NumaPlacement(
            role="cpu_offload",
            device_index=device,
            cpus=cpus,
            mem_nodes=m_nodes,
            preferred_node=pref,
            source=source,
            numactl_args=_build_numactl_args(cpus, m_nodes, topology),
            warnings=tuple(warnings_out),
            reason="single NUMA node topology; using all online CPUs and local RAM",
        )

    if not gpu_nodes:
        cpus = topology.online_cpus
        m_nodes = mem_nodes_all
        pref = m_nodes[0] if m_nodes else None
        return NumaPlacement(
            role="cpu_offload",
            device_index=device,
            cpus=cpus,
            mem_nodes=m_nodes,
            preferred_node=pref,
            source=source,
            numactl_args=_build_numactl_args(cpus, m_nodes, topology),
            warnings=tuple(warnings_out),
            reason="no GPUs detected; using all online CPUs and RAM-bearing nodes",
        )

    if not remote_cpu_nodes:
        cpus = topology.online_cpus
        m_nodes = mem_nodes_all
        pref = m_nodes[0] if m_nodes else None
        warnings_out.append(
            f"All CPU-bearing NUMA nodes host GPUs ({format_id_list(gpu_nodes)}); cannot isolate offload CPUs"
        )
        return NumaPlacement(
            role="cpu_offload",
            device_index=device,
            cpus=cpus,
            mem_nodes=m_nodes,
            preferred_node=pref,
            source=source,
            numactl_args=_build_numactl_args(cpus, m_nodes, topology),
            warnings=tuple(warnings_out),
            reason=f"all NUMA nodes host GPUs ({format_id_list(gpu_nodes)}); falling back to all online CPUs and RAM nodes",
        )

    cpus = tuple(sorted({c for n in remote_cpu_nodes for c in n.cpus}))
    if remote_mem_nodes:
        m_nodes = tuple(n.node_id for n in remote_mem_nodes)
        pref = m_nodes[0]
        off_cpu_ids = format_id_list(n.node_id for n in remote_cpu_nodes)
        off_mem_ids = format_id_list(m_nodes)
        reason = (
            f"excluded GPU node(s) [{format_id_list(gpu_nodes)}] to keep GPU transfer station quiet; "
            f"offload CPUs on node(s) [{off_cpu_ids}], RAM on node(s) [{off_mem_ids}]"
        )
    else:
        m_nodes = mem_nodes_all
        pref = m_nodes[0] if m_nodes else None
        warnings_out.append(
            f"No remote RAM-bearing node outside GPU node(s) [{format_id_list(gpu_nodes)}]; "
            f"offload CPUs isolated while RAM shares node(s) [{format_id_list(m_nodes)}]"
        )
        reason = (
            f"excluded GPU node(s) [{format_id_list(gpu_nodes)}] from CPUs; "
            f"RAM falls back to [{format_id_list(m_nodes) or 'default'}] (remote nodes are memoryless)"
        )

    return NumaPlacement(
        role="cpu_offload",
        device_index=device,
        cpus=cpus,
        mem_nodes=m_nodes,
        preferred_node=pref,
        source=source,
        numactl_args=_build_numactl_args(cpus, m_nodes, topology),
        warnings=tuple(warnings_out),
        reason=reason,
    )


def plan_for_device(
    device: int | None = 0,
    *,
    role: str = "gpu_feeder",
    topology: NumaTopology | None = None,
    config: NumaConfig | None = None,
    share_gpu_siblings: bool = True,
    use_saved_config: bool = True,
    config_path: str | os.PathLike[str] | None = None,
) -> NumaPlacement:
    """Plan NUMA CPU and memory placement for ``role='gpu_feeder'`` or ``role='cpu_offload'``.

    Uses a saved ``NumaConfig`` when its ``topology_fingerprint`` matches the live topology; otherwise derives
    placement directly from ``topology`` (ignoring stale configs with a warning).
    """
    norm_role = _normalize_role(role)
    topo = topology if topology is not None else detect_topology()

    extra_warnings: list[str] = []
    cfg = config
    if cfg is None and use_saved_config:
        try:
            cfg = load_config(config_path)
        except Exception as exc:
            extra_warnings.append(f"Ignored unreadable saved NUMA config: {exc}")
            cfg = None

    if cfg is not None:
        if cfg.topology_fingerprint == topo.fingerprint:
            if norm_role == "gpu_feeder":
                dev_idx = 0 if device is None else int(device)
                if dev_idx in cfg.gpu_feeders:
                    return cfg.gpu_feeders[dev_idx]
            else:
                return cfg.cpu_offload
        else:
            extra_warnings.append(
                f"Saved NUMA config fingerprint {cfg.topology_fingerprint!r} does not match "
                f"live topology {topo.fingerprint!r}; ignored stale config (re-run 'sleek numa init')"
            )

    return _plan_from_topology(
        topo,
        device=device,
        role=norm_role,
        share_gpu_siblings=share_gpu_siblings,
        source="topology",
        extra_warnings=extra_warnings,
    )


# ---------------------------------------------------------------------------
# Applying bindings to current process/thread
# ---------------------------------------------------------------------------


def apply(
    placement: NumaPlacement | None = None,
    *,
    device: int | None = 0,
    role: str = "gpu_feeder",
    pin_cpu: bool = True,
    pin_memory: bool = True,
    memory_policy: str = "bind",
    strict: bool = False,
    topology: NumaTopology | None = None,
    config: NumaConfig | None = None,
) -> AppliedNumaBinding:
    """Apply CPU affinity and Linux ``set_mempolicy`` NUMA binding directly (zero ``numactl`` dependency)."""
    pol_key = str(memory_policy or "bind").strip().lower()
    if pol_key not in _POLICY_NAME_TO_MODE:
        raise ValueError(f"Unknown memory_policy {memory_policy!r}; expected one of {sorted(_POLICY_NAME_TO_MODE)}")
    pol_mode = _POLICY_NAME_TO_MODE[pol_key]

    pl = (
        placement
        if placement is not None
        else plan_for_device(device=device, role=role, topology=topology, config=config)
    )
    warnings_out: list[str] = list(pl.warnings)

    prev_cpus = current_cpu_affinity()
    cpu_applied = False
    if pin_cpu and pl.cpus:
        if not hasattr(os, "sched_setaffinity"):
            msg = f"os.sched_setaffinity unavailable on platform {sys.platform}; skipped CPU pinning"
            if strict:
                raise OSError(errno.ENOSYS, msg)
            warnings_out.append(msg)
        else:
            req = set(pl.cpus)
            target = (req & set(prev_cpus)) if prev_cpus is not None else req
            if not target:
                msg = (
                    f"Requested CPUs [{format_id_list(pl.cpus)}] are disjoint from allowed cpuset "
                    f"[{format_id_list(prev_cpus or ())}]; skipped CPU pinning"
                )
                if strict:
                    raise OSError(errno.EINVAL, msg)
                warnings_out.append(msg)
            else:
                if len(target) < len(req):
                    warnings_out.append(
                        f"Intersected requested CPUs [{format_id_list(pl.cpus)}] with allowed cpuset -> "
                        f"[{format_id_list(target)}]"
                    )
                try:
                    os.sched_setaffinity(0, target)
                    cpu_applied = True
                except OSError as exc:
                    if strict:
                        raise
                    warnings_out.append(f"sched_setaffinity failed ({exc}); continuing without CPU pinning")

    mem_applied = False
    applied_pol_name = "default"
    if pin_memory and pl.mem_nodes and pol_mode != _MPOL_DEFAULT:
        allowed_mems = current_mems_allowed()
        target_mems = tuple(n for n in pl.mem_nodes if (allowed_mems is None or n in allowed_mems))
        if not target_mems:
            msg = (
                f"Requested memory node(s) [{format_id_list(pl.mem_nodes)}] are disjoint from allowed "
                f"cpuset mems [{format_id_list(allowed_mems or ())}]; skipped memory policy"
            )
            if strict:
                if cpu_applied and prev_cpus is not None and hasattr(os, "sched_setaffinity"):
                    try:
                        os.sched_setaffinity(0, set(prev_cpus))
                    except OSError:
                        pass
                raise OSError(errno.EINVAL, msg)
            warnings_out.append(msg)
        else:
            ok, err_no = _syscall_set_mempolicy(pol_mode, target_mems)
            if ok:
                mem_applied = True
                applied_pol_name = pol_key
            else:
                err_code = errno.errorcode.get(err_no, str(err_no))
                err_desc = os.strerror(err_no) if err_no > 0 else "unknown error"
                msg = (
                    f"set_mempolicy({pol_key}, nodes=[{format_id_list(target_mems)}]) failed with "
                    f"{err_code} ({err_desc}); continuing without NUMA memory policy"
                )
                if strict:
                    if cpu_applied and prev_cpus is not None and hasattr(os, "sched_setaffinity"):
                        try:
                            os.sched_setaffinity(0, set(prev_cpus))
                        except OSError:
                            pass
                    raise OSError(err_no, msg)
                warnings_out.append(msg)

    return AppliedNumaBinding(
        placement=pl,
        prev_cpus=prev_cpus,
        cpu_applied=cpu_applied,
        mem_applied=mem_applied,
        mem_policy=applied_pol_name,
        warnings=tuple(warnings_out),
    )


def auto_configure(
    device: int | None = 0,
    *,
    role: str = "gpu_feeder",
    strict: bool = False,
    only_if_env: bool = False,
    config_path: str | os.PathLike[str] | None = None,
    topology: NumaTopology | None = None,
) -> AppliedNumaBinding | None:
    """Configure NUMA placement for the current process, honoring ``SLEEK_NUMA_AUTO`` and saved config.

    ``SLEEK_NUMA_AUTO`` values:
      * ``0`` / ``false`` / ``off`` / ``no`` -> disabled (returns ``None``).
      * ``1`` / ``true`` / ``on`` / ``yes`` -> apply requested ``role``.
      * ``gpu`` / ``gpu_feeder`` -> apply ``role="gpu_feeder"``.
      * ``cpu`` / ``cpu_offload`` -> apply ``role="cpu_offload"``.
    When ``only_if_env=False`` (direct user call), applies even if ``SLEEK_NUMA_AUTO`` is unset.
    """
    raw_env = os.environ.get("SLEEK_NUMA_AUTO")
    env = (raw_env or "").strip().lower()
    if env in ("0", "false", "no", "off", "disable", "disabled"):
        return None
    if only_if_env and env not in ("1", "true", "yes", "on", "auto", "gpu", "feeder", "gpu_feeder", "cpu", "offload", "cpu_offload"):
        return None

    eff_role = role
    if env in ("gpu", "feeder", "gpu_feeder"):
        eff_role = "gpu_feeder"
    elif env in ("cpu", "offload", "cpu_offload"):
        eff_role = "cpu_offload"

    pl = plan_for_device(
        device=device,
        role=eff_role,
        topology=topology,
        use_saved_config=True,
        config_path=config_path,
    )
    return apply(pl, strict=strict)


# ---------------------------------------------------------------------------
# Config persistence
# ---------------------------------------------------------------------------


def save_config(cfg: NumaConfig, path: str | os.PathLike[str] | None = None) -> Path:
    """Atomically write ``NumaConfig`` to ``path`` (default: ``~/.config/sleek/numa.json`` or ``$SLEEK_NUMA_CONFIG``)."""
    dst = Path(path).expanduser() if path is not None else default_config_path()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.tmp.{os.getpid()}")
    payload = json.dumps(cfg.to_dict(), indent=2) + "\n"
    try:
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dst


def load_config(path: str | os.PathLike[str] | None = None) -> NumaConfig | None:
    """Load saved ``NumaConfig`` from ``path`` (default: ``~/.config/sleek/numa.json``), or ``None`` if absent."""
    src = Path(path).expanduser() if path is not None else default_config_path()
    if not src.is_file():
        return None
    data = json.loads(src.read_text(encoding="utf-8"))
    return NumaConfig.from_dict(data)


# ---------------------------------------------------------------------------
# Empirical GPU host<->device transfer probe
# ---------------------------------------------------------------------------


def _probe_worker_cli(argv: list[str]) -> int:
    """Isolated worker entrypoint for ``benchmark_transfers`` (binds NUMA BEFORE touching CUDA)."""
    spec = json.loads(argv[0])
    device_index = int(spec["device_index"])
    mem_node = int(spec["mem_node"])
    cpu_node = int(spec["cpu_node"])
    cpus = tuple(int(c) for c in spec["cpus"])
    size_mb = int(spec["size_mb"])
    small_kb = int(spec["small_kb"])
    reps = int(spec["reps"])
    warmup = int(spec["warmup"])

    os.environ["SLEEK_CUDA_DEVICE"] = str(device_index)

    pl = NumaPlacement(
        role="gpu_feeder",
        device_index=device_index,
        cpus=cpus,
        mem_nodes=(mem_node,),
        preferred_node=mem_node,
        source="probe",
        numactl_args=(),
        warnings=(),
        reason=f"empirical transfer probe on mem_node={mem_node}",
    )
    apply(pl, pin_cpu=bool(cpus), pin_memory=True, memory_policy="bind", strict=False)

    # Layer 1 lazy imports only (never touch Layer 2+).
    from sleek import _native, cuda

    large_bytes = max(1, size_mb) * (1 << 20)
    small_bytes = max(1, small_kb) * 1024
    small_burst = 8

    host_large = _native.pinned_storage(large_bytes)
    dev_large = _native.device_storage(large_bytes)
    host_small = _native.pinned_storage(small_bytes)
    dev_small = _native.device_storage(small_bytes)

    # Fault every host page locally on mem_node before timing.
    ctypes.memset(ctypes.c_void_p(host_large.ptr), 0x5A, large_bytes)
    ctypes.memset(ctypes.c_void_p(host_small.ptr), 0xA5, small_bytes)

    stream = cuda.Stream()
    s_handle = stream.cuda_stream
    ev_start = cuda.Event(enable_timing=True)
    ev_end = cuda.Event(enable_timing=True)

    # Warmup large & small transfers in both directions.
    for _ in range(max(1, warmup)):
        _native.memcpy(dev_large.ptr, host_large.ptr, large_bytes, False, s_handle)
        _native.memcpy(host_large.ptr, dev_large.ptr, large_bytes, False, s_handle)
        _native.memcpy(dev_small.ptr, host_small.ptr, small_bytes, False, s_handle)
        _native.memcpy(host_small.ptr, dev_small.ptr, small_bytes, False, s_handle)
    stream.synchronize()

    htod_ms: list[float] = []
    for _ in range(reps):
        ev_start.record(stream)
        _native.memcpy(dev_large.ptr, host_large.ptr, large_bytes, False, s_handle)
        ev_end.record(stream)
        ev_end.synchronize()
        htod_ms.append(max(1e-6, float(ev_start.elapsed_time(ev_end))))

    dtoh_ms: list[float] = []
    for _ in range(reps):
        ev_start.record(stream)
        _native.memcpy(host_large.ptr, dev_large.ptr, large_bytes, False, s_handle)
        ev_end.record(stream)
        ev_end.synchronize()
        dtoh_ms.append(max(1e-6, float(ev_start.elapsed_time(ev_end))))

    small_htod_us_list: list[float] = []
    for _ in range(reps):
        ev_start.record(stream)
        for _ in range(small_burst):
            _native.memcpy(dev_small.ptr, host_small.ptr, small_bytes, False, s_handle)
        ev_end.record(stream)
        ev_end.synchronize()
        small_htod_us_list.append(max(1e-3, float(ev_start.elapsed_time(ev_end)) * 1000.0 / small_burst))

    small_dtoh_us_list: list[float] = []
    for _ in range(reps):
        ev_start.record(stream)
        for _ in range(small_burst):
            _native.memcpy(host_small.ptr, dev_small.ptr, small_bytes, False, s_handle)
        ev_end.record(stream)
        ev_end.synchronize()
        small_dtoh_us_list.append(max(1e-3, float(ev_start.elapsed_time(ev_end)) * 1000.0 / small_burst))

    med_htod_ms = statistics.median(htod_ms)
    med_dtoh_ms = statistics.median(dtoh_ms)
    htod_gbps = float(large_bytes) / (med_htod_ms * 1e6)
    dtoh_gbps = float(large_bytes) / (med_dtoh_ms * 1e6)

    result = {
        "mem_node": mem_node,
        "cpu_node": cpu_node,
        "cpus": list(cpus),
        "htod_gbps": htod_gbps,
        "dtoh_gbps": dtoh_gbps,
        "small_htod_us": float(statistics.median(small_htod_us_list)),
        "small_dtoh_us": float(statistics.median(small_dtoh_us_list)),
        "samples": reps,
    }
    print(json.dumps(result))
    return 0


def _pick_cpus_for_mem_node(mem_node: NumaNodeInfo, topology: NumaTopology) -> tuple[int, tuple[int, ...]]:
    if mem_node.cpus:
        return (mem_node.node_id, mem_node.cpus)
    cpu_nodes = [n for n in topology.nodes if n.cpus]
    if not cpu_nodes:
        return (mem_node.node_id, topology.online_cpus)
    cpu_nodes.sort(key=lambda n: (mem_node.distances.get(n.node_id, 255), n.node_id))
    best = cpu_nodes[0]
    return (best.node_id, best.cpus)


def _select_best_node(
    measurements: Sequence[NodeTransferMeasurement],
    reported_numa_node: int,
) -> NodeTransferMeasurement:
    def _bw(m: NodeTransferMeasurement) -> float:
        return 0.5 * (m.htod_gbps + m.dtoh_gbps)

    best = max(
        measurements,
        key=lambda m: (_bw(m), -(m.small_htod_us + m.small_dtoh_us), -m.mem_node),
    )
    # Within 2% bandwidth noise, prefer ACPI's reported node if it was tested.
    best_bw = _bw(best)
    if best_bw > 0.0 and reported_numa_node >= 0:
        for m in measurements:
            if m.mem_node == reported_numa_node and _bw(m) >= 0.98 * best_bw:
                if (m.small_htod_us + m.small_dtoh_us) <= 1.05 * (best.small_htod_us + best.small_dtoh_us):
                    return m
    return best


def benchmark_transfers(
    devices: Sequence[int] | int | None = None,
    *,
    size_mb: int = 32,
    small_kb: int = 64,
    reps: int = 16,
    warmup: int = 4,
    topology: NumaTopology | None = None,
    timeout_s: float = 60.0,
) -> tuple[GpuTransferBenchmark, ...]:
    """Empirically benchmark pinned HtoD/DtoH bandwidth & latency from every RAM-bearing NUMA node.

    Each ``(gpu, mem_node)`` pair runs in a clean isolated worker process that applies ``sched_setaffinity`` and
    ``set_mempolicy(MPOL_BIND)`` *before* initializing CUDA, guaranteeing pages are faulted on the tested node
    and supporting multi-GPU systems cleanly via ``SLEEK_CUDA_DEVICE``.
    """
    if size_mb <= 0:
        raise ValueError(f"size_mb must be > 0, got {size_mb}")
    if small_kb <= 0:
        raise ValueError(f"small_kb must be > 0, got {small_kb}")
    if reps <= 0:
        raise ValueError(f"reps must be > 0, got {reps}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    topo = topology if topology is not None else detect_topology()
    if not topo.gpus:
        raise RuntimeError("No CUDA GPUs detected for NUMA transfer benchmark")

    if devices is None:
        target_gpus = list(topo.gpus)
    elif isinstance(devices, int):
        g = topo.gpu(devices)
        if g is None:
            raise ValueError(f"GPU device {devices} not found (available: {[x.device_index for x in topo.gpus]})")
        target_gpus = [g]
    else:
        target_gpus = []
        for d in devices:
            g = topo.gpu(int(d))
            if g is None:
                raise ValueError(f"GPU device {d} not found (available: {[x.device_index for x in topo.gpus]})")
            target_gpus.append(g)

    ram_nodes = topo.memory_nodes() or topo.nodes
    if not ram_nodes:
        raise RuntimeError("No NUMA nodes available for transfer benchmark")

    worker_code = "import sys; from sleek.numa import _probe_worker_cli; raise SystemExit(_probe_worker_cli(sys.argv[1:]))"
    benchmarks: list[GpuTransferBenchmark] = []

    for gpu in target_gpus:
        measurements: list[NodeTransferMeasurement] = []
        for mnode in ram_nodes:
            cpu_node_id, cpus = _pick_cpus_for_mem_node(mnode, topo)
            spec = {
                "device_index": gpu.device_index,
                "mem_node": mnode.node_id,
                "cpu_node": cpu_node_id,
                "cpus": list(cpus),
                "size_mb": int(size_mb),
                "small_kb": int(small_kb),
                "reps": int(reps),
                "warmup": int(warmup),
            }
            env = dict(os.environ)
            env["SLEEK_CUDA_DEVICE"] = str(gpu.device_index)
            proc = subprocess.run(
                [sys.executable, "-c", worker_code, json.dumps(spec)],
                capture_output=True,
                text=True,
                env=env,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode != 0:
                stderr = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(
                    f"NUMA transfer probe failed on GPU {gpu.device_index} / node {mnode.node_id} "
                    f"(exit {proc.returncode}): {stderr}"
                )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                raise RuntimeError(f"NUMA transfer probe produced no output on GPU {gpu.device_index} / node {mnode.node_id}")
            rec = json.loads(lines[-1])
            measurements.append(
                NodeTransferMeasurement(
                    mem_node=int(rec["mem_node"]),
                    cpu_node=int(rec["cpu_node"]),
                    cpus=tuple(int(c) for c in rec["cpus"]),
                    htod_gbps=float(rec["htod_gbps"]),
                    dtoh_gbps=float(rec["dtoh_gbps"]),
                    small_htod_us=float(rec["small_htod_us"]),
                    small_dtoh_us=float(rec["small_dtoh_us"]),
                    samples=int(rec["samples"]),
                )
            )

        best_m = _select_best_node(measurements, gpu.reported_numa_node)
        worst_htod = min(m.htod_gbps for m in measurements)
        worst_lat = max(m.small_htod_us for m in measurements)
        spd_htod = (best_m.htod_gbps / worst_htod) if worst_htod > 0 else 1.0
        spd_lat = (worst_lat / best_m.small_htod_us) if best_m.small_htod_us > 0 else 1.0

        benchmarks.append(
            GpuTransferBenchmark(
                device_index=gpu.device_index,
                gpu_name=gpu.name,
                pci_bus_id=gpu.pci_bus_id,
                reported_numa_node=gpu.reported_numa_node,
                best_node=best_m.mem_node,
                measurements=tuple(measurements),
                speedup_htod_vs_worst=float(spd_htod),
                speedup_latency_vs_worst=float(spd_lat),
            )
        )

    return tuple(benchmarks)


def _config_from_benchmarks(
    topo: NumaTopology,
    benchmarks: Sequence[GpuTransferBenchmark],
    *,
    share_gpu_siblings: bool = True,
) -> NumaConfig:
    bench_by_dev = {b.device_index: b for b in benchmarks}
    updated_gpus: list[GpuLocalityInfo] = []
    notes: list[str] = []

    for g in topo.gpus:
        b = bench_by_dev.get(g.device_index)
        if b is None:
            updated_gpus.append(g)
            continue
        best_n = topo.node(b.best_node)
        local_cpus = best_n.cpus if (best_n is not None and best_n.cpus) else g.local_cpus
        updated_gpus.append(
            GpuLocalityInfo(
                device_index=g.device_index,
                name=g.name,
                pci_bus_id=g.pci_bus_id,
                reported_numa_node=g.reported_numa_node,
                local_cpus=local_cpus,
                preferred_mem_nodes=(b.best_node,),
                effective_node=b.best_node,
            )
        )
        best_m = next((m for m in b.measurements if m.mem_node == b.best_node), b.measurements[0])
        notes.append(
            f"GPU {g.device_index} ({g.name}): measured best node={b.best_node} "
            f"(HtoD {best_m.htod_gbps:.2f} GB/s, DtoH {best_m.dtoh_gbps:.2f} GB/s, "
            f"{b.speedup_htod_vs_worst:.2f}x HtoD vs worst)"
        )

    eff_topo = NumaTopology(
        nodes=topo.nodes,
        gpus=tuple(updated_gpus),
        online_cpus=topo.online_cpus,
        platform=topo.platform,
        fingerprint=topo.fingerprint,
        warnings=topo.warnings,
    )

    feeders: dict[int, NumaPlacement] = {}
    for g in eff_topo.gpus:
        src = "measured" if g.device_index in bench_by_dev else "topology"
        feeders[g.device_index] = _plan_from_topology(
            eff_topo,
            device=g.device_index,
            role="gpu_feeder",
            share_gpu_siblings=share_gpu_siblings,
            source=src,
        )

    offload = _plan_from_topology(
        eff_topo,
        device=None,
        role="cpu_offload",
        share_gpu_siblings=share_gpu_siblings,
        source="measured" if benchmarks else "topology",
    )

    ts = _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")
    return NumaConfig(
        schema_version=SCHEMA_VERSION,
        topology_fingerprint=topo.fingerprint,
        generated_at=ts,
        gpu_feeders=feeders,
        cpu_offload=offload,
        measured=bool(benchmarks),
        notes=tuple(notes),
    )


def generate_config(
    *,
    probe_gpu: bool = True,
    save_path: str | os.PathLike[str] | None = None,
    topology: NumaTopology | None = None,
    size_mb: int = 32,
    small_kb: int = 64,
    reps: int = 16,
    warmup: int = 4,
    share_gpu_siblings: bool = True,
) -> NumaConfig:
    """Generate a ``NumaConfig`` (optionally probing live GPU transfer speeds) and optionally save it."""
    topo = topology if topology is not None else detect_topology()
    benchmarks: tuple[GpuTransferBenchmark, ...] = ()
    extra_notes: list[str] = []

    if probe_gpu and topo.gpus:
        try:
            benchmarks = benchmark_transfers(
                size_mb=size_mb,
                small_kb=small_kb,
                reps=reps,
                warmup=warmup,
                topology=topo,
            )
        except Exception as exc:
            extra_notes.append(f"GPU transfer probe skipped ({exc}); derived placements from sysfs topology")

    cfg = _config_from_benchmarks(topo, benchmarks, share_gpu_siblings=share_gpu_siblings)
    if extra_notes:
        cfg = NumaConfig(
            schema_version=cfg.schema_version,
            topology_fingerprint=cfg.topology_fingerprint,
            generated_at=cfg.generated_at,
            gpu_feeders=cfg.gpu_feeders,
            cpu_offload=cfg.cpu_offload,
            measured=cfg.measured,
            notes=cfg.notes + tuple(extra_notes),
        )
    if save_path is not None:
        save_config(cfg, save_path)
    return cfg


# ---------------------------------------------------------------------------
# Compact health summary for ``sleek doctor``
# ---------------------------------------------------------------------------


def doctor_summary(
    *,
    topology: NumaTopology | None = None,
    probe_cuda: bool = True,
    config_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Return a concise 1-line NUMA affinity health summary and structured details for ``sleek doctor``."""
    topo = topology if topology is not None else detect_topology(probe_cuda=probe_cuda)
    mem_nodes = topo.memory_nodes()
    ml_nodes = topo.memoryless_nodes()
    aff = current_cpu_affinity()

    cur_nodes: list[int] = []
    if aff is not None:
        aff_set = set(aff)
        for n in topo.nodes:
            if n.cpus and (set(n.cpus) & aff_set):
                cur_nodes.append(n.node_id)

    cfg_path = Path(config_path).expanduser() if config_path is not None else default_config_path()
    cfg_valid: bool | None = None
    try:
        cfg = load_config(cfg_path)
        if cfg is not None:
            cfg_valid = cfg.topology_fingerprint == topo.fingerprint
    except Exception:
        cfg_valid = False

    node_part = f"{len(topo.nodes)} node" if len(topo.nodes) == 1 else f"{len(topo.nodes)} nodes"
    if len(topo.nodes) > 1:
        ml_s = f", {len(ml_nodes)} memoryless: {format_id_list(n.node_id for n in ml_nodes)}" if ml_nodes else ""
        node_part += f" ({len(mem_nodes)} RAM{ml_s})"
    else:
        n0 = topo.nodes[0]
        node_part += f" ({len(n0.cpus)} CPUs, {_fmt_gib(n0.mem_total_bytes)})"

    gpu_nodes = {g.device_index: g.effective_node for g in topo.gpus}
    gpu_part = ""
    if topo.gpus:
        g0 = topo.gpus[0]
        if len(topo.gpus) == 1:
            gpu_part = f" | GPU 0 -> node {g0.effective_node}"
        else:
            mapped = ",".join(f"{g.device_index}:n{g.effective_node}" for g in topo.gpus[:4])
            if len(topo.gpus) > 4:
                mapped += ",..."
            gpu_part = f" | {len(topo.gpus)} GPUs ({mapped})"

    on_gpu_node: bool | None = None
    status = "ok"
    aff_part = ""
    if len(topo.nodes) == 1:
        status = "single_node"
        aff_part = " [OK]"
    elif topo.gpus and cur_nodes:
        target_gpu_node = topo.gpus[0].effective_node
        if target_gpu_node is not None:
            if cur_nodes == [target_gpu_node]:
                on_gpu_node = True
                aff_part = f" | proc on node {target_gpu_node} [OK]"
            elif target_gpu_node in cur_nodes:
                on_gpu_node = False
                status = "warn"
                aff_part = (
                    f" | proc spans nodes {format_id_list(cur_nodes)} "
                    f"(WARN: not pinned to GPU node {target_gpu_node}; try 'sleek numa exec --role gpu -- ...')"
                )
            else:
                on_gpu_node = False
                status = "warn"
                aff_part = (
                    f" | proc on node(s) {format_id_list(cur_nodes)} "
                    f"(WARN: off GPU node {target_gpu_node}; try 'sleek numa exec --role gpu -- ...')"
                )
    elif cur_nodes:
        aff_part = f" | proc on node(s) {format_id_list(cur_nodes)}"

    summary = f"{node_part}{gpu_part}{aff_part}"
    return {
        "status": status,
        "summary": summary,
        "fingerprint": topo.fingerprint,
        "node_count": len(topo.nodes),
        "memory_node_count": len(mem_nodes),
        "memoryless_nodes": [n.node_id for n in ml_nodes],
        "gpu_nodes": {str(k): v for k, v in gpu_nodes.items()},
        "current_nodes": cur_nodes,
        "on_gpu_node": on_gpu_node,
        "config_path": str(cfg_path),
        "config_valid": cfg_valid,
    }
