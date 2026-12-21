# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CUDA 13.4/13.5 Locality Domains, Green Contexts, localized memory pools, and ``fork_join`` (Layer 1).

Re-exported publicly from ``sleek.cuda``.
"""
from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import _capture, _native
from ._errors import LocalityMismatchError

if TYPE_CHECKING:
    from .cuda import Event, Stream

__all__ = [
    "GreenContext",
    "LocalityTopology",
    "MemoryPool",
    "audit_locality",
    "discover_sm_split",
    "fork_join",
    "locality_info",
    "localized_mempool",
    "partition_by_locality",
    "split_sms",
]

_LOCALIZED_POOLS: dict[int, "MemoryPool"] = {}
_LOCALIZED_POOLS_LOCK = threading.Lock()


@dataclass(frozen=True)
class LocalityTopology:
    """CUDA 13.4/13.5 GPU locality-domain & SM-partition topology snapshot (with MPS environment indicators)."""

    device_name: str
    total_sms: int
    locality_domain_count: int
    uniform_sms_per_domain: int
    per_domain_uniform_sms: tuple[int, ...]
    per_domain_max_sms: tuple[int, ...]
    min_sm_partition_size: int
    coscheduled_alignment: int
    gpudirect_rdma_localized: bool
    mps_active: bool = False
    mps_active_thread_pct: str | None = None
    cuda_visible_devices: str | None = None

    @property
    def has_supplemental_sms(self) -> bool:
        return any(m > u for m, u in zip(self.per_domain_max_sms, self.per_domain_uniform_sms, strict=True))

    def to_dict(self) -> dict:
        return {
            "device_name": self.device_name,
            "total_sms": self.total_sms,
            "locality_domain_count": self.locality_domain_count,
            "uniform_sms_per_domain": self.uniform_sms_per_domain,
            "per_domain_uniform_sms": list(self.per_domain_uniform_sms),
            "per_domain_max_sms": list(self.per_domain_max_sms),
            "has_supplemental_sms": self.has_supplemental_sms,
            "min_sm_partition_size": self.min_sm_partition_size,
            "coscheduled_alignment": self.coscheduled_alignment,
            "gpudirect_rdma_localized": self.gpudirect_rdma_localized,
            "mps_active": self.mps_active,
            "mps_active_thread_pct": self.mps_active_thread_pct,
            "cuda_visible_devices": self.cuda_visible_devices,
        }

    def explain(self) -> str:
        lines = [
            f"LocalityTopology({self.device_name}, total_sms={self.total_sms}, "
            f"domains={self.locality_domain_count}, uniform_sms/domain={self.uniform_sms_per_domain})"
        ]
        lines.append(
            f"  SM split granularity: min_partition={self.min_sm_partition_size} SMs, "
            f"coscheduled_alignment={self.coscheduled_alignment} SMs"
        )
        for d, (u, m) in enumerate(zip(self.per_domain_uniform_sms, self.per_domain_max_sms, strict=True)):
            extra = f" (+{m - u} supplemental)" if m > u else ""
            lines.append(f"  domain {d}: uniform={u} SMs | max={m} SMs{extra}")
        mps_s = f"active (thread_pct={self.mps_active_thread_pct or 'default'})" if self.mps_active else "inactive"
        lines.append(
            f"  MPS/env: {mps_s} | GPUDirect RDMA localized: {self.gpudirect_rdma_localized}"
        )
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.explain()


def locality_info() -> LocalityTopology:
    """Query CUDA 13.4/13.5 locality domains, GPC co-scheduled alignment, and uniform vs supplemental SMs."""
    raw = _native.locality_topology()
    mps_pipe = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    mps_pct = os.environ.get("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE")
    return LocalityTopology(
        device_name=str(raw["device_name"]),
        total_sms=int(raw["total_sms"]),
        locality_domain_count=int(raw["locality_domain_count"]),
        uniform_sms_per_domain=int(raw["uniform_sms_per_domain"]),
        per_domain_uniform_sms=tuple(int(x) for x in raw["per_domain_uniform_sms"]),
        per_domain_max_sms=tuple(int(x) for x in raw["per_domain_max_sms"]),
        min_sm_partition_size=int(raw["min_sm_partition_size"]),
        coscheduled_alignment=int(raw["coscheduled_alignment"]),
        gpudirect_rdma_localized=bool(raw["gpudirect_rdma_localized"]),
        mps_active=bool(mps_pipe or mps_pct),
        mps_active_thread_pct=mps_pct,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )


class MemoryPool:
    """Stream-ordered CUDA memory pool optionally pinned to a CUDA 13.5 locality domain."""

    __slots__ = ("_p",)

    def __init__(self, locality_domain: int | None = None, *, _native_pool=None):
        if _native_pool is not None:
            self._p = _native_pool
        else:
            dom = None if locality_domain is None else int(locality_domain)
            if dom is not None and (dom < 0 or dom > 255):
                raise ValueError(f"locality_domain must be in 0..255 or None, got {locality_domain!r}")
            self._p = _native.MemoryPool(dom)

    @property
    def handle(self) -> int:
        return int(self._p.handle)

    @property
    def locality_domain(self) -> int | None:
        return self._p.locality_domain

    @property
    def driver_locality_domain(self) -> int:
        """Driver-reported ``CU_MEMPOOL_ATTR_LOCALITY_DOMAIN_ID`` (``-1`` on unlocalized or single-domain devices)."""
        return int(self._p.driver_locality_domain)

    def trim(self, keep: int = 0) -> None:
        self._p.trim(int(keep))

    def stats(self) -> dict[str, int | None]:
        return dict(self._p.stats())

    def to_dict(self) -> dict[str, int | None]:
        d = self.stats()
        d["handle"] = self.handle
        return d

    def explain(self) -> str:
        st = self.stats()
        return (
            f"MemoryPool(locality_domain={self.locality_domain}, "
            f"driver_locality_domain={self.driver_locality_domain}, "
            f"used={st['used']} B, reserved={st['reserved']} B)"
        )

    def __repr__(self) -> str:
        return repr(self._p)


def localized_mempool(locality_domain: int) -> MemoryPool:
    """Return the cached stream-ordered ``MemoryPool`` pinned to ``locality_domain`` on device 0."""
    dom = int(locality_domain)
    if dom < 0 or dom > 255:
        raise ValueError(f"locality_domain must be in 0..255, got {locality_domain!r}")
    with _LOCALIZED_POOLS_LOCK:
        pool = _LOCALIZED_POOLS.get(dom)
        if pool is None:
            pool = MemoryPool(dom)
            _LOCALIZED_POOLS[dom] = pool
        return pool


class GreenContext:
    """A cohesive spatial execution slice of a GPU: isolated SMs + balanced workqueues + localized memory pool.

    Streams spawned via ``gc.stream()`` are standard ``sleek.cuda.Stream`` objects that work directly with
    ``CUDAGraph``, ``ParameterizedGraph``, ``fork_join``, and all Sleek kernels. Captured graph nodes retain
    this Green Context's exact SM partition even when replayed later on a different stream.
    """

    __slots__ = ("_gc", "_pool")

    def __init__(self, _native_gc):
        self._gc = _native_gc
        self._pool: MemoryPool | None = None

    @property
    def handle(self) -> int:
        return int(self._gc.handle)

    @property
    def id(self) -> int:
        return int(self._gc.id)

    @property
    def sm_count(self) -> int:
        return int(self._gc.sm_count)

    @property
    def min_sm_partition_size(self) -> int:
        return int(self._gc.min_sm_partition_size)

    @property
    def coscheduled_alignment(self) -> int:
        return int(self._gc.coscheduled_alignment)

    @property
    def flags(self) -> int:
        return int(self._gc.flags)

    @property
    def locality_domain(self) -> int | None:
        return self._gc.locality_domain

    @property
    def supplemental_sms(self) -> bool:
        return bool(self._gc.supplemental_sms)

    @property
    def workqueue_balanced(self) -> bool:
        return bool(self._gc.workqueue_balanced)

    def stream(self, priority: int = 0) -> "Stream":
        """Spawn a non-blocking ``sleek.cuda.Stream`` pinned to this Green Context's SM partition."""
        from .cuda import Stream

        return Stream(_native_stream=self._gc.create_stream(int(priority)))

    def mempool(self) -> MemoryPool:
        """Return a stream-ordered ``MemoryPool`` co-located with this Green Context's locality domain."""
        dom = self.locality_domain
        if dom is not None:
            return localized_mempool(dom)
        if self._pool is None:
            self._pool = MemoryPool(None)
        return self._pool

    def empty(self, *size, dtype=None, address_pinned: bool = False):
        """Allocate a CUDA ``Tensor`` co-located with this Green Context's locality domain."""
        from ._tensor import empty as _empty

        return _empty(*size, dtype=dtype, device="cuda", address_pinned=address_pinned, locality_domain=self.locality_domain)

    def zeros(self, *size, dtype=None, address_pinned: bool = False):
        """Allocate a zero-filled CUDA ``Tensor`` co-located with this Green Context's locality domain."""
        from ._tensor import zeros as _zeros

        return _zeros(*size, dtype=dtype, device="cuda", address_pinned=address_pinned, locality_domain=self.locality_domain)

    def arena(self, layout, roles):
        """Allocate a ``sleek.arena.Arena`` co-located with this Green Context's locality domain."""
        from .arena import Arena

        return Arena(layout, roles, device="cuda", locality_domain=self.locality_domain)

    def record_event(self, event: "Event") -> None:
        """Record all activities of this Green Context into ``event`` (``cuGreenCtxRecordEvent``)."""
        if event._e is None:
            event._e = _native.Event(event._timing)
        self._gc.record_event(event._e)

    def wait_event(self, event: "Event") -> None:
        """Make this Green Context wait for ``event`` (``cuGreenCtxWaitEvent``)."""
        if event._e is not None:
            self._gc.wait_event(event._e)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "sm_count": self.sm_count,
            "locality_domain": self.locality_domain,
            "supplemental_sms": self.supplemental_sms,
            "coscheduled_alignment": self.coscheduled_alignment,
            "min_sm_partition_size": self.min_sm_partition_size,
            "workqueue_balanced": self.workqueue_balanced,
        }

    def explain(self) -> str:
        dom = "any" if self.locality_domain is None else str(self.locality_domain)
        supp = ", supplemental_sms=True" if self.supplemental_sms else ""
        return (
            f"GreenContext(id={self.id}, sm_count={self.sm_count}, locality_domain={dom}{supp}, "
            f"coscheduled_alignment={self.coscheduled_alignment}, workqueue_balanced={self.workqueue_balanced})"
        )

    def __repr__(self) -> str:
        return repr(self._gc)


def _normalize_split_specs(
    counts,
    *,
    locality_domain=None,
    supplemental_sms: bool = False,
    coscheduled_sm_count: int = 0,
    preferred_coscheduled_sm_count: int = 0,
    backfill: bool = False,
) -> list[tuple[int, int, int, bool, int | None, bool]]:
    cnt_list = [int(c) for c in counts]
    if not cnt_list:
        raise ValueError("counts must be a non-empty sequence of SM counts")
    if isinstance(locality_domain, (list, tuple)):
        if len(locality_domain) != len(cnt_list):
            raise ValueError("locality_domain sequence length must match counts length")
        doms = [None if d is None else int(d) for d in locality_domain]
    else:
        dom_val = None if locality_domain is None else int(locality_domain)
        doms = [dom_val] * len(cnt_list)
    specs = []
    for c, d in zip(cnt_list, doms, strict=True):
        if c < 0:
            raise ValueError(f"SM count must be >= 0, got {c}")
        specs.append((c, int(coscheduled_sm_count), int(preferred_coscheduled_sm_count), bool(backfill), d, bool(supplemental_sms)))
    return specs


def discover_sm_split(
    counts,
    *,
    locality_domain=None,
    supplemental_sms: bool = False,
    coscheduled_sm_count: int = 0,
    backfill: bool = False,
) -> list[int]:
    """CUDA 13.5 SM discovery mode (``cuDevSmResourceSplit(NULL, ...)``): query achievable SM counts per group.

    Pass ``0`` for a group's count to discover the maximum SMs available under the requested constraints
    (including ``supplemental_sms=True`` to include extra SMs beyond the uniform per-domain count).
    """
    specs = _normalize_split_specs(
        counts,
        locality_domain=locality_domain,
        supplemental_sms=supplemental_sms,
        coscheduled_sm_count=coscheduled_sm_count,
        backfill=backfill,
    )
    return [int(sm) for sm, _ in _native.discover_sm_split(specs)]


def split_sms(
    counts,
    *,
    locality_domain=None,
    supplemental_sms: bool = False,
    coscheduled_sm_count: int = 0,
    preferred_coscheduled_sm_count: int = 0,
    backfill: bool = False,
    workqueue_balanced: bool = True,
    return_remainder: bool = False,
):
    """Split the GPU's SMs into disjoint ``GreenContext`` partitions via CUDA 13.5 ``cuDevSmResourceSplit``.

    ``counts`` is a sequence of SM counts (e.g. ``[24, 24]`` or ``[32, 32]``). Pass ``coscheduled_sm_count=0``
    (default) for flexible splitting, or set ``backfill=True`` when requesting counts that exceed strict GPC
    co-scheduled group multiples. Set ``return_remainder=True`` to return ``(partitions, remainder_or_None)``.
    """
    specs = _normalize_split_specs(
        counts,
        locality_domain=locality_domain,
        supplemental_sms=supplemental_sms,
        coscheduled_sm_count=coscheduled_sm_count,
        preferred_coscheduled_sm_count=preferred_coscheduled_sm_count,
        backfill=backfill,
    )
    raw_gcs, raw_rem = _native.split_sms(specs, bool(workqueue_balanced), bool(return_remainder))
    gcs = [GreenContext(g) for g in raw_gcs]
    if return_remainder:
        return gcs, (None if raw_rem is None else GreenContext(raw_rem))
    return gcs


def partition_by_locality(
    *,
    mode: str = "uniform",
    domains=None,
    workqueue_balanced: bool = True,
) -> list[GreenContext]:
    """Provision one ``GreenContext`` per GPU locality domain using CUDA 13.5 locality partitioning.

    - ``mode="uniform"``: equal guaranteed SM count across every domain (predictable latency, uniform grids).
    - ``mode="max"``: enables ``CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_SUPPLEMENTAL_SMS`` so each domain
      claims all available SMs (peak throughput even if domains have heterogeneous supplemental SM counts).
    """
    if mode not in ("uniform", "max"):
        raise ValueError(f"mode must be 'uniform' or 'max', got {mode!r}")
    topo = locality_info()
    dom_list = list(range(topo.locality_domain_count)) if domains is None else [int(d) for d in domains]
    if not dom_list:
        raise ValueError("domains must not be empty")
    for d in dom_list:
        if d < 0 or d >= topo.locality_domain_count:
            raise ValueError(f"locality domain {d} out of range 0..{topo.locality_domain_count - 1}")
    supp = mode == "max"
    counts = [topo.per_domain_max_sms[d] if supp else topo.per_domain_uniform_sms[d] for d in dom_list]
    return split_sms(
        counts,
        locality_domain=dom_list,
        supplemental_sms=supp,
        coscheduled_sm_count=0,
        backfill=False,
        workqueue_balanced=workqueue_balanced,
    )


def audit_locality(target, tensors, *, strict: bool = False) -> list[str]:
    """Check whether any tensor explicitly pinned to a locality domain mismatches ``target`` (Stream or GreenContext).

    Returns a list of human-readable diagnostic messages (empty when all tensors match or are unlocalized).
    When ``strict=True``, raises ``LocalityMismatchError`` on the first mismatch.
    """
    target_dom = getattr(target, "locality_domain", None)
    if target_dom is None:
        return []
    issues: list[str] = []
    for idx, t in enumerate(tensors):
        t_dom = getattr(t, "locality_domain", None)
        if t_dom is not None and int(t_dom) != int(target_dom):
            msg = (
                f"tensor[{idx}] is pinned to locality_domain={t_dom}, but target "
                f"{target!r} is pinned to locality_domain={target_dom} (cross-domain memory traffic)"
            )
            issues.append(msg)
    if strict and issues:
        raise LocalityMismatchError("; ".join(issues))
    return issues


def fork_join(
    branches,
    *,
    parent_stream: "Stream | None" = None,
    region_prefix: str = "fork_join",
    check_locality: bool = False,
) -> list:
    """Execute independent branches concurrently across localized Green Context / regular streams, then join.

    Each element of ``branches`` is either ``(stream_or_gctx, fn)`` or ``(name, stream_or_gctx, fn)`` (or
    ``(name, stream_or_gctx, fn, tensors)`` for optional ``check_locality=True`` verification).
    Works identically eagerly AND inside ``with sleek.cuda.graph(g, stream=parent_stream):`` — captured kernel
    nodes permanently retain each branch's Green Context SM partition even when replayed on a different stream.
    """
    from .cuda import Event, Stream, current_stream, graph_region, stream

    parent = parent_stream if parent_stream is not None else current_stream()
    if parent.cuda_stream == 0 and _capture.depth > 0:
        raise RuntimeError("fork_join inside graph capture requires a non-default parent_stream")
    ev_fork = Event()
    ev_fork.record(parent)

    join_events: list[Event] = []
    results: list = []
    for idx, item in enumerate(branches):
        if len(item) == 2:
            b_name, target, fn, audit_ts = f"{region_prefix}/branch_{idx}", item[0], item[1], ()
        elif len(item) == 3:
            b_name, target, fn, audit_ts = f"{region_prefix}/{item[0]}", item[1], item[2], ()
        elif len(item) == 4:
            b_name, target, fn, audit_ts = f"{region_prefix}/{item[0]}", item[1], item[2], item[3]
        else:
            raise ValueError("each fork_join branch must be (target, fn), (name, target, fn), or (name, target, fn, tensors)")
        if isinstance(target, GreenContext):
            b_stream = target.stream()
        elif isinstance(target, Stream):
            b_stream = target
        else:
            raise TypeError(f"fork_join branch target must be a Stream or GreenContext, got {type(target).__name__}")
        if check_locality and audit_ts:
            audit_locality(b_stream, audit_ts, strict=True)
        ev_fork.wait(b_stream)
        with stream(b_stream), graph_region(b_name):
            results.append(fn())
        ev_done = Event()
        ev_done.record(b_stream)
        join_events.append(ev_done)

    for ev_done in join_events:
        ev_done.wait(parent)
    return results
