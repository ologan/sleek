# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""L1 ``Workspace`` protocol, device presets, and combined multi-workspace arena planning."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ._arena import Arena, Layout, Region
from ._plan import device_preset


@runtime_checkable
class Workspace(Protocol):
    """Uniform L1 contract implemented by static-slab workspaces across Sleek.

    Implementations remain decoupled from ``sleek.memory``: ``sleek.memory.plan(...)``
    only inspects :meth:`spec` and :meth:`bind` (zero L2–L6 imports).
    """

    @classmethod
    def spec(cls, **shape: Any) -> Layout:
        """Return the CPU-only byte/element :class:`Layout` required for ``shape``."""
        ...

    def bind(self, region: Region) -> None:
        """Bind this workspace's internal views to a backing :class:`Region`."""
        ...


_PRESET_ALIASES: dict[str, str] = {
    "rtx5090": "rtx5090",
    "5090": "rtx5090",
    "rtx5070ti": "rtx5070ti",
    "5070ti": "rtx5070ti",
    "b200": "b200",
    "b300": "b300",
    "b300_sxm6": "b300",
}


def preset(name: str) -> dict[str, Any]:
    """Return the canonical device memory/SM preset dict (e.g. ``rtx5090``, ``rtx5070ti``, ``b200``, ``b300``)."""
    key = str(name).strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    canonical = _PRESET_ALIASES.get(key, key)
    return device_preset(canonical)


@dataclass
class WorkspacePlacement:
    """One workspace's aligned byte offset and footprint inside a combined :class:`MemoryPlan`."""

    name: str
    offset_bytes: int
    size_bytes: int
    align: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "offset_bytes": int(self.offset_bytes),
            "size_bytes": int(self.size_bytes),
            "align": int(self.align),
        }


@dataclass
class MemoryPlan:
    """Combined aligned slab plan across one or more :class:`Workspace` specs or layouts."""

    placements: tuple[WorkspacePlacement, ...]
    total_bytes: int
    device: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def device_bytes(self) -> int | None:
        if not self.device:
            return None
        val = self.device.get("total_memory") or self.device.get("memory_bytes")
        return int(val) if val is not None else None

    @property
    def fits(self) -> bool | None:
        cap = self.device_bytes
        if cap is None:
            return None
        return self.total_bytes <= cap

    @property
    def headroom_bytes(self) -> int | None:
        cap = self.device_bytes
        if cap is None:
            return None
        return cap - self.total_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "sleek.memory.plan.v1",
            "total_bytes": int(self.total_bytes),
            "device": dict(self.device) if self.device is not None else None,
            "device_bytes": self.device_bytes,
            "fits": self.fits,
            "headroom_bytes": self.headroom_bytes,
            "placements": [p.to_dict() for p in self.placements],
            "metadata": dict(self.metadata),
        }

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "MemoryPlan":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        placements = tuple(
            WorkspacePlacement(
                name=str(p["name"]),
                offset_bytes=int(p["offset_bytes"]),
                size_bytes=int(p["size_bytes"]),
                align=int(p.get("align", 16)),
            )
            for p in data.get("placements", ())
        )
        return cls(
            placements=placements,
            total_bytes=int(data["total_bytes"]),
            device=data.get("device"),
            metadata=dict(data.get("metadata") or {}),
        )

    def show(self, *, format: str = "text", width: int = 48) -> str:
        """Render this plan as a terminal summary or standalone SVG chart."""
        from ._viz import show

        return show(self, format=format, width=width)


def _align_up(n: int, align: int) -> int:
    if align <= 1:
        return n
    return ((n + align - 1) // align) * align


def _entry_nbytes(item: Any, idx: int) -> tuple[str, int, int]:
    """Extract ``(name, bytes, align)`` from a ``Workspace``, ``(name, bytes)`` pair, ``Layout``, or ``Arena``."""
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
        nm, raw = item
        if isinstance(raw, int) and not isinstance(raw, bool):
            return nm, int(raw), 16
        item_name = nm
        item = raw
    else:
        item_name = getattr(item, "name", None) or getattr(type(item), "__name__", f"ws_{idx}")

    if isinstance(item, Layout):
        # Layout spans are element counts; default 4 B/element only when caller passed bare Layout without nbytes.
        nbytes = int(getattr(item, "nbytes", item.total * 4))
        return str(item_name), nbytes, max(16, int(item.align))
    if isinstance(item, Arena):
        storage = getattr(item, "_storage", None)
        if storage:
            nbytes = sum(int(t.numel()) * int(t.element_size()) for t in storage.values())
        else:
            nbytes = sum(int(r.nbytes) for r in item.buffers.values()) if hasattr(item, "buffers") else 0
        return str(item_name), nbytes, 16
    if isinstance(item, dict) and "nbytes" in item:
        return str(item.get("name", item_name)), int(item["nbytes"]), int(item.get("align", 16))
    spec_fn = getattr(item, "spec", None)
    if callable(spec_fn):
        layout = spec_fn()
        if isinstance(layout, Layout):
            nbytes = int(getattr(layout, "nbytes", layout.total * 4))
            return str(item_name), nbytes, max(16, int(layout.align))
    raise TypeError(
        f"sleek.memory.plan: item {idx} ({type(item).__name__}) must be a Workspace, Layout, Arena, "
        "(name, bytes) tuple, or dict with 'nbytes'"
    )


def plan(
    *workspaces: Any,
    device: str | dict[str, Any] | None = None,
    align: int = 16,
    metadata: dict[str, Any] | None = None,
) -> MemoryPlan:
    """Compute a single aligned slab :class:`MemoryPlan` across workspaces without touching CUDA."""
    dev_rec = preset(device) if isinstance(device, str) else (dict(device) if device is not None else None)
    eff_align = max(1, int(align))
    placements: list[WorkspacePlacement] = []
    cursor = 0
    for idx, item in enumerate(workspaces):
        nm, nbytes, item_align = _entry_nbytes(item, idx)
        if nbytes < 0:
            raise ValueError(f"sleek.memory.plan: negative size {nbytes} for {nm!r}")
        a = max(eff_align, int(item_align))
        off = _align_up(cursor, a)
        placements.append(WorkspacePlacement(name=nm, offset_bytes=off, size_bytes=nbytes, align=a))
        cursor = off + nbytes
    return MemoryPlan(
        placements=tuple(placements),
        total_bytes=_align_up(cursor, eff_align),
        device=dev_rec,
        metadata=dict(metadata or {}),
    )
