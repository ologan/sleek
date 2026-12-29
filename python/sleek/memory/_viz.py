# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-dependency terminal and SVG renderers for :class:`sleek.memory.MemoryPlan`."""
from __future__ import annotations

import html
from typing import Any

_COLORS = ("#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4")


def _fmt_bytes(n: int) -> str:
    if n >= 1 << 30:
        return f"{n / (1 << 30):.2f} GiB"
    if n >= 1 << 20:
        return f"{n / (1 << 20):.2f} MiB"
    if n >= 1 << 10:
        return f"{n / (1 << 10):.1f} KiB"
    return f"{n} B"


def _render_text(mp: Any, width: int = 40) -> str:
    total = int(mp.total_bytes)
    cap = mp.device_bytes
    denom = max(1, cap if cap is not None and cap > 0 else total)
    lines = [f"MemoryPlan: total={_fmt_bytes(total)} ({total} B)"]
    if cap is not None:
        status = "FITS" if mp.fits else "OOM"
        dev_name = (mp.device or {}).get("name", "device")
        lines.append(
            f"Device:     {dev_name} ({_fmt_bytes(cap)}) — {status} (headroom={_fmt_bytes(int(mp.headroom_bytes or 0))})"
        )
    if not mp.placements:
        lines.append("  (no workspaces)")
        return "\n".join(lines)
    bar_w = max(8, int(width))
    max_name = max(len(p.name) for p in mp.placements)
    for p in mp.placements:
        fill = min(bar_w, max(1 if p.size_bytes > 0 else 0, round((p.size_bytes / denom) * bar_w)))
        bar = "#" * fill + "." * (bar_w - fill)
        lines.append(f"  {p.name:<{max_name}}  [{bar}]  {_fmt_bytes(p.size_bytes):>10}  @{p.offset_bytes}")
    return "\n".join(lines)


def _render_svg(mp: Any) -> str:
    total = int(mp.total_bytes)
    cap = mp.device_bytes
    denom = max(1, cap if cap is not None and cap > 0 else total)
    w = 720
    row_h = 28
    top = 48
    h = top + max(1, len(mp.placements)) * row_h + 36
    bar_x = 180
    bar_w = 400
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<rect width="100%" height="100%" fill="#0f172a"/>',
        '<text x="16" y="26" fill="#e2e8f0" font-family="monospace" font-size="14">'
        f'Sleek MemoryPlan: {_fmt_bytes(total)}'
        + (f' / {_fmt_bytes(cap)} ({"FITS" if mp.fits else "OOM"})' if cap is not None else "")
        + "</text>",
    ]
    for i, p in enumerate(mp.placements):
        y = top + i * row_h
        x = bar_x + round((p.offset_bytes / denom) * bar_w)
        pw = max(2 if p.size_bytes > 0 else 0, round((p.size_bytes / denom) * bar_w))
        color = _COLORS[i % len(_COLORS)]
        parts.append(
            f'<text x="16" y="{y + 16}" fill="#cbd5e1" font-family="monospace" font-size="12">'
            f"{html.escape(p.name)}</text>"
        )
        parts.append(f'<rect x="{bar_x}" y="{y + 4}" width="{bar_w}" height="16" fill="#1e293b" rx="2"/>')
        if pw > 0:
            parts.append(f'<rect x="{x}" y="{y + 4}" width="{min(pw, bar_x + bar_w - x)}" height="16" fill="{color}" rx="2"/>')
        parts.append(
            f'<text x="{bar_x + bar_w + 10}" y="{y + 16}" fill="#94a3b8" font-family="monospace" font-size="11">'
            f"{_fmt_bytes(p.size_bytes)}</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def show(plan_obj: Any, *, format: str = "text", width: int = 40) -> str:
    """Render a :class:`MemoryPlan` or plan dict in ``"text"`` or ``"svg"`` format."""
    from ._workspace import MemoryPlan, WorkspacePlacement

    if isinstance(plan_obj, dict):
        placements = tuple(
            WorkspacePlacement(
                name=str(p["name"]),
                offset_bytes=int(p["offset_bytes"]),
                size_bytes=int(p["size_bytes"]),
                align=int(p.get("align", 16)),
            )
            for p in plan_obj.get("placements", ())
        )
        mp = MemoryPlan(
            placements=placements,
            total_bytes=int(plan_obj["total_bytes"]),
            device=plan_obj.get("device"),
            metadata=dict(plan_obj.get("metadata") or {}),
        )
    else:
        mp = plan_obj

    fmt = str(format).lower()
    if fmt == "text":
        return _render_text(mp, width=width)
    if fmt == "svg":
        return _render_svg(mp)
    raise ValueError(f"sleek.memory.show: unsupported format {format!r}; expected 'text' or 'svg'")
