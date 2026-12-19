# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-Python SM120+ hardware descriptor, L2 cache-policy, PDL, and warp-reduction planner rules.

Device lowering helpers (``@dsl_user_op`` using ``cutlass.cute.arch.inline_ptx``) live in
``sleek.dsl._device.arch_ops`` so ``sleek.dsl._core`` stays strictly standard-library only.
"""
from __future__ import annotations

from dataclasses import dataclass

from .base import CARDS, TARGETS

CARD_L2_BYTES: dict[str, int] = {k: c.l2_bytes for k, c in CARDS.items()}


@dataclass(frozen=True)
class L2AccessPlan:
    """Planner-chosen L2/L1 access policy for a global buffer."""

    policy: str            # "evict_normal" | "evict_first" | "evict_last" | "evict_unchanged"
    l1_no_alloc: bool      # True -> ld.global.L1::no_allocate (bypass L1 on single-use streaming reads)
    prefetch: bool         # True -> emit prefetch.global.L2 ahead of consumer
    persist_bytes: int     # >0 -> L2 range-pin / access-policy window bytes


def plan_l2_pingpong(buf_bytes: int, l2_bytes: int = 48 * 1024 * 1024) -> tuple[bool, int]:
    """Automatic L2 cache policy for multi-pass ping-pong kernels (e.g. Onesweep radix sort).

    Returns ``(evict_first_loads, store_pin_bytes)``:
      - ``evict_first_loads``: True when ``2 * buf_bytes`` is in ``[0.9 * L2, 8 * L2]``.
      - ``store_pin_bytes``: ``2/3 * L2`` when ``buf_bytes`` is in ``[0.95 * L2, 5.5 * L2]``.
    """
    if buf_bytes <= 0 or l2_bytes <= 0:
        return (False, 0)
    two_buf = 2 * buf_bytes
    evict_first = (two_buf * 10 >= l2_bytes * 9) and (two_buf <= l2_bytes * 8)
    pin_bytes = 0
    if buf_bytes * 20 >= l2_bytes * 19 and buf_bytes * 2 <= l2_bytes * 11:
        pin_bytes = (l2_bytes * 2) // 3
    return (evict_first, pin_bytes)


def plan_l2_access(role: str, buf_bytes: int, l2_bytes: int = 48 * 1024 * 1024) -> L2AccessPlan:
    """Automatic L2/L1 cache policy derived from buffer reuse role and card L2 capacity.

    Roles:
      - ``"streaming"``: single-use read/write buffer — bypass L1 and mark ``evict_first`` once
        the buffer exceeds 50% of L2 so hot reused weights/tables stay resident in L2.
      - ``"reused"``: hot weights / tables / scales — mark ``evict_last`` and allow L2 persistence
        window up to 50% of L2 when the buffer fits.
      - ``"pingpong"``: multi-pass read/write buffer — delegates to ``plan_l2_pingpong``.
    """
    if role == "streaming":
        large = buf_bytes * 2 >= l2_bytes
        return L2AccessPlan(
            policy="evict_first" if large else "evict_normal",
            l1_no_alloc=large,
            prefetch=large,
            persist_bytes=0,
        )
    if role == "reused":
        fits = 0 < buf_bytes <= (l2_bytes // 2)
        return L2AccessPlan(
            policy="evict_last" if fits else "evict_normal",
            l1_no_alloc=False,
            prefetch=True,
            persist_bytes=buf_bytes if fits else 0,
        )
    if role == "pingpong":
        ev, pin = plan_l2_pingpong(buf_bytes, l2_bytes)
        return L2AccessPlan(
            policy="evict_first" if ev else "evict_unchanged",
            l1_no_alloc=False,
            prefetch=ev,
            persist_bytes=pin,
        )
    raise ValueError(f"unknown L2 buffer role {role!r}; expected 'streaming', 'reused', or 'pingpong'")


def plan_pdl(chained_stages: int, *, in_graph: bool = False, target: str = "sm_120a") -> bool:
    """Automatic Hopper/Blackwell Programmatic Dependent Launch (PDL) rule.

    Keyed on ``TARGETS[target].has("pdl")`` (covering ``sm_100a``, ``sm_103a``, ``sm_120a``,
    ``sm_121a``, plus ``sm_90*`` fallback) whenever multiple dependent launches are chained in
    one op or the kernel executes inside a CUDA graph.
    """
    t = TARGETS.get(target)
    has_pdl = t.has("pdl") if t is not None else target.startswith("sm_90")
    if not has_pdl:
        return False
    return chained_stages >= 2 or in_graph


def plan_warp_redux(dtype_name: str, op_name: str, *, target: str = "sm_120a") -> str | None:
    """Return the audited hardware ``warp_redux_sync`` kind when supported bit-identically on ``target``.

    Measured on RTX 5070 Ti (``sm_120a``): ``redux.sync.{add,min,max}.{s32,u32}`` is native hardware;
    ``redux.sync.{min,max}.f32`` is datacenter Blackwell (``Target.has("redux_f32")``: ``sm_100a``,
    ``sm_103a``) only and rejected by ``ptxas`` on ``sm_120a``.
    """
    tbl = {
        ("int32", "add"): "add",
        ("int32", "min"): "min",
        ("int32", "max"): "max",
        ("uint32", "add"): "add",
        ("uint32", "min"): "umin",
        ("uint32", "max"): "umax",
    }
    if (dtype_name, op_name) in tbl:
        return tbl[(dtype_name, op_name)]
    t = TARGETS.get(target)
    if t is not None and t.has("redux_f32") and dtype_name == "float32" and op_name in ("min", "max"):
        return f"f{op_name}"
    return None
