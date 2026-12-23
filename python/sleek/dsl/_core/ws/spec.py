# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative unified SM100/SM103 ``tcgen05`` and SM120 desk schedule &
resource model plus Peled POR explicit-state BFS interleaving verifier.

Strictly standard-library Python: no ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..base import TARGETS, EmitError, InternalScheduleError

TCGEN05_REG_POOL = 65536
TCGEN05_MAX_CTA_THREADS = 1024
TCGEN05_MIN_REGS = 24
TCGEN05_MAX_REGS = 256
TCGEN05_VALID_TMEM_COLS = frozenset({32, 64, 128, 256, 512})
TCGEN05_RUBIN_TMEM_COLS = 576
TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS = frozenset({544, 576})


def tmem_needs_exclusive(cols: int, *, max_cols: int = 512) -> bool:
    """Return ``True`` iff ``cols`` requires a single PTX 9.5 ``.exclusive`` TMEM allocation on Vera Rubin.

    On Vera Rubin (``sm_107*``, ``max_cols == 576``), column allocations above 512 must be a
    multiple of 32 in ``(512, 576]`` (i.e. ``{544, 576}``) and are emitted as a single
    ``tcgen05.alloc...exclusive`` / ``tcgen05.dealloc...exclusive`` instruction pair.
    """
    if isinstance(cols, bool) or not isinstance(cols, int):
        return False
    if isinstance(max_cols, bool) or not isinstance(max_cols, int):
        return False
    return 512 < cols <= max_cols and cols in TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS


def tmem_round_up_cols(cols: int, *, max_cols: int = 512) -> int:
    """Return the smallest hardware-valid TMEM column allocation covering ``cols`` (``<= max_cols``).

    Valid sorted sizes are ``(32, 64, 128, 256, 512)`` on SM100/SM103/SM110, plus
    ``(544, 576)`` (single PTX 9.5 ``.exclusive`` allocation) when ``max_cols > 512`` (Vera Rubin).
    Returns ``0`` when ``cols == 0``.
    """
    if isinstance(cols, bool) or not isinstance(cols, int) or cols < 0:
        raise EmitError(
            "E-WS",
            f"illegal TMEM column allocation {cols} (must be non-negative int)",
            None,
            "choose a valid non-negative TMEM column count",
        )
    if isinstance(max_cols, bool) or not isinstance(max_cols, int) or max_cols < 0:
        raise EmitError(
            "E-WS",
            f"TMEM over-allocation: {cols} cols > {max_cols} max",
            None,
            "target a tcgen05 architecture with valid TMEM capacity",
        )
    if cols == 0:
        return 0
    if cols > max_cols:
        raise EmitError(
            "E-WS",
            f"TMEM over-allocation: {cols} cols > {max_cols} max",
            None,
            f"reduce TMEM allocation to <= {max_cols} columns",
        )
    candidates: tuple[int, ...] = (
        (*sorted(TCGEN05_VALID_TMEM_COLS), *sorted(TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS))
        if max_cols > 512
        else tuple(sorted(TCGEN05_VALID_TMEM_COLS))
    )
    for c in candidates:
        if c <= max_cols and c >= cols:
            return c
    raise EmitError(
        "E-WS",
        f"TMEM packing requires {cols} cols > hardware limit {max_cols}",
        None,
        "reduce accumulator stages, head_dim, or scale column footprint",
    )


def tmem_alloc_chunks(cols: int, *, max_cols: int = 512) -> tuple[int, ...]:
    """Validate a hardware TMEM column count and return its ``tcgen05.alloc`` chunk tuple.

    On SM100/SM103/SM110 (``max_cols <= 512``), ``cols`` must lie in
    ``TCGEN05_VALID_TMEM_COLS = {32, 64, 128, 256, 512}`` and returns ``(cols,)``.
    On Vera Rubin (``sm_107*``, ``max_cols > 512``), allocations above 512 must be a multiple
    of 32 in ``(512, max_cols]`` (``{544, 576}``) and return ``(cols,)`` — emitted as a single
    PTX 9.5 ``.exclusive`` ``tcgen05.alloc`` / ``tcgen05.dealloc`` (check with ``tmem_needs_exclusive``).
    """
    if isinstance(cols, bool) or not isinstance(cols, int) or cols <= 0:
        raise EmitError(
            "E-WS",
            f"illegal TMEM column allocation {cols} (must be positive power of 2 in {sorted(TCGEN05_VALID_TMEM_COLS)})",
            None,
            "choose a valid tcgen05.alloc column count (32, 64, 128, 256, or 512)",
        )
    if isinstance(max_cols, bool) or not isinstance(max_cols, int) or max_cols <= 0:
        raise EmitError(
            "E-WS",
            f"TMEM over-allocation: {cols} cols > {max_cols} max",
            None,
            "target a tcgen05 architecture with positive TMEM capacity",
        )
    if cols > max_cols:
        raise EmitError(
            "E-WS",
            f"TMEM over-allocation: {cols} cols > {max_cols} max",
            None,
            f"reduce TMEM allocation to <= {max_cols} columns",
        )
    if cols <= 512:
        if cols in TCGEN05_VALID_TMEM_COLS:
            return (cols,)
    elif cols in TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS:
        return (cols,)
    valid_desc = (
        f"{sorted(TCGEN05_VALID_TMEM_COLS)} or exclusive {sorted(TCGEN05_RUBIN_EXCLUSIVE_TMEM_COLS)} <= {max_cols}"
        if max_cols > 512
        else f"{sorted(TCGEN05_VALID_TMEM_COLS)}"
    )
    raise EmitError(
        "E-WS",
        f"illegal TMEM column allocation {cols} (must be in {valid_desc})",
        None,
        "choose a valid tcgen05.alloc column count (32, 64, 128, 256, or 512; or 544/576 .exclusive on sm_107)",
    )

_TC_ROLE_KINDS = frozenset({
    "load", "mma", "epilogue", "elementwise", "scheduler",
    "producer", "consumer", "padding",
})
_TC_CTA_SCOPES = frozenset({"all", "leader"})
_TC_TMEM_LAYOUTS = frozenset({"acc", "operand_a", "scale"})
_TC_CHAN_KINDS = frozenset({
    "tma_to_mma", "mma_to_threads", "threads_to_mma", "threads_to_threads",
    "tma_store", "clc_fetch",
    "tma_to_threads", "async_ring", "tile_ring",
})
_TC_CHAN_SCOPES = frozenset({"cta", "cluster"})
_TC_STEP_OPS = frozenset({
    "acquire", "issue_tma", "issue_mma", "tmem_load", "tmem_store", "tmem_copy",
    "wait_tmem_ld", "wait_tmem_st", "commit", "wait", "release",
    "fence_proxy", "named_barrier", "cluster_sync",
    "clc_try_cancel", "clc_wait_decode",
    "pdl_wait", "pdl_launch",
    "tma_store_commit", "tma_store_wait", "tail_drain",
    "tmem_alloc", "tmem_dealloc",
})


@dataclass(frozen=True)
class NamedBarrierSpec:
    """A CTA-internal named barrier (``bar.sync id, threads``)."""

    barrier_id: int
    threads: int
    purpose: str


def tcgen05_sf_tmem_cols(cta_m: int, cta_n: int, tile_k: int, sf_vec: int) -> tuple[int, int]:
    """Compute exact per-CTA TMEM column counts ``(sfa_cols, sfb_cols)`` matching CuTe's
    ``blockscaled_layout.make_tmem_layout_sfa/b`` (128-row scale-factor atoms x ``tile_k // sf_vec``)."""
    k_sf = tile_k // sf_vec
    sfa_cols = ((cta_m + 127) // 128) * k_sf
    sfb_cols = ((cta_n + 127) // 128) * k_sf
    return sfa_cols, sfb_cols


@dataclass(frozen=True)
class Tcgen05Role:
    """One warp-specialized role inside an SM100/SM103 tcgen05 CTA."""

    name: str
    kind: str                  # load | mma | epilogue | elementwise | scheduler
    warps: int
    regs: int = 0              # 0 -> compiler default; >0 -> setmaxnreg multiple of 8 in [24, 256]
    cta_scope: str = "all"     # "all" | "leader"
    warp_offset: int = 0

    @property
    def threads(self) -> int:
        return self.warps * 32


def pack_roles(specs: list[tuple[str, str, int, int]]) -> tuple[Tcgen05Role, ...]:
    """Build contiguous ``Tcgen05Role`` tuples with derived ``warp_offset``."""
    out: list[Tcgen05Role] = []
    off = 0
    for name, kind, warps, regs in specs:
        scope = "leader" if kind in ("scheduler", "mma") else "all"
        out.append(Tcgen05Role(name=name, kind=kind, warps=warps, regs=regs, cta_scope=scope, warp_offset=off))
        off += warps
    return tuple(out)


@dataclass(frozen=True)
class TmemResident:
    """One resident (or sub-region) allocated inside the 512-column Tensor Memory."""

    name: str
    col_start: int
    cols: int
    dtype: str                 # "f32" | "bf16" | "f16" | "e8m0"
    layout: str                # "acc" | "operand_a" | "scale"
    stages: int = 1
    alias_group: str = ""      # optional group name for intentional sub-region reuse (e.g. D6 S/P)

    @property
    def col_end(self) -> int:
        return self.col_start + self.stages * self.cols

    def stage_range(self, stage_idx: int, chunk: int = -1, split_chunks: int = 1) -> tuple[int, int]:
        """Return half-open TMEM column interval ``[lo, hi)`` for ``stage_idx`` (and optional chunk)."""
        s = stage_idx % max(1, self.stages)
        base = self.col_start + s * self.cols
        if chunk >= 0 and split_chunks > 1:
            cw = max(1, self.cols // split_chunks)
            lo = base + chunk * cw
            hi = base + self.cols if chunk == split_chunks - 1 else lo + cw
            return lo, hi
        return base, base + self.cols


class TmemPacker:
    """Declarative sequential and aliased 512-column Tensor Memory layout packer.

    Allocates contiguous or explicitly aliased ``TmemResident`` regions without
    manual column arithmetic in ``ws/`` builders or emitters, integrated directly
    into Sleek's ``Tcgen05Spec`` verifier.
    """

    def __init__(self, *, limit: int = 512) -> None:
        self._limit = int(limit)
        self._cursor = 0
        self._residents: list[TmemResident] = []
        self._by_name: dict[str, TmemResident] = {}

    @property
    def total_cols(self) -> int:
        return self._cursor

    def rounded_alloc_cols(self) -> int:
        """Smallest hardware-valid TMEM column allocation covering ``total_cols`` (``<= self._limit``).

        Supports standard power-of-2 allocations in ``{32, 64, 128, 256, 512}`` and Vera Rubin
        PTX 9.5 ``.exclusive`` allocations in ``{544, 576}`` when ``self._limit > 512``.
        """
        return tmem_round_up_cols(self._cursor, max_cols=self._limit)

    def alloc_chunks(self) -> tuple[int, ...]:
        """Return hardware ``tcgen05.alloc`` chunk sizes covering ``total_cols``."""
        return tmem_alloc_chunks(self.rounded_alloc_cols(), max_cols=self._limit)

    def alloc(
        self,
        name: str,
        cols: int,
        dtype: str,
        layout: str,
        *,
        stages: int = 1,
        align: int = 1,
        alias_group: str = "",
    ) -> TmemResident:
        """Reserve ``stages * cols`` contiguous columns at the next ``align``-aligned column."""
        if name in self._by_name:
            raise InternalScheduleError(f"TmemPacker: duplicate resident {name!r}")
        if cols <= 0 or stages <= 0 or align <= 0:
            raise InternalScheduleError(f"TmemPacker: invalid cols={cols}, stages={stages}, align={align}")
        start = ((self._cursor + align - 1) // align) * align
        end = start + stages * cols
        if end > self._limit:
            raise EmitError(
                "E-WS",
                f"TmemPacker: resident {name!r} [{start}..{end}) exceeds {self._limit}-column TMEM budget",
                None,
                "reduce stages, tile width, or alias non-overlapping residents",
            )
        res = TmemResident(
            name=name,
            col_start=start,
            cols=cols,
            dtype=dtype,
            layout=layout,
            stages=stages,
            alias_group=alias_group,
        )
        self._residents.append(res)
        self._by_name[name] = res
        self._cursor = max(self._cursor, end)
        return res

    def alias(
        self,
        name: str,
        base_name: str,
        cols: int,
        dtype: str,
        layout: str,
        *,
        col_offset: int = 0,
        stages: int = 1,
        alias_group: str = "",
    ) -> TmemResident:
        """Declare a sub-region intentionally aliasing ``base_name`` (e.g. attention S/P reuse)."""
        if name in self._by_name:
            raise InternalScheduleError(f"TmemPacker: duplicate resident {name!r}")
        if base_name not in self._by_name:
            raise InternalScheduleError(f"TmemPacker: unknown base resident {base_name!r}")
        base = self._by_name[base_name]
        start = base.col_start + int(col_offset)
        end = start + stages * cols
        if start < 0 or end > self._limit:
            raise EmitError(
                "E-WS",
                f"TmemPacker: aliased resident {name!r} [{start}..{end}) outside [0..{self._limit})",
                None,
                "check alias col_offset and column span",
            )
        grp = alias_group or base.alias_group
        res = TmemResident(
            name=name,
            col_start=start,
            cols=cols,
            dtype=dtype,
            layout=layout,
            stages=stages,
            alias_group=grp,
        )
        self._residents.append(res)
        self._by_name[name] = res
        self._cursor = max(self._cursor, end)
        return res

    def offset(self, name: str) -> int:
        return self._by_name[name].col_start

    def build(self) -> tuple[TmemResident, ...]:
        return tuple(self._residents)


@dataclass(frozen=True)
class Tcgen05Channel:
    """One producer->consumer pipeline channel in a tcgen05 schedule.

    Arrival counts and cluster TMA byte counts are derived from roles, scope, cta_group,
    and issued copies. Optional ``*_override`` fields exist strictly so callers/tests can
    inject faulty hand-typed counts and verify the checker rejects them.
    """

    name: str
    kind: str                            # tma_to_mma | mma_to_threads | threads_to_mma | threads_to_threads | tma_store | clc_fetch | tma_to_threads | async_ring | tile_ring
    producer_role: str
    consumer_roles: tuple[str, ...]
    stages: int
    scope: str = "cluster"               # "cta" | "cluster"
    tx_bytes_per_cta: int = 0
    cta_group: int = 2
    split_chunks: int = 1                # >1 for split-consumer / partial-resident hand-over (D6 Step 3)
    resource: str = ""                   # logical SMEM or TmemResident name guarded by this channel
    producer_arrivals_override: int | None = None
    consumer_arrivals_override: int | None = None
    tx_bytes_override: int | None = None
    stage_bytes: int = 0                 # per-stage SMEM data payload bytes (optional, used by desk channels)
    consumer_granularity: str = "thread" # "thread" | "warp" (for tma_to_threads release granularity)
    producer_granularity: str = "thread" # "thread" | "warp" (for threads_to_mma/threads_to_threads produce granularity)
    one_way: bool = False                # True for one-way mbarrier (no empty barrier; reuse gated by enclosing pipe)
    # Number of peer CTAs signaling the empty barrier of a TMA-multicast tma_to_mma channel
    # (mcast_m + mcast_n - 1 for joint AB; mcast_n / mcast_m for split A / B).
    # Validated at spec-build time so multicast consumer arrival counts cannot drift.
    mcast_peers: int = 1

    @property
    def bar_count(self) -> int:
        return self.stages if self.one_way else self.stages * 2

    def derived_producer_arrivals(self, roles: dict[str, Tcgen05Role]) -> int:
        prod = roles[self.producer_role]
        mult = self.cta_group if (self.scope == "cluster" and prod.cta_scope == "all") else 1
        if self.kind in ("tma_to_mma", "tma_to_threads", "clc_fetch", "tma_store"):
            return mult
        if self.kind == "mma_to_threads":
            return 1  # single elected leader thread issues tcgen05.commit
        if self.kind in ("threads_to_mma", "threads_to_threads", "async_ring", "tile_ring"):
            if self.producer_granularity == "warp":
                return prod.warps * mult
            return prod.threads * mult
        return 1

    def derived_consumer_arrivals(self, roles: dict[str, Tcgen05Role]) -> int:
        if self.kind == "tma_to_mma":
            return self.mcast_peers  # 1 per committing multicast peer CTA via tcgen05.commit
        if self.kind == "threads_to_mma":
            return 1  # MMA leader warp releases via tcgen05.commit
        if self.kind == "tma_to_threads":
            if self.consumer_granularity == "warp":
                cr0 = roles[self.consumer_roles[0]]
                mult = self.cta_group if (self.scope == "cluster" and cr0.cta_scope == "all") else 1
                return cr0.warps * mult
            total = 0
            for cn in self.consumer_roles:
                cr = roles[cn]
                mult = self.cta_group if (self.scope == "cluster" and cr.cta_scope == "all") else 1
                total += cr.threads * mult
            return total
        if self.kind in ("mma_to_threads", "threads_to_threads", "async_ring", "tile_ring"):
            total = 0
            for cn in self.consumer_roles:
                cr = roles[cn]
                mult = self.cta_group if (self.scope == "cluster" and cr.cta_scope == "all") else 1
                total += cr.threads * mult
            return total
        if self.kind == "clc_fetch":
            return sum(roles[cn].warps for cn in self.consumer_roles)
        return 1

    def derived_tx_bytes(self, roles: dict[str, Tcgen05Role]) -> int:
        if self.kind not in ("tma_to_mma", "tma_to_threads"):
            return self.tx_bytes_per_cta
        prod = roles[self.producer_role]
        mult = self.cta_group if (self.scope == "cluster" and prod.cta_scope == "all") else 1
        return self.tx_bytes_per_cta * mult


@dataclass(frozen=True)
class SchedStep:
    """One typed scheduling primitive inside a role's prologue/tile/K/epilogue/tail sequence."""

    op: str
    target: str = ""
    bytes: int = 0
    chunk: int = -1
    col_start: int | None = None
    cols: int | None = None
    operand: str = ""
    sources: tuple[str, ...] = ()
    dest: str = ""
    wait_group: int = 0
    scope: str = ""
    multiplicity: int = 1      # compile-time PTX instruction multiplicity (e.g. range_constexpr subtiles)


@dataclass(frozen=True)
class RoleSchedule:
    """Abstract control-flow template for one role."""

    role: str
    prologue: tuple[SchedStep, ...] = ()
    per_tile: tuple[SchedStep, ...] = ()
    per_k: tuple[SchedStep, ...] = ()
    per_tile_epilogue: tuple[SchedStep, ...] = ()
    tail: tuple[SchedStep, ...] = ()

    def all_steps(self) -> tuple[SchedStep, ...]:
        return self.prologue + self.per_tile + self.per_k + self.per_tile_epilogue + self.tail


def _ranges_overlap(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    return (lo, hi) if lo < hi else None


def _spec_prog_name(prog, default: str) -> str:
    if isinstance(prog, str):
        return prog
    return str(getattr(prog, "name", default))


@dataclass(frozen=True)
class Tcgen05Spec:
    """Unified declarative schedule + resource model for SM100/SM103 ``tcgen05`` and SM120 desk kernels."""

    name: str
    roles: tuple[Tcgen05Role, ...]
    tmem_residents: tuple[TmemResident, ...]
    channels: tuple[Tcgen05Channel, ...]
    named_barriers: tuple[NamedBarrierSpec, ...] = ()
    schedules: tuple[RoleSchedule, ...] = ()
    operand_provenance: tuple[tuple[str, str], ...] = ()  # ((operand_name, "static"|"upstream"), ...)
    smem_bytes: int = 0
    smem_cap: int | None = None
    tmem_cols: int = 256
    target: str = "sm_100f"
    cta_group: int = 2
    cluster_shape: tuple[int, int, int] = (2, 1, 1)
    use_clc: bool = False
    use_pdl: bool = False
    allocator_role: str = "mma"
    extra_tma_stores_per_tile: int = 1
    meta: tuple[tuple[str, Any], ...] = ()
    order_bars: int = 0
    pdl_enabled: bool = False
    family: str = "gemm"
    smem_capacity: int | None = None
    reg_pool: int = TCGEN05_REG_POOL

    def __post_init__(self) -> None:
        if self.smem_cap is None:
            if self.smem_capacity is not None:
                object.__setattr__(self, "smem_cap", self.smem_capacity)
            else:
                tgt = TARGETS.get(self.target)
                default_cap = max(tgt.smem_capacity, tgt.max_cluster_smem_cap) if tgt is not None else 232448
                object.__setattr__(self, "smem_cap", default_cap)
                object.__setattr__(self, "smem_capacity", default_cap)
        elif self.smem_capacity is None:
            object.__setattr__(self, "smem_capacity", self.smem_cap)
        if self.pdl_enabled and not self.use_pdl:
            object.__setattr__(self, "use_pdl", True)
        elif self.use_pdl and not self.pdl_enabled:
            object.__setattr__(self, "pdl_enabled", True)

    @property
    def total_warps(self) -> int:
        return sum(r.warps for r in self.roles)

    @property
    def total_threads(self) -> int:
        return self.total_warps * 32

    @property
    def total_regs(self) -> int:
        return sum(r.threads * r.regs for r in self.roles if r.regs > 0)

    @property
    def total_smem_bytes(self) -> int:
        return self.smem_bytes

    def role(self, name: str) -> Tcgen05Role:
        for r in self.roles:
            if r.name == name:
                return r
        raise KeyError(name)

    def channel(self, name: str) -> Tcgen05Channel:
        for c in self.channels:
            if c.name == name:
                return c
        raise KeyError(name)

    def tmem_offset(self, name: str) -> int:
        """Return the verified base TMEM column offset of resident ``name``."""
        for t in self.tmem_residents:
            if t.name == name:
                return t.col_start
        raise KeyError(name)

    def summary(self) -> str:
        r_str = ", ".join(f"{r.name}({r.warps}w" + (f"@{r.regs}r)" if r.regs else ")") for r in self.roles)
        c_str = ", ".join(
            f"{c.name}:{c.kind}[{c.stages}x{c.stage_bytes or c.tx_bytes_per_cta}B]"
            for c in self.channels
        )
        cap = min(self.smem_cap, self.smem_capacity) if self.smem_capacity is not None else self.smem_cap
        return (
            f"Tcgen05Spec({self.name}, {self.total_threads}t, smem={self.smem_bytes}/{cap}B, "
            f"regs={self.total_regs}/{self.reg_pool}, roles=[{r_str}], channels=[{c_str}], "
            f"pdl={self.pdl_enabled})"
        )

    def role_map(self) -> dict[str, Tcgen05Role]:
        return {r.name: r for r in self.roles}

    def chan_map(self) -> dict[str, Tcgen05Channel]:
        return {c.name: c for c in self.channels}

    def res_map(self) -> dict[str, TmemResident]:
        return {t.name: t for t in self.tmem_residents}

    def prov_map(self) -> dict[str, str]:
        return dict(self.operand_provenance)

    def expected_ptx_counts(self, *, allow_racy: bool = False) -> dict[str, int]:
        """Derive expected tcgen05 PTX instruction counts from the declarative schedule."""
        allocs = 0
        deallocs = 0
        commits = 0
        lds = 0
        sts = 0
        wait_lds = 0
        wait_sts = 0
        tma_stores = 0
        fences = 0
        cmap = self.chan_map()
        for rs in self.schedules:
            for st in rs.all_steps():
                mult = max(0, int(st.multiplicity))
                if st.op == "tmem_alloc":
                    allocs += mult
                elif st.op == "tmem_dealloc":
                    deallocs += mult
                elif st.op == "commit":
                    ch = cmap.get(st.target)
                    if ch is not None and ch.kind == "mma_to_threads":
                        commits += mult
                elif st.op == "release":
                    ch = cmap.get(st.target)
                    if ch is not None and ch.kind in ("tma_to_mma", "threads_to_mma"):
                        commits += mult
                elif st.op == "tmem_load":
                    lds += mult
                elif st.op == "tmem_store":
                    sts += mult
                elif st.op == "wait_tmem_ld":
                    wait_lds += mult
                elif st.op == "wait_tmem_st":
                    wait_sts += mult
                elif st.op == "tma_store_commit":
                    tma_stores += mult
                elif st.op == "fence_proxy" and not allow_racy:
                    fences += mult
        return {
            "alloc": allocs,
            "dealloc": deallocs,
            "relinquish": 1 if allocs > 0 else 0,
            "commit": commits,
            "tmem_load": lds,
            "tmem_store": sts,
            "wait_ld": wait_lds,
            "wait_st": wait_sts,
            "tma_store": tma_stores,
            "fence_proxy_async": fences,
        }

    def format_schedule(self) -> str:
        """Human-readable schedule summary embedded in ``explain(prog)``."""
        rmap = self.role_map()
        lines = [
            f"tcgen05 schedule {self.name}: target={self.target}, cta_group={self.cta_group}, "
            f"cluster={self.cluster_shape}, threads={self.total_threads}, "
            f"smem={self.smem_bytes}/{self.smem_cap} B, tmem={self.tmem_cols} cols, "
            f"clc={self.use_clc}, pdl={self.use_pdl}",
            "  roles:",
        ]
        for r in self.roles:
            reg_s = f" regs={r.regs}" if r.regs else ""
            lines.append(
                f"    {r.name:<12} kind={r.kind:<11} warps={r.warps} (offset {r.warp_offset}) "
                f"scope={r.cta_scope}{reg_s}"
            )
        if self.tmem_residents:
            lines.append("  tmem residents:")
            for tr in self.tmem_residents:
                ag = f" alias_group={tr.alias_group}" if tr.alias_group else ""
                lines.append(
                    f"    {tr.name:<12} cols=[{tr.col_start}..{tr.col_end}) "
                    f"({tr.stages}x{tr.cols}) dtype={tr.dtype} layout={tr.layout}{ag}"
                )
        if self.channels:
            lines.append("  channels:")
            for ch in self.channels:
                pa = ch.derived_producer_arrivals(rmap)
                ca = ch.derived_consumer_arrivals(rmap)
                tx = ch.derived_tx_bytes(rmap)
                tx_s = f" tx={tx}B" if tx else ""
                sp_s = f" chunks={ch.split_chunks}" if ch.split_chunks > 1 else ""
                lines.append(
                    f"    {ch.name:<10} {ch.kind:<14} {ch.producer_role} -> {','.join(ch.consumer_roles)} "
                    f"stages={ch.stages} scope={ch.scope} arr=({pa},{ca}){tx_s}{sp_s}"
                )
        if self.schedules:
            lines.append("  steps:")
            for rs in self.schedules:
                def _fmt(steps: tuple[SchedStep, ...]) -> str:
                    if not steps:
                        return "-"
                    parts = []
                    for s in steps:
                        lbl = s.op
                        if s.target:
                            lbl += f"({s.target}" + (f"[{s.chunk}]" if s.chunk >= 0 else "") + ")"
                        elif s.dest:
                            lbl += f"({','.join(s.sources)}->{s.dest})"
                        parts.append(lbl)
                    return " -> ".join(parts)
                lines.append(f"    {rs.role}:")
                if rs.prologue:
                    lines.append(f"      prologue: {_fmt(rs.prologue)}")
                if rs.per_tile:
                    lines.append(f"      per_tile: {_fmt(rs.per_tile)}")
                if rs.per_k:
                    lines.append(f"      per_k:    {_fmt(rs.per_k)}")
                if rs.per_tile_epilogue:
                    lines.append(f"      tile_epi: {_fmt(rs.per_tile_epilogue)}")
                if rs.tail:
                    lines.append(f"      tail:     {_fmt(rs.tail)}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ verification
    def verify(
        self,
        *,
        allow_racy: bool = False,
        stage_cap: int | None = 3,
        max_states: int = 15000,
    ) -> dict[str, Any]:
        """Run all 9 static checks plus bounded explicit-state BFS interleaving verification."""
        from .verify import verify_tcgen05_spec

        return verify_tcgen05_spec(
            self,
            allow_racy=allow_racy,
            stage_cap=stage_cap,
            max_states=max_states,
        )

    def emit_skeleton(
        self,
        *,
        include_host: bool = True,
        verify: bool = True,
    ) -> str:
        """Emit a verified, compile-ready CuTe DSL warp-specialized kernel skeleton."""
        from .skeleton import emit_tcgen05_skeleton

        return emit_tcgen05_skeleton(self, include_host=include_host, verify=verify)
