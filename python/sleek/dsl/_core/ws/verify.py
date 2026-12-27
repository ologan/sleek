# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static structural checks and Peled POR explicit-state BFS verifier for ``Tcgen05Spec`` (Layer 4).

Strictly standard-library Python: no ``cutlass``, ``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

from collections import deque
from typing import Any

from ..base import TARGETS, EmitError, InternalScheduleError
from .spec import (
    TCGEN05_MAX_CTA_THREADS,
    TCGEN05_MAX_REGS,
    TCGEN05_MIN_REGS,
    TCGEN05_REG_POOL,
    TCGEN05_VALID_TMEM_COLS,
    _TC_CHAN_KINDS,
    _TC_CHAN_SCOPES,
    _TC_CTA_SCOPES,
    _TC_ROLE_KINDS,
    _TC_STEP_OPS,
    _TC_TMEM_LAYOUTS,
    NamedBarrierSpec,
    RoleSchedule,
    SchedStep,
    Tcgen05Channel,
    Tcgen05Role,
    Tcgen05Spec,
    TmemResident,
    _ranges_overlap,
    tmem_alloc_chunks,
)


class _Tcgen05Verifier:
    """Static + Peled POR explicit-state BFS verifier bound to a ``Tcgen05Spec``."""

    def __init__(self, spec: Tcgen05Spec) -> None:
        self._spec = spec

    def __getattr__(self, name: str) -> Any:
        return getattr(self._spec, name)

    # ------------------------------------------------------------------ verification (D2 checks 1..9 + P2)
    def verify(
        self,
        *,
        allow_racy: bool = False,
        stage_cap: int | None = 3,
        max_states: int = 15000,
    ) -> dict[str, Any]:
        """Run all 9 static checks plus bounded explicit-state BFS interleaving verification."""
        tgt = TARGETS.get(self.target)
        is_tcgen05_target = (
            bool(tgt.has("tcgen05"))
            if tgt is not None
            else self.target.startswith(("sm_100", "sm_103", "sm_107", "sm_110"))
        )
        is_tcgen05_tmem = (
            self.tmem_cols > 0
            or bool(self.tmem_residents)
            or any(c.kind in ("tma_to_mma", "mma_to_threads", "threads_to_mma") for c in self.channels)
        )
        tmem_max = tgt.tmem_cols if tgt is not None and tgt.tmem_cols > 0 else (512 if is_tcgen05_target else 0)
        hw_smem = (
            max(tgt.smem_capacity, tgt.max_cluster_smem_cap)
            if tgt is not None
            else (232448 if is_tcgen05_target else 101376)
        )

        # ---- Check 1: Capacity (threads, register pool + warpgroup consistency, SMEM, TMEM cols)
        if not self.roles:
            raise InternalScheduleError(f"{self.name}: Tcgen05Spec has no roles")
        if self.cta_group not in (1, 2):
            raise EmitError("E-WS", f"{self.name}: invalid cta_group={self.cta_group}", None, "use 1 or 2")
        rmap: dict[str, Tcgen05Role] = {}
        wg_regs: dict[int, int] = {}
        for r in self.roles:
            if r.kind not in _TC_ROLE_KINDS:
                raise InternalScheduleError(f"{self.name}: role {r.name!r} unknown kind {r.kind!r} (expected {sorted(_TC_ROLE_KINDS)})")
            if r.cta_scope not in _TC_CTA_SCOPES:
                raise InternalScheduleError(f"{self.name}: role {r.name!r} unknown cta_scope {r.cta_scope!r}")
            if r.name in rmap:
                raise InternalScheduleError(f"{self.name}: duplicate role {r.name!r}")
            if r.warps < 1:
                raise InternalScheduleError(f"{self.name}: role {r.name!r} warps={r.warps} < 1")
            if r.regs != 0:
                if r.regs < TCGEN05_MIN_REGS or r.regs > TCGEN05_MAX_REGS or (r.regs % 8) != 0:
                    raise EmitError(
                        "E-WS",
                        f"{self.name}: role {r.name!r} regs={r.regs} must be a multiple of 8 in [{TCGEN05_MIN_REGS}, {TCGEN05_MAX_REGS}]",
                        None, "choose a legal setmaxnreg budget",
                    )
                for w_i in range(r.warp_offset, r.warp_offset + r.warps):
                    wg = w_i // 4
                    if wg in wg_regs and wg_regs[wg] != r.regs:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: warpgroup {wg} register inconsistency ({wg_regs[wg]} vs {r.regs} on role {r.name!r})",
                            None, "give all warps in the same 4-warp group equal setmaxnreg budgets",
                        )
                    wg_regs[wg] = r.regs
            rmap[r.name] = r

        if self.total_threads > TCGEN05_MAX_CTA_THREADS:
            raise EmitError("E-WS", f"{self.name}: CTA threads {self.total_threads} > {TCGEN05_MAX_CTA_THREADS}", None, "reduce warps")
        if any(r.regs > 0 for r in self.roles):
            # Empirically measured CTAPOOL budget on B200 (240/32 = 65,536 hung in USETMAXREG.TRY_ALLOC.CTAPOOL;
            # 240/24 = 64,512 passed 12/12 blocks; consistent with FlashAttention's 240/24 split).
            # Formula matches `cta_wg_threads * floor(65536 / cta_wg_threads / 8) * 8` (168 * 384 = 64,512).
            cta_wg_threads = ((self.total_warps + 3) // 4) * 128
            launch_regs_per_thr = ((self.reg_pool // cta_wg_threads) // 8) * 8
            cta_reg_pool = cta_wg_threads * launch_regs_per_thr
            wg_total_regs = sum(128 * r_wg for r_wg in wg_regs.values())
            if self.total_regs > self.reg_pool or wg_total_regs > cta_reg_pool:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: register pool overflow: {wg_total_regs} warpgroup regs > hardware CTAPOOL "
                    f"{cta_reg_pool} ({cta_wg_threads} thr * {launch_regs_per_thr} launch regs on {self.target})",
                    None, "reduce per-role setmaxnreg budgets so sum(128 * wg_regs) <= CTAPOOL",
                )
        eff_smem_cap = self.smem_capacity if self.smem_capacity is not None else self.smem_cap
        if max(self.smem_cap, eff_smem_cap) > hw_smem:
            raise EmitError("E-WS", f"{self.name}: smem_cap {max(self.smem_cap, eff_smem_cap)} B > hardware limit {hw_smem} B", None, "lower smem_cap")
        min_smem_cap = min(self.smem_cap, eff_smem_cap)
        if self.smem_bytes > min_smem_cap:
            raise EmitError("E-WS", f"{self.name}: SMEM overflow: {self.smem_bytes} B > {min_smem_cap} B", None, "reduce stages or tile size")
        tmem_chunks: tuple[int, ...] = ()
        if is_tcgen05_tmem:
            try:
                tmem_chunks = tmem_alloc_chunks(self.tmem_cols, max_cols=tmem_max)
            except EmitError as exc:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: {exc.message} ({self.target})",
                    exc.where,
                    exc.fix,
                ) from None

        res_map: dict[str, TmemResident] = {}
        for tr in self.tmem_residents:
            if tr.name in res_map:
                raise InternalScheduleError(f"{self.name}: duplicate TmemResident {tr.name!r}")
            if tr.layout not in _TC_TMEM_LAYOUTS:
                raise InternalScheduleError(f"{self.name}: TmemResident {tr.name!r} unknown layout {tr.layout!r} (expected {sorted(_TC_TMEM_LAYOUTS)})")
            if tr.col_start < 0 or tr.cols <= 0 or tr.stages < 1 or tr.col_end > self.tmem_cols:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: TmemResident {tr.name!r} columns [{tr.col_start}..{tr.col_end}) exceed allocated TMEM [0..{self.tmem_cols})",
                    None, "increase tmem_cols or adjust resident column offsets",
                )
            res_map[tr.name] = tr

        # Named barriers check
        seen_bids: dict[int, str] = {}
        for nb in self.named_barriers:
            if nb.barrier_id < 0 or nb.barrier_id > 15:
                raise EmitError("E-WS", f"{self.name}: NamedBarrier id={nb.barrier_id} out of range 0..15", None, "use 0..15")
            if nb.barrier_id in seen_bids:
                raise EmitError("E-WS", f"{self.name}: NamedBarrier id={nb.barrier_id} collision", None, "use distinct IDs")
            if nb.threads < 32 or nb.threads > self.total_threads or (nb.threads % 32) != 0:
                raise EmitError("E-WS", f"{self.name}: NamedBarrier id={nb.barrier_id} threads={nb.threads} invalid", None, "match participating threads")
            seen_bids[nb.barrier_id] = nb.purpose

        # ---- Check 2: Derived arrival counts & leader-routed TMA byte counts
        cmap: dict[str, Tcgen05Channel] = {}
        for ch in self.channels:
            if ch.name in cmap:
                raise InternalScheduleError(f"{self.name}: duplicate channel {ch.name!r}")
            if ch.kind not in _TC_CHAN_KINDS:
                raise InternalScheduleError(f"{self.name}: channel {ch.name!r} unknown kind {ch.kind!r} (expected {sorted(_TC_CHAN_KINDS)})")
            if ch.scope not in _TC_CHAN_SCOPES:
                raise InternalScheduleError(f"{self.name}: channel {ch.name!r} unknown scope {ch.scope!r}")
            if ch.stages < 1 or ch.split_chunks < 1:
                raise EmitError("E-WS", f"{self.name}: channel {ch.name!r} invalid stages={ch.stages}/split_chunks={ch.split_chunks}", None, "use >= 1")
            if ch.mcast_peers < 1:
                raise EmitError("E-WS", f"{self.name}: channel {ch.name!r} invalid mcast_peers={ch.mcast_peers}", None, "use >= 1")
            if ch.producer_role not in rmap:
                raise InternalScheduleError(f"{self.name}: channel {ch.name!r} unknown producer {ch.producer_role!r}")
            if not ch.consumer_roles or any(cn not in rmap for cn in ch.consumer_roles):
                raise InternalScheduleError(f"{self.name}: channel {ch.name!r} unknown consumer in {ch.consumer_roles!r}")
            exp_pa = ch.derived_producer_arrivals(rmap)
            exp_ca = ch.derived_consumer_arrivals(rmap)
            if ch.producer_arrivals_override is not None and ch.producer_arrivals_override != exp_pa:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: channel {ch.name!r} wrong producer arrival count {ch.producer_arrivals_override} (derived {exp_pa})",
                    None, "derive arrival count from role warps, scope, and cta_group",
                )
            if ch.consumer_arrivals_override is not None and ch.consumer_arrivals_override != exp_ca:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: channel {ch.name!r} wrong consumer arrival count {ch.consumer_arrivals_override} (derived {exp_ca})",
                    None, "derive arrival count from consumer threads, scope, and cta_group",
                )
            exp_tx = ch.derived_tx_bytes(rmap)
            if ch.tx_bytes_override is not None and ch.tx_bytes_override != exp_tx:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: channel {ch.name!r} wrong TMA byte count {ch.tx_bytes_override} B (derived {exp_tx} B for scope={ch.scope}, cta_group={ch.cta_group})",
                    None, "derive TMA tx_bytes from per-CTA copy bytes x cluster cta_group",
                )
            cmap[ch.name] = ch

        # Validate schedules exist and all step ops are known
        smap: dict[str, RoleSchedule] = {}
        for rs in self.schedules:
            if rs.role not in rmap:
                raise InternalScheduleError(f"{self.name}: schedule references unknown role {rs.role!r}")
            if rs.role in smap:
                raise InternalScheduleError(f"{self.name}: duplicate schedule for role {rs.role!r}")
            for st in rs.all_steps():
                if st.op not in _TC_STEP_OPS:
                    raise EmitError("E-WS", f"{self.name}: unknown step op {st.op!r} in role {rs.role!r}", None, f"use {sorted(_TC_STEP_OPS)}")
            smap[rs.role] = rs
        for rn in rmap:
            if rn not in smap:
                raise EmitError("E-WS", f"{self.name}: role {rn!r} has no RoleSchedule", None, "provide a schedule for every role")

        # Verify issued TMA bytes match channel tx_bytes_per_cta (per acquire)
        for ch in self.channels:
            if ch.kind in ("tma_to_mma", "tma_to_threads"):
                prod_rs = smap[ch.producer_role]
                p_all = prod_rs.per_k + prod_rs.per_tile
                tma_steps = [st for st in p_all if st.op == "issue_tma" and st.target == ch.name]
                if not tma_steps:
                    raise EmitError("E-WS", f"{self.name}: channel {ch.name!r} producer {ch.producer_role!r} issues no TMA copy", None, "emit issue_tma steps")
                acq_cnt = max(1, sum(1 for st in p_all if st.op == "acquire" and st.target == ch.name))
                issued_sum = sum(st.bytes for st in tma_steps)
                exp_sum = ch.tx_bytes_per_cta * acq_cnt
                if ch.tx_bytes_per_cta <= 0 or issued_sum != exp_sum:
                    raise EmitError(
                        "E-WS",
                        f"{self.name}: channel {ch.name!r} wrong TMA byte count: issued {issued_sum} B != {acq_cnt} * tx_bytes_per_cta ({exp_sum} B)",
                        None, "set tx_bytes_per_cta equal to per-acquire TMA copy bytes",
                    )

        # ---- Check 3 & Check 4: Static bracketing, resource roles, TMEM wait_ld/wait_st, fence_proxy
        self._verify_bracketing_and_waits(rmap, cmap, smap, allow_racy=allow_racy)

        # ---- Check 7: Exit protocol (tail drain, TMA store wait(0), epilogue sync, TMEM alloc/dealloc, 2CTA cluster sync)
        self._verify_exit_protocol(
            rmap,
            cmap,
            smap,
            is_tcgen05_tmem=is_tcgen05_tmem,
            tmem_chunks=tmem_chunks,
        )

        # ---- Check 8: CLC structural rules
        if self.use_clc:
            self._verify_clc_static(rmap, cmap, smap)

        # ---- Check 9: PDL structural rules
        if self.use_pdl:
            if tgt is not None and not tgt.has("pdl"):
                raise EmitError("E-WS", f"{self.name}: PDL unsupported on {self.target}", None, "disable PDL")

        # ---- Check 5 & Check 6: Bounded explicit-state BFS interleaving checker (TMEM/SMEM aliasing, deadlocks, CLC, PDL)
        bfs_stats = self._verify_bfs_interleavings(
            rmap, cmap, res_map, smap, allow_racy=allow_racy, stage_cap=stage_cap, max_states=max_states,
        )
        return {"ok": True, "bfs": bfs_stats, "expected_ptx": self.expected_ptx_counts(allow_racy=allow_racy)}

    def _verify_bracketing_and_waits(
        self,
        rmap: dict[str, Tcgen05Role],
        cmap: dict[str, Tcgen05Channel],
        smap: dict[str, RoleSchedule],
        *,
        allow_racy: bool,
    ) -> None:
        # Check every non-tma_store channel has producer acquire+commit and consumer wait+release
        # (one_way channels omit producer acquire and consumer release because an enclosing pipe guards reuse)
        for ch in self.channels:
            if ch.kind == "tma_store":
                continue
            prs = smap[ch.producer_role]
            psteps = prs.per_tile + prs.per_k + prs.per_tile_epilogue
            has_acq = any(st.op == "acquire" and st.target == ch.name for st in psteps)
            has_com = any(st.op == "commit" and st.target == ch.name for st in psteps)
            if not ch.one_way and not has_acq:
                raise EmitError("E-WS", f"{self.name}: channel {ch.name!r} producer {ch.producer_role!r} missing acquire", None, "acquire before producing")
            if not has_com:
                raise EmitError("E-WS", f"{self.name}: channel {ch.name!r} producer {ch.producer_role!r} dropped commit", None, "commit after producing")
            for cn in ch.consumer_roles:
                crs = smap[cn]
                csteps = crs.per_tile + crs.per_k + crs.per_tile_epilogue
                has_w = any(st.op == "wait" and st.target == ch.name for st in csteps)
                has_r = any(st.op == "release" and st.target == ch.name for st in csteps)
                if not has_w:
                    raise EmitError("E-WS", f"{self.name}: channel {ch.name!r} consumer {cn!r} dropped wait", None, "wait before consuming")
                if not ch.one_way and not has_r:
                    raise EmitError("E-WS", f"{self.name}: channel {ch.name!r} consumer {cn!r} dropped release", None, "release after consuming")

        # Per-role single-tile step order checks (bracketing, swapped steps, wait_tmem_ld/st, fence_proxy)
        for rn, rs in smap.items():
            # Unroll 1 tile with K=1 to inspect exact per-role local ordering.
            # Track reference counts so overlapping multi-stage brackets (e.g. SM103
            # 3-box AB circular buffer holding Box0+Box1 simultaneously) verify cleanly.
            body = rs.per_tile + rs.per_k + rs.per_tile_epilogue
            acquired: dict[tuple[str, int], int] = {}
            waited: dict[tuple[str, int], int] = {}
            tmem_ld_pending: set[str] = set()
            tmem_st_pending: set[str] = set()
            proxy_fenced = False

            def _held(counts: dict[tuple[str, int], int], tgt: str, chk: int) -> bool:
                return counts.get((tgt, chk), 0) > 0 or counts.get((tgt, -1), 0) > 0

            def _inc(counts: dict[tuple[str, int], int], tgt: str, chk: int) -> None:
                counts[(tgt, chk)] = counts.get((tgt, chk), 0) + 1

            def _dec(counts: dict[tuple[str, int], int], tgt: str, chk: int) -> None:
                if counts.get((tgt, chk), 0) > 0:
                    counts[(tgt, chk)] -= 1
                elif counts.get((tgt, -1), 0) > 0:
                    counts[(tgt, -1)] -= 1

            for st in body:
                if st.op == "acquire":
                    if st.target not in cmap:
                        raise EmitError("E-WS", f"{self.name}: role {rn!r} acquire unknown channel {st.target!r}", None, "declare channel")
                    if cmap[st.target].producer_role != rn:
                        raise EmitError("E-WS", f"{self.name}: role {rn!r} acquires channel {st.target!r} owned by {cmap[st.target].producer_role!r}", None, "match producer role")
                    _inc(acquired, st.target, st.chunk)
                elif st.op == "issue_tma":
                    if not _held(acquired, st.target, st.chunk):
                        raise EmitError("E-WS", f"{self.name}: role {rn!r} issue_tma({st.target}) outside acquire..commit bracket (swapped steps)", None, "place issue_tma between acquire and commit")
                elif st.op == "tmem_copy":
                    # S2T tcgen05.cp (scale factors SMEM -> TMEM) issued by MMA warp inside wait..release bracket
                    if st.target in cmap:
                        if not _held(waited, st.target, st.chunk):
                            raise EmitError(
                                "E-WS",
                                f"{self.name}: role {rn!r} tmem_copy({st.target}) outside wait..release bracket",
                                None, "wait on source channel before tmem_copy (tcgen05.cp)",
                            )
                    if st.dest and st.dest not in self.res_map():
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} tmem_copy dest {st.dest!r} is not a declared TmemResident",
                            None, "declare layout='scale' TmemResident for S2T destination",
                        )
                    if st.dest:
                        dst_res = self.res_map()[st.dest]
                        for other in self.tmem_residents:
                            if other.name != dst_res.name and other.layout == "acc":
                                ov = _ranges_overlap((dst_res.col_start, dst_res.col_end), (other.col_start, other.col_end))
                                if ov is not None:
                                    raise EmitError(
                                        "E-WS",
                                        f"{self.name}: scale TmemResident {dst_res.name!r} cols [{dst_res.col_start}..{dst_res.col_end}) "
                                        f"overlaps accumulator {other.name!r} cols [{other.col_start}..{other.col_end}) on [{ov[0]}..{ov[1]})",
                                        None, "place sfa_tmem/sfb_tmem strictly after acc_stages * mma_n",
                                    )
                elif st.op == "issue_mma":
                    for src in st.sources:
                        if src in cmap:
                            if not _held(waited, src, st.chunk):
                                raise EmitError(
                                    "E-WS",
                                    f"{self.name}: role {rn!r} issue_mma reads {src!r} outside wait..release bracket (dropped wait or early release)",
                                    None, "wait on source channel before issue_mma and release only after",
                                )
                    if st.dest in cmap:
                        if not _held(acquired, st.dest, st.chunk):
                            raise EmitError(
                                "E-WS",
                                f"{self.name}: role {rn!r} issue_mma writes {st.dest!r} outside acquire..commit bracket",
                                None, "acquire destination channel before issue_mma",
                            )
                elif st.op == "tmem_load":
                    if st.target in cmap:
                        ch_l = cmap[st.target]
                        in_wait = _held(waited, st.target, st.chunk)
                        in_acq_rmw = (
                            ch_l.kind == "threads_to_threads"
                            and ch_l.resource in self.res_map()
                            and _held(acquired, st.target, st.chunk)
                        )
                        if not (in_wait or in_acq_rmw):
                            raise EmitError(
                                "E-WS",
                                f"{self.name}: role {rn!r} tmem_load({st.target}) outside wait..release bracket",
                                None, "wait on TMEM channel before tmem_load",
                            )
                    tmem_ld_pending.add(st.target)
                elif st.op == "wait_tmem_ld":
                    tmem_ld_pending.clear()
                elif st.op == "tmem_store":
                    if st.target in cmap:
                        ch_s = cmap[st.target]
                        in_acq = _held(acquired, st.target, st.chunk)
                        in_one_way_prod = ch_s.one_way and ch_s.producer_role == rn
                        in_wait_inplace = (
                            ch_s.kind == "mma_to_threads"
                            and _held(waited, st.target, st.chunk)
                        )
                        if not (in_acq or in_one_way_prod or in_wait_inplace):
                            raise EmitError(
                                "E-WS",
                                f"{self.name}: role {rn!r} tmem_store({st.target}) outside acquire..commit (or in-place wait..release) bracket",
                                None, "acquire destination channel or wait on in-place mma_to_threads channel before tmem_store",
                            )
                    tmem_st_pending.add(st.target)
                elif st.op == "wait_tmem_st":
                    tmem_st_pending.clear()
                elif st.op == "commit":
                    ch = cmap.get(st.target)
                    if ch is None:
                        raise EmitError("E-WS", f"{self.name}: role {rn!r} commit unknown channel {st.target!r}", None, "declare channel")
                    if not ch.one_way and not _held(acquired, st.target, st.chunk):
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} commit({st.target}) without prior acquire (swapped steps)",
                            None, "acquire before commit",
                        )
                    if not allow_racy and (
                        ch.kind == "threads_to_mma"
                        or (ch.kind == "threads_to_threads" and ch.resource in self.res_map())
                    ) and tmem_st_pending:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} commits {ch.kind} channel {st.target!r} before wait_tmem_st (tcgen05.wait::st required)",
                            None, "emit wait_tmem_st (fence_view_async_tmem_store) before producer_commit",
                        )
                    _dec(acquired, st.target, st.chunk)
                elif st.op == "wait":
                    if st.target not in cmap:
                        raise EmitError("E-WS", f"{self.name}: role {rn!r} wait unknown channel {st.target!r}", None, "declare channel")
                    if rn not in cmap[st.target].consumer_roles:
                        raise EmitError("E-WS", f"{self.name}: role {rn!r} waits on channel {st.target!r} without being a declared consumer", None, "add role to consumer_roles")
                    _inc(waited, st.target, st.chunk)
                elif st.op == "release":
                    ch = cmap.get(st.target)
                    if ch is None:
                        raise EmitError("E-WS", f"{self.name}: role {rn!r} release unknown channel {st.target!r}", None, "declare channel")
                    if not _held(waited, st.target, st.chunk):
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} release({st.target}) without prior wait (swapped steps)",
                            None, "wait before release",
                        )
                    if not allow_racy and ch.kind == "mma_to_threads" and tmem_ld_pending:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} releases TMEM accumulator channel {st.target!r} before wait_tmem_ld (tcgen05.wait::ld required)",
                            None, "emit wait_tmem_ld (fence_view_async_tmem_load) before consumer_release",
                        )
                    if not allow_racy and ch.kind == "mma_to_threads" and st.target in tmem_st_pending:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} releases in-place TMEM channel {st.target!r} before wait_tmem_st (tcgen05.wait::st required)",
                            None, "emit wait_tmem_st (fence_view_async_tmem_store) before consumer_release",
                        )
                    if not allow_racy and ch.kind == "tma_to_threads" and not proxy_fenced:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} releases TMA channel {st.target!r} without prior fence_proxy "
                            f"(SM120 stage-release fence rule [ev:release-fence])",
                            None, "emit fence_proxy (fence.proxy.async.shared::cta + sync_warp) before consumer release",
                        )
                    if ch.kind == "tma_to_threads":
                        proxy_fenced = False
                    _dec(waited, st.target, st.chunk)
                elif st.op == "fence_proxy":
                    if not allow_racy and tmem_ld_pending:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} issues fence_proxy({st.target}) before wait_tmem_ld for {sorted(tmem_ld_pending)} (tcgen05.wait::ld required)",
                            None, "emit wait_tmem_ld (fence_view_async_tmem_load) before storing TMEM load results and fencing",
                        )
                    proxy_fenced = True
                elif st.op == "tma_store_commit":
                    if not allow_racy and not proxy_fenced:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: role {rn!r} issues tma_store_commit without prior fence_proxy (fence.proxy.async.shared::cta required)",
                            None, "emit fence_proxy before epilogue TMA store commit",
                        )
                    proxy_fenced = False
            if not allow_racy and tmem_ld_pending:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: role {rn!r} leaves pending tmem_load ({sorted(tmem_ld_pending)}) without wait_tmem_ld (tcgen05.wait::ld required)",
                    None, "emit wait_tmem_ld (fence_view_async_tmem_load) after tmem_load",
                )

    def _verify_exit_protocol(
        self,
        rmap: dict[str, Tcgen05Role],
        cmap: dict[str, Tcgen05Channel],
        smap: dict[str, RoleSchedule],
        *,
        is_tcgen05_tmem: bool = True,
        tmem_chunks: tuple[int, ...] = (),
    ) -> None:
        # TMEM alloc & dealloc ownership, placement (prologue/tail), balance, and handle parity
        alloc_sites: list[tuple[str, str, SchedStep]] = []
        dealloc_sites: list[tuple[str, str, SchedStep]] = []
        for rn, rs in smap.items():
            for sec_name, steps in (
                ("prologue", rs.prologue),
                ("per_tile", rs.per_tile),
                ("per_k", rs.per_k),
                ("per_tile_epilogue", rs.per_tile_epilogue),
                ("tail", rs.tail),
            ):
                for st in steps:
                    if st.op == "tmem_alloc":
                        alloc_sites.append((rn, sec_name, st))
                    elif st.op == "tmem_dealloc":
                        dealloc_sites.append((rn, sec_name, st))
        alloc_roles = [rn for rn, _, _ in alloc_sites]
        dealloc_roles = [rn for rn, _, _ in dealloc_sites]
        if is_tcgen05_tmem:
            if self.allocator_role not in smap:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: unknown allocator_role {self.allocator_role!r}",
                    None,
                    "set allocator_role to a declared role name",
                )
            if len(alloc_sites) != 1:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: expected 1 tmem_alloc, found {len(alloc_sites)} ({alloc_roles})",
                    None,
                    "allocate TMEM once in allocator_role.prologue",
                )
            if len(dealloc_sites) != 1:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: expected 1 tmem_dealloc, found {len(dealloc_sites)} ({dealloc_roles})",
                    None,
                    "deallocate TMEM once in allocator_role.tail",
                )
            if any(r != self.allocator_role for r in alloc_roles) or any(r != self.allocator_role for r in dealloc_roles):
                raise EmitError(
                    "E-WS",
                    f"{self.name}: TMEM alloc/dealloc warp mismatch: allocator_role={self.allocator_role!r}, "
                    f"alloc_roles={alloc_roles!r}, dealloc_roles={dealloc_roles!r}",
                    None,
                    "allocate and free TMEM from the same allocator_role",
                )
            bad_alloc_secs = [(rn, sec) for rn, sec, _ in alloc_sites if sec != "prologue"]
            if bad_alloc_secs:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: tmem_alloc must appear strictly in {self.allocator_role!r}.prologue, "
                    f"found in {bad_alloc_secs}",
                    None,
                    "place tmem_alloc in allocator_role.prologue",
                )
            bad_dealloc_secs = [(rn, sec) for rn, sec, _ in dealloc_sites if sec != "tail"]
            if bad_dealloc_secs:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: tmem_dealloc must appear strictly in {self.allocator_role!r}.tail, "
                    f"found in {bad_dealloc_secs}",
                    None,
                    "place tmem_dealloc in allocator_role.tail",
                )
            alloc_target = alloc_sites[0][2].target
            dealloc_target = dealloc_sites[0][2].target
            if alloc_target and dealloc_target and alloc_target != dealloc_target:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: tmem_alloc target {alloc_target!r} != tmem_dealloc target {dealloc_target!r}",
                    None,
                    "deallocate the same TMEM handle allocated in prologue",
                )
        elif alloc_roles or dealloc_roles:
            raise EmitError(
                "E-WS",
                f"{self.name}: non-TMEM schedule cannot issue tmem_alloc/tmem_dealloc ({alloc_roles}/{dealloc_roles})",
                None, "remove TMEM steps or allocate TMEM on an SM100/SM103 target",
            )

        # Producer tail drain for pipelined channels (one-way channels have no empty barrier to drain)
        for ch in self.channels:
            if ch.one_way:
                continue
            if ch.kind in ("tma_to_mma", "tma_to_threads", "mma_to_threads", "threads_to_mma"):
                prs = smap[ch.producer_role]
                if not any(st.op == "tail_drain" and st.target == ch.name for st in prs.tail):
                    raise EmitError(
                        "E-WS",
                        f"{self.name}: producer {ch.producer_role!r} of channel {ch.name!r} missing tail_drain in exit protocol",
                        None, "call producer_tail in role tail",
                    )

        # Epilogue TMA store drain + sync before TMEM dealloc
        for rn, rs in smap.items():
            if any(st.op == "tma_store_commit" for st in rs.all_steps()):
                has_wait0 = any(st.op == "tma_store_wait" and st.wait_group == 0 for st in rs.tail)
                if not has_wait0:
                    raise EmitError(
                        "E-WS",
                        f"{self.name}: role {rn!r} missing tma_store_wait(0) drain in exit protocol",
                        None, "drain cp_async_bulk_wait_group(0) before exit",
                    )
            # Every role must have an exit sync (named_barrier or cluster_sync) in tail before/around TMEM dealloc
            if is_tcgen05_tmem and not any(st.op in ("named_barrier", "cluster_sync") for st in rs.tail):
                raise EmitError(
                    "E-WS",
                    f"{self.name}: role {rn!r} missing exit synchronization in tail before tmem_dealloc",
                    None, "sync CTA/cluster threads in tail before freeing TMEM",
                )

        if not is_tcgen05_tmem:
            return

        # Allocator role must sync BEFORE tmem_dealloc, and in 2CTA must cluster_sync in prologue and after tmem_dealloc
        alloc_tail = smap[self.allocator_role].tail
        dealloc_idxs = [i for i, st in enumerate(alloc_tail) if st.op == "tmem_dealloc"]
        if not dealloc_idxs:
            raise EmitError(
                "E-WS",
                f"{self.name}: allocator role {self.allocator_role!r} missing tmem_dealloc in tail",
                None,
                "place tmem_dealloc in allocator_role.tail",
            )
        first_dealloc_idx = dealloc_idxs[0]
        last_dealloc_idx = dealloc_idxs[-1]
        if not any(st.op in ("named_barrier", "cluster_sync") for st in alloc_tail[:first_dealloc_idx]):
            raise EmitError(
                "E-WS",
                f"{self.name}: allocator role {self.allocator_role!r} calls tmem_dealloc before exit thread sync",
                None, "sync all threads before tmem_dealloc",
            )
        if self.cta_group == 2:
            if not any(st.op == "cluster_sync" for st in smap[self.allocator_role].prologue):
                raise EmitError("E-WS", f"{self.name}: 2CTA kernel missing prologue cluster_sync", None, "sync cluster after mbarrier init")
            if not any(st.op == "cluster_sync" for st in alloc_tail[last_dealloc_idx + 1:]):
                raise EmitError("E-WS", f"{self.name}: 2CTA kernel missing post-dealloc cluster_sync in tail", None, "sync cluster after tmem_dealloc")

    def _verify_clc_static(
        self,
        rmap: dict[str, Tcgen05Role],
        cmap: dict[str, Tcgen05Channel],
        smap: dict[str, RoleSchedule],
    ) -> None:
        requesters = [rn for rn, rs in smap.items() if any(st.op == "clc_try_cancel" for st in rs.all_steps())]
        if len(requesters) != 1:
            raise EmitError(
                "E-WS",
                f"{self.name}: CLC requires exactly 1 requesting role, found {len(requesters)} ({requesters})",
                None, "assign clc_try_cancel to a single leader scheduler role",
            )
        req_role = rmap[requesters[0]]
        req_steps = [st for st in smap[req_role.name].all_steps() if st.op == "clc_try_cancel"]
        leader_gated = (req_role.cta_scope == "leader") or (
            bool(req_steps) and all(st.scope == "leader" for st in req_steps)
        )
        if not leader_gated or req_role.warps != 1:
            raise EmitError(
                "E-WS",
                f"{self.name}: CLC requester role {req_role.name!r} must have cta_scope='leader' and warps=1",
                None, "restrict CLC cancel requests to one elected thread in leader CTA",
            )
        # Check no role issues clc_try_cancel inside tail after loop exit
        if any(st.op == "clc_try_cancel" for st in smap[req_role.name].tail):
            raise EmitError(
                "E-WS",
                f"{self.name}: CLC requester {req_role.name!r} issues clc_try_cancel after loop exit / failed cancel",
                None, "stop issuing CLC cancel requests once cancel fails",
            )
        for rn, rs in smap.items():
            if rn == req_role.name or rmap[rn].kind == "padding":
                continue
            if not any(st.op == "clc_wait_decode" for st in rs.per_tile):
                raise EmitError(
                    "E-WS",
                    f"{self.name}: CLC consumer role {rn!r} missing clc_wait_decode before tile work",
                    None, "decode CLC tile response before using tile coordinates",
                )

    def _resident_range_for_step(
        self,
        st: SchedStep,
        stage_idx: int,
        cmap: dict[str, Tcgen05Channel],
        res_map: dict[str, TmemResident],
    ) -> tuple[str, tuple[int, int]] | None:
        if st.col_start is not None and st.cols is not None:
            return (st.target or "tmem", (st.col_start, st.col_start + st.cols))
        ch = cmap.get(st.target)
        res_name = ch.resource if (ch is not None and ch.resource) else st.target
        tr = res_map.get(res_name)
        if tr is None:
            return None
        sc = ch.split_chunks if ch is not None else 1
        return (tr.name, tr.stage_range(stage_idx, chunk=st.chunk, split_chunks=sc))

    def _verify_bfs_interleavings(
        self,
        rmap: dict[str, Tcgen05Role],
        cmap: dict[str, Tcgen05Channel],
        res_map: dict[str, TmemResident],
        smap: dict[str, RoleSchedule],
        *,
        allow_racy: bool,
        stage_cap: int | None = 3,
        max_states: int = 15000,
    ) -> dict[str, Any]:
        """Bounded explicit-state BFS interleaving verifier (D2 check 6 + P2).

        Wrap-coverage proof:
          Each channel's ring buffer wraps modulo ``stages`` with a 1-bit parity phase that flips
          every ``stages`` advances. Testing ``K in {1, 2, stages + 1}`` guarantees:
            - ``K = 1``: single-iteration prologue-to-epilogue boundary (no steady-state overlap).
            - ``K = 2``: back-to-back producer/consumer package & ping-pong transition.
            - ``K = stages + 1``: full ring saturation, phase-0 -> phase-1 wraparound, and
              empty-barrier backpressure stalling the producer until consumer release.
          Similarly, ``tiles in {0, 1, 2}`` (and ``3`` for CLC) covers immediate-cancel 0-tile exit
          (``while_true_loop``), 1-tile flush, and multi-tile accumulator wraparound.
        """
        role_names = tuple(r.name for r in self.roles)
        chan_names = tuple(c.name for c in self.channels if c.kind != "tma_store")
        prov = self.prov_map()

        max_pipe_stages = max((c.stages for c in self.channels if c.kind != "tma_store"), default=1)
        eff_max = min(max_pipe_stages, stage_cap) if stage_cap is not None else max_pipe_stages
        k_cases = sorted({1, 2, eff_max + 1})
        t_cases = (0, 1, 2, 3) if self.use_clc else (0, 1, 2)

        total_states = 0
        any_truncated = False
        for n_tiles in t_cases:
            for n_k in (k_cases if n_tiles > 0 else [1]):
                states_explored, trunc = self._bfs_one(
                    role_names, chan_names, rmap, cmap, res_map, smap, prov,
                    n_tiles=n_tiles, n_k=n_k, allow_racy=allow_racy,
                    stage_cap=stage_cap, max_states=max_states,
                )
                total_states += states_explored
                any_truncated = any_truncated or trunc
        return {
            "total_states": total_states,
            "t_cases": list(t_cases),
            "k_cases": k_cases,
            "stage_cap": stage_cap,
            "max_states": max_states,
            "truncated": any_truncated,
        }

    def _bfs_one(
        self,
        role_names: tuple[str, ...],
        chan_names: tuple[str, ...],
        rmap: dict[str, Tcgen05Role],
        cmap: dict[str, Tcgen05Channel],
        res_map: dict[str, TmemResident],
        smap: dict[str, RoleSchedule],
        prov: dict[str, str],
        *,
        n_tiles: int,
        n_k: int,
        allow_racy: bool,
        stage_cap: int | None = 3,
        max_states: int = 15000,
    ) -> tuple[int, bool]:
        # Unroll each role's schedule for (n_tiles, n_k)
        unrolled: list[tuple[SchedStep, ...]] = []
        for rn in role_names:
            rs = smap[rn]
            seq: list[SchedStep] = list(rs.prologue)
            if self.use_clc and n_tiles == 0:
                # Immediate CLC cancel path (while_true_loop 0 tiles): scheduler tries once, gets cancel=False
                for st in rs.per_tile:
                    if st.op in ("acquire", "clc_try_cancel", "commit", "wait", "clc_wait_decode", "release", "pdl_wait", "pdl_launch"):
                        if st.target in cmap and cmap[st.target].kind not in ("clc_fetch", "tile_ring"):
                            continue
                        seq.append(st)
            else:
                for _t in range(n_tiles):
                    seq.extend(rs.per_tile)
                    for _k in range(n_k):
                        seq.extend(rs.per_k)
                    seq.extend(rs.per_tile_epilogue)
                if self.use_clc:
                    # Final cancel-failed iteration of while_true_loop
                    for st in rs.per_tile:
                        if st.op in ("acquire", "clc_try_cancel", "commit", "wait", "clc_wait_decode", "release"):
                            if st.target in cmap and cmap[st.target].kind not in ("clc_fetch", "tile_ring"):
                                continue
                            seq.append(st)
            seq.extend(rs.tail)
            unrolled.append(tuple(seq))

        eff_stages = {
            cn: (min(cmap[cn].stages, stage_cap) if stage_cap is not None else cmap[cn].stages)
            for cn in chan_names
        }
        # Producer-side slot keys: (cn, chunk) -> tracks empty credits & producer stage index.
        # Consumer-side slot keys: (cn, chunk, consumer_role) -> tracks per-consumer full credits & consumer stage index,
        # plus per-stage release counter so multi-consumer broadcast channels (like CLC) return an empty credit only
        # after EVERY declared consumer has released that stage.
        prod_slots: list[tuple[str, int]] = []
        cons_slots: list[tuple[str, int, str]] = []
        for cn in chan_names:
            sc = cmap[cn].split_chunks
            chunks = list(range(sc)) if sc > 1 else [-1]
            for c_i in chunks:
                prod_slots.append((cn, c_i))
                for crn in cmap[cn].consumer_roles:
                    cons_slots.append((cn, c_i, crn))
        p_idx_map = {k: i for i, k in enumerate(prod_slots)}
        c_idx_map = {k: i for i, k in enumerate(cons_slots)}
        n_consumers = {k: len(cmap[k[0]].consumer_roles) for k in prod_slots}

        # Precompute barrier participant sets (roles whose unrolled sequence contains a matching sync op)
        def _bar_participants(op_kind: str, bar_target: str) -> frozenset[int]:
            return frozenset(
                ri for ri, seq in enumerate(unrolled)
                if any(st.op == op_kind and st.target == bar_target for st in seq)
            )

        bar_parts: dict[tuple[str, str], frozenset[int]] = {}
        for seq in unrolled:
            for st in seq:
                if st.op in ("named_barrier", "cluster_sync"):
                    key = (st.op, st.target)
                    if key not in bar_parts:
                        bar_parts[key] = _bar_participants(st.op, st.target)

        n_roles = len(role_names)
        role_idx_map = {rn: i for i, rn in enumerate(role_names)}

        # Precompute per-step TMEM column span (lo, hi) or None for Partial-Order Reduction
        # (Peled 1993 ample sets; Clarke, Grumberg & Peled, Model Checking, Ch. 10).
        def _step_tmem_span(st: SchedStep) -> tuple[int, int] | None:
            if st.col_start is not None and st.cols is not None:
                return (st.col_start, st.col_start + st.cols)
            if st.op in ("acquire", "commit", "wait", "release"):
                ch = cmap.get(st.target)
                res_name = ch.resource if (ch is not None and ch.resource) else st.target
                tr = res_map.get(res_name)
                return (tr.col_start, tr.col_end) if tr is not None else None
            if st.op == "issue_mma":
                tr = res_map.get(st.dest)
                if tr is None and st.dest in cmap:
                    tr = res_map.get(cmap[st.dest].resource)
                return (tr.col_start, tr.col_end) if tr is not None else None
            if st.op in ("tmem_load", "tmem_store"):
                tr = res_map.get(st.target)
                if tr is None and st.target in cmap:
                    tr = res_map.get(cmap[st.target].resource)
                return (tr.col_start, tr.col_end) if tr is not None else None
            return None

        step_tmem: list[tuple[tuple[int, int] | None, ...]] = [
            tuple(_step_tmem_span(st) for st in seq) for seq in unrolled
        ]

        # 1-hop Peled C1 check: can role rj reach a step overlapping TMEM span (lo, hi)
        # without role ri executing first?
        def _role_can_reach_tmem_overlap(
            rj: int,
            ri: int,
            lo: int,
            hi: int,
            pcs_cur: tuple[int, ...],
            empty_cur: tuple[int, ...],
            full_cur: tuple[int, ...],
        ) -> bool:
            seq_j = unrolled[rj]
            spans_j = step_tmem[rj]
            rn_j = role_names[rj]
            for k in range(pcs_cur[rj], len(seq_j)):
                st_k = seq_j[k]
                op_k = st_k.op
                if op_k == "wait":
                    ch_k = cmap[st_k.target]
                    if role_idx_map.get(ch_k.producer_role) == ri:
                        ck_k = (st_k.target, st_k.chunk if ch_k.split_chunks > 1 else -1, rn_j)
                        if full_cur[c_idx_map[ck_k]] <= 0:
                            return False
                elif op_k == "acquire":
                    ch_k = cmap[st_k.target]
                    if len(ch_k.consumer_roles) == 1 and role_idx_map.get(ch_k.consumer_roles[0]) == ri:
                        pk_k = (st_k.target, st_k.chunk if ch_k.split_chunks > 1 else -1)
                        if empty_cur[p_idx_map[pk_k]] <= 0:
                            return False
                elif op_k in ("named_barrier", "cluster_sync"):
                    parts_k = bar_parts.get((op_k, st_k.target), frozenset())
                    if ri in parts_k:
                        return False
                sp = spans_j[k]
                if sp is not None and sp[0] < hi and lo < sp[1]:
                    return True
            return False

        def _is_singleton_ample(
            ri: int,
            st: SchedStep,
            span: tuple[int, int] | None,
            pcs_cur: tuple[int, ...],
            empty_cur: tuple[int, ...],
            full_cur: tuple[int, ...],
            pdl_cur: tuple[bool, ...],
        ) -> bool:
            """Return True when {ri} satisfies Peled ample-set conditions C0-C3.

            The unrolled schedule is finite and acyclic (sum(pcs) strictly increases), so C3 holds
            automatically. Non-TMEM channel ops touch only ri's private credit (acquire/wait) or
            monotonically increase other roles' credits (commit/release), so they commute with all
            other roles' enabled transitions. First pdl_wait under use_pdl is excluded so it cannot
            mask a premature pdl_launch on another role. TMEM-touching steps qualify only when no
            other role can reach an overlapping TMEM span without ri advancing first (C1).
            """
            op = st.op
            if self.use_pdl and op == "pdl_wait" and not any(pdl_cur):
                return False
            if span is None:
                return True
            lo, hi = span
            for rj in range(n_roles):
                if rj == ri or pcs_cur[rj] >= len(unrolled[rj]):
                    continue
                if _role_can_reach_tmem_overlap(rj, ri, lo, hi, pcs_cur, empty_cur, full_cur):
                    return False
            return True

        init_pcs = (0,) * n_roles
        init_empty = tuple(eff_stages[cn] for cn, _ in prod_slots)
        init_rel_acc = (0,) * len(prod_slots)
        init_full = (0,) * len(cons_slots)
        init_p_cnt = (0,) * len(prod_slots)
        init_c_cnt = (0,) * len(cons_slots)
        init_tmem: frozenset[tuple[int, bool, str, int, int]] = frozenset()
        init_pdl = (False,) * n_roles

        start = (init_pcs, init_empty, init_rel_acc, init_full, init_p_cnt, init_c_cnt, init_tmem, init_pdl)
        visited = {start}
        q = deque([start])

        while q:
            state = q.popleft()
            pcs, empty, rel_acc, full, p_cnt, c_cnt, active_tmem, pdl_w = state

            if all(pcs[i] == len(unrolled[i]) for i in range(n_roles)):
                continue

            # Synchronized multi-role barrier: once all participants have arrived, the barrier
            # touches no channel, TMEM, or PDL state and is globally independent -> ample set.
            barrier_fired = False
            for (bop, btgt), parts in bar_parts.items():
                if len(parts) >= 2 and all(
                    pcs[ri] < len(unrolled[ri]) and unrolled[ri][pcs[ri]].op == bop and unrolled[ri][pcs[ri]].target == btgt
                    for ri in parts
                ):
                    new_pcs = list(pcs)
                    for ri in parts:
                        new_pcs[ri] += 1
                    nxt = (tuple(new_pcs), empty, rel_acc, full, p_cnt, c_cnt, active_tmem, pdl_w)
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
                        if len(visited) >= max_states:
                            return len(visited), True
                    barrier_fired = True
                    break
            if barrier_fired:
                continue

            progressed = False
            # Evaluate enabled per-role transitions; if any satisfies Peled C0-C3 as a singleton
            # ample set, expand only that transition instead of the full interleaving product.
            pending_next: list[tuple[Any, bool]] = []
            ample_nxt = None
            for ri in range(n_roles):
                pc = pcs[ri]
                if pc >= len(unrolled[ri]):
                    continue
                rn = role_names[ri]
                st = unrolled[ri][pc]
                op = st.op

                if op in ("named_barrier", "cluster_sync") and len(bar_parts.get((op, st.target), ())) >= 2:
                    continue

                new_empty = list(empty)
                new_rel = list(rel_acc)
                new_full = list(full)
                new_p = list(p_cnt)
                new_c = list(c_cnt)
                new_tmem = set(active_tmem)
                new_pdl = list(pdl_w)
                enabled = True

                if op == "acquire":
                    pk = (st.target, st.chunk if cmap[st.target].split_chunks > 1 else -1)
                    pi = p_idx_map[pk]
                    if new_empty[pi] <= 0:
                        enabled = False
                    else:
                        new_empty[pi] -= 1
                        stage_i = new_p[pi] % cmap[st.target].stages
                        rr = self._resident_range_for_step(st, stage_i, cmap, res_map)
                        if rr is not None:
                            rname, (lo, hi) = rr
                            self._check_tmem_conflict(new_tmem, ri, True, rname, lo, hi, role_names)
                            new_tmem.add((ri, True, rname, lo, hi))
                elif op == "commit":
                    ch = cmap[st.target]
                    pk = (st.target, st.chunk if ch.split_chunks > 1 else -1)
                    pi = p_idx_map[pk]
                    stage_i = new_p[pi] % ch.stages
                    rr = self._resident_range_for_step(st, stage_i, cmap, res_map)
                    if rr is not None:
                        rname, (lo, hi) = rr
                        new_tmem.discard((ri, True, rname, lo, hi))
                    new_p[pi] = (new_p[pi] + 1) % max(1, ch.stages)
                    for crn in ch.consumer_roles:
                        ci = c_idx_map[(pk[0], pk[1], crn)]
                        new_full[ci] += 1
                elif op == "wait":
                    ch = cmap[st.target]
                    ck = (st.target, st.chunk if ch.split_chunks > 1 else -1, rn)
                    ci = c_idx_map[ck]
                    if new_full[ci] <= 0:
                        enabled = False
                    else:
                        new_full[ci] -= 1
                        stage_i = new_c[ci] % ch.stages
                        rr = self._resident_range_for_step(st, stage_i, cmap, res_map)
                        if rr is not None:
                            rname, (lo, hi) = rr
                            self._check_tmem_conflict(new_tmem, ri, False, rname, lo, hi, role_names)
                            new_tmem.add((ri, False, rname, lo, hi))
                        if ch.one_way:
                            new_c[ci] = (new_c[ci] + 1) % max(1, ch.stages)
                elif op == "release":
                    ch = cmap[st.target]
                    pk = (st.target, st.chunk if ch.split_chunks > 1 else -1)
                    pi = p_idx_map[pk]
                    ck = (pk[0], pk[1], rn)
                    ci = c_idx_map[ck]
                    stage_i = new_c[ci] % ch.stages
                    rr = self._resident_range_for_step(st, stage_i, cmap, res_map)
                    if rr is not None:
                        rname, (lo, hi) = rr
                        new_tmem.discard((ri, False, rname, lo, hi))
                    new_c[ci] = (new_c[ci] + 1) % max(1, ch.stages)
                    new_rel[pi] += 1
                    if new_rel[pi] >= n_consumers[pk]:
                        new_rel[pi] -= n_consumers[pk]
                        new_empty[pi] += 1
                elif op == "tail_drain":
                    cn = st.target
                    sc = cmap[cn].split_chunks
                    keys_here = [(cn, c_i) for c_i in range(sc)] if sc > 1 else [(cn, -1)]
                    if any(new_empty[p_idx_map[k]] < eff_stages[cn] for k in keys_here):
                        enabled = False
                elif op == "issue_tma":
                    if self.use_pdl and st.operand and prov.get(st.operand) == "upstream" and not new_pdl[ri]:
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: PDL violation: role {rn!r} reads upstream operand {st.operand!r} before pdl_wait (tiles={n_tiles})",
                            None, "emit pdl_wait before loading any upstream operand",
                        )
                elif op == "pdl_wait":
                    new_pdl[ri] = True
                elif op == "pdl_launch":
                    if self.use_pdl and not any(new_pdl):
                        raise EmitError(
                            "E-WS",
                            f"{self.name}: PDL violation: role {rn!r} issues pdl_launch before pdl_wait (tiles={n_tiles})",
                            None, "ensure pdl_wait executes before pdl_launch on every path including tiles=0",
                        )
                elif op in ("tmem_load", "tmem_store", "issue_mma"):
                    if st.col_start is not None and st.cols is not None:
                        is_w = (op in ("tmem_store", "issue_mma"))
                        self._check_tmem_conflict(
                            new_tmem, ri, is_w, st.target or st.dest or "tmem",
                            st.col_start, st.col_start + st.cols, role_names,
                        )
                    elif op == "issue_mma" and st.dest in res_map:
                        tr = res_map[st.dest]
                        lo, hi = tr.stage_range(0, chunk=st.chunk)
                        self._check_tmem_conflict(new_tmem, ri, True, tr.name, lo, hi, role_names)
                    elif op == "tmem_load" and st.target in res_map:
                        tr = res_map[st.target]
                        lo, hi = tr.stage_range(0, chunk=st.chunk)
                        self._check_tmem_conflict(new_tmem, ri, False, tr.name, lo, hi, role_names)
                    elif op == "tmem_store" and st.target in res_map:
                        tr = res_map[st.target]
                        lo, hi = tr.stage_range(0, chunk=st.chunk)
                        self._check_tmem_conflict(new_tmem, ri, True, tr.name, lo, hi, role_names)
                    elif op == "tmem_store" and st.target in cmap and cmap[st.target].one_way:
                        ch_s = cmap[st.target]
                        pk_s = (st.target, st.chunk if ch_s.split_chunks > 1 else -1)
                        stage_i = new_p[p_idx_map[pk_s]] % ch_s.stages
                        rr_s = self._resident_range_for_step(st, stage_i, cmap, res_map)
                        if rr_s is not None:
                            rname_s, (lo_s, hi_s) = rr_s
                            self._check_tmem_conflict(new_tmem, ri, True, rname_s, lo_s, hi_s, role_names)
                            new_tmem.add((ri, True, rname_s, lo_s, hi_s))
                    if op == "issue_mma":
                        for src in st.sources:
                            if src in cmap and cmap[src].one_way:
                                ch_src = cmap[src]
                                rr_src = self._resident_range_for_step(
                                    SchedStep("wait", src, chunk=st.chunk), 0, cmap, res_map,
                                )
                                if rr_src is not None:
                                    rname_src, (lo_src, hi_src) = rr_src
                                    new_tmem.discard((ri, False, rname_src, lo_src, hi_src))

                if not enabled:
                    continue
                progressed = True
                new_pcs = list(pcs)
                new_pcs[ri] += 1
                nxt = (
                    tuple(new_pcs), tuple(new_empty), tuple(new_rel), tuple(new_full),
                    tuple(new_p), tuple(new_c), frozenset(new_tmem), tuple(new_pdl),
                )
                if ample_nxt is None and _is_singleton_ample(ri, st, step_tmem[ri][pc], pcs, empty, full, pdl_w):
                    ample_nxt = nxt
                    break
                pending_next.append((nxt, False))

            if ample_nxt is not None:
                if ample_nxt not in visited:
                    visited.add(ample_nxt)
                    q.append(ample_nxt)
                    if len(visited) >= max_states:
                        return len(visited), True
            else:
                for nxt, _ in pending_next:
                    if nxt not in visited:
                        visited.add(nxt)
                        q.append(nxt)
                        if len(visited) >= max_states:
                            return len(visited), True

            if not progressed:
                stalled = []
                for ri in range(n_roles):
                    if pcs[ri] < len(unrolled[ri]):
                        st = unrolled[ri][pcs[ri]]
                        stalled.append(f"{role_names[ri]}@{st.op}({st.target})")
                raise EmitError(
                    "E-WS",
                    f"{self.name}: deadlock detected (tiles={n_tiles}, K={n_k}): stalled roles [{', '.join(stalled)}]",
                    None, "break the circular wait or balance channel acquire/commit/wait/release counts",
                )
        return len(visited), False

    def _check_tmem_conflict(
        self,
        active_tmem: set[tuple[int, bool, str, int, int]],
        ri: int,
        is_write: bool,
        rname: str,
        lo: int,
        hi: int,
        role_names: tuple[str, ...],
    ) -> None:
        for o_ri, o_write, o_name, o_lo, o_hi in active_tmem:
            if o_ri == ri:
                continue
            if not (is_write or o_write):
                continue
            ov = _ranges_overlap((lo, hi), (o_lo, o_hi))
            if ov is not None:
                raise EmitError(
                    "E-WS",
                    f"{self.name}: TMEM aliasing race on cols [{ov[0]}..{ov[1]}): "
                    f"role {role_names[ri]!r} ({'write' if is_write else 'read'} {rname}) overlaps "
                    f"role {role_names[o_ri]!r} ({'write' if o_write else 'read'} {o_name}); "
                    f"insert an explicit mbarrier edge between {role_names[o_ri]} and {role_names[ri]}",
                    None, "separate lifetimes with a channel/mbarrier or allocate disjoint TMEM columns",
                )


def verify_tcgen05_spec(
    spec: Tcgen05Spec,
    *,
    allow_racy: bool = False,
    stage_cap: int | None = 3,
    max_states: int = 15000,
) -> dict[str, Any]:
    """Run all 9 static checks plus Peled POR explicit-state BFS interleaving verification."""
    return _Tcgen05Verifier(spec).verify(
        allow_racy=allow_racy,
        stage_cap=stage_cap,
        max_states=max_states,
    )
