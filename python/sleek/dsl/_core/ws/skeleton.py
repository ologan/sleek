# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compile-ready Blackwell CuTe DSL skeleton emitter from verified ``Tcgen05Spec`` schedules.

Pure standard-library Python at emission time (zero ``cutlass``, ``torch``, or ``numpy`` imports).
The emitted Python source is self-contained, compiles cleanly with ``cute.compile`` on
``sm_100f`` / ``sm_103f`` / ``sm_120a`` with ``0 B`` local stack, and passes ``sleek-ptx``
``fence_lint`` out of the box.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from ..plan.schema import cta_reg_pool_ceiling

if TYPE_CHECKING:
    from .spec import RoleSchedule, SchedStep, Tcgen05Channel, Tcgen05Role, Tcgen05Spec


def _ident(name: str) -> str:
    s = re.sub(r"[^0-9A-Za-z_]", "_", name)
    if not s or s[0].isdigit():
        s = f"k_{s}"
    return s


def _const_ident(name: str) -> str:
    return _ident(name).upper()


def _format_step_comment(step: SchedStep) -> str:
    if step.target:
        chunk = f"[{step.chunk}]" if step.chunk >= 0 else ""
        return f"{step.op}({step.target}{chunk})"
    if step.dest:
        return f"{step.op}({','.join(step.sources)} -> {step.dest})"
    return step.op


def _pick_allocator_warp(spec: Tcgen05Spec) -> int:
    for r in spec.roles:
        if r.kind == "mma":
            return r.warp_offset
    for r in spec.roles:
        if r.cta_scope == "leader":
            return r.warp_offset
    return 0


def _pick_tmem_barrier(spec: Tcgen05Spec) -> tuple[int, int]:
    for nb in spec.named_barriers:
        if "tmem" in nb.purpose.lower():
            return nb.barrier_id, nb.threads
    used = {nb.barrier_id for nb in spec.named_barriers}
    bid = 9
    while bid in used and bid < 15:
        bid += 1
    return bid, spec.total_threads


def _group_warpgroup_regs(spec: Tcgen05Spec) -> dict[int, int]:
    """Return ``{wg_index: uniform_regs}`` for 4-warp warpgroups when ``setmaxnreg`` is legal."""
    if spec.total_warps % 4 != 0:
        return {}
    if not any(r.regs > 0 for r in spec.roles):
        return {}
    warp_regs: dict[int, int] = {}
    for r in spec.roles:
        for w_i in range(r.warp_offset, r.warp_offset + r.warps):
            warp_regs[w_i] = r.regs
    wg_map: dict[int, int] = {}
    for wg in range(spec.total_warps // 4):
        vals = {warp_regs.get(wg * 4 + j, 0) for j in range(4)}
        if len(vals) != 1:
            return {}
        val = next(iter(vals))
        if val <= 0:
            return {}
        wg_map[wg] = val
    return wg_map


def _emit_role_section(
    lines: list[str],
    indent: str,
    role: Tcgen05Role,
    label: str,
    steps: tuple[SchedStep, ...],
    ch_map: dict[str, Tcgen05Channel],
    has_tmem: bool,
) -> None:
    if not steps:
        return
    lines.append(f"{indent}# --- {role.name}: {label} ---")
    for st in steps:
        cmt = _format_step_comment(st)
        lines.append(f"{indent}# {cmt}")
        if st.op == "fence_proxy":
            lines.append(f"{indent}cute.arch.fence_proxy('async.shared', space='cta')")
        elif st.op == "wait_tmem_ld" and has_tmem:
            lines.append(f"{indent}cute.arch.fence_view_async_tmem_load()")
        elif st.op == "wait_tmem_st" and has_tmem:
            lines.append(f"{indent}cute.arch.fence_view_async_tmem_store()")
        elif st.op == "tma_store_commit":
            lines.append(f"{indent}# USER BODY ({role.name}): issue TMA S2G copy + cpasync.cp_async_bulk_commit_group()")
        elif st.op in ("issue_tma", "issue_mma", "tmem_load", "tmem_store", "tmem_copy"):
            lines.append(f"{indent}# USER BODY ({role.name}): implement {cmt}")
        elif st.op in ("acquire", "commit", "wait", "release") and st.target in ch_map:
            ch = ch_map[st.target]
            cname = _ident(ch.name)
            if st.op == "acquire":
                if not ch.one_way:
                    lines.append(f"{indent}#   mbarrier_wait(storage.ch_{cname}_mbar.data_ptr() + I32({ch.stages}) + st_{cname}, ph_{cname}_empty)")
            elif st.op == "commit":
                lines.append(f"{indent}#   mbarrier_arrive(storage.ch_{cname}_mbar.data_ptr() + st_{cname})")
            elif st.op == "wait":
                lines.append(f"{indent}#   mbarrier_wait(storage.ch_{cname}_mbar.data_ptr() + st_{cname}, ph_{cname}_full)")
            elif st.op == "release":
                if not ch.one_way:
                    lines.append(f"{indent}#   mbarrier_arrive(storage.ch_{cname}_mbar.data_ptr() + I32({ch.stages}) + st_{cname})")


def emit_tcgen05_skeleton(
    spec: Tcgen05Spec,
    *,
    include_host: bool = True,
    verify: bool = True,
) -> str:
    """Emit a self-contained, verified Blackwell CuTe DSL kernel skeleton from ``spec``.

    Runs ``spec.verify()`` first (unless ``verify=False``), refusing to emit code for
    schedules with register-pool, SMEM, TMEM, arrival-count, race, or deadlock bugs.
    """
    if verify:
        spec.verify()

    fn_base = _ident(spec.name)
    rmap = spec.role_map()
    ch_map = spec.chan_map()
    sched_map: dict[str, RoleSchedule] = {rs.role: rs for rs in spec.schedules}

    is_2cta = spec.cta_group == 2
    has_tmem = spec.tmem_cols > 0
    alloc_warp = _pick_allocator_warp(spec) if has_tmem else 0
    tmem_bar_id, tmem_bar_thr = _pick_tmem_barrier(spec) if has_tmem else (9, spec.total_threads)
    _, launch_regs, reg_pool = cta_reg_pool_ceiling(spec.total_warps)
    wg_regs = _group_warpgroup_regs(spec)

    # Reserve a clean 1024B-aligned payload arena sized safely inside smem_cap
    # while documenting the full verified byte budget from spec.smem_bytes.
    mbar_slots = sum((ch.stages if ch.one_way else 2 * ch.stages) for ch in spec.channels)
    mbar_bytes = mbar_slots * 8 + (64 if has_tmem else 0)
    payload_bytes = max(1024, min(4096, max(1024, (spec.smem_cap - mbar_bytes - 2048) // 1024 * 1024)))

    lines: list[str] = [
        "# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.",
        "# SPDX-License-Identifier: BSD-3-Clause",
        f'"""Verified Blackwell CuTe DSL warp-specialized skeleton generated from Tcgen05Spec({spec.name!r}).',
        "",
        f"Target: {spec.target} | CTA group: {spec.cta_group} | Cluster: {spec.cluster_shape}",
        f"Threads: {spec.total_threads} ({spec.total_warps} warps) | Reg pool: {spec.total_regs}/{reg_pool}",
        f"Verified SMEM budget: {spec.smem_bytes:,} / {spec.smem_cap:,} B | TMEM: {spec.tmem_cols} cols",
        '"""',
        "from __future__ import annotations",
        "",
        "import cutlass",
        "import cutlass.cute as cute",
        "import cutlass.pipeline as pipeline",
        "import cutlass.utils as utils",
    ]
    if include_host:
        lines.append("import cuda.bindings.driver as cuda")
    lines.append("")

    # Constants
    lines.append(f"CTA_THREADS = {spec.total_threads}")
    lines.append(f"CTA_GROUP = {spec.cta_group}")
    lines.append(f"TMEM_COLS = {spec.tmem_cols}")
    if has_tmem:
        lines.append(f"TMEM_ALLOC_WARP = {alloc_warp}")
        lines.append(f"TMEM_BAR_ID = {tmem_bar_id}")
        lines.append(f"TMEM_BAR_THREADS = {tmem_bar_thr}")
    lines.append("")

    lines.append("# --- Verified Warp Roles ---")
    for r in spec.roles:
        rc = _const_ident(r.name)
        lines.append(
            f"ROLE_{rc}_WARP_START = {r.warp_offset}  # warps={r.warps}, kind={r.kind}, scope={r.cta_scope}"
        )
        lines.append(f"ROLE_{rc}_WARP_END = {r.warp_offset + r.warps}")
        if r.regs > 0:
            lines.append(f"ROLE_{rc}_REGS = {r.regs}")
    lines.append("")

    if spec.tmem_residents:
        lines.append("# --- Verified TMEM Column Map (<= 512 cols) ---")
        for tr in spec.tmem_residents:
            tc = _const_ident(tr.name)
            alias = f", alias_group={tr.alias_group}" if tr.alias_group else ""
            lines.append(
                f"TMEM_{tc}_COL = {tr.col_start}  # cols=[{tr.col_start}..{tr.col_end}), "
                f"stages={tr.stages}x{tr.cols}, dtype={tr.dtype}, layout={tr.layout}{alias}"
            )
            lines.append(f"TMEM_{tc}_COLS = {tr.cols}")
        lines.append("")

    if spec.named_barriers:
        lines.append("# --- Verified Named Barriers ---")
        for nb in spec.named_barriers:
            bc = _const_ident(nb.purpose or f"bar_{nb.barrier_id}")
            lines.append(f"BAR_{bc}_ID = {nb.barrier_id}")
            lines.append(f"BAR_{bc}_THREADS = {nb.threads}")
        lines.append("")

    if spec.channels:
        lines.append("# --- Verified Pipeline Channels ---")
        for ch in spec.channels:
            cc = _const_ident(ch.name)
            pa = ch.derived_producer_arrivals(rmap)
            ca = ch.derived_consumer_arrivals(rmap)
            tx = ch.derived_tx_bytes(rmap)
            lines.append(
                f"CH_{cc}_STAGES = {ch.stages}  # {ch.kind}: {ch.producer_role} -> "
                f"{','.join(ch.consumer_roles)} (scope={ch.scope}, one_way={ch.one_way})"
            )
            lines.append(f"CH_{cc}_PROD_ARR = {pa}")
            lines.append(f"CH_{cc}_CONS_ARR = {ca}")
            if tx > 0:
                lines.append(f"CH_{cc}_TX_BYTES = {tx}")
        lines.append("")

    # Kernel definition
    lines.append("@cute.kernel")
    lines.append(f"def {fn_base}_kernel(out: cute.Tensor, n_iters: cutlass.Int32):")
    lines.append("    I32 = cutlass.Int32")
    lines.append("    F32 = cutlass.Float32")
    lines.append("    tidx, _, _ = cute.arch.thread_idx()")
    lines.append("    warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
    if is_2cta:
        lines.append("    cta_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())")
        lines.append("    is_leader = cta_rank == I32(0)")
    lines.append("")

    # SharedStorage
    lines.append("    @cute.struct")
    lines.append("    class SharedStorage:")
    for ch in spec.channels:
        cname = _ident(ch.name)
        slots = ch.stages if ch.one_way else 2 * ch.stages
        lines.append(f"        ch_{cname}_mbar: cute.struct.MemRange[cutlass.Int64, {slots}]")
    if has_tmem:
        if is_2cta:
            lines.append("        tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]")
            lines.append("        tmem_buf: cute.struct.MemRange[cutlass.Int32, 1]")
        else:
            lines.append("        tmem_buf: cutlass.Int32")
    lines.append(
        f"        smem_payload: cute.struct.Align[cute.struct.MemRange[cutlass.Uint8, {payload_bytes}], 1024]"
    )
    lines.append("")

    lines.append("    smem = utils.SmemAllocator()")
    lines.append("    storage = smem.allocate(SharedStorage)")
    lines.append("")

    # Mbarrier initialization
    if spec.channels:
        lines.append("    if warp_idx == I32(0):")
        lines.append("        with cute.arch.elect_one():")
        for ch in spec.channels:
            cname = _ident(ch.name)
            cc = _const_ident(ch.name)
            pa = max(1, ch.derived_producer_arrivals(rmap))
            ca = max(1, ch.derived_consumer_arrivals(rmap))
            lines.append(f"            for st in cutlass.range_constexpr(CH_{cc}_STAGES):")
            lines.append(
                f"                cute.arch.mbarrier_init(storage.ch_{cname}_mbar.data_ptr() + I32(st), I32({pa}))"
            )
            if not ch.one_way:
                lines.append(
                    f"                cute.arch.mbarrier_init(storage.ch_{cname}_mbar.data_ptr() + I32(CH_{cc}_STAGES + st), I32({ca}))"
                )
        lines.append("    cute.arch.mbarrier_init_fence()")
    if is_2cta:
        lines.append("    cute.arch.cluster_arrive_relaxed()")
        lines.append("    cute.arch.cluster_wait()")
    else:
        lines.append("    cute.arch.barrier()")
    lines.append("")

    # TMEM allocation
    if has_tmem:
        lines.append("    tmem_bar = pipeline.NamedBarrier(barrier_id=TMEM_BAR_ID, num_threads=TMEM_BAR_THREADS)")
        if is_2cta:
            lines.append(
                "    tmem = utils.TmemAllocator("
                "storage.tmem_buf.data_ptr(), barrier_for_retrieve=tmem_bar, "
                "allocator_warp_id=TMEM_ALLOC_WARP, is_two_cta=True, "
                "two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.data_ptr())"
            )
        else:
            lines.append(
                "    tmem = utils.TmemAllocator("
                "storage.tmem_buf, barrier_for_retrieve=tmem_bar, "
                "allocator_warp_id=TMEM_ALLOC_WARP)"
            )
        lines.append("    tmem.allocate(TMEM_COLS)")
        lines.append("    tmem.relinquish_alloc_permit()")
        lines.append("    tmem.wait_for_alloc()")
        lines.append("    tmem_ptr = tmem.retrieve_ptr(F32)")
        lines.append("    tmem_base_addr = cute.arch.make_warp_uniform(I32(tmem_ptr.toint()))")
        lines.append("")

    # Warpgroup setmaxnreg dispatch (only when warpgroup-uniform and legal)
    if wg_regs:
        lines.append(f"    # Verified warpgroup register reallocation (launch ceiling={launch_regs}, pool={reg_pool})")
        for wg_i, regs_val in sorted(wg_regs.items()):
            kw = "if" if wg_i == 0 else "elif"
            lo, hi = wg_i * 4, (wg_i + 1) * 4
            lines.append(f"    {kw} warp_idx >= I32({lo}) and warp_idx < I32({hi}):")
            if regs_val > launch_regs:
                lines.append(f"        cute.arch.setmaxregister_increase({regs_val})")
            elif regs_val < launch_regs:
                lines.append(f"        cute.arch.setmaxregister_decrease({regs_val})")
            else:
                lines.append(f"        # Warpgroup {wg_i} keeps default {regs_val} registers")
        lines.append("")

    # Role dispatch
    for idx, role in enumerate(spec.roles):
        rc = _const_ident(role.name)
        kw = "if" if idx == 0 else "elif"
        if role.warps == 1:
            lines.append(f"    {kw} warp_idx == I32(ROLE_{rc}_WARP_START):")
        else:
            lines.append(
                f"    {kw} warp_idx >= I32(ROLE_{rc}_WARP_START) and warp_idx < I32(ROLE_{rc}_WARP_END):"
            )
        rs = sched_map.get(role.name)
        body_indent = "        "
        if role.cta_scope == "leader" and is_2cta:
            lines.append("        if is_leader:")
            body_indent = "            "

        if rs is not None:
            _emit_role_section(lines, body_indent, role, "prologue", rs.prologue, ch_map, has_tmem)
            _emit_role_section(lines, body_indent, role, "per_tile", rs.per_tile, ch_map, has_tmem)
            if rs.per_k:
                lines.append(f"{body_indent}for k_step in range(0, n_iters, 1, unroll=1):")
                _emit_role_section(lines, body_indent + "    ", role, "per_k", rs.per_k, ch_map, has_tmem)
                lines.append(f"{body_indent}    _ = k_step")
            _emit_role_section(
                lines, body_indent, role, "per_tile_epilogue", rs.per_tile_epilogue, ch_map, has_tmem
            )
            _emit_role_section(lines, body_indent, role, "tail", rs.tail, ch_map, has_tmem)
        else:
            lines.append(f"{body_indent}# USER BODY ({role.name}): add warp-specialized logic here")

        if idx == 0:
            lines.append(f"{body_indent}if tidx == I32(0):")
            if has_tmem:
                lines.append(f"{body_indent}    out[0] = F32(n_iters) + F32(tmem_base_addr & I32(0))")
            else:
                lines.append(f"{body_indent}    out[0] = F32(n_iters)")
        else:
            lines.append(f"{body_indent}_ = tidx")
    lines.append("")

    # Synchronize and free TMEM
    if has_tmem:
        lines.append("    cute.arch.barrier()")
        lines.append("    if warp_idx == I32(TMEM_ALLOC_WARP):")
        lines.append("        tmem.free(tmem_ptr)")
    if is_2cta:
        lines.append("    cute.arch.cluster_arrive_relaxed()")
        lines.append("    cute.arch.cluster_wait()")
    lines.append("")

    # Host launcher
    if include_host:
        lines.append("@cute.jit")
        lines.append(f"def launch_{fn_base}(out: cute.Tensor, n_iters: cutlass.Int32, stream: cuda.CUstream):")
        cl_x, cl_y, cl_z = spec.cluster_shape
        lines.append(
            f"    {fn_base}_kernel(out, n_iters).launch("
            f"grid=[{cl_x}, {cl_y}, {cl_z}], "
            f"block=[CTA_THREADS, 1, 1], "
            f"cluster=[{cl_x}, {cl_y}, {cl_z}], "
            "stream=stream)"
        )
        lines.append("")

    return "\n".join(lines)


__all__ = ["emit_tcgen05_skeleton"]
