# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CUB-WarpSpeed-style 1-D warp-specialized TMA bulk streaming scan emitter.

Driven declaratively by ``sleek.dsl._core.ws.build_warpspeed_spec(...)``:
  - 1 dedicated TMA producer warp issues 1-D ``cp.async.bulk.shared::cta.global`` tile transfers
    into a multi-stage ``mbarrier``-guarded SMEM ring (with 16-byte-aligned fast path and scalar tail).
  - ``W`` compute warps wait on the stage's full mbarrier, perform per-thread + warp + block scan,
    resolve decoupled look-back across tiles, store results via coalesced 128-bit or TMA bulk stores,
    and release the stage with SM120 ``fence.proxy.async`` + ``sync_warp`` + ``mbarrier_arrive``.
  - Statically verified by ``Tcgen05Spec.verify(stage_cap=None)`` before emission (SMEM budget, arrivals, release fence, BFS interleavings).
"""
from __future__ import annotations

from ...ws import build_warpspeed_spec
from .block_ops import emit_warp_inclusive_scan, read_lb_plan
from .common import _args, _free_stores, _params
from .lookback import emit_epoch_lookback


def emit_warpspeed_scan(w, prog, plan, tensors, scalars, *, sn, comb, ident):
    """Emit a warp-specialized persistent 1-D TMA bulk scan lowered from ``Tcgen05Spec``."""
    op_name, inclusive = sn.attr
    dn = sn.dtype.name
    ct = f"cutlass.{sn.dtype.cutlass}"
    _T, I, VEC, TILE, W, _smem_n, first_ns, spin_ns, delay_grid, watchdog, withhold, budget, _div32 = read_lb_plan(plan, "scan")
    stages_req = int(plan.get("scan.ws_stages", 2))
    use_pdl_req = bool(plan.get("scan.pdl", False))
    elem_bytes = sn.dtype.width // 8
    tile_bytes_req = TILE * elem_bytes

    spec = build_warpspeed_spec(
        prog,
        plan,
        name=f"scan_ws_{dn}_{op_name}",
        consumer_warps=W,
        stages=stages_req,
        tile_bytes=tile_bytes_req,
        producer_regs=0,
        consumer_regs=0,
        use_pdl=use_pdl_req,
        extra_smem_bytes=(W + 16) * elem_bytes + 512,
        target=str(plan["target"]),
        smem_capacity=int(plan.get("smem_capacity", 101376)),
    )
    spec.verify(stage_cap=None)
    roles_by_name = {r.name: r for r in spec.roles}
    load_role = roles_by_name["load"]
    compute_role = roles_by_name["compute"]
    stream_ch = spec.channels[0]
    stages = stream_ch.stages
    tile_bytes = stream_ch.tx_bytes_per_cta
    total_threads = spec.total_threads
    prod_warp = load_role.warp_offset
    compute_threads = compute_role.threads
    use_pdl = spec.pdl_enabled
    compute_bar_id = spec.named_barriers[0].barrier_id if spec.named_barriers else 1

    x_name = sn.args[0].attr[1]
    y_name = _free_stores(prog, plan)[0].out.name
    if len(sn.args) > 1:
        in_arg = sn.args[1]
        init_expr = f"{ct}({scalars[in_arg.attr].name})" if in_arg.op == "param" else f"{ct}({repr(in_arg.attr)})"
    else:
        init_expr = ident

    w(f"# {spec.summary()}")
    w("from sleek.dsl._device import arch_ops as _arch")
    w(f"ITEMS = {I}")
    w(f"TILE = {TILE}")
    w(f"STAGES = {stages}")
    w(f"COMPUTE_THREADS = {compute_threads}")
    w(f"PROD_WARP = {prod_warp}")
    w(f"TOTAL_THREADS = {total_threads}")
    w(f"TILE_BYTES = {tile_bytes}")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({_params(tensors, scalars)}):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("wid = tid >> 5")
            w("lane = tid & 31")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("smem = cutlass.memory.SmemAllocator()")
            w("mbar_full = smem.allocate_tensor(cutlass.Int64, cute.make_layout((STAGES,)), byte_alignment=8)")
            w("mbar_empty = smem.allocate_tensor(cutlass.Int64, cute.make_layout((STAGES,)), byte_alignment=8)")
            w(f"sRing = smem.allocate_tensor({ct}, cute.make_layout((STAGES * TILE,)), byte_alignment=128)")
            w(f"sWarp = smem.allocate_tensor({ct}, cute.make_layout(({compute_role.warps},)), byte_alignment=16)")
            w(f"sBc = smem.allocate_tensor({ct}, cute.make_layout((1,)), byte_alignment=16)")
            w(f"n = {x_name}.shape[1]")
            w(f"g_x = cute.make_tensor({x_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"g_y = cute.make_tensor({y_name}.iterator, cute.make_layout((n,), stride=(1,)))")
            w(f"ident = {ident}")
            w(f"init_v = {init_expr}")
            w(f"nt = (n + cutlass.Int32({TILE - 1})) // cutlass.Int32({TILE})")
            w(f"base = bid * cutlass.Int32({TILE})")
            w(f"cnt = cutlass.min(cutlass.Int32({TILE}), n - base)")
            w("if tid < cutlass.Int32(STAGES):")
            with w.block():
                w("cute.arch.mbarrier_init(mbar_full.iterator + tid, 1)")
                w("cute.arch.mbarrier_init(mbar_empty.iterator + tid, COMPUTE_THREADS)")
            w("cute.arch.mbarrier_init_fence()")
            w("cute.arch.sync_threads()")
            w("# ---- TMA producer warp: bulk-copies full tile into SMEM stage 0")
            w("if wid == cutlass.Int32(PROD_WARP):")
            with w.block():
                w("if (lane == cutlass.Int32(0)) & (cnt == cutlass.Int32(TILE)):")
                with w.block():
                    w("cute.arch.mbarrier_arrive_and_expect_tx(mbar_full.iterator, TILE_BYTES)")
                    w("_arch.cp_async_bulk_g2s(sRing.iterator, g_x.iterator + base, TILE_BYTES, mbar_full.iterator)")
                w("elif lane == cutlass.Int32(0):")
                with w.block():
                    w("cute.arch.mbarrier_arrive(mbar_full.iterator)")
                w("cute.arch.mbarrier_wait(mbar_empty.iterator, cutlass.Int32(0))")
            w("# ---- Compute warps: wait for TMA stage, scan + look-back, coalesced store, fenced release")
            w("else:")
            with w.block():
                w("cute.arch.mbarrier_wait(mbar_full.iterator, cutlass.Int32(0))")
                w(f"b0 = tid * cutlass.Int32({I})")
                for j in range(I):
                    w(f"v_{j} = ident")
                w(f"if cnt == cutlass.Int32({TILE}):")
                with w.block():
                    for j in range(I):
                        w(f"v_{j} = {ct}(sRing[b0 + cutlass.Int32({j})])")
                w("else:")
                with w.block():
                    for j in range(I):
                        w(f"if b0 + cutlass.Int32({j}) < cnt:")
                        with w.block():
                            w(f"v_{j} = g_x[base + b0 + cutlass.Int32({j})]")
                # Mandatory SM120 async-proxy fence + warp sync before releasing TMA stage
                w("cute.arch.fence_view_async_shared()")
                w("cute.arch.sync_warp()")
                w("cute.arch.mbarrier_arrive(mbar_empty.iterator)")
                w("agg_t = v_0")
                for j in range(1, I):
                    w(f"agg_t = {comb('agg_t', f'v_{j}')}")
                w("incl = agg_t")
                emit_warp_inclusive_scan(w, var="incl", comb=comb)
                w("if lane == cutlass.Int32(31):")
                with w.block():
                    w("sWarp[wid] = incl")
                w(f"cute.arch.barrier(barrier_id={compute_bar_id}, number_of_threads=COMPUTE_THREADS)")
                w("total = sWarp[0]")
                w("woff = sWarp[0]")
                for wi in range(1, compute_role.warps):
                    w(f"tw_{wi} = sWarp[{wi}]")
                    w(f"total = {comb('total', f'tw_{wi}')}")
                    w(f"woff = {ct}(cutlass.select_(wid > cutlass.Int32({wi}), {comb('woff', f'tw_{wi}')}, woff))")
                w("wb_pre = ident")
                w("if wid > cutlass.Int32(0):")
                with w.block():
                    w("wb_pre = woff")
                w("prev_w = cute.arch.shuffle_sync_up(incl, offset=1, mask_and_clamp=0)")
                w("excl_t = wb_pre")
                w("if lane > cutlass.Int32(0):")
                with w.block():
                    w(f"excl_t = {comb('wb_pre', 'prev_w')}")
                # Named barrier 1 for compute-only threads inside look-back broadcast
                emit_epoch_lookback(
                    w, op_name=op_name, dn=dn, ct=ct, comb=comb,
                    first_ns=first_ns, spin_ns=spin_ns, delay_grid=delay_grid,
                    watchdog=watchdog, withhold=withhold, budget=budget,
                    sync_stmt=f"cute.arch.barrier(barrier_id={compute_bar_id}, number_of_threads=COMPUTE_THREADS)",
                )
                w(f"acc = {comb(f'{ct}(sBc[0])', 'excl_t')}")
                for j in range(I):
                    if inclusive:
                        w(f"acc = {comb('acc', f'v_{j}')}")
                        w(f"sRing[b0 + cutlass.Int32({j})] = acc")
                    else:
                        w(f"sRing[b0 + cutlass.Int32({j})] = acc")
                        if j + 1 < I:
                            w(f"acc = {comb('acc', f'v_{j}')}")
                w(f"cute.arch.barrier(barrier_id={compute_bar_id}, number_of_threads=COMPUTE_THREADS)")
                w(f"if cnt == cutlass.Int32({TILE}):")
                with w.block():
                    w("if tid == cutlass.Int32(0):")
                    with w.block():
                        w("cute.arch.fence_view_async_shared()")
                        w("_arch.cp_async_bulk_s2g(g_y.iterator + base, sRing.iterator, TILE_BYTES)")
                        w("cute.arch.cp_async_bulk_commit_group()")
                        w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                w("else:")
                with w.block():
                    for j in range(I):
                        w(f"idx_o_{j} = cutlass.Int32({j * compute_threads}) + tid")
                        w(f"if idx_o_{j} < cnt:")
                        with w.block():
                            w(f"g_y[base + idx_o_{j}] = sRing[idx_o_{j}]")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        pdl = ", use_pdl=True" if use_pdl else ""
        w("@cute.jit")
        w(f"def run({_params(tensors, scalars)}, stream: cuda.CUstream):")
        with w.block():
            w(f"nt = ({x_name}.shape[1] + {TILE - 1}) // {TILE}")
            w(f"kernel({_args(tensors, scalars)}).launch(grid=[nt, 1, 1], block=[TOTAL_THREADS, 1, 1], stream=stream{pdl})")
        w("return run")
    w("")
    w("")
