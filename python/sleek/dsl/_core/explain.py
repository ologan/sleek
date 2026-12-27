# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""explain(program) and diff(a, b): what a program becomes, as fixed-format text.

  python -m sleek.dsl explain NAME [NAME ...]          print explain() of catalog programs
  python -m sleek.dsl diff A B                         print diff(A, B)
  python -m sleek.dsl refresh                          rewrite the reference texts (explain among them)

Sections, always in this order and always present ("none" when empty):
  core            the core program (what the plan hashes; sugar desugars to it)
  data flow       every stream and value: producer -> consumer, mechanism, cost class
  roundings       every place a value is rounded or converted, in program order
  memory traffic  bytes per global stream: compulsory (each byte once) and SM fills (tile re-reads)
  shared memory   the plan's allocator walk, and the synchronisation list of the printed kernel
  launch          threads, registers, shared memory, grid, extents and alignment the kernel assumes
  pins            pinned fields (value, reason, line) and arbitrary fields (value, reason)
  plan            every plan field: value, provenance, reason
Pure Python (prints the module to read its synchronisation; never imports the DSL).
"""
from __future__ import annotations

import difflib
import json
import math
import os
import re

from . import expr as _expr
from .plan.core import _jsonable, make_plan

SECTIONS = ("core", "data flow", "roundings", "memory traffic", "shared memory", "launch", "pins", "plan")
NAMED_BARRIERS = {"2": "C staging: the epilogue threads before the TMA store reads the staged tile",
                  "3": "smem quantiser: around each staging pass (write rows, read blocks)",
                  "4": "value node: around each staged pass of an epilogue input",
                  "5": "block reduction: warp 1's row partials written, then read by warp 0; the buffer free again"}


def _v(x):
    return json.dumps(_jsonable(x), sort_keys=True)


def _bytes(n):
    if n is None:
        return "?"
    for unit, k in (("GiB", 2 ** 30), ("MiB", 2 ** 20), ("KiB", 2 ** 10)):
        if n >= k:
            return f"{n / k:.2f} {unit}"
    return f"{n} B"


def _blocked(rows, cols32):
    """Bytes of an E8M0 tensor in CUTLASS's 128x4 blocked layout (rows x cols32 scales, padded)."""
    return -(-rows // 128) * 128 * -(-cols32 // 4) * 4


class _Ctx:
    def __init__(self, p, overrides, plan=None):
        self.p, self.plan = p, (make_plan(p, overrides) if plan is None else plan)
        self.graph = p.graph
        self.f = dict(self.plan.fields)
        self.acc = p.acc
        self.ext = {"M": p.acc.m.typical, "N": p.acc.n.typical, "K": p.acc.k.typical}
        self.gname = {"M": p.acc.m.name, "N": p.acc.n.name, "K": p.acc.k.name}

    def dims(self, gdims, per=None):
        """``[F, C]``, or a scale tensor's ``[F, C/32]`` (``per`` = (blocked GEMM dim, block length))."""
        return "[" + ", ".join(self.gname[d] + (f"/{per[1]}" if per and d == per[0] else "") for d in gdims) + "]"

    def names(self, text):
        """A plan text in GEMM letters (M, N, K) with the program's own dim names."""
        return re.sub(r"\b([MNK])\b", lambda m: self.gname[m.group(1)], text)


# ------------------------------------------------------------------------------------ sections
def _core(c):
    p, a = c.p, c.p.acc
    out = []
    if p.sugar:
        out.append("source (math form; this core program is what it desugars to):")
        out += ["| " + ln for ln in p.sugar.rstrip().splitlines()]
    out += p.core_text().splitlines()
    out.append(f"gemm roles (derived): M = {a.m.name} ({a.a.name}'s free dim), N = {a.n.name} ({a.b.name}'s free "
               f"dim), K = {a.k.name} (the shared dim)")
    return out


def _data_flow(c):
    p, g, f, plan = c.p, c.graph, c.f, c.plan
    from .base import CONVERSIONS
    from .graph.nodes import GatherOp, MapOp, QuantiseOp, ReduceOp, StoreOp, TapOp
    rows = []
    pop = g.product_op()
    ch_name = pop.channel_name
    is_tcgen05 = str(plan.get("mma_op", "")).startswith("tcgen05")
    if is_tcgen05:
        ab_stages = plan.get("ab_stages", 7)
        epi_stages = plan.get("epi_stages", 4)
        cluster = tuple(plan.get("cluster_mnk", (2, 1, 1)))
        for tname, _blk in pop.tile_blocks:
            gv = g.values[tname]
            per = (gv.along, gv.vtype.vec) if gv.kind == "scale" else None
            rows.append((gv.vid, f"{gv.vtype.dtype.name}{c.dims(gv.vtype.shape, per)}", "-> tcgen05 mma",
                         f"TMA 2CTA cluster {cluster} into smem ({ab_stages} AB stages)", "TMA -> shared memory -> TMEM"))
        rows.append(("acc", f"float32{c.dims(('M', 'N'))}", "-> epilogue",
                     f"{plan['mma_op']} tile {tuple(plan['tile_mnk'])} (TMEM accumulator, {epi_stages} epi stages)",
                     "Tensor Memory (TMEM)"))
    else:
        stages, tma = plan[f"stages.{ch_name}"], plan[f"tma_bytes.{ch_name}"]
        ld = CONVERSIONS[("smem_stage", "mma_operand_regs")]
        for tname, _blk in pop.tile_blocks:
            gv = g.values[tname]
            drain = ("per-k-block scale fragments (shared memory -> registers)" if gv.kind == "scale"
                     else f"{ld[0]}: {ld[1]}")
            per = (gv.along, gv.vtype.vec) if gv.kind == "scale" else None
            rows.append((gv.vid, f"{gv.vtype.dtype.name}{c.dims(gv.vtype.shape, per)}", "-> mma",
                         f"TMA into channel {ch_name} ({stages} stages, {tma} B per stage, one ring)", drain))
        rows.append(("acc", f"float32{c.dims(('M', 'N'))}", "-> values",
                     f"{plan['mma_op']} {tuple(plan['mma_inst_mnk'])} per instruction, tile {tuple(plan['tile_mnk'])}",
                     "registers (the MMA accumulator)"))
    classic = True
    for t in p.epi_inputs:
        gv = g.values[t.name]
        if gv.role == "scalar_in":
            rows.append((t.name, "float32 scalar", "-> values",
                         "a kernel argument by value (a run-time number, in no key)", "register (uniform)"))
            continue
        st = c.f.get(f"values.{t.name}.stage")
        if st is not None:
            mech = (f"staged through shared memory, {st.value[0]} columns a pass (row pitch {st.value[1]}): "
                    "coalesced 16-byte loads, one named barrier per pass")
        else:
            mech = "loaded directly in the accumulator layout (per-thread vectors)"
        rows.append((t.name, f"{gv.vtype.dtype.name}{c.dims(gv.vtype.shape)} contiguous {c.gname[gv.vtype.major]}", "-> values",
                     mech, "global -> registers"))
    epilogues = [(vid, op.bodies[vid]) for op in g.ops if isinstance(op, MapOp) and op.is_epilogue for vid in op.outputs]
    epi_body = dict(epilogues)
    sinks = [op for op in g.ops if isinstance(op, StoreOp) or (isinstance(op, QuantiseOp) and op.is_gemm_sink)]
    taps = [op for op in g.ops if isinstance(op, TapOp)]
    blockreds = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "block"]
    for i, (vid, body) in enumerate(epilogues):
        held = f.get(f"epilogue.{i}.held")
        users = [s.dest if isinstance(s, StoreOp) else s.out_codes for s in sinks if s.source == vid]
        users += [t.dest for t in taps if t.source == vid]
        users += [b.out for b in blockreds if b.source == vid]
        rows.append((vid, f"{body.dtype.name}", "-> " + ", ".join(users),
                     f"value node {i}: computed once per tile" if classic else f"epilogue {i}: computed per sink",
                     f"registers, held as {held.value if held is not None else body.dtype.name}"))
    for s in sinks:
        if isinstance(s, StoreOp):
            o = s.dest
            out_gv = g.values[o]
            if out_gv.mirror_of is not None:      # the symmetric schedule's second store of the same registers
                rows.append((o, f"{out_gv.vtype.dtype.name}{c.dims(out_gv.vtype.shape)}", f"<- {s.source}",
                             f"the transposed view of {out_gv.mirror_of} (D.mT), stored from the same registers "
                             "except on diagonal tiles; same staging and TMA store", "registers -> shared memory -> global"))
                continue
            sa = f.get(f"sink.{o}.store_atom")
            rows.append((o, f"{out_gv.vtype.dtype.name}{c.dims(out_gv.vtype.shape)}", f"<- {s.source}",
                         f"{sa.value if sa is not None else 'TMA store'} into smem staging, TMA store",
                         "registers -> shared memory -> global (async proxy)"))
        else:
            o = s.out_codes
            codes_gv = g.values[o]
            via = f.get(f"sink.{o}.via")
            if via is not None:
                cost = via.why.split("cost class: ")[-1] if "cost class: " in via.why else ""
                fname = "MXFP4" if codes_gv.vtype.dtype.width == 4 else "MX8"
                rows.append((o, f"{fname}{c.dims(codes_gv.vtype.shape)} blocks {c.names(f[f'sink.{o}.blocks'].value)}",
                             f"<- {s.source}",
                             f"block maxima via {via.value}; codes: "
                             + ("smem staging, TMA store" if via.value == "shuffle" else "one 32-code block per thread, "
                                "direct stores") + "; scales: direct stores",
                             cost))
            else:
                scales_gv = g.values[s.out_scales]
                fname = (
                    "NVFP4" if codes_gv.vtype.dtype.width == 4 and scales_gv.vtype.vec == 16
                    else "MXFP4" if codes_gv.vtype.dtype.width == 4
                    else "MX8"
                )
                blk_dim = c.gname.get(scales_gv.along, scales_gv.along)
                rows.append((o, f"{fname}{c.dims(codes_gv.vtype.shape)} blocks {scales_gv.vtype.vec} along {blk_dim}",
                             f"<- {s.source}",
                             "register-resident tcgen05 fused quantize; codes and scales: direct stores",
                             "in-register per-block amax + direct global code/scale stores"))
    for b in blockreds:
        o = b.out
        out_gv = g.values[o]
        if is_tcgen05:
            rows.append((o, f"float32{c.dims(out_gv.vtype.shape)} / {out_gv.vtype.vec}", f"<- {b.reduce_op}(blocks({b.source}, {out_gv.vtype.vec}))",
                         f"order {f[f'sink.{o}.order'].value}: per-thread register replay in tcgen05 epilogue; direct stores",
                         "one FP32 per row and block; 0 shuffles, 0 smem"))
        else:
            rows.append((o, f"float32{c.dims(out_gv.vtype.shape)} / {out_gv.vtype.vec}", f"<- {b.reduce_op}(blocks({b.source}, {out_gv.vtype.vec}))",
                         f"order {f[f'sink.{o}.order'].value}: per-thread fold, lane butterfly, warp 1 -> warp 0 through shared "
                         "memory; direct stores", "one FP32 per row and tile; one exchange of bM floats per tile"))
    for cb in (op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "col_block"):
        o = cb.out
        out_gv = g.values[o]
        rows.append((o, f"float32{c.dims(out_gv.vtype.shape)} / row_blk {out_gv.vtype.vec}",
                     f"<- colsum(col_blocks({cb.source}, {out_gv.vtype.vec}))",
                     "warp butterfly over rows + 512 B smem warp merge; direct stores",
                     "one FP32 per row-tile and column"))
    if is_tcgen05:
        for pk in (op for op in g.ops if isinstance(op, GatherOp) and op.is_gemm_sink):
            out_gv = g.values[pk.out]
            rows.append((pk.out, f"float32{c.dims(out_gv.vtype.shape)}", f"<- pick({pk.source}, {pk.index})",
                         "per-thread register select in tcgen05 epilogue; direct stores",
                         "one FP32 per matching row; 0 shuffles, 0 smem"))
    active_pins = g.active_pins_for(plan["target"])
    for t in taps:
        tf = f.get(f"tap.{t.dest}.via")
        why = tf.why.split("cost class: ")[-1] if tf is not None else "warp reduction + atomic fmax per tile"
        stored = any(sk.source == t.source for sk in sinks)
        t_via = active_pins.get(f"tap.{t.dest}.via", t.via)
        reads = (f"reads {t.source} as computed, {epi_body[t.source].dtype.name}"
                 + ("" if stored else "; not stored: computed for this tap"))
        rows.append((t.dest, "float32 scalar", f"<- absmax({t.source})", f"via {t_via}; {reads}", why))
    out = []
    for r in rows:
        out.append(f"{r[0]:<6} {r[1]:<40} {r[2]:<18} {r[3]}")
        out.append(f"{'':<6} {'':<40} {'':<18}   cost: {r[4]}")
    return out


def _roundings(c):
    p = c.p
    out = []
    for t in p.tensors:
        if t.role == "input" and t.spec.kind == "block":
            bs = t.spec.bs
            out.append(f"{t.name}: given as {bs.name} ({bs.elem.name} codes x {bs.scale.name} scales per "
                       f"{bs.block}); dequantised exactly inside the MMA")
    out.append("acc: float32 accumulation in the MMA (k-block order fixed by the instruction sequence)")
    for k, v in p.values.items():
        txt = _expr.infix(v.node)
        notes = []
        if "f32(" in txt:
            notes.append("f32(...) widens exactly")
        if v.node.op == "round":
            notes.append(f"round_to: one rounding to {v.node.dtype.name}, nearest even, in the program")
        elif v.node.dtype.name == "float32":
            notes.append("float32: rounded by its consumers")
        out.append(f"{k} = {txt}" + (f"   ({'; '.join(notes)})" if notes else ""))
    for v, o, _ in p.stores:
        if o.spec.kind == "block":
            bs = o.spec.bs
            if bs.rule == "nv_rne":
                q_op = next((op for op in c.graph.ops if getattr(op, "out_codes", None) == o.name), None)
                nc = getattr(q_op, "norm_const", "")
                nc_s = f" * {nc}" if nc else ""
                num_s = nc if nc else "1"
                out.append(
                    f"store {v.name} -> {o.name}: per block of {bs.block} along {o.spec.along.name}, "
                    f"s = cvt.rn.satfinite.e4m3(amax * fl32(1/6){nc_s}); codes = "
                    f"cvt.rn.satfinite.e2m1(v * fl32({num_s} / fp32(s))) "
                    "(non-finite/invalid scale: s = 0x7F, every code 0; +Inf with finite positive norm_const: "
                    "s = 0x7E satfinite) (docs/FORMATS.md)"
                    + ("" if v.dtype.name != "float32" else "  [the float32 value, unrounded]")
                )
            elif bs.elem.name == "float8_e5m2":
                out.append(
                    f"store {v.name} -> {o.name}: per block of {bs.block} along {o.spec.along.name}, "
                    f"e = cvt.rp.ue8m0(amax * fl32(1/57344)); codes = "
                    f"cvt.rn.satfinite.e5m2(v * 2^-(e-127)) (e = 255: rescale +FLT_MAX) (docs/FORMATS.md)"
                    + ("" if v.dtype.name != "float32" else "  [the float32 value, unrounded]")
                )
            else:
                out.append(f"store {v.name} -> {o.name}: per block of {o.spec.bs.block} along {o.spec.along.name}, "
                           f"e = cvt.rp.ue8m0(amax * fl32(1/{448 if o.spec.bs.elem.width == 8 else 6})); codes = "
                           f"cvt.rn.satfinite.{'e4m3' if o.spec.bs.elem.width == 8 else 'e2m1'}(v * 2^-(e-127)) "
                           + ("" if o.spec.bs.elem.width == 8 else "(a block holding an Inf or NaN: e = 255, every code 0) ")
                           + "(docs/FORMATS.md)"
                           + ("" if v.dtype.name != "float32" else "  [the float32 value, unrounded]"))
        elif v.dtype == o.spec.dtype:
            out.append(f"store {v.name} -> {o.name}: no rounding (already {o.spec.dtype.name})")
        else:
            out.append(f"store {v.name} -> {o.name}: one rounding {v.dtype.name} -> {o.spec.dtype.name}, nearest even")
    for v, o, _ in p.taps:
        out.append(f"tap absmax {v.name} -> {o.name}: on the float32 value, before any rounding")
    return out


def _traffic(c):
    """Bytes per global stream at the dims' typical extents ('?' where a dim has none)."""
    g, plan, ext = c.graph, c.plan, c.ext
    bM, bN, _ = plan["tile_mnk"]

    def n(d):
        return ext[d]

    def prod(*xs):
        return None if any(x is None for x in xs) else math.prod(xs)

    tm = None if n("M") is None else -(-n("M") // bM)
    tn = None if n("N") is None else -(-n("N") // bN)
    rows, tot_c, tot_f = [], 0, 0
    for nm in g.ir_input_order:
        gv = g.values[nm]
        if gv.role == "scalar_out":
            comp, fills, note = 4, 4, "one float32 (atomic max per warp)"
        elif gv.kind == "scale":
            o = g.values[gv.of]
            if gv.along == "K" or (o.role == "input"):
                rows_d = o.vtype.shape[0]
                comp = None if n(rows_d) is None or n("K") is None else _blocked(n(rows_d), n("K") // 32)
            else:
                rows_d = o.vtype.shape[0] if gv.along == o.vtype.shape[1] else o.vtype.shape[1]
                blk_d = gv.along
                comp = None if n(rows_d) is None or n(blk_d) is None else _blocked(n(rows_d), n(blk_d) // 32)
            reread = tn if (gv.role == "input" and o.vtype.shape[0] == "M") else tm if gv.role == "input" else 1
            fills = prod(comp, reread)
            note = ("E8M0, 128x4 blocked; " + (f"re-read once per tile {'column' if o.vtype.shape[0] == 'M' else 'row'}"
                    if gv.role == "input" else "written once"))
        else:
            comp = prod(*(n(d) for d in gv.vtype.shape))
            comp = None if comp is None else comp * gv.vtype.dtype.width // 8
            if gv.role == "input" and len(gv.vtype.shape) == 2 and gv.vtype.shape[1] == "K":
                reread = tn if gv.vtype.shape[0] == "M" else tm
                fills = prod(comp, reread)
                note = f"operand: re-read once per tile {'column' if gv.vtype.shape[0] == 'M' else 'row'} (x{reread or '?'})"
            elif gv.role == "input" and len(gv.vtype.shape) == 1:          # L2: a row / column vector, read by every tile it spans
                reread = tn if gv.vtype.shape[0] == "M" else tm
                fills = prod(comp, reread)
                note = f"vector: re-read once per tile {'column' if gv.vtype.shape[0] == 'M' else 'row'} (x{reread or '?'})"
            else:
                fills, note = comp, ("epilogue input: read once" if gv.role == "input" else "written once")
        rows.append((gv.vid, gv.role, comp, fills, note))
        tot_c = None if comp is None or tot_c is None else tot_c + comp
        tot_f = None if fills is None or tot_f is None else tot_f + fills
    tord = plan.get("tile_order")
    out = [f"extents: {', '.join(f'{c.gname[d]}={ext[d] or chr(63)}' for d in 'MNK')}; tile "
           f"{bM} x {bN}; tiles {tm or '?'} x {tn or '?'}; order {_v(tord) if tord is not None else 'persistent'}"]
    out.append(f"{'stream':<8} {'role':<11} {'compulsory':>12} {'SM fills':>12}  note")
    for r in rows:
        out.append(f"{r[0]:<8} {r[1]:<11} {_bytes(r[2]):>12} {_bytes(r[3]):>12}  {r[4]}")
    out.append(f"{'total':<8} {'':<11} {_bytes(tot_c):>12} {_bytes(tot_f):>12}  SM fills are L2 -> SM bytes; "
               "how many reach DRAM depends on the tile order and L2 (below)")
    from .base import CARDS, default_card_for
    from .plan.core import order_model
    card_obj = CARDS.get(str(plan["card"]).lower()) or CARDS[default_card_for(plan["target"])]
    mod = order_model(g, bM, bN, card_obj.l2_bytes)
    if mod is None:
        out.append("DRAM by raster (traffic model): needs a typical extent for every dim")
    else:
        ord_label = tord[1] if isinstance(tord, (list, tuple)) and len(tord) > 1 else "persistent"
        out.append(f"DRAM by raster (traffic model, L2 {_bytes(card_obj.l2_bytes)}): "
                   f"N fastest {_bytes(mod['N'][0])} (swept operand's reuse distance {_bytes(mod['N'][1])}), "
                   f"M fastest {_bytes(mod['M'][0])} ({_bytes(mod['M'][1])}); the plan's order: "
                   f"{ord_label}")
    return out


def _smem(c, text):
    plan = c.plan
    if str(plan.get("mma_op", "")).startswith("tcgen05"):
        if plan.get("shape") == "tcgen05_chain":
            from .ws import build_tcgen05_chain_spec
            spec = build_tcgen05_chain_spec(c.graph, plan)
            return [
                f"tcgen05_chain 1CTA FA4 pathfinder: q_tiles_per_cta={plan.get('tcgen05.q_tiles_per_cta', 1)}, "
                f"kv_stages={plan.get('tcgen05.kv_stages', 2)}, tmem_cols={plan.get('tcgen05.tmem_cols')}",
                "synchronisation: PipelineTmaUmma (Q/K/V), PipelineUmmaAsync (S, O), PipelineAsyncUmma (P in TMEM w/ wait::st), fence.proxy.async.shared::cta",
                *spec.format_schedule().splitlines(),
            ]
        from .ws.base import build_tcgen05_gemm_spec
        spec = build_tcgen05_gemm_spec(c.graph, plan)
        return [
            f"tcgen05 {plan.get('tcgen05.cta_group', 2)}CTA shared memory pipeline: ab_stages={plan.get('tcgen05.ab_stages')}, "
            f"epi_stages={plan.get('tcgen05.epi_stages')}, cluster={tuple(plan.get('tcgen05.cluster_shape_mn', (2, 1)))}",
            "synchronisation: PipelineTmaUmma (AB), PipelineUmmaAsync (ACC/TMEM), PipelineTmaStore (epilogue), fence.proxy.async.shared::cta before bar.sync",
            *spec.format_schedule().splitlines(),
        ]
    out = [f"{'buffer':<14} {'bytes':>7} {'align':>6} {'offset':>7}"]
    for name, b, al, off in plan["smem_map"]:
        out.append(f"{name:<14} {b:>7} {al:>6} {off:>7}")
    data, bars = plan["smem_bytes"]
    out.append(f"data {data} B + mbarriers {bars} B = {data + bars} B of {plan['smem_capacity']} B")
    out.append("synchronisation:")
    from .emit.sm12x.gemm import SYNCS
    for name, rx, need, arr, who, waits in SYNCS[plan["shape"]]:
        out.append(f"  {name}: x{need}" + (f"; arrivals {arr}" if arr else "") + (f"; arrive: {who}" if who else "")
                   + (f"; wait: {waits}" if waits else ""))
    ids = sorted(set(re.findall(r"NamedBarrier\(barrier_id=(\d+)", text)))
    for i in ids:
        n = len(re.findall(rf"NamedBarrier\(barrier_id={i}", text))
        out.append(f"  named barrier {i} (EPI_THREADS): {NAMED_BARRIERS[i]}")
    if not ids:
        out.append("  no named barriers")
    ch_name = c.graph.product_op().channel_name
    out.append(f"  arrivals: producer {_v(plan[f'arrivals.{ch_name}.producer'])}, consumer "
               f"{_v(plan[f'arrivals.{ch_name}.consumer'])}"
               + (f", order {_v(plan['arrivals.order'])}" if "arrivals.order" in c.f else ""))
    return out


def _launch(c):
    plan = c.plan
    bM, bN, bK = plan["tile_mnk"]
    if str(plan.get("mma_op", "")).startswith("tcgen05"):
        from .plan.core import tcgen05_cost_model
        cshape = tuple(plan.get("tcgen05.cluster_shape_mn", (2, 1)))
        cm = tcgen05_cost_model(c.graph, plan)
        out = [
            f"threads {plan['threads']} (tcgen05 {plan.get('tcgen05.cta_group', 2)}CTA warp-specialized: 4 epilogue warps + 1 MMA warp + 1 TMA warp); "
            f"cluster ({cshape[0]}, {cshape[1]}, 1); tile {bM}x{bN}x{bK}",
            f"grid: persistent {plan.get('tcgen05.cta_group', 2)}CTA tile scheduler ({plan.get('tile_schedule', 'static')})",
            f"cost model [{cm['provenance']}]: smem={cm['smem_clks_per_k']:.2f} clk/K, tc={cm['tc_clks_per_k']:.2f} clk/K, "
            f"smem/tc={cm['smem_to_tc_ratio']:.2f}, binding={cm['binding_resource']} (roofline={cm['roofline_binding']}), "
            f"tmem={cm['tmem_cols_used']}/{cm['tmem_cols_cap']} cols, mufu={cm['mufu_ops_per_clk']} ops/clk",
        ]
        if plan.get("tcgen05.l2_group_size") == "auto":
            out.append(
                f"l2 group auto: 64-bit reuse_bytes <= {_bytes(cm['l2_bytes'])} -> g=1, else g=4"
            )
        for g, d, mult, why in plan["extents"]:
            out.append(f"extent {d} ({g}): " + (f"a multiple of {mult} -- {why}" if mult > 1 else "any"))
        out.append("alignment: 16-byte base addresses and strides for TMA")
        return out
    out = [f"threads {plan['threads']} ({plan['warps.groups']} math group(s) of {plan['warps.compute'] // plan['warps.groups']} "
           f"warps, {plan['warps.load']} load warp, {plan['warps.padding']} padding warps); registers: launch "
           f"{plan['regs.launch']}, compute {plan['regs.compute']}, load {plan['regs.load']}"]
    data, bars = plan["smem_bytes"]
    out.append(f"shared memory {data + bars} B per CTA; cluster (1, 1, 1)")
    if plan["tile_schedule"] == "clc":
        out.append(f"grid: every tile, dynamically persistent (tile_schedule clc): a scheduler warp takes pending CTAs' "
                   f"tiles by cluster launch control, one query at a time, through a ring of "
                   f"{plan['tile_schedule.ring']} entries; max_active_clusters is passed and unused")
    elif plan["tile_schedule"] == "direct":
        out.append("grid: non-persistent direct schedule (tile_schedule direct): 1 CTA per tile (cooperative) or "
                   "2 tiles per CTA (pingpong), hardware-scheduled without CLC ring cancellation; "
                   "max_active_clusters is passed and unused")
    else:
        out.append("grid: persistent, min(tiles, max_active_clusters); max_active_clusters is a launch argument "
                   "(the device's SM count)")
    for g, d, mult, why in plan["extents"]:      # checked before launch
        out.append(f"extent {d} ({g}): " + (f"a multiple of {mult} -- {why}" if mult > 1 else "any"))
    out.append("  (enforced: the launch check refuses others before launch, from host shapes; the manifest "
               "carries them for any host)")
    out.append("alignment: 16-byte base addresses; each tensor contiguous along its declared dim; TMA needs the "
               "other strides to be multiples of 16 bytes")
    return out


def _pins(c):
    out = []
    for n, f in c.plan.fields:
        if f.provenance == "pinned":
            w = c.p.pin_where.get(n)
            out.append(f"pinned    {n} = {_v(f.value)}  -- {f.why}" + (f"  [{w.tag()}]" if w else ""))
    for n, f in c.plan.fields:
        if f.provenance == "arbitrary":
            out.append(f"arbitrary {n} = {_v(f.value)}  -- {f.why}")
    return out


def _plan(c):
    npl = c.plan.numeric_plan()
    num_keys = set(npl.keys())

    def _fmt(n, f):
        line = (
            f"{n} = {_v(f.value)}  [{f.provenance}] {f.why}"
            + (f" (reference: {', '.join(f.reads)})" if f.reads else "")
        )
        feas = c.plan.feasible_for(n)
        if len(feas) >= 2:
            line += f"  [feasible: {', '.join(repr(x) for x in feas)}]"
        return line

    num_lines = [_fmt(n, f) for n, f in c.plan.fields if n in num_keys]
    sched_lines = [_fmt(n, f) for n, f in c.plan.fields if n not in num_keys]
    out = [f"Numeric plan (hash {npl.hash()}):"]
    out.extend(num_lines or ["none"])
    out.append(f"Schedule plan (target {c.plan.get('target', '?')}, hash {c.plan.hash()}):")
    out.extend(sched_lines or ["none"])
    return out


class _FreeCtx:
    """A program without a product: its plan and program graph."""
    def __init__(self, p, overrides, plan=None):
        self.p, self.plan = p, (make_plan(p, overrides) if plan is None else plan)
        self.graph = p.graph


def sections(p, overrides=None):
    from .emit.sm12x.gemm import emit
    plan = make_plan(p, overrides)
    if p.acc is None or plan.get("family") is not None:
        from .emit import families as families
        c = _FreeCtx(p, overrides, plan=plan)
        return c, families.explain_sections(p, c.plan, c.graph, _pins(c), _plan(c))
    c = _Ctx(p, overrides, plan=plan)
    text = emit(p, c.plan)
    return c, {"core": _core(c), "data flow": _data_flow(c), "roundings": _roundings(c),
               "memory traffic": _traffic(c), "shared memory": _smem(c, text), "launch": _launch(c),
               "pins": _pins(c), "plan": _plan(c)}


def explain(p, overrides=None):
    """The fixed-format text of a program (module docstring).

    When ``p`` is refused on its target (with no ``overrides``), prints EVERY target refusal
    reason instead of stopping at the first ``EmitError``.
    """
    if overrides is None:
        from .target_rules import target_refusals
        reasons = target_refusals(p)
        if reasons:
            out = [f"explain {p.name}: refused on {p.target} ({len(reasons)} reason(s))", "", "== refusals"]
            for idx, r in enumerate(reasons, 1):
                out.append(f"  {idx}. [{r.code}] {r.rule}: {r.message}")
                if r.fact:
                    out.append(f"     fact: {r.fact}")
                if r.fix:
                    out.append(f"     fix:  {r.fix}")
            return "\n".join(out)
    c, sec = sections(p, overrides)
    is_gemm = p.acc is not None and c.plan.get("family") is None
    out = [f"explain {p.name}: plan hash {c.plan.hash()}, numeric hash {c.plan.numeric_hash()}, "
           f"core {c.plan['program.core']}, {c.plan['shape'] if is_gemm else c.plan['family']}"]
    for s in SECTIONS:
        out.append("")
        out.append(f"== {s}")
        out.extend(sec[s] or ["none"])
    rw_res = getattr(c.plan, "_rewrite_result", None)
    if rw_res is not None:
        out.append("")
        out.append("== rewrites")
        if rw_res.contracts_declared:
            out.append(f"contracts declared: {', '.join(rw_res.contracts_declared)}")
            out.append(f"contracts fired: {', '.join(rw_res.contracts_fired) or 'none'}")
        for tr in rw_res.traces:
            ctag = f" contract={tr.contract}" if tr.contract else ""
            out.append(f"  {tr.rule} [{tr.licence}{ctag}]: fired={tr.fired} ({tr.before_hash} -> {tr.after_hash})")
    return "\n".join(out) + "\n"


def _ptx(p, plan):
    """The PTX fingerprint of this plan, if a baseline was built from it (baselines/<target>/)."""
    from .paths import BASELINES
    tgt = str(plan.get("target") or "sm_120a")
    for path in (os.path.join(BASELINES, tgt, p.name + ".json"), os.path.join(BASELINES, p.name + ".json")):
        if os.path.exists(path):
            rec = json.load(open(path))
            return rec["norm"] if rec.get("plan") == plan.hash() else None
    return None


def diff(a, b, overrides_a=None, overrides_b=None, ptx=None):
    """What differs between two programs: the core text (unified diff), plan fields (value or
    provenance; arbitrary fields marked), the PTX fingerprint (``ptx=(norm_a, norm_b)``, or the
    baselines' when a baseline was built from that plan), then the derived sections that changed."""
    ca, sa = sections(a, overrides_a)
    cb, sb = sections(b, overrides_b)
    from .plan.schema import field_affects
    out = [f"diff {a.name} -> {b.name}: plan hash {ca.plan.hash()} -> {cb.plan.hash()}, "
           f"numeric hash {ca.plan.numeric_hash()} -> {cb.plan.numeric_hash()}"]
    core = [ln for ln in difflib.unified_diff(sa["core"], sb["core"], lineterm="", n=0)
            if not ln.startswith(("---", "+++", "@@"))]
    out += ["", "== core"] + (core or ["equal"])
    fa, fb = dict(ca.plan.fields), dict(cb.plan.fields)
    num_rows, sched_rows = [], []
    for n in list(fa) + [k for k in fb if k not in fa]:
        x, y = fa.get(n), fb.get(n)
        row = None
        if x is None:
            row = f"+ {n} = {_v(y.value)}  [{y.provenance}]"
        elif y is None:
            row = f"- {n} = {_v(x.value)}  [{x.provenance}]"
        elif _v(x.value) != _v(y.value) or x.provenance != y.provenance:
            row = f"~ {n}: {_v(x.value)} [{x.provenance}] -> {_v(y.value)} [{y.provenance}]"
        if row is not None:
            if "arbitrary" in (getattr(x, "provenance", ""), getattr(y, "provenance", "")):
                row += "  ARBITRARY"
            if n == "program.core" or field_affects(n) == "bits":
                num_rows.append(row)
            else:
                sched_rows.append(row)
    if not num_rows and not sched_rows:
        out += ["", "== plan", "equal"]
    else:
        plan_diff = ["Numeric differences:"] + (num_rows or ["none"]) + ["Schedule differences:"] + (sched_rows or ["none"])
        out += ["", "== plan"] + plan_diff
    arb = sorted({n for n, f in list(fa.items()) + list(fb.items()) if f.provenance == "arbitrary"})
    out += ["", "== arbitrary on either side"] + (arb or ["none"])
    pa, pb = ptx if ptx else (_ptx(a, ca.plan), _ptx(b, cb.plan))
    out += ["", "== ptx", ("not built for both plans (python -m sleek.dsl check)" if pa is None or pb is None
                           else "equal" if pa == pb else f"changed: {pa} -> {pb}")]
    for s in SECTIONS[1:-1]:
        d = [ln for ln in difflib.unified_diff(sa[s], sb[s], lineterm="", n=0)
             if not ln.startswith(("---", "+++", "@@"))]
        if d:
            out += ["", f"== {s}"] + d
    return "\n".join(out) + "\n"
