# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Declarative model-driven SM100/SM103 ``tcgen05`` / TMEM GEMM emitter.

Replaces the hardcoded template by building and verifying a ``Tcgen05Spec`` (roles, TMEM
residents, channels, named barriers, per-role schedules, bounded BFS interleaving checker) before
emitting CuTe DSL. Supports today's default 23 dense BF16 GEMMs (Tier-1 PTX parity with Stage 0)
plus E3 role-as-data schedules:
  - ``tcgen05.split_ab=True``: two independent TMA loader warps (``tma_a``, ``tma_b``) and separate
    ``a`` / ``b`` channels.
  - ``tcgen05.tile_schedule="clc"``: dedicated leader-CTA CLC ``scheduler`` warp + ``clc`` channel.
  - Explicit per-role ``setmaxnreg`` budgets (``tcgen05.regs_epi``, ``tcgen05.regs_mma``, ``tcgen05.regs_load``).

Strict bypass guard (Plan Review #4): ``allow_racy=True`` is reachable ONLY through the internal
``_control_allow_racy=True`` argument from ``compile --control``, never from a plan field or pin
on a product build.
"""
from __future__ import annotations

from typing import Any

from ... import expr as _expr
from ...base import CARDS, TARGETS, EmitError, default_card_for
from ..sm12x.gemm import _W as W
from .epilogue import (
    _EpiNode as _EpiNode,
    _Tcgen05EpiCtx,
    _emit_epi_smem_fields,
    _emit_epi_smem_tensors,
    _emit_tcgen05_blockred_finish as _emit_tcgen05_blockred_finish,
    _emit_tcgen05_blockred_init as _emit_tcgen05_blockred_init,
    _emit_tcgen05_blockred_subtile as _emit_tcgen05_blockred_subtile,
    _emit_tcgen05_epilogue_role,
    _emit_tcgen05_lse_merge_fn as _emit_tcgen05_lse_merge_fn,
    _emit_tcgen05_quant_sink as _emit_tcgen05_quant_sink,
    _tcgen05_warp_run_offsets as _tcgen05_warp_run_offsets,
)
from ...graph.nodes import (
    GatherOp,
    GraphValue,
    MapOp,
    ProductOp,
    QuantiseOp,
    ReduceOp,
    StoreOp,
    TapOp,
    _restore_spans,
)
from ...graph.program import ProgramGraph
from ...plan.core import prepass_specs
from ..sinks._base import EpiL, TapL
from ..sinks._quant import QFmt
from ...ws.base import Tcgen05Spec, build_tcgen05_gemm_spec

GEN = "sleek.dsl.tcgen05 v2"


def _resolve_gemm_max_active_clusters(plan: Any, spec: Tcgen05Spec) -> int:
    """Resolve default ``MAX_ACTIVE_CLUSTERS`` from pinned plan value, card table, or target SM count."""
    mac = plan.get("max_active_clusters", "launch")
    if isinstance(mac, int) and not isinstance(mac, bool) and mac > 0:
        return int(mac)
    card_val = plan.get("card")
    if isinstance(card_val, str) and card_val:
        if card_val in CARDS and int(CARDS[card_val].num_sms) > 0:
            return int(CARDS[card_val].num_sms)
        for card in CARDS.values():
            if card.name == card_val and int(card.num_sms) > 0:
                return int(card.num_sms)
    tgt_key = str(plan.get("target") or getattr(spec, "target", "") or "")
    tgt = TARGETS.get(tgt_key)
    if tgt is not None and int(tgt.num_sms) > 0:
        return int(tgt.num_sms)
    card_key = default_card_for(tgt_key)
    if card_key in CARDS and int(CARDS[card_key].num_sms) > 0:
        return int(CARDS[card_key].num_sms)
    return 148


def _as_graph(prog) -> ProgramGraph:
    from ...graph.program import as_program_graph
    return as_program_graph(prog)


def _layout_enum(major_dim: str, row_dim: str, col_dim: str) -> str:
    return "tensor_utils.LayoutEnum.ROW_MAJOR" if major_dim == col_dim else "tensor_utils.LayoutEnum.COL_MAJOR"


def _operand_major(major_dim: str, k_dim: str) -> str:
    return "cute.nvgpu.OperandMajorMode.K" if major_dim == k_dim else "cute.nvgpu.OperandMajorMode.MN"


def _tcgen05_wrapper_params(prog) -> tuple[list[str], list[str]]:
    """Return (param_annotations, param_names) matching ``compile.fake_args(prog)`` + ``max_active_clusters, stream``."""
    g = _as_graph(prog)
    params: list[str] = []
    names: list[str] = []
    inputs = [g.values[nm] for nm in g.ir_input_order]
    order = [v for v in inputs if v.role != "scalar_in"] + [v for v in inputs if v.role == "scalar_in"]
    for v in order:
        if v.role == "scalar_in" and v.kind != "dscalar":
            params.append(f"{v.vid}: cutlass.{v.vtype.dtype.cutlass}")
        else:
            params.append(f"{v.vid}: cute.Tensor")
        names.append(v.vid)
    params.append("max_active_clusters: cutlass.Int32")
    params.append("stream: cuda.CUstream")
    names.extend(["max_active_clusters", "stream"])
    return params, names


def _emit_role_regs(w: W, role_regs: int, default_regs: int = 128) -> None:
    """Emit explicit warpgroup setmaxnreg adjustment when ``role.regs > 0``."""
    if role_regs <= 0:
        return
    if role_regs > default_regs:
        w(f"cute.arch.setmaxregister_increase({role_regs})")
    else:
        w(f"cute.arch.setmaxregister_decrease({role_regs})")


def emit_tcgen05(prog, plan, *, _control_allow_racy: bool = False) -> str:
    """Emit a self-contained CuTe DSL module driven by verified ``Tcgen05Spec``."""
    g = _as_graph(prog)
    products = [op for op in g.ops if isinstance(op, ProductOp)] if g.has_product else []
    if len(products) != 1:
        raise EmitError("E-TARGET", f"tcgen05 skeleton expects 1 MMA, got {len(products)}", g.where, "use sm_120a")
    quants = [op for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink]
    blockreds = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "block"]
    col_blockreds = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "col_block"]
    picks = [op for op in g.ops if isinstance(op, GatherOp) and op.is_gemm_sink]
    main_stores = [op for op in g.ops if isinstance(op, StoreOp) and not op.dest.endswith("_mirror")]
    if len(main_stores) == 0 and not quants and not blockreds and not col_blockreds and not picks:
        raise EmitError("E-TARGET", f"tcgen05 expects at least 1 dense store or fused sink(s), got 0", g.where, "use sm_120a")

    # Plan Review #4: strict bypass guard -- product builds NEVER allow racy/unfenced emission.
    racy_plan = (plan.get("recipe.release_fence") is False)
    if racy_plan and not _control_allow_racy:
        raise EmitError(
            "E-WS",
            f"{g.name}: recipe.release_fence=False (allow_racy) is forbidden on product builds; "
            "only compile --control may emit an unfenced control",
            g.pin_where.get("recipe.release_fence", g.where),
            "remove the recipe.release_fence=False pin for product builds",
        )
    allow_racy = bool(_control_allow_racy and racy_plan)

    spec: Tcgen05Spec = build_tcgen05_gemm_spec(g, plan)
    return emit_tcgen05_from_spec(g, plan, spec, allow_racy=allow_racy)


def emit_tcgen05_from_spec(
    prog,
    plan,
    spec: Tcgen05Spec,
    *,
    allow_racy: bool = False,
    _bypass_verify_for_test: bool = False,
) -> str:
    """Model-printed SM100/SM103 tcgen05 GEMM emitter printing every role directly from ``spec``.

    ``_bypass_verify_for_test`` exists strictly for C5 AND-fault unit tests verifying that mutating any
    fault in ``spec`` changes the printed module text (or causes the printer to refuse).
    """
    g = _as_graph(prog)
    if not _bypass_verify_for_test:
        spec.verify(allow_racy=allow_racy)

    # Structural printer capability checks (refuse schedules this dense GEMM printer cannot represent)
    for ch in spec.channels:
        if ch.kind == "threads_to_mma" or ch.split_chunks > 1:
            raise EmitError(
                "E-WS",
                f"{spec.name}: dense GEMM printer does not implement channel kind={ch.kind!r}/split_chunks={ch.split_chunks}",
                g.where,
                "use the chained/attention tcgen05 printer for threads_to_mma / split-P schedules",
            )
    pop = g.product_op()
    is_blockscaled = bool(pop.scales)
    expected_res = 3 if is_blockscaled else 1
    if len(spec.tmem_residents) != expected_res:
        raise EmitError(
            "E-WS",
            f"{spec.name}: tcgen05 GEMM printer expects {expected_res} TMEM resident(s), got {len(spec.tmem_residents)}",
            g.where,
            "use 1 accumulator resident (dense) or 3 residents tAcc/tSFA/tSFB (block-scaled)",
        )

    main_stores = [op for op in g.ops if isinstance(op, StoreOp) and not op.dest.endswith("_mirror")]
    normal_stores = [op for op in main_stores if not op.pair_mode]
    pair_stores = [op for op in main_stores if op.pair_mode]
    quants = [op for op in g.ops if isinstance(op, QuantiseOp) and op.is_gemm_sink]
    for q in quants:
        cgv_q, sgv_q = g.values[q.out_codes], g.values[q.out_scales]
        if q.pair_mode not in ("", "compact") or (
            q.pair_mode == "compact"
            and (
                cgv_q.vtype.dtype.width != 8
                or sgv_q.along != cgv_q.vtype.shape[1]
                or cgv_q.vtype.major != cgv_q.vtype.shape[1]
            )
        ):
            raise EmitError(
                "E-QUANT-VIA",
                f"tcgen05 quantiser {q.out_codes}: unsupported pair_mode={q.pair_mode!r} "
                f"(bits={cgv_q.vtype.dtype.width}, major={cgv_q.vtype.major!r}, along={sgv_q.along!r})",
                g.where,
                "use MX8.compact_pairs / MX8_E5M2.compact_pairs (row-major, blocked along columns), "
                "or omit .paired/.compact_pairs",
            )
    normal_quants = [q for q in quants if not q.pair_mode]
    compact_quants = [q for q in quants if q.pair_mode == "compact"]
    all_blockreds = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "block"]
    bcolsum_ops = [op for op in g.ops if isinstance(op, ReduceOp) and op.kind == "col_block" and op.reduce_op == "colsum"]
    picks = [op for op in g.ops if isinstance(op, GatherOp) and op.is_gemm_sink]
    pre_items, pre_fused = prepass_specs(g)
    pre_map = {item["key"]: item for item in pre_items}
    post_blockreds = [b for b in all_blockreds if b.op_id not in pre_fused]
    store = normal_stores[0] if normal_stores else None
    extra_stores = normal_stores[1:] if len(normal_stores) > 1 else []
    a_t = g.values[pop.a]
    b_t = g.values[pop.b]
    c_t = g.values[store.dest] if store is not None else None
    ref_t = c_t if c_t is not None else (g.values[normal_quants[0].out_codes] if normal_quants else None)
    span_built: dict[int, Any] = {}
    enodes: dict[str, _EpiNode] = {}
    epi_index_by_vid: dict[str, int] = {}
    for op in g.ops:
        if isinstance(op, ProductOp) and op.chain_v is not None and op.chain_mid is not None:
            ck = f"chain:{op.op_id}"
            if ck in g.expr_spans:
                _restore_spans(op.chain_mid, g.expr_spans[ck], span_built)
        elif isinstance(op, MapOp) and op.is_epilogue:
            for vid in op.outputs:
                ek = f"epi:{op.op_id}:{vid}"
                root = _restore_spans(op.bodies[vid], g.expr_spans[ek], span_built) if ek in g.expr_spans else op.bodies[vid]
                extra = {nm: g.values[nm] for nm in op.inputs if nm != op.acc_name}
                epi_index_by_vid[vid] = len(enodes)
                enodes[vid] = _EpiNode(
                    root=root,
                    extra_inputs=extra,
                    where=g.node_where.get(f"op:{op.op_id}", g.where),
                    name=vid,
                )
    scale_gvs = [g.values[vid] for _along, vid in pop.scales]
    sfa_t = next((s for s in scale_gvs if s.of == pop.a), None) if is_blockscaled else None
    sfb_t = next((s for s in scale_gvs if s.of == pop.b), None) if is_blockscaled else None
    sf_vec = int(plan["sf_vec"]) if is_blockscaled else 0

    rmap = spec.role_map()
    cmap = spec.chan_map()
    smap = {rs.role: rs for rs in spec.schedules}
    split_ab = ("a" in cmap and "b" in cmap)
    use_clc = spec.use_clc

    cta_group = spec.cta_group
    use_2cta = (cta_group == 2)
    is_sm103_k96 = (plan.get("mma_op") == "tcgen05.SM103MmaMXF4NVF4Op")
    sf_stages = int(plan.get("tcgen05.sf_stages", 4)) if is_sm103_k96 else 0
    mma_m, mma_n = tuple(int(x) for x in plan["tcgen05.mma_tiler_mn"])
    tile_k = int(plan["tcgen05.tile_k"])
    ab_stages = int(plan["tcgen05.ab_stages"])
    acc_stages = int(plan["tcgen05.acc_stages"])
    epi_stages = int(plan["tcgen05.epi_stages"])
    tmem_cols = spec.tmem_cols
    cluster_m, cluster_n, _ = spec.cluster_shape
    mcast_m = cluster_m // cta_group
    mcast_n = cluster_n
    cluster_ctas = cluster_m * cluster_n
    is_clustered = (cluster_ctas > 1)
    is_multicast = (mcast_m > 1 or mcast_n > 1)
    mcast_a = (mcast_n > 1)
    mcast_b = (mcast_m > 1)
    # SM103 2-CTA N=128 has SFB box mode-1 extent 3 (indivisible by multicast 2), so SFB MUST be non-multicast.
    mcast_sfb = (use_2cta and mma_n == 256) if is_sm103_k96 else (cluster_m > 1)
    if is_sm103_k96 and (is_multicast or (cluster_m, cluster_n) != (cta_group, 1)):
        raise EmitError(
            "E-SHAPE",
            f"{g.name}: tcgen05.SM103MmaMXF4NVF4Op does not support multicast clusters "
            f"(got cluster_shape=({cluster_m}, {cluster_n}, 1) with cta_group={cta_group})",
            g.where,
            f"use tcgen05.cluster_shape_mn=({cta_group}, 1)",
        )
    b_rows = mma_n // cta_group
    sfa_slot_cols = 12
    sfb_slot_cols = 24 if mma_n == 256 else 12
    sfb_chunk_stride = 32 if mma_n == 256 else 16
    use_tma_store = bool(plan.get("tcgen05.use_tma_store", store is not None)) and (store is not None)
    epi_elect = bool(plan.get("tcgen05.epi_elect", False))
    epi_1bar = bool(plan.get("tcgen05.epi_1bar", False))
    early_acc_rel = bool(plan.get("tcgen05.early_acc_release", False))
    partial_tiles = plan.get("partial_tiles") is True
    cta_m = mma_m // cta_group
    cta_n = mma_n
    has_pairs = any(
        enodes[vid].root is not None and any(nd.op in _expr.PAIRS for nd in _expr.nodes_of(enodes[vid].root))
        for vid in enodes
    )
    if (quants or all_blockreds or bcolsum_ops or picks or pre_items or has_pairs or pair_stores or compact_quants) and cta_m != 128:
        raise EmitError("E-SHAPE", f"{g.name}: tcgen05 fused epilogue sinks require per-CTA M = 128 (got {cta_m})", g.where, "use 2CTA 256xN or 1CTA 128xN")
    if (all_blockreds or bcolsum_ops or picks or pre_items or has_pairs) and c_t is not None and c_t.vtype.major == "M":
        raise EmitError("E-SHAPE", f"{g.name}: tcgen05 register-resident blockred/pick/pairs requires N-major output", g.where, "use N-major output or sm_120a")
    blk_run = 16 if is_blockscaled else 8
    raster_fast = plan["tile_order"][1]
    l2_group_raw = plan.get("tcgen05.l2_group_size", 1)
    l2_group_auto = (l2_group_raw == "auto")
    l2_group_size = 0 if l2_group_auto else int(l2_group_raw)
    l2_bytes = int(plan.get("tcgen05.l2_bytes", 126 << 20))
    ctas_per_sm = int(plan.get("tcgen05.ctas_per_sm", 1) or 1)
    is_split_k = bool(pop.split_k)
    fallback_cluster_raw = plan.get("tcgen05.fallback_cluster_shape_mn", None)
    tma_cache_policy = plan.get("tcgen05.tma_cache_policy", None)
    tma_prefetch = bool(plan.get("tcgen05.tma_prefetch", False))
    _tma_cp_expr = (
        "cache_policy=cpasync.CacheEvictionPriority_.EVICT_FIRST"
        if tma_cache_policy == "evict_first"
        else ("cache_policy=cpasync.CacheEvictionPriority_.EVICT_LAST" if tma_cache_policy == "evict_last" else "")
    )
    _tma_cp_kw = f", {_tma_cp_expr}" if _tma_cp_expr else ""
    sk_plan = plan.get("split_k")
    split_k_static = (
        int(sk_plan) if (is_split_k and isinstance(sk_plan, int) and not isinstance(sk_plan, bool)) else None
    )

    epi_role = rmap["epilogue"]
    mma_role = rmap["mma"]
    epi_bar = next(nb for nb in spec.named_barriers if nb.barrier_id == 1)
    tmem_bar = next(nb for nb in spec.named_barriers if nb.barrier_id == 2)
    clc_stages = cmap["clc"].stages if use_clc else 0

    # Derive TMEM alloc / dealloc owning roles and exit ordering directly from spec.schedules
    alloc_roles = [rs.role for rs in spec.schedules for st in rs.all_steps() if st.op == "tmem_alloc"]
    dealloc_roles = [rs.role for rs in spec.schedules for st in rs.all_steps() if st.op == "tmem_dealloc"]
    alloc_role = alloc_roles[0] if alloc_roles else spec.allocator_role
    dealloc_role = dealloc_roles[0] if dealloc_roles else alloc_role
    dealloc_tail = smap[dealloc_role].tail if dealloc_role in smap else ()
    dealloc_before_sync = False
    if any(st.op == "tmem_dealloc" for st in dealloc_tail):
        d_idx = next(i for i, st in enumerate(dealloc_tail) if st.op == "tmem_dealloc")
        if not any(st.op in ("named_barrier", "cluster_sync") for st in dealloc_tail[:d_idx]):
            dealloc_before_sync = True

    taps = [
        (
            op,
            g.pin_where[f"tap.{op.dest}.via"]
            if f"tap.{op.dest}.via" in g.pins
            else g.node_where.get(f"op:{op.op_id}", g.where),
        )
        for op in g.ops
        if isinstance(op, TapOp)
    ]

    needed_vids: list[str] = []
    if store is not None and store.source not in needed_vids:
        needed_vids.append(store.source)
    for st_op in extra_stores + pair_stores:
        if st_op.source not in needed_vids:
            needed_vids.append(st_op.source)
    for q in quants:
        if q.source not in needed_vids:
            needed_vids.append(q.source)
    for b in post_blockreds:
        if b.source not in needed_vids:
            needed_vids.append(b.source)
    for cb in bcolsum_ops:
        if cb.source not in needed_vids:
            needed_vids.append(cb.source)
    for pk in picks:
        if pk.source not in needed_vids:
            needed_vids.append(pk.source)
    for t, _ in taps:
        if t.source not in needed_vids:
            needed_vids.append(t.source)

    epi_2d_tensors: list[tuple[str, GraphValue]] = []
    epi_paired_inputs: list[tuple[str, GraphValue]] = []
    epi_1d_tensors: list[tuple[str, GraphValue]] = []
    epi_scalars: list[tuple[str, GraphValue]] = []
    seen_et2: set[str] = set()
    seen_et1: set[str] = set()
    seen_es: set[str] = set()
    for vid in needed_vids:
        for name, gv in enodes[vid].extra_inputs.items():
            if gv.role == "scalar_in":
                if name not in seen_es:
                    seen_es.add(name)
                    epi_scalars.append((name, gv))
            elif len(gv.vtype.shape) == 1:
                if name not in seen_et1:
                    seen_et1.add(name)
                    epi_1d_tensors.append((name, gv))
            elif gv.pair_mode == "expand":
                if name not in seen_et2:
                    seen_et2.add(name)
                    epi_paired_inputs.append((name, gv))
            else:
                if name not in seen_et2:
                    seen_et2.add(name)
                    epi_2d_tensors.append((name, gv))
    for q in quants:
        if q.norm_const and q.norm_const not in seen_es:
            seen_es.add(q.norm_const)
            epi_scalars.append((q.norm_const, g.values[q.norm_const]))
    epi_1d_row_tensors = [(en, eg) for en, eg in epi_1d_tensors if eg.vtype.shape[0] == "M"]
    epi_1d_col_tensors = [(en, eg) for en, eg in epi_1d_tensors if eg.vtype.shape[0] != "M"]
    pick_extra_indices: list[str] = []
    for pk in picks:
        if pk.index not in seen_et1 and pk.index not in pick_extra_indices:
            pick_extra_indices.append(pk.index)
    tma_epi_names = {
        en for en, _eg in epi_2d_tensors
        if plan.get(f"tcgen05.values.{en}.load", "scalar") == "tma"
    }
    tma_epi_tensors = [(en, eg) for en, eg in epi_2d_tensors if en in tma_epi_names]
    scalar_epi_tensors = [(en, eg) for en, eg in epi_2d_tensors if en not in tma_epi_names]
    # Allocate collision-free local names for hoisted device/host scalars (default s_dv_*/s_sc_*
    # unless colliding with any bare kernel parameter or previously allocated local).
    _reserved_locals = (
        {vid for vid, gv in g.values.items() if gv.role != "value"}
        | {nm for nm, _ in scalar_epi_tensors + epi_1d_tensors + epi_scalars + epi_paired_inputs}
        | set(pick_extra_indices)
        | {t.dest for t, _ in taps}
        | {"a", "b", "c", "d"}
    )
    dscalar_vars: dict[str, str] = {}
    host_scalar_vars: dict[str, str] = {}
    for nm, gv in epi_scalars:
        if gv.kind == "dscalar":
            cand = f"s_dv_{nm}"
            if cand in _reserved_locals:
                cand = f"_slk_dv_{nm}"
                while cand in _reserved_locals:
                    cand += "_"
            _reserved_locals.add(cand)
            dscalar_vars[nm] = cand
        else:
            cand = f"s_sc_{nm}"
            if cand in _reserved_locals:
                cand = f"_slk_sc_{nm}"
                while cand in _reserved_locals:
                    cand += "_"
            _reserved_locals.add(cand)
            host_scalar_vars[nm] = cand
    quant_specs = [
        (q, g.values[q.out_codes], g.values[q.out_scales],
         QFmt(g.values[q.out_codes], g.values[q.out_scales], rule=q.rule, norm_const=q.norm_const,
              norm_const_var=dscalar_vars.get(q.norm_const, "")))
        for q in normal_quants
    ]
    quant_tma_store = bool(plan.get("tcgen05.quant_tma_store", False))
    tma_quant_specs = (
        [
            (q, cgv, sgv, qfmt) for q, cgv, sgv, qfmt in quant_specs
            if cta_m == 128 and cgv.vtype.major == cgv.vtype.shape[1] and qfmt.bits == 8 and qfmt.vec == 32
        ]
        if quant_tma_store else []
    )
    tma_quant_names = {q.out_codes for q, _cgv, _sgv, _qfmt in tma_quant_specs}
    cta_smem_cap = spec.smem_cap // ctas_per_sm
    use_col_smem_bf16 = (
        any(
            (sgv.along != cgv.vtype.shape[1])
            and qfmt.vec == 32
            and qfmt.nan
            and q.round_to is not None
            and q.round_to.cutlass == "BFloat16"
            for q, cgv, sgv, qfmt in tma_quant_specs
        )
        and (spec.smem_bytes + 8192 <= cta_smem_cap)
    )
    _col_smem_cands = [
        (en, eg) for en, eg in epi_1d_col_tensors
        if eg.vtype.dtype.is_float and not picks and (cta_n % 128 == 0)
    ]
    _col_tmp_bytes = 8192 if use_col_smem_bf16 else 0
    _allow_col_smem = (
        bool(_col_smem_cands)
        and (spec.smem_bytes + _col_tmp_bytes + len(_col_smem_cands) * cta_n * 4 <= cta_smem_cap)
    )
    epi_1d_col_smem_tensors = _col_smem_cands if _allow_col_smem else []
    epi_1d_col_direct_tensors = [
        (en, eg) for en, eg in epi_1d_col_tensors
        if not (_allow_col_smem and eg.vtype.dtype.is_float and not picks and (cta_n % 128 == 0))
    ]
    compact_quant_specs = [
        (q, g.values[q.out_codes], g.values[q.out_scales],
         QFmt(g.values[q.out_codes], g.values[q.out_scales], rule=q.rule, norm_const=q.norm_const,
              norm_const_var=dscalar_vars.get(q.norm_const, "")))
        for q in compact_quants
    ]
    extra_tma_stores = [
        (es, g.values[es.dest]) for es in extra_stores
        if use_tma_store and g.values[es.dest].vtype.dtype == c_t.vtype.dtype and g.values[es.dest].vtype.major == c_t.vtype.major
    ]
    extra_direct_stores = [
        (es, g.values[es.dest]) for es in extra_stores
        if not (use_tma_store and g.values[es.dest].vtype.dtype == c_t.vtype.dtype and g.values[es.dest].vtype.major == c_t.vtype.major)
    ]
    use_expand_pair_tma = (
        not use_tma_store
        and c_t is None
        and bool(epi_paired_inputs)
        and bool(pair_stores)
        and all(ps.pair_mode == "expand" for ps in pair_stores)
        and not epi_2d_tensors
        and not epi_1d_tensors
        and not epi_scalars
        and not pre_items
        and not taps
        and not picks
        and not bcolsum_ops
        and not quants
        and not extra_stores
        and not is_blockscaled
        and cta_m == 128
        and blk_run == 8
    )
    use_compact_pair_tma = (
        not use_tma_store
        and c_t is None
        and bool(pair_stores)
        and all(ps.pair_mode == "compact" for ps in pair_stores)
        and bool(compact_quant_specs)
        and not normal_quants
        and cta_m == 128
        and cta_n % 64 == 0
    )
    piggyback_bcolsum = (
        bool(bcolsum_ops)
        and c_t is not None
        and use_tma_store
        and not extra_tma_stores
        and ((not epi_1bar) or ((cta_m // min(128, cta_m)) * (cta_n // min(32, cta_n)) > epi_stages))
    )
    fuse_tma_q_with_c = bool(
        use_tma_store
        and not extra_tma_stores
        and tma_quant_specs
        and not bcolsum_ops
        and not use_expand_pair_tma
        and not use_compact_pair_tma
    )
    fuse_epi_in_fence = bool(
        use_tma_store
        and not extra_tma_stores
        and tma_epi_tensors
        and all(eg.vtype.dtype.width <= 16 for _en, eg in tma_epi_tensors)
        and not bcolsum_ops
        and not use_expand_pair_tma
    )
    hoist_row_quant = any(
        sgv.along == cgv.vtype.shape[1] and qfmt.vec == 32
        for _q, cgv, sgv, qfmt in quant_specs
    )
    has_lse_sink = any(b.reduce_op == "lse" for b in post_blockreds)
    needs_neg_epi = has_lse_sink or any(b.reduce_op == "max" for b in post_blockreds) or bool(picks)
    needs_row_e = bool(
        epi_1d_row_tensors or all_blockreds or bcolsum_ops or picks or pre_items
        or epi_paired_inputs or pair_stores or compact_quant_specs or extra_direct_stores
    )

    a_major_mode = _operand_major(a_t.vtype.major or "", "K")
    b_major_mode = _operand_major(b_t.vtype.major or "", "K")
    c_layout_enum = _layout_enum(c_t.vtype.major or "", "M", "N") if c_t is not None else "tensor_utils.LayoutEnum.ROW_MAJOR"
    a_dtype = f"cutlass.{a_t.vtype.dtype.cutlass}"
    b_dtype = f"cutlass.{b_t.vtype.dtype.cutlass}"
    c_dtype = f"cutlass.{c_t.vtype.dtype.cutlass}" if c_t is not None else "cutlass.BFloat16"
    acc_dtype = "cutlass.Float32"

    w = W()
    w("# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.")
    w("# SPDX-License-Identifier: BSD-3-Clause")
    w(f"# GENERATED by {GEN} from program {g.name!r} (plan hash {plan.hash()}, numeric hash {plan.numeric_hash()}).  Do not edit.")
    w("#")
    w("# Plan (canonical text; provenance after '#'):")
    for ln in plan.text().split("\n"):
        w("#   " + ln)
    w(f'"""Model-driven SM100/SM103 tcgen05 GEMM kernel for {g.name!r} ({cta_group}CTA, tiler=({mma_m}, {mma_n}, {tile_k}))."""')
    w("")
    w("import cuda.bindings.driver as cuda")
    w("import cutlass")
    w("import cutlass.cute as cute")
    if is_sm103_k96:
        w("import cutlass.cute.experimental as cexp")
    w("import cutlass.memory as cutlass_mem")
    w("import cutlass.pipeline as pipeline")
    w("import cutlass.tensor_utils as tensor_utils")
    w("import cutlass.utils as utils")
    w("import cutlass.utils.blackwell_helpers as bh")
    if is_blockscaled:
        w("import cutlass.utils.blockscaled_layout as bsl")
    w("from cutlass.cute.nvgpu import cpasync, tcgen05")
    if use_clc:
        w("from sleek.dsl._device.tile_scheduler import (")
        w("    TileGrid,")
        w("    TileScheduler,")
        w(")")
    w("")
    w(f"USE_2CTA = {use_2cta}")
    w(f"CTA_GROUP_N = {cta_group}")
    w(f"CLUSTER_MNK = ({cluster_m}, {cluster_n}, 1)")
    if fallback_cluster_raw is not None:
        fb_m, fb_n = tuple(int(x) for x in fallback_cluster_raw)
        w(f"FALLBACK_CLUSTER_MNK = cute.experimental.resolve_fallback_cluster_shape(({cluster_m}, {cluster_n}), ({fb_m}, {fb_n}), cta_group_m={cta_group})")
    if is_multicast:
        w(f"IS_CLUSTERED = {is_clustered}")
        w(f"CLUSTER_CTAS = {cluster_ctas}")
        w(f"MCAST_M = {mcast_m}")
        w(f"MCAST_N = {mcast_n}")
    w(f"MMA_TILER_MNK = ({mma_m}, {mma_n}, {tile_k})")
    w(f"CTA_TILE_MNK = ({cta_m}, {cta_n}, {tile_k})")
    w(f"AB_STAGES = {ab_stages}")
    if is_sm103_k96:
        w(f"SF_STAGES = {sf_stages}")
        w(f"B_ROWS = {b_rows}")
        w(f"SFA_SLOT_COLS = {sfa_slot_cols}")
        w(f"SFB_SLOT_COLS = {sfb_slot_cols}")
        w(f"SFB_CHUNK_STRIDE = {sfb_chunk_stride}")
    w(f"ACC_STAGES = {acc_stages}")
    w(f"EPI_STAGES = {epi_stages}")
    w(f"TMEM_COLS = {tmem_cols}")
    if is_blockscaled:
        res_map = spec.res_map()
        w(f"SF_VEC = {sf_vec}")
        w(f"SFA_TMEM_OFFSET = {spec.tmem_offset('tSFA')}")
        w(f"SFB_TMEM_OFFSET = {spec.tmem_offset('tSFB')}")
    w(f"THREADS_PER_CTA = {spec.total_threads}")
    w(f"EPI_THREADS = {epi_role.threads}")
    w(f"MMA_WARP = {mma_role.warp_offset}")
    if split_ab:
        w(f"TMA_A_WARP = {rmap['tma_a'].warp_offset}")
        w(f"TMA_B_WARP = {rmap['tma_b'].warp_offset}")
    else:
        w(f"TMA_WARP = {rmap['tma'].warp_offset}")
    if use_clc:
        w(f"SCHED_WARP = {rmap['scheduler'].warp_offset}")
        w(f"CLC_STAGES = {clc_stages}")
    w(f"RASTER_FAST_M = {raster_fast == 'M'}")
    if l2_group_auto:
        w(f"L2_GROUP_AUTO = True")
        w(f"L2_BYTES = {l2_bytes}")
    elif l2_group_size > 1:
        w(f"L2_GROUP_SIZE = {l2_group_size}")
    w(f"RACY = {allow_racy}")
    if partial_tiles:
        w("PARTIAL_TILES = True")
    if spec.use_pdl:
        w("USE_PDL = True")
    if is_split_k:
        w(f"SPLIT_K = {split_k_static!r}" if split_k_static is not None else "SPLIT_K = 'dynamic'")
    if ctas_per_sm > 1:
        w(f"CTAS_PER_SM = {ctas_per_sm}")
    w(f"MAX_ACTIVE_CLUSTERS = cutlass.Int32({_resolve_gemm_max_active_clusters(plan, spec)})")
    w("")

    slot_names = g.scalar_epi_input_names()
    epi_ls: dict[str, EpiL] = {}
    for vid in needed_vids:
        e_idx = epi_index_by_vid[vid]
        el = EpiL(e_idx, enodes[vid], slot_names=slot_names, contract=plan.get(f"epilogue.{e_idx}.contract"), pre_map=pre_map)
        el.module(w)
        epi_ls[vid] = el
    for t, t_where in taps:
        TapL(t, where=t_where).module(w)

    epi_ctx = _Tcgen05EpiCtx(
        g=g,
        epi_role=epi_role,
        c_t=c_t,
        store=store,
        extra_stores=extra_stores,
        extra_tma_stores=extra_tma_stores,
        extra_direct_stores=extra_direct_stores,
        pair_stores=pair_stores,
        use_tma_store=use_tma_store,
        use_expand_pair_tma=use_expand_pair_tma,
        use_compact_pair_tma=use_compact_pair_tma,
        use_col_smem_bf16=use_col_smem_bf16,
        epi_2d_tensors=epi_2d_tensors,
        tma_epi_tensors=tma_epi_tensors,
        tma_epi_names=tma_epi_names,
        scalar_epi_tensors=scalar_epi_tensors,
        epi_paired_inputs=epi_paired_inputs,
        epi_1d_tensors=epi_1d_tensors,
        epi_1d_row_tensors=epi_1d_row_tensors,
        epi_1d_col_smem_tensors=epi_1d_col_smem_tensors,
        epi_1d_col_direct_tensors=epi_1d_col_direct_tensors,
        taps=taps,
        quants=quants,
        quant_specs=quant_specs,
        tma_quant_specs=tma_quant_specs,
        tma_quant_names=tma_quant_names,
        compact_quant_specs=compact_quant_specs,
        all_blockreds=all_blockreds,
        post_blockreds=post_blockreds,
        bcolsum_ops=bcolsum_ops,
        piggyback_bcolsum=piggyback_bcolsum,
        picks=picks,
        pre_items=pre_items,
        needed_vids=needed_vids,
        epi_ls=epi_ls,
        slot_names=slot_names,
        needs_neg_epi=needs_neg_epi,
        needs_row_e=needs_row_e,
        cta_n=cta_n,
        blk_run=blk_run,
        partial_tiles=partial_tiles,
        early_acc_rel=early_acc_rel,
        epi_elect=epi_elect,
        epi_1bar=epi_1bar,
        epi_stages=epi_stages,
        has_pairs=has_pairs,
        fuse_epi_in_fence=fuse_epi_in_fence,
        fuse_tma_q_with_c=fuse_tma_q_with_c,
        hoist_row_quant=hoist_row_quant,
        is_multicast=is_multicast,
        is_split_k=is_split_k,
        split_k_static=split_k_static,
        dscalar_names=tuple(nm for nm, gv in epi_scalars if gv.kind == "dscalar"),
        host_scalar_names=tuple(nm for nm, gv in epi_scalars if gv.kind != "dscalar"),
        dscalar_vars=dscalar_vars,
        host_scalar_vars=host_scalar_vars,
    )

    w("class _SleekTcgen05Gemm:")
    with w.block():
        w("def __init__(self, *, allow_racy: bool = False):")
        with w.block():
            if not allow_racy:
                w("if allow_racy:")
                with w.block():
                    w("raise ValueError('allow_racy=True is only permitted on compile --control modules')")
            w("self.allow_racy = bool(allow_racy)")
            w(f"self.a_dtype = {a_dtype}")
            w(f"self.b_dtype = {b_dtype}")
            if is_blockscaled:
                w(f"self.sf_dtype = cutlass.{sfa_t.vtype.dtype.cutlass}")
            w(f"self.c_dtype = {c_dtype}")
            w(f"self.acc_dtype = {acc_dtype}")
            w(f"self.a_major = {a_major_mode}")
            w(f"self.b_major = {b_major_mode}")
            w(f"self.c_layout = {c_layout_enum}")
            w("self.cta_group = tcgen05.CtaGroup.TWO if USE_2CTA else tcgen05.CtaGroup.ONE")
            w(f"self.epi_barrier = pipeline.NamedBarrier(barrier_id={epi_bar.barrier_id}, num_threads={epi_bar.threads})")
            w(f"self.tmem_barrier = pipeline.NamedBarrier(barrier_id={tmem_bar.barrier_id}, num_threads={tmem_bar.threads})")
        w("")

        wparams, _ = _tcgen05_wrapper_params(g)
        w("@cute.jit")
        w(f"def __call__(self, {', '.join(wparams)}):")
        with w.block():
            if is_sm103_k96:
                w("tiled_mma = bh.sm103_make_blockscaled_trivial_tiled_mma(")
                w("    self.sf_dtype, SF_VEC, self.cta_group, (MMA_TILER_MNK[0], MMA_TILER_MNK[1]),")
                w("    tcgen05.OperandSource.SMEM,")
                w(")")
                w("cta_layout_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER_MNK), (tiled_mma.thr_id.shape,))")
                w("cta_layout_sfb_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER_MNK), (1,))")
                w("sw128 = cute.make_swizzle(3, 4, 3)")
                w("a_box_smem = cute.make_composed_layout(sw128, 0, cute.make_layout((CTA_TILE_MNK[0], 256), stride=(256, 1)))")
                w("b_box_smem = cute.make_composed_layout(sw128, 0, cute.make_layout((B_ROWS, 256), stride=(256, 1)))")
                w("a_smem_staged = cute.make_composed_layout(sw128, 0, cute.make_layout((CTA_TILE_MNK[0], 256, AB_STAGES), stride=(256, 1, CTA_TILE_MNK[0] * 256)))")
                w("b_smem_staged = cute.make_composed_layout(sw128, 0, cute.make_layout((B_ROWS, 256, AB_STAGES), stride=(256, 1, B_ROWS * 256)))")
                w("sfa_smem_staged = bsl.sm103_make_smem_layout_sfa(tiled_mma, MMA_TILER_MNK, SF_VEC, SF_STAGES)")
                w("sfb_smem_staged = bsl.sm103_make_smem_layout_sfb(tiled_mma, MMA_TILER_MNK, SF_VEC, SF_STAGES)")
                w("sfa_tma_one = cute.make_layout(((8, 4, 4), (16, 4, 3)), stride=((16, 128, 4), (0, 1, 512)))")
                if mma_n == 256:
                    w("sfb_tma_one = cute.make_layout(((32, 4, 2), (16, 4, 3)), stride=((16, 4, 1536), (0, 1, 512)))")
                else:
                    w("sfb_tma_one = cute.make_layout(((8, 4, 4), (16, 4, 3)), stride=((16, 128, 4), (0, 1, 512)))")
                w("epi_tile = bh.compute_epilogue_tile_shape(CTA_TILE_MNK, USE_2CTA, self.c_layout, self.c_dtype)")
                if use_tma_store:
                    w("c_smem_staged = bh.make_smem_layout_epi(self.c_dtype, self.c_layout, epi_tile, EPI_STAGES)")
                    w("c_smem_one = cute.slice_(c_smem_staged, (None, None, 0))")
                w("")
                w("tma_op_ab = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)")
                w(f"tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(tma_op_ab, {a_t.vid}, a_box_smem, (CTA_TILE_MNK[0], 256), num_multicast=1)")
                w(f"tma_atom_b, tma_tensor_b = cpasync.make_tiled_tma_atom(tma_op_ab, {b_t.vid}, b_box_smem, (B_ROWS, 256), num_multicast=1)")
                w(f"mSFA_view = cute.make_tensor({sfa_t.vid}.iterator, bsl.tile_atom_to_shape_SF({a_t.vid}.shape, SF_VEC))")
                w(f"mSFB_view = cute.make_tensor({sfb_t.vid}.iterator, bsl.tile_atom_to_shape_SF({b_t.vid}.shape, SF_VEC))")
                w("tma_atom_sfa, tma_tensor_sfa = cpasync.make_tiled_tma_atom(tma_op_ab, mSFA_view, sfa_tma_one, (CTA_TILE_MNK[0], 192), num_multicast=1, internal_type=cutlass.Int16)")
                if mcast_sfb:
                    w("tma_op_sfb = cpasync.CopyBulkTensorTileG2SMulticastOp(self.cta_group)")
                    w("tma_atom_sfb, tma_tensor_sfb = cpasync.make_tiled_tma_atom(tma_op_sfb, mSFB_view, sfb_tma_one, (CTA_TILE_MNK[1], 192), num_multicast=2, internal_type=cutlass.Int16)")
                else:
                    w("tma_atom_sfb, tma_tensor_sfb = cpasync.make_tiled_tma_atom(tma_op_ab, mSFB_view, sfb_tma_one, (CTA_TILE_MNK[1], 192), num_multicast=1, internal_type=cutlass.Int16)")
                a_smem_dt = "self.a_dtype"
                b_smem_dt = "self.b_dtype"
            else:
                if is_blockscaled:
                    w("tiled_mma = bh.make_blockscaled_trivial_tiled_mma(")
                    w("    self.a_dtype, self.b_dtype, self.a_major, self.b_major,")
                    w("    self.sf_dtype, SF_VEC, self.cta_group, (MMA_TILER_MNK[0], MMA_TILER_MNK[1]),")
                    w(")")
                    w("tiled_mma_sfb = bh.make_blockscaled_trivial_tiled_mma(")
                    w("    self.a_dtype, self.b_dtype, self.a_major, self.b_major,")
                    w("    self.sf_dtype, SF_VEC, tcgen05.CtaGroup.ONE, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]),")
                    w(")")
                    w("cta_layout_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER_MNK), (tiled_mma.thr_id.shape,))")
                    w("cta_layout_sfb_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER_MNK), (tiled_mma_sfb.thr_id.shape,))")
                else:
                    w("tiled_mma = bh.make_trivial_tiled_mma(")
                    w("    self.a_dtype, self.b_dtype, self.a_major, self.b_major,")
                    w("    self.acc_dtype, self.cta_group, (MMA_TILER_MNK[0], MMA_TILER_MNK[1]),")
                    w(")")
                    w("cta_layout_vmnk = cute.tiled_divide(cute.make_layout(CLUSTER_MNK), (tiled_mma.thr_id.shape,))")
                a_fp4_mixed = (plan.get("mma_op") == "tcgen05.MmaMXF8F6F4Op" and a_t.vtype.dtype.width < 8)
                b_fp4_mixed = (plan.get("mma_op") == "tcgen05.MmaMXF8F6F4Op" and b_t.vtype.dtype.width < 8)
                a_smem_dt = "cutlass.Int8" if a_fp4_mixed else "self.a_dtype"
                b_smem_dt = "cutlass.Int8" if b_fp4_mixed else "self.b_dtype"
                w(f"a_smem_staged = bh.make_smem_layout_a(tiled_mma, MMA_TILER_MNK, {a_smem_dt}, AB_STAGES)")
                w(f"b_smem_staged = bh.make_smem_layout_b(tiled_mma, MMA_TILER_MNK, {b_smem_dt}, AB_STAGES)")
                if is_blockscaled:
                    w("sfa_smem_staged = bsl.make_smem_layout_sfa(tiled_mma, MMA_TILER_MNK, SF_VEC, AB_STAGES)")
                    w("sfb_smem_staged = bsl.make_smem_layout_sfb(tiled_mma_sfb, CTA_TILE_MNK, SF_VEC, AB_STAGES)")
                w("epi_tile = bh.compute_epilogue_tile_shape(CTA_TILE_MNK, USE_2CTA, self.c_layout, self.c_dtype)")
                if use_tma_store:
                    w("c_smem_staged = bh.make_smem_layout_epi(self.c_dtype, self.c_layout, epi_tile, EPI_STAGES)")
                w("")
                w("a_smem_one = cute.slice_(a_smem_staged, (None, None, None, 0))")
                w("b_smem_one = cute.slice_(b_smem_staged, (None, None, None, 0))")
                if is_blockscaled:
                    w("sfa_smem_one = cute.slice_(sfa_smem_staged, (None, None, None, 0))")
                    w("sfb_smem_one = cute.slice_(sfb_smem_staged, (None, None, None, 0))")
                if use_tma_store:
                    w("c_smem_one = cute.slice_(c_smem_staged, (None, None, 0))")
                w("")
                w("tma_op_a = bh.cluster_shape_to_tma_atom_A(CLUSTER_MNK, tiled_mma.thr_id)")
                w("tma_op_b = bh.cluster_shape_to_tma_atom_B(CLUSTER_MNK, tiled_mma.thr_id)")
                a_tma_extra = ", internal_type=cutlass.Int8" if a_fp4_mixed else ""
                b_tma_extra = ", internal_type=cutlass.Int8" if b_fp4_mixed else ""
                w(f"tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(tma_op_a, {a_t.vid}, a_smem_one, MMA_TILER_MNK, tiled_mma, cta_layout_vmnk.shape{a_tma_extra})")
                w(f"tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(tma_op_b, {b_t.vid}, b_smem_one, MMA_TILER_MNK, tiled_mma, cta_layout_vmnk.shape{b_tma_extra})")
                if is_blockscaled:
                    w(f"mSFA_view = cute.make_tensor({sfa_t.vid}.iterator, bsl.tile_atom_to_shape_SF({a_t.vid}.shape, SF_VEC))")
                    w(f"mSFB_view = cute.make_tensor({sfb_t.vid}.iterator, bsl.tile_atom_to_shape_SF({b_t.vid}.shape, SF_VEC))")
                    w("tma_op_sfa = bh.cluster_shape_to_tma_atom_A(CLUSTER_MNK, tiled_mma.thr_id)")
                    w("tma_op_sfb = bh.cluster_shape_to_tma_atom_SFB(CLUSTER_MNK, tiled_mma.thr_id)")
                    w("tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(tma_op_sfa, mSFA_view, sfa_smem_one, MMA_TILER_MNK, tiled_mma, cta_layout_vmnk.shape, internal_type=cutlass.Int16)")
                    w("tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(tma_op_sfb, mSFB_view, sfb_smem_one, CTA_TILE_MNK, tiled_mma_sfb, cta_layout_sfb_vmnk.shape, internal_type=cutlass.Int16)")
            if use_tma_store:
                w("tma_op_c = cpasync.CopyBulkTensorTileS2GOp()")
                w(f"tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(tma_op_c, {c_t.vid}, c_smem_one, epi_tile)")
                for es, egv in extra_tma_stores:
                    w(f"tma_atom_c_{es.dest}, tma_tensor_c_{es.dest} = cpasync.make_tiled_tma_atom(tma_op_c, {egv.vid}, c_smem_one, epi_tile)")
            for en, eg in tma_epi_tensors:
                en_layout = _layout_enum(eg.vtype.major or "", "M", "N")
                en_layout_expr = "self.c_layout" if en_layout == c_layout_enum else en_layout
                w(f"r_smem_staged_{en} = bh.make_smem_layout_epi(cutlass.{eg.vtype.dtype.cutlass}, {en_layout_expr}, epi_tile, 2)")
                w(f"r_smem_one_{en} = cute.slice_(r_smem_staged_{en}, (None, None, 0))")
                w(f"tma_op_epi_{en} = cpasync.CopyBulkTensorTileG2SOp()")
                w(f"tma_atom_epi_{en}, tma_tensor_epi_{en} = cpasync.make_tiled_tma_atom(tma_op_epi_{en}, {en}, r_smem_one_{en}, epi_tile)")
                w(f"tx_bytes_epi_{en} = cute.size_in_bytes(cutlass.{eg.vtype.dtype.cutlass}, r_smem_one_{en})")
            for q, _cgv, _sgv, qfmt in tma_quant_specs:
                oc = q.out_codes
                w(f"q_smem_staged_{oc} = bh.make_smem_layout_epi(cutlass.{qfmt.elem}, tensor_utils.LayoutEnum.ROW_MAJOR, (128, 32), 2)")
                w(f"q_smem_one_{oc} = cute.slice_(q_smem_staged_{oc}, (None, None, 0))")
                w(f"tma_op_q_{oc} = cpasync.CopyBulkTensorTileS2GOp()")
                w(f"tma_atom_q_{oc}, tma_tensor_q_{oc} = cpasync.make_tiled_tma_atom(tma_op_q_{oc}, {oc}, q_smem_one_{oc}, (128, 32))")
            if use_expand_pair_tma:
                for en, eg in epi_paired_inputs:
                    w(f"ep_in_smem_staged_{en} = bh.make_smem_layout_epi(cutlass.{eg.vtype.dtype.cutlass}, self.c_layout, (128, 64), 2)")
                    w(f"ep_in_smem_one_{en} = cute.slice_(ep_in_smem_staged_{en}, (None, None, 0))")
                    w(f"tma_op_ep_in_{en} = cpasync.CopyBulkTensorTileG2SOp()")
                    w(f"tma_atom_ep_in_{en}, tma_tensor_ep_in_{en} = cpasync.make_tiled_tma_atom(tma_op_ep_in_{en}, {en}, ep_in_smem_one_{en}, (128, 64))")
                    w(f"tx_bytes_ep_in_{en} = cute.size_in_bytes(cutlass.{eg.vtype.dtype.cutlass}, ep_in_smem_one_{en})")
                for ps in pair_stores:
                    pdt = g.values[ps.dest].vtype.dtype.cutlass
                    w(f"ep_out_smem_staged_{ps.dest} = bh.make_smem_layout_epi(cutlass.{pdt}, self.c_layout, (128, 64), 2)")
                    w(f"ep_out_smem_one_{ps.dest} = cute.slice_(ep_out_smem_staged_{ps.dest}, (None, None, 0))")
                    w(f"tma_op_ep_out_{ps.dest} = cpasync.CopyBulkTensorTileS2GOp()")
                    w(f"tma_atom_ep_out_{ps.dest}, tma_tensor_ep_out_{ps.dest} = cpasync.make_tiled_tma_atom(tma_op_ep_out_{ps.dest}, {ps.dest}, ep_out_smem_one_{ps.dest}, (128, 64))")
            if use_compact_pair_tma:
                for ps in pair_stores:
                    pdt = g.values[ps.dest].vtype.dtype.cutlass
                    w(f"cp_smem_staged_{ps.dest} = bh.make_smem_layout_epi(cutlass.{pdt}, self.c_layout, (128, 32), 2)")
                    w(f"cp_smem_one_{ps.dest} = cute.slice_(cp_smem_staged_{ps.dest}, (None, None, 0))")
                    w(f"tma_op_cp_{ps.dest} = cpasync.CopyBulkTensorTileS2GOp()")
                    w(f"tma_atom_cp_{ps.dest}, tma_tensor_cp_{ps.dest} = cpasync.make_tiled_tma_atom(tma_op_cp_{ps.dest}, {ps.dest}, cp_smem_one_{ps.dest}, (128, 32))")
                for cq, _cgv, _sgv, qfmt in compact_quant_specs:
                    oc = cq.out_codes
                    w(f"cq_smem_staged_{oc} = bh.make_smem_layout_epi(cutlass.{qfmt.elem}, self.c_layout, (128, 32), 2)")
                    w(f"cq_smem_one_{oc} = cute.slice_(cq_smem_staged_{oc}, (None, None, 0))")
                    w(f"tma_op_cq_{oc} = cpasync.CopyBulkTensorTileS2GOp()")
                    w(f"tma_atom_cq_{oc}, tma_tensor_cq_{oc} = cpasync.make_tiled_tma_atom(tma_op_cq_{oc}, {oc}, cq_smem_one_{oc}, (128, 32))")
            w("")
            # TMA mbarrier tx_count tracks source-dtype bytes (0.5 B/elem for packed e2m1 even with Int8 b4x16_p64 SMEM).
            if is_sm103_k96:
                w("a_bytes = cute.size_in_bytes(self.a_dtype, a_box_smem)")
                w("b_bytes = cute.size_in_bytes(self.b_dtype, b_box_smem)")
                w("sfa_bytes = cute.size_in_bytes(self.sf_dtype, sfa_tma_one)")
                w("sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_tma_one)")
                w("tx_bytes_ab = (a_bytes + b_bytes) * CTA_GROUP_N")
                w("tx_bytes_sf = (sfa_bytes + sfb_bytes) * CTA_GROUP_N")
            else:
                w("a_bytes = cute.size_in_bytes(self.a_dtype, a_smem_one)")
                w("b_bytes = cute.size_in_bytes(self.b_dtype, b_smem_one)")
                if is_blockscaled:
                    w("sfa_bytes = cute.size_in_bytes(self.sf_dtype, sfa_smem_one)")
                    w("sfb_bytes = cute.size_in_bytes(self.sf_dtype, sfb_smem_one)")
                    if split_ab:
                        w("tx_bytes_a = (a_bytes + sfa_bytes) * CTA_GROUP_N")
                        w("tx_bytes_b = (b_bytes + sfb_bytes) * CTA_GROUP_N")
                    else:
                        w("tx_bytes = (a_bytes + b_bytes + sfa_bytes + sfb_bytes) * CTA_GROUP_N")
                else:
                    if split_ab:
                        w("tx_bytes_a = a_bytes * CTA_GROUP_N")
                        w("tx_bytes_b = b_bytes * CTA_GROUP_N")
                    else:
                        w("tx_bytes = (a_bytes + b_bytes) * CTA_GROUP_N")
            w("")
            if ref_t is not None:
                w(f"m_dim = cute.size({ref_t.vid}.shape[0])")
                w(f"n_dim = cute.size({ref_t.vid}.shape[1])")
                w(f"l_dim = cute.size({ref_t.vid}.shape[2])")
            else:
                w(f"m_dim = cute.size({a_t.vid}.shape[0])")
                w(f"n_dim = cute.size({b_t.vid}.shape[0])")
                w(f"l_dim = cute.size({a_t.vid}.shape[2])")
            w(f"k_dim = cute.size({a_t.vid}.shape[1])")
            w("m_clusters = (m_dim + MMA_TILER_MNK[0] - 1) // MMA_TILER_MNK[0]")
            w("n_tiles = (n_dim + MMA_TILER_MNK[1] - 1) // MMA_TILER_MNK[1]")
            w("k_tiles = (k_dim + MMA_TILER_MNK[2] - 1) // MMA_TILER_MNK[2]")
            if is_multicast:
                w("m_cl_groups = (m_clusters + MCAST_M - 1) // MCAST_M")
                w("n_cl_groups = (n_tiles + MCAST_N - 1) // MCAST_N")
                w("total_clusters = m_cl_groups * n_cl_groups * l_dim")
            else:
                w("total_clusters = m_clusters * n_tiles * l_dim")
            if l2_group_auto:
                from ...plan.core import l2_group_auto_dsl_lines
                for ln in l2_group_auto_dsl_lines(
                    fast=raster_fast,
                    elem_bytes=max(1, a_t.vtype.dtype.width // 8),
                    out_bytes=(c_t.vtype.dtype.width // 8) if c_t is not None else (max(1, ref_t.vtype.dtype.width // 8) if ref_t is not None else 4),
                    bm=mma_m * mcast_m,
                    bn=mma_n * mcast_n,
                    l2_bytes=l2_bytes,
                ):
                    w(ln)
            if use_clc:
                w("tile_sched_params = TileGrid(")
                if is_multicast:
                    w("    (m_clusters * CTA_GROUP_N, n_tiles, l_dim),")
                else:
                    w("    (m_clusters * CLUSTER_MNK[0], n_tiles * CLUSTER_MNK[1], l_dim),")
                w("    CLUSTER_MNK,")
                w("    1,")
                w("    RASTER_FAST_M,")
                w(")")
                w("grid_xyz = tile_sched_params.launch_grid()")
            else:
                div_sym = "CLUSTER_CTAS" if is_multicast else "CTA_GROUP_N"
                if ctas_per_sm > 1:
                    w(f"avail_clusters = (max_active_clusters * CTAS_PER_SM) // {div_sym}")
                else:
                    w(f"avail_clusters = max_active_clusters // {div_sym}")
                w("active_clusters = total_clusters if total_clusters < avail_clusters else avail_clusters")
                w("if active_clusters < 1:")
                with w.block():
                    w("active_clusters = cutlass.Int32(1)")
                w("grid_xyz = (active_clusters * CLUSTER_MNK[0], CLUSTER_MNK[1], 1)")
            w("")
            w("@cute.struct")
            w("class SmemLayout:")
            with w.block():
                if is_sm103_k96:
                    w("ab_mbar: cute.struct.MemRange[cutlass.Int64, AB_STAGES * 2]")
                    w("sf_mbar: cute.struct.MemRange[cutlass.Int64, SF_STAGES * 2]")
                elif split_ab:
                    w("a_mbar: cute.struct.MemRange[cutlass.Int64, AB_STAGES * 2]")
                    w("b_mbar: cute.struct.MemRange[cutlass.Int64, AB_STAGES * 2]")
                else:
                    w("ab_mbar: cute.struct.MemRange[cutlass.Int64, AB_STAGES * 2]")
                w("acc_mbar: cute.struct.MemRange[cutlass.Int64, ACC_STAGES * 2]")
                if use_clc:
                    w("clc_mbar: cute.struct.MemRange[cutlass.Int64, CLC_STAGES * 2]")
                    w("clc_resp: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, CLC_STAGES * 4], 16]")
                w("tmem_dealloc_mbar: cute.struct.MemRange[cutlass.Int64, 1]")
                w("tmem_ptr_slot: cute.struct.MemRange[cutlass.Int32, 1]")
                w(f"sA: cute.struct.Align[cute.struct.MemRange[{a_smem_dt}, cute.cosize(a_smem_staged.outer)], 128]")
                w(f"sB: cute.struct.Align[cute.struct.MemRange[{b_smem_dt}, cute.cosize(b_smem_staged.outer)], 128]")
                if is_blockscaled:
                    w("sSFA: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfa_smem_staged)], 128]")
                    w("sSFB: cute.struct.Align[cute.struct.MemRange[self.sf_dtype, cute.cosize(sfb_smem_staged)], 128]")
                _emit_epi_smem_fields(w, epi_ctx)
            w("smem_bytes = SmemLayout.size_in_bytes()")
            w("")
            extra_call_args = (
                [nm for nm, _ in scalar_epi_tensors]
                + [nm for nm, _ in epi_1d_tensors]
                + pick_extra_indices
                + [x for nm, _ in tma_epi_tensors for x in (f"tma_atom_epi_{nm}", f"tma_tensor_epi_{nm}", f"r_smem_staged_{nm}", f"tx_bytes_epi_{nm}")]
                + (
                    [x for nm, _ in epi_paired_inputs for x in (f"tma_atom_ep_in_{nm}", f"tma_tensor_ep_in_{nm}", f"ep_in_smem_staged_{nm}", f"tx_bytes_ep_in_{nm}")]
                    if use_expand_pair_tma else [nm for nm, _ in epi_paired_inputs]
                )
                + [nm for nm, _ in epi_scalars]
                + [t.dest for t, _ in taps]
                + (
                    [x for cq, _cgv, _sgv, _qfmt in compact_quant_specs for x in (f"tma_atom_cq_{cq.out_codes}", f"tma_tensor_cq_{cq.out_codes}", f"cq_smem_staged_{cq.out_codes}", cq.out_scales)]
                    if use_compact_pair_tma else [
                        x for q in quants for x in (
                            (f"tma_atom_q_{q.out_codes}", f"tma_tensor_q_{q.out_codes}", f"q_smem_staged_{q.out_codes}", q.out_scales)
                            if q.out_codes in tma_quant_names else (q.out_codes, q.out_scales)
                        )
                    ]
                )
                + [b.out for b in all_blockreds]
                + [pk.out for pk in picks]
                + [x for es, _egv in extra_tma_stores for x in (f"tma_atom_c_{es.dest}", f"tma_tensor_c_{es.dest}")]
                + [es.dest for es, _egv in extra_direct_stores]
                + (
                    [x for ps in pair_stores for x in (f"tma_atom_ep_out_{ps.dest}", f"tma_tensor_ep_out_{ps.dest}", f"ep_out_smem_staged_{ps.dest}")]
                    if use_expand_pair_tma else (
                        [x for ps in pair_stores for x in (f"tma_atom_cp_{ps.dest}", f"tma_tensor_cp_{ps.dest}", f"cp_smem_staged_{ps.dest}")]
                        if use_compact_pair_tma else [ps.dest for ps in pair_stores]
                    )
                )
                + [cb.out for cb in bcolsum_ops]
            )
            tx_call_args = (
                ["tx_bytes_ab", "tx_bytes_sf"]
                if is_sm103_k96
                else (["tx_bytes_a", "tx_bytes_b"] if split_ab else ["tx_bytes"])
            )
            sched_call_args = (
                (["tile_sched_params"] if use_clc else ["active_clusters"])
                + (["l2_group_rt"] if l2_group_auto else [])
            )
            c_call_args = (
                ["tma_atom_c", "tma_tensor_c", "a_smem_staged", "b_smem_staged", "c_smem_staged"]
                if use_tma_store else (
                    [c_t.vid, "a_smem_staged", "b_smem_staged"]
                    if c_t is not None else ["a_smem_staged", "b_smem_staged"]
                )
            )
            bs_call_args = (
                ["tma_atom_sfa", "tma_tensor_sfa", "tma_atom_sfb", "tma_tensor_sfb",
                 "sfa_smem_staged", "sfb_smem_staged", "cta_layout_sfb_vmnk"]
                if is_sm103_k96
                else (
                    ["tiled_mma_sfb", "tma_atom_sfa", "tma_tensor_sfa", "tma_atom_sfb", "tma_tensor_sfb",
                     "sfa_smem_staged", "sfb_smem_staged", "cta_layout_sfb_vmnk"]
                    if is_blockscaled else []
                )
            )
            k_call = (
                ["tiled_mma", "tma_atom_a", "tma_tensor_a", "tma_atom_b", "tma_tensor_b"]
                + c_call_args
                + ["cta_layout_vmnk"]
                + bs_call_args
                + tx_call_args
                + ["SmemLayout", "m_dim", "n_dim", "l_dim", "m_clusters", "n_tiles", "k_tiles", "total_clusters"]
                + sched_call_args
                + extra_call_args
            )
            pdl_kw = ", use_pdl=True" if spec.use_pdl else ""
            fb_kw = ", fallback_cluster=FALLBACK_CLUSTER_MNK" if fallback_cluster_raw is not None else ""
            w(f"self.kernel({', '.join(k_call)}).launch(")
            w(f"    grid=grid_xyz, block=[THREADS_PER_CTA, 1, 1], cluster=CLUSTER_MNK, smem=smem_bytes, stream=stream{pdl_kw}{fb_kw},")
            w(")")
        w("")

        extra_dev_params = (
            [f"{nm}: cute.Tensor" for nm, _ in scalar_epi_tensors]
            + [f"{nm}: cute.Tensor" for nm, _ in epi_1d_tensors]
            + [f"{nm}: cute.Tensor" for nm in pick_extra_indices]
            + [x for nm, _ in tma_epi_tensors for x in (f"tma_atom_epi_{nm}: cute.CopyAtom", f"tma_tensor_epi_{nm}: cute.Tensor", f"r_smem_staged_{nm}: cute.ComposedLayout", f"tx_bytes_epi_{nm}: cutlass.Constexpr")]
            + (
                [x for nm, _ in epi_paired_inputs for x in (f"tma_atom_ep_in_{nm}: cute.CopyAtom", f"tma_tensor_ep_in_{nm}: cute.Tensor", f"ep_in_smem_staged_{nm}: cute.ComposedLayout", f"tx_bytes_ep_in_{nm}: cutlass.Constexpr")]
                if use_expand_pair_tma else [f"{nm}: cute.Tensor" for nm, _ in epi_paired_inputs]
            )
            + [
                f"{nm}: cute.Tensor" if gv.kind == "dscalar" else f"{nm}: cutlass.{gv.vtype.dtype.cutlass}"
                for nm, gv in epi_scalars
            ]
            + [f"{t.dest}: cute.Tensor" for t, _ in taps]
            + (
                [x for cq, _cgv, _sgv, _qfmt in compact_quant_specs for x in (f"tma_atom_cq_{cq.out_codes}: cute.CopyAtom", f"tma_tensor_cq_{cq.out_codes}: cute.Tensor", f"cq_smem_staged_{cq.out_codes}: cute.ComposedLayout", f"mSFD_{cq.out_scales}: cute.Tensor")]
                if use_compact_pair_tma else [
                    x for q in quants for x in (
                        (f"tma_atom_q_{q.out_codes}: cute.CopyAtom", f"tma_tensor_q_{q.out_codes}: cute.Tensor", f"q_smem_staged_{q.out_codes}: cute.ComposedLayout", f"mSFD_{q.out_scales}: cute.Tensor")
                        if q.out_codes in tma_quant_names else (f"mQ_{q.out_codes}: cute.Tensor", f"mSFD_{q.out_scales}: cute.Tensor")
                    )
                ]
            )
            + [f"mR_{b.out}: cute.Tensor" for b in all_blockreds]
            + [f"mP_{pk.out}: cute.Tensor" for pk in picks]
            + [x for es, _egv in extra_tma_stores for x in (f"tma_atom_c_{es.dest}: cute.CopyAtom", f"mC_tma_{es.dest}: cute.Tensor")]
            + [f"mC_dir_{es.dest}: cute.Tensor" for es, _egv in extra_direct_stores]
            + (
                [x for ps in pair_stores for x in (f"tma_atom_ep_out_{ps.dest}: cute.CopyAtom", f"tma_tensor_ep_out_{ps.dest}: cute.Tensor", f"ep_out_smem_staged_{ps.dest}: cute.ComposedLayout")]
                if use_expand_pair_tma else (
                    [x for ps in pair_stores for x in (f"tma_atom_cp_{ps.dest}: cute.CopyAtom", f"tma_tensor_cp_{ps.dest}: cute.Tensor", f"cp_smem_staged_{ps.dest}: cute.ComposedLayout")]
                    if use_compact_pair_tma else [f"mP_pair_{ps.dest}: cute.Tensor" for ps in pair_stores]
                )
            )
            + [f"mCR_{cb.out}: cute.Tensor" for cb in bcolsum_ops]
        )
        tx_dev_params = (
            ["tx_bytes_ab: cutlass.Constexpr[int]", "tx_bytes_sf: cutlass.Constexpr[int]"]
            if is_sm103_k96
            else (
                ["tx_bytes_a: cutlass.Constexpr", "tx_bytes_b: cutlass.Constexpr"]
                if split_ab else ["tx_bytes: cutlass.Constexpr"]
            )
        )
        sched_dev_params = (
            (["tile_sched_params: TileGrid"]
             if use_clc else ["active_clusters: cutlass.Int32"])
            + (["l2_group_rt: cutlass.Int32"] if l2_group_auto else [])
        )
        c_dev_params = (
            ["tma_atom_c: cute.CopyAtom", "mC_tma: cute.Tensor",
             "a_smem_staged: cute.ComposedLayout", "b_smem_staged: cute.ComposedLayout", "c_smem_staged: cute.ComposedLayout"]
            if use_tma_store else (
                ["mC_tma: cute.Tensor", "a_smem_staged: cute.ComposedLayout", "b_smem_staged: cute.ComposedLayout"]
                if c_t is not None else
                ["a_smem_staged: cute.ComposedLayout", "b_smem_staged: cute.ComposedLayout"]
            )
        )
        bs_dev_params = (
            [
                "tma_atom_sfa: cute.CopyAtom", "mSFA_tma: cute.Tensor",
                "tma_atom_sfb: cute.CopyAtom", "mSFB_tma: cute.Tensor",
                "sfa_smem_staged: cute.Layout", "sfb_smem_staged: cute.Layout",
                "cta_layout_sfb_vmnk: cute.Layout",
            ]
            if is_sm103_k96
            else (
                [
                    "tiled_mma_sfb: cute.TiledMma",
                    "tma_atom_sfa: cute.CopyAtom", "mSFA_tma: cute.Tensor",
                    "tma_atom_sfb: cute.CopyAtom", "mSFB_tma: cute.Tensor",
                    "sfa_smem_staged: cute.Layout", "sfb_smem_staged: cute.Layout",
                    "cta_layout_sfb_vmnk: cute.Layout",
                ]
                if is_blockscaled else []
            )
        )
        k_params = (
            [
                "tiled_mma: cute.TiledMma",
                "tma_atom_a: cute.CopyAtom", "mA_tma: cute.Tensor",
                "tma_atom_b: cute.CopyAtom", "mB_tma: cute.Tensor",
            ]
            + c_dev_params
            + ["cta_layout_vmnk: cute.Layout"]
            + bs_dev_params
            + tx_dev_params
            + [
                "SmemLayout: cutlass.Constexpr",
                "m_dim: cutlass.Int32", "n_dim: cutlass.Int32", "l_dim: cutlass.Int32",
                "m_clusters: cutlass.Int32", "n_tiles: cutlass.Int32", "k_tiles: cutlass.Int32",
                "total_clusters: cutlass.Int32",
            ]
            + sched_dev_params
            + extra_dev_params
        )
        w("@cute.kernel")
        w(f"def kernel(self, {', '.join(k_params)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, _, _ = cute.arch.block_idx()")
            w("warp_id = cute.arch.warp_idx()")
            w("warp_id = cute.arch.make_warp_uniform(warp_id)")
            if is_multicast:
                w("cta_rank = cute.arch.block_idx_in_cluster()")
                w("cta_coord_vmnk = cta_layout_vmnk.get_hier_coord(cta_rank)")
                w("cta_v = cta_rank % CTA_GROUP_N")
                w("cta_m_peer = (cta_rank // CTA_GROUP_N) % MCAST_M")
                w("cta_n_peer = cta_rank // (CTA_GROUP_N * MCAST_M)")
                w("is_leader = (cta_v == 0)")
                w("is_cluster_leader = (cta_rank == 0)")
            else:
                w("cta_rank = cute.arch.block_idx_in_cluster() if USE_2CTA else cutlass.Int32(0)")
                w("is_leader = (cta_rank == 0)")
            if not use_clc:
                w("cluster_id0 = bidx // CLUSTER_MNK[0]")
            w("")
            # Prefetch TMA descriptors on loader role(s)
            if split_ab:
                w("if warp_id == TMA_A_WARP:")
                with w.block():
                    w("cpasync.prefetch_descriptor(tma_atom_a)")
                    if is_blockscaled:
                        w("cpasync.prefetch_descriptor(tma_atom_sfa)")
                w("if warp_id == TMA_B_WARP:")
                with w.block():
                    w("cpasync.prefetch_descriptor(tma_atom_b)")
                    if is_blockscaled:
                        w("cpasync.prefetch_descriptor(tma_atom_sfb)")
                    if use_tma_store:
                        w("cpasync.prefetch_descriptor(tma_atom_c)")
                        for es, _egv in extra_tma_stores:
                            w(f"cpasync.prefetch_descriptor(tma_atom_c_{es.dest})")
                    for en, _eg in tma_epi_tensors:
                        w(f"cpasync.prefetch_descriptor(tma_atom_epi_{en})")
                    for q, _cgv, _sgv, _qfmt in tma_quant_specs:
                        w(f"cpasync.prefetch_descriptor(tma_atom_q_{q.out_codes})")
                    if use_expand_pair_tma:
                        for en, _eg in epi_paired_inputs:
                            w(f"cpasync.prefetch_descriptor(tma_atom_ep_in_{en})")
                        for ps in pair_stores:
                            w(f"cpasync.prefetch_descriptor(tma_atom_ep_out_{ps.dest})")
                    if use_compact_pair_tma:
                        for ps in pair_stores:
                            w(f"cpasync.prefetch_descriptor(tma_atom_cp_{ps.dest})")
                        for cq, _cgv, _sgv, _qfmt in compact_quant_specs:
                            w(f"cpasync.prefetch_descriptor(tma_atom_cq_{cq.out_codes})")
            else:
                w("if warp_id == TMA_WARP:")
                with w.block():
                    w("cpasync.prefetch_descriptor(tma_atom_a)")
                    w("cpasync.prefetch_descriptor(tma_atom_b)")
                    if is_blockscaled:
                        w("cpasync.prefetch_descriptor(tma_atom_sfa)")
                        w("cpasync.prefetch_descriptor(tma_atom_sfb)")
                    if use_tma_store:
                        w("cpasync.prefetch_descriptor(tma_atom_c)")
                        for es, _egv in extra_tma_stores:
                            w(f"cpasync.prefetch_descriptor(tma_atom_c_{es.dest})")
                    for en, _eg in tma_epi_tensors:
                        w(f"cpasync.prefetch_descriptor(tma_atom_epi_{en})")
                    for q, _cgv, _sgv, _qfmt in tma_quant_specs:
                        w(f"cpasync.prefetch_descriptor(tma_atom_q_{q.out_codes})")
                    if use_expand_pair_tma:
                        for en, _eg in epi_paired_inputs:
                            w(f"cpasync.prefetch_descriptor(tma_atom_ep_in_{en})")
                        for ps in pair_stores:
                            w(f"cpasync.prefetch_descriptor(tma_atom_ep_out_{ps.dest})")
                    if use_compact_pair_tma:
                        for ps in pair_stores:
                            w(f"cpasync.prefetch_descriptor(tma_atom_cp_{ps.dest})")
                        for cq, _cgv, _sgv, _qfmt in compact_quant_specs:
                            w(f"cpasync.prefetch_descriptor(tma_atom_cq_{cq.out_codes})")
            w("")
            w("smem = cutlass_mem.SmemAllocator()")
            w("storage = smem.allocate(SmemLayout)")
            w("")
            # Initialize channels from spec.channels (honoring overrides directly so faulty specs change printed code)
            if is_sm103_k96:
                ch_ab = cmap["ab"]
                ch_sf = cmap["sf"]
                tx_ab_expr = str(ch_ab.tx_bytes_override) if ch_ab.tx_bytes_override is not None else "tx_bytes_ab"
                tx_sf_expr = str(ch_sf.tx_bytes_override) if ch_sf.tx_bytes_override is not None else "tx_bytes_sf"
                ab_cons_arr = (
                    ch_ab.consumer_arrivals_override
                    if ch_ab.consumer_arrivals_override is not None
                    else ch_ab.derived_consumer_arrivals(rmap)
                )
                sf_cons_arr = (
                    ch_sf.consumer_arrivals_override
                    if ch_sf.consumer_arrivals_override is not None
                    else ch_sf.derived_consumer_arrivals(rmap)
                )
                w("ab_pipe = pipeline.PipelineTmaUmma.create(")
                w("    num_stages=AB_STAGES,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {ab_cons_arr}),")
                w(f"    tx_count={tx_ab_expr},")
                w("    barrier_storage=storage.ab_mbar.data_ptr(),")
                w("    cta_layout_vmnk=cta_layout_vmnk,")
                w(")")
                w("sf_pipe = pipeline.PipelineTmaUmma.create(")
                w("    num_stages=SF_STAGES,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {sf_cons_arr}),")
                w(f"    tx_count={tx_sf_expr},")
                w("    barrier_storage=storage.sf_mbar.data_ptr(),")
                w("    cta_layout_vmnk=cta_layout_vmnk,")
                w(")")
            elif split_ab:
                ch_a, ch_b = cmap["a"], cmap["b"]
                tx_a_expr = str(ch_a.tx_bytes_override) if ch_a.tx_bytes_override is not None else "tx_bytes_a"
                tx_b_expr = str(ch_b.tx_bytes_override) if ch_b.tx_bytes_override is not None else "tx_bytes_b"
                a_cons_arr = (
                    ch_a.consumer_arrivals_override
                    if ch_a.consumer_arrivals_override is not None
                    else ch_a.derived_consumer_arrivals(rmap)
                )
                b_cons_arr = (
                    ch_b.consumer_arrivals_override
                    if ch_b.consumer_arrivals_override is not None
                    else ch_b.derived_consumer_arrivals(rmap)
                )
                w("a_pipe = pipeline.PipelineTmaUmma.create(")
                w("    num_stages=AB_STAGES,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {a_cons_arr}),")
                w(f"    tx_count={tx_a_expr},")
                w("    barrier_storage=storage.a_mbar.data_ptr(),")
                w("    cta_layout_vmnk=cta_layout_vmnk,")
                if is_multicast:
                    w("    mcast_mode_mn=(1, 0),")
                w(")")
                w("b_pipe = pipeline.PipelineTmaUmma.create(")
                w("    num_stages=AB_STAGES,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {b_cons_arr}),")
                w(f"    tx_count={tx_b_expr},")
                w("    barrier_storage=storage.b_mbar.data_ptr(),")
                w("    cta_layout_vmnk=cta_layout_vmnk,")
                if is_multicast:
                    w("    mcast_mode_mn=(0, 1),")
                w(")")
            else:
                ch_ab = cmap["ab"]
                tx_ab_expr = str(ch_ab.tx_bytes_override) if ch_ab.tx_bytes_override is not None else "tx_bytes"
                ab_cons_arr = (
                    ch_ab.consumer_arrivals_override
                    if ch_ab.consumer_arrivals_override is not None
                    else ch_ab.derived_consumer_arrivals(rmap)
                )
                w("ab_pipe = pipeline.PipelineTmaUmma.create(")
                w("    num_stages=AB_STAGES,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {ab_cons_arr}),")
                w(f"    tx_count={tx_ab_expr},")
                w("    barrier_storage=storage.ab_mbar.data_ptr(),")
                w("    cta_layout_vmnk=cta_layout_vmnk,")
                w(")")
            ch_acc = cmap["acc"]
            acc_cons_arr = (
                ch_acc.consumer_arrivals_override
                if ch_acc.consumer_arrivals_override is not None
                else ch_acc.derived_consumer_arrivals(rmap)
            )
            w("acc_pipe = pipeline.PipelineUmmaAsync.create(")
            w("    num_stages=ACC_STAGES,")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {acc_cons_arr}),")
            w("    barrier_storage=storage.acc_mbar.data_ptr(),")
            w("    cta_layout_vmnk=cta_layout_vmnk,")
            w(")")
            if use_clc:
                # Exact thread count arriving on clc_pipe empty barrier: every consumer role (accounting for cta_scope)
                # plus the leader scheduler warp itself (which waits & releases clc_self to decode is_valid_tile).
                clc_cons_threads = (
                    sum(
                        rmap[cn].threads * (cluster_ctas if rmap[cn].cta_scope == "all" else (mcast_m * mcast_n))
                        for cn in cmap["clc"].consumer_roles
                    )
                    + rmap["scheduler"].threads
                )
                w("clc_pipe = pipeline.PipelineClcFetchAsync.create(")
                w("    num_stages=CLC_STAGES,")
                w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
                w(f"    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {clc_cons_threads}),")
                w("    tx_count=16,")
                w("    barrier_storage=storage.clc_mbar.data_ptr(),")
                w("    cta_layout_vmnk=cta_layout_vmnk,")
                w(")")
            w("")
            w("tmem = cutlass_mem.TmemAllocator(")
            w("    storage.tmem_ptr_slot.data_ptr(),")
            w("    barrier_for_retrieve=self.tmem_barrier,")
            w("    allocator_warp_id=MMA_WARP,")
            w("    is_two_cta=USE_2CTA,")
            w("    two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.data_ptr(),")
            w(")")
            for en, _eg in tma_epi_tensors:
                w(f"epi_in_full_ptr_{en} = storage.epi_in_mbar_{en}.data_ptr()")
                w(f"epi_in_empty_ptr_{en} = storage.epi_in_mbar_{en}.data_ptr() + 2")
            if use_expand_pair_tma:
                for en, _eg in epi_paired_inputs:
                    w(f"ep_in_full_ptr_{en} = storage.ep_in_mbar_{en}.data_ptr()")
                    w(f"ep_in_empty_ptr_{en} = storage.ep_in_mbar_{en}.data_ptr() + 2")
            if tma_epi_tensors or use_expand_pair_tma:
                w("if warp_id == 0:")
                with w.block():
                    w("with cute.arch.elect_one():")
                    with w.block():
                        for en, _eg in tma_epi_tensors:
                            w(f"cute.arch.mbarrier_init(epi_in_full_ptr_{en} + 0, 1)")
                            w(f"cute.arch.mbarrier_init(epi_in_full_ptr_{en} + 1, 1)")
                            w(f"cute.arch.mbarrier_init(epi_in_empty_ptr_{en} + 0, {epi_role.threads})")
                            w(f"cute.arch.mbarrier_init(epi_in_empty_ptr_{en} + 1, {epi_role.threads})")
                        if use_expand_pair_tma:
                            for en, _eg in epi_paired_inputs:
                                w(f"cute.arch.mbarrier_init(ep_in_full_ptr_{en} + 0, 1)")
                                w(f"cute.arch.mbarrier_init(ep_in_full_ptr_{en} + 1, 1)")
                                w(f"cute.arch.mbarrier_init(ep_in_empty_ptr_{en} + 0, {epi_role.threads})")
                                w(f"cute.arch.mbarrier_init(ep_in_empty_ptr_{en} + 1, {epi_role.threads})")
                w("cute.arch.mbarrier_init_fence()")
            w("if IS_CLUSTERED:" if is_multicast else "if USE_2CTA:")
            with w.block():
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
            w("else:")
            with w.block():
                w("cute.arch.sync_threads()")
            w("")
            w("sA = storage.sA.get_tensor(a_smem_staged.outer, swizzle=a_smem_staged.inner)")
            w("sB = storage.sB.get_tensor(b_smem_staged.outer, swizzle=b_smem_staged.inner)")
            if is_sm103_k96:
                w("sSFA = storage.sSFA.get_tensor(sfa_smem_staged)")
                w("sSFB = storage.sSFB.get_tensor(sfb_smem_staged)")
                w("sfa_tma_staged = cute.make_layout(((8, 4, 4), (16, 4, 3), SF_STAGES), stride=((16, 128, 4), (0, 1, 512), 1536))")
                if mma_n == 256:
                    w("sfb_tma_staged = cute.make_layout(((32, 4, 2), (16, 4, 3), SF_STAGES), stride=((16, 4, 1536), (0, 1, 512), 3072))")
                else:
                    w("sfb_tma_staged = cute.make_layout(((8, 4, 4), (16, 4, 3), SF_STAGES), stride=((16, 128, 4), (0, 1, 512), 1536))")
                w("sSFA_tma = storage.sSFA.get_tensor(sfa_tma_staged)")
                w("sSFB_tma = storage.sSFB.get_tensor(sfb_tma_staged)")
            elif is_blockscaled:
                w("sSFA = storage.sSFA.get_tensor(sfa_smem_staged)")
                w("sSFB = storage.sSFB.get_tensor(sfb_smem_staged)")
            _emit_epi_smem_tensors(w, epi_ctx)
            if use_clc:
                w("clc_resp_ptr = storage.clc_resp.data_ptr()")
                w("tile_sched = TileScheduler.create(")
                w("    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), clc_resp_ptr,")
                w(")")
            w("")
            if is_sm103_k96:
                w("sw128 = cute.make_swizzle(3, 4, 3)")
                w("a_4d_3 = cute.make_layout(((CTA_TILE_MNK[0], 256), 1, 1, 3), stride=((256, 1), 0, 0, CTA_TILE_MNK[0] * 256))")
                w("a_outer8 = cute.make_layout(((CTA_TILE_MNK[0], 96), 1, 8), stride=((1, CTA_TILE_MNK[0]), 0, CTA_TILE_MNK[0] * 96))")
                w("a_comp8 = cute.make_composed_layout(a_4d_3, 0, a_outer8)")
                w("b_4d_3 = cute.make_layout(((B_ROWS, 256), 1, 1, 3), stride=((256, 1), 0, 0, B_ROWS * 256))")
                w("b_outer8 = cute.make_layout(((B_ROWS, 96), 1, 8), stride=((1, B_ROWS), 0, B_ROWS * 96))")
                w("b_comp8 = cute.make_composed_layout(b_4d_3, 0, b_outer8)")
                w("sA_ptr0 = cute.make_ptr(self.a_dtype, storage.sA.data_ptr().toint(), cutlass.AddressSpace.smem, assumed_align=128)")
                w("sA_h0 = cute.make_tensor(cute.recast_ptr(sA_ptr0, sw128, dtype=self.a_dtype), a_comp8)")
                w("sB_ptr0 = cute.make_ptr(self.b_dtype, storage.sB.data_ptr().toint(), cutlass.AddressSpace.smem, assumed_align=128)")
                w("sB_h0 = cute.make_tensor(cute.recast_ptr(sB_ptr0, sw128, dtype=self.b_dtype), b_comp8)")
                if ab_stages == 6:
                    w("sA_h1 = cute.make_tensor(cute.recast_ptr(sA_ptr0 + (3 * CTA_TILE_MNK[0] * 256), sw128, dtype=self.a_dtype), a_comp8)")
                    w("sB_h1 = cute.make_tensor(cute.recast_ptr(sB_ptr0 + (3 * B_ROWS * 256), sw128, dtype=self.b_dtype), b_comp8)")
                w("acc_shape = tiled_mma.partition_shape_C((MMA_TILER_MNK[0], MMA_TILER_MNK[1]))")
                w("tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, ACC_STAGES))")
                w("")
                w("gA_all = cute.local_tile(mA_tma, (CTA_TILE_MNK[0], 256), (None, None, None))")
                w("gB_all = cute.local_tile(mB_tma, (B_ROWS, 256), (None, None, None))")
                if c_t is not None:
                    w("gC_all = cute.local_tile(mC_tma, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None, None))")
                    for es, _egv in extra_tma_stores:
                        w(f"gC_all_{es.dest} = cute.local_tile(mC_tma_{es.dest}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None, None))")
                w("tAsA, tAgA_all = cpasync.tma_partition(tma_atom_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA, 0, 2), cute.group_modes(gA_all, 0, 2))")
                w("tBsB, tBgB_all = cpasync.tma_partition(tma_atom_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB, 0, 2), cute.group_modes(gB_all, 0, 2))")
                w("gSFA_all = cute.local_tile(mSFA_tma, (CTA_TILE_MNK[0], 192), (None, None, None))")
                w("gSFB_all = cute.local_tile(mSFB_tma, (CTA_TILE_MNK[1], 192), (None, None, None))")
                w("tAsSFA, tAgSFA_all = cpasync.tma_partition(tma_atom_sfa, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sSFA_tma, 0, 2), cute.group_modes(gSFA_all, 0, 2))")
                w("tAsSFA = cute.filter_zeros(tAsSFA)")
                w("tAgSFA_all = cute.filter_zeros(tAgSFA_all)")
                if mcast_sfb:
                    w("cta_coord_sfb = cta_layout_sfb_vmnk.get_hier_coord(cta_rank)")
                    w("sfb_mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_sfb_vmnk, cta_coord_sfb, mcast_mode=1)")
                    w("tBsSFB, tBgSFB_all = cpasync.tma_partition(tma_atom_sfb, cta_coord_sfb[1], cute.make_layout(cute.size(cta_layout_sfb_vmnk, mode=[1])), cute.group_modes(sSFB_tma, 0, 2), cute.group_modes(gSFB_all, 0, 2))")
                else:
                    w("tBsSFB, tBgSFB_all = cpasync.tma_partition(tma_atom_sfb, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sSFB_tma, 0, 2), cute.group_modes(gSFB_all, 0, 2))")
                w("tBsSFB = cute.filter_zeros(tBsSFB)")
                w("tBgSFB_all = cute.filter_zeros(tBgSFB_all)")
                w("")
                w("tmem.allocate(TMEM_COLS)")
                w("tmem.relinquish_alloc_permit()")
                w("tmem.wait_for_alloc()")
                w("tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)")
                w("tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)")
                w("sfa_smem_one_k = cute.slice_(sfa_smem_staged, (None, None, None, 0))")
                w("sfb_smem_one_k = cute.slice_(sfb_smem_staged, (None, None, None, 0))")
                w("sfa_tmem_layout = bsl.make_tmem_layout_sfa(tiled_mma, MMA_TILER_MNK, SF_VEC, sfa_smem_one_k)")
                w("sfb_tmem_layout = bsl.make_tmem_layout_sfb(tiled_mma, MMA_TILER_MNK, SF_VEC, sfb_smem_one_k)")
                w("cp_s2t_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)")
                w("tCtSFA_0 = cute.make_tensor(cute.recast_ptr(tmem_ptr + SFA_TMEM_OFFSET, dtype=self.sf_dtype), sfa_tmem_layout)")
                w("tCtSFB_0 = cute.make_tensor(cute.recast_ptr(tmem_ptr + SFB_TMEM_OFFSET, dtype=self.sf_dtype), sfb_tmem_layout)")
                w("tiled_s2t_sfa = tcgen05.make_s2t_copy(cp_s2t_atom, cute.filter_zeros(tCtSFA_0))")
                w("tiled_s2t_sfb = tcgen05.make_s2t_copy(cp_s2t_atom, cute.filter_zeros(tCtSFB_0))")
                w("thr_s2t_sfa = tiled_s2t_sfa.get_slice(0)")
                w("thr_s2t_sfb = tiled_s2t_sfb.get_slice(0)")
                w("tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t_sfa, thr_s2t_sfa.partition_S(cute.filter_zeros(sSFA)))")
                w("tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t_sfb, thr_s2t_sfb.partition_S(cute.filter_zeros(sSFB)))")
                for _slot in range(4):
                    w(f"tmem_sfa_s{_slot} = cute.recast_ptr(tmem_ptr + (SFA_TMEM_OFFSET + {_slot} * SFA_SLOT_COLS), dtype=self.sf_dtype)")
                    w(f"tmem_sfb_s{_slot} = cute.recast_ptr(tmem_ptr + (SFB_TMEM_OFFSET + {_slot} * SFB_SLOT_COLS), dtype=self.sf_dtype)")
                    w(f"tCtSFA_s2t_s{_slot} = thr_s2t_sfa.partition_D(cute.filter_zeros(cute.make_tensor(tmem_sfa_s{_slot}, sfa_tmem_layout)))")
                    w(f"tCtSFB_s2t_s{_slot} = thr_s2t_sfb.partition_D(cute.filter_zeros(cute.make_tensor(tmem_sfb_s{_slot}, sfb_tmem_layout)))")
                w("sfa_k_lay = cute.slice_(sfa_tmem_layout, (None, None, 0))")
                w("sfb_k_lay = cute.slice_(sfb_tmem_layout, (None, None, 0))")
            else:
                w("thr_mma = tiled_mma.get_slice(cta_v)" if is_multicast else "thr_mma = tiled_mma.get_slice(cta_rank)")
                w("tCrA = tiled_mma.make_fragment_A(sA)")
                w("tCrB = tiled_mma.make_fragment_B(sB)")
                w("acc_shape = tiled_mma.partition_shape_C((MMA_TILER_MNK[0], MMA_TILER_MNK[1]))")
                w("tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, ACC_STAGES))")
                w("")
                w("gA_all = cute.local_tile(mA_tma, (MMA_TILER_MNK[0], MMA_TILER_MNK[2]), (None, None, None))")
                w("gB_all = cute.local_tile(mB_tma, (MMA_TILER_MNK[1], MMA_TILER_MNK[2]), (None, None, None))")
                if c_t is not None:
                    w("gC_all = cute.local_tile(mC_tma, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None, None))")
                    for es, _egv in extra_tma_stores:
                        w(f"gC_all_{es.dest} = cute.local_tile(mC_tma_{es.dest}, (CTA_TILE_MNK[0], CTA_TILE_MNK[1]), (None, None, None))")
                w("tCgA = thr_mma.partition_A(gA_all)")
                w("tCgB = thr_mma.partition_B(gB_all)")
                if mcast_a:
                    w("a_mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_coord_vmnk, mcast_mode=2)")
                    w("tAsA, tAgA_all = cpasync.tma_partition(tma_atom_a, cta_n_peer, cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))")
                else:
                    w("tAsA, tAgA_all = cpasync.tma_partition(tma_atom_a, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3))")
                if mcast_b:
                    w("b_mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_vmnk, cta_coord_vmnk, mcast_mode=1)")
                    w("tBsB, tBgB_all = cpasync.tma_partition(tma_atom_b, cta_m_peer, cute.make_layout(cute.size(cta_layout_vmnk, mode=[1])), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))")
                else:
                    w("tBsB, tBgB_all = cpasync.tma_partition(tma_atom_b, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3))")
                if is_blockscaled:
                    w("thr_mma_sfb = tiled_mma_sfb.get_slice(cutlass.Int32(0))")
                    w("gSFA_all = cute.local_tile(mSFA_tma, (MMA_TILER_MNK[0], MMA_TILER_MNK[2]), (None, None, None))")
                    w("gSFB_all = cute.local_tile(mSFB_tma, (CTA_TILE_MNK[1], MMA_TILER_MNK[2]), (None, None, None))")
                    w("tCgSFA = thr_mma.partition_A(gSFA_all)")
                    w("tCgSFB = thr_mma_sfb.partition_B(gSFB_all)")
                    if mcast_a:
                        w("sfa_mcast_mask = a_mcast_mask")
                        w("tAsSFA, tAgSFA_all = cpasync.tma_partition(tma_atom_sfa, cta_n_peer, cute.make_layout(cute.size(cta_layout_vmnk, mode=[2])), cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3))")
                    else:
                        w("tAsSFA, tAgSFA_all = cpasync.tma_partition(tma_atom_sfa, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3))")
                    w("tAsSFA = cute.filter_zeros(tAsSFA)")
                    w("tAgSFA_all = cute.filter_zeros(tAgSFA_all)")
                    if mcast_sfb:
                        w("cta_coord_sfb = cta_layout_sfb_vmnk.get_hier_coord(cta_rank)")
                        w("sfb_mcast_mask = cpasync.create_tma_multicast_mask(cta_layout_sfb_vmnk, cta_coord_sfb, mcast_mode=1)")
                        w("tBsSFB, tBgSFB_all = cpasync.tma_partition(tma_atom_sfb, cta_coord_sfb[1], cute.make_layout(cute.size(cta_layout_sfb_vmnk, mode=[1])), cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3))")
                    else:
                        w("tBsSFB, tBgSFB_all = cpasync.tma_partition(tma_atom_sfb, cutlass.Int32(0), cute.make_layout(1), cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3))")
                    w("tBsSFB = cute.filter_zeros(tBsSFB)")
                    w("tBgSFB_all = cute.filter_zeros(tBgSFB_all)")
                w("")
                w("tmem.allocate(TMEM_COLS)")
                w("tmem.relinquish_alloc_permit()")
                w("tmem.wait_for_alloc()")
                w("tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)")
                w("tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)")
                if is_blockscaled:
                    w("sfa_smem_one_k = cute.slice_(sfa_smem_staged, (None, None, None, 0))")
                    w("sfb_smem_one_k = cute.slice_(sfb_smem_staged, (None, None, None, 0))")
                    w("sfa_tmem_layout = bsl.make_tmem_layout_sfa(tiled_mma, MMA_TILER_MNK, SF_VEC, sfa_smem_one_k)")
                    w("sfb_tmem_layout = bsl.make_tmem_layout_sfb(tiled_mma_sfb, CTA_TILE_MNK, SF_VEC, sfb_smem_one_k)")
                    w("tmem_sfa_ptr = cute.recast_ptr(tmem_ptr + SFA_TMEM_OFFSET, dtype=self.sf_dtype)")
                    w("tmem_sfb_ptr = cute.recast_ptr(tmem_ptr + SFB_TMEM_OFFSET, dtype=self.sf_dtype)")
                    w("tCtSFA = cute.make_tensor(tmem_sfa_ptr, sfa_tmem_layout)")
                    w("tCtSFB = cute.make_tensor(tmem_sfb_ptr, sfb_tmem_layout)")
                    w("cp_s2t_atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)")
                    w("tiled_s2t_sfa = tcgen05.make_s2t_copy(cp_s2t_atom, cute.filter_zeros(tCtSFA))")
                    w("tiled_s2t_sfb = tcgen05.make_s2t_copy(cp_s2t_atom, cute.filter_zeros(tCtSFB))")
                    w("thr_s2t_sfa = tiled_s2t_sfa.get_slice(0)")
                    w("thr_s2t_sfb = tiled_s2t_sfb.get_slice(0)")
                    w("tCsSFA_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t_sfa, thr_s2t_sfa.partition_S(cute.filter_zeros(sSFA)))")
                    w("tCtSFA_s2t = thr_s2t_sfa.partition_D(cute.filter_zeros(tCtSFA))")
                    w("tCsSFB_s2t = tcgen05.get_s2t_smem_desc_tensor(tiled_s2t_sfb, thr_s2t_sfb.partition_S(cute.filter_zeros(sSFB)))")
                    w("tCtSFB_s2t = thr_s2t_sfb.partition_D(cute.filter_zeros(tCtSFB))")
            if spec.use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w("")

            # ---- Model-printed role bodies: every role printed directly from spec.schedules
            def _emit_tile_loop_open(w: W, need_coords: bool) -> None:
                if use_clc:
                    w("clc_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, CLC_STAGES)")
                    w("work_tile = tile_sched.first_tile()")
                    w("while work_tile.valid:")
                else:
                    w("cid = cluster_id0")
                    w("while cid < total_clusters:")

            def _emit_tile_coords(w: W) -> None:
                if use_clc:
                    w("m_cl = work_tile.coord[0] // CTA_GROUP_N" if is_multicast else "m_cl = work_tile.coord[0] // CLUSTER_MNK[0]")
                    w("n_t = work_tile.coord[1]")
                    w("l_t = work_tile.coord[2]")
                elif is_multicast:
                    w("m_cl_groups = (m_clusters + MCAST_M - 1) // MCAST_M")
                    w("n_cl_groups = (n_tiles + MCAST_N - 1) // MCAST_N")
                    w("mn_tiles = m_cl_groups * n_cl_groups")
                    w("l_t = cid // mn_tiles")
                    w("rem = cid - l_t * mn_tiles")
                    if l2_group_auto or l2_group_size > 1:
                        g_sym = "l2_group_rt" if l2_group_auto else "L2_GROUP_SIZE"
                        if raster_fast == "M":
                            w(f"strip_tiles = m_cl_groups * {g_sym}")
                            w("strip_id = rem // strip_tiles")
                            w(f"n_base = strip_id * {g_sym}")
                            w("strip_w = n_cl_groups - n_base")
                            w(f"if strip_w > {g_sym}:")
                            with w.block():
                                w(f"strip_w = cutlass.Int32({g_sym})")
                            w("in_strip = rem - strip_id * strip_tiles")
                            w("m_grp = in_strip // strip_w")
                            w("n_grp = n_base + (in_strip - m_grp * strip_w)")
                        else:
                            w(f"strip_tiles = n_cl_groups * {g_sym}")
                            w("strip_id = rem // strip_tiles")
                            w(f"m_base = strip_id * {g_sym}")
                            w("strip_h = m_cl_groups - m_base")
                            w(f"if strip_h > {g_sym}:")
                            with w.block():
                                w(f"strip_h = cutlass.Int32({g_sym})")
                            w("in_strip = rem - strip_id * strip_tiles")
                            w("n_grp = in_strip // strip_h")
                            w("m_grp = m_base + (in_strip - n_grp * strip_h)")
                    else:
                        if raster_fast == "M":
                            w("n_grp = rem // m_cl_groups")
                            w("m_grp = rem - n_grp * m_cl_groups")
                        else:
                            w("m_grp = rem // n_cl_groups")
                            w("n_grp = rem - m_grp * n_cl_groups")
                    w("m_cl = m_grp * MCAST_M + cta_m_peer")
                    w("n_t = n_grp * MCAST_N + cta_n_peer")
                elif l2_group_auto or l2_group_size > 1:
                    w("mn_tiles = m_clusters * n_tiles")
                    w("l_t = cid // mn_tiles")
                    w("rem = cid - l_t * mn_tiles")
                    g_sym = "l2_group_rt" if l2_group_auto else "L2_GROUP_SIZE"
                    if raster_fast == "M":
                        # Strip of g_sym N-columns walking along M
                        w(f"strip_tiles = m_clusters * {g_sym}")
                        w("strip_id = rem // strip_tiles")
                        w(f"n_base = strip_id * {g_sym}")
                        w("strip_w = n_tiles - n_base")
                        w(f"if strip_w > {g_sym}:")
                        with w.block():
                            w(f"strip_w = cutlass.Int32({g_sym})")
                        w("in_strip = rem - strip_id * strip_tiles")
                        w("m_cl = in_strip // strip_w")
                        w("n_t = n_base + (in_strip - m_cl * strip_w)")
                    else:
                        # Strip of g_sym M-clusters walking along N (reuses B tiles across strip_h M-clusters)
                        w(f"strip_tiles = n_tiles * {g_sym}")
                        w("strip_id = rem // strip_tiles")
                        w(f"m_base = strip_id * {g_sym}")
                        w("strip_h = m_clusters - m_base")
                        w(f"if strip_h > {g_sym}:")
                        with w.block():
                            w(f"strip_h = cutlass.Int32({g_sym})")
                        w("in_strip = rem - strip_id * strip_tiles")
                        w("n_t = in_strip // strip_h")
                        w("m_cl = m_base + (in_strip - n_t * strip_h)")
                else:
                    w("mn_tiles = m_clusters * n_tiles")
                    w("l_t = cid // mn_tiles")
                    w("rem = cid - l_t * mn_tiles")
                    if raster_fast == "M":
                        w("n_t = rem // m_clusters")
                        w("m_cl = rem - n_t * m_clusters")
                    else:
                        w("m_cl = rem // n_tiles")
                        w("n_t = rem - m_cl * n_tiles")

            def _emit_split_k_bounds(w: W, *, need_start: bool) -> None:
                sk_n = "SPLIT_K" if split_k_static is not None else "l_dim"
                w(f"sk_base = k_tiles // {sk_n}")
                w(f"sk_rem = k_tiles - sk_base * {sk_n}")
                if need_start:
                    w("k_start = l_t * sk_base + cutlass.min(l_t, sk_rem)")
                w("k_len = sk_base + cutlass.select_(l_t < sk_rem, cutlass.Int32(1), cutlass.Int32(0))")

            def _emit_tile_loop_advance(w: W) -> None:
                if use_clc:
                    w("clc_pipe.consumer_wait(clc_cons)")
                    w("work_tile = tile_sched.tile_from_response(clc_resp_ptr)")
                    w("clc_pipe.consumer_release(clc_cons)")
                    w("clc_cons.advance()")
                else:
                    w("cid = cid + active_clusters")

            def _print_extra_step(w: W, st) -> None:
                """Print auxiliary schedule steps (named_barrier, pdl, extra clc_try_cancel)."""
                if st.op == "named_barrier" and st.target not in ("init", "exit"):
                    w(f"cute.arch.barrier()  # named_barrier:{st.target}")
                elif st.op == "pdl_wait":
                    w("cute.arch.griddepcontrol_wait()")
                elif st.op == "pdl_launch":
                    w("cute.arch.griddepcontrol_launch_dependents()")
                elif st.op == "clc_try_cancel":
                    w("tile_sched.request_next(mbar_clc)")

            def _print_role_schedule(w: W, rs) -> None:
                role = rmap[rs.role]
                if role.kind == "scheduler":
                    w("# ---- Role: CLC Scheduler Warp (leader CTA)")
                    w("if warp_id == SCHED_WARP and is_cluster_leader:" if is_multicast else "if warp_id == SCHED_WARP and is_leader:")
                    with w.block():
                        _emit_role_regs(w, role.regs)
                        w("clc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, CLC_STAGES)")
                        w("clc_self = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, CLC_STAGES)")
                        w("work_tile = tile_sched.first_tile()")
                        w("while work_tile.valid:")
                        with w.block():
                            for st in rs.per_tile:
                                if st.op == "acquire" and st.target == "clc":
                                    w("clc_pipe.producer_acquire(clc_prod)")
                                    w("mbar_clc = clc_pipe.producer_get_barrier(clc_prod)")
                                elif st.op == "clc_try_cancel":
                                    w("tile_sched.request_next(mbar_clc)")
                                elif st.op == "commit" and st.target == "clc":
                                    w("clc_pipe.consumer_wait(clc_self)")
                                    w("work_tile = tile_sched.tile_from_response(clc_resp_ptr)")
                                    w("clc_pipe.consumer_release(clc_self)")
                                    w("clc_prod.advance()")
                                    w("clc_self.advance()")
                                else:
                                    _print_extra_step(w, st)
                        for st in rs.tail:
                            if (st.op in ("named_barrier", "cluster_sync") and st.target in ("init", "exit", "done")) or st.op == "pdl_launch":
                                continue
                            _print_extra_step(w, st)
                        w("clc_pipe.producer_tail(clc_prod)")
                    w("")
                    return

                if role.kind == "load":
                    if is_sm103_k96:
                        w("# ---- Role 1: SM103 Ultra FP4 TMA Loader Warp (3x256 AB boxes + 4x192 SF chunks)")
                        w("if warp_id == TMA_WARP:")
                        with w.block():
                            _emit_role_regs(w, role.regs)
                            w("ab_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, AB_STAGES)")
                            w("sf_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, SF_STAGES)")
                            _emit_tile_loop_open(w, True)
                            with w.block():
                                _emit_tile_coords(w)
                                for st in rs.per_tile:
                                    if st.op in ("wait", "clc_wait_decode"):
                                        continue
                                    _print_extra_step(w, st)
                                l_in_expr = "cutlass.Int32(0)" if is_split_k else "l_t"
                                w("m_cta = m_cl * CTA_GROUP_N + cta_rank")
                                w("b_tile_idx = n_t * CTA_GROUP_N + cta_rank")
                                w(f"tAgA = tAgA_all[(None, m_cta, None, {l_in_expr})]")
                                w(f"tBgB = tBgB_all[(None, b_tile_idx, None, {l_in_expr})]")
                                w(f"tAgSFA = tAgSFA_all[(None, m_cta, None, {l_in_expr})]")
                                w(f"tBgSFB = tBgSFB_all[(None, n_t, None, {l_in_expr})]")
                                if is_split_k:
                                    _emit_split_k_bounds(w, need_start=True)
                                    w("for k_off in range(k_len):")
                                else:
                                    w("for ks in range(k_tiles):")
                                with w.block():
                                    if is_split_k:
                                        w("ks = k_start + k_off")

                                    def _emit_ab_box(box_i: int) -> None:
                                        w("ab_pipe.producer_acquire(ab_prod)")
                                        w("mbar_ab = ab_pipe.producer_get_barrier(ab_prod)")
                                        w(f"cute.copy(tma_atom_a, tAgA[(None, ks * 3 + {box_i})], tAsA[(None, ab_prod.index)], tma_bar_ptr=mbar_ab)")
                                        w(f"cute.copy(tma_atom_b, tBgB[(None, ks * 3 + {box_i})], tBsB[(None, ab_prod.index)], tma_bar_ptr=mbar_ab)")
                                        w("ab_prod.advance()")

                                    def _emit_sf_chunk(sf_i: int) -> None:
                                        w("sf_pipe.producer_acquire(sf_prod)")
                                        w("mbar_sf = sf_pipe.producer_get_barrier(sf_prod)")
                                        w(f"cute.copy(tma_atom_sfa, tAgSFA[(None, ks * 4 + {sf_i})], tAsSFA[(None, sf_prod.index)], tma_bar_ptr=mbar_sf)")
                                        if mcast_sfb:
                                            w(f"cute.copy(tma_atom_sfb, tBgSFB[(None, ks * 4 + {sf_i})], tBsSFB[(None, sf_prod.index)], tma_bar_ptr=mbar_sf, mcast_mask=sfb_mcast_mask)")
                                        else:
                                            w(f"cute.copy(tma_atom_sfb, tBgSFB[(None, ks * 4 + {sf_i})], tBsSFB[(None, sf_prod.index)], tma_bar_ptr=mbar_sf)")
                                        w("sf_prod.advance()")

                                    # Deadlock-free order: (AB Box0, SF0) -> (AB Box1, SF1) -> (SF2) -> (AB Box2, SF3)
                                    _emit_ab_box(0)
                                    _emit_sf_chunk(0)
                                    _emit_ab_box(1)
                                    _emit_sf_chunk(1)
                                    _emit_sf_chunk(2)
                                    _emit_ab_box(2)
                                    _emit_sf_chunk(3)
                                _emit_tile_loop_advance(w)
                            for st in rs.tail:
                                if st.op == "tail_drain":
                                    w(f"{st.target}_pipe.producer_tail({st.target}_prod)")
                                elif (st.op in ("named_barrier", "cluster_sync") and st.target in ("init", "exit", "done")) or st.op == "pdl_launch":
                                    continue
                                else:
                                    _print_extra_step(w, st)
                        w("")
                        return

                    if rs.role == "tma_a":
                        w("# ---- Role: TMA A Loader Warp (E3 split_ab)")
                        w("if warp_id == TMA_A_WARP:")
                        prod_ch, prod_var, mbar_var = "a", "a_prod", "mbar_a"
                    elif rs.role == "tma_b":
                        w("# ---- Role: TMA B Loader Warp (E3 split_ab)")
                        w("if warp_id == TMA_B_WARP:")
                        prod_ch, prod_var, mbar_var = "b", "b_prod", "mbar_b"
                    else:
                        w("# ---- Role 1: TMA Loader Warp")
                        w("if warp_id == TMA_WARP:")
                        prod_ch, prod_var, mbar_var = "ab", "ab_prod", "mbar"
                    with w.block():
                        _emit_role_regs(w, role.regs)
                        w(f"{prod_var} = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, AB_STAGES)")
                        _emit_tile_loop_open(w, True)
                        with w.block():
                            _emit_tile_coords(w)
                            for st in rs.per_tile:
                                if st.op in ("wait", "clc_wait_decode"):
                                    continue
                                _print_extra_step(w, st)
                            l_in_expr = "cutlass.Int32(0)" if is_split_k else "l_t"
                            if any(st.op == "issue_tma" and st.operand == "a" for st in rs.per_k):
                                w(f"tAgA = tAgA_all[(None, m_cl, None, {l_in_expr})]")
                            if any(st.op == "issue_tma" and st.operand == "b" for st in rs.per_k):
                                w(f"tBgB = tBgB_all[(None, n_t, None, {l_in_expr})]")
                            if any(st.op == "issue_tma" and st.operand == "a_sf" for st in rs.per_k):
                                w(f"tAgSFA = tAgSFA_all[(None, m_cl, None, {l_in_expr})]")
                            if any(st.op == "issue_tma" and st.operand == "b_sf" for st in rs.per_k):
                                w(f"tBgSFB = tBgSFB_all[(None, n_t, None, {l_in_expr})]")
                            if is_split_k:
                                _emit_split_k_bounds(w, need_start=True)
                                w("for k_off in range(k_len):")
                            else:
                                w("for k_idx in range(k_tiles):")
                            with w.block():
                                if is_split_k:
                                    w("k_idx = k_start + k_off")
                                for st in rs.per_k:
                                    if st.op == "acquire":
                                        w(f"{st.target}_pipe.producer_acquire({prod_var})")
                                        w(f"{mbar_var} = {st.target}_pipe.producer_get_barrier({prod_var})")
                                    elif st.op == "issue_tma" and st.operand == "a":
                                        if mcast_a:
                                            w(f"cute.copy(tma_atom_a, tAgA[(None, k_idx)], tAsA[(None, {prod_var}.index)], tma_bar_ptr={mbar_var}, mcast_mask=a_mcast_mask{_tma_cp_kw})")
                                        else:
                                            w(f"cute.copy(tma_atom_a, tAgA[(None, k_idx)], tAsA[(None, {prod_var}.index)], tma_bar_ptr={mbar_var}{_tma_cp_kw})")
                                        if tma_prefetch:
                                            _pf_cond = "k_off + cutlass.Int32(1) < k_len" if is_split_k else "k_idx + cutlass.Int32(1) < k_tiles"
                                            w(f"if {_pf_cond}:")
                                            with w.block():
                                                w("cute.prefetch(tma_atom_a, tAgA[(None, k_idx + cutlass.Int32(1))])")
                                    elif st.op == "issue_tma" and st.operand == "b":
                                        if mcast_b:
                                            w(f"cute.copy(tma_atom_b, tBgB[(None, k_idx)], tBsB[(None, {prod_var}.index)], tma_bar_ptr={mbar_var}, mcast_mask=b_mcast_mask{_tma_cp_kw})")
                                        else:
                                            w(f"cute.copy(tma_atom_b, tBgB[(None, k_idx)], tBsB[(None, {prod_var}.index)], tma_bar_ptr={mbar_var}{_tma_cp_kw})")
                                        if tma_prefetch:
                                            _pf_cond = "k_off + cutlass.Int32(1) < k_len" if is_split_k else "k_idx + cutlass.Int32(1) < k_tiles"
                                            w(f"if {_pf_cond}:")
                                            with w.block():
                                                w("cute.prefetch(tma_atom_b, tBgB[(None, k_idx + cutlass.Int32(1))])")
                                    elif st.op == "issue_tma" and st.operand == "a_sf":
                                        if mcast_a:
                                            w(f"cute.copy(tma_atom_sfa, tAgSFA[(None, k_idx)], tAsSFA[(None, {prod_var}.index)], tma_bar_ptr={mbar_var}, mcast_mask=sfa_mcast_mask)")
                                        else:
                                            w(f"cute.copy(tma_atom_sfa, tAgSFA[(None, k_idx)], tAsSFA[(None, {prod_var}.index)], tma_bar_ptr={mbar_var})")
                                    elif st.op == "issue_tma" and st.operand == "b_sf":
                                        if mcast_sfb:
                                            w(f"cute.copy(tma_atom_sfb, tBgSFB[(None, k_idx)], tBsSFB[(None, {prod_var}.index)], tma_bar_ptr={mbar_var}, mcast_mask=sfb_mcast_mask)")
                                        else:
                                            w(f"cute.copy(tma_atom_sfb, tBgSFB[(None, k_idx)], tBsSFB[(None, {prod_var}.index)], tma_bar_ptr={mbar_var})")
                                    elif st.op == "commit":
                                        w(f"{prod_var}.advance()")
                                    else:
                                        _print_extra_step(w, st)
                            _emit_tile_loop_advance(w)
                        for st in rs.tail:
                            if st.op == "tail_drain":
                                w(f"{st.target}_pipe.producer_tail({prod_var})")
                            elif (st.op in ("named_barrier", "cluster_sync") and st.target in ("init", "exit", "done")) or st.op == "pdl_launch":
                                continue
                            else:
                                _print_extra_step(w, st)
                    w("")
                    return

                if role.kind == "mma":
                    if is_sm103_k96:
                        w("# ---- Role 2: SM103 Ultra FP4 MMA Warp (leader CTA, K=96 x 8 per 768-K super-tile)")
                        w("if warp_id == MMA_WARP and is_leader:")
                        with w.block():
                            _emit_role_regs(w, role.regs)
                            w("ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, AB_STAGES)")
                            w("ab_rel = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, AB_STAGES)")
                            w("sf_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, SF_STAGES)")
                            w("acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, ACC_STAGES)")
                            w("mma_atom = cute.make_mma_atom(tiled_mma.op)")
                            _emit_tile_loop_open(w, False)
                            with w.block():
                                for st in rs.per_tile:
                                    if st.op == "acquire" and st.target == "acc":
                                        w("acc_pipe.producer_acquire(acc_prod)")
                                        w("tCtAcc = tCtAcc_base[(None, None, None, acc_prod.index)]")
                                        w("mma_atom.set(tcgen05.Field.ACCUMULATE, False)")
                                    elif st.op in ("wait", "clc_wait_decode"):
                                        continue
                                    else:
                                        _print_extra_step(w, st)
                                if is_split_k:
                                    if use_clc:
                                        w("l_t = work_tile.coord[2]")
                                    else:
                                        w("l_t = cid // (m_clusters * n_tiles)")
                                    _emit_split_k_bounds(w, need_start=False)
                                    w("for ks in range(k_len):")
                                else:
                                    w("for ks in range(k_tiles):")
                                with w.block():
                                    if ab_stages == 6:
                                        w("is_h0 = (ab_cons.index == 0)")

                                    def _emit_dot_kb(kb: int) -> None:
                                        slot = kb // 2
                                        if kb == 0:
                                            w("mma_atom.set(tcgen05.Field.ACCUMULATE, ks > 0)")
                                        elif kb == 1:
                                            w("mma_atom.set(tcgen05.Field.ACCUMULATE, True)")
                                        if kb % 2 == 0:
                                            w(f"sfa_k = cute.make_tensor(tmem_sfa_s{slot}, sfa_k_lay)")
                                            w(f"sfb_k = cute.make_tensor(tmem_sfb_s{slot}, sfb_k_lay)")
                                        else:
                                            w(f"sfa_k = cute.make_tensor(tmem_sfa_s{slot} + 18, sfa_k_lay)")
                                            w(f"sfb_k = cute.make_tensor(tmem_sfb_s{slot} + (SFB_CHUNK_STRIDE + 2), sfb_k_lay)")
                                        if ab_stages == 6:
                                            w("if is_h0:")
                                            with w.block():
                                                w(f"cexp.dot_block_scaled(mma_atom, sA_h0[(None, None, {kb})], sfa_k, sB_h0[(None, None, {kb})], sfb_k, tCtAcc)")
                                            w("else:")
                                            with w.block():
                                                w(f"cexp.dot_block_scaled(mma_atom, sA_h1[(None, None, {kb})], sfa_k, sB_h1[(None, None, {kb})], sfb_k, tCtAcc)")
                                        else:
                                            w(f"cexp.dot_block_scaled(mma_atom, sA_h0[(None, None, {kb})], sfa_k, sB_h0[(None, None, {kb})], sfb_k, tCtAcc)")

                                    # Wait Box0 + SF0 -> S2T slot 0 -> kb 0, 1 -> release SF0
                                    w("ab_pipe.consumer_wait(ab_cons)")
                                    w("ab_cons.advance()")
                                    w("sf_pipe.consumer_wait(sf_cons)")
                                    w("cute.copy(tiled_s2t_sfa, tCsSFA_s2t[(None, None, None, None, sf_cons.index)], tCtSFA_s2t_s0)")
                                    w("cute.copy(tiled_s2t_sfb, tCsSFB_s2t[(None, None, None, None, sf_cons.index)], tCtSFB_s2t_s0)")
                                    _emit_dot_kb(0)
                                    _emit_dot_kb(1)
                                    w("sf_pipe.consumer_release(sf_cons)")
                                    w("sf_cons.advance()")

                                    # Wait Box1 + SF1 -> S2T slot 1 -> kb 2 -> release Box0 -> kb 3 -> release SF1
                                    w("ab_pipe.consumer_wait(ab_cons)")
                                    w("ab_cons.advance()")
                                    w("sf_pipe.consumer_wait(sf_cons)")
                                    w("cute.copy(tiled_s2t_sfa, tCsSFA_s2t[(None, None, None, None, sf_cons.index)], tCtSFA_s2t_s1)")
                                    w("cute.copy(tiled_s2t_sfb, tCsSFB_s2t[(None, None, None, None, sf_cons.index)], tCtSFB_s2t_s1)")
                                    _emit_dot_kb(2)
                                    w("ab_pipe.consumer_release(ab_rel)")
                                    w("ab_rel.advance()")
                                    _emit_dot_kb(3)
                                    w("sf_pipe.consumer_release(sf_cons)")
                                    w("sf_cons.advance()")

                                    # Wait SF2 -> S2T slot 2 -> kb 4 -> wait Box2 -> kb 5 -> release Box1 -> release SF2
                                    w("sf_pipe.consumer_wait(sf_cons)")
                                    w("cute.copy(tiled_s2t_sfa, tCsSFA_s2t[(None, None, None, None, sf_cons.index)], tCtSFA_s2t_s2)")
                                    w("cute.copy(tiled_s2t_sfb, tCsSFB_s2t[(None, None, None, None, sf_cons.index)], tCtSFB_s2t_s2)")
                                    _emit_dot_kb(4)
                                    w("ab_pipe.consumer_wait(ab_cons)")
                                    w("ab_cons.advance()")
                                    _emit_dot_kb(5)
                                    w("ab_pipe.consumer_release(ab_rel)")
                                    w("ab_rel.advance()")
                                    w("sf_pipe.consumer_release(sf_cons)")
                                    w("sf_cons.advance()")

                                    # Wait SF3 -> S2T slot 3 -> kb 6, 7 -> release Box2 -> release SF3
                                    w("sf_pipe.consumer_wait(sf_cons)")
                                    w("cute.copy(tiled_s2t_sfa, tCsSFA_s2t[(None, None, None, None, sf_cons.index)], tCtSFA_s2t_s3)")
                                    w("cute.copy(tiled_s2t_sfb, tCsSFB_s2t[(None, None, None, None, sf_cons.index)], tCtSFB_s2t_s3)")
                                    _emit_dot_kb(6)
                                    _emit_dot_kb(7)
                                    w("ab_pipe.consumer_release(ab_rel)")
                                    w("ab_rel.advance()")
                                    w("sf_pipe.consumer_release(sf_cons)")
                                    w("sf_cons.advance()")

                                for st in rs.per_tile_epilogue:
                                    if st.op == "commit" and st.target == "acc":
                                        w("acc_pipe.producer_commit(acc_prod)")
                                        w("acc_prod.advance()")
                                    elif st.op == "release" and st.target == "clc":
                                        continue
                                    else:
                                        _print_extra_step(w, st)
                                _emit_tile_loop_advance(w)
                            for st in rs.tail:
                                if st.op == "tail_drain":
                                    w(f"{st.target}_pipe.producer_tail({st.target}_prod)")
                                elif (st.op in ("named_barrier", "cluster_sync", "tmem_dealloc") and st.target in ("init", "exit", "done", "tAcc")) or st.op == "pdl_launch":
                                    continue
                                else:
                                    _print_extra_step(w, st)
                        w("")
                        return

                    w("# ---- Role 2: MMA Warp (leader CTA)")
                    w("if warp_id == MMA_WARP and is_leader:")
                    with w.block():
                        _emit_role_regs(w, role.regs)
                        if split_ab:
                            w("a_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, AB_STAGES)")
                            w("b_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, AB_STAGES)")
                        else:
                            w("ab_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, AB_STAGES)")
                        w("acc_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, ACC_STAGES)")
                        _emit_tile_loop_open(w, False)
                        with w.block():
                            for st in rs.per_tile:
                                if st.op == "acquire" and st.target == "acc":
                                    w("acc_pipe.producer_acquire(acc_prod)")
                                    w("tCtAcc = tCtAcc_base[(None, None, None, acc_prod.index)]")
                                    w("tiled_mma.set(tcgen05.Field.ACCUMULATE, False)")
                                elif st.op in ("wait", "clc_wait_decode"):
                                    continue
                                else:
                                    _print_extra_step(w, st)
                            if is_split_k:
                                if use_clc:
                                    w("l_t = work_tile.coord[2]")
                                elif is_multicast:
                                    w("m_cl_groups = (m_clusters + MCAST_M - 1) // MCAST_M")
                                    w("n_cl_groups = (n_tiles + MCAST_N - 1) // MCAST_N")
                                    w("l_t = cid // (m_cl_groups * n_cl_groups)")
                                else:
                                    w("l_t = cid // (m_clusters * n_tiles)")
                                _emit_split_k_bounds(w, need_start=False)
                                w("for k_idx in range(k_len):")
                            else:
                                w("for k_idx in range(k_tiles):")
                            with w.block():
                                released_k: list[str] = []
                                for st in rs.per_k:
                                    if st.op == "wait":
                                        w(f"{st.target}_pipe.consumer_wait({st.target}_cons)")
                                    elif st.op == "tmem_copy" and st.dest == "tSFA":
                                        a_idx = "a_cons.index" if split_ab else "ab_cons.index"
                                        w(f"cute.copy(tiled_s2t_sfa, tCsSFA_s2t[(None, None, None, None, {a_idx})], tCtSFA_s2t)")
                                    elif st.op == "tmem_copy" and st.dest == "tSFB":
                                        b_idx = "b_cons.index" if split_ab else "ab_cons.index"
                                        w(f"cute.copy(tiled_s2t_sfb, tCsSFB_s2t[(None, None, None, None, {b_idx})], tCtSFB_s2t)")
                                    elif st.op == "issue_mma":
                                        a_idx = "a_cons.index" if split_ab else "ab_cons.index"
                                        b_idx = "b_cons.index" if split_ab else "ab_cons.index"
                                        w("num_kblocks = cute.size(tCrA, mode=[2])")
                                        w("for kb in cutlass.range_constexpr(num_kblocks):")
                                        with w.block():
                                            if is_blockscaled:
                                                w("tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kb)].iterator)")
                                                w("tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kb)].iterator)")
                                            w(f"cute.gemm(tiled_mma, tCtAcc, tCrA[(None, None, kb, {a_idx})], tCrB[(None, None, kb, {b_idx})], tCtAcc)")
                                            w("tiled_mma.set(tcgen05.Field.ACCUMULATE, True)")
                                    elif st.op == "release":
                                        w(f"{st.target}_pipe.consumer_release({st.target}_cons)")
                                        released_k.append(st.target)
                                    else:
                                        _print_extra_step(w, st)
                                for ch_rel in released_k:
                                    w(f"{ch_rel}_cons.advance()")
                            for st in rs.per_tile_epilogue:
                                if st.op == "commit" and st.target == "acc":
                                    w("acc_pipe.producer_commit(acc_prod)")
                                    w("acc_prod.advance()")
                                elif st.op == "release" and st.target == "clc":
                                    continue
                                else:
                                    _print_extra_step(w, st)
                            _emit_tile_loop_advance(w)
                        for st in rs.tail:
                            if st.op == "tail_drain":
                                w(f"{st.target}_pipe.producer_tail({st.target}_prod)")
                            elif (st.op in ("named_barrier", "cluster_sync", "tmem_dealloc") and st.target in ("init", "exit", "done", "tAcc")) or st.op == "pdl_launch":
                                continue
                            else:
                                _print_extra_step(w, st)
                    w("")
                    return

                if role.kind == "epilogue":
                    _emit_tcgen05_epilogue_role(
                        w,
                        epi_ctx,
                        rs,
                        emit_role_regs=_emit_role_regs,
                        emit_tile_loop_open=_emit_tile_loop_open,
                        emit_tile_coords=_emit_tile_coords,
                        emit_tile_loop_advance=_emit_tile_loop_advance,
                        print_extra_step=_print_extra_step,
                    )
                    return

            # Canonical role print order matching spec.schedules (scheduler -> loaders -> mma -> epilogue)
            _ROLE_PRINT_ORDER = {"scheduler": 0, "load": 1, "mma": 2, "epilogue": 3}
            ordered_scheds = sorted(spec.schedules, key=lambda rs: (_ROLE_PRINT_ORDER.get(rmap[rs.role].kind, 9), rmap[rs.role].warp_offset))
            for rs in ordered_scheds:
                _print_role_schedule(w, rs)

            # Exit synchronization & TMEM deallocation printed from spec's dealloc_role and tail order
            def _emit_tmem_free(w: W) -> None:
                if dealloc_role == alloc_role:
                    w("tmem.free(tmem_ptr)")
                else:
                    w(f"if warp_id == {rmap[dealloc_role].warp_offset}:  # dealloc_role={dealloc_role}")
                    with w.block():
                        w("tmem.free(tmem_ptr)")

            if dealloc_before_sync:
                _emit_tmem_free(w)
                w("cute.arch.sync_threads()")
            else:
                w("cute.arch.sync_threads()")
                _emit_tmem_free(w)
            w("if IS_CLUSTERED:" if is_multicast else "if USE_2CTA:")
            with w.block():
                w("cute.arch.cluster_arrive_relaxed()")
                w("cute.arch.cluster_wait()")
            if spec.use_pdl:
                w("cute.arch.cp_async_bulk_wait_group(0, read=False)")
                w("cute.arch.griddepcontrol_launch_dependents()")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("return _SleekTcgen05Gemm(allow_racy=allow_racy)")
    w("")
    return w.text()
