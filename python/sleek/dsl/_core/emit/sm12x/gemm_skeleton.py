# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The warp-MMA GEMM skeleton.

``emit_classic`` prints one CuTe DSL module holding a persistent, warp-specialised matrix product for a workstation
Blackwell card. One load warp fills a ring of shared-memory stages by TMA. One math group (cooperative) or two
alternating math groups (ping-pong) take the stages, multiply with warp-level MMA into registers, and run the
program's epilogue sinks on each output tile. Under the cluster-launch-control schedule a scheduler warp turns the
hardware's answers into entries of a small ring of tiles that every other role reads.

Roles, warps, registers, channels, the order barrier and the dependent-launch edges come from the warp-specialisation
model (``ws.build_desk_gemm_spec``). The program-specific parts are printed by the lowering objects. The module carries a
table of every synchronisation object, and ``check_sync_classic`` checks the printed kernel against it.
"""
from __future__ import annotations

import ast
import re

from ...base import EmitError
from ...graph.program import ProgramGraph
from ...ws import build_desk_gemm_spec

# Synchronisation tables. Rows: (object, pattern, count, arrivals, who arrives, who waits). The pattern is a regular
# expression counted in the kernel function's text; input rows are counted in the whole module.
SYNC_CLASSIC = [
    ("ab_full/ab_empty", r"ab_pipe = pipeline\.PipelineTmaAsync\.create\(", 1,
     "full: 1 arrival + tx bytes; empty: GROUP_WARPS arrivals (one per warp of the consuming group)",
     "load warp arms full (producer_acquire); the consuming group's warps release empty",
     "the consuming group waits full; the load warp waits empty"),
    ("ab consumer group", r"consumer_group=pipeline\.CooperativeGroup\(pipeline\.Agent\.Thread, GROUP_WARPS\)", 1,
     "GROUP_WARPS arrivals", "lane 0 of each warp of the consuming group", ""),
    ("fenced stage release", r"release_stage\(ab_pipe, cons, RELEASE_FENCE\)", 2,
     "fence.proxy.async + __syncwarp before each release", "every warp of the consuming group", ""),
    ("order", r"pipeline\.PipelineOrder\.create\(", 1,
     "depth 2 (main loop, epilogue) x 2 groups; EPI_THREADS arrivals",
     "group g after its main loop and after its epilogue", "group g before its main loop and epilogue"),
    ("order waits", r"order\.wait\(order_state\)", 2, "", "", "before the main loop; before the epilogue"),
    ("order arrives", r"order_state = order\.arrive\(order_state\)", 2,
     "", "after the main loop; after the epilogue", ""),
    ("skip the other group's stages", r"cons = skip_tile\(cons, k_tile_cnt, AB_STAGES\)", 2, "", "", ""),
    ("init", r"cute\.arch\.sync_threads\(\)", 1, "all threads", "all", "all, after mbarrier init"),
]

SYNC_CLASSIC_COOP = [
    ("ab_full/ab_empty", r"ab_pipe = pipeline\.PipelineTmaAsync\.create\(", 1,
     "full: 1 arrival + tx bytes; empty: GROUP_WARPS arrivals (one per warp of the math group)",
     "load warp arms full (producer_acquire); the math group's warps release empty",
     "the math group waits full; the load warp waits empty"),
    ("ab consumer group", r"consumer_group=pipeline\.CooperativeGroup\(pipeline\.Agent\.Thread, GROUP_WARPS\)", 1,
     "GROUP_WARPS arrivals", "lane 0 of each warp of the math group", ""),
    ("fenced stage release", r"release_stage\(ab_pipe, cons, RELEASE_FENCE\)", 2,
     "fence.proxy.async + __syncwarp before each release", "every warp of the math group", ""),
    ("no order barrier", r"PipelineOrder", 0, "one math group: nothing to alternate", "", ""),
    ("no skipped stages", r"skip_tile\(", 0, "", "", ""),
    ("init", r"cute\.arch\.sync_threads\(\)", 1, "all threads", "all", "all, after mbarrier init"),
]

# The counts of "ring pushes" and "ring reads" depend on the program; check_sync_classic computes them.
SYNC_CLC = [
    ("tile ring full/empty", r"ring = pipeline\.PipelineAsync\.create\(", 1,
     "full: 32 arrivals (the scheduler warp); empty: 32 + EPI_THREADS x MATH_GROUPS (every reader)",
     "the scheduler warp commits full; the load warp and every math thread release empty",
     "the readers wait full; the scheduler warp waits empty"),
    ("ring pushes", r"ring\.producer_commit\(ps\)", 3,
     "", "the CTA's own tile, each response, the second invalid entry", ""),
    ("ring reads", r"ring\.consumer_wait\(rs\)", 0, "", "", "counted per role below"),
    ("clc query", r"cute\.arch\.issue_clc_query\(clc_bar, clc_response\)", 1,
     "1 arrival + 16 transaction bytes (the response)",
     "the scheduler warp's elected lane, one query at a time", "the scheduler warp, before decoding"),
    ("clc expect", r"cute\.arch\.mbarrier_arrive_and_expect_tx\(clc_bar, 16\)", 1, "", "", ""),
    ("clc wait", r"cute\.arch\.mbarrier_wait\(clc_bar, clc_phase\)", 1, "", "", ""),
]

SYNC_PDL = [
    ("pdl wait", r"cute\.arch\.griddepcontrol_wait\(\)", 2,
     "load warp before TMA loads; math group before tile loop (+ scheduler warp under clc)",
     "prior kernel completion", "all active warps"),
    ("pdl launch dependents", r"cute\.arch\.griddepcontrol_launch_dependents\(\)", 1,
     "math group after persistent tile loop", "math group", "next kernel in stream"),
]

SYNCS = {"pingpong": SYNC_CLASSIC, "cooperative": SYNC_CLASSIC_COOP}


def input_syncs(names, ahead=False):
    """Rows of the epilogue's TMA input channels, three per input name; ``ahead`` adds the look-ahead refill."""
    rows = []
    for x in names:
        rows += [
            (f"in_{x} full/empty", rf"in_{x}_pipe = pipeline\.PipelineTmaAsync\.create\(", 1,
             "full: 1 arrival + tx bytes; empty: GROUP_WARPS arrivals",
             "warp 0 of the math group arms full; every warp of the group releases empty",
             "the group waits full; warp 0 waits empty"),
            (f"in_{x} fenced release", rf"release_stage\(self\.in_{x}_pipe, cons_{x}, RELEASE_FENCE\)", 1,
             "fence.proxy.async + __syncwarp before each release (unrolled: one per quarter)",
             "every warp of the math group", ""),
            (f"in_{x} refills", rf"self\.in_{x}_pipe\.producer_acquire\(prod_{x}\)", 3 if ahead else 2,
             "the CTA's first epilogue's first IN_STAGES quarters; then one per released quarter: of this tile, "
             "or the first quarters of the next epilogue's tile",
             "warp 0 of the math group", ""),
        ]
    return rows


def _module_const(text, name, default):
    """The value of a one-line ``NAME = literal`` in the printed module (the last assignment wins)."""
    found = re.findall(rf"^{name} = (.+)$", text, re.M)
    return ast.literal_eval(found[-1].strip()) if found else default


def check_sync_classic(text):
    """Count every synchronisation object of the printed module against its table.

    Returns ``[(object, found, need)]`` in table order. Raises ``EmitError("E-SYNC")`` on the first mismatch, and
    on any named barrier id outside 2 to 5.
    """
    shape = _module_const(text, "SCHEDULE", None)
    if shape not in SYNCS:
        raise EmitError("E-SYNC", f"unknown SCHEDULE {shape!r}", None, "the skeleton prints pingpong or cooperative")
    start = text.find("def kernel(")
    end = text.find("def host(", start)
    if start < 0 or end < 0:
        raise EmitError("E-SYNC", "kernel or host function not found", None, "the skeleton and its list disagree")
    kernel = text[start:end]
    pingpong = shape == "pingpong"
    in_tma = tuple(_module_const(text, "IN_TMA", ()))
    ahead = bool(_module_const(text, "IN_AHEAD", False)) and bool(in_tma)
    clc = _module_const(text, "TILE_SCHEDULE", None) == "clc"
    rows = [(r[0], r[1], r[2], kernel) for r in SYNCS[shape]]
    if clc:
        # Pushes: the CTA's own tile, each answer, and a second invalid entry when a reader passes one entry beyond
        # its tile count (a ping-pong group skips the other group's tiles; a look-ahead read takes the next early).
        # Reads: the load warp's first and next tile; the math group's first tile, group 1's initial skip, the
        # look-ahead read and the next tile.
        need = {"ring pushes": 3 if pingpong or ahead else 2, "ring reads": 2 + 1 + pingpong + ahead + 1}
        rows += [(r[0], r[1], need.get(r[0], r[2]), kernel) for r in SYNC_CLC]
    if _module_const(text, "USE_PDL", False):
        rows += [(r[0], r[1], r[2] + (1 if clc and r[0] == "pdl wait" else 0), kernel) for r in SYNC_PDL]
    rows += [(r[0], r[1], r[2], text) for r in input_syncs(in_tma, ahead)]
    result = []
    for obj, pattern, need, scope in rows:
        found = len(re.findall(pattern, scope))
        if found != need:
            raise EmitError("E-SYNC", f"synchronisation object {obj!r}: found {found}, need {need}", None,
                            "the skeleton and its synchronisation list disagree")
        result.append((obj, found, need))
    for bid in re.findall(r"barrier_id\s*=\s*(\d+)", text):
        if not 2 <= int(bid) <= 5:
            raise EmitError("E-SYNC", f"named barrier id {bid} outside 2..5", None,
                            "ids 0 and 1 are reserved; the skeleton's sinks use 2 to 5")
    return result


def _need(ok, what):
    """Refuse to print when the model and a table disagree."""
    if not ok:
        raise EmitError("E-SYNC", f"model and synchronisation table disagree: {what}", None,
                        "the skeleton and its list disagree")


class _Facts:
    """What the printers read: the model built from the plan, the plan fields and the lowering objects."""

    def __init__(self, em, prog, plan):
        self.em, self.plan = em, plan
        self.ch, self.tiles, self.chl, self.mmal, self.epis, self.taps, self.sinks = em.lower(prog, plan)
        bm, bn, bk = (int(v) for v in plan["tile_mnk"])
        rows = {"A": bm, "B": bn}
        stage = max(16, sum(rows[t.role] * bk * t.dtype.width // 8 for t in self.tiles if not t.scale))
        rf_val = plan["recipe.release_fence"]
        rf = "fence+warp_sync" if rf_val is True else ("fence" if rf_val == "fence" else "none")
        self.ws = build_desk_gemm_spec(
            prog,
            plan,
            ch_name=self.ch.name,
            tma_tx_bytes=stage,
            stage_bytes=stage,
        )
        self.ws.verify(stage_cap=None, allow_racy=(rf != "fence+warp_sync"))
        model = self.ws
        rmap = model.role_map()
        math = [r for r in model.roles if r.name.startswith("math")] or [
            r for r in model.roles if r.kind in ("consumer", "mma")
        ]
        load = rmap["load"] if "load" in rmap else next(r for r in model.roles if r.kind in ("load", "producer"))
        self._math_roles = tuple(math)
        self._load_role = load
        self.pingpong = plan["shape"] == "pingpong"
        self.group_warps, self.math_groups = math[0].warps, len(math)
        self.epi_threads, self.mma_regs = math[0].threads, math[0].regs
        self.load_warp, self.load_regs = load.warp_offset, load.regs
        self.ab = next(c for c in model.channels if c.name == self.ch.name)
        self.ab_bars = getattr(self.ab, "bar_count", self.ab.stages * 2)
        self.ab_prod_arrivals = self.ab.derived_producer_arrivals(rmap)
        self.ab_cons_arrivals = self.group_warps
        self.ring = next(
            (c for c in model.channels if c.name in ("tile_ring", "clc") or c.kind in ("tile_ring", "clc_fetch")),
            None,
        )
        self.clc = self.ring is not None
        sched_role = (
            rmap.get("sched")
            or rmap.get("scheduler")
            or next((r for r in model.roles if r.kind == "scheduler"), None)
        )
        self._sched_role = sched_role
        self.sched_warp = sched_role.warp_offset if self.clc else None
        self.ring_bars = getattr(self.ring, "bar_count", self.ring.stages * 2) if self.clc else 0
        self.ring_prod_arrivals = sched_role.threads if self.clc else 0
        self.ring_cons_arrivals = (load.threads + sum(r.threads for r in math)) if self.clc else 0
        self.pdl = bool(model.pdl_enabled)
        self._pdl_wait_roles = tuple(
            rs.role for rs in model.schedules if any(st.op == "pdl_wait" for st in rs.all_steps())
        )
        self._pdl_launch_roles = tuple(
            rs.role for rs in model.schedules if any(st.op == "pdl_launch" for st in rs.all_steps())
        )
        self.pdl_load = (
            ("load" in self._pdl_launch_roles)
            if self._pdl_launch_roles
            else (self.pdl and plan.get("pdl.release") == "load")
        )
        self.k_blocks = bk // int(plan["mma_inst_mnk"][2])
        self.gemm_first = plan.get("recipe.mainloop") == "gemm_first"
        self.tma_prefetch = bool(plan.get("tma_prefetch", False))
        self.tile_schedule = plan["tile_schedule"]
        order = tuple(plan.get("tile_order") or ("raster", "M"))
        self.launch = "launch" in order[:2]
        self.raster = "launch" if self.launch else (order[1] if len(order) > 1 else "M")
        self.group = int(order[2]) if len(order) > 2 and order[2] else 1
        self.domain = plan.get("tile_domain")
        self.symmetric = self.domain is not None
        self.vals, self.others = self.sinks[0], list(self.sinks[1:])
        self.in_tma = tuple(self.vals.tma or ())
        self.ahead = bool(self.in_tma) and bool(self.vals.ahead)
        self.stores = [s for s in self.sinks if isinstance(s, em.StoreL)]
        self.is_store = lambda s: isinstance(s, em.StoreL)
        self.quants = [s for s in self.sinks if isinstance(s, em.QuantL)]
        self.shuffles = [q for q in self.quants if q.shuffle]
        self.tile_a = next(t for t in self.tiles if t.role == "A" and not t.scale)
        self.dtypes = list(self.chl.dtypes)
        pop = prog.product_op()
        self.split_k = bool(pop.split_k)
        sk_plan = plan.get("split_k")
        self.split_k_static = (
            int(sk_plan) if (self.split_k and isinstance(sk_plan, int) and not isinstance(sk_plan, bool)) else None
        )
        self.acc_dtype = str(plan.get("mma.acc_dtype", "f32"))
        self.acc_cutlass = "cutlass.Float16" if self.acc_dtype == "f16" else "cutlass.Float32"
        self._agree()

    def _agree(self):
        """Counts that follow from the model must equal those the tables and the printed kernel state."""
        model = self.ws
        _need(self.ab_prod_arrivals == 1, "operand ring full: 1 arrival")
        _need(self.ab_cons_arrivals == self.group_warps
              and all(r.warps == self.group_warps for r in self._math_roles),
              "operand ring empty: GROUP_WARPS arrivals")
        _need((model.order_bars > 0) == self.pingpong, "an order barrier exactly in ping-pong")
        if model.order_bars:
            _need((model.order_bars, self.math_groups) == (4, 2),
                  "order: depth 2 x 2 groups, EPI_THREADS arrivals")
        if self.clc:
            _need(self._sched_role is not None and self.ring_prod_arrivals == 32,
                  "tile ring full: 32 arrivals")
            _need(self.ring_cons_arrivals == 32 + self.epi_threads * self.math_groups,
                  "tile ring empty: 32 + EPI_THREADS x MATH_GROUPS")
        if self.pdl:
            if self._pdl_wait_roles:
                waits = self._pdl_wait_roles
                sites = (int(self._sched_role is not None and self._sched_role.name in waits)
                         + int(self._load_role.name in waits)
                         + int(any(r.name in waits for r in self._math_roles)))
                _need(sites == SYNC_PDL[0][2] + int(self.clc), "pdl waits")
            if self._pdl_launch_roles:
                _need(len(self._pdl_launch_roles) >= 1, "pdl launch dependents")
        if self.split_k:
            _need(not self.pingpong, "split-K requires cooperative (never pingpong)")
            _need(self.tile_schedule == "direct", "split-K requires tile_schedule='direct'")

    # Tile reads, moves and coordinates, per schedule.
    def read(self, var="work"):
        if self.clc:
            words = ", ".join(f"ring_s[{i}, rs.index]" for i in range(3))
            return f"ring.consumer_wait(rs)\n{var} = WorkTile(({words}), ring_s[3, rs.index] != 0)"
        return f"{var} = sched.get_current_work()"

    def move(self):
        return "ring.consumer_release(rs)\nrs.advance()" if self.clc else "sched.advance_to_next_work()"

    def valid(self, var="work"):
        return f"{var}.valid" if self.clc else f"{var}.is_valid_tile"

    def coords(self, var="work", names="tm, tn, tl"):
        if self.symmetric:
            return f"{names} = tri_tile({var}, tiles_m)"
        if self.launch:
            return f"{names} = tile_of({var}, raster_m)"
        return f"{names} = {var}.{'coord' if self.clc else 'tile_idx'}"


_DOC_LINES = (
    "make_kernel() returns the host function.",
    "example_args(m, n, k) builds CPU tensors.",
    "SYNC_CLASSIC lists every synchronisation object; the emitter asserted that the kernel creates exactly those.",
)


def emit_classic(prog, plan):
    """Print the module of one ping-pong or cooperative GEMM program, then check its synchronisation."""
    from . import gemm as em

    prog = prog if isinstance(prog, ProgramGraph) else prog.graph
    f = _Facts(em, prog, plan)
    w = em._W()
    em._module_head(w, prog, plan, list(_DOC_LINES))
    _imports(w, f)
    em._common_constants(w, plan, f.mmal)
    _constants(w, f)
    em._sink_constants(w, plan, f.sinks)
    _sync_constant(w, f)
    _functions(w, f)
    _helpers(w, f)
    _make_kernel(w, f, prog)
    em._emit_example_args(w, prog)
    text = w.text()
    check_sync_classic(text)
    return text


def _code(items, depth=0):
    """Lines from nested lists: a list is a block one level deeper; empty items (None, False, "") are skipped."""
    out = []
    for item in items:
        if isinstance(item, list):
            out.append(_code(item, depth + 1))
        elif item:
            out.append("\n".join(("    " * depth + ln) if ln else "" for ln in item.split("\n")))
    return "\n".join(x for x in out if x)


def _imports(w, f):
    w("\nimport cuda.bindings.driver as cuda\n\nimport cutlass\nimport cutlass.cute as cute\n"
      "import cutlass.pipeline as pipeline\nimport cutlass.utils as utils\n"
      "import cutlass.utils.blackwell_helpers as sm120_utils\n"
      "import cutlass.utils.blockscaled_layout as blockscaled_utils\n"
      "import cutlass.utils.hopper_helpers as sm90_utils")
    if f.clc:
        w("from sleek.dsl._device.tile_scheduler import Tile, TileGrid, TileScheduler")
    w("")


def _extents(plan):
    """``plan["extents"]`` as program dim -> (GEMM dim, required multiple, reason)."""
    raw = plan.get("extents") or {}
    if isinstance(raw, dict):
        return {k: tuple(v) for k, v in raw.items()}
    return {e[0]: (tuple(e[1]) if len(e) == 2 else tuple(e[1:])) for e in raw}


def _constants(w, f):
    model, plan = f.ws, f.plan
    w(f"GROUP_WARPS = {f.group_warps}\nNUM_MMA_WARPS = {f.group_warps * f.math_groups}\n"
      f"LOAD_WARP = {f.load_warp}\nNUM_WARPS = {model.total_warps}\nTHREADS = {model.total_threads}\n"
      f"EPI_THREADS = {f.epi_threads}\nLOAD_REGS = {f.load_regs}\nMMA_REGS = {f.mma_regs}\n"
      f"AB_STAGES = {f.ab.stages}\nNUM_K_BLOCKS = {f.k_blocks}\n"
      f"RELEASE_FENCE = {plan['recipe.release_fence']!r}\nSCHEDULE = {plan['shape']!r}")
    if f.symmetric:
        w(f"TILE_DOMAIN = {f.domain!r}\nSAME_DIMS = (('M', 'N'),)  # extents the launch must find equal")
    if f.clc:
        w(f"TILE_SCHEDULE = 'clc'\nTILE_RING = {f.ring.stages}\nSCHED_WARP = {f.sched_warp}\n"
          f"MATH_GROUPS = {f.math_groups}")
    if f.pdl:
        w("USE_PDL = True")
    if f.split_k:
        w(f"SPLIT_K = {f.split_k_static!r}" if f.split_k_static is not None else "SPLIT_K = 'dynamic'")
    w(f"RASTER = {f.raster!r}\nEXTENTS = {_extents(plan)!r}")


def _sync_constant(w, f):
    rows = SYNCS[f.plan["shape"]] + input_syncs(f.in_tma, f.ahead)
    w("SYNC_CLASSIC = [")
    w(_code([[repr((r[0],) + tuple(r[2:])) + "," for r in rows]]))
    w("]\n")


def _functions(w, f):
    for e in list(f.epis) + list(f.taps):
        e.module(w)
    if any(not q.shuffle for q in f.quants):
        f.em._band_map(w)
    if f.vals.staged or f.in_tma:
        f.em._fragment_bands(w)
    if "ldmatrix" in dict(f.vals.read or {}).values():
        f.em._copy_bands(w)


_BIND = '''
def bind(cls, **fields):
    """An instance of ``cls`` made without calling ``__init__``, with the given fields set."""
    obj = object.__new__(cls)
    for key, value in fields.items():
        setattr(obj, key, value)
    return obj
'''

_SKIP_TILE = '''
@cute.jit
def skip_tile(state, k_tile_cnt, stages: cutlass.Constexpr):
    """The consumer state moved over ``k_tile_cnt`` stages, as if advanced that many times, without waiting."""
    moved = state.index + k_tile_cnt
    wraps = moved // stages
    return pipeline.PipelineState(stages, state.count + k_tile_cnt, moved - wraps * stages, state.phase ^ (wraps & 1))
'''

_TILE_OF = '''
@cute.jit
def tile_of(work, raster_m):
    """The tile's (tm, tn, tl); the host transposed the tile grid when ``raster_m`` is 0."""
    a, b, tl = work.ATTR
    return a * raster_m + b * (1 - raster_m), b * raster_m + a * (1 - raster_m), tl
'''

_RELEASE = '''
@cute.jit
def release_stage(pipe, state, fence: cutlass.Constexpr):
    """Release one operand stage.

    First every lane orders its generic reads of the stage before the asynchronous (TMA) writes that refill it; on
    sm_120a leaving this fence out is a race. With ``fence`` True a warp sync then orders the lanes before the arrive.
    """
    if cutlass.const_expr(fence is True or fence == "fence"):
        cute.arch.fence_view_async_shared()
    if cutlass.const_expr(fence is True):
        cute.arch.sync_warp()
    pipe.consumer_release(state)
'''


_WORK_TILE = '''
class WorkTile(Tile):
    """A ring entry read as a ``Tile`` that also answers to the static scheduler's names.

    The emitter's helpers and the sinks' calls read ``tile_idx`` and ``is_valid_tile``. A ``Tile`` is rebuilt as its
    own type when carried through a loop, so the readers' tiles keep these names in the tile loop.
    """

    @property
    def tile_idx(self):
        return self.coord

    @property
    def is_valid_tile(self):
        return self.valid
'''


def _helpers(w, f):
    w(_BIND)
    if f.clc:
        w(_WORK_TILE)
    if f.pingpong:
        w(_SKIP_TILE)
    if f.launch:
        w(_TILE_OF.replace("ATTR", "coord" if f.clc else "tile_idx"))
    if f.symmetric:
        f.em._tri_tile(w, f.plan["tile_domain.group"])
    w(_RELEASE)


def _sink_params(s):
    """The sink's kernel parameters as three lists (tensor, layout, constexpr) of (declaration, host expression)."""
    host = s.kernel_args()
    groups = [list(s.kernel_tensor_params()), list(s.kernel_layout_params()),
              [(n, "cutlass.Constexpr") for n in s.kernel_constexpr_params()]]
    return [[(f"{n}: {ann}", host[n]) for n, ann in g] for g in groups]


def _kernel_params(f):
    """The kernel's parameters in order, as (declaration, host expression); the verification records bind it."""
    sink = [_sink_params(s) for s in f.sinks]
    ps = [p for t in f.tiles for p in ((f"tma_atom_{t.n}: cute.CopyAtom", f"tma_atom_{t.n}"),
                                       (f"m{t.n}: cute.Tensor", f"tma_tensor_{t.n}"))]
    ps += [p for g in sink for p in g[0]] + [("tiled_mma: cute.TiledMma", "tiled_mma")]
    ps += [(f"{t.n}_layout_staged: cute.{'Layout' if t.scale else 'ComposedLayout'}", f"{t.n}_layout_staged")
           for t in f.tiles]
    ps += [p for g in sink for p in g[1]]
    ps.append((f"tile_sched_params: {'TileGrid' if f.clc else 'utils.PersistentTileSchedulerParams'}",
               "tile_sched_params"))
    ps += [("tiles_m: cutlass.Int32", "tiles_m")] if f.symmetric else []
    ps += [("raster_m: cutlass.Int32", "raster_m")] if f.launch else []
    ps += [(f"{d}_dtype: cutlass.Constexpr", f"{d}_dtype") for d in f.dtypes]
    ps += [p for g in sink for p in g[2]]
    return ps + [("acc_dtype: cutlass.Constexpr", "acc_dtype"), ("num_ab_stages: cutlass.Constexpr", "AB_STAGES")]


def _make_kernel(w, f, prog):
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w('"""Build the kernel and return its host function."""\n'
          "if RACY and not allow_racy:\n"
          "    raise RuntimeError('this kernel has a known race; pass allow_racy=True to build it anyway')\n"
          "info = {} if info is None else info\nbM, bN, bK = TILE_MNK")
        f.chl.body_class(w)
        for s in f.sinks:
            s.channel_bodies(w)
        f.mmal.body_class(w)
        for s in f.sinks:
            s.body_class(w)
        params = _kernel_params(f)
        w(_code(["", "@cute.kernel\ndef kernel(", [f"{decl}," for decl, _ in params], "):"]))
        with w.block():
            _kernel_body(w, f)
        w("")
        _host(w, f, prog, params)
        w("\nreturn host")
    w("")


def _storage_fields(f):
    """The shared storage's fields as (name, type text)."""
    def mem(dtype, count, align=None):
        r = f"cute.struct.MemRange[{dtype}, {count}]"
        return f"cute.struct.Align[{r}, {align}]" if align else r

    fields = [("ab_bars", mem("cutlass.Int64", f.ab_bars))]
    if f.ws.order_bars:
        fields.append(("order_bars", mem("cutlass.Int64", f.ws.order_bars)))
    fields += [(name, mem("cutlass.Int64", count)) for s in f.sinks for name, count in s.bars()]
    if f.clc:
        fields += [("clc_bar", mem("cutlass.Int64", 1)), ("ring_bars", mem("cutlass.Int64", f.ring_bars)),
                   ("clc_resp", mem("cutlass.Int32", 4, 16)), ("ring_data", mem("cutlass.Int32", 4 * f.ring.stages, 16))]
    fields += [(f"s{t.n}", mem(t.smem_dtype_host, f"cute.cosize({t.n}_layout_staged)", 1024)) for t in f.tiles]
    seen = {name for name, _ in fields}
    for s in f.sinks:
        for name, dtype, count, align in s.smem():
            if name not in seen:
                seen.add(name)
                if f.is_store(s):
                    dtype, count = f"{s.o}_dtype", f"cute.cosize({s.o}_epi_layout_staged)"
                elif count == "cute.cosize(sq_layout)":
                    count = f"cute.cosize({s.c}_smem_layout)"
                fields.append((name, mem(dtype, count, align)))
    return fields


def _kernel_body(w, f):
    """Prologue, shared storage, pipelines, bound bodies, then the roles (sections 5.2 to 5.7)."""
    ab = f.ab
    order_depth = f.ws.order_bars // f.math_groups if f.ws.order_bars else 0
    atoms = [f"tma_atom_{t.n}" for t in f.tiles] + [a for s in f.sinks for a in s.prefetch()]
    # TMA mbarrier tx_count tracks source-dtype bytes (0.5 B/elem for packed e2m1 even with Int8 b4x16_p64 SMEM).
    tx = " + ".join(f"cute.size_in_bytes({t.d}_dtype, cute.select({t.n}_layout_staged, mode=[0, 1]))" for t in f.tiles)
    order = [f"# order barrier: depth {order_depth} (main loop, epilogue) x {f.math_groups} groups",
             "order = pipeline.PipelineOrder.create(",
             [f"barrier_storage=storage.order_bars.data_ptr(),\ndepth={order_depth},\nlength={f.math_groups},\ngroup_id=wg,",
              "producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, EPI_THREADS),\ndefer_sync=True,"],
             ")\norder_state = order.state"] if f.ws.order_bars else []
    w(_code([
        "tidx, _, _ = cute.arch.thread_idx()\nwarp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())",
        f.pingpong and "wg = cute.arch.make_warp_uniform(tidx // EPI_THREADS)", "t = tidx % EPI_THREADS\ngwarp = warp_idx % GROUP_WARPS",
        "if warp_idx == 0:", [f"cute.nvgpu.cpasync.prefetch_descriptor({a})" for a in atoms],
        "@cute.struct\nclass SharedStorage:", [f"{name}: {kind}" for name, kind in _storage_fields(f)],
        "storage = utils.SmemAllocator().allocate(SharedStorage)",
        f"# one stage of every operand tile; plan: tma_bytes.{f.ch.name} = {f.plan.get('tma_bytes.' + f.ch.name)}",
        f"tma_copy_bytes = {tx}",
        f"# operand ring, {ab.stages} stages: full takes {f.ab_prod_arrivals} arrival + tx bytes; "
        f"empty takes {f.ab_cons_arrivals} arrivals, one per warp of the consuming group",
        "ab_pipe = pipeline.PipelineTmaAsync.create(",
        ["num_stages=num_ab_stages,",
         f"producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {f.ab_prod_arrivals}),",
         "consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, GROUP_WARPS),",
         "tx_count=tma_copy_bytes,\nbarrier_storage=storage.ab_bars.data_ptr(),",
         "cta_layout_vmnk=cute.make_layout((1, 1, 1, 1)),\ndefer_sync=True,"],
        ")", *order]))
    for s in f.sinks:
        s.kernel_setup(w)
    if f.clc:
        w(_code([
            f"# tile ring: full takes {f.ring_prod_arrivals} arrivals (the scheduler warp); "
            f"empty takes {f.ring_cons_arrivals} (the load warp and every math thread)",
            "ring = pipeline.PipelineAsync.create(",
            ["num_stages=TILE_RING,",
             f"producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, {f.ring_prod_arrivals}),",
             "consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 + EPI_THREADS * MATH_GROUPS),",
             "barrier_storage=storage.ring_bars.data_ptr(),\ndefer_sync=True,"],
            ")", "ring_s = cute.make_tensor(storage.ring_data.data_ptr(), cute.make_layout((4, TILE_RING)))",
            "clc_bar = storage.clc_bar.data_ptr()\nclc_response = storage.clc_resp.data_ptr()",
            "if warp_idx == SCHED_WARP:", ["with cute.arch.elect_one():", ["cute.arch.mbarrier_init(clc_bar, 1)"]]]))
    w("cute.arch.mbarrier_init_fence()")
    w(f"ab = bind({f.chl.body}" + "".join(f", {n}={n}" for n in f.chl.init_params()) + ")\n"
      "ab.views(" + ", ".join(f"storage.s{t.n}.data_ptr()" for t in f.tiles) + ")")
    for s in f.sinks:
        s.kernel_bind(w)
    w(f"out = bind({f.mmal.body}, ab=ab, mC_mnl={f.others[0].acc_shape_tensor()}, tiled_mma=tiled_mma, "
      "acc_dtype=acc_dtype)")
    for s in f.sinks:
        names, values = list(s.init_params()), list(s.ctor_args())
        if len(names) != len(values):
            raise EmitError("E-EMIT", f"{s.var}: {len(names)} fields, {len(values)} values", None, "check the sink")
        skip = {f"smem_in_{x}" for x in f.in_tma} if s is f.vals else set()
        ptrs = [f"storage.{b[0]}.data_ptr()" for b in s.smem() if b[0] not in skip]
        w(f"{s.var} = bind({s.body}" + "".join(f", {n}={v}" for n, v in zip(names, values)) + ")")
        if ptrs:  # a body without buffers has no views()
            w(f"{s.var}.views({', '.join(ptrs)})")
    w(f"k_tile_cnt = cute.size(cute.local_tile(m{f.tile_a.n}, (bM, bK), (None, None, None)), mode=[3])\n"
      "cute.arch.sync_threads()")
    if f.split_k and f.split_k_static is None:
        w(f"split_k_n = cute.size({f.others[0].acc_shape_tensor()}, mode=[2])")
    if not f.clc:
        w("sched = utils.StaticPersistentTileScheduler.create(tile_sched_params, cute.arch.block_idx(), "
          "cute.arch.grid_dim())\nwork = sched.initial_work_tile_info()")
    w(_code(_load_side(f) + _math_groups(f)))


_RS = "rs = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, TILE_RING)"

# Lane 0 writes the tile into ring column ps.index; the warp commits the entry and advances.
_PUSH = ("if sched_lane == 0:\n"
         + "".join(f"    ring_s[{i}, ps.index] = tile.coord[{i}]\n" for i in range(3))
         + "    ring_s[3, ps.index] = cutlass.Int32(tile.valid)\nring.producer_commit(ps)\nps.advance()")

_QUERY = """with cute.arch.elect_one():
    cute.arch.mbarrier_arrive_and_expect_tx(clc_bar, 16)
    cute.arch.issue_clc_query(clc_bar, clc_response)
cute.arch.mbarrier_wait(clc_bar, clc_phase)
clc_phase = clc_phase ^ 1
tile = tsched.tile_from_response(clc_response)"""

_INSIDE = "cutlass.Int32(tile.coord[0] < lim_m) * cutlass.Int32(tile.coord[1] < lim_n)"


def _scheduler_warp(f):
    """The scheduler warp: cluster-launch-control answers become ring entries.

    A slot is acquired before each query, so that no running CTA cancels a pending one while the ring is full. Under
    a grouped order the grid holds padded tiles outside the problem: only tiles inside it, and invalid ones, are
    pushed, and a padded answer keeps its slot for the next answer.
    """
    if f.group <= 1:
        body = ["ring.producer_acquire(ps)", _PUSH, "while tile.valid:", ["ring.producer_acquire(ps)", _QUERY, _PUSH]]
    else:
        body = ["lim_m, lim_n, _ = tile_sched_params.tiles_mnl\nring.producer_acquire(ps)\nheld = cutlass.Int32(1)",
                f"if {_INSIDE} == 1:", [_PUSH, "held = cutlass.Int32(0)"],
                "while tile.valid:",
                ["if held == 0:", ["ring.producer_acquire(ps)\nheld = cutlass.Int32(1)"], _QUERY,
                 f"if {_INSIDE} + (1 - cutlass.Int32(tile.valid)) > 0:", [_PUSH, "held = cutlass.Int32(0)"]]]
    second = ["# a reader passes one entry beyond its tile count: push a second invalid entry",
              "ring.producer_acquire(ps)", _PUSH] if f.pingpong or f.ahead else []
    if second and not f.pingpong:
        # Cooperative: no reader passes the first invalid entry, which nobody releases; a one-slot ring would wait on
        # it forever.
        second = [second[0], "if cutlass.const_expr(TILE_RING > 1):", second[1:]]
    return [f.pdl and "cute.arch.griddepcontrol_wait()",
            "tsched = TileScheduler.create(tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim(), "
            "clc_response)\ntile = tsched.first_tile()\n"
            "ps = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, TILE_RING)\n"
            "clc_phase = cutlass.Int32(0)\nsched_lane = cute.arch.lane_idx()", *body, *second]


def _split_k_bounds(f):
    """Partition ``k_tile_cnt`` evenly across split-K slices ``tl in [0..split_k)``."""
    sk_n = "SPLIT_K" if f.split_k_static is not None else "split_k_n"
    return (
        f"sk_base = k_tile_cnt // {sk_n}\n"
        f"sk_rem = k_tile_cnt - sk_base * {sk_n}\n"
        f"k_start = tl * sk_base + cutlass.min(tl, sk_rem)\n"
        f"k_len = sk_base + cutlass.select_(tl < sk_rem, cutlass.Int32(1), cutlass.Int32(0))"
    )


def _load_side(f):
    """The load-side warps: the scheduler warp under CLC, the load warp; padding warps do nothing."""
    if f.split_k:
        call_load = (
            "ab.load_k_tile_pf(tm, tn, cutlass.Int32(0), k_start + kt, k_start + k_len, prod.index, ab_pipe.producer_get_barrier(prod))"
            if f.tma_prefetch else
            "ab.load_k_tile(tm, tn, cutlass.Int32(0), k_start + kt, prod.index, ab_pipe.producer_get_barrier(prod))"
        )
        k_loop = [
            _split_k_bounds(f),
            "for kt in cutlass.range(k_len, unroll=1):",
            ["ab_pipe.producer_acquire(prod)",
             call_load,
             "ab_pipe.producer_commit(prod)\nprod.advance()"],
        ]
    else:
        call_load = (
            "ab.load_k_tile_pf(tm, tn, tl, kt, k_tile_cnt, prod.index, ab_pipe.producer_get_barrier(prod))"
            if f.tma_prefetch else
            "ab.load_k_tile(tm, tn, tl, kt, prod.index, ab_pipe.producer_get_barrier(prod))"
        )
        k_loop = [
            "for kt in cutlass.range(k_tile_cnt, unroll=1):",
            ["ab_pipe.producer_acquire(prod)",
             call_load,
             "ab_pipe.producer_commit(prod)\nprod.advance()"],
        ]
    load = [f.pdl and "cute.arch.griddepcontrol_wait()",
            "prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, num_ab_stages)",
            f.clc and _RS, f.clc and f.read(),
            f"while {f.valid()}:",
            [f.coords(), *k_loop, f.move(), f.read()],
            "ab_pipe.producer_tail(prod)", f.pdl and f.pdl_load and "cute.arch.griddepcontrol_launch_dependents()"]
    sched = ["if warp_idx == SCHED_WARP:", _scheduler_warp(f)] if f.clc else []
    return ["if warp_idx >= LOAD_WARP:", [f.load_regs and "cute.arch.setmaxregister_decrease(LOAD_REGS)", *sched,
                                         "if warp_idx == LOAD_WARP:", load]]


def _k_block(f, drain):
    """Multiply K block ``kb`` and run ``drain``, in the order of the plan's ``recipe.mainloop``."""
    return ["out.gemm_k_block(kb)", drain] if f.gemm_first else [drain, "out.gemm_k_block(kb)"]


def _epilogue(f):
    """The epilogue of one tile: each sink after the values it needs, then the tap-only values."""
    vals = f.vals
    lines = [f.move(), f.read("nxt"), f.coords("nxt", "tm2, tn2, tl2")] if f.ahead else []
    vals.reset()
    for s in f.others:
        frame = {"tidx": "t", "warp": "gwarp"}
        if f.is_store(s):
            frame["state"] = f"epi_buffer_{s.o}"
        lines += list(vals.calls_before(s.epi, "t")) + [s.tile_call(frame)]
    for value in vals.tap_only():
        lines += list(vals.calls_before(value, "t"))
    return lines


def _math_groups(f):
    """The math groups: main loop over the operand ring, then the epilogue, per tile."""
    pp = f.pingpong
    wait = "peek = ab_pipe.consumer_try_wait(cons)\nab_pipe.consumer_wait(cons, peek)\ns = cons.index"
    release = "release_stage(ab_pipe, cons, RELEASE_FENCE)\ncons.advance()"
    last = "if cutlass.const_expr(kb == NUM_K_BLOCKS - 1):"
    if f.split_k:
        k_body = [
            wait, "ab.drain(t, s, 0)",
            "for kt in cutlass.range(k_len - 1, unroll=1):",
            ["for kb in cutlass.range_constexpr(NUM_K_BLOCKS):",
             [last, [release, wait], *_k_block(f, "ab.drain(t, s, (kb + 1) % NUM_K_BLOCKS)")]],
            "for kb in cutlass.range_constexpr(NUM_K_BLOCKS):",
            [last, [release], *_k_block(f, "if cutlass.const_expr(kb + 1 < NUM_K_BLOCKS):\n    ab.drain(t, s, kb + 1)")],
        ]
        tile = [
            f.coords(), _split_k_bounds(f), "out.acc.fill(0.0)",
            "if k_len > cutlass.Int32(0):", k_body,
            *_epilogue(f),
            not f.ahead and f.move(), f.read(), f.ahead and "first_epi = cutlass.Int32(0)",
        ]
    else:
        tile = [
            f.coords(), "out.acc.fill(0.0)", pp and "order.wait(order_state)", wait, "ab.drain(t, s, 0)",
            "for kt in cutlass.range(k_tile_cnt - 1, unroll=1):",
            ["for kb in cutlass.range_constexpr(NUM_K_BLOCKS):",
             [last, [release, wait], *_k_block(f, "ab.drain(t, s, (kb + 1) % NUM_K_BLOCKS)")]],
            "for kb in cutlass.range_constexpr(NUM_K_BLOCKS):",
            [last, [release], *_k_block(f, "if cutlass.const_expr(kb + 1 < NUM_K_BLOCKS):\n    ab.drain(t, s, kb + 1)")],
            pp and "order_state = order.arrive(order_state)\norder.wait(order_state)\n"
                   "cons = skip_tile(cons, k_tile_cnt, AB_STAGES)",
            *_epilogue(f),
            not f.ahead and f.move(), pp and f.move(), f.read(), f.ahead and "first_epi = cutlass.Int32(0)",
            pp and f.shuffles and "if gwarp == 0:\n    cute.arch.cp_async_bulk_wait_group(0, read=True)",
            pp and "order_state = order.arrive(order_state)"]
    skip = ["# group 0 takes the CTA's tiles 0, 2, 4, ...; group 1 takes 1, 3, 5, ...", "if wg == 1:",
            [f.move(), f.read(), "cons = skip_tile(cons, k_tile_cnt, AB_STAGES)"]] if pp else []
    first = "first_epi = 1 - wg  # group 0 runs the CTA's first epilogue" if pp else "first_epi = cutlass.Int32(1)"
    return ["if warp_idx < LOAD_WARP:", [
        f.mma_regs and "cute.arch.setmaxregister_increase(MMA_REGS)",
        "ab.fragments(t)\nout.make_acc(t)\n"
        "cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, num_ab_stages)",
        f.clc and _RS, f.clc and f.read(), *skip,
        *[f"epi_buffer_{s.o} = cutlass.Int32(0)" for s in f.stores], f.ahead and first,
        f.pdl and "cute.arch.griddepcontrol_wait()",
        f"while {f.valid()}:", tile,
        f.pdl and not f.pdl_load and "cute.arch.griddepcontrol_launch_dependents()",
        *[f"{q.var}.quant_tail_body(gwarp)" for q in f.shuffles]]]


def _host_inputs(prog):
    """The program's inputs as host parameters: (tensor names, scalar names), each in program order."""
    tensors, scalars = [], []
    for nm in prog.ir_input_order:
        gv = prog.values[nm]
        (scalars if gv.role == "scalar_in" else tensors).append(gv.vid)
    return tensors, scalars


def _schedule(f):
    """Host lines that set ``tile_sched_params`` and ``grid`` (section 6, step 5)."""
    first = f.others[0]
    pm = getattr(first, "pair_mode", "")
    out = first.o if (f.is_store(first) or hasattr(first, "o")) else first.c
    if pm == "compact":
        lines = [f"tiles_m, tiles_n, tiles_l = cute.zipped_divide({out}, (bM, bN // 2)).shape[1]"]
    elif pm == "expand":
        lines = [f"tiles_m, tiles_n, tiles_l = cute.zipped_divide({out}, (bM, bN * 2)).shape[1]"]
    else:
        lines = [f"tiles_m, tiles_n, tiles_l = cute.zipped_divide({out}, (bM, bN)).shape[1]"]
    counts = "(tiles_m, tiles_n, tiles_l)"
    if f.symmetric:
        lines.append("tri = tiles_m * (tiles_m + 1) // 2")
        counts = "(tri, 1, tiles_l)"
    if f.clc:
        order = "1, False" if f.symmetric else f"{f.group}, {f.raster == 'M'}"
        return lines + [f"tile_sched_params = TileGrid({counts}, (1, 1, 1), {order})",
                        "grid = tile_sched_params.launch_grid()"]
    if f.symmetric or (f.raster == "M" and f.group == 1):
        params = f"utils.PersistentTileSchedulerParams({counts}, (1, 1, 1))"
    elif f.launch:
        lines.append("cm = tiles_m * raster_m + tiles_n * (1 - raster_m)\n"
                     "cn = tiles_n * raster_m + tiles_m * (1 - raster_m)")
        params = "utils.PersistentTileSchedulerParams((cm, cn, tiles_l), (1, 1, 1), 1, True)"
    else:
        params = f"utils.PersistentTileSchedulerParams({counts}, (1, 1, 1), {f.group}, {f.raster == 'M'})"
    ctas = "max_active_clusters"
    if f.tile_schedule == "direct":
        ctas = "tri * tiles_l" if f.symmetric else "tiles_m * tiles_n * tiles_l"
        ctas = f"({ctas} + 1) // 2" if f.pingpong else ctas
    return lines + [f"tile_sched_params = {params}",
                    f"grid = utils.StaticPersistentTileScheduler.get_grid_shape(tile_sched_params, {ctas})"]


def _host(w, f, prog, params):
    tensors, scalars = _host_inputs(prog)
    mac = "cutlass.Int32" if f.plan.get("max_active_clusters") == "launch" else "cutlass.Constexpr"
    scalar_params = [
        f"{n}: cute.Tensor,"
        if prog.values[n].kind == "dscalar"
        else f"{n}: cutlass.{prog.values[n].vtype.dtype.cutlass},"
        for n in scalars
    ]
    w(_code(["@cute.jit\ndef host(",
             [*(f"{n}: cute.Tensor," for n in tensors), *scalar_params,
              f"max_active_clusters: {mac},", f.launch and "raster_m: cutlass.Int32,", "stream: cuda.CUstream,"],
             "):"]))
    with w.block():
        w(_code([*(f"{d}_dtype = {next(t.n for t in f.tiles if t.d == d)}.element_type" for d in f.dtypes),
                 f"acc_dtype = {f.acc_cutlass}",
                 *(f"{t.n}_layout = utils.LayoutEnum.from_tensor({t.n})" for t in f.tiles if not t.scale)]))
        f.mmal.host(w)
        w('info["ab_stage"] = AB_STAGES')
        for t in f.tiles:
            t.host_stage_layout(w)
        for s in f.sinks:
            s.host(w)
        for t in f.tiles:
            t.host_tma(w)
        for s in f.sinks:
            s.host_atoms(w)
        pdl = ", use_pdl=True" if f.pdl else ""
        w(_code([*_schedule(f), "kernel(", [f"{host}," for _, host in params],
                 ").launch(grid=grid, block=[THREADS, 1, 1], cluster=[1, 1, 1], stream=stream, "
                 f"min_blocks_per_mp=1{pdl})"]))


def _register():
    """Register ``emit_classic`` as the skeleton of both shapes, once every name above exists."""
    from . import gemm as emitter

    for shape in ("pingpong", "cooperative"):
        emitter.skeleton(shape)(emit_classic)


_register()
