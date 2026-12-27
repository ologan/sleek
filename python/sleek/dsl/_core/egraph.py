# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-dependency proof-carrying e-graph equality saturation engine (Layer 0).

Pure Python standard library (zero external deps, deterministic, < 1 ms saturation).
Designed for Sleek Tier-1 supercompilation over:
  - ``ScoreExpr`` & symbolic ``diff_score()`` inside ``FlexAttention`` inner loops,
  - ``StepGraph`` static autograd operator fusion (``add_rms_norm``, ``add_layer_norm``,
    ``swiglu``, ``linear_cross_entropy``, ``scale``/``neg`` folding).

Key invariants:
  - Explicit rewrite contract separation:
      * ``contract="exact"``: algebraic / bit-exact identities and exact multi-op
        fusions that preserve IEEE-754 finite semantics.
      * ``contract="fast_contract"``: opt-in floating-point algebraic & SFU
        rewrites (e.g. ``exp(x) -> exp2(x * log2(e))``, ``x / c -> x * (1 / c)``,
        associative constant folding, ``a * b + c -> fma(a, b, c)``).
  - Blackwell SM-latency & HBM-trip ``CostModel`` with DAG-aware extraction so
    shared subexpressions (e.g. ``tanh(s * k)`` in ``diff_score()``) are credited once.
  - Deterministic rule-application ``RewriteProof`` trace suitable for ``sleek.explain()``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

CONTRACT_EXACT = "exact"
CONTRACT_FAST = "fast_contract"
VALID_CONTRACTS = frozenset({CONTRACT_EXACT, CONTRACT_FAST})

LOG2E = math.log2(math.e)


# ---------------------------------------------------------------------------
# 1. Core Data Structures
# ---------------------------------------------------------------------------

def _val_key(val: Any) -> Any:
    """Hashable canonical key distinguishing ``-0.0`` vs ``+0.0``, ``NaN``, and ``bool`` vs ``int``/``float``."""
    if isinstance(val, bool):
        return ("bool", val)
    if isinstance(val, float):
        if math.isnan(val):
            return ("float_nan", math.copysign(1.0, val))
        return ("float", val, math.copysign(1.0, val))
    if isinstance(val, int):
        return ("int", val)
    return ("other", val)


def _expr_bit_equal(a: Any, b: Any) -> bool:
    """Recursive equality for nested s-expression tuples preserving ``-0.0`` vs ``+0.0`` and ``bool``."""
    if isinstance(a, tuple) and isinstance(b, tuple):
        return len(a) == len(b) and all(_expr_bit_equal(x, y) for x, y in zip(a, b, strict=True))
    return _val_key(a) == _val_key(b)


@dataclass(frozen=True, eq=False)
class ENode:
    """One hashconsed e-node inside an ``EGraph``."""

    op: str
    args: tuple[int, ...] = ()
    val: Any = None

    def _key(self) -> tuple[str, tuple[int, ...], Any]:
        return (self.op, self.args, _val_key(self.val))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ENode):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def canonicalize(self, eg: "EGraph") -> "ENode":
        if not self.args:
            return self
        return ENode(self.op, tuple(eg.find(a) for a in self.args), self.val)


@dataclass
class EClass:
    """One equivalence class of ``ENode``s with deterministic insertion order."""

    id: int
    nodes: list[ENode] = field(default_factory=list)
    _node_set: set[ENode] = field(default_factory=set, repr=False)
    parents: list[tuple[ENode, int]] = field(default_factory=list)
    const_val: float | None = None
    const_origin: int | None = None

    def add_node(self, node: ENode, origin: int | None = None) -> bool:
        if node in self._node_set:
            return False
        self._node_set.add(node)
        self.nodes.append(node)
        if (
            node.op == "const"
            and self.const_val is None
            and isinstance(node.val, (int, float))
            and not isinstance(node.val, bool)
        ):
            self.const_val = float(node.val)
            self.const_origin = origin
        return True

    def __len__(self) -> int:
        return len(self.nodes)

    def __iter__(self):
        return iter(self.nodes)


@dataclass(frozen=True)
class RewriteRule:
    """One declarative rewrite rule with an explicit numerical contract."""

    name: str
    contract: str
    reason: str
    apply_fn: Callable[["EGraph", int, ENode], list[tuple[int, str]]]

    def __post_init__(self) -> None:
        if self.contract not in VALID_CONTRACTS:
            raise ValueError(f"invalid rewrite contract {self.contract!r}; expected one of {sorted(VALID_CONTRACTS)}")


@dataclass(frozen=True)
class RewriteProof:
    """Deterministic rule-application proof entry suitable for ``sleek.explain()``."""

    rule_name: str
    contract: str
    before_str: str
    after_str: str
    cost_before: float
    cost_after: float
    detail: str = ""

    def format_line(self) -> str:
        delta = self.cost_after - self.cost_before
        sign = "+" if delta > 0 else ""
        suffix = f" ({self.detail})" if self.detail else ""
        return (
            f"[{self.contract}] {self.rule_name}: {self.before_str} -> {self.after_str} "
            f"[cost {self.cost_before:.1f} -> {self.cost_after:.1f}, {sign}{delta:.1f}]{suffix}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_name": self.rule_name,
            "contract": self.contract,
            "before_str": self.before_str,
            "after_str": self.after_str,
            "cost_before": float(self.cost_before),
            "cost_after": float(self.cost_after),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SaturationResult:
    """Structured result of e-graph equality saturation and DAG-aware extraction."""

    root: int
    extracted_expr: tuple[Any, ...]
    cost_before: float
    cost_after: float
    iterations: int
    saturated: bool
    eclasses: int
    enodes: int
    proofs: tuple[RewriteProof, ...]
    contract_used: str
    elapsed_ms: float

    @property
    def cost_saved(self) -> float:
        return round(self.cost_before - self.cost_after, 4)

    @property
    def cost_reduction_pct(self) -> float:
        if self.cost_before <= 0.0:
            return 0.0
        return round((1.0 - self.cost_after / self.cost_before) * 100.0, 2)

    def format_explain(self) -> str:
        lines = [
            f"e-graph [{self.contract_used}]: cost {self.cost_before:.1f} -> {self.cost_after:.1f} "
            f"(-{self.cost_reduction_pct:.1f}%, iters={self.iterations}, "
            f"eclasses={self.eclasses}, enodes={self.enodes}, {self.elapsed_ms:.2f} ms)"
        ]
        for p in self.proofs:
            lines.append(f"  -> {p.format_line()}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Formatting & Blackwell SM-Latency / HBM-Trip Cost Model
# ---------------------------------------------------------------------------

def _fmt_num(v: float) -> str:
    if not math.isfinite(v):
        return repr(v)
    if v == int(v) and abs(v) < 1e9:
        return f"{v:.1f}"
    return f"{v:.6g}"


def format_sexpr(expr: tuple[Any, ...]) -> str:
    """Render an s-expression tuple as concise human-readable math for proof traces."""
    op = expr[0]
    if op == "var" or op == "tensor":
        return str(expr[1])
    if op == "const":
        return _fmt_num(float(expr[1]))
    if op == "cond":
        return str(expr[1])
    if op == "neg":
        return f"(-{format_sexpr(expr[1])})"
    if op == "add" or op == "tensor_add":
        return f"({format_sexpr(expr[1])} + {format_sexpr(expr[2])})"
    if op == "sub":
        return f"({format_sexpr(expr[1])} - {format_sexpr(expr[2])})"
    if op == "mul" or op == "mul_tensor":
        return f"({format_sexpr(expr[1])} * {format_sexpr(expr[2])})"
    if op == "div":
        return f"({format_sexpr(expr[1])} / {format_sexpr(expr[2])})"
    if op == "scale" and len(expr) == 3:
        return f"scale({format_sexpr(expr[1])}, {_fmt_num(float(expr[2]))})"
    return f"{op}({', '.join(format_sexpr(a) if isinstance(a, tuple) else str(a) for a in expr[1:])})"


# Blackwell SM100/SM120 approximate latency & HBM-trip cost units
BLACKWELL_OP_COSTS: dict[str, float] = {
    # Leaves
    "var": 0.0,
    "const": 0.0,
    "cond": 0.0,
    "tensor": 0.0,
    # Scalar / ScoreExpr ALU & SFU (MUFU) costs
    "neg": 0.5,
    "abs": 0.5,
    "add": 1.0,
    "sub": 1.0,
    "mul": 1.0,
    "fma": 1.0,       # single FFMA instruction
    "min": 1.0,
    "max": 1.0,
    "where": 1.5,     # predicated selp
    "exp2": 4.0,      # native Blackwell MUFU.EX2
    "log2": 4.0,      # native Blackwell MUFU.LG2
    "div": 6.0,       # MUFU.RCP + FMUL + fixup
    "exp": 6.0,       # FMUL(log2e) + MUFU.EX2
    "tanh": 8.0,      # MUFU.TANH / rational poly
    # StepGraph HBM-trip costs (10 units ~ 1 full HBM read+write round-trip)
    "scale": 10.0,
    "tensor_add": 10.0,
    "mul_tensor": 10.0,
    "silu": 10.0,
    "rms_norm": 12.0,
    "add_rms_norm": 13.0,          # fused: saves 1 HBM round-trip vs tensor_add(10) + rms_norm(12)
    "layer_norm": 13.0,            # 2-pass mean + variance reduction + optional affine bias
    "add_layer_norm": 14.0,        # fused: saves 1 HBM round-trip vs tensor_add(10) + layer_norm(13)
    "swiglu": 11.0,                # fused: eliminates silu materialization vs silu(10) + mul(10)
    "linear": 18.0,
    "cross_entropy": 14.0,
    "linear_cross_entropy": 20.0,  # fused: avoids [M, V] logits HBM materialization vs 18 + 14
}


@dataclass(frozen=True)
class CostModel:
    """Blackwell SM-latency & HBM-trip cost model with deterministic DAG-aware extraction."""

    op_costs: dict[str, float] = field(default_factory=lambda: dict(BLACKWELL_OP_COSTS))
    default_cost: float = 2.0

    def op_cost(self, op: str) -> float:
        return float(self.op_costs.get(op, self.default_cost))

    def expr_dag_cost(self, expr: tuple[Any, ...]) -> float:
        """Compute DAG cost of ``expr`` where each unique subexpression is credited once."""
        return self.multi_expr_dag_cost((expr,))

    def multi_expr_dag_cost(self, exprs: Sequence[tuple[Any, ...]]) -> float:
        """Compute joint DAG cost across multiple roots (shared subtrees paid once)."""
        seen: set[tuple[Any, ...]] = set()
        total = 0.0

        def _walk(e: tuple[Any, ...]) -> None:
            nonlocal total
            if e in seen:
                return
            seen.add(e)
            op = e[0]
            total += self.op_cost(op)
            if op not in ("var", "const", "cond", "tensor"):
                for a in e[1:]:
                    if isinstance(a, tuple):
                        _walk(a)

        for root_expr in exprs:
            _walk(root_expr)
        return round(total, 4)

    def _compute_best_nodes(self, eg: "EGraph") -> tuple[dict[int, ENode], dict[int, float]]:
        """Bottom-up fixed-point DP with local CSE bonus and deterministic tie-breaking."""
        best_node: dict[int, ENode] = {}
        best_cost: dict[int, float] = {}
        best_depth: dict[int, int] = {}

        cids = sorted(eg.classes.keys())
        max_rounds = len(cids) + 4
        for _ in range(max_rounds):
            changed = False
            for cid in cids:
                ec = eg.classes[cid]
                for node in ec.nodes:
                    c_args = tuple(eg.find(a) for a in node.args)
                    if any(a not in best_cost for a in c_args):
                        continue
                    # Local CSE bonus: identical child e-classes inside one node paid once
                    uniq_children = tuple(dict.fromkeys(c_args))
                    cost = self.op_cost(node.op) + sum(best_cost[ch] for ch in uniq_children)
                    depth = 0 if not uniq_children else 1 + max(best_depth[ch] for ch in uniq_children)
                    prev_cost = best_cost.get(cid)
                    if prev_cost is None or cost < prev_cost - 1e-9:
                        best_cost[cid] = cost
                        best_depth[cid] = depth
                        best_node[cid] = node
                        changed = True
                    elif abs(cost - prev_cost) <= 1e-9:
                        prev_node = best_node[cid]
                        prev_args = tuple(eg.find(a) for a in prev_node.args)
                        cur_comm_rank = (
                            0
                            if (
                                node.op in ("add", "mul")
                                and len(c_args) == 2
                                and eg.const_val(c_args[1]) is not None
                                and eg.const_val(c_args[0]) is None
                            )
                            else 1
                        )
                        prev_comm_rank = (
                            0
                            if (
                                prev_node.op in ("add", "mul")
                                and len(prev_args) == 2
                                and eg.const_val(prev_args[1]) is not None
                                and eg.const_val(prev_args[0]) is None
                            )
                            else 1
                        )
                        if (depth, cur_comm_rank, node.op, len(node.args), repr(node.val)) < (
                            best_depth[cid],
                            prev_comm_rank,
                            prev_node.op,
                            len(prev_node.args),
                            repr(prev_node.val),
                        ):
                            best_depth[cid] = depth
                            best_node[cid] = node
                            changed = True
            if not changed:
                break
        return best_node, best_cost

    def _materialize(
        self,
        eg: "EGraph",
        root: int,
        best_node: dict[int, ENode],
        memo: dict[int, tuple[Any, ...]],
    ) -> tuple[Any, ...]:
        rc = eg.find(root)
        hit = memo.get(rc)
        if hit is not None:
            return hit
        node = best_node[rc]
        if node.op in ("var", "const", "cond", "tensor"):
            expr: tuple[Any, ...] = (node.op, node.val)
        elif node.val is not None:
            expr = (node.op, *(self._materialize(eg, a, best_node, memo) for a in node.args), node.val)
        else:
            expr = (node.op, *(self._materialize(eg, a, best_node, memo) for a in node.args))
        memo[rc] = expr
        return expr

    def extract(self, eg: "EGraph", root: int) -> tuple[tuple[Any, ...], float]:
        """Extract the minimum-cost expression DAG for ``root``."""
        exprs, cost = self.extract_many(eg, (root,))
        return exprs[0], cost

    def extract_many(
        self,
        eg: "EGraph",
        roots: Sequence[int],
    ) -> tuple[tuple[tuple[Any, ...], ...], float]:
        """Jointly extract minimum-cost expression DAGs sharing one e-class choice map."""
        best_node, _ = self._compute_best_nodes(eg)
        memo: dict[int, tuple[Any, ...]] = {}
        extracted = tuple(self._materialize(eg, r, best_node, memo) for r in roots)
        return extracted, self.multi_expr_dag_cost(extracted)


BLACKWELL_COST_MODEL = CostModel()


# ---------------------------------------------------------------------------
# 3. Core Union-Find E-Graph with Congruence Closure & Proof Tracking
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _UnionEvent:
    rule_name: str
    contract: str
    lhs_id: int
    rhs_id: int
    before_expr: tuple[Any, ...]
    after_expr: tuple[Any, ...]
    detail: str


class EGraph:
    """Deterministic pure-stdlib e-graph with union-find, hashconsing, and proof traces."""

    def __init__(self) -> None:
        self.parent: list[int] = []
        self.classes: dict[int, EClass] = {}
        self.hashcons: dict[ENode, int] = {}
        self.worklist: list[int] = []
        self._enode_count: int = 0
        self._events: list[_UnionEvent] = []
        self._seen_events: set[tuple[str, int, int]] = set()
        self._first_expr: dict[int, tuple[Any, ...]] = {}
        self._birth_node: dict[int, ENode] = {}
        self._node_origin: dict[ENode, int] = {}
        self._proof_adj: dict[int, list[tuple[int, int | None, tuple[tuple[int, int], ...]]]] = {}
        self._trace_reads: list[tuple[str, int]] | None = None

    def find(self, eid: int) -> int:
        root = eid
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[eid] != root:
            nxt = self.parent[eid]
            self.parent[eid] = root
            eid = nxt
        return root

    def eclass(self, eid: int) -> EClass:
        if self._trace_reads is not None:
            self._trace_reads.append(("eclass", eid))
        return self.classes[self.find(eid)]

    def num_enodes(self) -> int:
        return self._enode_count

    def const_val(self, eid: int) -> float | None:
        if self._trace_reads is not None:
            self._trace_reads.append(("const", eid))
        return self.classes[self.find(eid)].const_val

    def _repr_expr(self, eid: int, _depth: int = 0) -> tuple[Any, ...]:
        rc = self.find(eid)
        hit = self._first_expr.get(rc)
        if hit is not None:
            return hit
        if _depth > 16:
            return ("var", f"e{rc}")
        node = self.classes[rc].nodes[0]
        if node.op in ("var", "const", "cond", "tensor"):
            expr: tuple[Any, ...] = (node.op, node.val)
        elif node.val is not None:
            expr = (node.op, *(self._repr_expr(a, _depth + 1) for a in node.args), node.val)
        else:
            expr = (node.op, *(self._repr_expr(a, _depth + 1) for a in node.args))
        self._first_expr[rc] = expr
        return expr

    def add(self, node: ENode) -> int:
        cnode = node.canonicalize(self)
        hit = self.hashcons.get(cnode)
        if hit is not None:
            return self.find(hit)
        eid = len(self.parent)
        self.parent.append(eid)
        ec = EClass(id=eid)
        ec.add_node(cnode, origin=eid)
        self._enode_count += 1
        self.classes[eid] = ec
        self.hashcons[cnode] = eid
        self._birth_node[eid] = cnode
        self._node_origin[cnode] = eid
        for child in cnode.args:
            self.classes[child].parents.append((cnode, eid))
        # Cache initial representative expression for proof rendering
        if cnode.op in ("var", "const", "cond", "tensor"):
            self._first_expr[eid] = (cnode.op, cnode.val)
        elif cnode.val is not None:
            self._first_expr[eid] = (cnode.op, *(self._repr_expr(a) for a in cnode.args), cnode.val)
        else:
            self._first_expr[eid] = (cnode.op, *(self._repr_expr(a) for a in cnode.args))
        return eid

    def add_expr(self, expr: tuple[Any, ...]) -> int:
        """Intern a nested s-expression tuple into the e-graph and return its e-class ID."""
        op = expr[0]
        if op == "const":
            v = expr[1]
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                v = float(v)
            return self.add(ENode(op, (), v))
        if op in ("var", "cond", "tensor"):
            return self.add(ENode(op, (), expr[1]))
        # Optional trailing non-tuple metadata payload (e.g. ("scale", x, 0.5))
        if len(expr) >= 2 and not isinstance(expr[-1], tuple):
            arg_ids = tuple(self.add_expr(a) for a in expr[1:-1])
            return self.add(ENode(op, arg_ids, expr[-1]))
        arg_ids = tuple(self.add_expr(a) for a in expr[1:])
        return self.add(ENode(op, arg_ids))

    def union(
        self,
        a: int,
        b: int,
        *,
        rule: str = "",
        contract: str = CONTRACT_EXACT,
        detail: str = "",
        _src_id: int | None = None,
        _dst_id: int | None = None,
        _dep_pairs: tuple[tuple[int, int], ...] = (),
    ) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        ev_idx: int | None = None
        if rule:
            key = (rule, min(ra, rb), max(ra, rb))
            if key not in self._seen_events:
                self._seen_events.add(key)
                ev_idx = len(self._events)
                self._events.append(
                    _UnionEvent(
                        rule_name=rule,
                        contract=contract,
                        lhs_id=ra,
                        rhs_id=rb,
                        before_expr=self._repr_expr(ra),
                        after_expr=self._repr_expr(rb),
                        detail=detail,
                    )
                )
        u = _src_id if (_src_id is not None and self.find(_src_id) == ra) else ra
        v = _dst_id if (_dst_id is not None and self.find(_dst_id) == rb) else rb
        self._proof_adj.setdefault(u, []).append((v, ev_idx, _dep_pairs))
        self._proof_adj.setdefault(v, []).append((u, ev_idx, _dep_pairs))
        # Deterministic union: keep the lower canonical ID as root
        if rb < ra:
            ra, rb = rb, ra
        self.parent[rb] = ra
        ec_a = self.classes[ra]
        ec_b = self.classes.pop(rb)
        added = 0
        for node in ec_b.nodes:
            if ec_a.add_node(node, origin=self._node_origin.get(node)):
                added += 1
        self._enode_count += added - len(ec_b.nodes)
        if ec_a.const_val is None and ec_b.const_val is not None:
            ec_a.const_val = ec_b.const_val
            ec_a.const_origin = ec_b.const_origin
        ec_a.parents.extend(ec_b.parents)
        self.worklist.append(ra)
        return ra

    def rebuild(self) -> None:
        """Restore congruence invariant across all merged e-classes."""
        while self.worklist:
            todo = sorted({self.find(e) for e in self.worklist})
            self.worklist.clear()
            for cid in todo:
                self._repair(cid)

    def _canonicalize_nodes(self, cid: int) -> None:
        r = self.find(cid)
        ec = self.classes[r]
        old_len = len(ec.nodes)
        new_nodes: list[ENode] = []
        new_set: set[ENode] = set()
        collisions: list[tuple[int, int, int]] = []
        for n in ec.nodes:
            n_oid = self._node_origin.get(n, r)
            cn = n.canonicalize(self)
            if cn != n:
                self.hashcons.pop(n, None)
            if cn not in self._node_origin:
                self._node_origin[cn] = n_oid
            if cn not in new_set:
                new_set.add(cn)
                new_nodes.append(cn)
            existing = self.hashcons.get(cn)
            if existing is not None and self.find(existing) != r:
                c_oid = self._node_origin.get(cn, existing)
                collisions.append((existing, n_oid, c_oid))
            else:
                self.hashcons[cn] = r
        ec.nodes = new_nodes
        ec._node_set = new_set
        self._enode_count += len(new_nodes) - old_len
        for other, n_oid, c_oid in collisions:
            self.union(r, other, _src_id=n_oid, _dst_id=c_oid)

    def _repair(self, cid: int) -> None:
        cid = self.find(cid)
        ec = self.classes[cid]
        old_parents = ec.parents
        ec.parents = []
        new_parents: dict[ENode, int] = {}
        touched_parents: set[int] = set()
        for pnode, pclass in old_parents:
            p_oid = self._node_origin.get(pnode, pclass)
            cp = pnode.canonicalize(self)
            if cp != pnode:
                self.hashcons.pop(pnode, None)
            pc = self.find(pclass)
            existing = self.hashcons.get(cp)
            if existing is not None and self.find(existing) != self.find(pc):
                c_oid = self._node_origin.get(cp, existing)
                pc = self.union(pc, existing, _src_id=p_oid, _dst_id=c_oid)
            if cp in new_parents and self.find(new_parents[cp]) != self.find(pc):
                c_oid = self._node_origin.get(cp, new_parents[cp])
                pc = self.union(pc, new_parents[cp], _src_id=p_oid, _dst_id=c_oid)
            root_pc = self.find(pc)
            if cp not in self._node_origin:
                self._node_origin[cp] = p_oid
            new_parents[cp] = root_pc
            self.hashcons[cp] = root_pc
            if cp != pnode:
                touched_parents.add(root_pc)

        r = self.find(cid)
        rec = self.classes[r]
        if not rec.parents:
            rec.parents = list(new_parents.items())
        else:
            dedup: dict[tuple[ENode, int], None] = {}
            for pn, pc_val in rec.parents:
                dedup[(pn, self.find(pc_val))] = None
            for pn, pc_val in new_parents.items():
                dedup[(pn, self.find(pc_val))] = None
            rec.parents = list(dedup.keys())

        self._canonicalize_nodes(r)
        for pc_id in sorted(touched_parents):
            self._canonicalize_nodes(pc_id)

    def saturate(
        self,
        rules: Sequence[RewriteRule],
        *,
        max_iters: int = 8,
        allow_fast_contract: bool = False,
        max_nodes: int = 4096,
    ) -> tuple[int, bool]:
        """Run deterministic equality saturation until fixed point or ``max_iters``."""
        active_rules = [r for r in rules if allow_fast_contract or r.contract == CONTRACT_EXACT]
        iters = 0
        saturated = False
        for it in range(1, max_iters + 1):
            iters = it
            hit_limit = False
            matches: list[tuple[int, int, RewriteRule, str, int, tuple[tuple[int, int], ...]]] = []
            # Snapshot classes & nodes in deterministic ID order before applying unions
            snapshot = [(cid, list(self.classes[cid].nodes)) for cid in sorted(self.classes.keys())]
            for cid, nodes in snapshot:
                if self._enode_count >= max_nodes:
                    hit_limit = True
                    break
                for node in nodes:
                    if self._enode_count >= max_nodes:
                        hit_limit = True
                        break
                    node_oid = self._node_origin.get(node, cid)
                    for rule in active_rules:
                        if self._enode_count >= max_nodes:
                            hit_limit = True
                            break
                        reads: list[tuple[str, int]] = []
                        self._trace_reads = reads
                        try:
                            results = rule.apply_fn(self, cid, node)
                        finally:
                            self._trace_reads = None
                        for new_id, detail in results:
                            if self.find(new_id) != self.find(cid):
                                deps: list[tuple[int, int]] = []
                                new_bn = self._birth_node.get(new_id)
                                new_arg_roots = (
                                    {self.find(na) for na in new_bn.args} if new_bn is not None else set()
                                )
                                new_root = self.find(new_id)
                                for kind, r_eid in reads:
                                    rc_r = self.find(r_eid)
                                    rec_r = self.classes[rc_r]
                                    if kind == "const":
                                        if (
                                            rec_r.const_val is not None
                                            and rec_r.const_origin is not None
                                            and rec_r.const_origin != r_eid
                                        ):
                                            deps.append((r_eid, rec_r.const_origin))
                                    else:
                                        for xn in rec_r.nodes:
                                            x_oid = self._node_origin.get(xn)
                                            if x_oid is None or x_oid == r_eid:
                                                continue
                                            if any(
                                                self.find(ch) == new_root or self.find(ch) in new_arg_roots
                                                for ch in xn.args
                                            ):
                                                deps.append((r_eid, x_oid))
                                matches.append(
                                    (cid, new_id, rule, detail, node_oid, tuple(dict.fromkeys(deps)))
                                )
                    if hit_limit:
                        break
                if hit_limit:
                    break
            merges = 0
            for old_id, new_id, rule, detail, node_oid, dep_pairs in matches:
                if self.find(old_id) != self.find(new_id):
                    self.union(
                        old_id,
                        new_id,
                        rule=rule.name,
                        contract=rule.contract,
                        detail=detail,
                        _src_id=node_oid,
                        _dst_id=new_id,
                        _dep_pairs=dep_pairs,
                    )
                    merges += 1
            if merges > 0:
                self.rebuild()
            if merges == 0 and not hit_limit:
                saturated = True
                break
            if hit_limit or self._enode_count >= max_nodes:
                break
        return iters, saturated

    def _collect_extracted_event_indices(
        self,
        roots: Sequence[int],
        best_nodes: dict[int, ENode],
    ) -> set[int]:
        """Trace the spanning-tree proof paths from ``roots`` to their extracted nodes."""
        used_events: set[int] = set()
        seen_pairs: set[tuple[int, int]] = set()
        seen_origs: set[int] = set()

        def _collect_path(start: int, goal: int) -> None:
            if start == goal or self.find(start) != self.find(goal):
                return
            pkey = (min(start, goal), max(start, goal))
            if pkey in seen_pairs:
                return
            seen_pairs.add(pkey)
            # BFS over the union spanning tree (unique simple path)
            prev: dict[int, tuple[int, int | None, tuple[tuple[int, int], ...]] | None] = {start: None}
            queue: list[int] = [start]
            qi = 0
            found = False
            while qi < len(queue):
                cur = queue[qi]
                qi += 1
                if cur == goal:
                    found = True
                    break
                for nxt, ev_idx, deps in self._proof_adj.get(cur, ()):
                    if nxt not in prev:
                        prev[nxt] = (cur, ev_idx, deps)
                        queue.append(nxt)
            if not found:
                return
            cur = goal
            while cur != start:
                step = prev[cur]
                if step is None:
                    break
                parent_id, ev_idx, deps = step
                if ev_idx is not None:
                    used_events.add(ev_idx)
                    for da, db in deps:
                        _collect_path(da, db)
                else:
                    # Congruence edge: justify pairwise argument equivalence
                    bu = self._birth_node.get(parent_id)
                    bv = self._birth_node.get(cur)
                    if bu is not None and bv is not None and bu.op == bv.op and len(bu.args) == len(bv.args):
                        for au, av in zip(bu.args, bv.args, strict=True):
                            _collect_path(au, av)
                cur = parent_id

        def _walk_dag(orig_id: int) -> None:
            if orig_id in seen_origs:
                return
            seen_origs.add(orig_id)
            rc = self.find(orig_id)
            bn = best_nodes[rc]
            chosen_id = self._node_origin.get(bn, rc)
            _collect_path(orig_id, chosen_id)
            chosen_bn = self._birth_node.get(chosen_id, bn)
            for child in chosen_bn.args:
                _walk_dag(child)

        for r in roots:
            _walk_dag(r)
        return used_events

    def build_proofs(
        self,
        cost_model: CostModel = BLACKWELL_COST_MODEL,
        *,
        roots: Sequence[int] | None = None,
        best_nodes: dict[int, ENode] | None = None,
    ) -> tuple[RewriteProof, ...]:
        """Build deterministic ``RewriteProof`` entries from recorded rewrite unions.

        When ``roots`` is provided, filters proofs to rules reachable along the extracted
        DAG's proof paths so rejected speculative rewrites never pollute ``contract_used``.
        """
        allowed_indices: set[int] | None = None
        if roots is not None:
            bn = best_nodes if best_nodes is not None else cost_model._compute_best_nodes(self)[0]
            allowed_indices = self._collect_extracted_event_indices(roots, bn)
        proofs: list[RewriteProof] = []
        seen: set[tuple[str, str, str]] = set()
        for idx, ev in enumerate(self._events):
            if allowed_indices is not None and idx not in allowed_indices:
                continue
            b_str = format_sexpr(ev.before_expr)
            a_str = format_sexpr(ev.after_expr)
            if b_str == a_str:
                continue
            key = (ev.rule_name, b_str, a_str)
            if key in seen:
                continue
            seen.add(key)
            proofs.append(
                RewriteProof(
                    rule_name=ev.rule_name,
                    contract=ev.contract,
                    before_str=b_str,
                    after_str=a_str,
                    cost_before=cost_model.expr_dag_cost(ev.before_expr),
                    cost_after=cost_model.expr_dag_cost(ev.after_expr),
                    detail=ev.detail,
                )
            )
        return tuple(proofs)

    def run(
        self,
        expr: tuple[Any, ...],
        rules: Sequence[RewriteRule],
        *,
        cost_model: CostModel = BLACKWELL_COST_MODEL,
        allow_fast_contract: bool = False,
        max_iters: int = 8,
        max_nodes: int = 4096,
    ) -> SaturationResult:
        """Intern ``expr``, saturate under ``rules``, extract minimum-cost DAG, and return proofs."""
        t0 = time.perf_counter()
        cost_before = cost_model.expr_dag_cost(expr)
        root = self.add_expr(expr)
        iters, saturated = self.saturate(
            rules,
            max_iters=max_iters,
            allow_fast_contract=allow_fast_contract,
            max_nodes=max_nodes,
        )
        best_nodes, _ = cost_model._compute_best_nodes(self)
        memo: dict[int, tuple[Any, ...]] = {}
        extracted = cost_model._materialize(self, root, best_nodes, memo)
        cost_after = cost_model.expr_dag_cost(extracted)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        proofs = (
            ()
            if _expr_bit_equal(extracted, expr)
            else self.build_proofs(cost_model, roots=(root,), best_nodes=best_nodes)
        )
        contract_used = CONTRACT_FAST if any(p.contract == CONTRACT_FAST for p in proofs) else CONTRACT_EXACT
        return SaturationResult(
            root=self.find(root),
            extracted_expr=extracted,
            cost_before=cost_before,
            cost_after=cost_after,
            iterations=iters,
            saturated=saturated,
            eclasses=len(self.classes),
            enodes=self.num_enodes(),
            proofs=proofs,
            contract_used=contract_used,
            elapsed_ms=round(elapsed_ms, 3),
        )


# ---------------------------------------------------------------------------
# 4. Standard Rule Libraries (Scalar / ScoreExpr & StepGraph)
# ---------------------------------------------------------------------------

_FP32_MIN_NORMAL_POW2 = math.ldexp(1.0, -126)
_FP32_MAX_NORMAL_POW2 = math.ldexp(1.0, 126)


def _is_exact_pow2(val: float) -> bool:
    """True iff ``val`` is an exact FP32 normal power of 2 whose reciprocal is also FP32 normal."""
    if val == 0.0 or not math.isfinite(val):
        return False
    av = abs(val)
    if av < _FP32_MIN_NORMAL_POW2 or av > _FP32_MAX_NORMAL_POW2:
        return False
    m, _e = math.frexp(av)
    return m == 0.5 and math.isfinite(1.0 / val)


def build_scalar_rules(
    *,
    include_fma: bool = True,
    include_exp: bool = True,
) -> list[RewriteRule]:
    """Build standard scalar algebraic & Blackwell SFU rules (``exact`` vs ``fast_contract``)."""

    def r_const_fold(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op in ("var", "const", "cond", "tensor", "where") or not n.args:
            return []
        cvals = [eg.const_val(a) for a in n.args]
        if any(v is None for v in cvals):
            return []
        vals = [float(v) for v in cvals]
        res: float | None = None
        try:
            if n.op == "add":
                res = vals[0] + vals[1]
            elif n.op == "sub":
                res = vals[0] - vals[1]
            elif n.op == "mul":
                res = vals[0] * vals[1]
            elif n.op == "div" and vals[1] != 0.0:
                res = vals[0] / vals[1]
            elif n.op == "min":
                res = min(vals[0], vals[1])
            elif n.op == "max":
                res = max(vals[0], vals[1])
            elif n.op == "neg":
                res = -vals[0]
            elif n.op == "abs":
                res = abs(vals[0])
            elif n.op == "tanh":
                res = math.tanh(vals[0])
            elif n.op == "log2" and vals[0] > 0.0:
                res = math.log2(vals[0])
            elif n.op == "exp2":
                res = 2.0 ** vals[0]
            elif n.op == "exp":
                res = math.exp(vals[0])
            elif n.op == "fma":
                res = math.fma(vals[0], vals[1], vals[2]) if hasattr(math, "fma") else (vals[0] * vals[1] + vals[2])
        except (OverflowError, ValueError, ZeroDivisionError):
            return []
        if res is None or not math.isfinite(res):
            return []
        nid = eg.add(ENode("const", (), float(res)))
        return [(nid, f"fold {n.op} -> {_fmt_num(res)}")]

    def r_algebraic_id(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        """Strictly IEEE-754 bit-exact identities (preserves NaN, Inf, and signed zero)."""
        out: list[tuple[int, str]] = []
        if n.op == "mul":
            a, b = n.args
            ca, cb = eg.const_val(a), eg.const_val(b)
            if ca == 1.0:
                out.append((b, "1 * x -> x"))
            if cb == 1.0:
                out.append((a, "x * 1 -> x"))
            if ca == -1.0:
                out.append((eg.add(ENode("neg", (b,))), "-1 * x -> -x"))
            if cb == -1.0:
                out.append((eg.add(ENode("neg", (a,))), "x * -1 -> -x"))
        elif n.op == "div":
            a, b = n.args
            cb = eg.const_val(b)
            if cb == 1.0:
                out.append((a, "x / 1 -> x"))
            elif cb == -1.0:
                out.append((eg.add(ENode("neg", (a,))), "x / -1 -> -x"))
            elif cb is not None and _is_exact_pow2(cb):
                inv = eg.add(ENode("const", (), 1.0 / cb))
                out.append((eg.add(ENode("mul", (a, inv))), f"exact pow2 div x / {cb:g} -> x * {1.0 / cb:g}"))
        elif n.op == "neg":
            (x,) = n.args
            for xn in list(eg.eclass(x).nodes):
                if xn.op == "neg":
                    out.append((xn.args[0], "--x -> x"))
        elif n.op == "abs":
            (x,) = n.args
            for xn in list(eg.eclass(x).nodes):
                if xn.op == "abs":
                    out.append((x, "abs(abs(x)) -> abs(x)"))
                elif xn.op == "neg":
                    out.append((eg.add(ENode("abs", (xn.args[0],))), "abs(-x) -> abs(x)"))
        elif n.op in ("min", "max"):
            a, b = n.args
            if eg.find(a) == eg.find(b):
                out.append((a, f"{n.op}(x, x) -> x"))
        elif n.op == "where":
            _c, t, f = n.args
            if eg.find(t) == eg.find(f):
                out.append((t, "where(c, x, x) -> x"))
        return out

    def r_fast_zero_id(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        """Fast-math zero-absorbing and signed-zero identities (opt-in ``fast_contract`` only)."""
        out: list[tuple[int, str]] = []
        if n.op == "add":
            a, b = n.args
            if eg.const_val(a) == 0.0:
                out.append((b, "0 + x -> x"))
            if eg.const_val(b) == 0.0:
                out.append((a, "x + 0 -> x"))
        elif n.op == "sub":
            a, b = n.args
            if eg.const_val(b) == 0.0:
                out.append((a, "x - 0 -> x"))
            if eg.const_val(a) == 0.0:
                out.append((eg.add(ENode("neg", (b,))), "0 - x -> -x"))
        elif n.op == "mul":
            a, b = n.args
            ca, cb = eg.const_val(a), eg.const_val(b)
            if ca == 0.0 or cb == 0.0:
                out.append((eg.add(ENode("const", (), 0.0)), "x * 0 -> 0"))
        elif n.op == "div":
            a, b = n.args
            ca, cb = eg.const_val(a), eg.const_val(b)
            if ca == 0.0 and (cb is None or cb != 0.0):
                out.append((eg.add(ENode("const", (), 0.0)), "0 / x -> 0"))
        return out

    def r_fold_neg_const(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "mul":
            return []
        a, b = n.args
        ca, cb = eg.const_val(a), eg.const_val(b)
        out: list[tuple[int, str]] = []
        if cb is not None:
            for an in list(eg.eclass(a).nodes):
                if an.op == "neg":
                    nc = eg.add(ENode("const", (), -cb))
                    out.append((eg.add(ENode("mul", (an.args[0], nc))), f"(-x) * {cb:g} -> x * {-cb:g}"))
        if ca is not None:
            for bn in list(eg.eclass(b).nodes):
                if bn.op == "neg":
                    nc = eg.add(ENode("const", (), -ca))
                    out.append((eg.add(ENode("mul", (bn.args[0], nc))), f"{ca:g} * (-x) -> x * {-ca:g}"))
        return out

    def r_comm_const_rhs(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op not in ("add", "mul"):
            return []
        a, b = n.args
        if eg.const_val(a) is not None and eg.const_val(b) is None:
            return [(eg.add(ENode(n.op, (b, a))), f"canonicalize c {n.op} x -> x {n.op} c")]
        return []

    def r_div_const_to_mul(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "div":
            return []
        a, b = n.args
        cb = eg.const_val(b)
        if cb is None or cb == 0.0 or cb == 1.0 or cb == -1.0 or _is_exact_pow2(cb):
            return []
        inv_v = 1.0 / cb
        if not math.isfinite(inv_v):
            return []
        inv = eg.add(ENode("const", (), inv_v))
        return [(eg.add(ENode("mul", (a, inv))), f"x / {_fmt_num(cb)} -> x * {_fmt_num(inv_v)}")]

    def r_reassoc_const_mul(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "mul":
            return []
        a, b = n.args
        ca, cb = eg.const_val(a), eg.const_val(b)
        out: list[tuple[int, str]] = []

        def _combine(inner_x: int, c1: float, c2: float) -> None:
            prod = c1 * c2
            if not math.isfinite(prod):
                return
            if abs(prod - 1.0) <= 1e-12:
                out.append((inner_x, f"cancel reciprocal {_fmt_num(c1)} * {_fmt_num(c2)} -> 1"))
            elif abs(prod + 1.0) <= 1e-12:
                out.append((eg.add(ENode("neg", (inner_x,))), f"cancel neg reciprocal {_fmt_num(c1)} * {_fmt_num(c2)} -> -1"))
            else:
                k = eg.add(ENode("const", (), prod))
                out.append((eg.add(ENode("mul", (inner_x, k))), f"fold constants {_fmt_num(c1)} * {_fmt_num(c2)} -> {_fmt_num(prod)}"))

        if cb is not None:
            for an in list(eg.eclass(a).nodes):
                if an.op == "mul":
                    x, y = an.args
                    cx, cy = eg.const_val(x), eg.const_val(y)
                    if cy is not None:
                        _combine(x, cy, cb)
                    elif cx is not None:
                        _combine(y, cx, cb)
        if ca is not None:
            for bn in list(eg.eclass(b).nodes):
                if bn.op == "mul":
                    x, y = bn.args
                    cx, cy = eg.const_val(x), eg.const_val(y)
                    if cy is not None:
                        _combine(x, ca, cy)
                    elif cx is not None:
                        _combine(y, ca, cx)
        return out

    def r_reassoc_const_add(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        if n.op == "add":
            a, b = n.args
            cb = eg.const_val(b)
            if cb is not None:
                for an in list(eg.eclass(a).nodes):
                    if an.op == "add":
                        c2 = eg.const_val(an.args[1])
                        if c2 is not None:
                            s = c2 + cb
                            if math.isfinite(s):
                                k = eg.add(ENode("const", (), s))
                                out.append((eg.add(ENode("add", (an.args[0], k))), f"(x + {c2:g}) + {cb:g} -> x + {s:g}"))
                    elif an.op == "sub":
                        c2 = eg.const_val(an.args[1])
                        if c2 is not None:
                            s = cb - c2
                            if math.isfinite(s):
                                k = eg.add(ENode("const", (), s))
                                out.append((eg.add(ENode("add", (an.args[0], k))), f"(x - {c2:g}) + {cb:g} -> x + {s:g}"))
        elif n.op == "sub":
            a, b = n.args
            cb = eg.const_val(b)
            if cb is not None:
                for an in list(eg.eclass(a).nodes):
                    if an.op == "add":
                        c2 = eg.const_val(an.args[1])
                        if c2 is not None:
                            s = c2 - cb
                            if math.isfinite(s):
                                k = eg.add(ENode("const", (), s))
                                out.append((eg.add(ENode("add", (an.args[0], k))), f"(x + {c2:g}) - {cb:g} -> x + {s:g}"))
                    elif an.op == "sub":
                        c2 = eg.const_val(an.args[1])
                        if c2 is not None:
                            s = c2 + cb
                            if math.isfinite(s):
                                k = eg.add(ENode("const", (), s))
                                out.append((eg.add(ENode("sub", (an.args[0], k))), f"(x - {c2:g}) - {cb:g} -> x - {s:g}"))
        return out

    def r_distrib_const_add(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        # Guarded distribution: (a + b) * c -> (a * c) + (b * c) only when c is const and
        # at least one summand is a const or a const-scaled product (unlocks constant folding
        # without combinatorial blowup on arbitrary sums).
        if n.op != "mul":
            return []
        a, b = n.args
        cb = eg.const_val(b)
        if cb is None:
            return []

        def _has_const_factor(eid: int) -> bool:
            if eg.const_val(eid) is not None:
                return True
            for sn in eg.eclass(eid).nodes:
                if sn.op == "mul" and (eg.const_val(sn.args[0]) is not None or eg.const_val(sn.args[1]) is not None):
                    return True
            return False

        out: list[tuple[int, str]] = []
        for an in list(eg.eclass(a).nodes):
            if an.op == "add":
                x, y = an.args
                if _has_const_factor(x) and _has_const_factor(y):
                    m1 = eg.add(ENode("mul", (x, b)))
                    m2 = eg.add(ENode("mul", (y, b)))
                    out.append((eg.add(ENode("add", (m1, m2))), f"(a + b) * {_fmt_num(cb)} -> a*{_fmt_num(cb)} + b*{_fmt_num(cb)}"))
        return out

    def r_exp_to_exp2(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "exp":
            return []
        (x,) = n.args
        c_l2e = eg.add(ENode("const", (), LOG2E))
        scaled = eg.add(ENode("mul", (x, c_l2e)))
        return [(eg.add(ENode("exp2", (scaled,))), "exp(x) -> exp2(x * log2(e)) [MUFU.EX2]")]

    def r_fma_contract(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "add":
            return []
        a, b = n.args
        out: list[tuple[int, str]] = []
        for an in list(eg.eclass(a).nodes):
            if an.op == "mul":
                out.append((eg.add(ENode("fma", (an.args[0], an.args[1], b))), "a * b + c -> fma(a, b, c)"))
        for bn in list(eg.eclass(b).nodes):
            if bn.op == "mul":
                out.append((eg.add(ENode("fma", (bn.args[0], bn.args[1], a))), "c + a * b -> fma(a, b, c)"))
        return out

    rules: list[RewriteRule] = [
        RewriteRule("const_fold", CONTRACT_EXACT, "Compile-time IEEE-754 constant folding", r_const_fold),
        RewriteRule("algebraic_id", CONTRACT_EXACT, "Bit-exact algebraic & identity simplification", r_algebraic_id),
        RewriteRule("fold_neg_const", CONTRACT_EXACT, "Bit-exact sign fold into constant factor", r_fold_neg_const),
        RewriteRule("comm_const_rhs", CONTRACT_EXACT, "Canonicalize commutative constant to RHS for CSE", r_comm_const_rhs),
        RewriteRule("fast_zero_id", CONTRACT_FAST, "Fast-math zero-absorbing and signed-zero identities", r_fast_zero_id),
        RewriteRule("div_const_to_mul", CONTRACT_FAST, "Replace constant division with reciprocal multiply", r_div_const_to_mul),
        RewriteRule("reassoc_const_mul", CONTRACT_FAST, "Associative constant-factor folding", r_reassoc_const_mul),
        RewriteRule("reassoc_const_add", CONTRACT_FAST, "Associative constant-offset folding", r_reassoc_const_add),
        RewriteRule("distrib_const_add", CONTRACT_FAST, "Distribute constant factor over constant-scaled sum", r_distrib_const_add),
    ]
    if include_exp:
        rules.append(RewriteRule("exp_to_exp2", CONTRACT_FAST, "Native Blackwell MUFU.EX2 lowering", r_exp_to_exp2))
    if include_fma:
        rules.append(RewriteRule("fma_contract", CONTRACT_FAST, "Fuse multiply-add into single FFMA", r_fma_contract))
    return rules


def build_stepgraph_rules() -> list[RewriteRule]:
    """Build exact-contract ``StepGraph`` cross-op fusion & folding rules (saves HBM trips)."""

    def r_fuse_add_rms_norm(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "rms_norm":
            return []
        x_id, w_id = n.args
        out: list[tuple[int, str]] = []
        for xn in list(eg.eclass(x_id).nodes):
            if xn.op == "tensor_add":
                out.append(
                    (
                        eg.add(ENode("add_rms_norm", (xn.args[0], xn.args[1], w_id), n.val)),
                        "rms_norm(x + r, w) -> add_rms_norm(x, r, w) [saves 1 HBM trip]",
                    )
                )
        return out

    def r_fuse_add_layer_norm(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "layer_norm" or len(n.args) not in (2, 3):
            return []
        x_id = n.args[0]
        rest = n.args[1:]
        out: list[tuple[int, str]] = []
        for xn in list(eg.eclass(x_id).nodes):
            if xn.op == "tensor_add":
                out.append(
                    (
                        eg.add(ENode("add_layer_norm", (xn.args[0], xn.args[1], *rest), n.val)),
                        "layer_norm(x + r, w[, b]) -> add_layer_norm(x, r, w[, b]) [saves 1 HBM trip]",
                    )
                )
        return out

    def r_fuse_swiglu(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "mul_tensor":
            return []
        a_id, b_id = n.args
        out: list[tuple[int, str]] = []
        for s_id, u_id in ((a_id, b_id), (b_id, a_id)):
            for sn in list(eg.eclass(s_id).nodes):
                if sn.op == "silu":
                    out.append(
                        (
                            eg.add(ENode("swiglu", (sn.args[0], u_id))),
                            "silu(g) * u -> swiglu(g, u) [eliminates silu materialization]",
                        )
                    )
        return out

    def r_fuse_linear_xent(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "cross_entropy":
            return []
        logits_id, targets_id = n.args
        out: list[tuple[int, str]] = []
        for ln in list(eg.eclass(logits_id).nodes):
            if ln.op == "linear" and not bool(ln.val) and len(ln.args) == 2:
                out.append(
                    (
                        eg.add(ENode("linear_cross_entropy", (ln.args[0], ln.args[1], targets_id))),
                        "cross_entropy(linear(h, w), t) -> linear_cross_entropy(h, w, t)",
                    )
                )
        return out

    def r_fold_scale_scale(eg: EGraph, cid: int, n: ENode) -> list[tuple[int, str]]:
        if n.op != "scale" or not isinstance(n.val, (int, float)) or isinstance(n.val, bool):
            return []
        (inner_id,) = n.args
        f2 = float(n.val)
        if not math.isfinite(f2) or f2 == 0.0 or abs(f2) > 3.3895e38 or abs(f2) < 1.18e-38:
            return []
        out: list[tuple[int, str]] = []
        for xn in list(eg.eclass(inner_id).nodes):
            if xn.op == "scale" and isinstance(xn.val, (int, float)) and not isinstance(xn.val, bool):
                f1 = float(xn.val)
                if not math.isfinite(f1) or f1 == 0.0 or abs(f1) > 3.3895e38 or abs(f1) < 1.18e-38:
                    continue
                prod = f1 * f2
                if math.isfinite(prod) and 1.18e-38 <= abs(prod) <= 3.3895e38:
                    out.append(
                        (
                            eg.add(ENode("scale", (xn.args[0],), prod)),
                            f"scale(scale(x, {f1:g}), {f2:g}) -> scale(x, {prod:g})",
                        )
                    )
        return out

    return [
        RewriteRule("fuse_add_rms_norm", CONTRACT_EXACT, "Fuse residual add + RMSNorm", r_fuse_add_rms_norm),
        RewriteRule("fuse_add_layer_norm", CONTRACT_EXACT, "Fuse residual add + LayerNorm", r_fuse_add_layer_norm),
        RewriteRule("fuse_swiglu", CONTRACT_EXACT, "Fuse silu(g) * u into SwiGLU", r_fuse_swiglu),
        RewriteRule("fuse_linear_cross_entropy", CONTRACT_EXACT, "Fuse linear + cross_entropy", r_fuse_linear_xent),
        RewriteRule("fold_scale_scale", CONTRACT_EXACT, "Fold consecutive scale/neg chains", r_fold_scale_scale),
    ]


__all__ = [
    "BLACKWELL_COST_MODEL",
    "BLACKWELL_OP_COSTS",
    "CONTRACT_EXACT",
    "CONTRACT_FAST",
    "LOG2E",
    "VALID_CONTRACTS",
    "CostModel",
    "EClass",
    "EGraph",
    "ENode",
    "RewriteProof",
    "RewriteRule",
    "SaturationResult",
    "build_scalar_rules",
    "build_stepgraph_rules",
    "format_sexpr",
]
