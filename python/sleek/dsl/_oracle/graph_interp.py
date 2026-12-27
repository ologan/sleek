# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single node-by-node ``ProgramGraph`` interpreter (Step 4).

``eval_graph`` is the sole interpreter entry for Sleek programs and ``ProgramGraph`` objects.
Every node class in ``ProgramGraph``'s closed op set has an explicit ``NodeRule(exact, bound)``
registered in ``NODE_RULES``. Any unregistered op class raises ``EmitError("E-INTERP", ...)``
with no fall-through.

``model_oracles.py`` and ``cub_ops.py`` are imported exclusively through this module's
``NODE_RULES`` dispatch table.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable

import numpy as np

from .._core.base import EmitError, dt
from .._core.graph.nodes import (
    AttentionOp,
    FamilyOp,
    GatherOp,
    MapOp,
    ModelMacroOp,
    ProductOp,
    QuantiseOp,
    ReduceOp,
    ScanOp,
    StoreOp,
    TapOp,
    TensorDecl,
)
from .._core.graph.program import ProgramGraph
from . import cub_ops as _cub_ops
from . import interp as _interp
from . import model_oracles as _mo

# Canonical re-exports so _oracle.model_oracles is imported solely through graph_interp.
attention_prefill_oracle = _mo.attention_prefill_oracle
attn_bwd_gqa_f64 = _mo.attn_bwd_gqa_f64
eval_cond_numpy = _mo.eval_cond_numpy


def _bad(msg: str, fix: str) -> EmitError:
    return EmitError("E-INTERP", msg, None, fix)


# --------------------------------------------------------------------------- Evaluation State & Rule Table
@dataclass
class EvalState:
    """Mutable per-evaluation state threaded through ``NODE_RULES``."""

    graph: ProgramGraph
    given: dict[str, Any]
    mode: str                                 # "exact" | "bound"
    model: Any                                # interp.Model
    acc_arr: Any = None
    blocks: dict[str, Any] | None = None
    ctas: tuple[int, int] | None = None
    bins: int | None = None
    dual_meta: Any = None
    dual_sf_len: int | None = None
    seg_beg: Any = None
    seg_end: Any = None
    grouped: Any = None
    rope: Any = None
    health: Any = None
    attn_params: dict[str, Any] | None = None
    model_params: dict[str, Any] | None = None

    decls_by_name: dict[str, TensorDecl] = field(default_factory=dict)
    dim_names: dict[str, str] = field(default_factory=dict)
    dim_typical: dict[str, int | None] = field(default_factory=dict)
    shape: tuple[int, int] = (0, 0)
    env: dict[str, Any] = field(default_factory=dict)
    memo: dict[Any, Any] = field(default_factory=dict)
    values: dict[str, Any] = field(default_factory=dict)
    outputs: dict[str, Any] = field(default_factory=dict)
    handled_by_macro: bool = False
    free_env_ready: bool = False
    is_chained_product: bool = False
    segs: list[TensorDecl] = field(default_factory=list)
    cub_hooks: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NodeRule:
    """Exact and bound evaluation rules for one ``ProgramGraph`` op class."""

    exact: Callable[[Any, EvalState], None]
    bound: Callable[[Any, EvalState], None]


_SCAN_CUB_HOOKS: dict[str, Any] = {
    "scan_int": _cub_ops._scan_int,
    "scan_f32_exact": _cub_ops._scan_f32_exact,
    "scan_f64_bound": _cub_ops._scan_f64_bound,
}

_FAMILY_CUB_HOOKS: dict[str, Any] = {
    "select_eval": _cub_ops._select_eval,
    "doc_bounds_eval": _cub_ops._doc_bounds_eval,
    "rle_eval": _cub_ops._rle_eval,
    "ntr_eval": _cub_ops._ntr_eval,
    "rbk_eval": _cub_ops._rbk_eval,
    "sbk_eval": _cub_ops._sbk_eval,
    "ubk_eval": _cub_ops._ubk_eval,
    "three_way_eval": _cub_ops._three_way_eval,
    "histogram_even_eval": _cub_ops._histogram_even_eval,
    "batched_dual_quantize_eval": _cub_ops._batched_dual_quantize_eval,
    "radix_sort_eval": _cub_ops._radix_sort_eval,
    "batched_topk_eval": _cub_ops._batched_topk_eval,
    "segmented_radix_sort_eval": _cub_ops._segmented_radix_sort_eval,
}


# --------------------------------------------------------------------------- Helpers over TensorDecl / ProgramGraph
def _prod_order(td: TensorDecl, m_name: str, n_name: str) -> tuple[int, int]:
    return (td.dims.index(m_name), td.dims.index(n_name))


def _prepare_free_env(state: EvalState) -> None:
    if state.free_env_ready:
        return
    g = state.graph
    given = state.given
    mode = state.mode
    rows_name, cols_name = g.shape_dims
    ins = [td for td in g.decls if td.role == "input"]
    for td in ins:
        if td.name not in given:
            raise _bad(f"input {td.name} is not given", f"pass {td.name}")
    segs = [td for td in ins if td.kind == "data" and td.seg]
    state.segs = segs
    segidx = {nm for td in segs for nm in td.seg[:2]}
    full = next((td for td in ins if td.kind != "scalar" and len(td.dims) == 2 and td not in segs), None)
    if full is not None:
        arr_full = np.asarray(given[full.name])
        if arr_full.ndim != 2:
            raise _bad(
                f"input {full.name!r} has ndim={arr_full.ndim} (expected 2-D)",
                "flatten batch dims to 2-D (L*R, C) before interpreting",
            )
        if full.gather and full.gather in given and arr_full.shape[0] != len(np.asarray(given[full.gather]).reshape(-1)):
            R, C = len(np.asarray(given[full.gather]).reshape(-1)), arr_full.shape[1]
        else:
            R, C = arr_full.shape
    else:
        R, C = len(given[segs[0].seg[0]]) - 1, np.asarray(given[segs[0].name]).shape[1]
    state.shape = (R, C)
    epi_decls = [state.decls_by_name[nm] for nm in g.epi_input_order]
    state.env.update({
        "%shape": (R, C),
        "%ncols": C,
        "%numel": R * C,
        "%bins": int(state.bins) if state.bins is not None else 256,
        "%dual_meta": state.dual_meta,
        "%dual_sf_len": state.dual_sf_len,
        "%seg_beg": state.seg_beg,
        "%seg_end": state.seg_end,
        "%grouped": state.grouped,
        "%rope": state.rope,
        "%health": state.health,
        "%param": [
            int(np.asarray(given[td.name]).ravel()[0]) if td.dtype.is_int else float(np.asarray(given[td.name]).ravel()[0])
            for td in epi_decls
            if td.kind == "scalar"
        ],
    })
    state.env["%raw"] = {
        td.name: np.asarray(given[td.name])
        for td in ins
        if td.kind != "scalar" and td.name not in segidx
    }
    for td in ins:
        if td.kind == "scalar" or td.name in segidx:
            continue
        if td in segs:
            off, pos = np.asarray(given[td.seg[0]]), np.asarray(given[td.seg[1]])
            src = np.asarray(given[td.name])
            state.env[td.name] = (src, off.astype(np.int64), pos.astype(np.int64))
            continue
        x = np.asarray(given[td.name])
        if td.gather and td.gather in given and x.ndim == 2 and x.shape[0] != R:
            ids = np.asarray(given[td.gather], dtype=np.int64).reshape(-1)
            x = x[ids]
        d1_typ = state.dim_typical.get(td.dims[1]) if len(td.dims) == 2 else None
        small = (
            len(td.dims) == 2
            and td.dims[1] != cols_name
            and d1_typ is not None
            and x.ndim == 2
            and x.shape[0] == R
            and x.shape[1] == d1_typ
        )
        try:
            x = (
                x
                if small
                else x.reshape(R, C)
                if len(td.dims) == 2
                else x.reshape(R, 1)
                if td.dims[0] == rows_name
                else x.reshape(1, C)
            )
        except ValueError as exc:
            raise _bad(f"input {td.name!r} shape {x.shape} does not match expected extents ({R}, {C}): {exc}", "pass matching input shapes") from exc
        if td.dtype in (dt.i32, dt.u32, dt.u16, dt.u8, dt.i64):
            np_dt = _interp._NP_DT[td.dtype]
            arr = x.astype(np_dt)
            state.env[td.name] = arr if mode == "exact" else (arr, np.zeros(arr.shape))
        else:
            state.env[td.name] = x.astype(np.float32) if mode == "exact" else (x.astype(np.float64), np.zeros(x.shape))
    state.free_env_ready = True


# --------------------------------------------------------------------------- Op Rules: ProductOp
def _product_rule(op: ProductOp, state: EvalState, mode: str) -> None:
    g = state.graph
    given = state.given
    model = state.model or _interp.DSL
    decls = state.decls_by_name

    # Chained two-product: O = epilogue(mid(Q @ K.T) @ V)
    if op.chain_v is not None and op.chain_mid is not None:
        state.is_chained_product = True
        Q = _interp._operand64_decl(decls[op.a], given[op.a])
        K = _interp._operand64_decl(decls[op.b], given[op.b])
        V = _interp._operand64_decl(decls[op.chain_v], given[op.chain_v])
        if mode == "exact":
            S = np.asarray(Q, dtype=np.float32) @ np.asarray(K, dtype=np.float32).T
            P = _interp._exact(op.chain_mid, {"acc": S.astype(np.float32), "%param": ()}, {}, model)
            O_acc = np.asarray(P, dtype=np.float32) @ np.asarray(V, dtype=np.float32)
            state.env = {"acc": O_acc.astype(np.float32), "%param": ()}
            state.shape = O_acc.shape
        else:
            S64 = Q @ K.T
            D = Q.shape[1]
            g1 = D * 2.0 ** -23 / (1 - D * 2.0 ** -23)
            S_alw = g1 * (np.abs(Q) @ np.abs(K).T)
            P64, P_alw = _interp._bound(op.chain_mid, {"acc": (S64, S_alw), "%param": ()}, {}, model)
            P_bf16 = _interp.round_bf16(P64).astype(np.float64)
            P_err = P_alw + np.abs(P_bf16 - P64) + np.abs(P_bf16) * (2.0 ** -8)
            S_len = V.shape[0]
            g2 = S_len * 2.0 ** -23 / (1 - S_len * 2.0 ** -23)
            O64 = P_bf16 @ V
            O_alw = P_err @ np.abs(V) + g2 * ((np.abs(P_bf16) + P_err) @ np.abs(V))
            state.env = {"acc": (O64, O_alw), "%param": ()}
            state.shape = O64.shape
        return

    # Single GEMM product
    if g.batch or op.batched:
        raise _bad("a batched program", "interpret its one-image twin, image by image (batched.twin_of)")
    ins = {td.name: td for td in g.decls if td.role == "input"}
    for n in ins:
        if n not in given and not (mode == "exact" and n in (op.a, op.b)):
            raise _bad(f"input {n} is not given", f"pass {n}")

    m_name = state.dim_names["M"]
    n_name = state.dim_names["N"]
    k_name = state.dim_names["K"]
    epi_decls = [decls[nm] for nm in g.epi_input_order]
    scal = [float(np.asarray(given[td.name]).ravel()[0]) for td in epi_decls if td.kind == "scalar"]

    def _inp(td: TensorDecl, np_dtype: Any) -> np.ndarray:
        x = np.asarray(given[td.name])
        if len(td.dims) == 1:
            x = np.asarray(x, dtype=np_dtype)
            return x[:, None] if td.dims[0] == m_name else x[None, :]
        return np.transpose(np.asarray(x, dtype=np_dtype), _prod_order(td, m_name, n_name))

    if mode == "exact":
        if state.acc_arr is None:
            raise _bad("exact mode needs the FP32 accumulator", "acc = reconstruct(sibling outputs)")
        acc_arr = np.asarray(state.acc_arr, dtype=np.float32)
        state.env = {"acc": acc_arr, "%param": scal}
        state.shape = acc_arr.shape
        for td in epi_decls:
            if td.kind == "scalar":
                continue
            state.env[td.name] = _inp(td, np.float32)
    else:
        ta, tb = decls[op.a], decls[op.b]
        A = _interp._operand64_decl(ta, given[op.a])
        B = _interp._operand64_decl(tb, given[op.b])
        if ta.dims.index(k_name) == 0:
            A = A.T
        if tb.dims.index(k_name) == 0:
            B = B.T
        lin = A @ B.T
        K_ext = A.shape[1]
        gamma = K_ext * 2.0 ** -23 / (1 - K_ext * 2.0 ** -23)
        state.env = {"acc": (lin, gamma * (np.abs(A) @ np.abs(B).T)), "%param": scal}
        state.shape = lin.shape
        for td in epi_decls:
            if td.kind == "scalar":
                continue
            x64 = _inp(td, np.float64)
            state.env[td.name] = (
                x64,
                np.where(np.abs(x64) <= 2.0 ** 24, 0.0, np.ldexp(np.abs(x64), -24))
                if not td.dtype.is_float
                else 0.0,
            )


def _gqa_product_rule(op: ProductOp, state: EvalState, mode: str) -> None:
    """Data-flow GQA ProductOp rule (Q@K.T or P@V) — reads dims from tensor shapes, zero attn_params."""
    if mode == "exact":
        raise _bad(
            "exact mode is not supported for GQA online-softmax prefill attention",
            "use mode='bound'",
        )
    given = state.given
    g = state.graph
    decls = state.decls_by_name
    # First product: Q[T, HQ, D] @ K[TKV, HKV, D].T -> S[T, HQ, TKV]
    if op.a not in state.values:
        if op.a not in given or op.b not in given:
            missing = [n for n in (op.a, op.b) if n not in given]
            raise _bad(f"GQA product missing input(s): {', '.join(missing)}", f"pass {', '.join(missing)}")
        q = np.asarray(given[op.a], dtype=np.float64)
        k = np.asarray(given[op.b], dtype=np.float64)
        if q.ndim != 3 or k.ndim != 3:
            raise _bad(
                f"GQA product expects 3-D tensors {op.a}[T, HQ, D] and {op.b}[TKV, HKV, D]; got {q.shape} and {k.shape}",
                "reshape q to (T, H_q, D) and k to (TKV, H_kv, D)",
            )
        T, HQ, D = q.shape
        TKV, HKV, Dk = k.shape
        if D != Dk or HKV <= 0 or HQ % HKV != 0:
            raise _bad(f"incompatible GQA shapes {q.shape} and {k.shape}", "require D_q == D_k and H_q % H_kv == 0")
        gqa = HQ // HKV
        s = np.zeros((T, HQ, TKV), dtype=np.float64)
        s_alw = np.zeros((T, HQ, TKV), dtype=np.float64)
        gamma_d = D * 2.0 ** -23 / max(1.0 - D * 2.0 ** -23, 1e-12)
        for h in range(HQ):
            kh = h // gqa
            s[:, h, :] = q[:, h, :] @ k[:, kh, :].T
            s_alw[:, h, :] = gamma_d * (np.abs(q[:, h, :]) @ np.abs(k[:, kh, :]).T)
        state.values[op.out] = (s, s_alw)
        return

    # Second product: P[T, HQ, TKV] @ V[TKV, HKV, D] -> O[T, HQ, D] (follows graph directly, no side mask)
    if op.b not in given:
        raise _bad(f"GQA product missing input {op.b}", f"pass {op.b}")
    p_val, p_alw = state.values[op.a]
    v = np.asarray(given[op.b], dtype=np.float64)
    if p_val.ndim != 3 or v.ndim != 3:
        raise _bad(f"GQA P@V expects 3-D P and V; got {p_val.shape} and {v.shape}", "pass 3-D v[TKV, H_kv, D]")
    T, HQ, TKV = p_val.shape
    TKVv, HKV, D = v.shape
    if TKVv != TKV or HKV <= 0 or HQ % HKV != 0:
        raise _bad(f"incompatible GQA P@V shapes {p_val.shape} and {v.shape}", "require TKV_p == TKV_v and H_q % H_kv == 0")
    gqa = HQ // HKV
    o = np.zeros((T, HQ, D), dtype=np.float64)
    o_alw = np.zeros((T, HQ, D), dtype=np.float64)
    gamma_k = TKV * 2.0 ** -23 / max(1.0 - TKV * 2.0 ** -23, 1e-12)
    for h in range(HQ):
        kh = h // gqa
        vh = v[:, kh, :]
        abs_vh = np.abs(vh)
        pv = p_val[:, h, :]
        pa = p_alw[:, h, :]
        o[:, h, :] = pv @ vh
        o_alw[:, h, :] = (pa @ abs_vh) + gamma_k * ((np.abs(pv) + pa) @ abs_vh)
    state.values[op.out] = (o, o_alw)


def _is_pre_mapped_product(g: ProgramGraph) -> bool:
    """True when a graph has a non-GQA ProductOp consuming a prior MapOp value (e.g. rms_gemv)."""
    return any(
        isinstance(op, ProductOp) and not op.gqa and op.a in g.values and g.values[op.a].role == "value"
        for op in g.ops
    )


def _product_exact(op: ProductOp, state: EvalState) -> None:
    if op.gqa:
        _gqa_product_rule(op, state, "exact")
        return
    if op.a in state.values or _is_pre_mapped_product(state.graph):
        raise _bad("exact mode is not supported for multi-stage pre-mapped float64 ProductOp", "use mode='bound'")
    _product_rule(op, state, "exact")


def _product_bound(op: ProductOp, state: EvalState) -> None:
    if op.gqa:
        _gqa_product_rule(op, state, "bound")
        return
    if op.a in state.values:
        # Multi-stage 2-D product consuming a prior MapOp value (e.g. rms_gemv, rms_swiglu_gemv)
        given = state.given
        if op.b not in given:
            raise _bad(f"input {op.b} is not given", f"pass {op.b}")
        a_val, a_alw = state.values[op.a]
        a_val = np.asarray(a_val, dtype=np.float64)
        a_alw = np.broadcast_to(np.asarray(a_alw, dtype=np.float64), a_val.shape)
        if state.graph.values[op.a].vtype.dtype == dt.bf16:
            a_use = _interp.round_bf16(a_val.astype(np.float32)).astype(np.float64)
            a_err = a_alw + np.abs(a_use - a_val)
        else:
            a_use, a_err = a_val, a_alw
        b_val = np.asarray(given[op.b], dtype=np.float64)
        lin = a_use @ b_val.T
        k_ext = a_use.shape[1]
        gamma = k_ext * 2.0 ** -23 / max(1.0 - k_ext * 2.0 ** -23, 1e-12)
        alw = (a_err @ np.abs(b_val).T) + gamma * ((np.abs(a_use) + a_err) @ np.abs(b_val).T)
        state.values[op.out] = (lin, alw)
        return
    _product_rule(op, state, "bound")


# --------------------------------------------------------------------------- Op Rules: MapOp
def _intermediate_map_env(op: MapOp, state: EvalState) -> dict[str, Any]:
    """Build a local evaluation env for a multi-stage MapOp consuming earlier op values or raw inputs."""
    g = state.graph
    decls = state.decls_by_name
    given = state.given
    scal = []
    for nm in g.epi_input_order:
        td = decls[nm]
        if nm not in given:
            raise _bad(f"input {nm} is not given", f"pass {nm}")
        scal.append(int(np.asarray(given[nm]).ravel()[0]) if td.dtype.is_int else float(np.asarray(given[nm]).ravel()[0]))
    env: dict[str, Any] = {"%param": scal, "%cub_ops": state.cub_hooks}
    rows_name, cols_name = g.shape_dims
    shape2d = None
    for nm in op.inputs:
        if nm in state.values:
            env[nm] = state.values[nm]
            if shape2d is None and np.asarray(state.values[nm][0]).ndim == 2:
                shape2d = np.asarray(state.values[nm][0]).shape
        elif nm in decls and decls[nm].kind == "data":
            td = decls[nm]
            if nm not in given:
                raise _bad(f"input {nm} is not given", f"pass {nm}")
            arr = np.asarray(given[nm], dtype=np.float64)
            if len(td.dims) == 2:
                shape2d = arr.shape
            elif len(td.dims) == 1:
                arr = arr.reshape(-1, 1) if td.dims[0] == rows_name else arr.reshape(1, -1)
            env[nm] = (arr, np.zeros(arr.shape, dtype=np.float64))
    if shape2d is not None:
        env["%shape"] = shape2d
        env["%ncols"] = shape2d[1]
        env["%numel"] = shape2d[0] * shape2d[1]
    if op.inputs and op.inputs[0] in state.values and "acc" not in env:
        env["acc"] = state.values[op.inputs[0]]
    return env


def _map_exact(op: MapOp, state: EvalState) -> None:
    if not op.is_epilogue and (
        any(nm in state.values for nm in op.inputs)
        or _is_pre_mapped_product(state.graph)
        or ((not state.graph.has_product) and any(isinstance(o, ProductOp) for o in state.graph.ops))
    ):
        raise _bad("exact mode is not supported for multi-stage float64 data-flow MapOp", "use mode='bound'")
    if not op.is_epilogue:
        _prepare_free_env(state)
    state.env["%cub_ops"] = state.cub_hooks
    for k, body in op.bodies.items():
        state.values[k] = _interp._exact(body, state.env, state.memo, state.model)


def _map_bound(op: MapOp, state: EvalState) -> None:
    if not op.is_epilogue and (
        any(nm in state.values for nm in op.inputs)
        or _is_pre_mapped_product(state.graph)
        or ((not state.graph.has_product) and any(isinstance(o, ProductOp) for o in state.graph.ops))
    ):
        local_env = _intermediate_map_env(op, state)
        for k, body in op.bodies.items():
            state.values[k] = _interp._bound(body, local_env, {}, state.model)
        return
    if not op.is_epilogue:
        _prepare_free_env(state)
    state.env["%cub_ops"] = state.cub_hooks
    for k, body in op.bodies.items():
        state.values[k] = _interp._bound(body, state.env, state.memo, state.model)


# --------------------------------------------------------------------------- Op Rules: StoreOp
def _store_rule(op: StoreOp, state: EvalState, mode: str) -> None:
    g = state.graph
    td = state.decls_by_name[op.dest]

    if ((not g.has_product) or _is_pre_mapped_product(g)) and (not state.free_env_ready) and op.source in state.values:
        if mode == "exact":
            raise _bad("exact mode is not supported for multi-stage float64 data-flow StoreOp", "use mode='bound'")
        val, allow = state.values[op.source]
        v_arr = np.asarray(val, dtype=np.float64)
        a_arr = np.broadcast_to(np.asarray(allow, dtype=np.float64), v_arr.shape).copy()
        state.outputs[td.name] = {"value": v_arr, "allow": a_arr}
        return

    # Product store
    if g.has_product:
        if state.is_chained_product:
            if mode == "bound":
                val, allow = state.values[op.source]
                v_arr = np.asarray(val, dtype=np.float64)
                state.outputs[td.name] = {
                    "value": v_arr,
                    "allow": np.broadcast_to(np.asarray(allow, dtype=np.float64), v_arr.shape),
                }
            elif td.dtype == dt.bf16:
                state.outputs[td.name] = _interp.bf16_bits(state.values[op.source])
            elif td.dtype == dt.f32:
                state.outputs[td.name] = np.ascontiguousarray(state.values[op.source], dtype=np.float32)
            else:
                raise _bad(f"store into {td.dtype}", "bf16 or f32 outputs")
            return

        m_name = state.dim_names["M"]
        n_name = state.dim_names["N"]
        perm = _prod_order(td, m_name, n_name)
        inv_perm = np.argsort(perm)
        if mode == "bound":
            val, allow = state.values[op.source]
            state.outputs[td.name] = {
                "value": np.transpose(val, inv_perm),
                "allow": np.transpose(np.broadcast_to(allow, val.shape), inv_perm),
            }
            return
        x = np.transpose(state.values[op.source], inv_perm)
        if td.kind == "block":
            codes, scales = _interp.fmt_of(td).quantise(x, td.dims.index(td.along))
            state.outputs[td.name] = {"codes": codes, "scales": scales}
        elif td.dtype == dt.bf16:
            state.outputs[td.name] = _interp.bf16_bits(x)
        elif td.dtype == dt.f16:
            state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)
        elif td.dtype == dt.f32:
            state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.float32)
        else:
            raise _bad(f"store into {td.dtype}", "bf16, f16, f32 or MX8 outputs")
        return

    # Free store
    _prepare_free_env(state)
    R, C = state.shape
    vval = state.values[op.source]
    if op.dest_bins:
        if mode == "bound":
            val, allow = vval
            state.outputs[td.name] = {"value": np.asarray(val, dtype=np.int32), "allow": np.asarray(allow, dtype=np.float64)}
        else:
            state.outputs[td.name] = np.asarray(vval, dtype=np.int32)
        return
    if op.dest_cta:
        if mode != "bound" or state.ctas is None or R != 1:
            raise _bad("a per-CTA store outside bound mode, or without the CTAs' count and tile", "bound mode, ctas=(G, tile elements)")
        g_cnt, tile = state.ctas
        owner = (np.arange(C) // tile) % g_cnt
        np_dt = np.int32 if td.dtype == dt.i32 else np.uint32 if td.dtype == dt.u32 else np.float64
        vals_b, alw_b = np.zeros(g_cnt, dtype=np_dt), np.zeros(g_cnt)
        body = next(m.bodies[op.source] for m in g.ops if isinstance(m, MapOp) and op.source in m.bodies)
        for b in range(g_cnt):
            sub = {
                k: (x[:, owner == b] if not isinstance(x, tuple) else (x[0][:, owner == b], x[1][:, owner == b]))
                for k, x in state.env.items()
                if k in state.env["%raw"]
            }
            env_b = dict(state.env, **sub)
            nb = int((owner == b).sum())
            env_b["%shape"], env_b["%ncols"], env_b["%numel"] = (1, nb), nb, nb
            val, allow = _interp._bound(body, env_b, {}, state.model)
            vals_b[b], alw_b[b] = np_dt(np.asarray(val).ravel()[0]), float(np.asarray(allow).ravel()[0])
        state.outputs[td.name] = {"value": vals_b, "allow": alw_b}
        return
    if op.dest_total:
        if mode == "bound":
            val, allow = vval
            x = np.broadcast_to(val, (R, 1)).astype(np.float64)[:, 0]
            a = np.broadcast_to(allow, (R, 1)).astype(np.float64)[:, 0]
            state.outputs[td.name] = {"value": np.array([x.sum()]), "allow": np.array([a.sum() + R * 2.0 ** -24 * np.abs(x).sum()])}
        else:
            x = np.broadcast_to(vval, (R, 1)).astype(np.float32)[:, 0]
            state.outputs[td.name] = np.array([_interp._canonical_tree_sum32(x, axis=0)], dtype=np.float32)
        return
    if op.dest_parity >= 0:
        h = (R + 1) // 2 if op.dest_parity == 0 else R // 2
        if mode == "bound":
            val, allow = vval
            slot = state.outputs.setdefault(td.name, {"value": np.zeros((R + 1) // 2), "allow": np.zeros((R + 1) // 2)})
            slot["value"][:h] = np.broadcast_to(val, (R, 1))[op.dest_parity::2, 0]
            slot["allow"][:h] = np.broadcast_to(allow, (R, 1))[op.dest_parity::2, 0]
        else:
            slot = state.outputs.setdefault(td.name, np.zeros((R + 1) // 2, dtype=np.float32))
            slot[:h] = np.broadcast_to(vval, (R, 1))[op.dest_parity::2, 0].astype(np.float32)
        return
    if op.dest_column >= 0:
        q = state.dim_typical[td.dims[1]]
        if mode == "bound":
            val, allow = vval
            slot = state.outputs.setdefault(td.name, {"value": np.zeros((R, q)), "allow": np.zeros((R, q))})
            slot["value"][:, op.dest_column] = np.broadcast_to(val, (R, 1))[:, 0]
            slot["allow"][:, op.dest_column] = np.broadcast_to(allow, (R, 1))[:, 0]
        else:
            if td.dtype != dt.f32:
                raise _bad(f"a packed column of {td.dtype}", "an FP32 packed output")
            slot = state.outputs.setdefault(td.name, np.zeros((R, q), dtype=np.float32))
            slot[:, op.dest_column] = np.broadcast_to(vval, (R, 1))[:, 0].astype(np.float32)
        return

    if g.family in ("batched_topk", "grouped_gemm", "health_scan", "health_merge") and len(td.dims) == 2:
        v_cur = vval[0] if mode == "bound" else vval
        shape = to = tuple(np.asarray(v_cur).shape)
    else:
        shape = (R, C) if len(td.dims) == 2 else (R,)
        to = (R, C) if len(td.dims) == 2 else (R, 1)
    if mode == "bound":
        if td.kind == "block":
            _interp.fmt_of(td)
        val, allow = vval
        state.outputs[td.name] = {
            "value": np.broadcast_to(val, to).reshape(shape),
            "allow": np.broadcast_to(allow, to).reshape(shape),
        }
        return
    x = np.broadcast_to(vval, to).reshape(shape)
    if td.kind == "block":
        codes, scales = _interp.fmt_of(td).quantise(np.ascontiguousarray(x), td.dims.index(td.along))
        state.outputs[td.name] = {"codes": codes, "scales": scales}
    elif td.dtype == dt.bf16:
        state.outputs[td.name] = _interp.bf16_bits(x)
    elif td.dtype == dt.f16:
        state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.float32).astype(np.float16).view(np.uint16)
    elif td.dtype == dt.f32:
        state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.float32)
    elif td.dtype == dt.i32:
        state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.int32)
    elif td.dtype == dt.u32:
        state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.uint32)
    elif td.dtype == dt.i64:
        state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.int64)
    elif td.dtype in (dt.e4m3, dt.e5m2):
        state.outputs[td.name] = np.ascontiguousarray(x, dtype=np.uint8)
    else:
        raise _bad(f"store into {td.dtype}", "bf16, f16, f32, i32, u32, i64, e4m3, e5m2 or MX8 outputs")


def _store_exact(op: StoreOp, state: EvalState) -> None:
    _store_rule(op, state, "exact")


def _store_bound(op: StoreOp, state: EvalState) -> None:
    _store_rule(op, state, "bound")


# --------------------------------------------------------------------------- Op Rules: QuantiseOp
def _quantise_rule(op: QuantiseOp, state: EvalState, mode: str) -> None:
    if not op.is_gemm_sink:
        # Derived free-family block-scaled quantise already validated by validate_derived_ops()
        return
    td = state.decls_by_name[op.out_codes]
    m_name = state.dim_names["M"]
    n_name = state.dim_names["N"]
    perm = _prod_order(td, m_name, n_name)
    inv_perm = np.argsort(perm)
    if mode == "bound":
        val, allow = state.values[op.source]
        state.outputs[td.name] = {
            "value": np.transpose(val, inv_perm),
            "allow": np.transpose(np.broadcast_to(allow, val.shape), inv_perm),
        }
        return
    x = np.transpose(state.values[op.source], inv_perm)
    fmt = _interp.fmt_of(td)
    if op.norm_const:
        nc = float(np.asarray(state.given[op.norm_const]).ravel()[0])
        codes, scales = fmt.quantise(x, td.dims.index(td.along), norm_const=nc)
    else:
        codes, scales = fmt.quantise(x, td.dims.index(td.along))
    state.outputs[td.name] = {"codes": codes, "scales": scales}


def _quantise_exact(op: QuantiseOp, state: EvalState) -> None:
    _quantise_rule(op, state, "exact")


def _quantise_bound(op: QuantiseOp, state: EvalState) -> None:
    _quantise_rule(op, state, "bound")


# --------------------------------------------------------------------------- Op Rules: ReduceOp
def _reduce_rule(op: ReduceOp, state: EvalState, mode: str) -> None:
    if op.reduce_op == "softmax":
        if mode == "exact":
            raise _bad("exact mode is not supported for row_softmax", "use mode='bound'")
        sm_val, sm_alw = state.values[op.source]
        sm_val = np.asarray(sm_val, dtype=np.float64)
        sm_alw = np.broadcast_to(np.asarray(sm_alw, dtype=np.float64), sm_val.shape)
        T, HQ, TKV = sm_val.shape
        # Exact float64 row softmax + derived mathematical sensitivity & hardware exp2/reduction allowances
        with np.errstate(all="ignore"):
            mx = np.max(sm_val, axis=-1, keepdims=True)
            finite_row = np.isfinite(mx)
            shifted = np.where(finite_row, sm_val - mx, -np.inf)
            ex_v = np.where(finite_row, np.exp(shifted), 0.0)
            sum_ex = np.sum(ex_v, axis=-1, keepdims=True)
            p = np.where(finite_row & (sum_ex > 0.0), ex_v / sum_ex, 0.0)
            lse = np.where(finite_row[..., 0] & (sum_ex[..., 0] > 0.0), mx[..., 0] + np.log(sum_ex[..., 0]), -np.inf)
            # Softmax sensitivity: |d(lse)/d(sm_k)| = p_k; |d(p_i)/d(sm)| <= p_i * (|ds_i| + sum_j p_j |ds_j|)
            # Hardware online exp2.approx.ftz.f32 relative error <= 2^-21 (ptx isa), plus tree reduction gamma(depth)
            sa_fin = np.where(np.isfinite(sm_val), sm_alw, 0.0)
            weighted_sa = np.sum(p * sa_fin, axis=-1, keepdims=True)
            is_ex2_emu = (
                (op.softmax_order is not None and op.softmax_order.exp != "hardware")
                or ("attn_ex2_emu" in (state.graph.contracts or ()))
            )
            exp2_rel = 5.0e-6 if is_ex2_emu else (2.0 ** -21)
            depth = max(1, int(math.ceil(math.log2(max(TKV, 2)))))
            red_g = _interp.gamma(depth)
            # Contracted attn_rescale_skip delays max updates up to +8.0 log2 units (exact in real arithmetic;
            # adds small FP32/BF16 rounding allowance for unrescaled intermediate sums within finite domain).
            is_rescale_skip = (
                (op.softmax_order is not None and op.softmax_order.rescale == "rescale_skip")
                or ("attn_rescale_skip" in (state.graph.contracts or ()))
            )
            skip_alw = (4.0 * _interp.U32) if is_rescale_skip else 0.0
            p_alw = np.where(
                finite_row & (sum_ex > 0.0),
                p * (sa_fin + weighted_sa + 2.0 * exp2_rel + 2.0 * red_g + skip_alw),
                0.0,
            )
            lse_alw = np.where(
                finite_row[..., 0] & (sum_ex[..., 0] > 0.0),
                weighted_sa[..., 0] + (4.0 * _interp.U32 + exp2_rel + red_g + skip_alw) * np.maximum(1.0, np.abs(lse)),
                0.0,
            )
        state.values[op.out] = (p, p_alw)
        if op.lse_out is not None:
            state.values[op.lse_out] = (lse, lse_alw)
        return
    if op.kind in ("row", "all"):
        # Derived row/all reduction already validated by validate_derived_ops and evaluated inside MapOp
        return
    if op.kind == "col_block":
        td = state.decls_by_name[op.out]
        m_blk = td.per
        if mode == "bound":
            val, allow = state.values[op.source]
            val = np.asarray(val, np.float64)
            allow = np.broadcast_to(np.asarray(allow, np.float64), val.shape)
            rows, cols = val.shape
            vb, ab = val.reshape(rows // m_blk, m_blk, cols), allow.reshape(rows // m_blk, m_blk, cols)
            g_c = m_blk * 2.0 ** -23 / (1 - m_blk * 2.0 ** -23)
            state.outputs[td.name] = {"value": vb.sum(1), "allow": ab.sum(1) + g_c * (np.abs(vb) + ab).sum(1)}
            return
        x = np.asarray(state.values[op.source], np.float32)
        rows, cols = x.shape
        state.outputs[td.name] = x.reshape(rows // m_blk, m_blk, cols).sum(1, dtype=np.float32)
        return
    if op.kind == "block":
        td = state.decls_by_name[op.out]
        n = td.per
        if mode == "bound":
            val, allow = state.values[op.source]
            val = np.asarray(val, np.float64)
            allow = np.broadcast_to(np.asarray(allow, np.float64), val.shape)
            rows, cols = val.shape
            vb, ab = val.reshape(rows, cols // n, n), allow.reshape(rows, cols // n, n)
            if op.reduce_op == "sum":
                g_c = n * 2.0 ** -23 / (1 - n * 2.0 ** -23)
                state.outputs[td.name] = {"value": vb.sum(-1), "allow": ab.sum(-1) + g_c * (np.abs(vb) + ab).sum(-1)}
            elif op.reduce_op == "lse":
                v_, al = _interp.block_lse_bound(vb, ab)
                state.outputs[td.name] = {"value": v_, "allow": al}
            elif op.reduce_op == "rstd":
                v_, al = _interp.block_rstd_bound(vb, ab, op.eps)
                state.outputs[td.name] = {"value": v_, "allow": al}
            else:
                state.outputs[td.name] = {"value": vb.max(-1), "allow": ab.max(-1)}
            return
        if op.reduce_op == "lse":
            x = np.asarray(state.values[op.source], np.float64)
            rows, cols = x.shape
            xb = x.reshape(rows, cols // n, n)
            mx = xb.max(-1, keepdims=True)
            state.outputs[td.name] = (mx[..., 0] + np.log(np.exp(xb - mx).sum(-1))).astype(np.float32)
            return
        if op.reduce_op == "rstd":
            x = np.asarray(state.values[op.source], np.float64)
            rows, cols = x.shape
            xb = x.reshape(rows, cols // n, n)
            state.outputs[td.name] = (1.0 / np.sqrt(xb.sum(-1) * (1.0 / n) + op.eps)).astype(np.float32)
            return
        if state.blocks is None or td.name not in state.blocks:
            raise _bad(f"the order of block reduction {td.name}", "blocks=block_order(plan, p)")
        state.outputs[td.name] = _interp.block_reduce(state.values[op.source], op.reduce_op, n, state.blocks[td.name])
        return

    if op.kind == "col":
        _prepare_free_env(state)
        R, C = state.shape
        td = state.decls_by_name[op.out]
        is_mean = op.reduce_op == "colmean" or td.name in state.graph.colmean
        if mode == "bound":
            val, allow = _interp._bound(op.body, state.env, state.memo, state.model)
            full = np.broadcast_to(val, (R, C)).astype(np.float64)
            alw = np.broadcast_to(allow, (R, C)).astype(np.float64)
            tot = full.sum(axis=0)
            tal = alw.sum(axis=0) + R * 2.0 ** -24 * np.abs(full).sum(axis=0)
            if is_mean:
                tot, tal = tot / R, tal / R + np.abs(tot / R) * 2.0 ** -24
            state.outputs[td.name] = {"value": tot, "allow": tal}
        else:
            val = _interp._exact(op.body, state.env, state.memo, state.model)
            full = np.broadcast_to(val, (R, C)).astype(np.float32)
            x = _interp._canonical_tree_sum32(full, axis=0)
            if is_mean:
                x = (x / np.float32(R)).astype(np.float32)
            state.outputs[td.name] = _interp.bf16_bits(x) if td.dtype == dt.bf16 else x
        return

    raise _bad(f"unknown ReduceOp kind {op.kind!r}", "row, col, block, or all")


def _reduce_exact(op: ReduceOp, state: EvalState) -> None:
    _reduce_rule(op, state, "exact")


def _reduce_bound(op: ReduceOp, state: EvalState) -> None:
    _reduce_rule(op, state, "bound")


# --------------------------------------------------------------------------- Op Rules: GatherOp & TapOp
def _gather_rule(op: GatherOp, state: EvalState, mode: str) -> None:
    if not op.is_gemm_sink:
        # Derived gather already validated by validate_derived_ops and evaluated inside MapOp
        return
    state.outputs[op.out] = _interp.pick(state.values[op.source], state.given[op.index], mode)


def _gather_exact(op: GatherOp, state: EvalState) -> None:
    _gather_rule(op, state, "exact")


def _gather_bound(op: GatherOp, state: EvalState) -> None:
    _gather_rule(op, state, "bound")


def _tap_exact(op: TapOp, state: EvalState) -> None:
    state.outputs[op.dest] = np.float32(np.max(np.abs(state.values[op.source])))


def _tap_bound(op: TapOp, state: EvalState) -> None:
    val, allow = state.values[op.source]
    state.outputs[op.dest] = {"value": np.max(np.abs(val)), "allow": float(np.max(allow))}


# --------------------------------------------------------------------------- Op Rules: ScanOp & FamilyOp (CUB hooks)
def _scan_rule(op: ScanOp, state: EvalState) -> None:
    state.cub_hooks.update(_SCAN_CUB_HOOKS)


def _family_rule(op: FamilyOp, state: EvalState) -> None:
    state.cub_hooks.update(_FAMILY_CUB_HOOKS)


# --------------------------------------------------------------------------- Op Rules: AttentionOp (model_oracles)
def _req(mapping: dict[str, Any], keys: tuple[str, ...], who: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise _bad(f"{who} missing required parameter(s): {', '.join(missing)}", f"pass {', '.join(missing)}")


def _attention_exact(op: AttentionOp, state: EvalState) -> None:
    raise _bad(
        f"exact mode is not supported for opaque attention operator {op.op_name!r} (float64 reference only)",
        "use mode='bound' with attn_params",
    )


def _attention_bound(op: AttentionOp, state: EvalState) -> None:
    prms = dict(state.attn_params or {})
    given = state.given
    role = op.role
    name = op.op_name

    if role == "decode_split":
        _req(given, ("q", "k", "v"), f"attention {name}")
        _req(prms, ("pos", "h_q", "h_kv", "n_splits"), f"attention {name} attn_params")
        po, pml = _mo.attention_decode_split_oracle(
            given["q"],
            given["k"],
            given["v"],
            int(prms["pos"]),
            h_q=int(prms["h_q"]),
            h_kv=int(prms["h_kv"]),
            head_dim=int(prms.get("head_dim", op.head_dim)),
            n_splits=int(prms["n_splits"]),
            scale=prms.get("scale", None),
        )
        state.outputs["part_o"] = po
        state.outputs["part_ml"] = pml
        state.handled_by_macro = True
        return

    if role == "decode_merge":
        _req(given, ("part_o", "part_ml"), f"attention {name}")
        _req(prms, ("h_q", "n_splits"), f"attention {name} attn_params")
        o = _mo.attention_decode_merge_oracle(
            given["part_o"],
            given["part_ml"],
            h_q=int(prms["h_q"]),
            head_dim=int(prms.get("head_dim", op.head_dim)),
            n_splits=int(prms["n_splits"]),
        )
        state.outputs["o"] = o
        state.handled_by_macro = True
        return

    if op.is_lowp:
        _req(given, ("q", "k", "v"), f"attention {name}")
        out = _mo.attention_lowp_oracle(
            given["q"],
            given["k"],
            given["v"],
            given.get("do", None),
            scale=float(prms.get("scale", 0.125)),
            bounds=prms.get("bounds", given.get("bounds", None)),
            window=int(prms.get("window", 0)),
            qk_rstd=prms.get("qk_rstd", given.get("qk_rstd", None)),
            rope=prms.get("rope", None),
        )
        state.outputs.update(out)
        state.handled_by_macro = True
        return

    raise _bad(f"no attention oracle for role={role!r} ({name!r})", "decode_split, decode_merge, or lowp attention")


# --------------------------------------------------------------------------- Op Rules: ModelMacroOp (typed opaque only: rope_kv_write, argmax_step)
def _model_macro_exact(op: ModelMacroOp, state: EvalState) -> None:
    given = state.given
    name = op.op_name
    if name == "argmax_step":
        _req(given, ("logits",), f"model_op {name}")
        logits = _mo.round_bf16(np.asarray(given["logits"], dtype=np.float32))
        state.outputs["idx"] = np.argmax(logits, axis=-1).astype(np.int32)
        state.handled_by_macro = True
        return
    raise _bad(
        f"exact mode is not supported for float64-reference model operator {name!r}",
        "use mode='bound'",
    )


def _model_macro_bound(op: ModelMacroOp, state: EvalState) -> None:
    prms = dict(state.model_params or {})
    given = state.given
    name = op.op_name

    if name == "rope_kv_write":
        _req(given, ("q", "k", "v", "cos_sin"), f"model_op {name}")
        _req(prms, ("h_q", "h_kv"), f"model_op {name} model_params")
        qo, ko, vo = _mo.rope_kv_write_oracle(
            given["q"],
            given["k"],
            given["v"],
            given["cos_sin"],
            int(prms.get("pos0", 0)),
            h_q=int(prms["h_q"]),
            h_kv=int(prms["h_kv"]),
            head_dim=int(prms.get("head_dim", prms.get("D", 64))),
            interleaved=int(prms.get("interleaved", 0)),
        )
        state.outputs["q"] = qo
        state.outputs["k"] = ko
        state.outputs["v"] = vo
        state.handled_by_macro = True
        return

    if name == "argmax_step":
        _req(given, ("logits",), f"model_op {name}")
        logits = _mo.round_bf16(np.asarray(given["logits"], dtype=np.float32))
        arr = np.argmax(logits, axis=-1).astype(np.int32)
        state.outputs["idx"] = {"value": arr, "allow": np.zeros(arr.shape, dtype=np.float64)}
        state.handled_by_macro = True
        return

    raise _bad(f"no opaque model_op oracle for {name!r}", "rope_kv_write or argmax_step")


# --------------------------------------------------------------------------- Closed Op-Class Registry
NODE_RULES: dict[type, NodeRule] = {
    ProductOp: NodeRule(exact=_product_exact, bound=_product_bound),
    MapOp: NodeRule(exact=_map_exact, bound=_map_bound),
    ReduceOp: NodeRule(exact=_reduce_exact, bound=_reduce_bound),
    ScanOp: NodeRule(exact=_scan_rule, bound=_scan_rule),
    GatherOp: NodeRule(exact=_gather_exact, bound=_gather_bound),
    QuantiseOp: NodeRule(exact=_quantise_exact, bound=_quantise_bound),
    StoreOp: NodeRule(exact=_store_exact, bound=_store_bound),
    TapOp: NodeRule(exact=_tap_exact, bound=_tap_bound),
    AttentionOp: NodeRule(exact=_attention_exact, bound=_attention_bound),
    ModelMacroOp: NodeRule(exact=_model_macro_exact, bound=_model_macro_bound),
    FamilyOp: NodeRule(exact=_family_rule, bound=_family_rule),
}


def _op_phase(op: Any) -> int:
    """Deterministic execution phase ordering for node-by-node graph evaluation."""
    if isinstance(op, (AttentionOp, ModelMacroOp, ScanOp, FamilyOp)):
        return 0
    if isinstance(op, ReduceOp) and op.kind in ("row", "all"):
        return 0
    if isinstance(op, (GatherOp, QuantiseOp)) and not op.is_gemm_sink:
        return 0
    if isinstance(op, ProductOp):
        return 1
    if isinstance(op, MapOp):
        return 2
    return 3


# --------------------------------------------------------------------------- Sole Graph Interpreter Entry
def eval_graph(
    prog_or_graph: Any,
    given: dict[str, Any],
    mode: str = "exact",
    *,
    acc: Any = None,
    model: Any = None,
    numeric_plan: Any = None,
    blocks: dict[str, Any] | None = None,
    ctas: tuple[int, int] | None = None,
    bins: int | None = None,
    dual_meta: Any = None,
    dual_sf_len: int | None = None,
    seg_beg: Any = None,
    seg_end: Any = None,
    grouped: Any = None,
    rope: Any = None,
    health: Any = None,
    attn_params: dict[str, Any] | None = None,
    model_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Single node-by-node ``ProgramGraph`` interpreter.

    Accepts either a ``ProgramGraph`` or a ``lang.Program`` (reads ``.graph`` directly; never reads
    legacy ``lang.Program`` views). Evaluates every op in ``g.ops`` via ``NODE_RULES``.
    """
    if mode not in ("exact", "bound"):
        raise _bad(f"mode {mode!r}", "'exact' or 'bound'")

    if isinstance(prog_or_graph, ProgramGraph):
        g = prog_or_graph
    elif hasattr(prog_or_graph, "graph") and isinstance(prog_or_graph.graph, ProgramGraph):
        g = prog_or_graph.graph
    elif hasattr(prog_or_graph, "core") and isinstance(prog_or_graph.core, ProgramGraph):
        g = prog_or_graph.core
    else:
        raise _bad(f"cannot interpret {type(prog_or_graph).__name__}", "pass a Program or ProgramGraph")

    # Strict rule lookup before running any node: zero fall-through on unknown op classes.
    for op in g.ops:
        if type(op) not in NODE_RULES:
            raise _bad(
                f"no interpreter rule registered for op class {type(op).__name__}",
                f"register {type(op).__name__} in graph_interp.NODE_RULES",
            )
    # refuse graphs whose derived ops disagree with with_derived_ops
    g.validate_derived_ops()

    if numeric_plan is not None:
        if model is None:
            model = _interp.plan_order(numeric_plan)
        if blocks is None and mode == "exact":
            b_ord = {
                op.out: tuple(numeric_plan[f"sink.{op.out}.order"])
                for op in g.ops
                if isinstance(op, ReduceOp) and op.kind == "block" and numeric_plan.get(f"sink.{op.out}.order") is not None
            }
            if b_ord:
                blocks = b_ord

    dim_typ = g.dim_typ_map()

    # §6.3.2: segmented_radix_sort programs pass seg_beg/seg_end in given when called via public interpret()
    if seg_beg is None and "seg_beg" in given:
        seg_beg = given["seg_beg"]
    if seg_end is None and "seg_end" in given:
        seg_end = given["seg_end"]

    state = EvalState(
        graph=g,
        given=given,
        mode=mode,
        model=model,
        acc_arr=acc,
        blocks=blocks,
        ctas=ctas,
        bins=bins,
        dual_meta=dual_meta,
        dual_sf_len=dual_sf_len,
        seg_beg=seg_beg,
        seg_end=seg_end,
        grouped=grouped,
        rope=rope,
        health=health,
        attn_params=attn_params,
        model_params=model_params,
        decls_by_name={td.name: td for td in g.decls},
        dim_names=dict(g.dim_names),
        dim_typical=dim_typ,
    )

    macro_ops = [op for op in g.ops if isinstance(op, (AttentionOp, ModelMacroOp))]
    if macro_ops:
        for op in macro_ops:
            rule = NODE_RULES[type(op)]
            fn = rule.exact if mode == "exact" else rule.bound
            fn(op, state)
            state.handled_by_macro = True
        return state.outputs

    from .._core.graph.nodes import is_derived_op
    def _is_expr_derived(op) -> bool:
        return is_derived_op(op) and isinstance(op, (ReduceOp, GatherOp, QuantiseOp))

    if ((not g.has_product) and any(isinstance(op, ProductOp) for op in g.ops)) or _is_pre_mapped_product(g):
        for op in g.ops:
            if _is_expr_derived(op):
                continue
            rule = NODE_RULES[type(op)]
            fn = rule.exact if mode == "exact" else rule.bound
            fn(op, state)
        return state.outputs

    ordered_ops = sorted(enumerate(g.ops), key=lambda pair: (_op_phase(pair[1]), pair[0]))
    for _, op in ordered_ops:
        if _is_expr_derived(op):
            continue
        if _op_phase(op) >= 2 and not g.has_product and not state.free_env_ready:
            _prepare_free_env(state)
        rule = NODE_RULES[type(op)]
        fn = rule.exact if mode == "exact" else rule.bound
        fn(op, state)

    # Free post-hooks: dual_quantize scale output & empty-segment absent rows
    if not g.has_product and not state.handled_by_macro:
        if "%dual_sf" in state.env:
            sf_ref = state.env["%dual_sf"]
            state.outputs["sf"] = (
                {"value": sf_ref, "allow": np.zeros(sf_ref.shape, dtype=np.float64)}
                if mode == "bound"
                else sf_ref
            )
        if state.segs and "row.threads" in g.pins:
            empty = (lambda off: off[1:] == off[:-1])(np.asarray(given[state.segs[0].seg[0]]))
            kept = {o_nm: i_nm for o_nm, i_nm in g.inplace}
            for name, val in list(state.outputs.items()):
                src = given[kept[name]] if name in kept else None
                for k in (("value", "allow") if isinstance(val, dict) else (None,)):
                    arr = np.array(val[k] if k else val)
                    if k:
                        val[k] = arr
                    else:
                        state.outputs[name] = arr
                    if arr.dtype.kind != "f" or arr.dtype.itemsize < 4:
                        raise _bad(f"an absent row of the output {name}", "an FP32 output")
                    fill = 0.0 if src is None or k == "allow" else np.asarray(src).reshape(arr.shape)[empty]
                    arr[empty] = fill

    return state.outputs


def prove_bit_exact(rule_name: str, prog: Any, inputs: dict[str, Any], *, plan: Any = None) -> bool:
    """Interpreter-backed proof that a ``BIT_EXACT_PROOF`` / ``EXACT`` rule preserves output bits on ``inputs``."""
    from .._core.rewrite import BUILTIN_RULES, Licence, rewrite_program

    rule = BUILTIN_RULES[rule_name]
    if rule.licence == Licence.OPT_CONTRACT:
        raise ValueError(f"OPT_CONTRACT rule {rule_name!r} is intentionally non-bit-exact; cannot prove_bit_exact")
    rw_prog, _ = rewrite_program(prog, rules=(rule_name,))
    if plan is None:
        from .._core.plan.core import make_plan
        plan = make_plan(prog)
    model = _interp.plan_order(plan)
    out_before = eval_graph(prog, inputs, mode="exact", model=model)
    out_after = eval_graph(rw_prog, inputs, mode="exact", model=model)
    if set(out_before.keys()) != set(out_after.keys()):
        return False
    for k in out_before:
        a = np.asarray(out_before[k])
        b = np.asarray(out_after[k])
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.view(np.uint8).tobytes() != b.view(np.uint8).tobytes():
            return False
    return True
