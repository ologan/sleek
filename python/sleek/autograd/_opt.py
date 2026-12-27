# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-stdlib static graph optimizer & fusion pass for ``sleek.autograd`` (zero PyTorch).

Runs in < 2 ms on CPU inside ``build_autograd_step(..., optimize=True)`` before reverse-mode
lowering and static ``SlabPlan`` packing:
  - ``fuse_add_rms_norm``: ``rms_norm(x + r, w)`` -> ``add_rms_norm(x, r, w)`` (even when ``x + r``
    also feeds a downstream residual skip connection, preserving exact semantics and saving HBM +
    backward gradient fan-out).
  - ``fuse_swiglu``: ``silu(g) * u`` (or ``u * silu(g)``) -> ``swiglu(g, u)`` (eliminating the
    intermediate ``silu`` activation and its backward gradient from the static slab).
  - ``fold_scale_scale``: consecutive single-use ``scale`` / ``neg`` chains -> single ``scale``.
  - ``dce_unused_op``: prunes dead pure ops whose outputs never contribute to ``loss``.

Every applied rewrite is recorded as an ``OptimizationRecord`` surfaced in ``sleek.explain(step)``.
Never fuses across ``ag.checkpoint(...)`` or ``ag.region(...)`` boundaries.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..dsl._core.egraph import (
    BLACKWELL_COST_MODEL,
    CONTRACT_EXACT,
    EGraph,
    ENode,
    build_stepgraph_rules,
)
from ..dsl._core.graph.slabs import TensorSpec
from ._ops import _promote_dtype, _sig_np


@dataclass(frozen=True)
class OptimizationRecord:
    """One verified static rewrite applied to an ``AutogradStep`` IR."""

    rule: str
    replaced_ops: tuple[str, ...]
    replacement_op: str | None
    eliminated_tensors: tuple[str, ...]
    est_bytes_saved: int
    detail: str
    contract: str = CONTRACT_EXACT
    cost_before: float | None = None
    cost_after: float | None = None

    def format_line(self) -> str:
        kb = self.est_bytes_saved / 1024.0
        mem = f" (~{kb:.1f} KiB slab/grad saved)" if self.est_bytes_saved > 0 else ""
        cost_s = (
            f" [{self.contract}, cost {self.cost_before:.1f}->{self.cost_after:.1f}]"
            if self.cost_before is not None and self.cost_after is not None
            else ""
        )
        return f"{self.rule}: {self.detail}{mem}{cost_s}"

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rule": self.rule,
            "replaced_ops": list(self.replaced_ops),
            "replacement_op": self.replacement_op,
            "eliminated_tensors": list(self.eliminated_tensors),
            "est_bytes_saved": int(self.est_bytes_saved),
            "detail": self.detail,
            "contract": self.contract,
        }
        if self.cost_before is not None and self.cost_after is not None:
            out["cost_before"] = float(self.cost_before)
            out["cost_after"] = float(self.cost_after)
        return out


def _spec_nbytes(shape: tuple[int, ...], dtype: str) -> int:
    return TensorSpec("_tmp", shape, dtype).nbytes


def _dtype_scale_bounds(dt: str) -> tuple[float, float]:
    """Return ``(min_normal_abs, max_finite_abs)`` safe scale bounds for ``dt``."""
    if dt == "float16":
        return 6.11e-5, 65504.0
    if dt in ("float32", "bfloat16"):
        return 1.18e-38, 3.3895e38
    if dt == "float64":
        return 2.23e-308, 1.79e308
    return 1.18e-38, 3.3895e38


def _scale_factors_safe(factors: Sequence[float], dt: str) -> float | None:
    """Return combined finite non-subnormal scale product iff folding ``factors`` is safe for ``dt``."""
    if not factors:
        return None
    min_norm, max_fin = _dtype_scale_bounds(dt)
    prod = 1.0
    for f in factors:
        if not math.isfinite(f) or f == 0.0:
            return None
        af = abs(f)
        if af < min_norm or af > max_fin:
            return None
        prod *= f
        if not math.isfinite(prod):
            return None
        ap = abs(prod)
        if ap == 0.0 or ap < min_norm or ap > max_fin:
            return None
    return prod


def _make_reshape_node(
    *,
    op_cls: type,
    name: str,
    xn: str,
    yn: str,
    in_shape: tuple[int, ...],
    out_shape: tuple[int, ...],
    region: str | None,
    saved_override: bool,
):
    xsh = tuple(int(d) for d in in_shape)
    osh = tuple(int(d) for d in out_shape)

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        ctx[yn][...] = ctx[xn].reshape(osh).astype(ctx[yn].dtype, copy=False)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]][...] = ctx[douts[0]].reshape(xsh).astype(ctx[dins[0]].dtype, copy=False)

    return op_cls(
        name=name,
        kind="reshape",
        inputs=(xn,),
        outputs=(yn,),
        saved=(),
        attrs={"shape": osh},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
        region=region,
        saved_override=saved_override,
    )


def _make_fused_add_rms_norm_node(
    *,
    op_cls: type,
    name: str,
    xn: str,
    rn: str,
    wn: str,
    yn: str,
    hn: str,
    eps_f: float,
    unit_offset: bool = False,
    region: str | None,
    saved_override: bool,
):
    u_off = bool(unit_offset)

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        hv = ctx[xn].astype(np.float64) + ctx[rn].astype(np.float64)
        ctx[hn][...] = hv.astype(ctx[hn].dtype)
        h_f64 = ctx[hn].astype(np.float64)
        wv = ctx[wn].astype(np.float64) + (1.0 if u_off else 0.0)
        rstd = 1.0 / np.sqrt(np.mean(h_f64 * h_f64, axis=-1, keepdims=True) + eps_f)
        ctx[yn][...] = (h_f64 * rstd * wv[None, :]).astype(ctx[yn].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy_key = f"d_{yn}" if f"d_{yn}" in douts else None
        dh_key = f"d_{hn}" if f"d_{hn}" in douts else None
        hv = ctx[hn].astype(np.float64)
        d = float(hv.shape[-1])
        rstd = 1.0 / np.sqrt(np.mean(hv * hv, axis=-1, keepdims=True) + eps_f)
        x_hat = hv * rstd

        if dins[2] is not None:
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                ctx[dins[2]][...] = np.sum(dy * x_hat, axis=0).astype(ctx[dins[2]].dtype)
            else:
                ctx[dins[2]].fill(0.0)

        if dins[0] is not None or dins[1] is not None:
            dh_total = np.zeros_like(hv, dtype=np.float64)
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                wv = ctx[wn].astype(np.float64) + (1.0 if u_off else 0.0)
                dy_w = dy * wv[None, :]
                dot = np.sum(dy_w * x_hat, axis=-1, keepdims=True) / d
                dh_total += rstd * (dy_w - x_hat * dot)
            if dh_key is not None:
                dh_total += ctx[dh_key].astype(np.float64)
            if dins[0] is not None:
                ctx[dins[0]][...] = dh_total.astype(ctx[dins[0]].dtype)
            if dins[1] is not None:
                ctx[dins[1]][...] = dh_total.astype(ctx[dins[1]].dtype)

    return op_cls(
        name=name,
        kind="add_rms_norm",
        inputs=(xn, rn, wn),
        outputs=(yn, hn),
        saved=(wn, hn),
        attrs={"eps": eps_f, "unit_offset": u_off},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
        region=region,
        saved_override=saved_override,
    )


def _make_fused_add_layer_norm_node(
    *,
    op_cls: type,
    name: str,
    xn: str,
    rn: str,
    wn: str,
    bn: str | None,
    yn: str,
    hn: str,
    eps_f: float,
    region: str | None,
    saved_override: bool,
):
    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        hv = ctx[xn].astype(np.float64) + ctx[rn].astype(np.float64)
        ctx[hn][...] = hv.astype(ctx[hn].dtype)
        h_f64 = ctx[hn].astype(np.float64)
        wv = ctx[wn].astype(np.float64)
        mu = np.mean(h_f64, axis=-1, keepdims=True)
        xc = h_f64 - mu
        rstd = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps_f)
        y = xc * rstd * wv[None, :]
        if bn is not None:
            y = y + ctx[bn].astype(np.float64)[None, :]
        ctx[yn][...] = y.astype(ctx[yn].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy_key = f"d_{yn}" if f"d_{yn}" in douts else None
        dh_key = f"d_{hn}" if f"d_{hn}" in douts else None
        hv = ctx[hn].astype(np.float64)
        mu = np.mean(hv, axis=-1, keepdims=True)
        xc = hv - mu
        rstd = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + eps_f)
        xhat = xc * rstd

        if dins[2] is not None:
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                ctx[dins[2]][...] = np.sum(dy * xhat, axis=0).astype(ctx[dins[2]].dtype)
            else:
                ctx[dins[2]].fill(0.0)

        if bn is not None and len(dins) > 3 and dins[3] is not None:
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                ctx[dins[3]][...] = np.sum(dy, axis=0).astype(ctx[dins[3]].dtype)
            else:
                ctx[dins[3]].fill(0.0)

        if dins[0] is not None or dins[1] is not None:
            dh_total = np.zeros_like(hv, dtype=np.float64)
            if dy_key is not None:
                dy = ctx[dy_key].astype(np.float64)
                wv = ctx[wn].astype(np.float64)
                g = dy * wv[None, :]
                c1 = np.mean(g, axis=-1, keepdims=True)
                c2 = np.mean(g * xhat, axis=-1, keepdims=True)
                dh_total += rstd * (g - c1 - xhat * c2)
            if dh_key is not None:
                dh_total += ctx[dh_key].astype(np.float64)
            if dins[0] is not None:
                ctx[dins[0]][...] = dh_total.astype(ctx[dins[0]].dtype)
            if dins[1] is not None:
                ctx[dins[1]][...] = dh_total.astype(ctx[dins[1]].dtype)

    inputs = (xn, rn, wn) if bn is None else (xn, rn, wn, bn)
    return op_cls(
        name=name,
        kind="add_layer_norm",
        inputs=inputs,
        outputs=(yn, hn),
        saved=(wn, hn),
        attrs={"eps": eps_f, "has_bias": bn is not None},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
        region=region,
        saved_override=saved_override,
    )


def _make_fused_swiglu_node(
    *,
    op_cls: type,
    name: str,
    gn: str,
    un: str,
    yn: str,
    region: str | None,
    saved_override: bool,
):
    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        gv = ctx[gn].astype(np.float64)
        uv = ctx[un].astype(np.float64)
        ctx[yn][...] = (gv * _sig_np(gv) * uv).astype(ctx[yn].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        dy = ctx[douts[0]].astype(np.float64)
        gv = ctx[gn].astype(np.float64)
        uv = ctx[un].astype(np.float64)
        s = _sig_np(gv)
        if dins[0] is not None:
            dsilu = s * (1.0 + gv * (1.0 - s))
            ctx[dins[0]][...] = (dy * uv * dsilu).astype(ctx[dins[0]].dtype)
        if dins[1] is not None:
            ctx[dins[1]][...] = (dy * gv * s).astype(ctx[dins[1]].dtype)

    return op_cls(
        name=name,
        kind="swiglu",
        inputs=(gn, un),
        outputs=(yn,),
        saved=(gn, un),
        attrs={},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
        region=region,
        saved_override=saved_override,
    )


def _make_folded_scale_node(
    *,
    op_cls: type,
    name: str,
    xn: str,
    yn: str,
    factor: float,
    region: str | None,
    saved_override: bool,
):
    fac = float(factor)

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        ctx[yn][...] = (ctx[xn].astype(np.float64) * fac).astype(ctx[yn].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        if dins[0] is not None:
            ctx[dins[0]][...] = (ctx[douts[0]].astype(np.float64) * fac).astype(ctx[dins[0]].dtype)

    return op_cls(
        name=name,
        kind="scale",
        inputs=(xn,),
        outputs=(yn,),
        saved=(),
        attrs={"factor": fac},
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
        region=region,
        saved_override=saved_override,
    )


def _make_fused_linear_xent_node(
    *,
    op_cls: type,
    name: str,
    hn: str,
    wn: str,
    tn: str,
    yn: str,
    chunk_size: int,
    region: str | None,
    saved_override: bool,
):
    from ._linear_xent import linear_cross_entropy_bwd_numpy, linear_cross_entropy_fwd_numpy

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        mean_l, _lse, _val, _iv = linear_cross_entropy_fwd_numpy(ctx[hn], ctx[wn], ctx[tn])
        ctx[yn][0] = mean_l

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        need_dh = dins[0] is not None
        need_dw = dins[1] is not None
        if not (need_dh or need_dw):
            return
        dl = float(ctx[douts[0]].reshape(-1)[0])
        dh, dw = linear_cross_entropy_bwd_numpy(
            ctx[hn], ctx[wn], ctx[tn], dl, need_dh=need_dh, need_dw=need_dw
        )
        if need_dh and dh is not None:
            ctx[dins[0]][...] = dh.astype(ctx[dins[0]].dtype)
        if need_dw and dw is not None:
            ctx[dins[1]][...] = dw.astype(ctx[dins[1]].dtype)

    return op_cls(
        name=name,
        kind="linear_cross_entropy",
        inputs=(hn, wn, tn),
        outputs=(yn,),
        saved=(hn, wn, tn),
        attrs={
            "chunk_size": int(chunk_size),
            "ignore_index": -100,
            "label_smoothing": 0.0,
            "z_loss": 0.0,
            "softcap": 0.0,
        },
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
        region=region,
        saved_override=saved_override,
    )


def _fuse_add_norm(
    *,
    j: int,
    op_j: Any,
    best_node: ENode,
    ops: list[Any],
    builder: Any,
    op_cls: type,
    protected: frozenset[str],
    producer: dict[str, int],
    uses: dict[str, list[int]],
    consumed: set[int],
    expanded: dict[int, list[Any]],
    eliminated_specs: set[str],
    records: list[OptimizationRecord],
    same_scope,
) -> bool:
    """Shared direct and reshape-bridged residual ``add + {rms_norm, layer_norm}`` fusion pass."""
    norm_kind = op_j.kind
    fused_kind = f"add_{norm_kind}"
    rule_name = f"fuse_{fused_kind}"
    fused_name = f"fused_{fused_kind}_{op_j.name}"
    eps_f = float(op_j.attrs.get("eps", 1e-5))
    unit_off = (norm_kind == "rms_norm") and bool(op_j.attrs.get("unit_offset", False))
    has_bias = (norm_kind == "layer_norm") and bool(op_j.attrs.get("has_bias"))
    hn_in, wn = op_j.inputs[0], op_j.inputs[1]
    bn = op_j.inputs[2] if (has_bias and len(op_j.inputs) > 2) else None
    yn = op_j.outputs[0]
    b_arg = f", {bn}" if bn is not None else ""
    if hn_in in protected:
        return False

    c_before = BLACKWELL_COST_MODEL.op_cost("tensor_add") + BLACKWELL_COST_MODEL.op_cost(norm_kind)
    c_after = BLACKWELL_COST_MODEL.op_cost(fused_kind)

    def _build_fused(xn: str, rn: str, hn: str):
        if norm_kind == "rms_norm":
            return _make_fused_add_rms_norm_node(
                op_cls=op_cls,
                name=fused_name,
                xn=xn,
                rn=rn,
                wn=wn,
                yn=yn,
                hn=hn,
                eps_f=eps_f,
                unit_offset=unit_off,
                region=op_j.region,
                saved_override=op_j.saved_override,
            )
        return _make_fused_add_layer_norm_node(
            op_cls=op_cls,
            name=fused_name,
            xn=xn,
            rn=rn,
            wn=wn,
            bn=bn,
            yn=yn,
            hn=hn,
            eps_f=eps_f,
            region=op_j.region,
            saved_override=op_j.saved_override,
        )

    p_idx = producer.get(hn_in)
    if p_idx is None or p_idx >= j or p_idx in consumed or ops[p_idx] is None or not same_scope(p_idx, j):
        return False

    # Case 1: Direct e-graph matched `norm(tensor_add(x, r), w[, b]) -> add_norm(x, r, w[, b])`
    if best_node.op == fused_kind and ops[p_idx].kind == "add":
        op_i = ops[p_idx]
        xn, rn = op_i.inputs[0], op_i.inputs[1]
        sh_x, dt_x = builder.specs[xn]
        sh_r, dt_r = builder.specs[rn]
        sh_h, dt_h = builder.specs[hn_in]
        _sh_y, dt_y = builder.specs[yn]
        if (
            len(sh_x) == 2
            and sh_x == sh_r == sh_h
            and dt_h == _promote_dtype(dt_x, dt_r)
            and dt_y == dt_h
            and not any(p_idx < c_idx < j for c_idx in uses.get(hn_in, ()))
        ):
            ops[j] = _build_fused(xn, rn, hn_in)
            ops[p_idx] = None
            consumed.add(p_idx)
            producer[hn_in] = j
            gdt_h = "float32" if dt_h in ("bfloat16", "float16", "float32") else dt_h
            saved_b = _spec_nbytes(sh_h, gdt_h)
            records.append(
                OptimizationRecord(
                    rule=rule_name,
                    replaced_ops=(op_i.name, op_j.name),
                    replacement_op=fused_name,
                    eliminated_tensors=(),
                    est_bytes_saved=saved_b,
                    detail=f"{op_i.name} + {op_j.name} -> {fused_name}({xn}, {rn}, {wn}{b_arg})",
                    contract=CONTRACT_EXACT,
                    cost_before=c_before,
                    cost_after=c_after,
                )
            )
            return True

    # Case 2: Reshape-bridged residual fusion `norm(reshape(add(x, r), (M, D)), w[, b])`
    if ops[p_idx].kind != "reshape":
        return False
    op_r = ops[p_idx]
    hn = op_r.inputs[0]
    i = producer.get(hn)
    if (
        i is None
        or i >= p_idx
        or i in consumed
        or ops[i] is None
        or ops[i].kind != "add"
        or not same_scope(i, j)
    ):
        return False

    op_i = ops[i]
    xn, rn = op_i.inputs[0], op_i.inputs[1]
    sh_x, dt_x = builder.specs[xn]
    sh_r, dt_r = builder.specs[rn]
    sh_h, dt_h = builder.specs[hn]
    sh_h2d, dt_h2d = builder.specs[hn_in]
    _sh_y, dt_y = builder.specs[yn]
    if not (
        len(sh_x) >= 2
        and sh_x == sh_r == sh_h
        and len(sh_h2d) == 2
        and int(sh_h2d[1]) == int(sh_x[-1])
        and int(math.prod(sh_x[:-1])) == int(sh_h2d[0])
        and dt_h == _promote_dtype(dt_x, dt_r)
        and dt_h2d == dt_h
        and dt_y == dt_h
        and not any(i < c_idx < j and c_idx != p_idx for c_idx in uses.get(hn, ()))
        and not any(p_idx < c_idx < j for c_idx in uses.get(hn_in, ()))
    ):
        return False

    seq: list[Any] = []
    if sh_x == sh_h2d:
        x2d_n = xn
    else:
        x2d_n = builder._fresh("rsh_x2d")
        builder.specs[x2d_n] = (sh_h2d, dt_x)
        seq.append(
            _make_reshape_node(
                op_cls=op_cls,
                name=builder._fresh("reshape"),
                xn=xn,
                yn=x2d_n,
                in_shape=sh_x,
                out_shape=sh_h2d,
                region=op_j.region,
                saved_override=op_j.saved_override,
            )
        )
    if rn == xn:
        r2d_n = x2d_n
    elif sh_r == sh_h2d:
        r2d_n = rn
    else:
        r2d_n = builder._fresh("rsh_r2d")
        builder.specs[r2d_n] = (sh_h2d, dt_r)
        seq.append(
            _make_reshape_node(
                op_cls=op_cls,
                name=builder._fresh("reshape"),
                xn=rn,
                yn=r2d_n,
                in_shape=sh_r,
                out_shape=sh_h2d,
                region=op_j.region,
                saved_override=op_j.saved_override,
            )
        )
    fused_node = _build_fused(x2d_n, r2d_n, hn_in)
    seq.append(fused_node)
    need_h = (hn in protected) or any(c_idx != p_idx for c_idx in uses.get(hn, ()))
    dropped_h: tuple[str, ...] = ()
    if need_h:
        seq.append(
            _make_reshape_node(
                op_cls=op_cls,
                name=builder._fresh("reshape"),
                xn=hn_in,
                yn=hn,
                in_shape=sh_h2d,
                out_shape=sh_h,
                region=op_j.region,
                saved_override=op_j.saved_override,
            )
        )
        producer[hn] = j
    else:
        eliminated_specs.add(hn)
        dropped_h = (hn,)
    ops[j] = fused_node
    expanded[j] = seq
    ops[i] = None
    ops[p_idx] = None
    consumed.add(i)
    consumed.add(p_idx)
    producer[hn_in] = j
    gdt_h = "float32" if dt_h in ("bfloat16", "float16", "float32") else dt_h
    saved_b = _spec_nbytes(sh_h, gdt_h) + (0 if need_h else _spec_nbytes(sh_h, dt_h))
    records.append(
        OptimizationRecord(
            rule=rule_name,
            replaced_ops=(op_i.name, op_r.name, op_j.name),
            replacement_op=fused_name,
            eliminated_tensors=dropped_h,
            est_bytes_saved=saved_b,
            detail=f"{op_i.name} + {op_r.name} + {op_j.name} -> {fused_name}({x2d_n}, {r2d_n}, {wn}{b_arg})",
            contract=CONTRACT_EXACT,
            cost_before=c_before,
            cost_after=c_after,
        )
    )
    return True


def egraph_optimize_step_ops(
    builder: Any,
    *,
    loss_name: str,
    wrt_set: set[str],
    max_iters: int = 6,
    protected_outputs: set[str] | frozenset[str] | None = None,
) -> tuple[OptimizationRecord, ...]:
    """Exact-contract Tier-1 e-graph fusion & cleanup pass over ``builder.ops``.

    Each ``(checkpoint, saved_region, region, saved_override)`` scope is interned into its own
    isolated ``EGraph`` so tensors crossing ``ag.checkpoint`` / ``ag.region`` boundaries are
    opaque leaves and fusions can NEVER cross region boundaries by construction.

    Saturates strictly under ``contract="exact"`` with ``build_stepgraph_rules()`` and
    ``BLACKWELL_COST_MODEL`` (HBM-trip costs), lowering verified rewrites:
      - ``rms_norm(add(x, r), w) -> add_rms_norm(x, r, w)``
      - ``mul(silu(g), u)`` / ``mul(u, silu(g)) -> swiglu(g, u)``
      - ``scale`` / ``neg`` chains -> single folded ``scale``
      - ``cross_entropy(linear(h, w), t) -> linear_cross_entropy(h, w, t)``
      - dead pure-op elimination (``dce_unused_op``)

    Returns an ordered tuple of proof-carrying ``OptimizationRecord`` entries for ``sleek.explain()``.
    """
    from ._linear_xent import bytes_saved_vs_materialized, choose_chunk_size

    ops = list(builder.ops)
    if not ops:
        return ()
    op_cls = type(ops[0])
    protected: frozenset[str] = frozenset({loss_name, *(protected_outputs or ())})

    # Tag each op with its enclosing checkpoint/saved-region id so spans remain exact after edits.
    ckpt_tag: list[int | None] = [None] * len(ops)
    for cid, (s, e, _lbl) in enumerate(builder.checkpoints):
        for k in range(s, e):
            if 0 <= k < len(ops):
                ckpt_tag[k] = cid
    saved_tag: list[int | None] = [None] * len(ops)
    for sid, (s, e, _lbl) in enumerate(builder.saved_regions):
        for k in range(s, e):
            if 0 <= k < len(ops):
                saved_tag[k] = sid

    # Assign a monotonically incrementing contiguous-run segment_id so non-adjacent regions
    # separated by ag.checkpoint(...) / ag.region(...) NEVER share an EGraph or fuse across boundaries.
    scopes: list[tuple[int, int | None, int | None, str | None, bool]] = []
    seg_id = 0
    prev_raw_scope: tuple[int | None, int | None, str | None, bool] | None = None
    for idx, op in enumerate(ops):
        raw_sc = (ckpt_tag[idx], saved_tag[idx], op.region, bool(op.saved_override))
        if prev_raw_scope is not None and raw_sc != prev_raw_scope:
            seg_id += 1
        prev_raw_scope = raw_sc
        scopes.append((seg_id, *raw_sc))

    def _same_scope(i: int, j: int) -> bool:
        return scopes[i] == scopes[j]

    # Compute initial active set, uses, and producer map for legality guards
    _non_diff_dts = (
        "int32",
        "int64",
        "uint32",
        "uint64",
        "int16",
        "int8",
        "uint8",
        "bool",
        "float4_e2m1fn_x2",
    )
    active: set[str] = {w for w in wrt_set if w in builder.specs and builder.specs[w][1] not in _non_diff_dts}
    for op in ops:
        if op.bwd_numpy is None:
            continue
        nd_in = op.attrs.get("_non_diff_inputs", ())
        nd_out = op.attrs.get("_non_diff_outputs", ())
        if any(
            inp in active
            for i, inp in enumerate(op.inputs)
            if i not in nd_in and inp in builder.specs and builder.specs[inp][1] not in _non_diff_dts
        ):
            for j, out in enumerate(op.outputs):
                if j not in nd_out and out in builder.specs and builder.specs[out][1] not in _non_diff_dts:
                    active.add(out)

    uses: dict[str, list[int]] = {}
    producer: dict[str, int] = {}
    for idx, op in enumerate(ops):
        for inp in op.inputs:
            uses.setdefault(inp, []).append(idx)
        for out in op.outputs:
            producer[out] = idx

    records: list[OptimizationRecord] = []
    eliminated_specs: set[str] = set()
    consumed: set[int] = set()
    expanded: dict[int, list[Any]] = {}

    # Pass 0: Fold redundant same-dtype `cast(x, x.dtype)` nodes cleanly before e-graph saturation
    # (rewiring consumers in-scope and adapting CPU closures so downstream fusions also see `x`).
    def _wrap_cast_alias_fwd(fn: Any, old_name: str, new_name: str) -> Any:
        def _w(ctx: dict[str, Any]) -> None:
            sub = dict(ctx)
            sub[old_name] = ctx[new_name]
            fn(sub)

        return _w

    def _wrap_cast_alias_bwd(fn: Any, old_name: str, new_name: str) -> Any:
        def _w(ctx: dict[str, Any], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
            sub = dict(ctx)
            if new_name in ctx:
                sub[old_name] = ctx[new_name]
            fn(sub, douts, dins)

        return _w

    for idx, op in enumerate(ops):
        if op is None or op.kind != "cast" or len(op.inputs) != 1 or len(op.outputs) != 1:
            continue
        xn, yn = op.inputs[0], op.outputs[0]
        if yn in protected or xn not in builder.specs or yn not in builder.specs:
            continue
        sh_x, dt_x = builder.specs[xn]
        sh_y, dt_y = builder.specs[yn]
        if dt_x != dt_y or sh_x != sh_y:
            continue
        cons = uses.get(yn, ())
        if not all(_same_scope(idx, c_idx) for c_idx in cons):
            continue
        for c_idx in cons:
            cop = ops[c_idx]
            if cop is None:
                continue
            new_ins = tuple(xn if t == yn else t for t in cop.inputs)
            new_saved = tuple(dict.fromkeys(xn if t == yn else t for t in cop.saved))
            ops[c_idx] = op_cls(
                name=cop.name,
                kind=cop.kind,
                inputs=new_ins,
                outputs=cop.outputs,
                saved=new_saved,
                attrs=cop.attrs,
                fwd_numpy=_wrap_cast_alias_fwd(cop.fwd_numpy, yn, xn),
                bwd_numpy=(_wrap_cast_alias_bwd(cop.bwd_numpy, yn, xn) if cop.bwd_numpy is not None else None),
                region=cop.region,
                saved_override=cop.saved_override,
            )
            uses.setdefault(xn, []).append(c_idx)
        uses[yn] = []
        if xn in uses:
            uses[xn] = [u for u in uses[xn] if u != idx]
        ops[idx] = None
        consumed.add(idx)
        eliminated_specs.add(yn)
        saved_b = _spec_nbytes(sh_y, dt_y)
        c_unit = BLACKWELL_COST_MODEL.op_cost("cast")
        records.append(
            OptimizationRecord(
                rule="fold_redundant_cast",
                replaced_ops=(op.name,),
                replacement_op=None,
                eliminated_tensors=(yn,),
                est_bytes_saved=saved_b,
                detail=f"{op.name}({xn} -> {yn}, dtype={dt_y}) folded to {xn}",
                contract=CONTRACT_EXACT,
                cost_before=c_unit,
                cost_after=0.0,
            )
        )

    # Build one isolated EGraph per contiguous scope segment so cross-region boundaries are impassable
    step_rules = build_stepgraph_rules()
    scope_groups: dict[tuple[int, int | None, int | None, str | None, bool], list[int]] = {}
    for idx, sc in enumerate(scopes):
        if ops[idx] is not None:
            scope_groups.setdefault(sc, []).append(idx)

    # Map op index -> (extracted best ENode, original cost, extracted cost)
    best_by_op: dict[int, tuple[ENode, float, float]] = {}
    for indices in scope_groups.values():
        eg = EGraph()
        t_to_ec: dict[str, int] = {}
        op_root_ec: dict[int, int] = {}
        op_orig_cost: dict[int, float] = {}

        for idx in indices:
            op = ops[idx]
            if op is None:
                continue
            in_ecs_list: list[int] = []
            for inp in op.inputs:
                ec = t_to_ec.get(inp)
                if ec is None:
                    ec = eg.add(ENode("tensor", (), inp))
                    t_to_ec[inp] = ec
                in_ecs_list.append(ec)
            in_ecs = tuple(in_ecs_list)
            if op.kind == "add" and len(in_ecs) == 2:
                node = ENode("tensor_add", in_ecs)
            elif op.kind == "rms_norm" and len(in_ecs) == 2:
                node = ENode(
                    "rms_norm",
                    in_ecs,
                    (float(op.attrs.get("eps", 1e-5)), bool(op.attrs.get("unit_offset", False))),
                )
            elif op.kind == "layer_norm" and len(in_ecs) in (2, 3):
                node = ENode("layer_norm", in_ecs, float(op.attrs.get("eps", 1e-5)))
            elif op.kind == "silu" and len(in_ecs) == 1:
                node = ENode("silu", in_ecs)
            elif op.kind == "mul" and len(in_ecs) == 2:
                node = ENode("mul_tensor", in_ecs)
            elif op.kind == "scale" and len(in_ecs) == 1:
                node = ENode("scale", in_ecs, float(op.attrs.get("factor", 1.0)))
            elif op.kind == "linear" and len(in_ecs) >= 2:
                node = ENode("linear", in_ecs, bool(op.attrs.get("has_bias", False)))
            elif op.kind == "cross_entropy" and len(in_ecs) == 2:
                node = ENode("cross_entropy", in_ecs)
            else:
                node = ENode(f"op:{op.kind}", in_ecs, op.name)

            out_ec = eg.add(node)
            op_root_ec[idx] = out_ec
            # Record pre-saturation single-node + children local cost for exact proof deltas
            if len(op.outputs) == 1:
                t_to_ec[op.outputs[0]] = out_ec
            else:
                for out_i, out_name in enumerate(op.outputs):
                    t_to_ec[out_name] = eg.add(ENode("tuple_get", (out_ec,), out_i))
            op_orig_cost[idx] = BLACKWELL_COST_MODEL.op_cost(node.op)

        # Saturate strictly under contract="exact"
        eg.saturate(step_rules, max_iters=max_iters, allow_fast_contract=False)
        best_nodes, best_costs = BLACKWELL_COST_MODEL._compute_best_nodes(eg)
        for idx in indices:
            if idx not in op_root_ec:
                continue
            rc = eg.find(op_root_ec[idx])
            bn = best_nodes[rc]
            best_by_op[idx] = (bn, op_orig_cost[idx], best_costs[rc])

    # Lower extracted e-graph winners back into concrete `_OpNode`s with full SSA/dtype/shape guards
    for j in range(len(ops)):
        op_j = ops[j]
        if op_j is None or j in consumed:
            continue
        best_node, _orig_c, _best_c = best_by_op[j]

        # 1. Unified residual `add + {rms_norm, layer_norm}` fusion (direct e-graph + reshape-bridged)
        if op_j.kind in ("rms_norm", "layer_norm"):
            if _fuse_add_norm(
                j=j,
                op_j=op_j,
                best_node=best_node,
                ops=ops,
                builder=builder,
                op_cls=op_cls,
                protected=protected,
                producer=producer,
                uses=uses,
                consumed=consumed,
                expanded=expanded,
                eliminated_specs=eliminated_specs,
                records=records,
                same_scope=_same_scope,
            ):
                continue

        # 2. E-graph matched `mul(silu(g), u)` or `mul(u, silu(g)) -> swiglu(g, u)`
        if op_j.kind == "mul" and best_node.op == "swiglu":
            a_n, b_n = op_j.inputs[0], op_j.inputs[1]
            yn = op_j.outputs[0]
            match: tuple[int, str, str, str] | None = None
            for cand_s, cand_u in ((a_n, b_n), (b_n, a_n)):
                i = producer.get(cand_s)
                if i is None or i >= j or i in consumed or ops[i] is None:
                    continue
                op_i = ops[i]
                if op_i.kind != "silu" or not _same_scope(i, j):
                    continue
                if cand_s in protected or uses.get(cand_s) != [j]:
                    continue
                gn = op_i.inputs[0]
                sh_g, dt_g = builder.specs[gn]
                sh_u, dt_u = builder.specs[cand_u]
                _sh_y, dt_y = builder.specs[yn]
                if sh_g != sh_u or dt_y != _promote_dtype(dt_g, dt_u):
                    continue
                if (gn in active) != (cand_u in active):
                    continue
                match = (i, cand_s, gn, cand_u)
                break
            if match is None:
                continue
            i, sn, gn, un = match
            op_i = ops[i]
            fused_name = f"fused_swiglu_{op_j.name}"
            ops[j] = _make_fused_swiglu_node(
                op_cls=op_cls,
                name=fused_name,
                gn=gn,
                un=un,
                yn=yn,
                region=op_j.region,
                saved_override=op_j.saved_override,
            )
            ops[i] = None
            consumed.add(i)
            eliminated_specs.add(sn)
            sh_s, dt_s = builder.specs[sn]
            gdt_s = "float32" if dt_s in ("bfloat16", "float16", "float32") else dt_s
            saved_b = _spec_nbytes(sh_s, dt_s) + (_spec_nbytes(sh_s, gdt_s) if sn in active else 0)
            c_before = BLACKWELL_COST_MODEL.op_cost("silu") + BLACKWELL_COST_MODEL.op_cost("mul_tensor")
            c_after = BLACKWELL_COST_MODEL.op_cost("swiglu")
            records.append(
                OptimizationRecord(
                    rule="fuse_swiglu",
                    replaced_ops=(op_i.name, op_j.name),
                    replacement_op=fused_name,
                    eliminated_tensors=(sn,),
                    est_bytes_saved=saved_b,
                    detail=f"{op_i.name} * {op_j.name} -> {fused_name}({gn}, {un}) [dropped {sn}]",
                    contract=CONTRACT_EXACT,
                    cost_before=c_before,
                    cost_after=c_after,
                )
            )
            continue

        # 3. E-graph matched `scale` / `neg` chain folding (handles 2+ chained ops!)
        if op_j.kind == "scale" and best_node.op == "scale":
            yn = op_j.outputs[0]
            dt_y = builder.specs[yn][1]
            cur_fac = float(op_j.attrs.get("factor", 1.0))
            if _scale_factors_safe((cur_fac,), dt_y) is None:
                continue
            # Defer interior scale ops to the tail ONLY when combining with the next scale is dtype-safe
            # so an overflowing tail never blocks folding an earlier valid 2+ scale prefix.
            if yn not in protected and len(uses.get(yn, ())) == 1:
                nxt_idx = uses[yn][0]
                nxt_op = ops[nxt_idx]
                if (
                    nxt_op is not None
                    and nxt_op.kind == "scale"
                    and _same_scope(j, nxt_idx)
                    and builder.specs[nxt_op.outputs[0]][1] == dt_y
                    and best_by_op[nxt_idx][0].op == "scale"
                    and _scale_factors_safe((cur_fac, float(nxt_op.attrs.get("factor", 1.0))), dt_y) is not None
                ):
                    continue
            # Walk single-use backward chain of scale ops in the same scope, stopping before any unsafe overflow/underflow
            chain_indices: list[int] = [j]
            chain_factors_rev: list[float] = [cur_fac]
            cur_in = op_j.inputs[0]
            cur_idx = j
            while True:
                p_idx = producer.get(cur_in)
                if p_idx is None or p_idx >= cur_idx or p_idx in consumed or ops[p_idx] is None:
                    break
                p_op = ops[p_idx]
                if p_op.kind != "scale" or not _same_scope(p_idx, j):
                    break
                if cur_in in protected or uses.get(cur_in) != [cur_idx]:
                    break
                p_in = p_op.inputs[0]
                if builder.specs[p_in][1] != builder.specs[cur_in][1] or builder.specs[cur_in][1] != dt_y:
                    break
                p_fac = float(p_op.attrs.get("factor", 1.0))
                cand_factors = [p_fac, *reversed(chain_factors_rev)]
                if _scale_factors_safe(cand_factors, dt_y) is None:
                    break
                chain_indices.append(p_idx)
                chain_factors_rev.append(p_fac)
                cur_in = p_in
                cur_idx = p_idx
            if len(chain_indices) < 2:
                continue
            chain_indices.reverse()
            chain_factors = list(reversed(chain_factors_rev))
            prod = _scale_factors_safe(chain_factors, dt_y)
            if prod is None:
                continue
            root_x = ops[chain_indices[0]].inputs[0]
            folded_name = f"folded_scale_{op_j.name}"
            replaced_names = tuple(ops[k].name for k in chain_indices)
            dropped_tensors = tuple(ops[k].outputs[0] for k in chain_indices[:-1])
            saved_b = sum(_spec_nbytes(*builder.specs[t]) for t in dropped_tensors)
            ops[j] = _make_folded_scale_node(
                op_cls=op_cls,
                name=folded_name,
                xn=root_x,
                yn=yn,
                factor=prod,
                region=op_j.region,
                saved_override=op_j.saved_override,
            )
            for k in chain_indices[:-1]:
                ops[k] = None
                consumed.add(k)
            for t in dropped_tensors:
                eliminated_specs.add(t)
            c_unit = BLACKWELL_COST_MODEL.op_cost("scale")
            chain_desc = " -> ".join(f"{nm}({fac:g})" for nm, fac in zip(replaced_names, chain_factors, strict=True))
            records.append(
                OptimizationRecord(
                    rule="fold_scale_scale",
                    replaced_ops=replaced_names,
                    replacement_op=folded_name,
                    eliminated_tensors=dropped_tensors,
                    est_bytes_saved=saved_b,
                    detail=f"{chain_desc} => {folded_name}({prod:g})",
                    contract=CONTRACT_EXACT,
                    cost_before=c_unit * len(chain_indices),
                    cost_after=c_unit,
                )
            )
            continue

        # 4. E-graph matched `cross_entropy(linear(h, w), t) -> linear_cross_entropy(h, w, t)`
        if op_j.kind == "cross_entropy" and best_node.op == "linear_cross_entropy":
            ln, tn = op_j.inputs[0], op_j.inputs[1]
            yn = op_j.outputs[0]
            i = producer.get(ln)
            if i is None or i >= j or i in consumed or ops[i] is None:
                continue
            op_i = ops[i]
            if op_i.kind != "linear" or op_i.attrs.get("has_bias") or not _same_scope(i, j):
                continue
            if ln in protected or len(uses.get(ln, ())) != 1:
                continue
            hn, wn = op_i.inputs[0], op_i.inputs[1]
            sh_h, dt_h = builder.specs[hn]
            sh_w, dt_w = builder.specs[wn]
            if dt_h not in ("bfloat16", "float16") or dt_w != dt_h:
                continue
            if builder.specs[tn][1] not in ("int32", "int64"):
                continue
            if len(sh_h) != 2 or len(sh_w) != 2:
                continue
            m_dim, v_dim = int(sh_h[0]), int(sh_w[0])
            if v_dim < 2048 or m_dim < 64:
                continue
            bc = choose_chunk_size(m_dim, v_dim, "auto")
            fused_name = f"fused_linear_xent_{op_j.name}"
            ops[j] = _make_fused_linear_xent_node(
                op_cls=op_cls,
                name=fused_name,
                hn=hn,
                wn=wn,
                tn=tn,
                yn=yn,
                chunk_size=bc,
                region=op_j.region,
                saved_override=op_j.saved_override,
            )
            ops[i] = None
            consumed.add(i)
            eliminated_specs.add(ln)
            saved_b = bytes_saved_vs_materialized(m_dim, v_dim, bc)
            c_before = BLACKWELL_COST_MODEL.op_cost("linear") + BLACKWELL_COST_MODEL.op_cost("cross_entropy")
            c_after = BLACKWELL_COST_MODEL.op_cost("linear_cross_entropy")
            records.append(
                OptimizationRecord(
                    rule="fuse_linear_cross_entropy",
                    replaced_ops=(op_i.name, op_j.name),
                    replacement_op=fused_name,
                    eliminated_tensors=(ln,),
                    est_bytes_saved=saved_b,
                    detail=f"{op_i.name} + {op_j.name} -> {fused_name}({hn}, {wn}, {tn}, chunk_size={bc})",
                    contract=CONTRACT_EXACT,
                    cost_before=c_before,
                    cost_after=c_after,
                )
            )

    # Pass 5: Dead-code elimination for pure ops whose outputs never reach `loss_name` or `protected_outputs`
    live_tensors: set[str] = set(protected)
    for idx in range(len(ops) - 1, -1, -1):
        op = ops[idx]
        if op is None:
            continue
        seq = expanded.get(idx)
        if seq is not None:
            kept_seq: list[Any] = []
            for sub_op in reversed(seq):
                if sub_op.kind.startswith("custom:") or any(o in live_tensors for o in sub_op.outputs):
                    live_tensors.update(sub_op.inputs)
                    kept_seq.append(sub_op)
                else:
                    saved_b = sum(_spec_nbytes(*builder.specs[o]) for o in sub_op.outputs if o in builder.specs)
                    for o in sub_op.outputs:
                        eliminated_specs.add(o)
                    records.append(
                        OptimizationRecord(
                            rule="dce_unused_op",
                            replaced_ops=(sub_op.name,),
                            replacement_op=None,
                            eliminated_tensors=sub_op.outputs,
                            est_bytes_saved=saved_b,
                            detail=f"pruned unused {sub_op.name} ({sub_op.kind})",
                            contract=CONTRACT_EXACT,
                            cost_before=BLACKWELL_COST_MODEL.op_cost(sub_op.kind),
                            cost_after=0.0,
                        )
                    )
            kept_seq.reverse()
            if kept_seq:
                expanded[idx] = kept_seq
            else:
                expanded.pop(idx, None)
                ops[idx] = None
            continue
        if op.kind.startswith("custom:") or any(o in live_tensors for o in op.outputs):
            live_tensors.update(op.inputs)
        else:
            saved_b = sum(_spec_nbytes(*builder.specs[o]) for o in op.outputs if o in builder.specs)
            for o in op.outputs:
                eliminated_specs.add(o)
            records.append(
                OptimizationRecord(
                    rule="dce_unused_op",
                    replaced_ops=(op.name,),
                    replacement_op=None,
                    eliminated_tensors=op.outputs,
                    est_bytes_saved=saved_b,
                    detail=f"pruned unused {op.name} ({op.kind})",
                    contract=CONTRACT_EXACT,
                    cost_before=BLACKWELL_COST_MODEL.op_cost(op.kind),
                    cost_after=0.0,
                )
            )
            ops[idx] = None

    if not records:
        return ()

    # Compact surviving ops and rebuild checkpoint / saved_region index spans cleanly
    new_ops: list[Any] = []
    ckpt_bounds: dict[int, list[int]] = {}
    saved_bounds: dict[int, list[int]] = {}
    for old_idx, op in enumerate(ops):
        if op is None:
            continue
        emitted = expanded.get(old_idx, [op])
        for e_op in emitted:
            new_idx = len(new_ops)
            new_ops.append(e_op)
            cid = ckpt_tag[old_idx]
            if cid is not None:
                b = ckpt_bounds.get(cid)
                if b is None:
                    ckpt_bounds[cid] = [new_idx, new_idx + 1]
                else:
                    b[1] = new_idx + 1
            sid = saved_tag[old_idx]
            if sid is not None:
                b = saved_bounds.get(sid)
                if b is None:
                    saved_bounds[sid] = [new_idx, new_idx + 1]
                else:
                    b[1] = new_idx + 1

    builder.ops = new_ops
    builder.checkpoints = [
        (ckpt_bounds[cid][0], ckpt_bounds[cid][1], lbl)
        for cid, (_s, _e, lbl) in enumerate(builder.checkpoints)
        if cid in ckpt_bounds
    ]
    builder.saved_regions = [
        (saved_bounds[sid][0], saved_bounds[sid][1], lbl)
        for sid, (_s, _e, lbl) in enumerate(builder.saved_regions)
        if sid in saved_bounds
    ]
    for dead_t in eliminated_specs:
        if dead_t not in builder.persistent_inputs and dead_t not in protected:
            builder.specs.pop(dead_t, None)

    return tuple(records)


def optimize_traced_ops(
    builder: Any,
    *,
    loss_name: str,
    wrt_set: set[str],
    protected_outputs: set[str] | frozenset[str] | None = None,
) -> tuple[OptimizationRecord, ...]:
    """Apply exact static fusion & cleanup passes in-place on ``builder.ops`` and region spans.

    Delegates to the Tier-1 exact-contract e-graph optimizer ``egraph_optimize_step_ops``.
    Returns an ordered tuple of ``OptimizationRecord`` proof entries for ``sleek.explain()``.
    """
    return egraph_optimize_step_ops(
        builder,
        loss_name=loss_name,
        wrt_set=wrt_set,
        protected_outputs=protected_outputs,
    )


__all__ = ["OptimizationRecord", "egraph_optimize_step_ops", "optimize_traced_ops"]
