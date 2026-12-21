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
from dataclasses import dataclass
from typing import Any

import numpy as np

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

    def format_line(self) -> str:
        kb = self.est_bytes_saved / 1024.0
        mem = f" (~{kb:.1f} KiB slab/grad saved)" if self.est_bytes_saved > 0 else ""
        return f"{self.rule}: {self.detail}{mem}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "replaced_ops": list(self.replaced_ops),
            "replacement_op": self.replacement_op,
            "eliminated_tensors": list(self.eliminated_tensors),
            "est_bytes_saved": int(self.est_bytes_saved),
            "detail": self.detail,
        }


def _spec_nbytes(shape: tuple[int, ...], dtype: str) -> int:
    return TensorSpec("_tmp", shape, dtype).nbytes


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
    region: str | None,
    saved_override: bool,
):
    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        hv = ctx[xn].astype(np.float64) + ctx[rn].astype(np.float64)
        ctx[hn][...] = hv.astype(ctx[hn].dtype)
        h_f64 = ctx[hn].astype(np.float64)
        wv = ctx[wn].astype(np.float64)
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
                wv = ctx[wn].astype(np.float64)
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
        attrs={"eps": eps_f},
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


def optimize_traced_ops(
    builder: Any,
    *,
    loss_name: str,
    wrt_set: set[str],
) -> tuple[OptimizationRecord, ...]:
    """Apply exact static fusion & cleanup passes in-place on ``builder.ops`` and region spans.

    Returns an ordered tuple of ``OptimizationRecord`` proof entries for ``sleek.explain()``.
    """
    ops = list(builder.ops)
    if not ops:
        return ()
    op_cls = type(ops[0])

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

    def _same_scope(i: int, j: int) -> bool:
        return (
            ckpt_tag[i] == ckpt_tag[j]
            and saved_tag[i] == saved_tag[j]
            and ops[i].region == ops[j].region
            and ops[i].saved_override == ops[j].saved_override
        )

    def _active_set() -> set[str]:
        act: set[str] = set(wrt_set)
        for op in ops:
            if op is not None and op.bwd_numpy is not None and any(inp in act for inp in op.inputs):
                act.update(op.outputs)
        return act

    def _consumer_indices() -> dict[str, list[int]]:
        uses: dict[str, list[int]] = {}
        for idx, op in enumerate(ops):
            if op is None:
                continue
            for inp in op.inputs:
                uses.setdefault(inp, []).append(idx)
        return uses

    records: list[OptimizationRecord] = []
    eliminated_specs: set[str] = set()

    # Pass 1: Fuse `h = add(x, r); y = rms_norm(h, w)` -> `(y, h) = add_rms_norm(x, r, w)`
    uses = _consumer_indices()
    producer: dict[str, int] = {
        o: idx for idx, op in enumerate(ops) if op is not None for o in op.outputs
    }
    for j, op_j in enumerate(ops):
        if op_j is None or op_j.kind != "rms_norm":
            continue
        hn, wn = op_j.inputs[0], op_j.inputs[1]
        yn = op_j.outputs[0]
        i = producer.get(hn)
        if i is None or i >= j or ops[i] is None:
            continue
        op_i = ops[i]
        if op_i.kind != "add" or not _same_scope(i, j):
            continue
        xn, rn = op_i.inputs[0], op_i.inputs[1]
        sh_x, dt_x = builder.specs[xn]
        sh_r, dt_r = builder.specs[rn]
        sh_h, dt_h = builder.specs[hn]
        _sh_y, dt_y = builder.specs[yn]
        if len(sh_x) != 2 or sh_x != sh_r or sh_h != sh_x:
            continue
        if dt_h != _promote_dtype(dt_x, dt_r) or dt_y != dt_h:
            continue
        # Ensure no consumer reads h strictly between i and j (moving h's write from i to j stays SSA-valid)
        if any(i < c_idx < j for c_idx in uses.get(hn, ())):
            continue
        eps_f = float(op_j.attrs.get("eps", 1e-5))
        fused_name = f"fused_add_rms_norm_{op_j.name}"
        ops[j] = _make_fused_add_rms_norm_node(
            op_cls=op_cls,
            name=fused_name,
            xn=xn,
            rn=rn,
            wn=wn,
            yn=yn,
            hn=hn,
            eps_f=eps_f,
            region=op_j.region,
            saved_override=op_j.saved_override,
        )
        ops[i] = None
        producer[hn] = j
        # Estimate saved memory: eliminates separate backward d_h intermediate (float32) + 1 HBM roundtrip
        gdt_h = "float32" if dt_h in ("bfloat16", "float16", "float32") else dt_h
        saved_b = _spec_nbytes(sh_h, gdt_h)
        records.append(
            OptimizationRecord(
                rule="fuse_add_rms_norm",
                replaced_ops=(op_i.name, op_j.name),
                replacement_op=fused_name,
                eliminated_tensors=(),
                est_bytes_saved=saved_b,
                detail=f"{op_i.name} + {op_j.name} -> {fused_name}({xn}, {rn}, {wn})",
            )
        )

    # Pass 2: Fuse `s = silu(g); y = mul(s, u)` (or `mul(u, s)`) -> `y = swiglu(g, u)`
    uses = _consumer_indices()
    active = _active_set()
    producer = {o: idx for idx, op in enumerate(ops) if op is not None for o in op.outputs}
    for j, op_j in enumerate(ops):
        if op_j is None or op_j.kind != "mul":
            continue
        a_n, b_n = op_j.inputs[0], op_j.inputs[1]
        yn = op_j.outputs[0]
        match: tuple[int, str, str, str] | None = None
        for cand_s, cand_u in ((a_n, b_n), (b_n, a_n)):
            i = producer.get(cand_s)
            if i is None or i >= j or ops[i] is None:
                continue
            op_i = ops[i]
            if op_i.kind != "silu" or not _same_scope(i, j):
                continue
            if cand_s == loss_name or uses.get(cand_s) != [j]:
                continue
            gn = op_i.inputs[0]
            sh_g, dt_g = builder.specs[gn]
            sh_u, dt_u = builder.specs[cand_u]
            _sh_y, dt_y = builder.specs[yn]
            if sh_g != sh_u or dt_y != _promote_dtype(dt_g, dt_u):
                continue
            # Match GPU _lower_swiglu requirement (either both inputs differentiable or neither)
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
        eliminated_specs.add(sn)
        sh_s, dt_s = builder.specs[sn]
        gdt_s = "float32" if dt_s in ("bfloat16", "float16", "float32") else dt_s
        saved_b = _spec_nbytes(sh_s, dt_s) + (_spec_nbytes(sh_s, gdt_s) if sn in active else 0)
        records.append(
            OptimizationRecord(
                rule="fuse_swiglu",
                replaced_ops=(op_i.name, op_j.name),
                replacement_op=fused_name,
                eliminated_tensors=(sn,),
                est_bytes_saved=saved_b,
                detail=f"{op_i.name} * {op_j.name} -> {fused_name}({gn}, {un}) [dropped {sn}]",
            )
        )

    # Pass 3: Fold single-use consecutive `scale` / `neg` chains
    uses = _consumer_indices()
    producer = {o: idx for idx, op in enumerate(ops) if op is not None for o in op.outputs}
    for j, op_j in enumerate(ops):
        if op_j is None or op_j.kind != "scale":
            continue
        tn = op_j.inputs[0]
        yn = op_j.outputs[0]
        i = producer.get(tn)
        if i is None or i >= j or ops[i] is None:
            continue
        op_i = ops[i]
        if op_i.kind != "scale" or not _same_scope(i, j):
            continue
        if tn == loss_name or uses.get(tn) != [j]:
            continue
        xn = op_i.inputs[0]
        if builder.specs[xn][1] != builder.specs[tn][1] or builder.specs[tn][1] != builder.specs[yn][1]:
            continue
        f1 = float(op_i.attrs.get("factor", 1.0))
        f2 = float(op_j.attrs.get("factor", 1.0))
        prod = f1 * f2
        if not math.isfinite(prod):
            continue
        folded_name = f"folded_scale_{op_j.name}"
        ops[j] = _make_folded_scale_node(
            op_cls=op_cls,
            name=folded_name,
            xn=xn,
            yn=yn,
            factor=prod,
            region=op_j.region,
            saved_override=op_j.saved_override,
        )
        ops[i] = None
        eliminated_specs.add(tn)
        sh_t, dt_t = builder.specs[tn]
        saved_b = _spec_nbytes(sh_t, dt_t)
        records.append(
            OptimizationRecord(
                rule="fold_scale_scale",
                replaced_ops=(op_i.name, op_j.name),
                replacement_op=folded_name,
                eliminated_tensors=(tn,),
                est_bytes_saved=saved_b,
                detail=f"{op_i.name}({f1:g}) -> {op_j.name}({f2:g}) => {folded_name}({prod:g})",
            )
        )

    # Pass 3.5: Fuse `logits = linear(h, w); loss = cross_entropy(logits, targets)` -> `linear_cross_entropy(h, w, targets)`
    # Eliminates materializing full [M, V] logits and [M, V] d_logits when V >= 2048 and M >= 64 (BF16, no bias).
    from ._linear_xent import bytes_saved_vs_materialized, choose_chunk_size

    uses = _consumer_indices()
    producer = {o: idx for idx, op in enumerate(ops) if op is not None for o in op.outputs}
    for j, op_j in enumerate(ops):
        if op_j is None or op_j.kind != "cross_entropy":
            continue
        ln, tn = op_j.inputs[0], op_j.inputs[1]
        yn = op_j.outputs[0]
        i = producer.get(ln)
        if i is None or i >= j or ops[i] is None:
            continue
        op_i = ops[i]
        if op_i.kind != "linear" or op_i.attrs.get("has_bias") or not _same_scope(i, j):
            continue
        if len(uses.get(ln, ())) != 1:
            continue
        hn, wn = op_i.inputs[0], op_i.inputs[1]
        sh_h, dt_h = builder.specs[hn]
        sh_w, dt_w = builder.specs[wn]
        if dt_h != "bfloat16" or dt_w != "bfloat16":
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
        eliminated_specs.add(ln)
        saved_b = bytes_saved_vs_materialized(m_dim, v_dim, bc)
        records.append(
            OptimizationRecord(
                rule="fuse_linear_cross_entropy",
                replaced_ops=(op_i.name, op_j.name),
                replacement_op=fused_name,
                eliminated_tensors=(ln,),
                est_bytes_saved=saved_b,
                detail=f"{op_i.name} + {op_j.name} -> {fused_name}({hn}, {wn}, {tn}, chunk_size={bc})",
            )
        )

    # Pass 4: Dead-code elimination for pure ops whose outputs never reach `loss_name`
    live_tensors: set[str] = {loss_name}
    for idx in range(len(ops) - 1, -1, -1):
        op = ops[idx]
        if op is None:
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
        new_idx = len(new_ops)
        new_ops.append(op)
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
        if dead_t not in builder.persistent_inputs and dead_t != loss_name:
            builder.specs.pop(dead_t, None)

    return tuple(records)


__all__ = ["OptimizationRecord", "optimize_traced_ops"]
