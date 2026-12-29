# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Chunkwise Gated DeltaProduct differentiable autograd op for ``sleek.autograd``.

Provides exact ``float64`` NumPy unchunked recurrence reference forward/backward rules
for tracing & ``check_grad``, and traces ``"gated_deltaproduct_chunk_scan"`` ops lowered
to CuTe DSL Layer-2 AOT Blackwell kernels in ``sleek.autograd._lower.ssm``.
"""
from __future__ import annotations

import math

import numpy as np

from ..ssm._gdp_ref import (
    _resolve_gdp_scale_f64,
    _validate_gdp_nh,
    gated_deltaproduct_bwd_reference_f64,
    gated_deltaproduct_reference_f64,
)
from ._tracer import Var, _active_trace

_FLOAT_DTYPES = ("bfloat16", "float16", "float32", "float64")

__all__ = ["gated_deltaproduct_chunk_scan"]


def gated_deltaproduct_chunk_scan(
    q: Var,
    k: Var,
    v: Var,
    g: Var,
    beta: Var,
    *,
    n_h: int = 3,
    initial_state: Var | None = None,
    doc_id: Var | None = None,
    chunk_size: int = 64,
    scale: float | None = None,
    return_final_state: bool = False,
    save_intermediates: bool = False,
) -> Var | tuple[Var, Var]:
    """Differentiable chunkwise Gated DeltaProduct scan inside ``sleek.autograd``.

    Backed by CuTe DSL Layer-2 AOT Blackwell ``sleek.ssm.{gated_deltaproduct_chunk_scan,
    gated_deltaproduct_chunk_scan_bwd}`` on GPU (0 B spills, 0-bit deterministic, static-slab
    workspaces, hardware PDL) and exact unchunked ``float64`` sequential recurrence oracle
    on CPU for tracing and ``check_grad``.

    Arguments:
      - ``q``: ``[B, T, H_k, d_k]`` query sequence.
      - ``k``: ``[B, T, n_h, H_k, d_k]`` multi-step key sequence (``n_h in {1, 2, 3, 4}``).
      - ``v``: ``[B, T, n_h, H_v, d_v]`` multi-step value sequence (``H_v % H_k == 0``).
      - ``g``: ``[B, T, H_v]`` scalar log-decay gates (``e^{g_t}``).
      - ``beta``: ``[B, T, n_h, H_v]`` unclamped Householder learning rates (e.g. ``[0, 2]``).
      - ``initial_state``: optional ``[B, H_v, d_k, d_v]`` entering state.
      - ``doc_id``: optional ``int32[B, T]`` packed document IDs (reset on change; leave state
        untouched & zero output on ``doc_id < 0``).
      - ``chunk_size``: chunk size (``32`` or ``64`` on GPU; any positive int on CPU).
      - ``scale``: query scale (default ``d_k ** -0.5``).
      - ``return_final_state``: when ``True``, returns ``(out, final_state)``.
      - ``save_intermediates``: when ``True``, retains forward ``GDPWorkspace`` in the static
        slab plan so backward runs with ``recompute_fwd=False``.
    """
    fn = "gated_deltaproduct_chunk_scan"
    if q.ndim != 4:
        raise ValueError(f"{fn} expects q:[B, T, H_k, d_k], got {q.shape}")
    b_dim, t_dim, hk_dim, dk_dim = (int(x) for x in q.shape)
    if b_dim <= 0 or t_dim <= 0 or hk_dim <= 0 or dk_dim <= 0:
        raise ValueError(f"{fn} expects positive q dimensions, got {q.shape}")

    if k.ndim != 5:
        raise ValueError(f"{fn} expects k:[B, T, n_h, H_k, d_k], got {k.shape}")
    nh = _validate_gdp_nh(n_h, int(k.shape[2]), fn)
    if tuple(int(x) for x in k.shape) != (b_dim, t_dim, nh, hk_dim, dk_dim):
        raise ValueError(f"{fn} expects k:{(b_dim, t_dim, nh, hk_dim, dk_dim)}, got {k.shape}")

    if v.ndim != 5 or tuple(int(x) for x in v.shape[:3]) != (b_dim, t_dim, nh):
        raise ValueError(f"{fn} expects v:[B, T, n_h, H_v, d_v], got {v.shape}")
    hv_dim, dv_dim = int(v.shape[3]), int(v.shape[4])
    if hv_dim <= 0 or dv_dim <= 0:
        raise ValueError(f"{fn} expects positive H_v and d_v, got {v.shape}")
    if (hv_dim % hk_dim) != 0:
        raise ValueError(f"{fn}: H_v={hv_dim} must be divisible by H_k={hk_dim}")

    if tuple(int(x) for x in g.shape) != (b_dim, t_dim, hv_dim):
        raise ValueError(f"{fn} expects g:{(b_dim, t_dim, hv_dim)}, got {g.shape}")
    if tuple(int(x) for x in beta.shape) != (b_dim, t_dim, nh, hv_dim):
        raise ValueError(f"{fn} expects beta:{(b_dim, t_dim, nh, hv_dim)}, got {beta.shape}")

    for nm, var in (("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)):
        if var.dtype not in _FLOAT_DTYPES:
            raise TypeError(f"{fn} expects floating {nm} dtype in {_FLOAT_DTYPES}, got {var.dtype!r}")

    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, (int, np.integer))
        or int(chunk_size) <= 0
    ):
        raise ValueError(f"{fn}: chunk_size must be a positive int, got {chunk_size!r}")
    c_dim = int(chunk_size)

    scale_f = _resolve_gdp_scale_f64(scale, dk_dim, fn)
    if not math.isfinite(scale_f):
        raise ValueError(f"{fn}: scale must be finite, got {scale!r}")

    inputs_list: list[Var] = [q, k, v, g, beta]
    idx_init: int | None = None
    idx_doc_id: int | None = None
    if initial_state is not None:
        if tuple(int(x) for x in initial_state.shape) != (b_dim, hv_dim, dk_dim, dv_dim):
            raise ValueError(
                f"{fn} expects initial_state:{(b_dim, hv_dim, dk_dim, dv_dim)}, got {initial_state.shape}"
            )
        if initial_state.dtype not in _FLOAT_DTYPES:
            raise TypeError(
                f"{fn} expects floating initial_state dtype in {_FLOAT_DTYPES}, got {initial_state.dtype!r}"
            )
        idx_init = len(inputs_list)
        inputs_list.append(initial_state)
    if doc_id is not None:
        if tuple(int(x) for x in doc_id.shape) != (b_dim, t_dim):
            raise ValueError(f"{fn} expects doc_id:{(b_dim, t_dim)}, got {doc_id.shape}")
        if str(doc_id.dtype) != "int32":
            raise TypeError(f"{fn} expects int32 doc_id, got {doc_id.dtype!r}")
        idx_doc_id = len(inputs_list)
        inputs_list.append(doc_id)

    builder = _active_trace()
    qn, kn, vn, gn, bn = q.name, k.name, v.name, g.name, beta.name
    initn = initial_state.name if initial_state is not None else None
    docn = doc_id.name if doc_id is not None else None
    ret_fin = bool(return_final_state)
    save_inter = bool(save_intermediates)
    out_refs: list[str] = []

    def _fwd(ctx: dict[str, np.ndarray]) -> None:
        y_f64, fin_f64 = gated_deltaproduct_reference_f64(
            ctx[qn],
            ctx[kn],
            ctx[vn],
            ctx[gn],
            ctx[bn],
            n_h=nh,
            initial_state=(ctx[initn] if initn is not None else None),
            doc_id=(ctx[docn] if docn is not None else None),
            scale=scale_f,
        )
        ctx[out_refs[0]][...] = y_f64.astype(ctx[out_refs[0]].dtype)
        if ret_fin:
            ctx[out_refs[1]][...] = fin_f64.astype(ctx[out_refs[1]].dtype)

    def _bwd(ctx: dict[str, np.ndarray], douts: tuple[str, ...], dins: tuple[str | None, ...]) -> None:
        do_key = f"d_{out_refs[0]}" if f"d_{out_refs[0]}" in douts else None
        dfin_key = (f"d_{out_refs[1]}" if f"d_{out_refs[1]}" in douts else None) if ret_fin else None
        if do_key is None and dfin_key is None:
            for dn in dins:
                if dn is not None:
                    ctx[dn][...] = 0
            return
        dq, dk, dv, dg, dbeta, dinit = gated_deltaproduct_bwd_reference_f64(
            ctx[qn],
            ctx[kn],
            ctx[vn],
            ctx[gn],
            ctx[bn],
            (ctx[do_key] if do_key is not None else None),
            n_h=nh,
            initial_state=(ctx[initn] if initn is not None else None),
            dfinal_state=(ctx[dfin_key] if dfin_key is not None else None),
            doc_id=(ctx[docn] if docn is not None else None),
            scale=scale_f,
        )
        grad_slots: tuple[tuple[int | None, np.ndarray | None], ...] = (
            (0, dq),
            (1, dk),
            (2, dv),
            (3, dg),
            (4, dbeta),
            (idx_init, dinit),
        )
        for slot, gv in grad_slots:
            if slot is not None and slot < len(dins) and dins[slot] is not None:
                assert gv is not None
                ctx[dins[slot]][...] = gv.astype(ctx[dins[slot]].dtype)
        if idx_doc_id is not None and idx_doc_id < len(dins) and dins[idx_doc_id] is not None:
            ctx[dins[idx_doc_id]][...] = 0

    in_tuple = tuple(inputs_list)
    saved_tuple = tuple(var.name for var in in_tuple)
    final_dt = "float64" if q.dtype == "float64" else "float32"
    out_specs: tuple[tuple[str, tuple[int, ...], str], ...] = (
        (
            ("gdp_y", (b_dim, t_dim, hv_dim, dv_dim), q.dtype),
            ("gdp_final", (b_dim, hv_dim, dk_dim, dv_dim), final_dt),
        )
        if ret_fin
        else (("gdp_y", (b_dim, t_dim, hv_dim, dv_dim), q.dtype),)
    )
    attrs: dict[str, object] = {
        "n_h": nh,
        "chunk_size": c_dim,
        "scale": scale_f,
        "idx_init": idx_init,
        "idx_doc_id": idx_doc_id,
        "return_final_state": ret_fin,
        "save_intermediates": save_inter,
    }
    if idx_doc_id is not None:
        attrs["_non_diff_inputs"] = (idx_doc_id,)

    emitted = builder.emit(
        "gated_deltaproduct_chunk_scan",
        inputs=in_tuple,
        out_specs=out_specs,
        saved=saved_tuple,
        attrs=attrs,
        fwd_numpy=_fwd,
        bwd_numpy=_bwd,
    )
    out_refs.extend(var.name for var in emitted)
    if ret_fin:
        return emitted[0], emitted[1]
    return emitted[0]
