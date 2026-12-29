# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Custom GPU/CPU verification checks for bank & pointer-arena DSL families.

Covers ``muon_arena``, ``windowed_pointer``, ``anvil_bank``, and ``dion_bank``.
"""
from __future__ import annotations

import math


def _diff_pass(diff: dict) -> bool:
    """a comparison passes ONLY when at least one output was compared and all diffs are 0."""
    return bool(diff) and all(v == 0 for v in diff.values())


_MUON_OPS = frozenset({
    "elem_ema_partial", "elem_tentative_partial", "elem_tentative_norm",
    "tiled_tentative_norm", "elem_publish_recompute", "tiled_publish_recompute",
    "elem_publish", "norm_first", "norm_last", "pack", "neuron_norm_first",
    "neuron_norm_last", "diagonal_add",
})
_WPTR_BASE_OPS = frozenset({"forward", "query", "key"})
_ANVIL_OPS = frozenset({"gather_rails", "mirror", "trace", "normalize", "axpy", "lanes", "ratio", "apply"})
_DION_OPS = frozenset({"accumulate", "select", "gather", "energy", "ratio", "candidate", "latch", "commit", "fallback_copy"})


def _bfly_sum_f32(vals32):
    import numpy as np
    a = np.asarray(vals32, dtype=np.float32).copy()
    for shift in range(5):
        a = (a + a[np.arange(32) ^ (1 << shift)]).astype(np.float32)
    return np.float32(a[0])


def _chunk256_sum(arr):
    import numpy as np
    n = len(arr)
    npart = (n + 255) // 256
    out = np.zeros(npart, dtype=np.float32)
    for c in range(npart):
        lanes = np.zeros(32, dtype=np.float32)
        for t in range(8):
            idx = c * 256 + t * 32 + np.arange(32)
            mask = idx < n
            v = np.where(mask, arr[np.minimum(idx, n - 1)], np.float32(0.0)).astype(np.float32)
            lanes = (lanes + v).astype(np.float32)
        out[c] = _bfly_sum_f32(lanes)
    return out


def muon_arena_supports_parallel(plan) -> bool:
    """Return True when a ``muon_arena`` program supports split GPU/CPU-pool verification."""
    return plan.get("family") == "muon_arena" and plan.get("muon.op") in _MUON_OPS


def muon_arena_shapes_of(plan) -> list[tuple[int, int, int]]:
    """Return the shape list for a ``muon_arena`` program."""
    op = plan["muon.op"]
    if op not in _MUON_OPS:
        raise ValueError(f"unknown muon_arena op {op!r}")
    if op == "diagonal_add":
        return [(2, 32, 32), (4, 65, 65)]
    return [(2, 256, 64), (3, 256, 128)] if op.startswith("tiled_") else [(2, 32, 64), (3, 48, 70)]


def _make_muon_arena_inputs(op: str, B: int, small: int, large: int, si: int) -> dict:
    """Build deterministic CPU inputs for one ``muon_arena`` shape (pure NumPy, zero CUDA)."""
    import numpy as np
    from .._oracle.formats import round_bf16
    rng = np.random.default_rng(16400 + si * 37)
    n = small * large
    npart = (n + 255) // 256
    pad = 13
    desc_np = np.zeros((B, 4), dtype=np.int64)
    off = 0
    for b in range(B):
        tr = b % 2
        rows_p, cols_p = (large, small) if tr else (small, large)
        stride = cols_p + (b % 3) * 4
        desc_np[b] = [off, stride, b % 2, tr]
        off += rows_p * stride + pad
    total = max(off, 16)
    w_np = rng.standard_normal(total).astype(np.float32)
    g_np = round_bf16(rng.standard_normal(total).astype(np.float32))
    m_np = rng.standard_normal(total).astype(np.float32)
    p_np = round_bf16(rng.standard_normal(total).astype(np.float32))
    x_np = round_bf16(rng.standard_normal((B, n)).astype(np.float32))
    temp_np = rng.standard_normal((B, n)).astype(np.float32)
    norms_np = np.abs(rng.standard_normal((B, 3)).astype(np.float32)) + np.float32(0.5)
    radii_np = np.array([1.25, 0.75, 1.5], dtype=np.float32)
    scalars_np = np.array([0.002, 1.0, 1.0], dtype=np.float32)
    neuron_np = np.abs(rng.standard_normal((B, large)).astype(np.float32)) + np.float32(0.25)
    part_in = np.abs(rng.standard_normal((B, npart)).astype(np.float32)) if op == "norm_last" else None
    beta, mult = np.float32(0.9), np.float32(10.0)
    omb = np.float32(1.0 - float(beta))
    spec_v = np.float32(math.sqrt(large))
    return {
        "n": n, "npart": npart, "desc_np": desc_np,
        "w_np": w_np, "g_np": g_np, "m_np": m_np, "p_np": p_np, "x_np": x_np,
        "temp_np": temp_np, "norms_np": norms_np, "radii_np": radii_np,
        "scalars_np": scalars_np, "neuron_np": neuron_np, "part_in": part_in,
        "beta": beta, "mult": mult, "omb": omb, "spec_v": spec_v,
    }


def _run_muon_arena_shape_gpu(op: str, f, stream, B: int, small: int, large: int, si: int, inp: dict) -> dict:
    """Execute one ``muon_arena`` shape on GPU and return compact NumPy outputs."""
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda

    n, npart = inp["n"], inp["npart"]
    desc_np = inp["desc_np"]
    w_np, g_np, m_np, p_np, x_np = inp["w_np"], inp["g_np"], inp["m_np"], inp["p_np"], inp["x_np"]
    temp_np, norms_np, radii_np = inp["temp_np"], inp["norms_np"], inp["radii_np"]
    scalars_np, neuron_np = inp["scalars_np"], inp["neuron_np"]
    beta, mult, omb, spec_v = inp["beta"], inp["mult"], inp["omb"], inp["spec_v"]

    def to_bf16(arr):
        return _cuda.from_np(arr, "bfloat16")

    def to_t(arr):
        return _cuda.from_np(arr)

    def wrap(t):
        return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

    if op == "elem_ema_partial":
        g_t, m_t = to_bf16(g_np), to_t(m_np.copy())
        part_t = _cuda.zeros((B, npart), "float32")
        desc_t = to_t(desc_np)
        nesterov = si % 2
        f(wrap(g_t), wrap(m_t), wrap(part_t), wrap(desc_t), small, large, float(beta), float(omb), nesterov, stream)
        _cuda.synchronize()
        return {"m": _cuda.to_np(m_t), "partial": _cuda.to_np(part_t)}
    if op in ("elem_tentative_partial", "elem_tentative_norm", "tiled_tentative_norm",
              "elem_publish_recompute", "tiled_publish_recompute"):
        w_t, p_t, x_t = to_t(w_np.copy()), to_bf16(p_np.copy()), to_bf16(x_np)
        temp_t = _cuda.zeros((B, n), "float32")
        part_t = _cuda.zeros((B, npart), "float32")
        norms_t, radii_t, sc_t, desc_t = to_t(norms_np), to_t(radii_np), to_t(scalars_np), to_t(desc_np)
        if op == "elem_tentative_partial":
            f(wrap(w_t), wrap(x_t), wrap(temp_t), wrap(part_t), wrap(norms_t), wrap(radii_t), wrap(sc_t), wrap(desc_t),
              small, large, float(mult), float(spec_v), stream)
        elif op in ("elem_tentative_norm", "tiled_tentative_norm"):
            f(wrap(w_t), wrap(x_t), wrap(part_t), wrap(norms_t), wrap(radii_t), wrap(sc_t), wrap(desc_t),
              small, large, float(mult), float(spec_v), stream)
        else:
            f(wrap(w_t), wrap(p_t), wrap(x_t), wrap(norms_t), wrap(radii_t), wrap(sc_t), wrap(desc_t),
              small, large, float(mult), float(spec_v), stream)
        _cuda.synchronize()
        got = {}
        if op == "elem_tentative_partial":
            got["temp"] = _cuda.to_np(temp_t)
        if op in ("elem_tentative_partial", "elem_tentative_norm", "tiled_tentative_norm"):
            got["partial"] = _cuda.to_np(part_t)
        else:
            got["w"] = _cuda.to_np(w_t)
            got["p"] = _cuda.to_np(p_t)
        return got
    if op == "elem_publish":
        w_t, p_t = to_t(w_np.copy()), to_bf16(p_np.copy())
        f(wrap(w_t), wrap(p_t), wrap(to_t(temp_np)), wrap(to_t(norms_np)), wrap(to_t(radii_np)), wrap(to_t(desc_np)),
          small, large, stream)
        _cuda.synchronize()
        return {"w": _cuda.to_np(w_t), "p": _cuda.to_np(p_t)}
    if op == "norm_first":
        part_t = _cuda.zeros((B, npart), "float32")
        f(wrap(to_bf16(x_np)), wrap(part_t), stream)
        _cuda.synchronize()
        return {"partial": _cuda.to_np(part_t)}
    if op == "norm_last":
        part_in = inp["part_in"]
        norms_t = to_t(norms_np.copy())
        idx = si % 3
        f(wrap(to_t(part_in)), wrap(norms_t), idx, stream)
        _cuda.synchronize()
        return {"norms": _cuda.to_np(norms_t)}
    if op == "pack":
        x_t = _cuda.zeros((B, n), "bfloat16")
        nesterov, use_n = si % 2, (si + 1) % 2
        f(wrap(to_t(m_np)), wrap(to_bf16(g_np)), wrap(x_t), wrap(to_t(norms_np)), wrap(to_t(desc_np)),
          wrap(to_t(neuron_np)), small, large, float(beta), float(omb), nesterov, use_n, stream)
        _cuda.synchronize()
        return {"x": _cuda.to_np(x_t)}
    if op == "neuron_norm_first":
        n_t = _cuda.zeros((B, large), "float32")
        nesterov = si % 2
        f(wrap(to_t(m_np)), wrap(to_bf16(g_np)), wrap(n_t), wrap(to_t(desc_np)),
          small, large, float(beta), float(omb), nesterov, stream)
        _cuda.synchronize()
        return {"neuron": _cuda.to_np(n_t)}
    if op == "neuron_norm_last":
        norms_t = to_t(norms_np.copy())
        f(wrap(to_t(neuron_np)), wrap(norms_t), stream)
        _cuda.synchronize()
        return {"norms": _cuda.to_np(norms_t)}
    if op == "diagonal_add":
        x_t = to_bf16(x_np.copy())
        alpha = np.float32(0.125)
        f(wrap(x_t), small, float(alpha), stream)
        _cuda.synchronize()
        return {"x_u16": _cuda.to_np(x_t, raw_bf16_u16=True)}
    raise ValueError(f"unknown muon_arena op {op!r}")


def eval_muon_arena_shape_cpu(prog, plan, shape, shape_idx: int, got: dict, *, inputs: dict | None = None):
    """Pure-CPU oracle comparison for one shape of ``muon_arena`` (zero CUDA; safe in spawned workers)."""
    import numpy as np
    from .._core.emit.families.norm_arena import NEURON_EPS
    from .._oracle.formats import round_bf16

    op = plan["muon.op"]
    B, small, large = int(shape[0]), int(shape[1]), int(shape[2])
    si = int(shape_idx)
    inp = inputs if inputs is not None else _make_muon_arena_inputs(op, B, small, large, si)
    n, npart = inp["n"], inp["npart"]
    desc_np = inp["desc_np"]
    w_np, g_np, m_np, p_np, x_np = inp["w_np"], inp["g_np"], inp["m_np"], inp["p_np"], inp["x_np"]
    temp_np, norms_np, radii_np = inp["temp_np"], inp["norms_np"], inp["radii_np"]
    scalars_np, neuron_np = inp["scalars_np"], inp["neuron_np"]
    beta, mult, omb, spec_v = inp["beta"], inp["mult"], inp["omb"], inp["spec_v"]

    diff = {}
    if op == "elem_ema_partial":
        nesterov = si % 2
        m_ref = m_np.copy()
        p_ref = np.zeros((B, npart), dtype=np.float32)
        for b in range(B):
            o0, st, _, tr = map(int, desc_np[b])
            sq = np.zeros(n, dtype=np.float32)
            for k in range(n):
                i, j = (k // small, k % small) if tr else (k // large, k % large)
                addr = o0 + i * st + j
                gv = g_np[addr]
                val = np.float32(beta * m_ref[addr] + omb * gv)
                m_ref[addr] = val
                if nesterov:
                    val = np.float32(beta * val + omb * gv)
                sq[k] = np.float32(val * val)
            p_ref[b] = _chunk256_sum(sq)
        diff["m"] = int((np.abs(got["m"] - m_ref) > 1e-5 * np.maximum(1.0, np.abs(m_ref))).sum())
        diff["partial"] = int((np.abs(got["partial"] - p_ref) > 1e-4 * np.maximum(1.0, np.abs(p_ref))).sum())
    elif op in ("elem_tentative_partial", "elem_tentative_norm", "tiled_tentative_norm",
                "elem_publish_recompute", "tiled_publish_recompute"):
        w_ref, p_ref = w_np.copy(), p_np.copy()
        temp_ref = np.zeros((B, n), dtype=np.float32)
        part_ref = np.zeros((B, npart), dtype=np.float32)
        for b in range(B):
            o0, st, ri, tr = map(int, desc_np[b])
            denom = np.float32(max(float(np.float32(norms_np[b, 1] * spec_v)), 1e-12))
            denom2 = np.float32(max(float(norms_np[b, 2]), 1e-12))
            scale = np.float32(mult * scalars_np[0])
            rad = radii_np[ri]
            sq = np.zeros(n, dtype=np.float32)
            for k in range(n):
                if tr:
                    i, j = k // small, k % small
                    z = j * large + i
                else:
                    i, j = k // large, k % large
                    z = k
                addr = o0 + i * st + j
                direction = np.float32(x_np[b, z] * spec_v)
                val = np.float32(w_np[addr] - np.float32(np.float32(np.float32(scale * rad) * direction) / denom))
                if op == "elem_tentative_partial":
                    temp_ref[b, k] = val
                if op in ("elem_publish_recompute", "tiled_publish_recompute"):
                    pv = np.float32(np.float32(rad * val) / denom2)
                    w_ref[addr] = pv
                    p_ref[addr] = round_bf16(np.array([pv], dtype=np.float32))[0]
                else:
                    sq[k] = np.float32(val * val)
            if op in ("elem_tentative_partial", "elem_tentative_norm", "tiled_tentative_norm"):
                part_ref[b] = _chunk256_sum(sq)
        if op == "elem_tentative_partial":
            diff["temp"] = int((np.abs(got["temp"] - temp_ref) > 1e-5 * np.maximum(1.0, np.abs(temp_ref))).sum())
        if op in ("elem_tentative_partial", "elem_tentative_norm", "tiled_tentative_norm"):
            diff["partial"] = int((np.abs(got["partial"] - part_ref) > 1e-4 * np.maximum(1.0, np.abs(part_ref))).sum())
        else:
            diff["w"] = int((np.abs(got["w"] - w_ref) > 1e-5 * np.maximum(1.0, np.abs(w_ref))).sum())
            diff["p"] = int((np.abs(got["p"] - p_ref) > 2e-2 * np.maximum(1.0, np.abs(p_ref))).sum())
    elif op == "elem_publish":
        w_ref, p_ref = w_np.copy(), p_np.copy()
        for b in range(B):
            o0, st, ri, tr = map(int, desc_np[b])
            denom2 = np.float32(max(float(norms_np[b, 2]), 1e-12))
            for k in range(n):
                i, j = (k // small, k % small) if tr else (k // large, k % large)
                addr = o0 + i * st + j
                pv = np.float32(np.float32(radii_np[ri] * temp_np[b, k]) / denom2)
                w_ref[addr] = pv
                p_ref[addr] = round_bf16(np.array([pv], dtype=np.float32))[0]
        diff["w"] = int((np.abs(got["w"] - w_ref) > 1e-5 * np.maximum(1.0, np.abs(w_ref))).sum())
        diff["p"] = int((np.abs(got["p"] - p_ref) > 2e-2 * np.maximum(1.0, np.abs(p_ref))).sum())
    elif op == "norm_first":
        p_ref = np.stack([_chunk256_sum((x_np[b] * x_np[b]).astype(np.float32)) for b in range(B)])
        diff["partial"] = int((got["partial"].view(np.uint32) != p_ref.view(np.uint32)).sum())
    elif op == "norm_last":
        part_in = inp["part_in"]
        idx = si % 3
        n_ref = norms_np.copy()
        for b in range(B):
            lanes = np.zeros(32, dtype=np.float32)
            for c in range((npart + 31) // 32):
                ii = c * 32 + np.arange(32)
                lanes = (lanes + np.where(ii < npart, part_in[b, np.minimum(ii, npart - 1)], np.float32(0.0))).astype(np.float32)
            n_ref[b, idx] = np.sqrt(_bfly_sum_f32(lanes))
        diff["norms"] = int((np.abs(got["norms"] - n_ref) > 1e-5 * np.maximum(1.0, np.abs(n_ref))).sum())
    elif op == "pack":
        nesterov, use_n = si % 2, (si + 1) % 2
        x_ref = np.zeros((B, n), dtype=np.float32)
        for b in range(B):
            o0, st, _, tr = map(int, desc_np[b])
            den = np.float32(max(float(norms_np[b, 0]), 1e-7))
            for r in range(small):
                for c in range(large):
                    addr = o0 + (c * st + r if tr else r * st + c)
                    val = m_np[addr]
                    if nesterov:
                        val = np.float32(beta * val + omb * g_np[addr])
                    if use_n:
                        val = np.float32(val / np.float32((neuron_np[b, c] + np.float32(NEURON_EPS)) * den))
                    else:
                        val = np.float32(val / den)
                    x_ref[b, r * large + c] = round_bf16(np.array([val], dtype=np.float32))[0]
        diff["x"] = int((np.abs(got["x"] - x_ref) > 2e-2 * np.maximum(1.0, np.abs(x_ref))).sum())
    elif op == "neuron_norm_first":
        nesterov = si % 2
        n_ref = np.zeros((B, large), dtype=np.float32)
        for b in range(B):
            o0, st, _, tr = map(int, desc_np[b])
            for c in range(large):
                acc = 0.0
                for r in range(small):
                    addr = o0 + (c * st + r if tr else r * st + c)
                    val = float(m_np[addr])
                    if nesterov:
                        val = float(beta) * val + float(omb) * float(g_np[addr])
                    acc += val * val
                n_ref[b, c] = math.sqrt(acc)
        diff["neuron"] = int((np.abs(got["neuron"] - n_ref) > 1e-4 * np.maximum(1.0, np.abs(n_ref))).sum())
    elif op == "neuron_norm_last":
        n_ref = norms_np.copy()
        for b in range(B):
            z = neuron_np[b] / (neuron_np[b] + np.float32(NEURON_EPS))
            n_ref[b, 0] = np.sqrt(np.sum(z * z, dtype=np.float64))
        diff["norms"] = int((np.abs(got["norms"] - n_ref) > 1e-4 * np.maximum(1.0, np.abs(n_ref))).sum())
    elif op == "diagonal_add":
        alpha = np.float32(0.125)
        x_ref = x_np.copy()
        for b in range(B):
            for i in range(small):
                idx = i * (small + 1)
                x_ref[b, idx] = round_bf16(np.array([np.float32(x_ref[b, idx] + alpha)], dtype=np.float32))[0]
        ref_u16 = (x_ref.view(np.uint32) >> 16).astype(np.uint16)
        diff["x"] = int((got["x_u16"] != ref_u16).sum())
    else:
        raise ValueError(f"unknown muon_arena op {op!r}")
    ok = _diff_pass(diff)
    return {"mnk": (B, small, large), "diff": {"exact: differ": diff}, "pass": ok}, None


def run_muon_arena_gpu(name, prog, plan, out, stream, submit_fn):
    """Run all shapes of a ``muon_arena`` program on GPU in order and submit compact outputs."""
    import json
    import os
    import cutlass.cute as cute

    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = getattr(cute.runtime.load_module(os.path.join(out, entry["obj"])), entry["prefix"])
    op = plan["muon.op"]
    for si, (B, small, large) in enumerate(muon_arena_shapes_of(plan)):
        inp = _make_muon_arena_inputs(op, B, small, large, si)
        got = _run_muon_arena_shape_gpu(op, f, stream, B, small, large, si, inp)
        del inp
        submit_fn((B, small, large), si, 16400 + si * 37, got, None)


def _custom_check_muon_arena(name, prog, plan, entry, f, stream):
    op = plan["muon.op"]
    res = []
    for si, (B, small, large) in enumerate(muon_arena_shapes_of(plan)):
        inp = _make_muon_arena_inputs(op, B, small, large, si)
        got = _run_muon_arena_shape_gpu(op, f, stream, B, small, large, si, inp)
        row_rec, _ = eval_muon_arena_shape_cpu(prog, plan, (B, small, large), si, got, inputs=inp)
        res.append(row_rec)
    return res


def _custom_check_windowed_pointer(name, prog, plan, entry, f, stream):
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._core.emit.families.windowed_pointer import SCALE
    from .._oracle.formats import round_bf16
    op = plan["pointer.op"]
    is_tiled = op.startswith("tiled_")
    base_op = op[len("tiled_"):] if is_tiled else op
    if base_op not in _WPTR_BASE_OPS and op != "merge":
        raise ValueError(f"unknown windowed_pointer op {op!r}")
    res = []
    for si, (M, seq_len, window) in enumerate([(32, 16, 8), (64, 32, 32)]):
        rng = np.random.default_rng(16500 + si * 29)
        eos = 3
        qk_np = round_bf16((rng.standard_normal((M, 256)) * 0.25).astype(np.float32))
        sink_np = (rng.standard_normal(128) * 0.25).astype(np.float32)
        ids_np = rng.integers(0, 8, size=M, dtype=np.int64)
        tgt_np = rng.integers(0, 8, size=M, dtype=np.int64)
        seg_np = np.zeros(M, dtype=np.int32)
        cur = 0
        for r in range(M):
            if r % seq_len == 0 or ids_np[r] == eos:
                cur += 1
            seg_np[r] = cur
        q_f = qk_np[:, :128].astype(np.float64)
        k_f = qk_np[:, 128:].astype(np.float64)
        s_f = sink_np.astype(np.float64)
        stats_ref = np.zeros((M, 4), dtype=np.float64)
        for row in range(M):
            s_sc = float(np.dot(q_f[row], s_f) * SCALE)
            scores = [s_sc]
            mscores = []
            elig = 0
            start = max(row - row % seq_len, row - window)
            if not (is_tiled and ids_np[row] == eos):
                for key in range(start, row):
                    if seg_np[key] == seg_np[row] and ids_np[key] != eos:
                        elig += 1
                        e = float(np.dot(q_f[row], k_f[key]) * SCALE)
                        scores.append(e)
                        if ids_np[key] == tgt_np[row]:
                            mscores.append(e)
            mx = max(scores)
            lse = mx + math.log(sum(math.exp(v - mx) for v in scores))
            if mscores:
                mm = max(mscores)
                mlse = mm + math.log(sum(math.exp(v - mm) for v in mscores))
            else:
                mlse = float("-inf")
            stats_ref[row] = [lse, mlse, s_sc, float(elig)]

        def wrap(t, al=None):
            return from_dlpack(t, assumed_align=al or t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

        qk_t = _cuda.from_np(qk_np, "bfloat16")
        sink_t = _cuda.from_np(sink_np, "float32")
        ids_t = _cuda.from_np(ids_np, "int64")
        tgt_t = _cuda.from_np(tgt_np, "int64")
        seg_t = _cuda.from_np(seg_np, "int32")
        diff = {}
        if base_op == "forward":
            st_t = _cuda.zeros((M, 4), "float32")
            f(wrap(qk_t, 16), wrap(sink_t, 16), wrap(ids_t), wrap(tgt_t), wrap(seg_t), wrap(st_t), seq_len, window, eos, stream)
            _cuda.synchronize()
            got = _cuda.to_np(st_t).astype(np.float64)
            bad = ~((np.isneginf(got) & np.isneginf(stats_ref)) | (np.abs(got - stats_ref) <= 1e-4 * np.maximum(1.0, np.abs(stats_ref))))
            diff["stats"] = int(bad.sum())
        elif base_op in ("query", "key"):
            post_np = rng.uniform(0.05, 0.5, size=(M, 2)).astype(np.float32)
            post_np[np.isneginf(stats_ref[:, 1]), 0] = 0.0
            st_in = stats_ref.astype(np.float32)
            inv_m = np.float32(1.0 / M)
            dnorm_t = _cuda.zeros((M, 256), "float32")
            part_t = _cuda.zeros((M, 128), "float32")
            st_t = _cuda.from_np(st_in, "float32")
            post_t = _cuda.from_np(post_np, "float32")
            if base_op == "query":
                f(wrap(qk_t, 16), wrap(sink_t, 16), wrap(ids_t), wrap(tgt_t), wrap(seg_t), wrap(st_t), wrap(post_t),
                  wrap(dnorm_t, 16), wrap(part_t, 16), float(inv_m), seq_len, window, eos, stream)
                _cuda.synchronize()
                dq_ref = np.zeros((M, 128), dtype=np.float64)
                part_ref = np.zeros((M, 128), dtype=np.float64)
                for row in range(M):
                    lse, mlse, ssc = stats_ref[row, 0], stats_ref[row, 1], stats_ref[row, 2]
                    u, v = float(post_np[row, 0]), float(post_np[row, 1])
                    if is_tiled and stats_ref[row, 3] <= 0.0:
                        ds = 0.0
                    else:
                        ds = (math.exp(ssc - lse) * (u + v) - v) * float(inv_m)
                    dq_ref[row] = s_f * (ds * SCALE)
                    part_ref[row] = q_f[row] * (ds * SCALE)
                    start = max(row - row % seq_len, row - window)
                    if not (is_tiled and ids_np[row] == eos):
                        for key in range(start, row):
                            if seg_np[key] == seg_np[row] and ids_np[key] != eos:
                                e = float(np.dot(q_f[row], k_f[key]) * SCALE)
                                de = math.exp(e - lse) * (u + v)
                                if ids_np[key] == tgt_np[row]:
                                    de -= u * math.exp(e - mlse)
                                dq_ref[row] += k_f[key] * (de * float(inv_m) * SCALE)
                got_dq = _cuda.to_np(dnorm_t)[:, :128].astype(np.float64)
                got_p = _cuda.to_np(part_t).astype(np.float64)
                diff["dq"] = int((np.abs(got_dq - dq_ref) > 1e-4 * np.maximum(1.0, np.abs(dq_ref))).sum())
                diff["part"] = int((np.abs(got_p - part_ref) > 1e-4 * np.maximum(1.0, np.abs(part_ref))).sum())
            else:
                f(wrap(qk_t, 16), wrap(ids_t), wrap(tgt_t), wrap(seg_t), wrap(st_t), wrap(post_t),
                  wrap(dnorm_t, 16), float(inv_m), seq_len, window, eos, stream)
                _cuda.synchronize()
                dk_ref = np.zeros((M, 128), dtype=np.float64)
                for key in range(M):
                    if ids_np[key] == eos:
                        continue
                    end = min((key // seq_len + 1) * seq_len, key + window + 1)
                    for row in range(key + 1, end):
                        if seg_np[key] == seg_np[row] and not (is_tiled and ids_np[row] == eos):
                            e = float(np.dot(q_f[row], k_f[key]) * SCALE)
                            u, v = float(post_np[row, 0]), float(post_np[row, 1])
                            de = math.exp(e - stats_ref[row, 0]) * (u + v)
                            if ids_np[key] == tgt_np[row]:
                                de -= u * math.exp(e - stats_ref[row, 1])
                            dk_ref[key] += q_f[row] * (de * float(inv_m) * SCALE)
                got_dk = _cuda.to_np(dnorm_t)[:, 128:].astype(np.float64)
                diff["dk"] = int((np.abs(got_dk - dk_ref) > 1e-4 * np.maximum(1.0, np.abs(dk_ref))).sum())
        elif op == "merge":
            part_np = rng.standard_normal((M, 128)).astype(np.float32)
            part_t = _cuda.from_np(part_np, "float32")
            ds_t = _cuda.zeros((128,), "float32")
            f(wrap(part_t, 16), wrap(ds_t), stream)
            _cuda.synchronize()
            ref = np.zeros(128, dtype=np.float32)
            for r in range(M):
                ref = (ref + part_np[r]).astype(np.float32)
            diff["dsink"] = int((_cuda.to_np(ds_t).view(np.uint32) != ref.view(np.uint32)).sum())
        else:
            raise ValueError(f"unknown windowed_pointer op {op!r}")
        ok = _diff_pass(diff)
        res.append({"mnk": (M, seq_len, window), "diff": {"exact: differ": diff}, "pass": ok})
    return res


def _custom_check_anvil_bank(name, prog, plan, entry, f, stream):
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._oracle.formats import round_bf16
    op = plan["anvil.op"]
    if op not in _ANVIL_OPS:
        raise ValueError(f"unknown anvil_bank op {op!r}")
    shapes = [(2, 16, 24), (3, 24, 16)]
    if op in ("mirror", "trace"):
        shapes = [(2, 16, 16), (3, 37, 37)]
    res = []
    for si, (B, m, n) in enumerate(shapes):
        rng = np.random.default_rng(16600 + si * 31)
        mn = m * n
        L = max(m, n)
        desc_np = np.zeros((B, 5), dtype=np.int64)
        p_off = s_off = 0
        for b in range(B):
            tr = b % 2
            rp, cp = (n, m) if tr else (m, n)
            st = cp + 2
            desc_np[b] = [p_off, st, tr, s_off, b * L]
            p_off += rp * st + 5
            s_off += mn
        cfg_np = np.array([0.9, 0.85, 0.5, 0.01, 0.05] + [0.001 * (b + 1) for b in range(B)], dtype=np.float32)

        def wrap(t):
            return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

        def to_bf(arr):
            return _cuda.from_np(arr, "bfloat16")

        def to_t(arr):
            return _cuda.from_np(arr)

        diff = {}
        if op == "gather_rails":
            g_np = round_bf16(rng.standard_normal(p_off).astype(np.float32))
            f_np = rng.standard_normal(s_off).astype(np.float32)
            s_np = rng.standard_normal(s_off).astype(np.float32)
            f_t, s_t = to_t(f_np.copy()), to_t(s_np.copy())
            x_t = _cuda.zeros((B, mn), "bfloat16")
            f(wrap(to_bf(g_np)), wrap(f_t), wrap(s_t), wrap(x_t), wrap(to_t(desc_np)), wrap(to_t(cfg_np)), m, n, stream)
            _cuda.synchronize()
            f_ref, s_ref = f_np.copy(), s_np.copy()
            x_ref = np.zeros((B, mn), dtype=np.float32)
            for b in range(B):
                po, st, tr, so, _ = map(int, desc_np[b])
                for r in range(m):
                    for c in range(n):
                        phys = po + (c * st + r if tr else r * st + c)
                        si_ = so + r * n + c
                        gv = float(g_np[phys])
                        fv = float(f_ref[si_]) + (gv - float(f_ref[si_])) * (1.0 - float(cfg_np[1]))
                        sv = float(s_ref[si_]) + (gv - float(s_ref[si_])) * 0.02
                        f_ref[si_], s_ref[si_] = fv, sv
                        bl = float(cfg_np[2]) * fv + (1.0 - float(cfg_np[2])) * sv
                        x_ref[b, r * n + c] = round_bf16(np.array([gv + (bl - gv) * float(cfg_np[0])], dtype=np.float32))[0]
            diff["f"] = int((np.abs(_cuda.to_np(f_t) - f_ref) > 1e-5 * np.maximum(1.0, np.abs(f_ref))).sum())
            diff["s"] = int((np.abs(_cuda.to_np(s_t) - s_ref) > 1e-5 * np.maximum(1.0, np.abs(s_ref))).sum())
            diff["x"] = int((np.abs(_cuda.to_np(x_t) - x_ref) > 2e-2 * np.maximum(1.0, np.abs(x_ref))).sum())
        elif op == "mirror":
            a_np = round_bf16(rng.standard_normal((B, m * m)).astype(np.float32))
            a_t = to_bf(a_np.copy())
            f(wrap(a_t), m, stream)
            _cuda.synchronize()
            a_ref = a_np.reshape(B, m, m).copy()
            for b in range(B):
                for r in range(m):
                    for c in range(r):
                        a_ref[b, r, c] = a_ref[b, c, r]
            diff["a"] = int((_cuda.to_np(a_t, raw_bf16_u16=True) != (a_ref.reshape(B, -1).view(np.uint32) >> 16).astype(np.uint16)).sum())
        elif op == "trace":
            a_np = round_bf16(np.abs(rng.standard_normal((B, m * m)).astype(np.float32)))
            d_t = _cuda.zeros((B,), "float32")
            f(wrap(to_bf(a_np)), wrap(d_t), m, stream)
            _cuda.synchronize()
            d_ref = np.array([1.05 * math.sqrt(float(np.trace(a_np[b].reshape(m, m)))) + 1e-6 for b in range(B)], dtype=np.float32)
            diff["d"] = int((np.abs(_cuda.to_np(d_t) - d_ref) > 1e-4 * np.maximum(1.0, np.abs(d_ref))).sum())
        elif op == "normalize":
            t_np = round_bf16(rng.standard_normal((B, mn)).astype(np.float32))
            den_np = np.abs(rng.standard_normal(B).astype(np.float32)) + np.float32(0.5)
            sq = si % 2
            t_t = to_bf(t_np.copy())
            f(wrap(t_t), wrap(to_t(den_np)), sq, stream)
            _cuda.synchronize()
            dv = (den_np * den_np) if sq else den_np
            ref = round_bf16((t_np / dv[:, None]).astype(np.float32))
            diff["t"] = int((np.abs(_cuda.to_np(t_t) - ref) > 2e-2 * np.maximum(1.0, np.abs(ref))).sum())
        elif op == "axpy":
            x_np = round_bf16(rng.standard_normal((B, mn)).astype(np.float32))
            y_np = round_bf16(rng.standard_normal((B, mn)).astype(np.float32))
            alpha = -0.375
            y_t = to_bf(y_np.copy())
            f(wrap(to_bf(x_np)), wrap(y_t), alpha, stream)
            _cuda.synchronize()
            ref = round_bf16((y_np + np.float32(alpha) * x_np).astype(np.float32))
            diff["y"] = int((np.abs(_cuda.to_np(y_t) - ref) > 2e-2 * np.maximum(1.0, np.abs(ref))).sum())
        elif op == "lanes":
            x_np = round_bf16(rng.standard_normal((B, mn)).astype(np.float32))
            e_np = np.abs(rng.standard_normal((B, L)).astype(np.float32)) + np.float32(0.1)
            e_t = to_t(e_np.copy())
            p_t = _cuda.zeros((B, L), "float32")
            h_t = _cuda.zeros((B, L), "float32")
            f(wrap(to_bf(x_np)), wrap(e_t), wrap(p_t), wrap(h_t), wrap(to_t(cfg_np)), m, n, stream)
            _cuda.synchronize()
            x3 = x_np.reshape(B, m, n).astype(np.float64)
            p_ref = (x3 * x3).mean(axis=2 if m >= n else 1)
            e_ref = e_np.astype(np.float64) + (p_ref - e_np.astype(np.float64)) * float(cfg_np[4])
            h_ref = 1.0 / np.sqrt(np.maximum(e_ref, 1e-10))
            diff["e"] = int((np.abs(_cuda.to_np(e_t) - e_ref) > 1e-4 * np.maximum(1.0, np.abs(e_ref))).sum())
            diff["p"] = int((np.abs(_cuda.to_np(p_t) - p_ref) > 1e-4 * np.maximum(1.0, np.abs(p_ref))).sum())
            diff["h"] = int((np.abs(_cuda.to_np(h_t) - h_ref) > 1e-4 * np.maximum(1.0, np.abs(h_ref))).sum())
        elif op == "ratio":
            p_np = np.abs(rng.standard_normal((B, L)).astype(np.float32)) + np.float32(0.1)
            h_np = np.abs(rng.standard_normal((B, L)).astype(np.float32)) + np.float32(0.1)
            ll = min(m, n)
            r_t = _cuda.zeros((B,), "float32")
            f(wrap(to_t(p_np)), wrap(to_t(h_np)), wrap(r_t), ll, stream)
            _cuda.synchronize()
            pre = (p_np.astype(np.float64) * ll).sum(axis=1)
            post = (p_np.astype(np.float64) * ll * h_np.astype(np.float64) ** 2).sum(axis=1)
            r_ref = np.sqrt(pre) / np.maximum(np.sqrt(post), 1e-10)
            diff["r"] = int((np.abs(_cuda.to_np(r_t) - r_ref) > 1e-4 * np.maximum(1.0, np.abs(r_ref))).sum())
        elif op == "apply":
            wm_np = rng.standard_normal(p_off).astype(np.float32)
            s_np = rng.standard_normal(s_off).astype(np.float32)
            x_np = round_bf16(rng.standard_normal((B, mn)).astype(np.float32))
            h_np = np.abs(rng.standard_normal((B, L)).astype(np.float32)) + np.float32(0.1)
            r_np = np.abs(rng.standard_normal(B).astype(np.float32)) + np.float32(0.1)
            wb_t = _cuda.zeros((p_off,), "uint16")
            wm_t = to_t(wm_np.copy())
            hw, pw = si % 2, si % 2
            f(wrap(wb_t), wrap(wm_t), wrap(to_t(s_np)), wrap(to_bf(x_np)), wrap(to_t(h_np)), wrap(to_t(r_np)),
              wrap(to_t(desc_np)), wrap(to_t(cfg_np)), m, n, hw, pw, stream)
            _cuda.synchronize()
            wm_ref = wm_np.copy()
            wb_ref = np.zeros(p_off, dtype=np.uint16)
            for b in range(B):
                po, st, tr, so, _ = map(int, desc_np[b])
                lr = np.float32(cfg_np[5 + b])
                for r in range(m):
                    for c in range(n):
                        phys = po + (c * st + r if tr else r * st + c)
                        si_ = so + r * n + c
                        al = r if m >= n else c
                        sc = round_bf16(np.array([np.float32(h_np[b, al] * r_np[b])], dtype=np.float32))[0]
                        upd = round_bf16(np.array([np.float32(x_np[b, r * n + c] * sc)], dtype=np.float32))[0]
                        old = wm_np[phys]
                        gate = np.float32(1.0 if s_np[si_] * old >= 0.0 else 0.0)
                        nv = np.float32(old - old * gate * cfg_np[3] * lr - upd * lr)
                        wm_ref[phys] = nv
                        wb_ref[phys] = (nv.view(np.uint32) >> 16) if hw else (round_bf16(np.array([nv], dtype=np.float32)).view(np.uint32)[0] >> 16)
            diff["wmaster"] = int((np.abs(_cuda.to_np(wm_t) - wm_ref) > 1e-5 * np.maximum(1.0, np.abs(wm_ref))).sum())
            diff["wbits"] = int((_cuda.to_np(wb_t) != wb_ref).sum())
        else:
            raise ValueError(f"unknown anvil_bank op {op!r}")
        ok = _diff_pass(diff)
        res.append({"mnk": (B, m, n), "diff": {"exact: differ": diff}, "pass": ok})
    return res


def _custom_check_dion_bank(name, prog, plan, entry, f, stream):
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._oracle.formats import round_bf16
    op = plan["dion.op"]
    if op not in _DION_OPS:
        raise ValueError(f"unknown dion_bank op {op!r}")
    res = []
    for si, (B, rows, cols, k) in enumerate([(2, 256, 64, 64), (2, 512, 128, 128)]):
        rng = np.random.default_rng(16700 + si * 41)
        parts = cols // 64
        cr = cols * rows
        kc = k * cols
        desc_np = np.zeros((B, 4), dtype=np.int64)
        po = ro = eo = 0
        for b in range(B):
            st = rows + 4
            desc_np[b] = [po, st, ro, eo]
            po += cols * st + 8
            ro += cr
            eo += rows

        def wrap(t):
            return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

        def to_bf(arr):
            return _cuda.from_np(arr, "bfloat16")

        def to_t(arr):
            return _cuda.from_np(arr)

        diff = {}
        if op == "accumulate":
            g_np = round_bf16(rng.standard_normal(po).astype(np.float32))
            m_np = rng.standard_normal(ro).astype(np.float32)
            a_t = _cuda.zeros((B, cr), "float32")
            part_t = _cuda.zeros((B, rows * parts), "float32")
            f(wrap(to_bf(g_np)), wrap(to_t(m_np)), wrap(a_t), wrap(part_t), wrap(to_t(desc_np)), rows, cols, stream)
            _cuda.synchronize()
            a_ref = np.zeros((B, cols, rows), dtype=np.float32)
            p_ref = np.zeros((B, rows, parts), dtype=np.float32)
            for b in range(B):
                p0, st, r0, _ = map(int, desc_np[b])
                for c in range(cols):
                    for r in range(rows):
                        v = np.float32(m_np[r0 + c * rows + r] + g_np[p0 + c * st + r])
                        a_ref[b, c, r] = v
                for r in range(rows):
                    for pt in range(parts):
                        p_ref[b, r, pt] = np.sum(np.abs(a_ref[b, pt * 64 : (pt + 1) * 64, r]), dtype=np.float64)
            diff["a"] = int((_cuda.to_np(a_t).view(np.uint32) != a_ref.reshape(B, cr).view(np.uint32)).sum())
            diff["partial"] = int((np.abs(_cuda.to_np(part_t) - p_ref.reshape(B, -1)) > 1e-4 * np.maximum(1.0, np.abs(p_ref.reshape(B, -1)))).sum())
        elif op == "select":
            part_np = np.abs(rng.standard_normal((B, rows * parts)).astype(np.float32))
            sc_t = _cuda.zeros((B, rows), "float32")
            ix_t = _cuda.zeros((B, k), "int32")
            rk_t = _cuda.zeros((B, rows), "int32")
            levels = int(math.log2(rows))
            f(wrap(to_t(part_np)), wrap(sc_t), wrap(ix_t), wrap(rk_t), rows, parts, k, levels, stream)
            _cuda.synchronize()
            sc_ref = part_np.reshape(B, rows, parts).sum(axis=2, dtype=np.float32)
            ix_ref = np.zeros((B, k), dtype=np.int32)
            rk_ref = np.full((B, rows), -1, dtype=np.int32)
            for b in range(B):
                order = sorted(range(rows), key=lambda r: (-float(sc_ref[b, r]), r))
                for pos, r in enumerate(order[:k]):
                    ix_ref[b, pos] = r
                    rk_ref[b, r] = pos
            diff["scores"] = int((np.abs(_cuda.to_np(sc_t) - sc_ref) > 1e-5 * np.maximum(1.0, np.abs(sc_ref))).sum())
            diff["indices"] = int((_cuda.to_np(ix_t) != ix_ref).sum())
            diff["rank"] = int((_cuda.to_np(rk_t) != rk_ref).sum())
        elif op == "gather":
            a_np = rng.standard_normal((B, cr)).astype(np.float32)
            ix_np = np.stack([rng.permutation(rows)[:k].astype(np.int32) for _ in range(B)])
            x_t = _cuda.zeros((B, kc), "bfloat16")
            f(wrap(to_t(a_np)), wrap(to_t(ix_np)), wrap(x_t), rows, cols, k, stream)
            _cuda.synchronize()
            a3 = a_np.reshape(B, cols, rows)
            x_ref = np.stack([round_bf16(a3[b][:, ix_np[b]].T.reshape(-1)) for b in range(B)])
            diff["x"] = int((_cuda.to_np(x_t, raw_bf16_u16=True) != (x_ref.view(np.uint32) >> 16).astype(np.uint16)).sum())
        elif op == "energy":
            o_np = round_bf16(rng.standard_normal((B, kc)).astype(np.float32))
            v_np = np.abs(rng.standard_normal(eo).astype(np.float32)) + np.float32(0.1)
            ix_np = np.stack([rng.permutation(rows)[:k].astype(np.int32) for _ in range(B)])
            vn_t = _cuda.zeros((B, k), "float32")
            u0_t = _cuda.zeros((B, kc), "float32")
            st_t = _cuda.zeros((B, k * 2), "float32")
            f(wrap(to_bf(o_np)), wrap(to_t(v_np)), wrap(to_t(ix_np)), wrap(to_t(desc_np)),
              wrap(vn_t), wrap(u0_t), wrap(st_t), cols, k, stream)
            _cuda.synchronize()
            vn_ref = np.zeros((B, k), dtype=np.float64)
            u0_ref = np.zeros((B, k, cols), dtype=np.float64)
            st_ref = np.zeros((B, k, 2), dtype=np.float64)
            o3 = o_np.reshape(B, k, cols).astype(np.float64)
            for b in range(B):
                e0 = int(desc_np[b, 3])
                for r in range(k):
                    sq = float(np.sum(o3[b, r] ** 2))
                    ev = 0.95 * float(v_np[e0 + int(ix_np[b, r])]) + 0.05 * (sq / cols)
                    inv = 1.0 / (math.sqrt(ev) + 1e-8)
                    u0_ref[b, r] = o3[b, r] * inv
                    vn_ref[b, r] = ev
                    st_ref[b, r] = [sq, float(np.sum(u0_ref[b, r] ** 2))]
            diff["vn"] = int((np.abs(_cuda.to_np(vn_t) - vn_ref) > 1e-4 * np.maximum(1.0, np.abs(vn_ref))).sum())
            diff["u0"] = int((np.abs(_cuda.to_np(u0_t) - u0_ref.reshape(B, kc)) > 1e-4 * np.maximum(1.0, np.abs(u0_ref.reshape(B, kc)))).sum())
            diff["stats"] = int((np.abs(_cuda.to_np(st_t) - st_ref.reshape(B, k * 2)) > 1e-4 * np.maximum(1.0, np.abs(st_ref.reshape(B, k * 2)))).sum())
        elif op == "ratio":
            st_np = np.abs(rng.standard_normal((B, k * 2)).astype(np.float32)) + np.float32(0.1)
            r_t = _cuda.zeros((B,), "float32")
            f(wrap(to_t(st_np)), wrap(r_t), k, stream)
            _cuda.synchronize()
            st3 = st_np.reshape(B, k, 2).astype(np.float64)
            r_ref = np.sqrt(st3[:, :, 0].sum(axis=1)) / np.maximum(np.sqrt(st3[:, :, 1].sum(axis=1)), 1e-8)
            diff["ratio"] = int((np.abs(_cuda.to_np(r_t) - r_ref) > 1e-4 * np.maximum(1.0, np.abs(r_ref))).sum())
        elif op == "candidate":
            w_np = rng.standard_normal(po).astype(np.float32)
            p_np = round_bf16(w_np.copy())
            a_np = rng.standard_normal((B, cr)).astype(np.float32)
            rk_np = np.full((B, rows), -1, dtype=np.int32)
            for b in range(B):
                rk_np[b, :k] = np.arange(k, dtype=np.int32)
            u0_np = rng.standard_normal((B, kc)).astype(np.float32)
            r_np = np.abs(rng.standard_normal(B).astype(np.float32)) + np.float32(0.5)
            s_np = np.array([0.001, 1.0, 1.0], dtype=np.float32)
            blocks = (cr + 255) // 256
            a_t = to_t(a_np.copy())
            wn_t = _cuda.zeros((B, cr), "float32")
            pn_t = _cuda.zeros((B, cr), "bfloat16")
            dl_t = _cuda.zeros((B, blocks * 4), "float32")
            mult, fac, dsc = 10.0, math.sqrt(rows / cols), (0.5 if si % 2 else 1.0)
            f(wrap(to_t(w_np)), wrap(to_bf(p_np)), wrap(a_t), wrap(to_t(rk_np)), wrap(to_t(u0_np)), wrap(to_t(r_np)),
              wrap(wn_t), wrap(pn_t), wrap(to_t(desc_np)), wrap(to_t(s_np)), wrap(dl_t),
              rows, cols, mult, fac, dsc, stream)
            _cuda.synchronize()
            wn_ref = np.zeros((B, cr), dtype=np.float64)
            a_ref = a_np.copy()
            for b in range(B):
                p0, st, _, _ = map(int, desc_np[b])
                eta = float(s_np[0]) * mult
                for i in range(cr):
                    col, row = i // rows, i % rows
                    pos = int(rk_np[b, row])
                    upd = 0.0
                    if pos >= 0:
                        upd = (float(u0_np[b, pos * cols + col]) * float(r_np[b])) * (eta * fac) * dsc
                        a_ref[b, i] = np.float32(0.9) * a_ref[b, i]
                    wn_ref[b, i] = (1.0 - eta * 0.01) * float(w_np[p0 + col * st + row]) - upd
            diff["wn"] = int((np.abs(_cuda.to_np(wn_t) - wn_ref) > 1e-4 * np.maximum(1.0, np.abs(wn_ref))).sum())
            diff["a"] = int((np.abs(_cuda.to_np(a_t) - a_ref) > 1e-5 * np.maximum(1.0, np.abs(a_ref))).sum())
        elif op == "latch":
            rg = 4
            chk_np = np.zeros((rg, 4), dtype=np.int32)
            if si == 1:
                chk_np[2, 1] = 1
            fl_t = to_t(np.array([0.0], dtype=np.float32))
            f(wrap(to_t(chk_np)), wrap(fl_t), rg, stream)
            _cuda.synchronize()
            got_f = float(_cuda.to_np(fl_t)[0])
            diff["fault"] = 0 if ((si == 0 and got_f == 0.0) or (si == 1 and math.isnan(got_f))) else 1
        elif op == "commit":
            rg = 2
            w_t = _cuda.zeros((po,), "float32")
            p_t = _cuda.zeros((po,), "bfloat16")
            m_t = _cuda.zeros((ro,), "float32")
            v_t = _cuda.zeros((eo,), "float32")
            wn_np = rng.standard_normal((B, cr)).astype(np.float32)
            pn_np = round_bf16(wn_np.copy())
            a_np = rng.standard_normal((B, cr)).astype(np.float32)
            vn_np = np.abs(rng.standard_normal((B, k)).astype(np.float32))
            rk_np = np.full((B, rows), -1, dtype=np.int32)
            for b in range(B):
                rk_np[b, :k] = np.arange(k, dtype=np.int32)
            chk_np = np.zeros((rg, 4), dtype=np.int32)
            fl_np = np.array([0.0 if si == 0 else float("nan")], dtype=np.float32)
            age_t = _cuda.full_scalar(1, "int32", (B, rows))
            cnt_t = _cuda.zeros((B, rows), "int32")
            f(wrap(w_t), wrap(p_t), wrap(m_t), wrap(v_t), wrap(to_t(wn_np)), wrap(to_bf(pn_np)),
              wrap(to_t(a_np)), wrap(to_t(vn_np)), wrap(to_t(rk_np)), wrap(to_t(desc_np)),
              wrap(to_t(chk_np)), wrap(to_t(fl_np)), wrap(age_t), wrap(cnt_t), rows, cols, rg, stream)
            _cuda.synchronize()
            age_got = _cuda.to_np(age_t)
            cnt_got = _cuda.to_np(cnt_t)
            if si == 0:
                diff["age"] = int((age_got[:, :k] != 0).sum()) + int((age_got[:, k:] != 2).sum())
                diff["count"] = int((cnt_got[:, :k] != 1).sum())
            else:
                diff["age"] = int((age_got != 1).sum())
                diff["count"] = int((cnt_got != 0).sum())
        elif op == "fallback_copy":
            spans_np = np.array([[4, 20], [50, 90]], dtype=np.int32)
            tot_n = 16 + 40
            w_np = rng.standard_normal(128).astype(np.float32)
            p_np = round_bf16(rng.standard_normal(128).astype(np.float32))
            m_np = rng.standard_normal(128).astype(np.float32)
            v_np = rng.standard_normal(128).astype(np.float32)
            fw_np = rng.standard_normal(tot_n).astype(np.float32)
            fp_np = round_bf16(rng.standard_normal(tot_n).astype(np.float32))
            fm_np = rng.standard_normal(tot_n).astype(np.float32)
            fv_np = rng.standard_normal(tot_n).astype(np.float32)
            chk_np = np.zeros((2, 4), dtype=np.int32)
            fl_np = np.array([0.0], dtype=np.float32)
            w_t, p_t, m_t, v_t = to_t(w_np.copy()), to_bf(p_np.copy()), to_t(m_np.copy()), to_t(v_np.copy())
            fw_t, fp_t, fm_t, fv_t = to_t(fw_np.copy()), to_bf(fp_np.copy()), to_t(fm_np.copy()), to_t(fv_np.copy())
            commit_flag = si % 2
            f(wrap(w_t), wrap(p_t), wrap(m_t), wrap(v_t), wrap(fw_t), wrap(fp_t), wrap(fm_t), wrap(fv_t),
              wrap(to_t(spans_np)), wrap(to_t(chk_np)), wrap(to_t(fl_np)), tot_n, 2, commit_flag, 2, stream)
            _cuda.synchronize()
            if commit_flag == 0:
                ref_fw = np.concatenate([w_np[4:20], w_np[50:90]])
                diff["fw"] = int((_cuda.to_np(fw_t).view(np.uint32) != ref_fw.view(np.uint32)).sum())
            else:
                w_ref = w_np.copy()
                w_ref[4:20], w_ref[50:90] = fw_np[:16], fw_np[16:]
                diff["w"] = int((_cuda.to_np(w_t).view(np.uint32) != w_ref.view(np.uint32)).sum())
        else:
            raise ValueError(f"unknown dion_bank op {op!r}")
        ok = _diff_pass(diff)
        res.append({"mnk": (B, rows, cols), "diff": {"exact: differ": diff}, "pass": ok})
    return res
