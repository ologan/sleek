# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Custom GPU verification checks for parametric user-catalog-side DSL families.

Kept under ``_verify/`` (outside ``_core/``) so ``_core/`` stays pure Python with
zero ``numpy`` / ``torch`` / ``cutlass`` imports.
"""
from __future__ import annotations

from .check_attention import (
    _APPROX_MOD_CACHE,
    _APPROX_PTX,
    _ATTN_NON_LOWP_OPS,
    _LocalDeviceApproxOps,
    _attention_non_lowp_cases,
    _make_attention_lowp_inputs,
    _make_attention_non_lowp_inputs,
    _run_attn_decode_case,
    _run_attn_lowp_case,
    _run_attn_prefill_gqa_case,
    _run_attn_prefill_tc_case,
    attention_supports_parallel,
    compare_prefill_attention,
    eval_attention_shape_cpu,
    prefill_attention_test_inputs,
    run_attention_gpu,
)
from .check_banks import (
    _ANVIL_OPS,
    _DION_OPS,
    _MUON_OPS,
    _WPTR_BASE_OPS,
    _bfly_sum_f32,
    _chunk256_sum,
    _custom_check_anvil_bank,
    _custom_check_dion_bank,
    _custom_check_muon_arena,
    _custom_check_windowed_pointer,
    _diff_pass,
    _make_muon_arena_inputs,
    _run_muon_arena_shape_gpu,
    eval_muon_arena_shape_cpu,
    muon_arena_shapes_of,
    muon_arena_supports_parallel,
    run_muon_arena_gpu,
)

_MODEL_OPS = frozenset({
    "embed_gather", "rms_norm", "rope_kv_write", "swiglu", "residual_add",
    "bf16_gemv", "rms_gemv", "rms_swiglu_gemv", "gemv_residual", "argmax_step",
})
# Wide-magnitude sweep shapes plus non-multiple-of-256 (2-D) / non-multiple-of-32 K (GEMV) tail shapes
MODEL_OPS_2D_SHAPES: tuple[tuple[int, int], ...] = ((1001, 768), (4096, 3072), (8, 576), (17, 192))
MODEL_OPS_GEMV_SHAPES: tuple[tuple[int, int], ...] = ((768, 768), (3072, 768), (37, 192), (19, 53))

_MODEL_OPS_PARALLEL_2D = frozenset({"embed_gather", "rms_norm", "swiglu", "residual_add"})
_MODEL_OPS_PARALLEL_GEMV = frozenset({"bf16_gemv", "rms_gemv", "rms_swiglu_gemv", "gemv_residual"})


def _custom_check_attention(name, prog, plan, entry, f, stream):
    from .._core.graph.program import opaque_lowp_spec
    op = plan["attn.op"]
    spec = opaque_lowp_spec(prog)
    if spec is None and op not in _ATTN_NON_LOWP_OPS:
        raise ValueError(f"unknown attention op {op!r}")
    if spec is not None:
        return _run_attn_lowp_case(prog, spec, f, stream)
    cases = _attention_non_lowp_cases(plan)
    res = []
    for si, (T, H_q, H_kv, D, q_off, win) in enumerate(cases):
        if op == "prefill_gqa":
            diff = _run_attn_prefill_gqa_case(prog, entry, f, stream, si, T, H_q, H_kv, D, q_off, win)
        elif op == "prefill_tc":
            res.append(_run_attn_prefill_tc_case(prog, plan, entry, f, stream, si, T, H_q, H_kv, D, q_off, win))
            continue
        elif op in ("decode_gqa_split", "decode_gqa_merge"):
            diff = _run_attn_decode_case(op, prog, f, stream, si, T, H_q, H_kv, D, q_off, win)
        else:
            raise ValueError(f"unknown attention op {op!r}")
        res.append({"mnk": (T, H_q, D), "diff": {"exact: differ": diff}, "pass": _diff_pass(diff)})
    return res


def model_ops_supports_parallel(plan) -> bool:
    """Return True when a ``model_ops`` program supports split GPU/CPU-pool verification."""
    return (
        plan.get("family") == "model_ops"
        and plan.get("model.op") in (_MODEL_OPS_PARALLEL_2D | _MODEL_OPS_PARALLEL_GEMV)
    )


def model_ops_shapes_of(plan):
    """Return the shape sequence for a parallel-capable ``model_ops`` program."""
    op = plan["model.op"]
    if op in _MODEL_OPS_PARALLEL_2D:
        return list(MODEL_OPS_2D_SHAPES)
    if op in _MODEL_OPS_PARALLEL_GEMV:
        return list(MODEL_OPS_GEMV_SHAPES)
    return []


def prep_model_ops_shape_cpu(prog, plan, shape, shape_idx: int):
    """Pure-CPU input generation for one shape of a parallel-capable ``model_ops`` program (zero CUDA)."""
    from . import free as _vfree
    op = plan["model.op"]
    if op in _MODEL_OPS_PARALLEL_2D:
        T, C = int(shape[0]), int(shape[1])
        return _vfree._build_host_inputs(prog, T, C, seed=201 + shape_idx)
    if op in _MODEL_OPS_PARALLEL_GEMV:
        N, K = int(shape[0]), int(shape[1])
        return _make_model_ops_gemv_host(prog, op, N, K, shape_idx)
    raise ValueError(f"model_ops op {op!r} does not support parallel prep")


def _make_model_ops_gemv_host(prog, op: str, N: int, K: int, si: int):
    """Build pure-CPU host inputs for a decode GEMV ``model_ops`` template (zero CUDA)."""
    import numpy as np
    from .._device.manifest import program_abi as _program_abi
    from .._oracle.formats import round_bf16
    _sm = dict(_program_abi(prog).slot_map)
    def _sn(k: str) -> str:
        return _sm.get(k, k)
    subn = np.float32(2.0 ** -133)
    rng = np.random.default_rng(17400 + si * 19)
    x_np = round_bf16((rng.standard_normal((1, K)) * 0.5).astype(np.float32))
    x_np[0, :3] = np.array([0.0, -0.0, subn], dtype=np.float32)
    eps = 1e-5
    if op == "bf16_gemv":
        w_np = round_bf16((rng.standard_normal((N, K)) * 0.25).astype(np.float32))
        w_np[:3, :3] = np.array([0.0, -0.0, subn], dtype=np.float32)
        return {_sn("x"): x_np, _sn("w"): w_np}
    if op == "rms_gemv":
        rw_np = round_bf16((rng.standard_normal(K) * 0.3 + 1.0).astype(np.float32))
        w_np = round_bf16((rng.standard_normal((N, K)) * 0.25).astype(np.float32))
        w_np[:3, :3] = np.array([0.0, -0.0, subn], dtype=np.float32)
        return {_sn("x"): x_np, _sn("rms_w"): rw_np, _sn("w"): w_np, _sn("eps"): eps}
    if op == "rms_swiglu_gemv":
        rw_np = round_bf16((rng.standard_normal(K) * 0.3 + 1.0).astype(np.float32))
        w_gu = round_bf16((rng.standard_normal((2 * N, K)) * 0.25).astype(np.float32))
        w_gu[:3, :3] = np.array([0.0, -0.0, subn], dtype=np.float32)
        return {_sn("x"): x_np, _sn("rms_w"): rw_np, _sn("w_gu"): w_gu, _sn("eps"): eps}
    # gemv_residual
    w_np = round_bf16((rng.standard_normal((N, K)) * 0.25).astype(np.float32))
    r_np = round_bf16((rng.standard_normal((1, N)) * 0.5).astype(np.float32))
    r_np[0, :3] = np.array([0.0, -0.0, subn], dtype=np.float32)
    return {_sn("x"): x_np, _sn("w"): w_np, _sn("residual"): r_np}


def eval_model_ops_shape_cpu(prog, plan, shape, shape_idx: int, got_u16, *, host_in=None):
    """Pure-CPU oracle check for one shape of a data-flow ``model_ops`` program (zero CUDA)."""
    import numpy as np
    from . import free as _vfree
    from .harness import bound_bad_and_unbounded, store_half_step
    from .._device.manifest import program_abi as _program_abi
    from .._oracle import interp as _interp
    from .._oracle.graph_interp import eval_graph

    op = plan["model.op"]
    _sm = dict(_program_abi(prog).slot_map)
    def _sn(k: str) -> str:
        return _sm.get(k, k)
    fmax_bf16 = float(np.float32(3.38953139e38))
    model_ord = _interp.plan_order(plan)

    if op in _MODEL_OPS_PARALLEL_2D:
        T, C = int(shape[0]), int(shape[1])
        out_nm = _sn("out")
        if host_in is None:
            host_in = _vfree.make_host_inputs(prog, (T, C), seed=201 + shape_idx)
        if op in ("embed_gather", "residual_add"):
            ref_u16 = eval_graph(prog.graph, host_in, mode="exact")[out_nm]
            diff = {out_nm: int((got_u16 != ref_u16).sum())}
            return {"mnk": (T, C, 1), "diff": {"exact: differ": diff}, "pass": _diff_pass(diff)}, None
        got_f = _interp.bf16_value(got_u16).astype(np.float64)
        ref = eval_graph(prog.graph, host_in, mode="bound", model=model_ord)[out_nm]
        val, alw = np.asarray(ref["value"], np.float64), np.asarray(ref["allow"], np.float64)
        hu = store_half_step(8, got_f, val)
        bad_m, unb_m, mnf_m = bound_bad_and_unbounded(got_f, val, alw, hu, fmax_bf16, return_matched_nonfinite=True)
        n_bad, n_unb, n_mnf, n_tot = int(bad_m.sum()), int(unb_m.sum()), int(mnf_m.sum()), int(got_f.size)
        d = {"bound: over": {out_nm: n_bad}}
        ok = (n_bad == 0)
        if n_tot > 0 and (n_unb / n_tot) > 0.01:
            d["unbounded: over_1pct"] = {out_nm: n_unb}
            ok = False
        b_stats = {
            "compared": n_tot - n_unb, "unbounded": n_unb, "matched_nonfinite": n_mnf, "total": n_tot,
            "unbounded_by_output": {out_nm: n_unb},
            "matched_nonfinite_by_output": {out_nm: n_mnf},
            "total_by_output": {out_nm: n_tot},
        }
        return {"mnk": (T, C, 1), "diff": d, "pass": ok, "bound_stats": b_stats}, None

    if op in _MODEL_OPS_PARALLEL_GEMV:
        N, K = int(shape[0]), int(shape[1])
        out_nm = _sn("y")
        if host_in is None:
            host_in = _make_model_ops_gemv_host(prog, op, N, K, shape_idx)
        got_f = _interp.bf16_value(got_u16).astype(np.float64)
        ref = eval_graph(prog.graph, host_in, mode="bound", model=model_ord)[out_nm]
        val, alw = np.asarray(ref["value"], np.float64), np.asarray(ref["allow"], np.float64)
        hu = store_half_step(8, got_f, val)
        bad_m, unb_m, mnf_m = bound_bad_and_unbounded(got_f, val, alw, hu, fmax_bf16, return_matched_nonfinite=True)
        n_bad, n_unb, n_mnf, n_tot = int(bad_m.sum()), int(unb_m.sum()), int(mnf_m.sum()), int(got_f.size)
        d = {"bound: over": {out_nm: n_bad}}
        ok = (n_bad == 0)
        if n_tot > 0 and (n_unb / n_tot) > 0.01:
            d["unbounded: over_1pct"] = {out_nm: n_unb}
            ok = False
        b_stats = {
            "compared": n_tot - n_unb, "unbounded": n_unb, "matched_nonfinite": n_mnf, "total": n_tot,
            "unbounded_by_output": {out_nm: n_unb},
            "matched_nonfinite_by_output": {out_nm: n_mnf},
            "total_by_output": {out_nm: n_tot},
        }
        return {"mnk": (1, N, K), "diff": d, "pass": ok, "bound_stats": b_stats}, None

    raise ValueError(f"model_ops op {op!r} does not support parallel CPU eval")


def run_model_ops_gpu(name, prog, plan, out, stream, submit_fn, *, get_prepped=None):
    """Run all shapes of a data-flow ``model_ops`` program on GPU and submit compact uint16 outputs."""
    import json
    import os
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda, free as _vfree
    from .._device.manifest import program_abi as _program_abi

    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = getattr(cute.runtime.load_module(os.path.join(out, entry["obj"])), entry["prefix"])
    op = plan["model.op"]
    _sm = dict(_program_abi(prog).slot_map)
    def _sn(k: str) -> str:
        return _sm.get(k, k)

    def to_bf(a):
        return _cuda.from_np(a, "bfloat16")

    def wrap(t):
        return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

    if op in _MODEL_OPS_PARALLEL_2D:
        for si, (T, C) in enumerate(MODEL_OPS_2D_SHAPES):
            prepped = get_prepped(si) if get_prepped is not None else None
            if prepped is not None:
                host_in, dev_specs, batch, rows0 = prepped
                dev_in = _vfree._upload_free_inputs(prog, dev_specs, batch, rows0)
            else:
                host_in, dev_in = _vfree.make_inputs(prog, T, C, seed=201 + si)
            out_t = _cuda.zeros((T, C), "bfloat16")
            if op == "embed_gather":
                f(wrap(dev_in[_sn("tokens")]), wrap(dev_in[_sn("table")]), wrap(out_t), T, C, stream)
            elif op == "residual_add":
                f(wrap(dev_in[_sn("a")]), wrap(dev_in[_sn("b")]), wrap(out_t), T, C, stream)
            elif op == "rms_norm":
                f(wrap(dev_in[_sn("x")]), wrap(dev_in[_sn("weight")]), wrap(out_t), T, C, float(host_in[_sn("eps")]), stream)
            else:
                f(wrap(dev_in[_sn("gate")]), wrap(dev_in[_sn("up")]), wrap(out_t), T, C, stream)
            _cuda.synchronize()
            got_u16 = _cuda.to_np(out_t, raw_bf16_u16=True)
            del out_t, dev_in, host_in, prepped
            submit_fn((T, C), si, 201 + si, got_u16, None)
        return

    if op in _MODEL_OPS_PARALLEL_GEMV:
        for si, (N, K) in enumerate(MODEL_OPS_GEMV_SHAPES):
            host_in = get_prepped(si) if get_prepped is not None else _make_model_ops_gemv_host(prog, op, N, K, si)
            y_t = _cuda.zeros((1, N), "bfloat16")
            if op == "bf16_gemv":
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("w")])), wrap(y_t), N, K, stream)
            elif op == "rms_gemv":
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("rms_w")])), wrap(to_bf(host_in[_sn("w")])),
                  wrap(y_t), N, K, float(host_in[_sn("eps")]), stream)
            elif op == "rms_swiglu_gemv":
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("rms_w")])), wrap(to_bf(host_in[_sn("w_gu")])),
                  wrap(y_t), N, K, float(host_in[_sn("eps")]), stream)
            else:
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("w")])), wrap(to_bf(host_in[_sn("residual")])),
                  wrap(y_t), N, K, stream)
            _cuda.synchronize()
            got_u16 = _cuda.to_np(y_t, raw_bf16_u16=True)
            del y_t, host_in
            submit_fn((N, K), si, 17400 + si * 19, got_u16, None)
        return

    raise ValueError(f"model_ops op {op!r} does not support parallel GPU run")


def _custom_check_model_ops(name, prog, plan, entry, f, stream):
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda, free as _vfree
    from .._oracle.formats import round_bf16
    from .._oracle.graph_interp import eval_graph
    op = plan["model.op"]
    if op not in _MODEL_OPS:
        raise ValueError(f"unknown model_ops op {op!r}")
    from .._device.manifest import program_abi as _program_abi
    _sm = dict(_program_abi(prog).slot_map)
    def _sn(k: str) -> str:
        return _sm.get(k, k)

    def to_bf(a):
        return _cuda.from_np(a, "bfloat16")

    def to_t(a):
        return _cuda.from_np(a)

    def wrap(t):
        return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

    res = []
    # 1) The 4 2-D data-flow model templates: wide-magnitude sweep plus non-multiple-of-256 tail widths
    if op in _MODEL_OPS_PARALLEL_2D:
        for si, (T, C) in enumerate(MODEL_OPS_2D_SHAPES):
            host_in, dev_in = _vfree.make_inputs(prog, T, C, seed=201 + si)
            out_t = _cuda.zeros((T, C), "bfloat16")
            if op == "embed_gather":
                f(wrap(dev_in[_sn("tokens")]), wrap(dev_in[_sn("table")]), wrap(out_t), T, C, stream)
            elif op == "residual_add":
                f(wrap(dev_in[_sn("a")]), wrap(dev_in[_sn("b")]), wrap(out_t), T, C, stream)
            elif op == "rms_norm":
                f(wrap(dev_in[_sn("x")]), wrap(dev_in[_sn("weight")]), wrap(out_t), T, C, float(host_in[_sn("eps")]), stream)
            else:
                f(wrap(dev_in[_sn("gate")]), wrap(dev_in[_sn("up")]), wrap(out_t), T, C, stream)
            _cuda.synchronize()
            got_u16 = _cuda.to_np(out_t, raw_bf16_u16=True)
            row_rec, _ = eval_model_ops_shape_cpu(prog, plan, (T, C), si, got_u16, host_in=host_in)
            res.append(row_rec)
        return res

    # 2) The 4 R1=1 decode GEMV templates: derived bound check at sweep + partial K widths with edge values
    if op in _MODEL_OPS_PARALLEL_GEMV:
        for si, (N, K) in enumerate(MODEL_OPS_GEMV_SHAPES):
            host_in = _make_model_ops_gemv_host(prog, op, N, K, si)
            y_t = _cuda.zeros((1, N), "bfloat16")
            if op == "bf16_gemv":
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("w")])), wrap(y_t), N, K, stream)
            elif op == "rms_gemv":
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("rms_w")])), wrap(to_bf(host_in[_sn("w")])),
                  wrap(y_t), N, K, float(host_in[_sn("eps")]), stream)
            elif op == "rms_swiglu_gemv":
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("rms_w")])), wrap(to_bf(host_in[_sn("w_gu")])),
                  wrap(y_t), N, K, float(host_in[_sn("eps")]), stream)
            else:
                f(wrap(to_bf(host_in[_sn("x")])), wrap(to_bf(host_in[_sn("w")])), wrap(to_bf(host_in[_sn("residual")])),
                  wrap(y_t), N, K, stream)
            _cuda.synchronize()
            got_u16 = _cuda.to_np(y_t, raw_bf16_u16=True)
            row_rec, _ = eval_model_ops_shape_cpu(prog, plan, (N, K), si, got_u16, host_in=host_in)
            res.append(row_rec)
        return res

    # 3) Opaque model_ops (rope_kv_write, argmax_step)
    for si, (T, C) in enumerate([(8, 576), (17, 192)]):
        rng = np.random.default_rng(17400 + si * 19)
        diff = {}
        if op == "rope_kv_write":
            H_q, H_kv, D, MS = 9, 3, 64, 64
            qi = round_bf16(rng.standard_normal((T, H_q * D)).astype(np.float32))
            ki = round_bf16(rng.standard_normal((T, H_kv * D)).astype(np.float32))
            vi = round_bf16(rng.standard_normal((T, H_kv * D)).astype(np.float32))
            inv_f = 1.0 / (100000.0 ** (np.arange(0, D, 2, dtype=np.float64) / D))
            ang = np.arange(MS, dtype=np.float64)[:, None] * inv_f[None, :]
            cs = np.concatenate([np.cos(ang), np.sin(ang)], axis=-1).astype(np.float32)
            pos0 = 3 * si
            pos_t = to_t(np.array([pos0], dtype=np.int32))
            qo = _cuda.zeros((T, H_q * D), "bfloat16")
            kc = _cuda.zeros((MS, H_kv * D), "bfloat16")
            vc = _cuda.zeros((MS, H_kv * D), "bfloat16")
            inter = si % 2
            f(wrap(to_bf(qi)), wrap(to_bf(ki)), wrap(to_bf(vi)), wrap(to_t(cs)), wrap(pos_t),
              wrap(qo), wrap(kc), wrap(vc), T, H_q, H_kv, D, inter, stream)
            _cuda.synchronize()
            r_d = eval_graph(prog.graph, {"q": qi, "k": ki, "v": vi, "cos_sin": cs}, mode="bound",
                             model_params={"pos0": pos0, "h_q": H_q, "h_kv": H_kv, "head_dim": D, "interleaved": inter})
            qref, kref, vref_u16 = r_d["q"], r_d["k"], r_d["v"]
            diff["q"] = int((np.abs(_cuda.to_np(qo) - qref) > 2e-2 * np.maximum(1.0, np.abs(qref))).sum())
            diff["k"] = int((np.abs(_cuda.to_np(kc)[pos0:pos0 + T] - kref) > 2e-2 * np.maximum(1.0, np.abs(kref))).sum())
            diff["v"] = int((_cuda.to_np(vc, raw_bf16_u16=True)[pos0:pos0 + T] != vref_u16).sum())
        elif op == "argmax_step":
            V, MO = 4096, 32
            lg = round_bf16(rng.standard_normal((1, V)).astype(np.float32))
            lg[0, 1234 + si * 7] = np.float32(99.5)
            ct = to_t(np.array([0], dtype=np.int32))
            pd = to_t(np.array([5 + si], dtype=np.int32))
            ot = _cuda.zeros((MO,), "int32")
            f(wrap(to_bf(lg)), wrap(ct), wrap(pd), wrap(ot), V, MO, stream)
            _cuda.synchronize()
            want = 1234 + si * 7
            diff["cur_tok"] = 0 if int(_cuda.to_np(ct)[0]) == want else 1
            diff["pos_dev"] = 0 if int(_cuda.to_np(pd)[0]) == 6 + si else 1
            diff["out_tok"] = 0 if int(_cuda.to_np(ot)[5 + si]) == want else 1
        else:
            raise ValueError(f"unknown model_ops op {op!r}")
        res.append({"mnk": (T, C, 1), "diff": {"exact: differ": diff}, "pass": _diff_pass(diff)})
    return res


CUSTOM_CHECKS = {
    "muon_arena": _custom_check_muon_arena,
    "windowed_pointer": _custom_check_windowed_pointer,
    "anvil_bank": _custom_check_anvil_bank,
    "dion_bank": _custom_check_dion_bank,
    "attention": _custom_check_attention,
    "model_ops": _custom_check_model_ops,
}
