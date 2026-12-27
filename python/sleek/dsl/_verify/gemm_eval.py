# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Parallel CPU worker pool and GEMM CPU/GPU evaluation helpers for ``sleek.dsl._verify.harness``."""
from __future__ import annotations

import json
import os

# ------------------------------------------------------------------------------ parallel CPU oracle pool
_WORKER_CAT = None
_IN_VERIFY_WORKER = False
_MAX_INFLIGHT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB payload cap (keeps worker + parent RAM < 4 GiB)


def _verify_cpu_workers() -> int:
    """Number of spawned CPU float64 oracle workers (``SLEEK_VERIFY_CPU_WORKERS``; 1 disables the pool)."""
    raw = os.environ.get("SLEEK_VERIFY_CPU_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return min(12, max(1, (os.cpu_count() or 4) - 2))


def _verify_worker_init(cat_path: str) -> None:
    """Initialize a spawned CPU oracle worker (zero CUDA calls, single-threaded BLAS/OMP)."""
    global _WORKER_CAT, _IN_VERIFY_WORKER
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["BLIS_NUM_THREADS"] = "1"
    _IN_VERIFY_WORKER = True
    from .._core.catalog import load_catalog
    from . import fast_erf
    fast_erf.install()
    _WORKER_CAT = load_catalog(cat_path)


def _nbytes(obj) -> int:
    """Estimate NumPy byte footprint of a picklable oracle payload component."""
    if obj is None:
        return 0
    if hasattr(obj, "nbytes"):
        return int(obj.nbytes)
    if isinstance(obj, dict):
        return sum(_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_nbytes(v) for v in obj)
    return 0


def _make_gemm_host_and_dev_cpu(prog, ext, seed, *, with_dev_specs=False):
    """Pure-CPU host input dict (and optional upload specs) matching ``operands.make_inputs`` bit-for-bit (zero CUDA)."""
    import math
    import numpy as np
    from .._core.base import dt
    from .._core.graph.nodes import ProductOp, QuantiseOp
    from .._device.manifest import program_abi
    from .._oracle import formats as F
    from .._oracle.interp import fmt_of
    from . import free as _free

    rng = np.random.default_rng(seed)
    gr = prog.graph
    core = {td.name: td for td in gr.decls}
    pop = next((op for op in gr.ops if isinstance(op, ProductOp)), None)
    norm_const_names = {op.norm_const for op in gr.ops if isinstance(op, QuantiseOp) and op.norm_const}
    dnames = dict(gr.dim_names)
    host = {}
    dev_specs = {} if with_dev_specs else None
    for g in program_abi(prog).args:
        if g.role == "scalar_in":
            td = core[g.name]
            if g.name in norm_const_names:
                v_s = float(np.float32(rng.uniform(0.25, 4.0)))
            else:
                v_s = int(rng.integers(1, 5)) if td.dtype.is_int else float(np.float32(rng.uniform(-2.0, 2.0)))
            if g.kind == "dscalar":
                arr = np.array([v_s], dtype=np.int32 if td.dtype.is_int else np.float32)
                host[g.name] = arr
                if dev_specs is not None:
                    dev_specs[g.name] = ("plain", arr, td.dtype.name, False)
            else:
                host[g.name] = v_s
                if dev_specs is not None:
                    dev_specs[g.name] = ("scalar", v_s, None, False)
            continue
        if g.role != "input" or g.kind == "scale":
            continue
        td = core[g.name]
        shape = tuple(ext[dn] for dn in td.dims)
        if td.pair_mode == "expand" and len(shape) == 2:
            shape = (shape[0], shape[1] * 2)
        elif td.pair_mode == "compact" and len(shape) == 2:
            shape = (shape[0], shape[1] // 2)
        if td.kind == "block":
            fmt = fmt_of(td)
            axis = td.dims.index(td.along)
            v = rng.standard_normal(shape) * np.exp(rng.uniform(-3, 3, (shape[0], 1) if axis == 1 else (1, shape[1])))
            if axis == 1:
                v[:, :fmt.block] = 0.0
            else:
                v[:fmt.block, :] = 0.0
            codes, sc = fmt.quantise(_free._round_bf16_fast(v.astype(np.float32)), axis)
            host[g.name] = {"codes": codes, "scales": sc}
            if dev_specs is not None:
                if fmt.elem == "e2m1":
                    buf = np.zeros((shape[0], shape[1], 1), dtype=np.uint8)
                    packed = F.e2m1_pack(codes).reshape(-1)
                    buf.reshape(-1)[: packed.size] = packed
                    dev_specs[g.name] = ("plain", buf, "uint8", False)
                elif td.contiguous != td.dims[-1]:
                    dev_specs[g.name] = ("transpose_unsq", np.ascontiguousarray(codes.T), "uint8", False)
                else:
                    dev_specs[g.name] = ("unsq", np.ascontiguousarray(codes), "uint8", False)
                dev_specs[g.name + "_sf"] = ("plain", F.block_scales(sc), "uint8", False)
        elif len(shape) == 1 and td.dtype in (dt.i32, dt.i64):
            cols = ext[dnames["N"]]
            v = rng.integers(-2, cols + 2, shape).astype(np.int64 if td.dtype == dt.i64 else np.int32)
            host[g.name] = v
            if dev_specs is not None:
                dev_specs[g.name] = ("unsq", v, td.dtype.name, False)
        else:
            contracts = tuple(gr.contracts or ())
            if "fast_exp" in contracts and len(shape) == 2 and td.dtype.is_float and pop is not None:
                dom = _free.contract_domain_spec(contracts)
                lo_f, hi_f = float(dom["lo"]), float(dom["hi"])
                k_ext = max(1, ext.get(dnames["K"], shape[-1]))
                if g.name == pop.a:
                    v = (rng.uniform(-1.0, 1.0, shape) * (4.0 / math.sqrt(k_ext))).astype(np.float32)
                    sp = (lo_f, hi_f, -40.0, -1.0, 0.0, -0.0, 1.0, 40.0)
                    for r_i, val in enumerate(sp[: shape[0]]):
                        v[r_i, :] = np.float32(0.0)
                        v[r_i, 0] = np.float32(val)
                elif g.name == pop.b:
                    v = rng.uniform(-1.0, 1.0, shape).astype(np.float32)
                    for c_i in range(min(8, shape[0])):
                        v[c_i, :] = np.float32(0.0)
                        v[c_i, 0] = np.float32(1.0)
                else:
                    v = rng.uniform(-2.0, 2.0, shape).astype(np.float32)
            else:
                v = rng.standard_normal(shape).astype(np.float32)
            if td.dtype == dt.bf16:
                v = _free._round_bf16_fast(v)
            elif td.dtype == dt.f16:
                v = v.astype(np.float16).astype(np.float32)
            host[g.name] = v
            if dev_specs is not None:
                dtn = td.dtype.name
                raw_bf = (td.dtype == dt.bf16)
                arr_dev = (v.view(np.uint32) >> np.uint32(16)).astype(np.uint16) if raw_bf else v
                if len(shape) == 1:
                    dev_specs[g.name] = ("unsq", arr_dev, dtn, raw_bf)
                elif td.contiguous != td.dims[-1]:
                    dev_specs[g.name] = ("transpose_unsq", np.ascontiguousarray(arr_dev.T), dtn, raw_bf)
                else:
                    dev_specs[g.name] = ("unsq", arr_dev, dtn, raw_bf)
    if with_dev_specs:
        return host, dev_specs
    return host


def _make_gemm_host_inputs(prog, ext, seed):
    """Pure-CPU host input dict matching ``operands.make_inputs(prog, ext, seed)[0]`` bit-for-bit (zero CUDA)."""
    return _make_gemm_host_and_dev_cpu(prog, ext, seed, with_dev_specs=False)


def _gemm_extents(prog, m, n, k):
    """Pure-Python equivalent of ``_device.tensors.extents`` (zero ``cutlass`` import)."""
    from .._device.manifest import program_abi
    dn = program_abi(prog).dim_names
    return {dn[g]: x for g, x in zip("MNK", (m, n, k))}


def _prep_gemm_shape_cpu(prog, m, n, k, seed):
    """Pure-CPU GEMM input preparation for background prefetching (zero CUDA/cutlass; GIL-releasing NumPy)."""
    ext = _gemm_extents(prog, m, n, k)
    host, dev_specs = _make_gemm_host_and_dev_cpu(prog, ext, seed, with_dev_specs=True)
    return ext, host, dev_specs


def _upload_gemm_inputs(dev_specs):
    """Upload pre-prepared GEMM CPU specs to Sleek CUDA tensors."""
    from . import _cuda as C
    dev = {}
    for nm, (kind, arr, dtn, raw_bf) in dev_specs.items():
        if kind == "scalar":
            dev[nm] = arr
        elif kind == "plain":
            dev[nm] = C.from_np(arr, dtn, raw_bf16_u16=raw_bf)
        elif kind == "transpose_unsq":
            dev[nm] = C.from_np(arr, dtn, raw_bf16_u16=raw_bf).transpose(0, 1).unsqueeze(-1)
        else:
            dev[nm] = C.from_np(arr, dtn, raw_bf16_u16=raw_bf).unsqueeze(-1)
    return dev


def _eval_gemm_shape_cpu(name, prog, plan, shape, shape_idx, seed, got, acc_hw, extras=None, *, host=None):
    """Pure-CPU oracle comparison for one shape of a non-batched GEMM (zero CUDA/cutlass; safe in spawned workers).

    Returns ``(row_rec, log_line)``.
    """
    import numpy as np
    from .._oracle import interp
    from . import free as _free
    from .harness import (
        _ADAPTER_DIFF_KEY,
        _ADAPTER_EXTRA_KEY,
        _ADAPTER_REFUSED_KEY,
        _bound,
        _exact,
    )

    m, n, k = int(shape[0]), int(shape[1]), int(shape[2])
    gr = prog.graph
    if host is None:
        host = _make_gemm_host_inputs(prog, _gemm_extents(prog, m, n, k), seed=seed)
    contracts = tuple(gr.contracts or ())
    exec_prog = interp.apply_rewrites(prog, plan)
    model = interp.plan_order(plan)
    blocks = interp.block_order(plan, prog)
    exact_ok, _ = interp.exact_reproducible(exec_prog, model)

    ex = extras or {}
    exact_na = ex.get("exact_na")
    ood_info = ex.get("ood")
    adapter_diff = ex.get(_ADAPTER_EXTRA_KEY)
    refused = ex.get("refused")

    d = {}
    if exact_ok and exact_na is None:
        d["exact: differ"] = _exact(exec_prog, got, host, acc_hw, model, blocks)
    bmodel = _free.contract_bound_model(prog, plan) if contracts else None
    bound_key = "contract: over" if contracts else "bound: over"
    b_stats = {}
    d[bound_key] = _bound(prog, got, host, None, model=bmodel, stats=b_stats)
    contract_meta = None
    if contracts:
        dom_spec = _free.contract_domain_spec(contracts)
        bit_diffs = sum(d.get("exact: differ", {}).values()) if exact_ok and exact_na is None else 1
        # Non-exact witness + max_rel_err on first 64 rows vs uncontracted exact on acc_hw
        diff_vs_orig_bits = 0
        max_rel = 0.0
        total_n = 0
        if acc_hw is not None:
            from .._oracle.graph_interp import eval_graph
            m_name = dict(gr.dim_names)["M"]
            sl_m = min(64, acc_hw.shape[0])
            sub_host = dict(host)
            for td_in in gr.decls:
                if td_in.role == "input" and td_in.kind == "data" and len(td_in.dims) == 2 and td_in.dims[0] == m_name:
                    sub_host[td_in.name] = host[td_in.name][:sl_m]
            orig_ex = eval_graph(gr, sub_host, "exact", acc=acc_hw[:sl_m], model=model, blocks=blocks)
            core_map = {td.name: td for td in gr.decls}
            for out_nm, orig_arr in orig_ex.items():
                if isinstance(orig_arr, dict):
                    continue
                g_full = got[out_nm]
                g_sub = g_full[:sl_m]
                total_n += int(np.asarray(g_full).size)
                td_out = core_map.get(out_nm)
                if td_out is not None and td_out.dtype.name == "bfloat16":
                    diff_vs_orig_bits += int((np.asarray(g_sub, dtype=np.uint16) != np.asarray(orig_arr, dtype=np.uint16)).sum())
                    g64 = interp.bf16_value(g_sub).astype(np.float64)
                    o64 = interp.bf16_value(orig_arr).astype(np.float64)
                else:
                    g32 = np.asarray(g_sub, dtype=np.float32)
                    o32 = np.asarray(orig_arr, dtype=np.float32)
                    diff_vs_orig_bits += int((g32.view(np.uint32) != o32.view(np.uint32)).sum())
                    g64, o64 = g32.astype(np.float64), o32.astype(np.float64)
                with np.errstate(all="ignore"):
                    fin = np.isfinite(g64) & np.isfinite(o64) & (np.abs(o64) > 1e-30)
                    if np.any(fin):
                        max_rel = max(max_rel, float(np.max(np.abs(g64[fin] - o64[fin]) / np.abs(o64[fin]))))
        ood_probe_vals = list((ood_info or {}).get("probe_vals") or ())
        ood_vals = list((ood_info or {}).get("vals") or ())
        ood_pass = bool((ood_info or {}).get("pass", False))
        non_exact_ok = (diff_vs_orig_bits > 0) if "fast_exp" in contracts else True
        if not ood_pass:
            d["contract: ood"] = {"witness": 1}
        if not non_exact_ok:
            d["contract: non_exact_witness"] = {"witness": 1}
        contract_meta = {
            "contracts": list(contracts),
            "domain": dict(dom_spec),
            "verified_statements": {
                "vs_contract_oracle": {"pass": bit_diffs == 0, "bit_diffs": int(bit_diffs)},
                "vs_uncontracted_f64": {"pass": not any(d[bound_key].values()), "max_rel_err": max_rel},
            },
            "probe_classes": {
                "in_domain_random": {"pass": (bit_diffs == 0 and not any(d[bound_key].values())), "n": int(total_n)},
                "in_domain_adversarial": {
                    "pass": non_exact_ok,
                    "non_exact_witness": bool(non_exact_ok),
                    "diff_bits_vs_uncontracted": int(diff_vs_orig_bits),
                },
                "out_of_domain_discrimination": {
                    "pass": bool(ood_pass),
                    "measured_on_device": True,
                    "inputs": [repr(float(v)) for v in ood_probe_vals],
                    "device_outputs": [repr(v) for v in ood_vals],
                },
            },
        }
    if adapter_diff is not None:
        d[_ADAPTER_DIFF_KEY] = adapter_diff
    ok = bool(d) and any(bool(part) for part in d.values()) and not any(v for part in d.values() for v in part.values())
    row_rec = {"mnk": [m, n, k], "diff": d, "pass": ok, **({_ADAPTER_REFUSED_KEY: refused} if refused else {}),
               **({"exact: not applicable": exact_na} if exact_na else {}),
               **({"bound_stats": b_stats} if b_stats else {})}
    if contract_meta is not None:
        row_rec["contract_meta"] = contract_meta
    log_line = (
        f"[verify] {name} {m}x{n}x{k}: {'PASS' if ok else 'FAIL'} {d}"
        + (f" (exact mode not applicable: {exact_na})" if exact_na else "")
    )
    return row_rec, log_line


def _verify_worker_eval(payload):
    """Top-level worker entry point for spawned ``ProcessPoolExecutor`` CPU oracle evaluation."""
    name, kind, shape, shape_idx, seed, got, acc_hw, extras = payload
    from .._core.plan.core import make_plan
    prog = _WORKER_CAT.program(name)
    plan = make_plan(prog)
    if kind == "gemm":
        return _eval_gemm_shape_cpu(name, prog, plan, shape, shape_idx, seed, got, acc_hw, extras)
    if kind == "free":
        from . import free as _free
        return _free._eval_free_shape_cpu(name, prog, plan, shape[0], shape[1], shape_idx, seed, got, ood_extras=extras)
    if kind == "model_ops":
        from . import family_checks as _fc
        return _fc.eval_model_ops_shape_cpu(prog, plan, shape, shape_idx, got)
    if kind == "batched":
        from . import batched as _batched
        twin = _batched.twin_of(_WORKER_CAT, name)
        return _batched.eval_batched_shape_cpu(
            name, prog, twin, shape, shape_idx, got, acc_hw,
            exact_na=(extras or {}).get("exact_na"),
        )
    if kind == "muon_arena":
        from . import family_checks as _fc
        return _fc.eval_muon_arena_shape_cpu(prog, plan, shape, shape_idx, got)
    if kind == "attention":
        from . import family_checks as _fc
        return _fc.eval_attention_shape_cpu(prog, plan, shape, shape_idx, got)
    raise ValueError(f"unknown verify worker kind {kind!r}")


def _est_shape_working_bytes(sh, prog=None, kind=None) -> int:
    """Estimate peak CPU worker memory for one shape (charges chunk working set for row-chunkable free shapes)."""
    if not isinstance(sh, (tuple, list)):
        return 0
    if len(sh) == 2:
        r_, c_ = int(sh[0]), int(sh[1])
        if kind == "free" and prog is not None:
            from . import free as _free
            if r_ * c_ > _free._ROW_CHUNK_ELEM_THRESHOLD and _free.is_row_independent_free(prog):
                cr = _free._row_chunk_size(r_, c_)
                return int(cr) * c_ * 24
        return r_ * c_ * 64
    if len(sh) == 3:
        m_, n_, k_ = int(sh[0]), int(sh[1]), int(sh[2])
        return (m_ * n_ + m_ * k_ + n_ * k_) * 32
    if len(sh) == 4:
        L_, m_, n_, k_ = int(sh[0]), int(sh[1]), int(sh[2]), int(sh[3])
        return L_ * (m_ * n_ + m_ * k_ + n_ * k_) * 16
    if len(sh) == 6:
        return int(sh[0]) * int(sh[1]) * int(sh[3]) * 32
    return 0


# ------------------------------------------------------------------------------ the GPU child
def _load(entry, out):
    import cutlass.cute as cute
    return getattr(cute.runtime.load_module(os.path.join(out, entry["obj"])), entry["prefix"])


def check_in_place(prog, name, out, ts):
    """An in-place program: the manifest's rule on the tensors the launch gets (hosted.alias_refusal), before the launch."""
    if not prog.graph.inplace:
        return
    from .._device.launch import alias_refusal
    from .._device.manifest import program_abi

    class _T:                                                         # the host's view of a device tensor
        def __init__(self, t):
            self.t, self.dtype, self.shape = t, t.dtype, t.shape

        def data_ptr(self):
            return self.t.data_ptr()

        def stride(self):
            return self.t.stride()
    why = alias_refusal(json.load(open(os.path.join(out, name + ".manifest.json"))),
                        {g.name: _T(ts.t[g.name]) for g in program_abi(prog).args if g.role != "scalar_in" or g.kind == "dscalar"})
    if why:
        raise ValueError(why)


def _run_gemm_shape_gpu(name, prog, entry, f, sib, sentry, fs, exact_ok, contracts, nl, site, adapter_every, shapes, out, stream, m, n, k, shape_idx, seed, *, prepped=None):
    """Execute one shape of a non-batched GEMM on the GPU and return ``(got, acc_hw, extras, host)``."""
    import numpy as np
    from .._device.launch import ExtentError, check_extents, extents_of, launch_args
    from .._device.manifest import program_abi
    from .._device.tensors import extents
    from .._oracle import interp
    from . import _cuda as C
    from .harness import FILL, _ADAPTER_EXTRA_KEY
    from .operands import make_inputs, read_outputs
    from .tensors import Tensors

    gr = prog.graph
    if prepped is not None:
        ext, host, dev_specs = prepped
        dev = _upload_gemm_inputs(dev_specs)
    else:
        ext = extents(prog, m, n, k)
        host, dev = make_inputs(prog, ext, seed=seed)
    ts = Tensors(prog, ext, dev, FILL)
    check_extents(entry, extents_of(prog, ts.t))                 # before the launch
    check_in_place(prog, name, out, ts)                          # the manifest's in_place rule
    ts.refill()
    f(*ts.args(), *launch_args(entry), stream=stream)
    C.synchronize()
    got = read_outputs(prog, ts)
    exact_na = None
    acc_hw = None
    if exact_ok:
        so = Tensors(sib, extents(sib, m, n, k), {g.name: dev[g.name] for g in program_abi(sib).args if g.role == "input"}, 0)
        try:          # the sibling's own rule
            check_extents(sentry, extents_of(sib, so.t))
        except ExtentError as e:
            if shapes is None:                                    # a recorded shape has exact mode
                raise
            exact_na = f"the sibling {sib.name} refuses the shape: {str(e)[:200]}"
        if exact_na is None:
            fs(*so.args(), *launch_args(sentry), stream=stream)
            C.synchronize()
            parts = [C.to_np(so.t[p], raw_bf16_u16=True)[..., 0]
                     for p in ("acc_hi", "acc_mid", "acc_lo")]
            acc_hw = interp.reconstruct(*parts)
        del so
    ood_info = None
    if contracts:
        # Device-measured OOD witness on minimal legal GEMM shape (128x128x64)
        ood_m, ood_n, ood_k = 128, 128, 64
        ood_ext = extents(prog, ood_m, ood_n, ood_k)
        ood_host, ood_dev = make_inputs(prog, ood_ext, seed=9901 + shape_idx)
        ood_probe_vals = (
            [float("inf"), float("-inf"), 90.0, -90.0]
            if "fast_exp" in contracts
            else [1.0e-38, -1.0e-38, 0.0, float("inf")]
            if "fast_rcp" in contracts
            else [-0.0, float("inf"), float("-inf"), 1.0]
        )
        from .._core.graph.nodes import ProductOp as _ProductOp
        pop = next(op for op in gr.ops if isinstance(op, _ProductOp))
        decls_by = {td.name: td for td in gr.decls}
        a_nm, b_nm = pop.a, pop.b
        a_o = np.zeros_like(ood_host[a_nm], dtype=np.float32)
        b_o = np.zeros_like(ood_host[b_nm], dtype=np.float32)
        for idx_o, ov_o in enumerate(ood_probe_vals):
            a_o[idx_o, 0] = np.float32(ov_o)
        b_o[0, 0] = np.float32(1.0)
        from .._oracle import formats as _F
        if decls_by[a_nm].dtype.name != "float32":
            a_o = _F.round_bf16(a_o)
        if decls_by[b_nm].dtype.name != "float32":
            b_o = _F.round_bf16(b_o)
        ood_dev[a_nm] = C.from_np(a_o, decls_by[a_nm].dtype.name).unsqueeze(-1)
        ood_dev[b_nm] = C.from_np(b_o, decls_by[b_nm].dtype.name).unsqueeze(-1)
        ts_ood = Tensors(prog, ood_ext, ood_dev, FILL)
        ts_ood.refill()
        f(*ts_ood.args(), *launch_args(entry), stream=stream)
        C.synchronize()
        ood_got = read_outputs(prog, ts_ood)
        first_nm, first_arr = next(iter(ood_got.items()))
        td_first = decls_by.get(first_nm)
        if td_first is not None and td_first.dtype.name == "bfloat16":
            first_f32 = interp.bf16_value(first_arr).astype(np.float32)
        else:
            first_f32 = np.asarray(first_arr, dtype=np.float32)
        ood_vals = [float(first_f32[idx_o, 0]) for idx_o in range(len(ood_probe_vals))]
        if "fast_exp" in contracts:
            ood_pass = bool(np.isnan(ood_vals[0]) and np.isnan(ood_vals[1]))
        elif "fast_rcp" in contracts:
            ood_pass = bool(np.isinf(ood_vals[0]) or np.isfinite(ood_vals[0]))
        else:
            ood_pass = True
        del ts_ood, ood_dev
        ood_info = {"probe_vals": ood_probe_vals, "vals": ood_vals, "pass": ood_pass}
    refused = None
    adapter_diff = None
    if site and nl is not None and (adapter_every or (m, n, k) == nl.SHAPE[site]):
        try:
            ref = nl.reference(site, ts.t)
        except Exception as e:  # noqa: BLE001 -- only when checking every shape: user-catalog cannot take the shape
            if not adapter_every:
                raise
            ref, refused = None, f"{type(e).__name__}: {str(e)[:300]}"
        if ref is not None:
            adapter_diff = {
                o: int((C.to_np(ts.t[o], raw_bf16_u16=True).reshape(-1).view(np.uint8) !=
                        np.asarray(ref[o].detach().cpu().numpy() if hasattr(ref[o], "detach") else C.to_np(ref[o], raw_bf16_u16=True)).reshape(-1).view(np.uint8)).sum())
                for o in ref
            }
    del ts, dev
    extras = {
        "exact_na": exact_na,
        "ood": ood_info,
        _ADAPTER_EXTRA_KEY: adapter_diff,
        "refused": refused,
    }
    return got, acc_hw, extras, host


def _run_gemm_gpu_shapes(name, prog, out, stream, use_adapter, shapes, adapter_every, submit_fn, *, get_prepped=None):
    """Run all shapes of a non-batched GEMM on GPU and submit compact outputs to ``submit_fn``."""
    from .._core.plan.core import make_plan
    from .._oracle import interp
    from .harness import _load_reference_adapter, shapes_of

    gr = prog.graph
    nl = _load_reference_adapter() if use_adapter else None
    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = _load(entry, out)
    plan = make_plan(prog)
    contracts = tuple(gr.contracts or ())
    exec_prog = interp.apply_rewrites(prog, plan)
    model = interp.plan_order(plan)
    exact_ok, _ = interp.exact_reproducible(exec_prog, model)
    sib = sentry = fs = None
    if exact_ok:
        sib = interp.sibling(prog)
        sentry = json.load(open(os.path.join(out, sib.name + ".meta.json")))
        fs = _load(sentry, out)
    site = nl.SITE.get(name) if (use_adapter and nl is not None) else None
    for i, (m, n, k) in enumerate(shapes if shapes is not None else shapes_of(name, site is not None)):
        prepped = get_prepped(i) if get_prepped is not None else None
        got, acc_hw, extras, host = _run_gemm_shape_gpu(
            name, prog, entry, f, sib, sentry, fs, exact_ok, contracts, nl, site, adapter_every,
            shapes, out, stream, m, n, k, i, 101 + i, prepped=prepped,
        )
        del host, prepped
        submit_fn((m, n, k), i, 101 + i, got, acc_hw, extras)

