# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Single unified GPU verifier for dynamic/local and external kernels.

Replaces the duplicate 383-line verifier that previously lived inside ``sleek/hosted.py``.
Delegates to the canonical graph interpreter ``sleek.dsl._oracle.graph_interp.eval_graph``
(with ``NODE_RULES`` covering free maps/reductions, attention, model ops, and products) using pure NumPy + Sleek CUDA tensors.
"""
from __future__ import annotations

import math
from typing import Any, Callable


def _sleek_mod():
    import importlib
    return importlib.import_module("sleek")


def _dtype_to_sleek(name: str):
    _dt = _sleek_mod()._dtype
    m = {
        "f32": _dt.float32, "float32": _dt.float32,
        "f16": _dt.float16, "fp16": _dt.float16, "float16": _dt.float16,
        "bf16": _dt.bfloat16, "bfloat16": _dt.bfloat16,
        "i32": _dt.int32, "int32": _dt.int32,
        "i64": _dt.int64, "int64": _dt.int64,
        "u32": _dt.uint32, "uint32": _dt.uint32,
        "u16": _dt.uint16, "uint16": _dt.uint16,
        "u8": _dt.uint8, "uint8": _dt.uint8,
        "e4m3": _dt.float8_e4m3fn, "fp8_e4m3": _dt.float8_e4m3fn, "float8_e4m3fn": _dt.float8_e4m3fn,
        "e5m2": _dt.float8_e5m2, "fp8_e5m2": _dt.float8_e5m2, "float8_e5m2": _dt.float8_e5m2,
        "e8m0": _dt.uint8, "sf": _dt.uint8,
    }
    return m[str(name)]


def _np_to_sleek_cuda(arr, dt_name: str):
    import numpy as np
    _sl = _sleek_mod()
    _dt = _sl._dtype
    from_numpy = _sl.from_numpy
    sdt = _dtype_to_sleek(dt_name)
    if sdt is _dt.bfloat16:
        f32 = np.ascontiguousarray(arr, dtype=np.float32)
        u32 = f32.view(np.uint32)
        u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        return from_numpy(u16).view(_dt.bfloat16).to("cuda")
    if sdt is _dt.float16:
        return from_numpy(np.ascontiguousarray(arr, dtype=np.float16)).to("cuda")
    if sdt is _dt.float32:
        return from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")
    if sdt is _dt.int64:
        return from_numpy(np.ascontiguousarray(arr, dtype=np.int64)).to("cuda")
    if sdt is _dt.int32:
        return from_numpy(np.ascontiguousarray(arr, dtype=np.int32)).to("cuda")
    if sdt is _dt.uint32:
        return from_numpy(np.ascontiguousarray(arr, dtype=np.uint32)).to("cuda")
    if sdt is _dt.uint8:
        return from_numpy(np.ascontiguousarray(arr, dtype=np.uint8)).to("cuda")
    return from_numpy(np.ascontiguousarray(arr)).to("cuda")


def _sleek_cuda_to_np(t):
    import numpy as np
    _dt = _sleek_mod()._dtype
    h = t.to("cpu")
    if t.dtype is _dt.bfloat16:
        u16 = h.view(_dt.uint16).numpy()
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return h.numpy()


def verify_compiled_kernel(
    program: str,
    catalog: Any,
    runner: Callable[..., Any],
    man: dict[str, Any],
    *,
    error_cls: type[Exception] = RuntimeError,
) -> dict[str, Any]:
    """Run the canonical torch-free GPU oracle for a compiled DSL kernel.

    Returns ``{"oracle": str, "shapes": list, "seeds": list[int]}`` on pass, or raises ``error_cls``.
    """
    import numpy as np
    _sl = _sleek_mod()
    _cuda, _dt, zeros = _sl.cuda, _sl._dtype, _sl.zeros
    from .._core.catalog import load_catalog
    from .._core.plan.core import make_plan

    cat = load_catalog(catalog)
    prog = cat.program(program)
    plan = make_plan(prog)
    family = str(man.get("family") or plan.get("family") or "gemm")

    if family in ("map", "row", "reduction"):
        from .._oracle.formats import round_bf16
        from .._oracle.graph_interp import eval_graph
        from .._oracle.interp import apply_rewrites, exact_reproducible, plan_order
        seed = 22001
        rng = np.random.default_rng(seed)
        R, C = 32, 128
        for ex_r in man.get("extents", ()):
            if ex_r.get("dim") == "R" and ex_r.get("equal"):
                R = int(ex_r["equal"])
            if ex_r.get("dim") == "C" and ex_r.get("equal"):
                C = int(ex_r["equal"])
        given_np: dict[str, Any] = {}
        dev_args: dict[str, Any] = {}
        out_specs = []
        for a in man["arguments"]:
            nm, role, dt_n = a["name"], a["role"], a["dtype"]
            if a.get("kind") in ("scalar", "number"):
                val = 1 if dt_n in ("i32", "i64", "u32", "int32", "int64", "uint32") else 0.5
                given_np[nm] = val
                dev_args[nm] = val
                continue
            dims = a.get("dims") or ()
            if len(dims) == 2:
                sh = (R, C)
            elif len(dims) == 1:
                sh = (R,) if dims[0] == prog.graph.shape_dims[0] else (C,)
            else:
                sh = (1,)
            if role == "input":
                if dt_n in ("i32", "i64", "u32", "int32", "int64", "uint32"):
                    arr = rng.integers(
                        0, 64, size=sh,
                        dtype=np.int64 if "64" in dt_n else (np.uint32 if "u" in dt_n else np.int32),
                    )
                else:
                    raw = rng.uniform(0.25, 2.0, size=sh).astype(np.float32)
                    if dt_n in ("bf16", "bfloat16"):
                        arr = round_bf16(raw)
                    elif dt_n in ("f16", "fp16", "float16"):
                        arr = raw.astype(np.float16).astype(np.float32)
                    else:
                        arr = raw
                given_np[nm] = arr
                dev_args[nm] = _np_to_sleek_cuda(arr, dt_n)
            else:
                out_t = zeros(sh, dtype=_dtype_to_sleek(dt_n), device="cuda")
                dev_args[nm] = out_t
                out_specs.append((nm, dt_n, out_t))
        runner(**dev_args)
        _cuda.synchronize()
        model = plan_order(plan)
        exec_prog = apply_rewrites(prog, plan)
        ex_ok, _ = exact_reproducible(exec_prog, model)
        ref_b = eval_graph(prog, given_np, mode="bound", model=model)
        ref_e = eval_graph(exec_prog, given_np, mode="exact", model=model) if ex_ok else None
        for nm, dt_n, out_t in out_specs:
            got = _sleek_cuda_to_np(out_t)
            if ref_e is not None and nm in ref_e:
                want = ref_e[nm]
                if dt_n in ("bf16", "bfloat16", "f16", "fp16", "float16"):
                    want_u16 = np.asarray(want, dtype=np.uint16)
                    got_u16 = out_t.to("cpu").view(_dt.uint16).numpy()
                    if not np.array_equal(got_u16, want_u16):
                        diff = int((got_u16 != want_u16).sum())
                        raise error_cls(f"oracle mismatch on {program}.{nm}: {diff} 16-bit diffs")
                else:
                    if not np.array_equal(got, np.asarray(want, dtype=got.dtype)):
                        diff = int((got != np.asarray(want, dtype=got.dtype)).sum())
                        raise error_cls(f"oracle mismatch on {program}.{nm}: {diff} exact diffs")
            elif nm in ref_b:
                val = np.asarray(ref_b[nm]["value"], dtype=np.float64)
                allow = np.asarray(ref_b[nm]["allow"], dtype=np.float64)
                is_16 = dt_n in ("bf16", "bfloat16", "f16", "fp16", "float16")
                tol = allow + (2e-2 * np.maximum(1.0, np.abs(val)) if is_16 else 1e-4 * np.maximum(1.0, np.abs(val)))
                err = np.abs(got.astype(np.float64) - val)
                both_nan = np.isnan(got) & np.isnan(val)
                if not np.all((err <= tol) | both_nan):
                    raise error_cls(f"oracle bound mismatch on {program}.{nm}: max_err={float(np.nanmax(err)):.3e}")
        return {
            "oracle": f"dsl._oracle.graph_interp.eval_graph ({family}, {R}x{C}, {'exact' if ex_ok else 'bound'})",
            "shapes": [[R, C]],
            "seeds": [seed],
        }

    if family == "select":
        from .._oracle.graph_interp import eval_graph
        from .._oracle.interp import plan_order
        seed = 22002
        rng = np.random.default_rng(seed)
        N = 1024
        x_arg = next(a for a in man["arguments"] if a["name"] == "x")
        dt_n = x_arg["dtype"]
        if dt_n in ("i32", "int32"):
            x_np = rng.integers(-32, 32, size=(1, N), dtype=np.int32)
        elif dt_n in ("u32", "uint32"):
            x_np = rng.integers(0, 64, size=(1, N), dtype=np.uint32)
        else:
            x_np = (rng.standard_normal((1, N)) * 4.0).astype(np.float32)
        x_dev = _np_to_sleek_cuda(x_np, dt_n)
        out_dev = zeros((1, N), dtype=_dtype_to_sleek(dt_n), device="cuda")
        num_dev = zeros((1,), dtype=_dt.int32, device="cuda")
        ntiles = (N + 1023) // 1024
        eq_map = {e["dim"]: int(e["equal"]) for e in man.get("extents", ()) if e.get("equal")}
        ws_args = {a["name"]: a for a in man["arguments"] if a["role"] != "input" and a["name"] not in ("out", "num")}
        dev_args = {"x": x_dev, "out": out_dev, "num": num_dev}
        for wnm, wa in ws_args.items():
            wdt = _dtype_to_sleek(wa["dtype"])
            wdims = wa.get("dims") or ()
            wsh = tuple(eq_map.get(d, 1 if d == "R" else max(ntiles + 4, 32)) for d in wdims)
            dev_args[wnm] = zeros(wsh, dtype=wdt, device="cuda")
        runner(**dev_args)
        _cuda.synchronize()
        ref = eval_graph(prog, {"x": x_np}, mode="exact", model=plan_order(plan))
        got_num = int(num_dev.to("cpu").numpy().reshape(-1)[0])
        want_num = int(np.asarray(ref["num"]).reshape(-1)[0])
        if got_num != want_num:
            raise error_cls(f"select oracle count mismatch on {program}: got {got_num} != {want_num}")
        got_out = out_dev.to("cpu").numpy().reshape(-1)[:got_num]
        want_out = np.asarray(ref["out"]).reshape(-1)[:want_num]
        if not np.array_equal(got_out, want_out):
            raise error_cls(f"select oracle value mismatch on {program} (n={got_num})")
        return {
            "oracle": f"dsl._oracle.graph_interp.eval_graph (select, N={N}, n={got_num}, exact)",
            "shapes": [[1, N]],
            "seeds": [seed],
        }

    from .._core.graph.program import opaque_lowp_spec as _opaque_lowp_spec
    _lowp_spec = _opaque_lowp_spec(prog) if family == "attention" else None
    if family == "attention" and _lowp_spec is not None:
        from .._oracle.graph_interp import eval_graph
        seed = 22003
        spec = _lowp_spec
        mode = spec["mode"]
        B = 1
        T = int(spec.get("fixed_t") or 64)
        H = int(spec.get("fixed_h") or 2)
        D = 64
        m_tot, c_tot = B * T, H * D
        rng = np.random.default_rng(seed)
        q_np = (rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32)
        k_np = (rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32)
        v_np = (rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32)
        do_np = (rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32)
        scale = float(spec.get("fixed_scale") or (1.0 / math.sqrt(D)))
        gf = float(spec.get("fixed_grad_factor") or 1.0)
        q_dt_n, k_dt_n, v_dt_n = spec["q_dt"].name, spec["k_dt"].name, spec["v_dt"].name
        by_name = {a["name"]: a for a in man["arguments"]}

        if spec.get("fixed_qkv_stride") == 3 * c_tot:
            packed = np.stack([q_np, k_np, v_np], axis=2).reshape(m_tot, 3 * c_tot)
            p_d = _np_to_sleek_cuda(packed, q_dt_n)
            p_f = _sleek_cuda_to_np(p_d).reshape(B, T, 3, H, D)
            q_f, k_f, v_f = p_f[:, :, 0], p_f[:, :, 1], p_f[:, :, 2]
            q_d, k_d, v_d = p_d[:, :c_tot], p_d[:, c_tot:2 * c_tot], p_d[:, 2 * c_tot:3 * c_tot]
            if v_dt_n != q_dt_n:
                v_d = _np_to_sleek_cuda(v_np.reshape(m_tot, c_tot), v_dt_n)
                v_f = _sleek_cuda_to_np(v_d).reshape(B, T, H, D)
        else:
            q_d = _np_to_sleek_cuda(q_np.reshape(m_tot, c_tot), q_dt_n)
            k_d = _np_to_sleek_cuda(k_np.reshape(m_tot, c_tot), k_dt_n)
            v_d = _np_to_sleek_cuda(v_np.reshape(m_tot, c_tot), v_dt_n)
            q_f = _sleek_cuda_to_np(q_d).reshape(B, T, H, D)
            k_f = _sleek_cuda_to_np(k_d).reshape(B, T, H, D)
            v_f = _sleek_cuda_to_np(v_d).reshape(B, T, H, D)

        do_d = do_f = None
        if "do" in by_name:
            do_d = _np_to_sleek_cuda((do_np * gf).reshape(m_tot, c_tot), by_name["do"]["dtype"])
            do_f = _sleek_cuda_to_np(do_d).reshape(B, T, H, D) / gf
        win_val = int(spec.get("fixed_window") or 0)
        qk_rstd_ref = np.ones((B, T, 2 * H), dtype=np.float32) if "qk_rstd" in by_name else None
        attn_in = {"q": q_f, "k": k_f, "v": v_f}
        if mode != "forward" and do_f is not None:
            attn_in["do"] = do_f
        ref = eval_graph(
            prog.graph,
            attn_in,
            mode="bound",
            attn_params={"scale": scale, "window": win_val, "qk_rstd": qk_rstd_ref},
        )

        kw: dict[str, Any] = {"q": q_d, "k": k_d, "v": v_d}

        def _put_if(nm, arr=None, zero_shape=None, dt_override=None):
            if nm not in by_name:
                return None
            dt_n = dt_override or by_name[nm]["dtype"]
            if arr is not None:
                kw[nm] = _np_to_sleek_cuda(arr, dt_n)
            else:
                kw[nm] = zeros(zero_shape, dtype=_dtype_to_sleek(dt_n), device="cuda")
            return kw[nm]

        _put_if("out", arr=ref["o"].reshape(m_tot, c_tot).astype(np.float32) if mode != "forward" else None,
                zero_shape=(m_tot, c_tot))
        _put_if("lse", arr=ref["lse"].reshape(B * H, T).astype(np.float32) if mode != "forward" else None,
                zero_shape=(B * H, T))
        if do_d is not None:
            kw["do"] = do_d
        _put_if("delta", arr=ref["delta"].reshape(B * H, T).astype(np.float32) if mode == "dkdv" else None,
                zero_shape=(B * H, T))
        _put_if("dq", zero_shape=(m_tot, c_tot))
        _put_if("dk", zero_shape=(m_tot, c_tot))
        _put_if("dv", zero_shape=(m_tot, c_tot))
        _put_if("cos", arr=np.ones((T, D // 2), dtype=np.float32))
        _put_if("sin", arr=np.zeros((T, D // 2), dtype=np.float32))
        bounds_np = np.zeros((m_tot, 2), dtype=np.int32)
        bounds_np[:, 1] = T - 1
        _put_if("bounds", arr=bounds_np)
        if "qk_rstd" in by_name:
            rstd_stride = int(spec.get("fixed_rstd_stride") or (2 * H))
            rstd_full = _np_to_sleek_cuda(np.ones((m_tot, rstd_stride), dtype=np.float32), "f32")
            kw["qk_rstd"] = rstd_full[:, :2 * H] if rstd_stride > 2 * H else rstd_full
        _put_if("dv_gain", arr=np.ones((1,), dtype=np.float32))
        mx_c = (3 * c_tot) if spec.get("has_mx") else c_tot
        sf_r_n = ((-(-m_tot // 128)) * (-(-((mx_c) // 32) // 4))) * 512
        sf_c_n = ((-(-mx_c // 128)) * (-(-(m_tot // 32) // 4))) * 512
        o_sc_n = ((-(-c_tot // 128)) * (-(-(m_tot // 32) // 4))) * 512
        _put_if("mx_qr", zero_shape=(m_tot, mx_c))
        _put_if("mx_qc", zero_shape=(m_tot, mx_c))
        _put_if("o_qc", zero_shape=(m_tot, c_tot))
        _put_if("mx_sfr", zero_shape=(max(512, sf_r_n),))
        _put_if("mx_sfc", zero_shape=(max(512, sf_c_n),))
        _put_if("o_sc", zero_shape=(max(512, o_sc_n),))
        for sk, sv in (("batch_size", B), ("t_len", T), ("h_q", H), ("scale", float(scale)),
                       ("grad_factor", float(gf)), ("window", win_val)):
            if sk in by_name:
                kw[sk] = sv
        runner(**kw)
        _cuda.synchronize()
        if mode == "forward":
            got_o = _sleek_cuda_to_np(kw["out"]).reshape(B, T, H, D)
            err = float(np.max(np.abs(got_o.astype(np.float64) - ref["o"])))
            if not math.isfinite(err) or err > 5e-2:
                raise error_cls(f"attention_lowp fwd oracle mismatch on {program}: max_err={err:.3e}")
            got_lse = _sleek_cuda_to_np(kw["lse"]).reshape(B, H, T)
            lerr = float(np.max(np.abs(got_lse.astype(np.float64) - ref["lse"])))
            if not math.isfinite(lerr) or lerr > 1e-2:
                raise error_cls(f"attention_lowp lse oracle mismatch on {program}: max_err={lerr:.3e}")
        elif mode == "dq_saved":
            got_d = _sleek_cuda_to_np(kw["delta"]).reshape(B, H, T)
            derr = float(np.max(np.abs(got_d.astype(np.float64) - ref["delta"])))
            if not math.isfinite(derr) or derr > 5e-2 * max(1.0, float(np.max(np.abs(ref["delta"])))):
                raise error_cls(f"attention_lowp delta oracle mismatch on {program}: max_err={derr:.3e}")
            if "dq" in kw:
                got_dq = _sleek_cuda_to_np(kw["dq"]).reshape(B, T, H, D) / gf
                err = float(np.max(np.abs(got_dq.astype(np.float64) - ref["dq"])))
                if not math.isfinite(err) or err > 8e-2 * max(1.0, float(np.max(np.abs(ref["dq"])))):
                    raise error_cls(f"attention_lowp dq oracle mismatch on {program}: max_err={err:.3e}")
            if "mx_qr" in kw:
                u8 = kw["mx_qr"].to("cpu").view(_dt.uint8).numpy()
                if np.any((u8 & 0x7F) == 0x7F):
                    raise error_cls(f"attention_lowp dq produced NaN in mx_qr on {program}")
        elif mode == "dkdv":
            for nm in ("dk", "dv"):
                if nm in kw:
                    got_g = _sleek_cuda_to_np(kw[nm]).reshape(B, T, H, D) / gf
                    err = float(np.max(np.abs(got_g.astype(np.float64) - ref[nm])))
                    if not math.isfinite(err) or err > 8e-2 * max(1.0, float(np.max(np.abs(ref[nm])))):
                        raise error_cls(f"attention_lowp {nm} oracle mismatch on {program}: max_err={err:.3e}")
            if "mx_qr" in kw:
                u8 = kw["mx_qr"].to("cpu").view(_dt.uint8).numpy()
                if np.any((u8 & 0x7F) == 0x7F):
                    raise error_cls(f"attention_lowp dkdv produced NaN in mx_qr on {program}")
        return {
            "oracle": f"dsl._oracle.graph_interp.eval_graph ({mode}, {B}x{T}x{H}x{D})",
            "shapes": [[B, T, H, D]],
            "seeds": [seed],
        }

    if family == "windowed_pointer" and str(plan.get("pointer.op", "")).startswith("tiled_"):
        from .._core.emit.families.windowed_pointer import SCALE
        from .._oracle.formats import round_bf16
        seed = 22004
        op = str(plan["pointer.op"])
        M, seq_len, window, eos = 64, 32, 16, 3
        rng = np.random.default_rng(seed)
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
        q_f, k_f, s_f = qk_np[:, :128].astype(np.float64), qk_np[:, 128:].astype(np.float64), sink_np.astype(np.float64)
        stats_ref = np.zeros((M, 4), dtype=np.float64)
        for row in range(M):
            s_sc = float(np.dot(q_f[row], s_f) * SCALE)
            scores, mscores, elig = [s_sc], [], 0
            start = max(row - row % seq_len, row - window)
            if ids_np[row] != eos:
                for key_i in range(start, row):
                    if seg_np[key_i] == seg_np[row] and ids_np[key_i] != eos:
                        elig += 1
                        e = float(np.dot(q_f[row], k_f[key_i]) * SCALE)
                        scores.append(e)
                        if ids_np[key_i] == tgt_np[row]:
                            mscores.append(e)
            mx = max(scores)
            lse = mx + math.log(sum(math.exp(v - mx) for v in scores))
            mlse = (max(mscores) + math.log(sum(math.exp(v - max(mscores)) for v in mscores))) if mscores else float("-inf")
            stats_ref[row] = [lse, mlse, s_sc, float(elig)]
        by_name = {a["name"]: a for a in man["arguments"]}
        kw = {
            "qk": _np_to_sleek_cuda(qk_np, "bf16"),
            "ids": _np_to_sleek_cuda(ids_np, "i64"),
            "targets": _np_to_sleek_cuda(tgt_np, "i64"),
            "segments": _np_to_sleek_cuda(seg_np, "i32"),
            "seq_len": seq_len, "window": window, "eos": eos,
        }
        if "sink" in by_name:
            kw["sink"] = _np_to_sleek_cuda(sink_np, "f32")
        if op.startswith("tiled_forward"):
            kw["stats"] = zeros((M, 4), dtype=_dt.float32, device="cuda")
            runner(**kw)
            _cuda.synchronize()
            got = _sleek_cuda_to_np(kw["stats"]).astype(np.float64)
            fin = np.isfinite(stats_ref)
            if not np.array_equal(np.isneginf(got), np.isneginf(stats_ref)):
                raise error_cls(f"windowed_pointer oracle -inf mask mismatch on {program}")
            err = float(np.max(np.abs(got[fin] - stats_ref[fin])))
            if not math.isfinite(err) or err > 2e-2:
                raise error_cls(f"windowed_pointer fwd oracle mismatch on {program}: max_err={err:.3e}")
        else:
            post_np = np.full((M, 2), 0.25, dtype=np.float32)
            kw["stats"] = _np_to_sleek_cuda(stats_ref.astype(np.float32), "f32")
            kw["post"] = _np_to_sleek_cuda(post_np, "f32")
            kw["dnorm"] = zeros((M, 256), dtype=_dt.float32, device="cuda")
            kw["inv_m"] = float(1.0 / M)
            if "part" in by_name:
                kw["part"] = zeros((M, 128), dtype=_dt.float32, device="cuda")
            runner(**kw)
            _cuda.synchronize()
            got = _sleek_cuda_to_np(kw["dnorm"])
            if not np.all(np.isfinite(got)):
                raise error_cls(f"windowed_pointer {op} produced non-finite dnorm on {program}")
            dq_ref = np.zeros((M, 128), dtype=np.float64)
            dk_ref = np.zeros((M, 128), dtype=np.float64)
            for row in range(M):
                if stats_ref[row, 3] <= 0.0:
                    continue
                lse, mlse, s_sc, _ = stats_ref[row]
                u, v = float(post_np[row, 0]), float(post_np[row, 1])
                start = max(row - row % seq_len, row - window)
                for key_i in range(start, row):
                    if seg_np[key_i] == seg_np[row] and ids_np[key_i] != eos:
                        e = float(np.dot(q_f[row], k_f[key_i]) * SCALE)
                        p_all = math.exp(e - lse)
                        p_mat = math.exp(e - mlse) if (ids_np[key_i] == tgt_np[row] and math.isfinite(mlse)) else 0.0
                        w_e = ((u + v) * p_all - u * p_mat) * (SCALE / M)
                        dq_ref[row] += w_e * k_f[key_i]
                        dk_ref[key_i] += w_e * q_f[row]
                p_sink = math.exp(s_sc - lse)
                w_s = ((u + v) * p_sink - v) * (SCALE / M)
                dq_ref[row] += w_s * s_f
            if op.startswith("tiled_query"):
                err = float(np.max(np.abs(got[:, :128].astype(np.float64) - dq_ref)))
                if err > 2e-2:
                    raise error_cls(f"windowed_pointer query oracle mismatch on {program}: max_err={err:.3e}")
            else:
                err = float(np.max(np.abs(got[:, 128:].astype(np.float64) - dk_ref)))
                if err > 2e-2:
                    raise error_cls(f"windowed_pointer key oracle mismatch on {program}: max_err={err:.3e}")
        return {
            "oracle": f"windowed_pointer_f64_oracle ({op}, M={M}, T={seq_len}, W={window})",
            "shapes": [[M, seq_len, window]],
            "seeds": [seed],
        }

    raise error_cls(
        f"sleek.dsl._verify.verify_one: {program} (family={family!r}) has no built-in GPU oracle and no check_fn was given"
    )
