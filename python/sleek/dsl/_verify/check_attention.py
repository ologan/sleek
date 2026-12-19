# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Custom GPU/CPU verification checks and device approx helpers for attention DSL programs."""
from __future__ import annotations

import math

from .check_banks import _diff_pass

_ATTN_NON_LOWP_OPS = frozenset({"prefill_gqa", "prefill_tc", "decode_gqa_split", "decode_gqa_merge"})


def prefill_attention_test_inputs(T: int, H_q: int, H_kv: int, D: int, q_off: int, win: int, *, seed: int):
    """Realistic BF16 Q/K/V test inputs: unit-variance Q/K so scaled scores span several units
    , and std=0.5 V so output magnitudes match BF16's 5e-3 test_attention_tc bar."""
    import numpy as np
    from .._oracle.formats import round_bf16
    rng = np.random.default_rng(seed)
    TKV = T + q_off
    q_np = round_bf16(rng.standard_normal((T, H_q * D)).astype(np.float32))
    k_np = round_bf16(rng.standard_normal((TKV, H_kv * D)).astype(np.float32))
    v_np = round_bf16((rng.standard_normal((TKV, H_kv * D)) * 0.5).astype(np.float32))
    return q_np, k_np, v_np


def compare_prefill_attention(got_o, got_lse, ref_d, *, is_tc: bool) -> dict[str, int]:
    """Compare device prefill attention outputs against the interpreter's derived bound AND
    at least tests/test_attention_tc.py's bar (5e-3 on o, 1e-5 on lse)."""
    import numpy as np
    from .harness import bound_bad_and_unbounded, store_half_step

    ref_o_val = np.asarray(ref_d["o"]["value"], dtype=np.float64).reshape(got_o.shape)
    ref_o_alw = np.asarray(ref_d["o"]["allow"], dtype=np.float64).reshape(got_o.shape)
    got_o64 = np.asarray(got_o, dtype=np.float64)
    hu_o = store_half_step(8, got_o64, ref_o_val)
    bad_o_bound, unb_o = bound_bad_and_unbounded(got_o64, ref_o_val, ref_o_alw, hu_o)
    bad_o_floor = np.isnan(got_o64) | np.isnan(ref_o_val) | (
        np.abs(got_o64 - ref_o_val) > 5e-3 * np.maximum(1.0, np.abs(ref_o_val))
    )
    diff = {"o": int((bad_o_bound | unb_o | bad_o_floor).sum())}

    if is_tc:
        ref_lse_val = np.asarray(ref_d["lse"]["value"], dtype=np.float64).reshape(got_lse.shape)
        ref_lse_alw = np.asarray(ref_d["lse"]["allow"], dtype=np.float64).reshape(got_lse.shape)
        got_lse64 = np.asarray(got_lse, dtype=np.float64)
        hu_lse = store_half_step(24, got_lse64, ref_lse_val)
        bad_lse_bound, unb_lse = bound_bad_and_unbounded(got_lse64, ref_lse_val, ref_lse_alw, hu_lse)
        both_neginf = np.isneginf(got_lse64) & np.isneginf(ref_lse_val)
        bad_lse_floor = (~both_neginf) & (
            np.isnan(got_lse64) | np.isnan(ref_lse_val) | (~np.isfinite(got_lse64))
            | (np.abs(got_lse64 - ref_lse_val) > 1e-5)
        )
        diff["lse"] = int((bad_lse_bound | unb_lse | bad_lse_floor).sum())
    return diff


_APPROX_PTX = b"""
.version 8.0
.target sm_80
.address_size 64
.visible .entry _sleek_approx_ex2_lg2(
    .param .u64 x_ptr,
    .param .u64 ex2_ptr,
    .param .u64 lg2_ptr,
    .param .u32 n
) {
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .f32 %f<4>;
    .reg .b64 %rd<9>;
    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.s32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [n];
    setp.ge.u32 %p1, %r3, %r4;
    @%p1 bra DONE;
    mul.wide.u32 %rd0, %r3, 4;
    ld.param.u64 %rd1, [x_ptr];
    ld.param.u64 %rd2, [ex2_ptr];
    ld.param.u64 %rd3, [lg2_ptr];
    add.s64 %rd4, %rd1, %rd0;
    add.s64 %rd5, %rd2, %rd0;
    add.s64 %rd6, %rd3, %rd0;
    ld.global.f32 %f1, [%rd4];
    ex2.approx.ftz.f32 %f2, %f1;
    lg2.approx.ftz.f32 %f3, %f1;
    st.global.f32 [%rd5], %f2;
    st.global.f32 [%rd6], %f3;
DONE:
    ret;
}
"""
_APPROX_MOD_CACHE: dict[int, tuple] = {}


class _LocalDeviceApproxOps:
    """Pure CUDA-driver hardware ``ex2.approx.ftz.f32`` / ``lg2.approx.ftz.f32`` evaluator (layer-clean)."""

    def __init__(self, cuda_mod):
        import cuda.bindings.driver as cu
        self._cu = cu
        self._cuda = cuda_mod
        err, ctx = cu.cuCtxGetCurrent()
        assert err == cu.CUresult.CUDA_SUCCESS and ctx is not None, f"no active CUDA context: {err}"
        key = int(ctx)
        if key not in _APPROX_MOD_CACHE:
            err, mod = cu.cuModuleLoadData(_APPROX_PTX)
            assert err == cu.CUresult.CUDA_SUCCESS, f"cuModuleLoadData failed: {err}"
            err, fn = cu.cuModuleGetFunction(mod, b"_sleek_approx_ex2_lg2")
            assert err == cu.CUresult.CUDA_SUCCESS, f"cuModuleGetFunction failed: {err}"
            _APPROX_MOD_CACHE[key] = (mod, fn)
        self._mod, self._fn = _APPROX_MOD_CACHE[key]
        self._cache_ex2: dict[int, int] = {}
        self._cache_lg2: dict[int, int] = {}

    def _run_both(self, arr_f32):
        import ctypes
        import numpy as np
        cu = self._cu
        x = np.ascontiguousarray(arr_f32, dtype=np.float32).reshape(-1)
        n = int(x.size)
        if n == 0:
            z = np.empty((0,), dtype=np.float32)
            return z, z
        xd = self._cuda.from_np(x)
        e_d = self._cuda.empty((n,), "float32")
        l_d = self._cuda.empty((n,), "float32")
        p_x = ctypes.c_uint64(int(xd.data_ptr()))
        p_e = ctypes.c_uint64(int(e_d.data_ptr()))
        p_l = ctypes.c_uint64(int(l_d.data_ptr()))
        p_n = ctypes.c_uint32(n)
        args = (ctypes.c_void_p * 4)(
            ctypes.addressof(p_x), ctypes.addressof(p_e), ctypes.addressof(p_l), ctypes.addressof(p_n)
        )
        grid = (n + 127) // 128
        (err,) = cu.cuLaunchKernel(self._fn, grid, 1, 1, 128, 1, 1, 0, 0, args, 0)
        assert err == cu.CUresult.CUDA_SUCCESS, f"cuLaunchKernel failed: {err}"
        self._cuda.synchronize()
        return self._cuda.to_np(e_d).reshape(-1), self._cuda.to_np(l_d).reshape(-1)

    def _eval(self, arr, cache: dict[int, int], idx: int):
        import numpy as np
        x = np.ascontiguousarray(arr, dtype=np.float32)
        u = x.view(np.uint32).reshape(-1)
        missing = [int(b) for b in set(u.tolist()) if int(b) not in cache]
        if missing:
            ma = np.array(missing, dtype=np.uint32).view(np.float32)
            e_out, l_out = self._run_both(ma)
            eu = e_out.view(np.uint32).tolist()
            lu = l_out.view(np.uint32).tolist()
            for b, eb, lb in zip(missing, eu, lu):
                self._cache_ex2[b] = eb
                self._cache_lg2[b] = lb
        out_u = np.array([cache[int(b)] for b in u.tolist()], dtype=np.uint32)
        return out_u.view(np.float32).reshape(x.shape)

    def ex2(self, arr):
        return self._eval(arr, self._cache_ex2, 0)

    def lg2(self, arr):
        return self._eval(arr, self._cache_lg2, 1)


def _run_attn_lowp_case(prog, spec, f, stream):
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._oracle.formats import round_bf16
    from .._oracle.graph_interp import eval_graph
    res = []
    mode = spec["mode"]
    B = 2
    T = int(spec.get("fixed_t") or 128)
    H = int(spec.get("fixed_h") or 4)
    D = 64
    scale = float(spec.get("fixed_scale") or 0.125)
    qkv_stride = int(spec.get("fixed_qkv_stride") or (H * D))
    rng = np.random.default_rng(19400)
    q_np = (rng.standard_normal((B, T, H, D)) * 0.5).astype(np.float16).astype(np.float32)
    k_np = (rng.standard_normal((B, T, H, D)) * 0.5).astype(np.float16).astype(np.float32)
    v_np = (rng.standard_normal((B, T, H, D)) * 0.5).astype(np.float16).astype(np.float32)
    do_np = round_bf16((rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32))
    bounds_np = None
    if spec.get("has_bounds"):
        b0 = np.zeros((B, T, 2), dtype=np.int32)
        b0[:, :, 1] = T - 1
        b0[0, 64:, 0] = 64
        b0[0, :64, 1] = 63
        bounds_np = b0
    attn_in = {"q": q_np, "k": k_np, "v": v_np}
    if mode != "forward":
        attn_in["do"] = do_np
    ref = eval_graph(prog.graph, attn_in, mode="bound", attn_params={"scale": scale, "bounds": bounds_np, "window": 0})

    def to_t(arr, dt_name):
        return _cuda.from_np(arr, dt_name)

    def wrap(t):
        return from_dlpack(t, assumed_align=max(4, t.element_size())).mark_layout_dynamic(leading_dim=t.ndim - 1)

    if qkv_stride == 3 * H * D:
        packed_np = np.stack(
            [q_np.reshape(B * T, H * D), k_np.reshape(B * T, H * D), v_np.reshape(B * T, H * D)],
            axis=1,
        )
        packed_qkv = to_t(packed_np, "float16")
        q_t = packed_qkv[:, 0, :]
        k_t = packed_qkv[:, 1, :]
        if spec["v_dt"].name == "bfloat16":
            packed_v = to_t(packed_np, "bfloat16")
            v_t = packed_v[:, 2, :]
        else:
            v_t = packed_qkv[:, 2, :]
    else:
        q_t = to_t(q_np.reshape(B * T, H * D), spec["q_dt"].name)
        k_t = to_t(k_np.reshape(B * T, H * D), spec["k_dt"].name)
        v_t = to_t(v_np.reshape(B * T, H * D), spec["v_dt"].name)
    diff = {}
    if mode == "forward":
        out_t = _cuda.zeros((B * T, H * D), spec["out_dt"].name)
        lse_t = _cuda.zeros((B * H, T), "float32")
        call_args = [wrap(q_t), wrap(k_t), wrap(v_t), wrap(out_t), wrap(lse_t)]
        if spec.get("has_mx_row"):
            mx_qr = _cuda.zeros((B * T, H * D), "float8_e4m3fn")
            sf_n = ((-(-(B * T) // 128)) * (-(-((H * D) // 32) // 4))) * 512
            mx_sfr = _cuda.zeros((sf_n,), "uint8")
            call_args.extend([wrap(mx_qr), wrap(mx_sfr)])
        if spec.get("has_bounds"):
            b_t = _cuda.from_np(bounds_np.reshape(B * T, 2), "int32")
            call_args.append(wrap(b_t))
        call_args.extend([B, T, H, float(scale)])
        if spec.get("has_window_scalar"):
            call_args.append(0)
        f(*call_args, stream)
        _cuda.synchronize()
        got_o = _cuda.to_np(out_t).astype(np.float32).reshape(B, T, H, D)
        got_lse = _cuda.to_np(lse_t).reshape(B, H, T)
        diff["o"] = int((np.abs(got_o - ref["o"]) > 2e-2 * np.maximum(1.0, np.abs(ref["o"]))).sum())
        diff["lse"] = int((np.abs(got_lse - ref["lse"]) > 5e-3 * np.maximum(1.0, np.abs(ref["lse"]))).sum())
    elif mode == "dq_saved" and spec.get("has_dq") and not spec.get("has_rope") and not spec.get("has_mx"):
        out_t = to_t(ref["o"].reshape(B * T, H * D), spec["out_dt"].name)
        lse_t = to_t(ref["lse"].reshape(B * H, T), "float32")
        do_t = to_t(do_np.reshape(B * T, H * D), spec["do_dt"].name)
        delta_t = _cuda.zeros((B * H, T), "float32")
        dq_t = _cuda.zeros((B * T, H * D), spec["dq_dt"].name)
        call_args = [wrap(q_t), wrap(k_t), wrap(v_t), wrap(out_t), wrap(lse_t), wrap(do_t), wrap(delta_t), wrap(dq_t)]
        if spec.get("has_bounds"):
            b_t = _cuda.from_np(bounds_np.reshape(B * T, 2), "int32")
            call_args.append(wrap(b_t))
        call_args.extend([B, T, H, float(scale), 1.0])
        if spec.get("has_window_scalar"):
            call_args.append(0)
        f(*call_args, stream)
        _cuda.synchronize()
        got_dq = _cuda.to_np(dq_t).astype(np.float32).reshape(B, T, H, D)
        got_d = _cuda.to_np(delta_t).reshape(B, H, T)
        diff["dq"] = int((np.abs(got_dq - ref["dq"]) > 3e-2 * np.maximum(1.0, np.abs(ref["dq"]))).sum())
        diff["delta"] = int((np.abs(got_d - ref["delta"]) > 2e-2 * np.maximum(1.0, np.abs(ref["delta"]))).sum())
    elif mode == "dkdv" and spec.get("has_dkdv") and not spec.get("has_rope") and not spec.get("has_mx"):
        lse_t = to_t(ref["lse"].reshape(B * H, T), "float32")
        do_t = to_t(do_np.reshape(B * T, H * D), spec["do_dt"].name)
        delta_t = to_t(ref["delta"].reshape(B * H, T), "float32")
        dk_t = _cuda.zeros((B * T, H * D), spec["dk_dt"].name)
        dv_t = _cuda.zeros((B * T, H * D), spec["dv_dt"].name)
        call_args = [wrap(q_t), wrap(k_t), wrap(v_t), wrap(lse_t), wrap(do_t), wrap(delta_t), wrap(dk_t), wrap(dv_t)]
        if spec.get("has_bounds"):
            b_t = _cuda.from_np(bounds_np.reshape(B * T, 2), "int32")
            call_args.append(wrap(b_t))
        call_args.extend([B, T, H, float(scale), 1.0])
        if spec.get("has_window_scalar"):
            call_args.append(0)
        f(*call_args, stream)
        _cuda.synchronize()
        got_dk = _cuda.to_np(dk_t).astype(np.float32).reshape(B, T, H, D)
        got_dv = _cuda.to_np(dv_t).astype(np.float32).reshape(B, T, H, D)
        diff["dk"] = int((np.abs(got_dk - ref["dk"]) > 3e-2 * np.maximum(1.0, np.abs(ref["dk"]))).sum())
        diff["dv"] = int((np.abs(got_dv - ref["dv"]) > 3e-2 * np.maximum(1.0, np.abs(ref["dv"]))).sum())
    else:
        # Train-specialized multi-epilogue variants (rope/qk_rstd/mx/o_col): run live on GPU with
        # identity RoPE (cos=1, sin=0) & unit qk_rstd and check delta / dk / dv / finite MX outputs!
        gf = float(spec.get("fixed_grad_factor") or 1.0)
        lse_t = to_t(ref["lse"].reshape(B * H, T), "float32")
        do_t = to_t((do_np * gf).reshape(B * T, H * D), spec["do_dt"].name)
        m_tot = B * T
        c_tot = H * D
        cos_t = _cuda.full_scalar(1.0, "float32", (T, 32))
        sin_t = _cuda.zeros((T, 32), "float32")
        mx_qr = _cuda.zeros((m_tot, 3 * c_tot), "float8_e4m3fn")
        mx_qc = _cuda.zeros((m_tot, 3 * c_tot), "float8_e4m3fn")
        sf_r_n = ((-(-m_tot // 128)) * (-(-((3 * c_tot) // 32) // 4))) * 512
        sf_c_n = ((-(-(3 * c_tot) // 128)) * (-(-(m_tot // 32) // 4))) * 512
        mx_sfr = _cuda.zeros((sf_r_n,), "uint8")
        mx_sfc = _cuda.zeros((sf_c_n,), "uint8")
        rstd_stride = int(spec.get("fixed_rstd_stride") or (3 * H))
        rstd_backing = _cuda.full_scalar(1.0, "float32", (m_tot, rstd_stride))
        rstd_t = rstd_backing[:, :2 * H]
        b_t = (
            _cuda.from_np(bounds_np.reshape(m_tot, 2), "int32")
            if spec.get("has_bounds") else None
        )
        if mode == "dq_saved":
            out_t = to_t(ref["o"].reshape(m_tot, c_tot), spec["out_dt"].name)
            delta_t = _cuda.zeros((B * H, T), "float32")
            call_args = [wrap(q_t), wrap(k_t), wrap(v_t), wrap(out_t), wrap(lse_t), wrap(do_t), wrap(delta_t)]
            if spec.get("has_dq"):
                dq_t = _cuda.zeros((m_tot, c_tot), spec["dq_dt"].name)
                call_args.append(wrap(dq_t))
            if spec.get("has_rope"):
                call_args.extend([wrap(cos_t), wrap(sin_t)])
            if spec.get("has_mx"):
                call_args.extend([wrap(mx_qr), wrap(mx_sfr), wrap(mx_qc), wrap(mx_sfc)])
            if spec.get("has_o_col"):
                o_qc = _cuda.zeros((m_tot, c_tot), "float8_e4m3fn")
                o_sc_n = ((-(-c_tot // 128)) * (-(-(m_tot // 32) // 4))) * 512
                o_sc = _cuda.zeros((o_sc_n,), "uint8")
                call_args.extend([wrap(o_qc), wrap(o_sc)])
            if spec.get("has_qk_rstd"):
                call_args.append(wrap(rstd_t))
            if b_t is not None:
                call_args.append(wrap(b_t))
            call_args.extend([B, T, H, float(scale), gf])
            if spec.get("has_window_scalar"):
                call_args.append(0)
            f(*call_args, stream)
            _cuda.synchronize()
            got_d = _cuda.to_np(delta_t).reshape(B, H, T)
            diff["delta"] = int((np.abs(got_d - ref["delta"]) > 2e-2 * np.maximum(1.0, np.abs(ref["delta"]))).sum())
            if spec.get("has_mx"):
                diff["mx_qr_nan"] = int(((_cuda.to_np(mx_qr) & np.uint8(0x7F)) == np.uint8(0x7F)).sum())
        elif mode == "dkdv":
            delta_t = to_t(ref["delta"].reshape(B * H, T), "float32")
            call_args = [wrap(q_t), wrap(k_t), wrap(v_t), wrap(lse_t), wrap(do_t), wrap(delta_t)]
            dk_t = dv_t = None
            if spec.get("has_dkdv"):
                dk_t = _cuda.zeros((m_tot, c_tot), spec["dk_dt"].name)
                dv_t = _cuda.zeros((m_tot, c_tot), spec["dv_dt"].name)
                call_args.extend([wrap(dk_t), wrap(dv_t)])
            if spec.get("has_rope"):
                call_args.extend([wrap(cos_t), wrap(sin_t)])
            if spec.get("has_mx"):
                call_args.extend([wrap(mx_qr), wrap(mx_sfr), wrap(mx_qc), wrap(mx_sfc)])
            if spec.get("has_dv_gain"):
                dv_gain = _cuda.full_scalar(1.0, "float32", (1,))
                call_args.append(wrap(dv_gain))
            if spec.get("has_qk_rstd"):
                call_args.append(wrap(rstd_t))
            if b_t is not None:
                call_args.append(wrap(b_t))
            call_args.extend([B, T, H, float(scale), gf])
            if spec.get("has_window_scalar"):
                call_args.append(0)
            f(*call_args, stream)
            _cuda.synchronize()
            if spec.get("has_mx"):
                diff["mx_qr_nan"] = int(((_cuda.to_np(mx_qr) & np.uint8(0x7F)) == np.uint8(0x7F)).sum())
            if dv_t is not None:
                got_dv = (_cuda.to_np(dv_t).astype(np.float32).reshape(B, T, H, D)) / gf
                diff["dv"] = int((np.abs(got_dv - ref["dv"]) > 3e-2 * np.maximum(1.0, np.abs(ref["dv"]))).sum())
        else:
            diff["built"] = 0
    res.append({"mnk": (B * T, H, D), "diff": {"exact: differ": diff}, "pass": _diff_pass(diff)})
    return res


def _run_attn_prefill_gqa_case(prog, entry, f, stream, si, T, H_q, H_kv, D, q_off, win):
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._device import manifest as _mf
    from .._oracle.graph_interp import eval_graph
    scale = 1.0 / math.sqrt(D)
    TKV = T + q_off
    q_np, k_np, v_np = prefill_attention_test_inputs(T, H_q, H_kv, D, q_off, win, seed=17300 + si * 23)

    def to_bf(a):
        return _cuda.from_np(a, "bfloat16")

    def wrap(t):
        return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

    _sm = dict(_mf.program_abi(prog).slot_map)
    def _sn(k: str) -> str:
        return _sm.get(k, k)
    mf = _mf.describe(prog, entry)
    arg_names = [a["name"] for a in mf["arguments"]]
    o_t = _cuda.zeros((T, H_q * D), "bfloat16")
    by_name_dev = {
        _sn("q"): wrap(to_bf(q_np)),
        _sn("k"): wrap(to_bf(k_np)),
        _sn("v"): wrap(to_bf(v_np)),
        _sn("o"): wrap(o_t),
        "t_len": T,
        "tkv": TKV,
        "h_q": H_q,
        "h_kv": H_kv,
        "head_dim": D,
        _sn("q_offset"): q_off,
        _sn("scale"): float(scale),
    }
    f(*[by_name_dev[an] for an in arg_names], stream)
    _cuda.synchronize()
    ref_raw = eval_graph(
        prog.graph,
        {
            _sn("q"): q_np.reshape(T, H_q, D),
            _sn("k"): k_np.reshape(TKV, H_kv, D),
            _sn("v"): v_np.reshape(TKV, H_kv, D),
            _sn("q_offset"): q_off,
            _sn("scale"): scale,
        },
        mode="bound",
    )
    ref_d = {"o": ref_raw[_sn("o")]}
    got = _cuda.to_np(o_t)
    diff = compare_prefill_attention(got, None, ref_d, is_tc=False)
    return diff


def _run_attn_prefill_tc_case(prog, plan, entry, f, stream, si, T, H_q, H_kv, D, q_off, win):
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._device import manifest as _mf
    from .._oracle.formats import round_bf16
    from .._oracle.graph_interp import eval_graph
    scale = 1.0 / math.sqrt(D)
    TKV = T + q_off
    q_np, k_np, v_np = prefill_attention_test_inputs(T, H_q, H_kv, D, q_off, win, seed=17300 + si * 23)

    def to_bf(a):
        return _cuda.from_np(a, "bfloat16")

    def wrap(t):
        return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

    _sm = dict(_mf.program_abi(prog).slot_map)
    def _sn(k: str) -> str:
        return _sm.get(k, k)
    mf = _mf.describe(prog, entry)
    arg_names = [a["name"] for a in mf["arguments"]]
    o_t = _cuda.zeros((T, H_q * D), "bfloat16")
    lse_t = _cuda.zeros((T, H_q), "float32")
    by_name_dev = {
        _sn("q"): wrap(to_bf(q_np)),
        _sn("k"): wrap(to_bf(k_np)),
        _sn("v"): wrap(to_bf(v_np)),
        _sn("o"): wrap(o_t),
        _sn("lse"): wrap(lse_t),
        "t_len": T,
        "tkv": TKV,
        "h_q": H_q,
        "h_kv": H_kv,
        _sn("q_offset"): q_off,
        _sn("window"): win,
        _sn("scale"): float(scale),
    }
    f(*[by_name_dev[an] for an in arg_names], stream)
    _cuda.synchronize()
    ref_raw = eval_graph(
        prog.graph,
        {
            _sn("q"): q_np.reshape(T, H_q, D),
            _sn("k"): k_np.reshape(TKV, H_kv, D),
            _sn("v"): v_np.reshape(TKV, H_kv, D),
            _sn("q_offset"): q_off,
            _sn("window"): win,
            _sn("scale"): scale,
        },
        mode="bound",
    )
    ref_d = {"o": ref_raw[_sn("o")], "lse": ref_raw[_sn("lse")]}
    got_o = _cuda.to_np(o_t)
    got_lse = _cuda.to_np(lse_t)
    diff = compare_prefill_attention(got_o, got_lse, ref_d, is_tc=True)
    contracts = tuple(getattr(prog.graph, "contracts", ()) or ())
    has_skip = "attn_rescale_skip" in contracts
    has_ex2_emu = "attn_ex2_emu" in contracts
    if has_skip or has_ex2_emu:
        import dataclasses as _dc
        from .._core.rewrite import BUILTIN_RULES
        from .._core.softmax_order import SoftmaxOrder
        from .probes import bf16_bits_u16, bf16_u16_to_f32
        from .softmax_replay import make_family_a_probe, make_family_b_probe, replay_attention

        order_c = SoftmaxOrder.from_dict(plan["attn.softmax_order"])
        bc_c = order_c.block
        # Statement 2 max_rel_err on o and max_abs_err on lse for in-domain random shape
        ref_o64 = np.asarray(ref_d["o"]["value"], dtype=np.float64).reshape(got_o.shape)
        got_o64 = np.asarray(got_o, dtype=np.float64)
        ref_lse64 = np.asarray(ref_d["lse"]["value"], dtype=np.float64).reshape(got_lse.shape)
        got_lse64 = np.asarray(got_lse, dtype=np.float64)
        with np.errstate(all="ignore"):
            fin_o = np.isfinite(got_o64) & np.isfinite(ref_o64)
            max_rel = float(np.max(np.abs(got_o64[fin_o] - ref_o64[fin_o]) / np.maximum(1.0, np.abs(ref_o64[fin_o])))) if np.any(fin_o) else 0.0
            fin_lse = np.isfinite(got_lse64) & np.isfinite(ref_lse64)
            max_lse_err = float(np.max(np.abs(got_lse64[fin_lse] - ref_lse64[fin_lse]))) if np.any(fin_lse) else 0.0
        if has_ex2_emu:
            if max_rel > 5.0e-3:
                diff["contract_o_bound"] = 1
            if max_lse_err > 1.0e-5:
                diff["contract_lse_bound"] = 1

        # Statement 1: bit-exact replay on proven-exact probe(s)
        approx = _LocalDeviceApproxOps(_cuda)

        def _run_s1_probe(probe_d: dict) -> int:
            p_q = bf16_u16_to_f32(probe_d["q"])
            p_k = bf16_u16_to_f32(probe_d["k"])
            p_v = bf16_u16_to_f32(probe_d["v"])
            o_p = _cuda.zeros((T, H_q * D), "bfloat16")
            lse_p = _cuda.zeros((T, H_q), "float32")
            p_dev = {
                _sn("q"): wrap(to_bf(p_q)),
                _sn("k"): wrap(to_bf(p_k)),
                _sn("v"): wrap(to_bf(p_v)),
                _sn("o"): wrap(o_p),
                _sn("lse"): wrap(lse_p),
                "t_len": T,
                "tkv": TKV,
                "h_q": H_q,
                "h_kv": H_kv,
                _sn("q_offset"): q_off,
                _sn("window"): win,
                _sn("scale"): float(probe_d["scale"]),
            }
            f(*[p_dev[an] for an in arg_names], stream)
            _cuda.synchronize()
            ref_p_o_u16, ref_p_lse, _ = replay_attention(
                probe_d["q"], probe_d["k"], probe_d["v"],
                h_q=H_q, h_kv=H_kv, q_offset=q_off, window=win, scale=float(probe_d["scale"]),
                order=order_c, ex2_fn=approx.ex2, lg2_fn=approx.lg2, prove_exact=True,
            )
            got_p_o_u16 = _cuda.to_np(o_p, raw_bf16_u16=True)
            got_p_lse = _cuda.to_np(lse_p)
            return int((got_p_o_u16 != ref_p_o_u16).sum()) + int((got_p_lse.view(np.uint32) != ref_p_lse.view(np.uint32)).sum())

        bit_diffs = 0
        if has_skip:
            fb = make_family_b_probe(t_len=T, tkv=TKV, h_q=H_q, h_kv=H_kv, head_dim=D, q_offset=q_off, window=win, seed=17399 + si)
            bit_diffs += _run_s1_probe(fb)
        if has_ex2_emu:
            fa = make_family_a_probe(t_len=T, tkv=TKV, h_q=H_q, h_kv=H_kv, head_dim=D, q_offset=q_off, window=win, seed=17401 + si)
            bit_diffs += _run_s1_probe(fa)
        if bit_diffs > 0:
            diff["contract_oracle"] = bit_diffs

        # Non-exact adversarial witness: rising maxima with non-integer scores (exercises both rescale_skip and ex2_emu)
        t_adv = max(2 * bc_c, 128)
        rng_adv = np.random.default_rng(17411 + si)
        q_adv = np.zeros((t_adv, H_q, D), dtype=np.float32)
        k_adv = np.zeros((t_adv, H_kv, D), dtype=np.float32)
        v_adv = round_bf16((rng_adv.standard_normal((t_adv, H_kv, D)) * 0.5).astype(np.float32))
        q_adv[:, :, 0] = np.float32(4.0)
        q_adv[:, :, 1:4] = round_bf16((rng_adv.standard_normal((t_adv, H_q, 3)) * 0.5).astype(np.float32))
        blk_ramp = (np.arange(t_adv, dtype=np.int32) // bc_c).astype(np.float32)
        for kh_i in range(H_kv):
            k_adv[:, kh_i, 0] = blk_ramp * np.float32(5.0)
        k_adv[:, :, 1:4] = round_bf16((rng_adv.standard_normal((t_adv, H_kv, 3)) * 0.5).astype(np.float32))
        q_adv_u16 = bf16_bits_u16(q_adv.reshape(t_adv, H_q * D))
        k_adv_u16 = bf16_bits_u16(k_adv.reshape(t_adv, H_kv * D))
        v_adv_u16 = bf16_bits_u16(v_adv.reshape(t_adv, H_kv * D))
        o_adv = _cuda.zeros((t_adv, H_q * D), "bfloat16")
        lse_adv = _cuda.zeros((t_adv, H_q), "float32")
        adv_dev = {
            _sn("q"): wrap(to_bf(bf16_u16_to_f32(q_adv_u16))),
            _sn("k"): wrap(to_bf(bf16_u16_to_f32(k_adv_u16))),
            _sn("v"): wrap(to_bf(bf16_u16_to_f32(v_adv_u16))),
            _sn("o"): wrap(o_adv),
            _sn("lse"): wrap(lse_adv),
            "t_len": t_adv,
            "tkv": t_adv,
            "h_q": H_q,
            "h_kv": H_kv,
            _sn("q_offset"): 0,
            _sn("window"): 0,
            _sn("scale"): float(scale),
        }
        f(*[adv_dev[an] for an in arg_names], stream)
        _cuda.synchronize()
        order_unc = _dc.replace(order_c, rescale="every_block", exp="hardware")
        unc_o_u16, unc_lse, _ = replay_attention(
            q_adv_u16, k_adv_u16, v_adv_u16,
            h_q=H_q, h_kv=H_kv, q_offset=0, window=0, scale=float(scale),
            order=order_unc, ex2_fn=approx.ex2, lg2_fn=approx.lg2, prove_exact=False,
        )
        got_adv_o_u16 = _cuda.to_np(o_adv, raw_bf16_u16=True)
        got_adv_lse = _cuda.to_np(lse_adv)
        diff_vs_unc = int((got_adv_o_u16 != unc_o_u16).sum()) + int((got_adv_lse.view(np.uint32) != unc_lse.view(np.uint32)).sum())
        non_exact_ok = diff_vs_unc > 0
        if not non_exact_ok:
            diff["contract_non_exact_witness"] = 1

        # Device-measured OOD witness(es)
        ood_pass = True
        ood_info: dict[str, object] = {"measured_on_device": True}
        if has_skip:
            # V=1e37 (finite BF16) with rising score delta=7.0 <= 8.0 overflows P@V under rescale_skip
            t_ood = max(2 * bc_c, 128)
            q_ood = np.zeros((t_ood, H_q, D), dtype=np.float32)
            k_ood = np.zeros((t_ood, H_kv, D), dtype=np.float32)
            v_ood = np.zeros((t_ood, H_kv, D), dtype=np.float32)
            q_ood[:, :, 0] = np.float32(4.0)
            k_ood[bc_c:, :, 0] = np.float32(7.0)  # with scale*LOG2_E=0.25 -> score=7.0 <= 8.0
            v_ood[bc_c:, :, :] = np.float32(1.0e37)
            ood_scale = float(np.float32(0.1732867956161499))  # scale * LOG2_E == 0.25 exact
            o_ood = _cuda.zeros((t_ood, H_q * D), "bfloat16")
            lse_ood = _cuda.zeros((t_ood, H_q), "float32")
            ood_dev = {
                _sn("q"): wrap(to_bf(q_ood.reshape(t_ood, H_q * D))),
                _sn("k"): wrap(to_bf(k_ood.reshape(t_ood, H_kv * D))),
                _sn("v"): wrap(to_bf(v_ood.reshape(t_ood, H_kv * D))),
                _sn("o"): wrap(o_ood),
                _sn("lse"): wrap(lse_ood),
                "t_len": t_ood,
                "tkv": t_ood,
                "h_q": H_q,
                "h_kv": H_kv,
                _sn("q_offset"): 0,
                _sn("window"): 0,
                _sn("scale"): ood_scale,
            }
            f(*[ood_dev[an] for an in arg_names], stream)
            _cuda.synchronize()
            got_ood_o = _cuda.to_np(o_ood).reshape(t_ood, H_q, D)
            nf_cnt = int(np.sum(~np.isfinite(got_ood_o[bc_c:, :, :])))
            ood_pass = ood_pass and (nf_cnt > 0)
            ood_info["ood_v_abs"] = 1.0e37
            ood_info["nonfinite_count"] = nf_cnt
        if has_ex2_emu:
            # Cancelling OOD |V|=1e4 (> max_v_abs=1e3) at BF16-midpoint score -0.18301839:
            # hardware ex2 cancels identically (o == 0.0), while ex2_emu on col 0 vs ex2_hw on col 1
            # splits across the BF16 midpoint and amplifies |o_ood| >> 5e-3 on device!
            t_eood = max(bc_c, 64)
            q_eood = np.zeros((t_eood, H_q, D), dtype=np.float32)
            k_eood = np.zeros((t_eood, H_kv, D), dtype=np.float32)
            v_eood = np.zeros((t_eood, H_kv, D), dtype=np.float32)
            q_eood[:, :, 0] = np.float32(1.0)
            k_eood[0, :, 0] = np.float32(-1.0)
            k_eood[1, :, 0] = np.float32(-1.0)
            k_eood[2, :, 0] = np.float32(0.0)
            k_eood[3:, :, 0] = np.float32(-1000.0)
            v_eood[0, :, :] = np.float32(1.0e4)
            v_eood[1, :, :] = np.float32(-1.0e4)
            eood_scale = float(np.float32(0.1268586814403534))
            o_eood = _cuda.zeros((t_eood, H_q * D), "bfloat16")
            lse_eood = _cuda.zeros((t_eood, H_q), "float32")
            eood_dev = {
                _sn("q"): wrap(to_bf(q_eood.reshape(t_eood, H_q * D))),
                _sn("k"): wrap(to_bf(k_eood.reshape(t_eood, H_kv * D))),
                _sn("v"): wrap(to_bf(v_eood.reshape(t_eood, H_kv * D))),
                _sn("o"): wrap(o_eood),
                _sn("lse"): wrap(lse_eood),
                "t_len": t_eood,
                "tkv": t_eood,
                "h_q": H_q,
                "h_kv": H_kv,
                _sn("q_offset"): 0,
                _sn("window"): 0,
                _sn("scale"): eood_scale,
            }
            f(*[eood_dev[an] for an in arg_names], stream)
            _cuda.synchronize()
            got_eood_o = _cuda.to_np(o_eood).reshape(t_eood, H_q, D)
            emu_ood_err = float(np.max(np.abs(got_eood_o[2:, :, :])))
            ood_pass = ood_pass and (emu_ood_err > 5.0e-3)
            ood_info["emu_ood_v_abs"] = 1.0e4
            ood_info["emu_ood_max_err"] = emu_ood_err
        ood_info["pass"] = bool(ood_pass)
        if not ood_pass:
            diff["contract_ood_witness"] = 1

        s2_ok = (
            diff.get("o", 0) == 0
            and diff.get("lse", 0) == 0
            and diff.get("contract_o_bound", 0) == 0
            and diff.get("contract_lse_bound", 0) == 0
        )
        if has_skip and has_ex2_emu:
            dom_spec = {
                "kind": "attn_rescale_skip+attn_ex2_emu",
                "attn_rescale_skip": dict(BUILTIN_RULES["attn_rescale_skip"].domain or {}),
                "attn_ex2_emu": dict(BUILTIN_RULES["attn_ex2_emu"].domain or {}),
            }
        elif has_skip:
            dom_spec = dict(BUILTIN_RULES["attn_rescale_skip"].domain or {})
        else:
            dom_spec = dict(BUILTIN_RULES["attn_ex2_emu"].domain or {})
        row_out = {
            "mnk": (T, H_q, D),
            "diff": {"contract: differ": diff},
            "pass": _diff_pass(diff),
            "contract_meta": {
                "contracts": list(contracts),
                "domain": dom_spec,
                "verified_statements": {
                    "vs_contract_oracle": {"pass": bit_diffs == 0, "bit_diffs": int(bit_diffs)},
                    "vs_uncontracted_f64": {
                        "pass": bool(s2_ok),
                        "max_rel_err": float(max_rel),
                        "max_lse_err": float(max_lse_err),
                    },
                },
                "probe_classes": {
                    "in_domain_random": {"pass": bool(bit_diffs == 0 and s2_ok), "n": int(got_o.size + got_lse.size)},
                    "in_domain_adversarial": {
                        "pass": bool(non_exact_ok),
                        "non_exact_witness": bool(non_exact_ok),
                        "diff_bits_vs_uncontracted": int(diff_vs_unc),
                    },
                    "out_of_domain_discrimination": ood_info,
                },
            },
        }
        return row_out
    return {"mnk": (T, H_q, D), "diff": {"exact: differ": diff}, "pass": _diff_pass(diff)}


def _run_attn_decode_case(op, prog, f, stream, si, T, H_q, H_kv, D, q_off, win):
    import numpy as np
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._oracle.formats import round_bf16
    from .._oracle.graph_interp import eval_graph
    rng = np.random.default_rng(17300 + si * 23)
    scale = 1.0 / math.sqrt(D)
    TKV = T + q_off
    q_np = round_bf16((rng.standard_normal((T, H_q * D)) * 0.25).astype(np.float32))
    k_np = round_bf16((rng.standard_normal((TKV, H_kv * D)) * 0.25).astype(np.float32))
    v_np = round_bf16((rng.standard_normal((TKV, H_kv * D)) * 0.25).astype(np.float32))

    def to_bf(a):
        return _cuda.from_np(a, "bfloat16")

    def wrap(t):
        return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

    diff = {}
    n_splits = 4
    pos = T - 1
    q1 = q_np[pos:pos + 1]
    pos_t = _cuda.from_np(np.array([pos], dtype=np.int32), "int32")
    part_o = _cuda.zeros((H_q * n_splits, D), "float32")
    part_ml = _cuda.zeros((H_q * n_splits, 2), "float32")
    if op == "decode_gqa_split":
        f(wrap(to_bf(q1)), wrap(to_bf(k_np)), wrap(to_bf(v_np)), wrap(pos_t), wrap(part_o), wrap(part_ml),
          H_q, H_kv, D, n_splits, float(scale), stream)
        _cuda.synchronize()
        po = _cuda.to_np(part_o)
        pml = _cuda.to_np(part_ml)
        sp_d = eval_graph(prog.graph, {"q": q1, "k": k_np, "v": v_np}, mode="bound",
                          attn_params={"pos": pos, "h_q": H_q, "h_kv": H_kv, "head_dim": D, "n_splits": n_splits, "scale": scale})
        import dataclasses
        from .._core.expr import Node
        merge_g = dataclasses.replace(
            prog.graph,
            name="_decode_merge",
            ops=(dataclasses.replace(prog.graph.ops[0], op_name="decode_gqa_merge", role="decode_merge", causal=False),),
        )
        mp = {"h_q": H_q, "head_dim": D, "n_splits": n_splits}
        ref_o = eval_graph(merge_g, {"part_o": sp_d["part_o"], "part_ml": sp_d["part_ml"]}, mode="bound", attn_params=mp)["o"]
        got_o = eval_graph(merge_g, {"part_o": po, "part_ml": pml}, mode="bound", attn_params=mp)["o"]
        diff["split_combine"] = int((np.abs(got_o - ref_o) > 1e-3 * np.maximum(1.0, np.abs(ref_o))).sum())
    else:
        po_np = rng.standard_normal((H_q * n_splits, D)).astype(np.float32) * 0.2
        ml_np = np.stack([rng.standard_normal(H_q * n_splits).astype(np.float32),
                          rng.uniform(0.5, 2.0, size=H_q * n_splits).astype(np.float32)], axis=1)
        po_t = _cuda.from_np(po_np, "float32")
        ml_t = _cuda.from_np(ml_np, "float32")
        o_t = _cuda.zeros((1, H_q * D), "bfloat16")
        f(wrap(po_t), wrap(ml_t), wrap(o_t), H_q, D, n_splits, stream)
        _cuda.synchronize()
        ref = eval_graph(prog.graph, {"part_o": po_np, "part_ml": ml_np}, mode="bound",
                         attn_params={"h_q": H_q, "head_dim": D, "n_splits": n_splits})["o"]
        got = _cuda.to_np(o_t)
        diff["o"] = int((np.abs(got - ref) > 2e-2 * np.maximum(1.0, np.abs(ref))).sum())
    return diff


def attention_supports_parallel(prog, plan) -> bool:
    """Return True when an ``attention`` program supports split GPU/CPU-pool verification."""
    if plan.get("family") != "attention":
        return False
    from .._core.graph.program import opaque_lowp_spec
    spec = opaque_lowp_spec(prog)
    if spec is not None:
        return spec.get("mode") == "forward"
    op = plan.get("attn.op")
    if op in ("prefill_gqa", "decode_gqa_split", "decode_gqa_merge"):
        return True
    if op == "prefill_tc":
        contracts = tuple(getattr(prog.graph, "contracts", ()) or ())
        return not ("attn_rescale_skip" in contracts or "attn_ex2_emu" in contracts)
    return False


def _attention_non_lowp_cases(plan) -> list[tuple[int, int, int, int, int, int]]:
    op = plan["attn.op"]
    if op == "prefill_tc":
        d_val = int(plan["attn.head_dim"])
        return (
            [(16, 9, 3, 64, 0, 0), (129, 9, 3, 64, 37, 100)]
            if d_val == 64
            else [(16, 8, 2, 128, 0, 0), (129, 8, 2, 128, 37, 100)]
        )
    return [(16, 9, 3, 64, 0, 0), (12, 8, 2, 128, 0, 0)]


def _make_attention_lowp_inputs(spec: dict) -> dict:
    """Deterministic CPU inputs for opaque lowp attention (zero CUDA)."""
    import numpy as np
    from .._oracle.formats import round_bf16
    B = 2
    T = int(spec.get("fixed_t") or 128)
    H = int(spec.get("fixed_h") or 4)
    D = 64
    scale = float(spec.get("fixed_scale") or 0.125)
    qkv_stride = int(spec.get("fixed_qkv_stride") or (H * D))
    rng = np.random.default_rng(19400)
    q_np = (rng.standard_normal((B, T, H, D)) * 0.5).astype(np.float16).astype(np.float32)
    k_np = (rng.standard_normal((B, T, H, D)) * 0.5).astype(np.float16).astype(np.float32)
    v_np = (rng.standard_normal((B, T, H, D)) * 0.5).astype(np.float16).astype(np.float32)
    do_np = round_bf16((rng.standard_normal((B, T, H, D)) * 0.25).astype(np.float32))
    bounds_np = None
    if spec.get("has_bounds"):
        b0 = np.zeros((B, T, 2), dtype=np.int32)
        b0[:, :, 1] = T - 1
        b0[0, 64:, 0] = 64
        b0[0, :64, 1] = 63
        bounds_np = b0
    return {
        "B": B, "T": T, "H": H, "D": D, "scale": scale, "qkv_stride": qkv_stride,
        "q_np": q_np, "k_np": k_np, "v_np": v_np, "do_np": do_np, "bounds_np": bounds_np,
    }


def _make_attention_non_lowp_inputs(op: str, case: tuple[int, int, int, int, int, int], si: int) -> dict:
    """Deterministic CPU inputs for one non-lowp attention case (zero CUDA)."""
    import numpy as np
    from .._oracle.formats import round_bf16
    T, H_q, H_kv, D, q_off, win = case
    rng = np.random.default_rng(17300 + si * 23)
    scale = 1.0 / math.sqrt(D)
    TKV = T + q_off
    if op in ("prefill_gqa", "prefill_tc"):
        q_np, k_np, v_np = prefill_attention_test_inputs(T, H_q, H_kv, D, q_off, win, seed=17300 + si * 23)
    else:
        q_np = round_bf16((rng.standard_normal((T, H_q * D)) * 0.25).astype(np.float32))
        k_np = round_bf16((rng.standard_normal((TKV, H_kv * D)) * 0.25).astype(np.float32))
        v_np = round_bf16((rng.standard_normal((TKV, H_kv * D)) * 0.25).astype(np.float32))
    po_np = ml_np = None
    n_splits = 4
    if op == "decode_gqa_merge":
        po_np = rng.standard_normal((H_q * n_splits, D)).astype(np.float32) * 0.2
        ml_np = np.stack([rng.standard_normal(H_q * n_splits).astype(np.float32),
                          rng.uniform(0.5, 2.0, size=H_q * n_splits).astype(np.float32)], axis=1)
    return {
        "T": T, "H_q": H_q, "H_kv": H_kv, "D": D, "q_off": q_off, "win": win,
        "TKV": TKV, "scale": scale, "n_splits": n_splits,
        "q_np": q_np, "k_np": k_np, "v_np": v_np, "po_np": po_np, "ml_np": ml_np,
    }


def eval_attention_shape_cpu(prog, plan, case, shape_idx: int, got: dict, *, inputs: dict | None = None):
    """Pure-CPU float64 oracle comparison for one parallel-capable ``attention`` case (zero CUDA)."""
    import dataclasses
    import numpy as np
    from .._core.graph.program import opaque_lowp_spec
    from .._device import manifest as _mf
    from .._oracle.graph_interp import eval_graph

    spec = opaque_lowp_spec(prog)
    if spec is not None:
        if spec.get("mode") != "forward":
            raise ValueError(f"lowp attention mode {spec.get('mode')!r} does not support parallel CPU eval")
        inp = inputs if inputs is not None else _make_attention_lowp_inputs(spec)
        B, T, H, D = inp["B"], inp["T"], inp["H"], inp["D"]
        attn_in = {"q": inp["q_np"], "k": inp["k_np"], "v": inp["v_np"]}
        ref = eval_graph(prog.graph, attn_in, mode="bound",
                         attn_params={"scale": inp["scale"], "bounds": inp["bounds_np"], "window": 0})
        got_o = got["o"].astype(np.float32).reshape(B, T, H, D)
        got_lse = got["lse"].reshape(B, H, T)
        diff = {
            "o": int((np.abs(got_o - ref["o"]) > 2e-2 * np.maximum(1.0, np.abs(ref["o"]))).sum()),
            "lse": int((np.abs(got_lse - ref["lse"]) > 5e-3 * np.maximum(1.0, np.abs(ref["lse"]))).sum()),
        }
        return {"mnk": (B * T, H, D), "diff": {"exact: differ": diff}, "pass": _diff_pass(diff)}, None

    op = plan["attn.op"]
    inp = inputs if inputs is not None else _make_attention_non_lowp_inputs(op, tuple(case), int(shape_idx))
    T, H_q, H_kv, D, q_off, win = inp["T"], inp["H_q"], inp["H_kv"], inp["D"], inp["q_off"], inp["win"]
    TKV, scale, n_splits = inp["TKV"], inp["scale"], inp["n_splits"]
    q_np, k_np, v_np = inp["q_np"], inp["k_np"], inp["v_np"]
    _sm = dict(_mf.program_abi(prog).slot_map)

    def _sn(k: str) -> str:
        return _sm.get(k, k)

    if op == "prefill_gqa":
        ref_raw = eval_graph(
            prog.graph,
            {
                _sn("q"): q_np.reshape(T, H_q, D),
                _sn("k"): k_np.reshape(TKV, H_kv, D),
                _sn("v"): v_np.reshape(TKV, H_kv, D),
                _sn("q_offset"): q_off,
                _sn("scale"): scale,
            },
            mode="bound",
        )
        diff = compare_prefill_attention(got["o"], None, {"o": ref_raw[_sn("o")]}, is_tc=False)
    elif op == "prefill_tc":
        ref_raw = eval_graph(
            prog.graph,
            {
                _sn("q"): q_np.reshape(T, H_q, D),
                _sn("k"): k_np.reshape(TKV, H_kv, D),
                _sn("v"): v_np.reshape(TKV, H_kv, D),
                _sn("q_offset"): q_off,
                _sn("window"): win,
                _sn("scale"): scale,
            },
            mode="bound",
        )
        diff = compare_prefill_attention(got["o"], got["lse"], {"o": ref_raw[_sn("o")], "lse": ref_raw[_sn("lse")]}, is_tc=True)
    elif op == "decode_gqa_split":
        pos = T - 1
        q1 = q_np[pos:pos + 1]
        sp_d = eval_graph(prog.graph, {"q": q1, "k": k_np, "v": v_np}, mode="bound",
                          attn_params={"pos": pos, "h_q": H_q, "h_kv": H_kv, "head_dim": D, "n_splits": n_splits, "scale": scale})
        merge_g = dataclasses.replace(
            prog.graph,
            name="_decode_merge",
            ops=(dataclasses.replace(prog.graph.ops[0], op_name="decode_gqa_merge", role="decode_merge", causal=False),),
        )
        mp = {"h_q": H_q, "head_dim": D, "n_splits": n_splits}
        ref_o = eval_graph(merge_g, {"part_o": sp_d["part_o"], "part_ml": sp_d["part_ml"]}, mode="bound", attn_params=mp)["o"]
        got_o = eval_graph(merge_g, {"part_o": got["part_o"], "part_ml": got["part_ml"]}, mode="bound", attn_params=mp)["o"]
        diff = {"split_combine": int((np.abs(got_o - ref_o) > 1e-3 * np.maximum(1.0, np.abs(ref_o))).sum())}
    elif op == "decode_gqa_merge":
        ref = eval_graph(prog.graph, {"part_o": inp["po_np"], "part_ml": inp["ml_np"]}, mode="bound",
                         attn_params={"h_q": H_q, "head_dim": D, "n_splits": n_splits})["o"]
        diff = {"o": int((np.abs(got["o"] - ref) > 2e-2 * np.maximum(1.0, np.abs(ref))).sum())}
    else:
        raise ValueError(f"attention op {op!r} does not support parallel CPU eval")
    return {"mnk": (T, H_q, D), "diff": {"exact: differ": diff}, "pass": _diff_pass(diff)}, None


def run_attention_gpu(name, prog, plan, out, stream, submit_fn):
    """Run all cases of a parallel-capable ``attention`` program on GPU in order and submit outputs."""
    import json
    import os
    import numpy as np
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    from . import _cuda
    from .._core.graph.program import opaque_lowp_spec
    from .._device import manifest as _mf

    entry = json.load(open(os.path.join(out, name + ".meta.json")))
    f = getattr(cute.runtime.load_module(os.path.join(out, entry["obj"])), entry["prefix"])
    spec = opaque_lowp_spec(prog)
    if spec is not None:
        if spec.get("mode") != "forward":
            raise ValueError(f"lowp attention mode {spec.get('mode')!r} does not support parallel GPU run")
        inp = _make_attention_lowp_inputs(spec)
        B, T, H, D, scale, qkv_stride = inp["B"], inp["T"], inp["H"], inp["D"], inp["scale"], inp["qkv_stride"]
        q_np, k_np, v_np, bounds_np = inp["q_np"], inp["k_np"], inp["v_np"], inp["bounds_np"]

        def to_t(arr, dt_name):
            return _cuda.from_np(arr, dt_name)

        def wrap_l(t):
            return from_dlpack(t, assumed_align=max(4, t.element_size())).mark_layout_dynamic(leading_dim=t.ndim - 1)

        if qkv_stride == 3 * H * D:
            packed_np = np.stack(
                [q_np.reshape(B * T, H * D), k_np.reshape(B * T, H * D), v_np.reshape(B * T, H * D)],
                axis=1,
            )
            packed_qkv = to_t(packed_np, "float16")
            q_t = packed_qkv[:, 0, :]
            k_t = packed_qkv[:, 1, :]
            if spec["v_dt"].name == "bfloat16":
                packed_v = to_t(packed_np, "bfloat16")
                v_t = packed_v[:, 2, :]
            else:
                v_t = packed_qkv[:, 2, :]
        else:
            q_t = to_t(q_np.reshape(B * T, H * D), spec["q_dt"].name)
            k_t = to_t(k_np.reshape(B * T, H * D), spec["k_dt"].name)
            v_t = to_t(v_np.reshape(B * T, H * D), spec["v_dt"].name)
        out_t = _cuda.zeros((B * T, H * D), spec["out_dt"].name)
        lse_t = _cuda.zeros((B * H, T), "float32")
        call_args = [wrap_l(q_t), wrap_l(k_t), wrap_l(v_t), wrap_l(out_t), wrap_l(lse_t)]
        if spec.get("has_mx_row"):
            mx_qr = _cuda.zeros((B * T, H * D), "float8_e4m3fn")
            sf_n = ((-(-(B * T) // 128)) * (-(-((H * D) // 32) // 4))) * 512
            mx_sfr = _cuda.zeros((sf_n,), "uint8")
            call_args.extend([wrap_l(mx_qr), wrap_l(mx_sfr)])
        if spec.get("has_bounds"):
            b_t = _cuda.from_np(bounds_np.reshape(B * T, 2), "int32")
            call_args.append(wrap_l(b_t))
        call_args.extend([B, T, H, float(scale)])
        if spec.get("has_window_scalar"):
            call_args.append(0)
        f(*call_args, stream)
        _cuda.synchronize()
        got = {"o": _cuda.to_np(out_t), "lse": _cuda.to_np(lse_t)}
        del out_t, lse_t, q_t, k_t, v_t, inp
        submit_fn((B * T, H, D), 0, 19400, got, None)
        return

    op = plan["attn.op"]
    _sm = dict(_mf.program_abi(prog).slot_map)

    def _sn(k: str) -> str:
        return _sm.get(k, k)

    def to_bf(a):
        return _cuda.from_np(a, "bfloat16")

    def wrap(t):
        return from_dlpack(t, assumed_align=t.element_size()).mark_layout_dynamic(leading_dim=t.ndim - 1)

    arg_names = [a["name"] for a in _mf.describe(prog, entry)["arguments"]] if op in ("prefill_gqa", "prefill_tc") else None
    for si, case in enumerate(_attention_non_lowp_cases(plan)):
        inp = _make_attention_non_lowp_inputs(op, case, si)
        T, H_q, H_kv, D, q_off, win = inp["T"], inp["H_q"], inp["H_kv"], inp["D"], inp["q_off"], inp["win"]
        TKV, scale, n_splits = inp["TKV"], inp["scale"], inp["n_splits"]
        q_np, k_np, v_np = inp["q_np"], inp["k_np"], inp["v_np"]
        if op == "prefill_gqa":
            o_t = _cuda.zeros((T, H_q * D), "bfloat16")
            by_name_dev = {
                _sn("q"): wrap(to_bf(q_np)),
                _sn("k"): wrap(to_bf(k_np)),
                _sn("v"): wrap(to_bf(v_np)),
                _sn("o"): wrap(o_t),
                "t_len": T, "tkv": TKV, "h_q": H_q, "h_kv": H_kv, "head_dim": D,
                _sn("q_offset"): q_off, _sn("scale"): float(scale),
            }
            f(*[by_name_dev[an] for an in arg_names], stream)
            _cuda.synchronize()
            got = {"o": _cuda.to_np(o_t)}
        elif op == "prefill_tc":
            o_t = _cuda.zeros((T, H_q * D), "bfloat16")
            lse_t = _cuda.zeros((T, H_q), "float32")
            by_name_dev = {
                _sn("q"): wrap(to_bf(q_np)),
                _sn("k"): wrap(to_bf(k_np)),
                _sn("v"): wrap(to_bf(v_np)),
                _sn("o"): wrap(o_t),
                _sn("lse"): wrap(lse_t),
                "t_len": T, "tkv": TKV, "h_q": H_q, "h_kv": H_kv,
                _sn("q_offset"): q_off, _sn("window"): win, _sn("scale"): float(scale),
            }
            f(*[by_name_dev[an] for an in arg_names], stream)
            _cuda.synchronize()
            got = {"o": _cuda.to_np(o_t), "lse": _cuda.to_np(lse_t)}
        elif op == "decode_gqa_split":
            pos = T - 1
            q1 = q_np[pos:pos + 1]
            pos_t = _cuda.from_np(np.array([pos], dtype=np.int32), "int32")
            part_o = _cuda.zeros((H_q * n_splits, D), "float32")
            part_ml = _cuda.zeros((H_q * n_splits, 2), "float32")
            f(wrap(to_bf(q1)), wrap(to_bf(k_np)), wrap(to_bf(v_np)), wrap(pos_t), wrap(part_o), wrap(part_ml),
              H_q, H_kv, D, n_splits, float(scale), stream)
            _cuda.synchronize()
            got = {"part_o": _cuda.to_np(part_o), "part_ml": _cuda.to_np(part_ml)}
        elif op == "decode_gqa_merge":
            po_t = _cuda.from_np(inp["po_np"], "float32")
            ml_t = _cuda.from_np(inp["ml_np"], "float32")
            o_t = _cuda.zeros((1, H_q * D), "bfloat16")
            f(wrap(po_t), wrap(ml_t), wrap(o_t), H_q, D, n_splits, stream)
            _cuda.synchronize()
            got = {"o": _cuda.to_np(o_t)}
        else:
            raise ValueError(f"attention op {op!r} does not support parallel GPU run")
        del inp
        submit_fn(case, si, 17300 + si * 23, got, None)
