# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""CUB pilot step 6a: ``DeviceHistogram::HistogramEven`` emitter (first Sleek atomic family).

Uses native CuTe DSL ``cute.arch.atomic_add(..., sem="relaxed", scope="cta"|"gpu")`` and 128-bit
``cute.arch.load(..., cop="ca")`` (zero inline asm, zero ``cutlass.experimental``).

Four privatization modes:
  - ``raw``    (``u8``, any ``bins``): 256-counter smem byte histogram (1 KiB), mapped to output bins once per CTA.
  - ``priv``   (``u16``/``i32``/``f32``, ``bins <= 256``): 256-counter smem bin histogram (1 KiB).
  - ``smem``   (``u16``/``i32``/``f32``, ``256 < bins <= 4096``): 4096-counter smem bin histogram (16 KiB).
  - ``global`` (``u16``/``i32``/``f32``, ``bins > 4096``): per-CTA private global workspace merged after ``sync_threads``."""

from __future__ import annotations

from ...base import dt
from ...plan.family_plans import _DEFAULT_CTAS_PER_SM, _DEFAULT_SMEM_BINS
from .block_ops import emit_pdl_launch_dependents, emit_pdl_wait
from .common import _free_stores, _params
from .registry import FamilySpec, register
from ...lfam.histogram import HISTOGRAM_DECL

_SAMPLE_BYTES = {dt.u8: 1, dt.u16: 2, dt.i32: 4, dt.f32: 4}
_DEFAULT_SMS = 70  # SM120 RTX 5070 Ti SMs (target default)
def _find_hist(prog):
    for st in _free_stores(prog):
        if st.node.op == "histogram":
            return st.node, st.out
    raise AssertionError("histogram family without histogram store")
def _verify_shapes_histogram(prog, plan):
    # (1, cols) test lengths covering scalar-only, partial-vector, multi-CTA, and large-grid sweeps
    return [(1, 17), (1, 1029), (1, 65541)]
def _emit_bin_helper(w, *, is_f32):
    w("@cute.jit")
    w("def _bin(v, lo, hi, bins, rng, recip):")
    with w.block():
        w("b = cutlass.Int32(-1)")
        if is_f32:
            w("if v >= lo and v < hi:")
            with w.block():
                w("b = cutlass.Int32((v - lo) * recip)")
                w("if b >= bins:")
                with w.block():
                    w("b = bins - cutlass.Int32(1)")
        else:
            w("iv = cutlass.Int32(v)")
            w("if iv >= lo and iv < hi:")
            with w.block():
                w("off = cutlass.Uint64(cutlass.Uint32(iv) - cutlass.Uint32(lo))")
                w("b = cutlass.Int32((off * cutlass.Uint64(bins)) // cutlass.Uint64(rng))")
        w("return b")
    w("")
def emit_histogram(w, ir, plan, tensors, scalars):
    """Emit ``DeviceHistogram::HistogramEven``: ``h_init`` + ``h_sweep`` wrapped by one ``@cute.jit`` launcher."""
    hn, out_t = _find_hist(ir)
    x_node, lo_node, hi_node = hn.args
    x_name = x_node.attr[1]
    x_dt = x_node.dtype
    x_ct = f"cutlass.{x_dt.cutlass}"
    is_f32 = x_dt == dt.f32
    lv_ct = "cutlass.Float32" if is_f32 else "cutlass.Int32"
    elem_bytes = _SAMPLE_BYTES[x_dt]
    vn = 16 // elem_bytes

    def _lv_expr(nd):
        if nd.op == "param":
            return f"{lv_ct}({scalars[nd.attr].name})"
        return f"{lv_ct}({repr(nd.attr)})"

    lo_e, hi_e = _lv_expr(lo_node), _lv_expr(hi_node)
    mode = plan["hist.mode"]
    T = plan["hist.threads"]
    SMEM_BINS = plan["hist.smem_bins"]
    CTAS_PER_SM = plan["hist.ctas_per_sm"]
    MAX_CTAS = plan["hist.max_ctas"]
    has_priv = mode == "global"

    w(f"MODE = {mode!r}")
    w(f"ELEM_BYTES = {elem_bytes}")
    w(f"VN = {vn}")
    w(f"SMEM_BINS = {SMEM_BINS}")
    w(f"CTAS_PER_SM = {CTAS_PER_SM}")
    w("MAX_ACTIVE_CLUSTERS = cutlass.Int32(0)")
    w("")
    w("def make_kernel(allow_racy=False):")
    with w.block():
        w("from cutlass._mlir import ir as _ir")
        w("from cutlass._mlir.dialects import vector as _vec")
        w("")
        _emit_bin_helper(w, is_f32=is_f32)
        if mode == "raw":
            w("@cute.jit")
            w("def _count(sh, v):")
            with w.block():
                w('cute.arch.atomic_add(sh.iterator + cutlass.Int32(v), cutlass.Int32(1), sem="relaxed", scope="cta")')
        elif mode in ("priv", "smem"):
            w("@cute.jit")
            w("def _count(sh, v, lo, hi, bins, rng, recip):")
            with w.block():
                w("b = _bin(v, lo, hi, bins, rng, recip)")
                w("if b >= cutlass.Int32(0):")
                with w.block():
                    w('cute.arch.atomic_add(sh.iterator + b, cutlass.Int32(1), sem="relaxed", scope="cta")')
        else:
            w("@cute.jit")
            w("def _count(priv, pbase, v, lo, hi, bins, rng, recip):")
            with w.block():
                w("b = _bin(v, lo, hi, bins, rng, recip)")
                w("if b >= cutlass.Int32(0):")
                with w.block():
                    w('cute.arch.atomic_add(priv.iterator + (pbase + b), cutlass.Int32(1), sem="relaxed", scope="gpu")')
        w("")

        def _call_count(val_expr):
            if mode == "raw":
                return f"_count(sh, {val_expr})"
            if mode in ("priv", "smem"):
                return f"_count(sh, {val_expr}, lo, hi, bins, rng, recip)"
            return f"_count(priv, pbase, {val_expr}, lo, hi, bins, rng, recip)"

        # 1. h_init kernel
        w("@cute.kernel")
        if has_priv:
            w("def h_init(gout: cute.Tensor, priv: cute.Tensor, nbins: cutlass.Int32, nprivate: cutlass.Int32):")
        else:
            w("def h_init(gout: cute.Tensor, nbins: cutlass.Int32):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            emit_pdl_wait(w)
            emit_pdl_launch_dependents(w)
            w("i = bid * cutlass.Int32(256) + tid")
            w("if i < nbins:")
            with w.block():
                w("gout[i] = cutlass.Int32(0)")
            if has_priv:
                w("if i < nprivate:")
                with w.block():
                    w("priv[i] = cutlass.Int32(0)")
        w("")

        # 2. h_sweep kernel
        w("@cute.kernel")
        if has_priv:
            w(f"def h_sweep(gx: cute.Tensor, gout: cute.Tensor, priv: cute.Tensor, n: cutlass.Int32, head: cutlass.Int32, "
              f"nvec: cutlass.Int32, nctas: cutlass.Int32, lo: {lv_ct}, hi: {lv_ct}, bins: cutlass.Int32, "
              f"rng: cutlass.Uint32, recip: cutlass.Float32):")
        else:
            w(f"def h_sweep(gx: cute.Tensor, gout: cute.Tensor, n: cutlass.Int32, head: cutlass.Int32, "
              f"nvec: cutlass.Int32, nctas: cutlass.Int32, lo: {lv_ct}, hi: {lv_ct}, bins: cutlass.Int32, "
              f"rng: cutlass.Uint32, recip: cutlass.Float32):")
        with w.block():
            w("tid, _, _ = cute.arch.thread_idx()")
            w("bid, _, _ = cute.arch.block_idx()")
            w("g_x = cute.make_tensor(gx.iterator, cute.make_layout((n,), stride=(1,)))")
            if mode == "raw":
                w("smem = cutlass.memory.SmemAllocator()")
                w("sh = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)")
                w("if tid < cutlass.Int32(256):")
                with w.block():
                    w("sh[tid] = cutlass.Int32(0)")
                w("cute.arch.sync_threads()")
            elif mode == "priv":
                w("smem = cutlass.memory.SmemAllocator()")
                w("sh = smem.allocate_tensor(cutlass.Int32, cute.make_layout((256,)), byte_alignment=16)")
                w("if tid < bins:")
                with w.block():
                    w("sh[tid] = cutlass.Int32(0)")
                w("cute.arch.sync_threads()")
            elif mode == "smem":
                w("smem = cutlass.memory.SmemAllocator()")
                w(f"sh = smem.allocate_tensor(cutlass.Int32, cute.make_layout(({SMEM_BINS},)), byte_alignment=16)")
                w("k_z = tid")
                w("while k_z < bins:")
                with w.block():
                    w("sh[k_z] = cutlass.Int32(0)")
                    w(f"k_z = k_z + cutlass.Int32({T})")
                w("cute.arch.sync_threads()")
            else:
                w("pbase = bid * bins")
            emit_pdl_wait(w)
            w(f"stride = nctas * cutlass.Int32({T})")
            w("# scalar head (misaligned leading elements)")
            w(f"jh = bid * cutlass.Int32({T}) + tid")
            w("while jh < head:")
            with w.block():
                if x_dt == dt.u8:
                    w(_call_count("cutlass.Uint32(g_x[jh]) & cutlass.Uint32(0xFF)"))
                elif x_dt == dt.u16:
                    w(_call_count("cutlass.Uint32(g_x[jh]) & cutlass.Uint32(0xFFFF)"))
                else:
                    w(_call_count("g_x[jh]"))
                w("jh = jh + stride")
            w("# 16-byte aligned vector body (ld.global.ca.v4.b32)")
            load_ct = "cutlass.Float32" if is_f32 else ("cutlass.Int32" if x_dt == dt.i32 else "cutlass.Uint32")
            w(f"vt4 = _ir.VectorType.get([4], {load_ct}.mlir_type)")
            w(f"iv = bid * cutlass.Int32({T}) + tid")
            w("while iv < nvec:")
            with w.block():
                w(f"vbase = head + iv * cutlass.Int32({vn})")
                w(f"pv = cute.make_ptr({load_ct}, (g_x.iterator + vbase).toint(), cute.AddressSpace.gmem, assumed_align=16)")
                w('vec = cute.arch.load(pv, vt4, cop="ca")')
                for wi in range(4):
                    w(f"w{wi} = {load_ct}(_vec.extract(vec, dynamic_position=[], static_position=[{wi}]))")
                    if x_dt == dt.u8:
                        w(_call_count(f"w{wi} & cutlass.Uint32(0xFF)"))
                        w(_call_count(f"(w{wi} >> cutlass.Uint32(8)) & cutlass.Uint32(0xFF)"))
                        w(_call_count(f"(w{wi} >> cutlass.Uint32(16)) & cutlass.Uint32(0xFF)"))
                        w(_call_count(f"w{wi} >> cutlass.Uint32(24)"))
                    elif x_dt == dt.u16:
                        w(_call_count(f"w{wi} & cutlass.Uint32(0xFFFF)"))
                        w(_call_count(f"w{wi} >> cutlass.Uint32(16)"))
                    else:
                        w(_call_count(f"w{wi}"))
                w("iv = iv + stride")
            w("# scalar tail (unsigned bound check prevents 32-bit signed wrap near 2^31)")
            w(f"jt = head + nvec * cutlass.Int32({vn}) + bid * cutlass.Int32({T}) + tid")
            w("while cutlass.Uint32(jt) < cutlass.Uint32(n):")
            with w.block():
                if x_dt == dt.u8:
                    w(_call_count("cutlass.Uint32(g_x[jt]) & cutlass.Uint32(0xFF)"))
                elif x_dt == dt.u16:
                    w(_call_count("cutlass.Uint32(g_x[jt]) & cutlass.Uint32(0xFFFF)"))
                else:
                    w(_call_count("g_x[jt]"))
                w("jt = jt + stride")
            w("# merge privatized histogram into global output")
            if mode == "raw":
                w("cute.arch.sync_threads()")
                w("if tid < cutlass.Int32(256):")
                with w.block():
                    w("c = sh[tid]")
                    w("if c != cutlass.Int32(0):")
                    with w.block():
                        w("b = _bin(tid, lo, hi, bins, rng, recip)")
                        w("if b >= cutlass.Int32(0):")
                        with w.block():
                            w('cute.arch.atomic_add(gout.iterator + b, c, sem="relaxed", scope="gpu")')
            elif mode == "priv":
                w("cute.arch.sync_threads()")
                w("if tid < bins:")
                with w.block():
                    w("c = sh[tid]")
                    w("if c != cutlass.Int32(0):")
                    with w.block():
                        w('cute.arch.atomic_add(gout.iterator + tid, c, sem="relaxed", scope="gpu")')
            elif mode == "smem":
                w("cute.arch.sync_threads()")
                w("k_m = tid")
                w("while k_m < bins:")
                with w.block():
                    w("c = sh[k_m]")
                    w("if c != cutlass.Int32(0):")
                    with w.block():
                        w('cute.arch.atomic_add(gout.iterator + k_m, c, sem="relaxed", scope="gpu")')
                    w(f"k_m = k_m + cutlass.Int32({T})")
            else:
                w("cute.arch.fence_acq_rel_gpu()")
                w("cute.arch.sync_threads()")
                w("k_m = tid")
                w("while k_m < bins:")
                with w.block():
                    w('c = cute.arch.load(priv.iterator + (pbase + k_m), cutlass.Int32, sem="relaxed", scope="gpu")')
                    w("if c != cutlass.Int32(0):")
                    with w.block():
                        w('cute.arch.atomic_add(gout.iterator + k_m, c, sem="relaxed", scope="gpu")')
                    w(f"k_m = k_m + cutlass.Int32({T})")
        w("")

        # 3. @cute.jit launcher
        w("@cute.jit")
        w(f"def launch({_params(tensors, scalars)}, max_active_clusters: cutlass.Int32, stream: cuda.CUstream):")
        with w.block():
            if isinstance(MAX_CTAS, int):
                w(f"max_ctas = cutlass.Int32({MAX_CTAS})")
            else:
                w("max_ctas = cutlass.max(cutlass.Int32(1), max_active_clusters * cutlass.Int32(CTAS_PER_SM))")
            w(f"n = {x_name}.shape[1]")
            w(f"bins = {out_t.name}.shape[0]")
            w(f"lo = {lo_e}")
            w(f"hi = {hi_e}")
            if is_f32:
                w("rng = cutlass.Uint32(0)")
                w("recip = cutlass.Float32(bins) / (hi - lo)")
            else:
                w("rng = cutlass.Uint32(hi) - cutlass.Uint32(lo)")
                w("recip = cutlass.Float32(0.0)")
            w(f"addr = {x_name}.iterator.toint()")
            w("mis = cutlass.Int32(addr & cutlass.Int64(15))")
            w(f"head = cutlass.min(n, ((cutlass.Int32(16) - mis) & cutlass.Int32(15)) // cutlass.Int32({elem_bytes}))")
            w(f"nvec = cutlass.max(cutlass.Int32(0), (n - head) // cutlass.Int32({vn}))")
            if has_priv:
                w("rounds = cutlass.select_(nvec >= cutlass.Int32(65536), cutlass.Int32(4), cutlass.Int32(1))")
                w(f"per = cutlass.Int32({T}) * rounds")
                w("need = (cutlass.max(nvec, cutlass.Int32(1)) + per - cutlass.Int32(1)) // per")
                w("nctas = cutlass.max(cutlass.Int32(1), cutlass.min(max_ctas, need))")
                w("ws_cap = priv.shape[0] // cutlass.max(bins, cutlass.Int32(1))")
                w("nctas = cutlass.max(cutlass.Int32(1), cutlass.min(nctas, ws_cap))")
                w("nprivate = nctas * bins")
                w("init_n = cutlass.max(bins, nprivate)")
                w("if init_n > cutlass.Int32(0):")
                with w.block():
                    w(f"h_init({out_t.name}, priv, bins, nprivate).launch(grid=((init_n + cutlass.Int32(255)) // cutlass.Int32(256), 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)")
                w("if n > cutlass.Int32(0) and bins > cutlass.Int32(0) and hi > lo:")
                with w.block():
                    w(f"h_sweep({x_name}, {out_t.name}, priv, n, head, nvec, nctas, lo, hi, bins, rng, recip).launch(grid=(nctas, 1, 1), block=({T}, 1, 1), stream=stream, use_pdl=True)")
            else:
                w(f"need = (cutlass.max(nvec, cutlass.Int32(1)) + cutlass.Int32({T - 1})) // cutlass.Int32({T})")
                w("nctas = cutlass.max(cutlass.Int32(1), cutlass.min(max_ctas, need))")
                w("if bins > cutlass.Int32(0):")
                with w.block():
                    w(f"h_init({out_t.name}, bins).launch(grid=((bins + cutlass.Int32(255)) // cutlass.Int32(256), 1, 1), block=(256, 1, 1), stream=stream, use_pdl=True)")
                w("if n > cutlass.Int32(0) and bins > cutlass.Int32(0) and hi > lo:")
                with w.block():
                    w(f"h_sweep({x_name}, {out_t.name}, n, head, nvec, nctas, lo, hi, bins, rng, recip).launch(grid=(nctas, 1, 1), block=({T}, 1, 1), stream=stream, use_pdl=True)")
        w("return launch")
    w("")
    w("")
def _example_ext_histogram(ir, plan):
    b_def = 256 if plan["hist.mode"] in ("raw", "priv") else (1024 if plan["hist.mode"] == "smem" else 8192)
    if plan["hist.mode"] == "global":
        return f'{{"R": rows, "C": cols, "B": {b_def}, "W": {plan["hist.max_ctas"]} * {b_def}}}'
    return f'{{"R": rows, "C": cols, "B": {b_def}}}'
HISTOGRAM_SPEC = register(FamilySpec(
    decl=HISTOGRAM_DECL,
    emit_fn=emit_histogram,
    explain_flow_fn=lambda plan: (
        f"two-kernel DeviceHistogram::HistogramEven (h_init + h_sweep, mode={plan['hist.mode']!r}, "
        f"{plan['hist.threads']} threads/CTA, max {plan['hist.max_ctas']} CTAs, smem_bins={plan['hist.smem_bins']}); "
        "128-bit aligned vector body loads + scalar head/tail, CTA-scope shared atomics (or per-CTA global workspace), "
        "GPU-scope merge into int32 counts"
    ),
    explain_launch_fn=lambda plan: f", mode = {plan['hist.mode']}, max_ctas = {plan['hist.max_ctas']}",
    verify_shapes_fn=_verify_shapes_histogram,
    zero_fill_outputs=False,
    example_ext_fn=_example_ext_histogram,
))
