# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone zero-PyTorch, zero-CuTe-DSL GPU runner for ``sleek.remote`` bundles (Verdict v2).

Uses ONLY Python stdlib + ``ctypes`` + ``numpy`` + ``libcuda.so.1`` + ``libcute_dsl_runtime.so``.
Runs identically locally (``LocalBackend``) and inside Modal B200/B300 containers (``ModalBackend``).

Key guarantees:
  - Loads shipped ``inputs.npz`` and checks SHA-256 ``input_digest`` (``"input_drift"`` on mismatch).
  - Verifies first-pass outputs against shipped ``expected.npz`` (bitwise-exact or tol per spec),
    reporting ``oracle_checked``, ``oracle_pass``, ``max_abs_err``, ``rel_l2_err``, ``mismatched_elems``.
  - Runs kernels through a persistent worker subprocess with a per-kernel watchdog timeout; respawns
    on timeout, crash, OR any CUDA error (sticky-error protection, capped at 3 respawns per bundle)
    while streaming verdicts kernel-by-kernel so one hang never loses earlier or later results.
  - Records ``gpu_uuid``, ``container_id``, and ``numpy_version`` in ``HardwareInfo``.
  - Supports family targets ending in ``f`` (e.g. ``sm_100f`` matches any 10.x compute capability).
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import json
import re
import shutil
import statistics
import sys
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from ._cuda_driver import (
        _C_TYPES,  # noqa: F401
        _NUM_CT,
        CU_STREAM_CAPTURE_MODE_RELAXED,  # noqa: F401
        CU_STREAM_NON_BLOCKING,  # noqa: F401
        HardwareInfo,
        KernelVerdict,
        Verdict,
        _bf16_u16_to_f32,
        _compare_outputs_vs_oracle,
        _compute_input_digest,
        _configure_graph_driver_api,  # noqa: F401
        _CudaDriver,
        _f32_to_bf16_u16,  # noqa: F401
        _instantiate_graph,  # noqa: F401
        _load_runtime_libs,
        _load_so_module,
        _make_host_array,
        _parse_header,  # noqa: F401
        _struct_type,
    )
    from ._worker import (
        WatchedWorker,  # noqa: F401
        _kill_process_group,  # noqa: F401
        _read_json_line,  # noqa: F401
        _read_json_line_ex,  # noqa: F401
        run_bundle_watched_impl,
        run_worker_loop,
    )
else:
    _runner_dir = str(Path(__file__).resolve().parent)
    if _runner_dir not in sys.path:
        sys.path.insert(0, _runner_dir)
    from _cuda_driver import (  # type: ignore[no-redef]
        _C_TYPES,  # noqa: F401
        _NUM_CT,
        CU_STREAM_CAPTURE_MODE_RELAXED,  # noqa: F401
        CU_STREAM_NON_BLOCKING,  # noqa: F401
        HardwareInfo,
        KernelVerdict,
        Verdict,
        _bf16_u16_to_f32,
        _compare_outputs_vs_oracle,
        _compute_input_digest,
        _configure_graph_driver_api,  # noqa: F401
        _CudaDriver,
        _f32_to_bf16_u16,  # noqa: F401
        _instantiate_graph,  # noqa: F401
        _load_runtime_libs,
        _load_so_module,
        _make_host_array,
        _parse_header,  # noqa: F401
        _struct_type,
    )
    from _worker import (  # type: ignore[no-redef]
        WatchedWorker,  # noqa: F401
        _kill_process_group,  # noqa: F401
        _read_json_line,  # noqa: F401
        _read_json_line_ex,  # noqa: F401
        run_bundle_watched_impl,
        run_worker_loop,
    )


def _parse_target_cc(target: str) -> tuple[int, int, str]:
    """Return ``(cc_major, cc_minor, suffix)`` where suffix is ``'a'``, ``'f'``, or ``''``."""
    m = re.match(r"sm_(\d+)(\d)([af]?)$", target)
    if not m:
        raise ValueError(f"unrecognized target {target!r}")
    return (int(m.group(1)), int(m.group(2)), m.group(3))


def target_matches_cc(target: str, cc: tuple[int, int]) -> bool:
    """``a``/plain targets require exact CC match; ``f`` family targets match same major and minor >= target."""
    want_maj, want_min, suffix = _parse_target_cc(target)
    if suffix == "f":
        return cc[0] == want_maj and cc[1] >= want_min
    return cc == (want_maj, want_min)


def _bootstrap_ci95(samples: list[float], *, n_boot: int = 400, seed: int = 17401) -> tuple[float, float]:
    """Standalone non-parametric bootstrap 95% CI for the median (zero Sleek imports)."""
    if not samples:
        return (0.0, 0.0)
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 1:
        v = round(float(arr[0]), 3)
        return (v, v)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    meds = np.median(arr[idx], axis=1)
    lo, hi = np.percentile(meds, [2.5, 97.5])
    return (round(float(lo), 3), round(float(hi), 3))


def _is_cuda_error_msg(msg: str) -> bool:
    return any(tok in msg for tok in (
        "CUresult=", "cuda_init failed", "cuda_load_to_device failed", "kernel launch returned error",
    ))


def _compact_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


def _prepare_kernel_handle(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspec: dict[str, Any],
    stream: ctypes.c_void_p,
) -> dict[str, Any]:
    """Load one kernel's ``.so``, allocate/upload its arguments, and bind its ctypes launch array to ``stream``."""
    dims = {k: int(v) for k, v in kspec["dims"].items()}
    allocs: list[int] = []
    timings = {"load_s": 0.0, "alloc_s": 0.0}
    try:
        t_l = time.perf_counter()
        manifest = json.loads((work / kspec["manifest_rel"]).read_text())
        loaded = _load_so_module(drv, work / kspec["so_rel"], work / kspec["header_rel"])
        entry = loaded["entry"]
        structs = loaded["structs"]
        params = loaded["params"]
        regs, lmem, smem = loaded["regs"], loaded["lmem"], loaded["smem"]
        timings["load_s"] = time.perf_counter() - t_l

        t_a = time.perf_counter()
        scalars = dict(kspec.get("scalars") or {})
        shipped_inputs: dict[str, np.ndarray] | None = None
        if kspec.get("inputs_rel"):
            in_path = work / kspec["inputs_rel"]
            if in_path.exists():
                with np.load(in_path, allow_pickle=False) as z:
                    shipped_inputs = {k: z[k] for k in z.files}
        rng = np.random.default_rng(int(kspec.get("seed", 17401)))
        arg_by_name = {a["name"]: a for a in manifest["arguments"]}
        keep: list[Any] = [loaded["lib"], loaded["library"], loaded["libptr"], loaded["pp"]]
        ptrs: list[int] = []
        outputs: list[tuple[str, str, int, np.ndarray]] = []
        used_inputs: dict[str, np.ndarray] = {}
        hparams = params[:len(manifest["arguments"])]

        for p in hparams:
            tname, pname = p.split()[0], p.split()[-1].lstrip("*")
            a = arg_by_name[pname]
            if a["kind"] == "number":
                val = scalars[pname] if pname in scalars else (1 if a["dtype"] in ("int32", "uint32", "int64") else 1.0)
                v = _NUM_CT[a["dtype"]](val)
                keep.append(v)
                ptrs.append(ctypes.addressof(v))
                continue
            arr = shipped_inputs[pname] if (shipped_inputs is not None and pname in shipped_inputs) else _make_host_array(a, dims, rng)
            used_inputs[pname] = arr
            dptr = drv.malloc(arr.nbytes)
            allocs.append(dptr)
            drv.htod(dptr, arr)
            if a.get("role") not in ("input", "scalar_in"):
                outputs.append((pname, a["dtype"], dptr, np.empty_like(arr)))
            s = _struct_type(structs[tname])()
            s.data = dptr
            fnames = {f[1] for f in structs[tname]}
            is_subbyte_fp4 = (a["dtype"] == "float4_e2m1fn" and arr.dtype == np.uint8 and arr.ndim >= 1)
            eff_shape = (*arr.shape[:-1], arr.shape[-1] * 2) if is_subbyte_fp4 else arr.shape
            if "dynamic_shapes" in fnames:
                shp = list(eff_shape) + [1] * (3 - arr.ndim) if a["kind"] == "data" else [arr.size]
                for i in range(len(s.dynamic_shapes)):
                    s.dynamic_shapes[i] = shp[i]
            if "dynamic_strides" in fnames:
                elem_st = [st // arr.itemsize for st in arr.strides]
                if is_subbyte_fp4:
                    elem_st = [st * 2 for st in elem_st[:-1]] + [1]
                if a["kind"] == "data" and len(elem_st) == 1 and len(s.dynamic_strides) == 1:
                    elem_st.append(int(eff_shape[0]))
                elif a["kind"] == "data" and len(elem_st) == 2:
                    elem_st.append(int(eff_shape[0]) * int(eff_shape[1]))
                lead = arr.ndim - 1
                dyn = [x for i, x in enumerate(elem_st) if i != lead]
                for i in range(len(s.dynamic_strides)):
                    s.dynamic_strides[i] = dyn[i]
            keep.append(s)
            ptrs.append(ctypes.addressof(s))

        actual_in_dig = _compute_input_digest(used_inputs, scalars)
        for la in manifest.get("launch_arguments", []):
            if la.get("name") == "stream":
                continue
            if la.get("name") == "max_active_clusters" or la.get("source") == "device_sm_count":
                mac_val = hw.num_sms
                cshape = la.get("cluster_shape")
                if isinstance(cshape, (list, tuple)) and len(cshape) == 2:
                    cm, cn = int(cshape[0]), int(cshape[1])
                    if cm * cn > 1:
                        try:
                            threads = int(manifest.get("threads", 192) or 192)
                            n_cl = drv.max_active_clusters(cm, cn, threads=threads)
                            if n_cl > 0:
                                mac_val = n_cl * cm * cn
                        except Exception:
                            mac_val = hw.num_sms
                v = ctypes.c_int32(mac_val)
            else:
                v = ctypes.c_int32(int(la.get("value", 0)))
            keep.append(v)
            ptrs.append(ctypes.addressof(v))

        stream_v = ctypes.c_void_p(int(stream.value or 0))
        ret_v = ctypes.c_int32(0)
        keep += [stream_v, ret_v]
        ptrs += [ctypes.addressof(stream_v), ctypes.addressof(ret_v)]
        c_arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
        keep.append(c_arr)
        c_arr_addr = ctypes.addressof(c_arr)
        n_ptrs = len(ptrs)
        timings["alloc_s"] = time.perf_counter() - t_a
        return {
            "launch": lambda e=entry, a=c_arr_addr, n=n_ptrs: e(a, n),
            "ret_vs": [ret_v],
            "keep": keep,
            "allocs": allocs,
            "outputs": outputs,
            "actual_in_dig": actual_in_dig,
            "regs": regs,
            "lmem": lmem,
            "smem": smem,
            "timings": timings,
            "stage_meta": None,
        }
    except Exception:
        for p in allocs:
            drv.free(p)
        raise


def _prepare_pipeline_handle(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspec: dict[str, Any],
    stream: ctypes.c_void_p,
    *,
    for_bench: bool = False,
    loaded_stages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load a multi-stage pipeline's ``.so`` stages, allocate shared device buffers, and bind launch closures."""
    _ = hw
    pinfo = kspec["pipeline"]
    stage_specs = pinfo["stages"]
    use_bench = bool(for_bench and pinfo.get("bench_buffers"))
    buf_specs = pinfo["bench_buffers"] if use_bench else pinfo["buffers"]
    base_scalars = dict(pinfo.get("bench_scalars") if (use_bench and pinfo.get("bench_scalars") is not None) else (kspec.get("scalars") or {}))
    out_names = set(pinfo.get("outputs") or [])

    allocs: list[int] = []
    timings = {"load_s": 0.0, "alloc_s": 0.0}
    try:
        t_l = time.perf_counter()
        if loaded_stages is None:
            loaded_stages = [_load_so_module(drv, work / st["so_rel"], work / st["header_rel"]) for st in stage_specs]
        timings["load_s"] = time.perf_counter() - t_l

        t_a = time.perf_counter()
        shipped_inputs: dict[str, np.ndarray] | None = None
        if kspec.get("inputs_rel"):
            in_path = work / kspec["inputs_rel"]
            if in_path.exists():
                with np.load(in_path, allow_pickle=False) as z:
                    shipped_inputs = {k: z[k] for k in z.files}
        rng = np.random.default_rng(int(kspec.get("seed", 17401)) + (1000 if use_bench else 0))

        dt_map = {
            "bfloat16": np.uint16,
            "float32": np.float32,
            "float16": np.float16,
            "int32": np.int32,
            "uint32": np.uint32,
            "int64": np.int64,
            "uint16": np.uint16,
            "uint8": np.uint8,
        }
        buf_map: dict[str, tuple[int, tuple[int, ...], tuple[int, ...]]] = {}
        outputs: list[tuple[str, str, int, np.ndarray]] = []
        used_inputs: dict[str, np.ndarray] = {}

        for bspec in buf_specs:
            bname = bspec["name"]
            bdt = bspec["dtype"]
            shp = tuple(int(x) for x in bspec["shape"])
            if bspec.get("alias_of"):
                src_ptr = buf_map[bspec["alias_of"]][0]
                buf_map[bname] = (src_ptr, shp, _compact_strides(shp))
                if bname in out_names:
                    outputs.append((bname, bdt, src_ptr, np.empty(shp, dtype=dt_map[bdt])))
                continue
            init = bspec.get("init", "zeros")
            np_dt = dt_map[bdt]
            ikey = bspec.get("input_key") or bname
            if (shipped_inputs is not None) and (init == "input" or not use_bench) and (ikey in shipped_inputs):
                arr = np.ascontiguousarray(shipped_inputs[ikey])
                used_inputs[bname] = arr
            elif init == "bf16_rand":
                arr = _f32_to_bf16_u16((rng.standard_normal(shp) * 0.2).astype(np.float32))
            elif init == "f32_rand":
                arr = (rng.standard_normal(shp) * 0.2).astype(np.float32)
            else:
                arr = np.zeros(shp, dtype=np_dt)
            dptr = drv.malloc(arr.nbytes)
            allocs.append(dptr)
            drv.htod(dptr, arr)
            buf_map[bname] = (dptr, arr.shape, _compact_strides(arr.shape))
            if bname in out_names:
                outputs.append((bname, bdt, dptr, np.empty_like(arr)))

        actual_in_dig = _compute_input_digest(used_inputs, base_scalars) if used_inputs else ""

        keep: list[Any] = []
        stage_calls: list[tuple[Any, int, int]] = []
        phase_calls: dict[str, list[tuple[Any, int, int]]] = {}
        ret_vs: list[ctypes.c_int32] = []
        stage_meta: dict[str, dict[str, int]] = {}
        max_regs = 0
        max_lmem = 0
        max_smem = 0

        for st_spec, loaded in zip(stage_specs, loaded_stages, strict=True):
            keep += [loaded["lib"], loaded["library"], loaded["libptr"], loaded["pp"]]
            max_regs = max(max_regs, int(loaded["regs"]))
            max_lmem = max(max_lmem, int(loaded["lmem"]))
            max_smem = max(max_smem, int(loaded["smem"]))
            stage_meta[st_spec["name"]] = {
                "regs": int(loaded["regs"]),
                "lmem_bytes": int(loaded["lmem"]),
                "smem_bytes": int(loaded["smem"]),
            }
            sc_map = dict(base_scalars)
            if st_spec.get("scalars"):
                sc_map.update(st_spec["scalars"])
            arg_map = dict(st_spec.get("arg_map") or {})
            ptrs: list[int] = []
            structs = loaded["structs"]
            for p in loaded["params"]:
                tname, pname = p.split()[0], p.split()[-1].lstrip("*")
                if pname == "stream" or "CUstream" in p or tname == "CUstream":
                    continue
                bkey = arg_map.get(pname, pname)
                if bkey in buf_map:
                    dptr, shp, strides = buf_map[bkey]
                    s = _struct_type(structs[tname])()
                    s.data = dptr
                    fnames = {f[1] for f in structs[tname]}
                    if "dynamic_shapes" in fnames:
                        for i in range(len(s.dynamic_shapes)):
                            s.dynamic_shapes[i] = int(shp[i])
                    if "dynamic_strides" in fnames:
                        lead = len(shp) - 1
                        dyn = [int(strides[i]) for i in range(len(strides)) if i != lead]
                        for i in range(len(s.dynamic_strides)):
                            s.dynamic_strides[i] = dyn[i]
                    keep.append(s)
                    ptrs.append(ctypes.addressof(s))
                elif bkey in sc_map:
                    val = sc_map[bkey]
                    c = ctypes.c_float(float(val)) if (isinstance(val, float) or "float" in tname) else ctypes.c_int32(int(val))
                    keep.append(c)
                    ptrs.append(ctypes.addressof(c))
                else:
                    raise KeyError(f"pipeline stage {st_spec['name']!r}: unbound parameter {pname!r} (mapped={bkey!r})")
            stream_v = ctypes.c_void_p(int(stream.value or 0))
            ret_v = ctypes.c_int32(0)
            keep += [stream_v, ret_v]
            ptrs += [ctypes.addressof(stream_v), ctypes.addressof(ret_v)]
            c_arr = (ctypes.c_void_p * len(ptrs))(*ptrs)
            keep.append(c_arr)
            ret_vs.append(ret_v)
            call_tup = (loaded["entry"], ctypes.addressof(c_arr), len(ptrs))
            stage_calls.append(call_tup)
            ph = str(st_spec.get("phase") or "")
            if ph:
                phase_calls.setdefault(ph, []).append(call_tup)

        def _launch_pipeline() -> None:
            for e_fn, c_addr, n_p in stage_calls:
                e_fn(c_addr, n_p)

        phase_launches: dict[str, Any] = {}
        if len(phase_calls) >= 2:
            for ph_name, ph_list in phase_calls.items():
                def _make_ph(calls=ph_list):
                    def _run() -> None:
                        for e_fn, c_addr, n_p in calls:
                            e_fn(c_addr, n_p)
                    return _run
                phase_launches[ph_name] = _make_ph()

        timings["alloc_s"] = time.perf_counter() - t_a
        return {
            "launch": _launch_pipeline,
            "phase_launches": phase_launches,
            "ret_vs": ret_vs,
            "keep": keep,
            "allocs": allocs,
            "outputs": outputs,
            "actual_in_dig": actual_in_dig,
            "regs": max_regs,
            "lmem": max_lmem,
            "smem": max_smem,
            "timings": timings,
            "stage_meta": stage_meta,
            "loaded_stages": loaded_stages,
        }
    except Exception:
        for p in allocs:
            drv.free(p)
        raise


def _summarize_times(times_us: list[float], *, measure_noise: bool) -> tuple[float, float, float, float, float | None]:
    med = round(statistics.median(times_us), 3)
    q25, q75 = np.percentile(times_us, [25, 75])
    iqr = round(float(q75 - q25), 3)
    ci_lo, ci_hi = _bootstrap_ci95(times_us)
    noise_pct = None
    if measure_noise and len(times_us) >= 6:
        a_med = statistics.median(times_us[0::2])
        b_med = statistics.median(times_us[1::2])
        noise_pct = round(abs(a_med - b_med) / max(1e-6, min(a_med, b_med)) * 100.0, 3)
    return med, iqr, ci_lo, ci_hi, noise_pct


def _execute_one_kernel(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspec: dict[str, Any],
    *,
    bundle_target: str = "",
    skip_timing: bool = False,
    capture_outputs: dict[str, np.ndarray] | None = None,
) -> tuple[KernelVerdict, dict[str, float]]:
    """Run one kernel from an unpacked bundle directory, checking CC, input digest, oracle, and CUDA-graphed timing."""
    kname = kspec["name"]
    deterministic = bool(kspec.get("deterministic", True))
    k_target = str(kspec.get("target") or bundle_target or "")
    timings = {"load_s": 0.0, "alloc_s": 0.0, "run_s": 0.0, "digest_s": 0.0}
    if k_target and not target_matches_cc(k_target, (hw.cc_major, hw.cc_minor)):
        return KernelVerdict(
            name=kname, status="hardware_mismatch", plan_hash=kspec["plan_hash"], digest="",
            all_finite=False, median_us=None, iqr_us=None, noise_pct=None,
            regs=0, lmem_bytes=0, smem_bytes=0,
            error=f"kernel targets {k_target} but host GPU is {hw.device_name} (CC {hw.cc_major}.{hw.cc_minor})",
            deterministic=deterministic,
        ), timings

    stream: ctypes.c_void_p | None = None
    hnd: dict[str, Any] | None = None
    bench_hnd: dict[str, Any] | None = None
    graph: ctypes.c_void_p | None = None
    gexec: ctypes.c_void_p | None = None
    is_pipeline = (kspec.get("kind") == "pipeline")
    try:
        stream = drv.stream_create()
        hnd = (
            _prepare_pipeline_handle(drv, hw, work, kspec, stream, for_bench=False)
            if is_pipeline
            else _prepare_kernel_handle(drv, hw, work, kspec, stream)
        )
        timings["load_s"] = hnd["timings"]["load_s"]
        timings["alloc_s"] = hnd["timings"]["alloc_s"]
        regs, lmem, smem = hnd["regs"], hnd["lmem"], hnd["smem"]
        actual_in_dig = hnd["actual_in_dig"]

        want_in_dig = kspec.get("input_digest") or ""
        if want_in_dig and actual_in_dig != want_in_dig:
            return KernelVerdict(
                name=kname, status="input_drift", plan_hash=kspec["plan_hash"], digest="",
                all_finite=False, median_us=None, iqr_us=None, noise_pct=None,
                regs=regs, lmem_bytes=lmem, smem_bytes=smem,
                error=f"input digest mismatch: got {actual_in_dig}, expected {want_in_dig}",
                deterministic=deterministic, input_digest=actual_in_dig,
            ), timings

        launch = hnd["launch"]
        ret_vs = hnd["ret_vs"]
        outputs = hnd["outputs"]

        # Pass 1: single correctness launch & immediate readback (safe for stateful kernels like argmax_step!)
        t_r = time.perf_counter()
        launch()
        drv.stream_sync(stream)
        for rv in ret_vs:
            if rv.value != 0:
                raise RuntimeError(f"kernel launch returned error {rv.value}")

        t_d = time.perf_counter()
        h = hashlib.sha256()
        all_fin = True
        per_out_metrics: dict[str, dict[str, Any]] = {}
        for pname, dt, dptr, host_arr in outputs:
            drv.dtoh(host_arr, dptr)
            if capture_outputs is not None:
                capture_outputs[pname] = host_arr.copy()
            out_bytes = np.ascontiguousarray(host_arr).tobytes()
            h.update(pname.encode())
            h.update(out_bytes)
            if dt == "bfloat16":
                fin_i = bool(np.all(np.isfinite(_bf16_u16_to_f32(host_arr))))
            elif dt in ("float32", "float16"):
                fin_i = bool(np.all(np.isfinite(host_arr)))
            else:
                fin_i = True
            all_fin = all_fin and fin_i
            if is_pipeline:
                per_out_metrics[pname] = {
                    "finite": fin_i,
                    "digest": hashlib.sha256(out_bytes).hexdigest()[:16],
                }

        oracle_checked = False
        oracle_pass: bool | None = None
        max_abs_err: float | None = None
        rel_l2_err: float | None = None
        mismatched_elems = 0
        oracle_err_msg = ""
        if kspec.get("expected_rel") and kspec.get("oracle_checks"):
            exp_path = work / kspec["expected_rel"]
            if exp_path.exists():
                with np.load(exp_path, allow_pickle=False) as z:
                    exp_dict = {k: z[k] for k in z.files}
                oracle_checked = True
                oracle_pass, max_abs_err, rel_l2_err, mismatched_elems, oracle_err_msg = _compare_outputs_vs_oracle(
                    outputs, exp_dict, kspec["oracle_checks"],
                )
                if is_pipeline:
                    for pname, dt, _, host_arr in outputs:
                        if pname in exp_dict and pname in per_out_metrics:
                            got64 = _bf16_u16_to_f32(host_arr).astype(np.float64) if dt == "bfloat16" else host_arr.astype(np.float64)
                            ref64 = exp_dict[pname].astype(np.float64)
                            diff = np.abs(got64 - ref64)
                            denom = max(1e-12, float(np.linalg.norm(ref64)))
                            per_out_metrics[pname]["max_abs"] = round(float(np.max(diff)) if diff.size else 0.0, 6)
                            per_out_metrics[pname]["rel_l2"] = round(float(np.linalg.norm(got64 - ref64) / denom) if diff.size else 0.0, 6)
        timings["digest_s"] = time.perf_counter() - t_d

        med = iqr = ci_lo = ci_hi = noise_pct = None
        timing_mode = "deferred" if skip_timing else "direct"
        if not skip_timing:
            bench_launch = launch
            if is_pipeline and (kspec.get("pipeline") or {}).get("bench_buffers"):
                loaded_stages = hnd.get("loaded_stages")
                for p in hnd["allocs"]:
                    drv.free(p)
                hnd["allocs"] = []
                bench_hnd = _prepare_pipeline_handle(
                    drv, hw, work, kspec, stream, for_bench=True, loaded_stages=loaded_stages,
                )
                timings["alloc_s"] += bench_hnd["timings"]["alloc_s"]
                bench_launch = bench_hnd["launch"]

            warmup = int(kspec.get("warmup", 5))
            reps = int(kspec.get("reps", 20))
            use_graph = bool(kspec.get("cuda_graph", True)) and reps > 0
            g_iters = max(1, int(kspec.get("graph_iters", 5)))
            for _ in range(warmup):
                bench_launch()
            drv.stream_sync(stream)

            if use_graph:
                try:
                    graph, gexec = drv.capture_graph(stream, bench_launch, g_iters)
                    drv.stream_sync(stream)
                    timing_mode = "cuda_graph"
                except Exception:
                    drv.graph_destroy(graph, gexec)
                    graph = gexec = None
                    timing_mode = "direct"

            e0, e1 = drv.event_create(), drv.event_create()
            times_us: list[float] = []
            try:
                for _ in range(reps):
                    drv.event_record(e0, stream)
                    if gexec is not None:
                        drv.graph_launch(gexec, stream)
                    else:
                        bench_launch()
                    drv.event_record(e1, stream)
                    drv.event_sync(e1)
                    div = float(g_iters) if gexec is not None else 1.0
                    times_us.append(drv.event_elapsed_ms(e0, e1) * 1000.0 / div)
            finally:
                drv.event_destroy(e0)
                drv.event_destroy(e1)
            if times_us:
                med, iqr, ci_lo, ci_hi, noise_pct = _summarize_times(
                    times_us, measure_noise=bool(kspec.get("measure_noise")),
                )
        phase_times: dict[str, float] = {}
        if is_pipeline and not skip_timing and reps > 0:
            ph_map = (bench_hnd or hnd).get("phase_launches") or {}
            if len(ph_map) >= 2:
                ph_reps = max(5, min(15, reps))
                e0, e1 = drv.event_create(), drv.event_create()
                try:
                    for ph_name, ph_fn in ph_map.items():
                        for _ in range(min(3, warmup)):
                            ph_fn()
                        drv.stream_sync(stream)
                        ptimes: list[float] = []
                        for _ in range(ph_reps):
                            drv.event_record(e0, stream)
                            ph_fn()
                            drv.event_record(e1, stream)
                            drv.event_sync(e1)
                            ptimes.append(drv.event_elapsed_ms(e0, e1) * 1000.0)
                        if ptimes:
                            phase_times[ph_name] = round(statistics.median(ptimes), 3)
                finally:
                    drv.event_destroy(e0)
                    drv.event_destroy(e1)
        timings["run_s"] = (time.perf_counter() - t_r) - timings["digest_s"]

        if not all_fin:
            status = "nonfinite"
        elif oracle_checked and not oracle_pass:
            status = "mismatch"
        else:
            status = "ok"
        stage_metrics = (
            {
                "stages": hnd.get("stage_meta") or {},
                "outputs": per_out_metrics,
                **({"phases_us": phase_times} if phase_times else {}),
            }
            if is_pipeline
            else None
        )
        return KernelVerdict(
            name=kname,
            status=status,
            plan_hash=kspec["plan_hash"],
            digest=h.hexdigest()[:16],
            all_finite=all_fin,
            median_us=med,
            iqr_us=iqr,
            noise_pct=noise_pct,
            regs=regs,
            lmem_bytes=lmem,
            smem_bytes=smem,
            error=oracle_err_msg,
            oracle_checked=oracle_checked,
            oracle_pass=oracle_pass,
            max_abs_err=round(max_abs_err, 6) if max_abs_err is not None else None,
            rel_l2_err=round(rel_l2_err, 6) if rel_l2_err is not None else None,
            mismatched_elems=mismatched_elems,
            deterministic=deterministic,
            input_digest=actual_in_dig,
            ci95_low_us=ci_lo,
            ci95_high_us=ci_hi,
            timing_mode=timing_mode,
            stage_metrics=stage_metrics,
        ), timings
    except Exception as exc:
        return KernelVerdict(
            name=kname, status="error", plan_hash=kspec["plan_hash"], digest="",
            all_finite=False, median_us=None, iqr_us=None, noise_pct=None,
            regs=0, lmem_bytes=0, smem_bytes=0,
            error=f"{type(exc).__name__}: {exc}",
            deterministic=deterministic,
        ), timings
    finally:
        drv.graph_destroy(graph, gexec)
        if bench_hnd is not None:
            for p in bench_hnd["allocs"]:
                drv.free(p)
        if hnd is not None:
            for p in hnd["allocs"]:
                drv.free(p)
        drv.stream_destroy(stream)


def _execute_interleaved_group(
    drv: _CudaDriver,
    hw: HardwareInfo,
    work: Path,
    kspecs: list[tuple[int, dict[str, Any]]],
) -> tuple[dict[int, dict[str, Any]], float]:
    """Time a group of kernels or multi-stage pipelines in alternating A/B/C/C/B/A CUDA-graphed rounds."""
    t_r = time.perf_counter()
    stream: ctypes.c_void_p | None = None
    handles: list[dict[str, Any]] = []
    e0 = e1 = None
    try:
        stream = drv.stream_create()
        for idx, kspec in kspecs:
            hnd = (
                _prepare_pipeline_handle(drv, hw, work, kspec, stream, for_bench=True)
                if kspec.get("kind") == "pipeline"
                else _prepare_kernel_handle(drv, hw, work, kspec, stream)
            )
            launch = hnd["launch"]
            warmup = int(kspec.get("warmup", 5))
            for _ in range(warmup):
                launch()
            drv.stream_sync(stream)
            use_graph = bool(kspec.get("cuda_graph", True))
            g_iters = max(1, int(kspec.get("graph_iters", 5)))
            graph = gexec = None
            mode = "interleaved_direct"
            if use_graph:
                try:
                    graph, gexec = drv.capture_graph(stream, launch, g_iters)
                    drv.stream_sync(stream)
                    mode = "interleaved_graph"
                except Exception:
                    drv.graph_destroy(graph, gexec)
                    graph = gexec = None
                    mode = "interleaved_direct"
            handles.append({
                "idx": idx,
                "kspec": kspec,
                "hnd": hnd,
                "launch": launch,
                "graph": graph,
                "gexec": gexec,
                "g_iters": g_iters if gexec is not None else 1,
                "mode": mode,
                "samples": [],
            })

        reps = max(1, max(int(ks.get("reps", 20)) for _, ks in kspecs))
        e0, e1 = drv.event_create(), drv.event_create()
        for rep in range(reps):
            order = handles if (rep % 2 == 0) else list(reversed(handles))
            for item in order:
                drv.event_record(e0, stream)
                if item["gexec"] is not None:
                    drv.graph_launch(item["gexec"], stream)
                else:
                    item["launch"]()
                drv.event_record(e1, stream)
                drv.event_sync(e1)
                item["samples"].append(drv.event_elapsed_ms(e0, e1) * 1000.0 / float(item["g_iters"]))

        out: dict[int, dict[str, Any]] = {}
        for item in handles:
            med, iqr, ci_lo, ci_hi, noise_pct = _summarize_times(
                item["samples"], measure_noise=bool(item["kspec"].get("measure_noise")),
            )
            out[item["idx"]] = {
                "median_us": med,
                "iqr_us": iqr,
                "ci95_low_us": ci_lo,
                "ci95_high_us": ci_hi,
                "noise_pct": noise_pct,
                "timing_mode": item["mode"],
            }
        return out, (time.perf_counter() - t_r)
    finally:
        if e0 is not None:
            drv.event_destroy(e0)
        if e1 is not None:
            drv.event_destroy(e1)
        for item in handles:
            drv.graph_destroy(item["graph"], item["gexec"])
            for p in item["hnd"]["allocs"]:
                drv.free(p)
        drv.stream_destroy(stream)


def _bundle_interleave_groups(meta: dict[str, Any], verdicts: list[KernelVerdict]) -> dict[str, list[int]]:
    """Group passing kernel indices by ``interleave_group`` when interleaved benchmarking is requested."""
    default_inter = bool(meta.get("interleaved", False))
    groups: dict[str, list[int]] = {}
    for idx, (kspec, kv) in enumerate(zip(meta["kernels"], verdicts, strict=True)):
        if kv.status != "ok":
            continue
        grp = str(kspec.get("interleave_group") or ("default" if default_inter else ""))
        if grp:
            groups.setdefault(grp, []).append(idx)
    return groups


def _kernel_targets_ok(meta: dict[str, Any], cc: tuple[int, int]) -> bool:
    """True if every kernel's target (or bundle target fallback) is compatible with ``cc``."""
    b_tgt = str(meta.get("target") or "")
    ks = meta.get("kernels") or []
    if not ks:
        return target_matches_cc(b_tgt, cc) if b_tgt else True
    return all(target_matches_cc(str(k.get("target") or b_tgt), cc) for k in ks)


def execute_bundle_inprocess(bundle_bytes: bytes, *, runtime_libs: list[str] | None = None) -> Verdict:
    """Unpack a bundle, verify hardware CC, run all kernels via ctypes + libcuda, and return ``Verdict``."""
    stages: dict[str, float] = {}
    t_s = time.perf_counter()
    bid = hashlib.sha256(bundle_bytes).hexdigest()
    work = Path(tempfile.mkdtemp(prefix="sleek-run-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
            tf.extractall(work, filter="data")
        meta = json.loads((work / "bundle.json").read_text())
        target = meta["target"]
        stages["unpack_s"] = round(time.perf_counter() - t_s, 4)

        t_s = time.perf_counter()
        _rt = _load_runtime_libs(runtime_libs)
        drv = _CudaDriver()
        hw = drv.hardware_info()
        stages["driver_init_s"] = round(time.perf_counter() - t_s, 4)

        t_s = time.perf_counter()
        ok_cc = _kernel_targets_ok(meta, (hw.cc_major, hw.cc_minor))
        stages["guard_s"] = round(time.perf_counter() - t_s, 4)
        if not ok_cc:
            ks = tuple(
                KernelVerdict(
                    k["name"], "hardware_mismatch", k["plan_hash"], "", False, None, None, None, 0, 0, 0,
                    f"bundle targets {k.get('target') or target} but host GPU is {hw.device_name} (CC {hw.cc_major}.{hw.cc_minor})",
                    deterministic=bool(k.get("deterministic", True)),
                )
                for k in meta["kernels"]
            )
            return Verdict(bid, target, "hardware_mismatch", hw, stages, ks,
                           f"hardware mismatch: expected {target}, found {hw.sm_arch} ({hw.device_name})")

        has_inter = bool(meta.get("interleaved")) or any(k.get("interleave_group") for k in meta["kernels"])
        load_total = alloc_total = run_total = dig_total = 0.0
        verdicts: list[KernelVerdict] = []
        for kspec in meta["kernels"]:
            skip_t = has_inter and bool(kspec.get("interleave_group") or meta.get("interleaved"))
            kv, tm = _execute_one_kernel(drv, hw, work, kspec, bundle_target=target, skip_timing=skip_t)
            load_total += tm["load_s"]
            alloc_total += tm["alloc_s"]
            run_total += tm["run_s"]
            dig_total += tm["digest_s"]
            verdicts.append(kv)
        if has_inter:
            from dataclasses import replace as _dc_replace

            for _grp, idxs in _bundle_interleave_groups(meta, verdicts).items():
                if len(idxs) >= 2:
                    updated, dt_s = _execute_interleaved_group(drv, hw, work, [(i, meta["kernels"][i]) for i in idxs])
                    run_total += dt_s
                    for i, upd in updated.items():
                        verdicts[i] = _dc_replace(verdicts[i], **upd)
                elif len(idxs) == 1:
                    i = idxs[0]
                    kv_t, tm_t = _execute_one_kernel(drv, hw, work, meta["kernels"][i], bundle_target=target, skip_timing=False)
                    run_total += tm_t["run_s"]
                    verdicts[i] = kv_t
        stages["load_s"] = round(load_total, 4)
        stages["alloc_s"] = round(alloc_total, 4)
        stages["run_s"] = round(run_total, 4)
        stages["digest_s"] = round(dig_total, 4)
        ref_k = str(meta.get("ref_kernel", "") or "")
        if ref_k:
            from dataclasses import replace as _dc_replace
            ref_us = next((v.median_us for v in verdicts if v.name == ref_k and v.median_us and v.median_us > 0), None)
            if ref_us is not None:
                verdicts = [
                    _dc_replace(v, ratio_to_ref=round(v.median_us / ref_us, 4)) if v.median_us is not None else v
                    for v in verdicts
                ]
        overall = "ok" if all(v.status == "ok" for v in verdicts) else "failed"
        return Verdict(bid, target, overall, hw, stages, tuple(verdicts), ref_kernel=ref_k)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _worker_loop(work_dir: str) -> int:
    """Persistent GPU worker loop reading kernel indices on stdin and writing JSON-line verdicts on stdout."""
    return run_worker_loop(
        work_dir,
        load_runtime_libs=_load_runtime_libs,
        kernel_targets_ok=_kernel_targets_ok,
        execute_one_kernel=_execute_one_kernel,
        execute_interleaved_group=_execute_interleaved_group,
    )


def run_bundle_watched(
    bundle_bytes: bytes,
    *,
    timeout_s: float = 30.0,
    runtime_libs: list[str] | None = None,
    max_respawns: int = 3,
    on_verdict=None,
) -> Verdict:
    """Execute a bundle through a persistent GPU worker with per-kernel watchdog & sticky-CUDA-error respawn."""
    return run_bundle_watched_impl(
        bundle_bytes,
        runner_script=Path(__file__).resolve(),
        is_cuda_error_msg=_is_cuda_error_msg,
        bundle_interleave_groups=_bundle_interleave_groups,
        timeout_s=timeout_s,
        runtime_libs=runtime_libs,
        max_respawns=max_respawns,
        on_verdict=on_verdict,
    )


def _cli() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        return _worker_loop(sys.argv[2])
    if len(sys.argv) != 3:
        raise SystemExit("usage: runner.py <bundle.tar.gz> <verdict.json> | runner.py --worker <work_dir>")
    bbytes = Path(sys.argv[1]).read_bytes()
    v = execute_bundle_inprocess(bbytes)
    Path(sys.argv[2]).write_text(json.dumps(v.to_dict(), indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
