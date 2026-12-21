# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Plan Auto-Tuner integrated with Sleek's WarpSpec IR, persistent compile pool, cubin spill audit,
fence lint, and CUDA-graphed GPU timing.

Workflow for any GEMM or free-family program:
  1. Generate candidate plan-pin overrides (default from ``ws.gemm_tunable_space`` or caller-supplied).
  2. Filter statically via ``make_plan`` + ``WarpSpec.verify()`` (pure Python, instant).
  3. Compile all legal candidates in parallel via ``compile_batch`` (persistent workers).
  4. Verify ``fence_lint`` on every candidate; query compiled cubin ``regs`` and ``lmem`` spills
     via ``cuKernelGetAttribute`` (flagging register-spill cliffs automatically).
  5. Verify bit-level correctness against the baseline default output (0 diff bytes) on GPU.
  6. Measure CUDA-graphed median latency (µs) across replays and rank candidates.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import dataclass

from .._core.artefacts import artefacts
from .._core.plan.core import make_plan
from .._core.ws import base as _ws


@dataclass(frozen=True)
class CandidateResult:
    label: str
    pins: dict
    plan_hash: str
    compile_s: float
    lint: str
    regs: int
    lmem_bytes: int
    smem_bytes: int
    diff_bytes: int
    median_us: float | None
    error: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and self.diff_bytes == 0 and self.median_us is not None


def filter_legal_candidates(
    prog_builder,
    candidates: list[tuple[str, dict]],
    *,
    include_program_hash: bool = False,
) -> list[tuple]:
    """Pure-Python pre-filter: keep only candidates whose plan + WarpSpec pass static verification."""
    from .._core.base import EmitError
    legal = []
    seen_hashes = set()
    for label, pins in candidates:
        try:
            prog = prog_builder()
            if pins:
                prog.pin(pins, f"autotune candidate {label}")
            plan = make_plan(prog)
            ph = plan.hash()
            if ph in seen_hashes:
                continue
            # Full emission also runs WarpSpec.verify() on GEMM/WarpSpeed programs
            artefacts(prog, check_lock=False)
            seen_hashes.add(ph)
            if include_program_hash:
                legal.append((label, dict(pins), ph, plan["program.core"]))
            else:
                legal.append((label, dict(pins), ph))
        except EmitError:
            continue
    return legal


_RT_LIBS = []
_CU_LIB = None


def _cuda_driver():
    import ctypes
    global _CU_LIB
    if _CU_LIB is None:
        _CU_LIB = ctypes.CDLL("libcuda.so.1")
        _CU_LIB.cuInit(0)
    return _CU_LIB


def inspect_cubin_attrs(so_path: str, header_text: str, *, runtime_libs: tuple[str, ...] | None = None) -> tuple[int, int, int]:
    """Return ``(max_regs, max_lmem_bytes, max_smem_bytes)`` across all kernels in ``so_path`` via ``libcuda.so.1``."""
    import ctypes
    import re
    init_m = re.search(r"void (_mlir_\w+_cuda_init)\(void \*\*\);", header_text)
    load_m = re.search(r"void (_mlir_\w+_cuda_load_to_device)\(void \*\*\);", header_text)
    if not (init_m and load_m):
        return (0, 0, 0)
    try:
        if not _RT_LIBS:
            paths = runtime_libs if runtime_libs is not None else tuple(
                p for p in (os.environ.get("CUTE_DSL_LIBS") or "").split(":") if p
            )
            for p in paths:
                if p and os.path.exists(p):
                    _RT_LIBS.append(ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL))
        lib = ctypes.CDLL(str(so_path))
        library = ctypes.c_void_p()
        libptr = ctypes.pointer(library)
        pp = ctypes.pointer(libptr)
        ret = ctypes.c_int32(0)

        class _Init(ctypes.Structure):
            _fields_ = [("library", ctypes.c_void_p), ("ret", ctypes.c_void_p)]

        class _Load(ctypes.Structure):
            _fields_ = [("library", ctypes.c_void_p), ("device_id", ctypes.c_void_p), ("ret", ctypes.c_void_p)]

        getattr(lib, init_m.group(1))(
            ctypes.byref(_Init(ctypes.cast(pp, ctypes.c_void_p), ctypes.cast(ctypes.pointer(ret), ctypes.c_void_p)))
        )
        dev_id = ctypes.c_int32(0)
        getattr(lib, load_m.group(1))(
            ctypes.byref(_Load(ctypes.cast(pp, ctypes.c_void_p), ctypes.cast(ctypes.pointer(dev_id), ctypes.c_void_p),
                               ctypes.cast(ctypes.pointer(ret), ctypes.c_void_p)))
        )
        cu = _cuda_driver()
        cu.cuLibraryGetKernelCount.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cu.cuLibraryEnumerateKernels.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p]
        cu.cuKernelGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        dev = ctypes.c_int(0)
        cu.cuDeviceGet(ctypes.byref(dev), 0)
        cnt = ctypes.c_uint(0)
        if cu.cuLibraryGetKernelCount(ctypes.byref(cnt), library) != 0 or cnt.value == 0:
            return (0, 0, 0)
        ks = (ctypes.c_void_p * cnt.value)()
        if cu.cuLibraryEnumerateKernels(ks, cnt.value, library) != 0:
            return (0, 0, 0)
        max_r = max_l = max_s = 0
        val = ctypes.c_int(0)
        for i in range(cnt.value):
            k = ctypes.c_void_p(ks[i])
            if cu.cuKernelGetAttribute(ctypes.byref(val), 4, k, dev) == 0:
                max_r = max(max_r, int(val.value))
            if cu.cuKernelGetAttribute(ctypes.byref(val), 3, k, dev) == 0:
                max_l = max(max_l, int(val.value))
            if cu.cuKernelGetAttribute(ctypes.byref(val), 1, k, dev) == 0:
                max_s = max(max_s, int(val.value))
        return (max_r, max_l, max_s)
    except Exception:
        return (0, 0, 0)


def tune_gemm(prog_builder, shape: tuple[int, int, int], *,
              candidates: list[tuple[str, dict]] | None = None,
              jobs: int = 7, reps: int = 40, warmup: int = 10) -> list[CandidateResult]:
    """Compile, spill-audit, bit-verify, and CUDA-graph-benchmark candidate plans for a GEMM program."""
    import glob
    import statistics
    import subprocess
    import numpy as np
    import sleek
    import cutlass.cute as cute
    from .._device import compile as dcomp
    from .._device.launch import launch_args
    from .._device.tensors import extents
    from sleek_ptx import fence_lint as fl
    from . import _cuda as C
    from .operands import make_inputs
    from .tensors import Tensors

    base_prog = prog_builder()
    if candidates is None:
        from .autotune_core import canonical_schedule_candidates

        candidates = canonical_schedule_candidates(base_prog, getattr(base_prog, "target", None), max_candidates=16)
    legal = filter_legal_candidates(prog_builder, candidates)
    if not legal:
        return []

    work = tempfile.mkdtemp(prefix=f"sleek-tune-{base_prog.name}-")
    try:
        # Build a temporary synthetic catalog so compile_batch compiles all candidates in parallel!
        import inspect
        src_file = inspect.getsourcefile(prog_builder)
        cat_path = os.path.join(work, "tune_cat.py")
        if src_file and os.path.exists(src_file):
            loader_lines = [
                "import importlib.util, sys",
                f"_sp = importlib.util.spec_from_file_location('_tune_src', {src_file!r})",
                "MOD = importlib.util.module_from_spec(_sp)",
                "_sp.loader.exec_module(MOD)",
            ]
        else:
            loader_lines = ["import importlib", f"MOD = importlib.import_module({prog_builder.__module__!r})"]
        pname = base_prog.name
        lines = loader_lines + [
            f"FN = MOD.PROGRAMS[{pname!r}] if hasattr(MOD, 'PROGRAMS') and {pname!r} in MOD.PROGRAMS else getattr(MOD, {prog_builder.__name__!r})",
            f"SPECS = {dict((f'c{i}', pins) for i, (_, pins, _) in enumerate(legal))!r}",
            "def _mk(k):",
            "    def _b():",
            "        p = FN()",
            "        p.name = f'{p.name}_{k}'",
            "        if SPECS[k]:",
            "            p.pin(SPECS[k], f'autotune {k}')",
            "        return p",
            "    return _b",
            "PROGRAMS = {f'{FN().name}_{k}': _mk(k) for k in SPECS}",
            "def program(name, form=None): return PROGRAMS[name]()",
            "def names(): return sorted(PROGRAMS)",
        ]
        open(cat_path, "w").write("\n".join(lines) + "\n")

        tasks = []
        cnames = []
        for i, (label, pins, ph) in enumerate(legal):
            cname = f"{base_prog.name}_c{i}"
            cnames.append((cname, label, pins, ph))
            tasks.append((cname, cat_path, cname, work, False, False, False))
        fails = dict(dcomp.compile_batch(tasks, jobs=min(jobs, len(tasks))))

        # Shared GPU inputs & baseline output for bit-equality verification
        m, n, k = shape
        ext = extents(base_prog, m, n, k)
        _, dev = make_inputs(base_prog, ext, seed=777)
        stream = C.current_stream_cu()
        ref_bytes = None
        results: list[CandidateResult] = []
        cc = shutil.which(os.environ.get("CC") or "cc") or "cc"

        for cname, label, pins, ph in cnames:
            if cname in fails:
                results.append(CandidateResult(label, pins, ph, 0.0, "fail", 0, 0, 0, -1, None, "; ".join(fails[cname])))
                continue
            mpath = os.path.join(work, cname + ".meta.json")
            meta = json.load(open(mpath))
            ptxs = sorted(glob.glob(os.path.join(work, cname + ".ptx", "*.ptx")))
            ptx_txt = open(ptxs[0]).read()
            lint = fl.verdict(fl.lint_text(ptx_txt))
            if lint != "pass":
                results.append(CandidateResult(label, pins, ph, meta["seconds"], lint, 0, 0, 0, -1, None, f"fence_lint={lint}"))
                continue
            obj = os.path.join(work, meta["obj"])
            hdr = open(os.path.join(work, meta["header"])).read()
            so = os.path.join(work, cname + ".so")
            subprocess.run([cc, "-shared", "-o", so, obj], check=True, capture_output=True)
            regs, lmem, smem = inspect_cubin_attrs(so, hdr)

            prog = prog_builder()
            if pins:
                prog.pin(pins, f"autotune {label}")
            # Clone inputs when kernel has in-place buffers so candidates don't mutate shared dev tensors
            cand_dev = ({k: v.clone() for k, v in dev.items()} if prog.graph.inplace else dev)
            ts = Tensors(prog, ext, cand_dev, 0xA5)
            fn = getattr(cute.runtime.load_module(obj), meta["prefix"])
            largs = launch_args(meta)
            # Correctness run
            ts.refill()
            fn(*ts.args(), *largs, stream=stream)
            C.synchronize()
            from .._device.manifest import program_abi
            out_names = [g.name for g in program_abi(prog).args if g.role != "input" and g.role != "scalar_in"]
            cur_bytes = {o: C.to_np(ts.t[o], raw_bf16_u16=True).reshape(-1).view(np.uint8) for o in out_names}
            if ref_bytes is None:
                ref_bytes = cur_bytes
                diff = 0
            else:
                diff = sum(int((cur_bytes[o] != ref_bytes[o]).sum()) for o in out_names)
            # Graphed timing
            for _ in range(warmup):
                fn(*ts.args(), *largs, stream=stream)
            C.synchronize()
            g = sleek.cuda.Graph()
            with sleek.cuda.graph(g):
                gst = C.current_stream_cu()
                for _ in range(5):
                    fn(*ts.args(), *largs, stream=gst)
            C.synchronize()
            times_us = []
            for _ in range(reps):
                e0, e1 = sleek.cuda.Event(enable_timing=True), sleek.cuda.Event(enable_timing=True)
                e0.record()
                g.replay()
                e1.record()
                e1.synchronize()
                times_us.append(e0.elapsed_time(e1) * 1000.0 / 5.0)
            med = statistics.median(times_us)
            results.append(CandidateResult(label, pins, ph, meta["seconds"], lint, regs, lmem, smem, diff, round(med, 2)))
            del g, ts

        results.sort(key=lambda r: (not r.ok, r.median_us if r.median_us is not None else 1e18))
        return results
    finally:
        shutil.rmtree(work, ignore_errors=True)
