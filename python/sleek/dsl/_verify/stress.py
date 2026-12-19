# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The stage-release stress gate: does an emitted kernel race?  ([ev:stage-release-race], [ev:stress-gate])

  python -m sleek.dsl stress NAME [NAME ...] [--reps 64] [--load 1024] [--k K1,K2] [--log FILE]

For each program the gate emits four kernels from its plan:

  N, M          the plan as it is, with the tile order pinned to raster N / raster M
  N:ctl, M:ctl  the same with ``recipe.release_fence = False`` -- the negative control

builds them on the CPU, then runs (through the runner hook, class "heavy": sustained load) each at
M x N = 32768 x 3072 with (S + 1) and 3S K tiles (S = the plan's operand stages: those counts provoke
the race in the two-stage ping-pong kernels), ``--reps`` runs per (kernel, K), with ``--load`` MiB copied
device-to-device on a side stream launched just before every run (load on the other SMs is what makes a
light epilogue race).  Every byte of every output is compared with a reference: the first quiet (no-load)
run of kernel N at that K, which the quiet run of kernel M must equal too (the order moves tiles between
CTAs, never an element's arithmetic).  Outputs are refilled with 0xA5 (taps with 0) before every run.

Verdict per program.  A kernel ships when the fence lint (sleek/dsl/_tools/fence_lint.py) passes kernels N and
M and fails both unfenced controls, and neither kernel had a bad run: SHIP.  The gate's runs are
supporting evidence, recorded with the controls' failure counts -- "race seen in the controls" when a
control failed, "race not seen" when neither did (the gate's power to see a race moves with epilogue
timing between builds; the lint's verdict does not).  A kernel with a bad run is RACY (exit 1); a lint
that passes a control or fails a kernel is LINT FAILS (exit 1).  A program that pins
``recipe.release_fence = False`` is racy by its plan: its kernels are its controls.
"""
import argparse
import re
import importlib.util
import json
import os
import subprocess
import sys
import time

from .._core.paths import BUILD

OUT = os.path.join(BUILD, "stress")
VARIANTS = {"N": (("raster", "N"), None), "M": (("raster", "M"), None),
            "N:ctl": (("raster", "N"), False), "M:ctl": (("raster", "M"), False)}
MN = (32768, 3072)
_CAT = {}


def program(spec):
    return _CAT["cat"].program(spec)


def tag(spec):
    return re.sub(r"[^A-Za-z0-9]", "_", spec.rsplit(":", 1)[-1] if ":" in spec else spec)


def obj(spec, v):
    return f"{tag(spec)}__{v.replace(':', '_')}"


def plan_of(spec, v):
    from .._core.plan.core import make_plan
    order, fence = VARIANTS[v]
    ov = {"tile_order": order}
    if fence is not None:
        ov["recipe.release_fence"] = fence
    prog = program(spec)
    return prog, make_plan(prog, overrides=ov)


def build(args):
    from .._core.emit.sm12x.gemm import emit
    from .._device.manifest import program_abi
    os.makedirs(OUT, exist_ok=True)
    man_path = os.path.join(OUT, "manifest.json")
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}
    jobs = []
    for spec in args.names:
        ent = {}
        for v in VARIANTS:
            prog, plan = plan_of(spec, v)
            path = os.path.join(OUT, obj(spec, v) + ".py")
            open(path, "w").write(emit(prog, plan))
            ent[v] = {"module": path, "obj": os.path.join(OUT, obj(spec, v) + ".o"), "prefix": obj(spec, v),
                      "mac": "launch" if plan["max_active_clusters"] == "launch" else None,
                      "plan": plan.hash(), "release_fence": plan["recipe.release_fence"],
                      "tile_order": list(plan["tile_order"]), "stages": plan[f"stages.{program_abi(prog).channel_name}"],
                      "bK": plan["tile_mnk"][2], "shape": plan["shape"]}
            jobs.append((spec, v, path))
        manifest[spec] = ent
    procs = []
    for spec, v, path in jobs:
        while len([p for p in procs if p[2].poll() is None]) >= args.jobs:
            time.sleep(0.5)
        ptxdir = os.path.join(OUT, obj(spec, v) + ".ptx.d")
        import shutil
        shutil.rmtree(ptxdir, ignore_errors=True)
        os.makedirs(ptxdir)                       # the DSL does not create its dump directory
        procs.append((spec, v, subprocess.Popen([sys.executable, "-m", f"{__package__.rsplit('.', 1)[0]}._verify.stress", "compile-one", path,
                                                 os.path.join(OUT, obj(spec, v))],
                                                env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "CUTE_DSL_KEEP": "ptx",
                                                     "CUTE_DSL_DUMP_DIR": ptxdir, "CUTE_DSL_NO_CACHE": "1"})))
    bad = 0
    for spec, v, p in procs:
        rc = p.wait()
        bad += rc != 0
        print(f"[gate-build] {spec} {v}: {'OK' if rc == 0 else 'FAILED'}", flush=True)
    lint_all(manifest, args.names)
    json.dump(manifest, open(man_path, "w"), indent=1)
    return bad == 0


def lint_all(manifest, names):
    """The fence lint on every variant's PTX -- the kernels must pass, the controls fail."""
    import glob
    from .._tools import fence_lint as fl
    for spec in names:
        for v, e in manifest[spec].items():
            ptx = sorted(glob.glob(os.path.join(OUT, e["prefix"] + ".ptx.d", "*.ptx")))
            e["lint"] = fl.verdict(fl.lint_text(open(ptx[0]).read())) if ptx else "no ptx"
        print(f"[gate-lint] {spec}: " + ", ".join(f"{v} {e['lint']}" for v, e in manifest[spec].items()), flush=True)


def compile_one(path, out):
    import cutlass.cute as cute
    import cuda.bindings.driver as cuda_driver
    sp = importlib.util.spec_from_file_location("gate_kernel", path)
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    t0 = time.time()
    host = mod.make_kernel(allow_racy=mod.RACY)       # the controls are racy by construction
    fn = cute.compile[cute.FrontendNext](host, *mod.example_args(512, 512, 512), mod.MAX_ACTIVE_CLUSTERS,
                                         cuda_driver.CUstream(0))
    name = os.path.basename(out)
    fn.export_to_c(file_path=os.path.dirname(out), file_name=name, function_prefix=name)
    print(f"[gate-compile] {name}: {time.time() - t0:.1f} s", flush=True)


# ------------------------------------------------------------------------------------- run
def run(args):
    import numpy as np
    import sleek
    import cutlass.cute as cute
    from .._device.launch import launch_args
    from .._device.tensors import extents
    from . import _cuda as C
    from .tensors import Tensors
    from .operands import make_inputs
    manifest = json.load(open(os.path.join(OUT, "manifest.json")))
    stream = C.current_stream_cu()
    side = sleek.cuda.Stream()
    hog = (sleek.zeros((args.load << 20,), dtype=sleek.uint8, device="cuda"),
           sleek.zeros((args.load << 20,), dtype=sleek.uint8, device="cuda")) if args.load else None
    m, n = MN
    all_ok = True
    log = []
    for spec in args.names:
        ent = manifest[spec]
        prog = program(spec)
        fns = {v: getattr(cute.runtime.load_module(e["obj"]), e["prefix"]) for v, e in ent.items()}
        racy_plan = ent["N"]["release_fence"] is False
        S, bK = ent["N"]["stages"], ent["N"]["bK"]
        ks = sorted({(S + 1) * bK, 3 * S * bK}) if not args.k else [int(x) for x in args.k.split(",")]
        bad_runs = {v: 0 for v in VARIANTS}
        quiet_equal = True
        for k in ks:
            ext = extents(prog, m, n, k)
            _, dev = make_inputs(prog, ext, seed=11)
            outs = Tensors(prog, ext, dev, 0xA5)

            def launch(v):
                outs.refill()
                if hog is not None and args.load_on:
                    side.wait_stream(sleek.cuda.current_stream())
                    with sleek.cuda.stream(side):
                        hog[1].copy_(hog[0])
                fns[v](*outs.args(), *launch_args(ent[v]), stream=stream)
                C.synchronize()

            def snapshot():
                return {nm: C.to_np(outs.t[nm], raw_bf16_u16=True).view(np.uint8).copy() for nm in outs.outputs}

            args.load_on = False
            launch("N")
            ref = snapshot()
            launch("M")
            got_m = snapshot()
            same = all(np.array_equal(ref[nm], got_m[nm]) for nm in ref)
            quiet_equal &= same
            args.load_on = True
            for v in VARIANTS:
                bad, tiles = [], 0
                t0 = time.time()
                for rep in range(args.reps):
                    launch(v)
                    nb = 0
                    for nm in outs.outputs:
                        t = outs.t[nm]
                        cur_b = C.to_np(t, raw_bf16_u16=True).view(np.uint8)
                        d = cur_b != ref[nm]
                        if t.ndim == 3 and t.shape[0] == m:              # [M, N(, bytes), 1] data
                            dm = d.reshape(m, -1)
                            w = dm.shape[1] // n
                            tl = dm.reshape(m // 128, 128, n // 128, 128 * w).any(axis=3).any(axis=1)
                            nb = max(nb, int(tl.sum()))
                        elif bool(d.any()):
                            nb = max(nb, 1)
                    if nb:
                        bad.append((rep, nb))
                        tiles += nb
                bad_runs[v] += len(bad)
                rec = dict(program=spec, variant=v, k=k, k_tiles=k // bK, reps=args.reps, load_mib=args.load,
                           bad_runs=len(bad), bad_tiles=tiles, first=bad[:6], seconds=round(time.time() - t0, 1))
                log.append(rec)
                print(f"[gate] {spec} {v:>6} mnk=({m},{n},{k}) ({k // bK} K tiles, S={S}): {len(bad):3d} of "
                      f"{args.reps} runs bad, {tiles} bad tiles; (rep, tiles) {bad[:6]}", flush=True)
        kern_bad = bad_runs["N"] + bad_runs["M"]
        ctl_bad = (bad_runs["N:ctl"], bad_runs["M:ctl"])
        lint = {v: e.get("lint") for v, e in ent.items()}
        lint_ok = (lint.get("N") == lint.get("M") == "pass" and lint.get("N:ctl") == lint.get("M:ctl") == "fail")
        if racy_plan:
            verdict = "RACY BY PLAN (recipe.release_fence pinned False)" + (
                f": {kern_bad} bad runs" if kern_bad else ": no bad run, but the gate's controls are the kernel")
            ok = False
        elif kern_bad:
            verdict, ok = f"RACY: {kern_bad} bad runs of the kernel", False
        elif not lint_ok:
            verdict, ok = (f"LINT FAILS: the lint must pass the kernels and fail the controls ({lint}); gate "
                           f"evidence: controls {ctl_bad[0]} + {ctl_bad[1]} bad runs of {len(ks) * args.reps} each"), False
        else:
            seen = (f"race seen in the controls ({ctl_bad[0]} + {ctl_bad[1]} bad runs of {len(ks) * args.reps} each)"
                    if max(ctl_bad) else f"race not seen in the controls (0 + 0 of {len(ks) * args.reps} each)")
            verdict, ok = (f"SHIP: the lint passes the kernels and fails the controls; gate evidence: kernel 0 bad runs "
                           f"of {2 * len(ks) * args.reps}, {seen}"), True
        if not quiet_equal:
            verdict, ok = verdict + "; QUIET RUNS OF ORDERS N AND M DIFFER", False
        all_ok &= ok
        log.append(dict(program=spec, verdict=verdict))
        print(f"[gate] {spec}: {verdict}", flush=True)
    if args.log:
        with open(args.log, "a") as f:
            for r in log:
                f.write(json.dumps(r) + "\n")
    print(f"[gate] {'PASS' if all_ok else 'FAIL'}", flush=True)
    return all_ok


def main(cat, argv, jobs=4):
    """python -m sleek.dsl stress NAME ... [--reps N] [--load MiB] [--k K1,K2] [--log FILE]: build the four
    variants on the CPU, then run the gate through the runner hook (class "heavy")."""
    from . import runner
    _CAT["cat"] = cat
    p = argparse.ArgumentParser(prog="python -m sleek.dsl stress")
    p.add_argument("names", nargs="+")
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--load", type=int, default=1024, help="MiB copied on a side stream before each run")
    p.add_argument("--k", default="", help="override the K values (comma separated)")
    p.add_argument("--log", default="")
    args = p.parse_args(argv)
    args.jobs = jobs
    if not build(args):
        return 1
    pkg = __package__.rsplit(".", 1)[0]
    cmd = [sys.executable, "-u", "-m", f"{pkg}._verify.stress", "--child", cat.__file__, *args.names,
           "--reps", str(args.reps), "--load", str(args.load)] + (["--k", args.k] if args.k else []) + \
        (["--log", args.log] if args.log else [])
    return runner.run_gpu(cmd, cls="heavy", mem_gib=10, label=f"stress gate {' '.join(args.names)}", timeout=3600)


def child(argv):
    from .._core.catalog import load_catalog
    _CAT["cat"] = load_catalog(argv[0])
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--load", type=int, default=1024)
    p.add_argument("--k", default="")
    p.add_argument("--log", default="")
    args = p.parse_args(argv[1:])
    return 0 if run(args) else 1


def compile_main(argv):
    compile_one(*argv)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        sys.exit(child(sys.argv[2:]))
    if sys.argv[1] == "compile-one":
        sys.exit(compile_main(sys.argv[2:]))
