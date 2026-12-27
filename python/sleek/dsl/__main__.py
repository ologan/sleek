# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The package's commands.  Run from anywhere with Sleek importable (the catalog is ``tests/dsl/catalog.py`` of
Sleek's tree unless --catalog names another); NAME is a catalog program, none means every program.

pure (no third-party import)
  python -m sleek.dsl emit NAME [NAME ...]           print the emitted module
  python -m sleek.dsl explain NAME [NAME ...]        print explain()
  python -m sleek.dsl diff A B                       print diff(A, B)
  python -m sleek.dsl refresh [NAME ...]             rewrite the reference texts: reference/<name>.py (the
                                                module), reference/<name>.plan.txt, the explain() text;
                                                checks each lock (E-LOCK on a changed default), writes
                                                absent ones
  python -m sleek.dsl migrate [NAME ...]             rewrite older-schema locks at the current schema
  python -m sleek.dsl evidence [--check]             write (or check) evidence/INDEX.md
tools (standard library only; any PTX file)
  python -m sleek.dsl lint FILE.ptx [...]            the fence lint (order, not counts: arrival and expect_tx byte counts are not checked)
  python -m sleek.dsl fingerprint FILE.ptx [...]     the PTX fingerprint (--json, --diff A B)
device (imports cutlass; CPU only, no GPU)
  python -m sleek.dsl check [NAME ...] [--jobs N] [--fresh]    compile changed modules, fingerprint, lint; compare with baselines/
  python -m sleek.dsl build [NAME ...] [--jobs N] [--fresh]    the same without the comparison (writes build/)
  python -m sleek.dsl verify-fast [--jobs N] [--fresh]         sub-60s pre-commit gate: incremental check + tests/dsl + evidence + Rust verifier
GPU (each GPU process goes through the runner hook, SLEEK_DSL_GPU_RUNNER: docs/DESIGN.md)
  python -m sleek.dsl verify [NAME ...] [--adapter MOD]   run each program's recorded check; results go to
                                                build/, nothing is written to baselines/
  python -m sleek.dsl update NAME ... --why TEXT     build, verify, rewrite the baselines that passed
  python -m sleek.dsl rebind NAME ... --why TEXT     the plan changed and the PTX did not: carry the
                                                verification over (CPU; refused if the PTX differs)
  python -m sleek.dsl stress NAME ... [--reps N]     the stress gate (heavy GPU class)
  python -m sleek.dsl measure SITE [--candidate NAME[:JSON]] ... --out DIR [--stage plan|prepare|run|summarize]
                                                     a catalog GEMM site's plan, measured end-to-end
                                                     (perf holds; --stage plan prints the schedule and needs no GPU;
                                                     python -m sleek.dsl measure -h)

Options: --catalog PATH (default: Sleek's tests/dsl/catalog.py).  A catalog that names ``LOCKS`` (a directory) keeps its programs' locks
there: refresh writes them there (and nothing else), and builds check against them.
"""
import os
import sys

from ._core.catalog import load_catalog


def _opt(args, flag, default=None, cast=str):
    if flag in args:
        i = args.index(flag)
        val = cast(args[i + 1])
        del args[i:i + 2]
        return val
    return default


def _names(cat, args):
    bad = [n for n in args if n not in cat.PROGRAMS]
    if bad:
        raise SystemExit(f"not in the catalog: {bad}; catalog: {cat.names()}")
    return args or cat.names()


def refresh(cat, names, migrate=False, jobs=1):
    """Write each program's lock if absent (into the catalog's own ``LOCKS`` when it names one), its reference texts
    and its explanation. A catalog with its own locks gets its locks only: the reference
    texts and explanations are the package's records of its own catalog."""
    import json
    from ._core.artefacts import CURATED_REFERENCE_PY, artefacts, module_sha256, refresh_one
    from ._core.paths import REFERENCE
    os.makedirs(REFERENCE, exist_ok=True)
    cat_path = getattr(cat, "__file__", None)
    own = getattr(cat, "LOCKS", None) is not None
    sha_path = os.path.join(REFERENCE, "emitted_sha256.json")
    shas = json.load(open(sha_path)) if (not own and not migrate and os.path.exists(sha_path)) else {}
    if jobs > 1 and len(names) >= 8 and cat_path:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(jobs, len(names))) as ex:
            for nm, digest, msg in ex.map(refresh_one, [(cat_path, n, migrate) for n in names], chunksize=4):
                if digest is not None:
                    shas[nm] = digest
                if msg:
                    print(msg)
    else:
        from ._core.explain import explain
        from ._core.paths import locks_of
        for n in names:
            p = cat.program(n)
            art = artefacts(p, lock_dir=locks_of(cat), write_lock=True, migrate=migrate)
            if migrate or own:
                if own:
                    print(f"[refresh] {n}: plan hash {art.plan.hash()}, lock in {locks_of(cat)}")
                continue
            if n in CURATED_REFERENCE_PY:
                open(os.path.join(REFERENCE, n + ".py"), "w").write(art.module)
            shas[n] = module_sha256(art.module)
            open(os.path.join(REFERENCE, n + ".plan.txt"), "w").write(art.plan_text)
            ep = cat.explain_path(n)
            os.makedirs(os.path.dirname(ep), exist_ok=True)
            open(ep, "w").write(explain(cat.program(n)))
            print(f"[refresh] {n}: plan hash {art.plan.hash()}, {len(art.module.splitlines())} lines")
    if not own and not migrate and shas:
        cat_set = set(cat.names())
        shas = {k: v for k, v in sorted(shas.items()) if k in cat_set}
        json.dump(shas, open(sha_path, "w"), indent=1, sort_keys=True)
    assert "cutlass" not in sys.modules, "printing imported cutlass"


def main(argv):
    args = list(argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd, args = args[0], args[1:]
    if cmd == "lint":
        from sleek_ptx.__main__ import main as _ptx_main

        return _ptx_main(["lint", *args])
    if cmd == "fingerprint":
        from sleek_ptx.__main__ import main as _ptx_main

        if args and args[0] == "--diff":
            return _ptx_main(["diff", *args[1:]])
        return _ptx_main(["fingerprint", *args])
    if cmd == "measure":                        # a site's plan measured in user-catalog step (stdlib only)
        try:
            from ._verify import measure
        except ImportError as exc:
            raise SystemExit(
                "sleek.dsl measure is only available in a source checkout (excluded from release wheels)"
            ) from exc
        return measure.main(args)
    if any(a in ("-h", "--help") for a in args):
        lines = [ln for ln in (__doc__ or "").splitlines() if f" {cmd} " in ln or ln.strip().startswith(f"python -m sleek.dsl {cmd}")]
        print("\n".join(lines) if lines else __doc__)
        return 0
    cat_opt = _opt(args, "--catalog")
    cat = load_catalog(cat_opt)
    if cmd == "emit":
        from ._core.artefacts import artefacts
        from ._core.paths import locks_of
        for n in _names(cat, args):
            print(artefacts(cat.program(n), lock_dir=locks_of(cat)).module)
        return 0
    if cmd == "explain":
        from ._core.explain import explain
        for n in _names(cat, args):
            print(explain(cat.program(n)))
        return 0
    if cmd == "diff":
        from ._core.explain import diff
        print(diff(cat.program(args[0]), cat.program(args[1])), end="")
        return 0
    if cmd in ("refresh", "migrate"):
        from ._verify.baseline import default_jobs
        jobs = _opt(args, "--jobs", default_jobs(), int)
        refresh(cat, _names(cat, args), migrate=cmd == "migrate", jobs=jobs)
        return 0
    if cmd == "evidence":
        from ._core import evidence
        return evidence.main(cat, args)
    if cmd == "impact":
        import json
        from ._core.artefacts import analyze_impact, parse_cli_value
        as_json = "--json" in args
        all_cats = "--all-catalogs" in args
        args = [a for a in args if a not in ("--json", "--all-catalogs")]
        targets_opt = _opt(args, "--targets", "sm_120a,sm_100f")
        targets = [t.strip() for t in targets_opt.split(",") if t.strip()]
        overrides = {}
        while "--set" in args:
            kv = _opt(args, "--set", "")
            if "=" not in kv:
                raise SystemExit(f"impact --set requires FIELD=VALUE, got {kv!r}")
            k, v = kv.split("=", 1)
            overrides[k.strip()] = parse_cli_value(v)
        if not overrides:
            raise SystemExit("impact requires at least one --set FIELD=VALUE")
        cat_paths = [getattr(cat, "__file__", None)]
        if all_cats:
            extra_cats = os.environ.get("SLEEK_EXTRA_CATALOGS", "")
            for ec in [p.strip() for p in extra_cats.split(os.pathsep) if p.strip()]:
                if os.path.exists(ec) and ec not in cat_paths:
                    cat_paths.append(ec)
        rep = analyze_impact(overrides, targets=targets, catalog_paths=cat_paths)
        if as_json:
            print(json.dumps(rep, indent=2, sort_keys=True))
        else:
            print(f"[impact] overrides={rep['overrides']} severity={rep['severity']}")
            for t, info in rep["by_target"].items():
                print(f"  [{t}] plan_moved={len(info['plan_moved'])} module_moved={len(info['module_moved'])} "
                      f"unreachable_records={len(info['unreachable_records'])}")
                if info["unreachable_records"]:
                    print(f"    unreachable: {', '.join(info['unreachable_records'])}")
        return 0
    from ._verify.baseline import default_jobs
    jobs = _opt(args, "--jobs", default_jobs(), int)
    why = _opt(args, "--why", "")
    fresh = "--fresh" in args
    args = [a for a in args if a != "--fresh"]
    if cmd == "verify-fast":
        import concurrent.futures
        import importlib.util
        import shutil
        import subprocess
        import time
        from ._core.paths import ROOT
        from ._verify import baseline

        t0 = time.monotonic()
        eff_jobs = baseline.cap_jobs_to_env(jobs)
        has_xdist = importlib.util.find_spec("xdist") is not None
        cargo = shutil.which("cargo")
        if cargo is None and os.environ.get("CARGO_HOME"):
            cand = os.path.join(os.environ["CARGO_HOME"], "bin", "cargo")
            if os.path.exists(cand):
                cargo = cand
        has_cargo = bool(cargo and os.path.exists(os.path.join(ROOT, "Cargo.toml")))

        if eff_jobs <= 1:
            dsl_jobs, pytest_jobs, cargo_jobs = 1, 1, 1
        else:
            cargo_jobs = 1 if (not has_cargo or eff_jobs <= 4) else min(2, max(1, eff_jobs // 4))
            rem = max(2, eff_jobs - (cargo_jobs if has_cargo and eff_jobs >= 4 else 0))
            if fresh:
                dsl_jobs = max(1, (rem + 1) // 2)
                pytest_jobs = max(1, rem - dsl_jobs)
            else:
                dsl_jobs = max(1, rem // 2)
                pytest_jobs = max(1, rem - dsl_jobs)

        pytest_cmd = [
            sys.executable, "-m", "pytest",
            os.path.join(ROOT, "tests", "dsl"),
            os.path.join(ROOT, "tests", "test_package_layers.py"),
            "-m", "not gpu", "-q",
        ]
        if pytest_jobs > 1 and has_xdist:
            pytest_cmd.extend(["-n", str(pytest_jobs)])

        stages: list[tuple[str, list[str], int]] = [
            (
                "dsl check",
                [sys.executable, "-m", "sleek.dsl", "check", "--jobs", str(dsl_jobs)]
                + (["--fresh"] if fresh else []),
                dsl_jobs,
            ),
            ("tests/dsl + layers", pytest_cmd, pytest_jobs),
            ("evidence --check", [sys.executable, "-m", "sleek.dsl", "evidence", "--check"], 1),
        ]
        if has_cargo:
            stages.append((
                "cargo sleek-host-verify",
                [cargo, "test", "-p", "sleek-host-verify", "--jobs", str(cargo_jobs), "--quiet"],
                cargo_jobs,
            ))

        def _stage_env(stage_jobs: int) -> dict[str, str]:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
            for cap_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env.setdefault(cap_var, "1")
            if eff_jobs > 1 or env.get("SLEEK_CPU_LIMIT", "").strip().isdigit():
                env["SLEEK_CPU_LIMIT"] = str(max(1, stage_jobs))
            return env

        if eff_jobs <= 1:
            for label, scmd, sjobs in stages:
                ts = time.monotonic()
                r = subprocess.run(scmd, cwd=ROOT, env=_stage_env(sjobs))
                dt = time.monotonic() - ts
                print(f"[verify-fast] {label}: {'PASS' if r.returncode == 0 else 'FAIL'} ({dt:.1f}s)", flush=True)
                if r.returncode != 0:
                    return r.returncode
            print(f"[verify-fast] ALL PASS ({time.monotonic() - t0:.1f}s)", flush=True)
            return 0

        def _run_stage(label: str, scmd: list[str], sjobs: int) -> tuple[str, int, float, str, str]:
            ts = time.monotonic()
            proc = subprocess.run(scmd, cwd=ROOT, env=_stage_env(sjobs), capture_output=True, text=True)
            return label, proc.returncode, time.monotonic() - ts, proc.stdout, proc.stderr

        first_fail = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(stages)) as ex:
            futs = [ex.submit(_run_stage, label, scmd, sjobs) for label, scmd, sjobs in stages]
            for ft in futs:
                label, rc, dt, out_s, err_s = ft.result()
                if out_s:
                    sys.stdout.write(out_s)
                    if not out_s.endswith("\n"):
                        sys.stdout.write("\n")
                    sys.stdout.flush()
                if err_s:
                    sys.stderr.write(err_s)
                    if not err_s.endswith("\n"):
                        sys.stderr.write("\n")
                    sys.stderr.flush()
                print(f"[verify-fast] {label}: {'PASS' if rc == 0 else 'FAIL'} ({dt:.1f}s)", flush=True)
                if rc != 0 and first_fail == 0:
                    first_fail = rc
        if first_fail != 0:
            print(f"[verify-fast] FAILED ({time.monotonic() - t0:.1f}s)", flush=True)
            return first_fail
        print(f"[verify-fast] ALL PASS ({time.monotonic() - t0:.1f}s)", flush=True)
        return 0
    if cmd in ("check", "build", "update", "rebind"):
        from ._verify import baseline
        targets_opt = _opt(args, "--targets", "")
        do_pin = "--pin" in args
        args = [a for a in args if a != "--pin"]
        explicit_names = list(args)
        names = _names(cat, args)
        if cmd == "build":
            built, failed = baseline.build(cat, names, jobs, fresh_rebuild=fresh)
            return 1 if failed else 0
        if cmd == "check":
            if targets_opt:
                targets = [t.strip() for t in targets_opt.split(",") if t.strip()]
                eff_jobs = baseline.cap_jobs_to_env(jobs)
                if len(targets) > 1 and eff_jobs >= 4:
                    import concurrent.futures
                    import subprocess

                    conc, per_jobs = baseline.split_target_jobs(len(targets), eff_jobs)
                    pkg = __package__ or "sleek.dsl"

                    def _run_one_target(t_name: str, t_jobs: int):
                        t_cmd = [sys.executable, "-u", "-m", pkg, "check", "--targets", t_name, "--jobs", str(t_jobs)]
                        if cat_opt:
                            t_cmd.extend(["--catalog", cat_opt])
                        if fresh:
                            t_cmd.append("--fresh")
                        if do_pin:
                            t_cmd.append("--pin")
                        t_cmd.extend(explicit_names)
                        env = baseline.sub_env_for_target_jobs(t_jobs)
                        sp = [p for p in sys.path if p]
                        if env.get("PYTHONPATH"):
                            sp.append(env["PYTHONPATH"])
                        if sp:
                            env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(sp))
                        proc = subprocess.run(t_cmd, capture_output=True, text=True, env=env)
                        return proc.returncode, proc.stdout, proc.stderr

                    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                        futs = [ex.submit(_run_one_target, t, j_t) for t, j_t in zip(targets, per_jobs)]
                        ok = True
                        for ft in futs:
                            rc, out_s, err_s = ft.result()
                            if out_s:
                                sys.stdout.write(out_s)
                                sys.stdout.flush()
                            if err_s:
                                sys.stderr.write(err_s)
                                sys.stderr.flush()
                            ok &= (rc == 0)
                    return 0 if ok else 1
                ok = True
                for t in targets:
                    if t == "sm_120a":
                        ok &= baseline.check(cat, names, eff_jobs, fresh_rebuild=fresh, target=t)
                    else:
                        ok &= baseline.check_target_compile(cat, names, t, jobs=eff_jobs, fresh_rebuild=fresh, pin=do_pin)
                return 0 if ok else 1
            return 0 if baseline.check(cat, names, jobs, fresh_rebuild=fresh) else 1
        if not why:
            raise SystemExit(f"{cmd} needs --why TEXT: rewriting a baseline is a recorded act")
        if cmd == "rebind" and targets_opt:
            targets = [t.strip() for t in targets_opt.split(",") if t.strip()]
            ok = True
            for t in targets:
                ok &= baseline.rebind(cat, names, why, jobs, target=t)
            return 0 if ok else 1
        fn = baseline.update if cmd == "update" else baseline.rebind
        return 0 if fn(cat, names, why, jobs) else 1
    if cmd == "record-production":
        from ._verify import baseline
        target = _opt(args, "--target", "sm_100f")
        results_path = _opt(args, "--results", "")
        build_dir = _opt(args, "--build-dir", "") or None
        if not results_path:
            raise SystemExit("record-production requires --results FILE.json")
        n_written = baseline.record_production_from_results(
            cat, results_path, target=target, build_dir=build_dir, why=why or "remote Modal verification",
        )
        print(f"[record-production] wrote {n_written} records for {target}")
        return 0 if n_written > 0 else 1
    if cmd == "verify":
        from ._verify import harness
        adapter = _opt(args, "--adapter", None)
        res = harness.verify_programs(_names(cat, args), catalog=cat, adapter=adapter, jobs=jobs)
        from ._verify.records import result_passed
        return 0 if res and all(result_passed(r) for r in res.values()) else 1
    if cmd == "stress":
        from ._verify import stress
        return stress.main(cat, args, jobs)
    raise SystemExit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
