# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CLI entrypoint for ``sleek`` / ``python -m sleek``."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any


def _pkg_version(names: tuple[str, ...]) -> str:
    for nm in names:
        try:
            return importlib.metadata.version(nm)
        except importlib.metadata.PackageNotFoundError:
            continue
    return "not installed"


def _parse_kv_dims(raw: str | None) -> dict[str, int] | None:
    if not raw:
        return None
    out: dict[str, int] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected KEY=INT in --dims, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = int(v.strip())
    return out or None


def _parse_kv_scalars(raw: str | None) -> dict[str, int | float] | None:
    if not raw:
        return None
    out: dict[str, int | float] = {}
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE in --scalars, got {item!r}")
        k, v = item.split("=", 1)
        vs = v.strip()
        try:
            out[k.strip()] = int(vs)
        except ValueError:
            out[k.strip()] = float(vs)
    return out or None


def cmd_doctor(args) -> int:
    import numpy as np

    import sleek
    from sleek.dsl._catalog import shipped_names
    from sleek.dsl._core import paths as P
    from sleek.dsl._verify import records as R

    pkg_file = os.path.realpath(sleek.__file__)
    install_kind = "wheel/site-packages" if "_dsl_data" in os.path.realpath(P.ROOT) else "source tree"
    cutlass_v = _pkg_version(("nvidia-cutlass-dsl", "nvidia_cutlass_dsl", "cutlass"))
    ptx_v = _pkg_version(("sleek-ptx", "sleek_ptx"))
    modal_v = _pkg_version(("modal",))
    sleek_v = _pkg_version(("ologan-sleek", "sleek"))

    broot = Path(P.BASELINES)
    per_target: dict[str, int] = {}
    per_class: dict[str, int] = {"exact": 0, "exact-on-product": 0, "bound": 0, "attested": 0}
    if broot.is_dir():
        for d in sorted(broot.iterdir()):
            if d.is_dir() and d.name.startswith("sm_"):
                files = list(d.glob("*.json"))
                per_target[d.name] = len(files)
                for fp in files:
                    try:
                        rec = json.loads(fp.read_text(encoding="utf-8"))
                        cls = rec.get("class") or R.infer_record_class(
                            (rec.get("verified") or {}).get("oracle")
                            or (rec.get("verified") or {}).get("check")
                            or ""
                        )
                        per_class[cls] = per_class.get(cls, 0) + 1
                    except Exception:
                        pass

    dev_arch = R.active_device_arch()
    dev_name = "none (CPU-only)"
    if dev_arch is not None:
        try:
            import importlib

            dev_name = str(importlib.import_module("sleek._native").device_name(0))
        except Exception:
            dev_name = dev_arch

    matching_records = 0
    if dev_arch is not None:
        for tgt, cnt in per_target.items():
            if R.target_matches_device(tgt, dev_arch):
                matching_records += cnt

    shipped = len(shipped_names())
    print(f"Sleek {sleek_v} ({install_kind})")
    print(f"  package:    {pkg_file}")
    print(f"  data root:  {P.ROOT}")
    print(f"  sleek home: {P.sleek_home()}")
    print(
        f"  python:     {platform.python_version()} | numpy: {np.__version__} | "
        f"sleek-ptx: {ptx_v} | cutlass-dsl: {cutlass_v} | modal: {modal_v}"
    )
    print(f"  device:     {dev_name} (target: {dev_arch or 'none'})")
    print(f"  catalog:    {shipped} shipped site programs")
    print(f"  records:    {per_target or 'none'}" + (f" ({matching_records} apply to {dev_arch})" if dev_arch else ""))
    print(f"  by class:   {per_class}")

    if not os.path.isfile(P.CATALOG):
        print(f"ERROR: catalog missing at {P.CATALOG}", file=sys.stderr)
        return 1
    if not os.path.isdir(P.LOCKS) or not per_target:
        print(f"ERROR: bundled locks/baselines missing under {P.ROOT}", file=sys.stderr)
        return 1

    if dev_arch is not None and not args.no_gpu:
        x = sleek.from_numpy(np.arange(16, dtype=np.float32)).to("cuda")
        y = x.to("cpu").numpy()
        assert int(y.sum()) == 120, f"GPU round-trip failed: sum={y.sum()}"
        print(f"  gpu check:  PASS (torch-free CUDA round-trip on {dev_arch})")
    else:
        print("  gpu check:  skipped (no active CUDA device or --no-gpu)")
    print("doctor: OK")
    return 0


def cmd_catalog(args) -> int:
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl._core.paths import BASELINES

    cat = load_catalog(args.catalog)
    names = sorted(cat.names())
    if args.filter:
        sub = args.filter.lower()
        names = [n for n in names if sub in n.lower()]

    tgt = args.target
    bdir = Path(BASELINES) / tgt if tgt else None
    rows: list[dict[str, Any]] = []
    for n in names:
        rec_exists = bool(bdir and (bdir / f"{n}.json").is_file())
        rows.append({"name": n, "kind": cat.kind(n), "has_record": rec_exists})

    if args.json:
        print(json.dumps({"target": tgt, "count": len(rows), "programs": rows}, indent=2))
        return 0

    print(f"Sleek catalog ({len(rows)} programs" + (f", target={tgt}" if tgt else "") + "):")
    for r in rows:
        mark = " [verified]" if r["has_record"] else ""
        print(f"  {r['name']:<40s} ({r['kind']}){mark}")
    return 0


def _parse_pin_value(raw: str) -> Any:
    s = raw.strip()
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("none", "null"):
        return None
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s


def _parse_pins(raw_list: list[str] | None) -> dict[str, Any] | None:
    if not raw_list:
        return None
    out: dict[str, Any] = {}
    for item in raw_list:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"Expected KEY=VALUE in --pin, got {part!r}")
            k, v = part.split("=", 1)
            out[k.strip()] = _parse_pin_value(v)
    return out or None


def cmd_explain(args) -> int:
    from sleek.dsl._core.explain import explain
    from sleek.remote.aot_cache import _is_program_obj, resolve_program

    prog, _ = resolve_program(args.program, catalog=args.catalog, target=args.target)
    if args.target and _is_program_obj(prog):
        prog.target = args.target
    pins = _parse_pins(getattr(args, "pin", None))
    if pins and _is_program_obj(prog):
        prog.pin(pins, "sleek explain --pin")
    print(explain(prog))
    return 0


def cmd_build(args) -> int:
    from sleek.remote.aot_cache import compile_program_aot

    pins = _parse_pins(getattr(args, "pin", None))
    art = compile_program_aot(
        args.program,
        target=args.target,
        pins=pins,
        fresh=args.fresh,
        cache_dir=args.cache_dir,
        catalog=args.catalog,
    )
    if args.json:
        print(json.dumps(art.to_dict(), indent=2))
        return 0
    status = "CACHE HIT" if art.cached else f"BUILT ({art.compile_s:.2f}s)"
    print(f"[build] {art.name} ({art.target}): {status}")
    print(f"  so:        {art.so_path}")
    print(f"  header:    {art.header_path}")
    print(f"  manifest:  {art.manifest_path}")
    reg_s = str(art.regs) if art.regs is not None else "n/a"
    stk_s = f"{art.stack_bytes}B" if art.stack_bytes is not None else "n/a"
    print(f"  regs/stk:  REG={reg_s} STACK={stk_s} | glibc={art.max_glibc} | ptx_norm={art.ptx_norm[:16]} | plan={art.plan_hash[:16]}")
    if art.lint:
        print(f"  fence_lint:{art.lint}")
    return 0


def cmd_inspect(args) -> int:
    from sleek.dsl.arch import describe_target, hardware_budget
    from sleek.dsl.inspect import format_inspection_report, inspect_artifact
    from sleek.remote.aot_cache import compile_program_aot

    p_cand = Path(args.program)
    if p_cand.is_file() and p_cand.suffix in (".so", ".o", ".cubin", ".ptx"):
        rep = inspect_artifact(
            p_cand,
            target=args.target or "",
            max_stack_bytes=(-1 if args.allow_spill else 0),
        )
        budget = hardware_budget(rep.target or args.target) if (rep.target or args.target) in ("sm_100f", "sm_103f", "sm_120a", "sm_121a") else None
    else:
        tgt = args.target or "sm_100f"
        pins = _parse_pins(getattr(args, "pin", None))
        art = compile_program_aot(
            args.program,
            target=tgt,
            pins=pins,
            fresh=args.fresh,
            cache_dir=args.cache_dir,
            catalog=args.catalog,
        )
        rep = inspect_artifact(art, max_stack_bytes=(-1 if args.allow_spill else 0))
        budget = hardware_budget(tgt)
    if args.json:
        print(json.dumps({"inspection": rep.to_dict(), "hardware_budget": budget}, indent=2))
        return 0 if rep.preflight_ok else 1
    if budget:
        print(describe_target(budget["target"]))
    print(format_inspection_report(rep))
    return 0 if rep.preflight_ok else 1


def cmd_audit(args) -> int:
    from sleek.dsl._core.base import TARGETS
    from sleek.dsl.arch import describe_target, hardware_budget
    from sleek.dsl.inspect import format_inspection_report, inspect_artifact
    from sleek.remote.aot_cache import compile_program_aot

    target_arg = args.target or ""
    p_cand = Path(args.path)
    art = None
    if p_cand.is_file() and p_cand.suffix in (".ptx", ".cubin", ".o", ".so"):
        rep = inspect_artifact(
            p_cand,
            target=target_arg,
            max_stack_bytes=(-1 if args.allow_spill else 0),
        )
        eff_tgt = rep.target or target_arg
        budget = hardware_budget(eff_tgt) if eff_tgt in TARGETS else None
    else:
        tgt = target_arg or "sm_100f"
        pins = _parse_pins(getattr(args, "pin", None))
        art = compile_program_aot(
            args.path,
            target=tgt,
            pins=pins,
            fresh=args.fresh,
            cache_dir=args.cache_dir,
            catalog=args.catalog,
        )
        rep = inspect_artifact(art, max_stack_bytes=(-1 if args.allow_spill else 0))
        eff_tgt = tgt
        budget = hardware_budget(tgt) if tgt in TARGETS else None

    modal_res = None
    if args.modal and rep.preflight_ok:
        if art is None:
            print(
                "[audit] --modal requires a Python kernel (.py[:symbol]) or catalog program, "
                "not a raw .ptx/.cubin/.o/.so binary",
                file=sys.stderr,
            )
            return 2
        from sleek.remote.executor import DEFAULT_MODAL_MAX_USD, Executor

        gpu = str(args.modal).strip()
        backend = gpu if gpu.startswith("modal:") else f"modal:{gpu}"
        max_usd = args.max_usd
        if max_usd is None:
            env_cap = os.environ.get("SLEEK_MODAL_MAX_USD")
            max_usd = float(env_cap) if env_cap else DEFAULT_MODAL_MAX_USD
        ex = Executor(
            backend=backend,
            target=eff_tgt or None,
            max_usd=max_usd,
            ledger_path=args.ledger,
            cache_dir=args.cache_dir,
            allow_spill=bool(args.allow_spill),
        )
        dims = _parse_kv_dims(args.dims)
        pins = _parse_pins(getattr(args, "pin", None))
        modal_res = ex.bench(
            args.path,
            dims=dims,
            pins=pins,
            reps=args.reps,
            warmup=args.warmup,
            fresh=args.fresh,
            catalog=args.catalog,
        )

    if args.json:
        payload: dict[str, Any] = {"audit": rep.to_dict(), "hardware_budget": budget}
        if modal_res is not None:
            payload["modal_bench"] = modal_res.to_dict() if hasattr(modal_res, "to_dict") else modal_res
        print(json.dumps(payload, indent=2))
        return 0 if rep.preflight_ok else 1

    if budget:
        print(describe_target(budget["target"]))
    print(format_inspection_report(rep).replace("[inspect]", "[audit]", 1))
    if modal_res is not None:
        med = getattr(modal_res, "median_ms", None)
        tflops = getattr(modal_res, "tflops", None)
        cost = getattr(modal_res, "cost_usd", None)
        parts = [f"backend=modal:{args.modal}"]
        if med is not None:
            parts.append(f"median={med:.3f} ms")
        if tflops is not None:
            parts.append(f"tflops={tflops:.1f}")
        if cost is not None:
            parts.append(f"cost=${cost:.4f}")
        print("  [modal] " + " | ".join(parts))
    return 0 if rep.preflight_ok else 1


def _build_executor(args):
    from sleek.remote.executor import DEFAULT_MODAL_MAX_USD, Executor

    max_usd = args.max_usd
    if max_usd is None:
        env_cap = os.environ.get("SLEEK_MODAL_MAX_USD")
        max_usd = float(env_cap) if env_cap else DEFAULT_MODAL_MAX_USD
    return Executor(
        backend=args.backend,
        target=args.target,
        max_usd=max_usd,
        ledger_path=args.ledger,
        timeout_s=args.timeout,
        cache_dir=args.cache_dir,
        runtime_lib=args.runtime_lib,
        wheel_path=args.wheel,
        allow_spill=bool(getattr(args, "allow_spill", False)),
        use_verdict_cache=not bool(getattr(args, "no_verdict_cache", False)),
    )


def cmd_run(args) -> int:
    ex = _build_executor(args)
    dims = _parse_kv_dims(args.dims)
    scalars = _parse_kv_scalars(args.scalars)
    pins = _parse_pins(getattr(args, "pin", None))
    res = ex.run(
        args.program,
        dims=dims,
        scalars=scalars,
        pins=pins,
        input_mode=args.input_mode,
        reps=args.reps,
        warmup=args.warmup,
        dry_run=args.dry_run,
        fresh=args.fresh,
        catalog=args.catalog,
        use_tuned=bool(getattr(args, "use_tuned", False)),
    )
    if isinstance(res, dict):
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            est = res["estimate"]
            art = res["artifact"]
            pf = res.get("preflight") or {}
            print(
                f"[dry-run] {art['name']} on {est['backend']} (target={est['target']}): "
                f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, cached={art['cached']}, "
                f"preflight={'OK' if pf.get('ok', True) else 'FAIL'}, "
                f"typical~${est.get('typical_est_usd', 0.0):.4f}, worst_case=${est['worst_case_usd']:.4f} "
                f"(cap=${est['ledger_cap_usd']:.2f})"
            )
        return 0
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        for kv in res.kernels:
            ora = f"oracle={'PASS' if kv.oracle_pass else 'FAIL'}" if kv.oracle_checked else "oracle=n/a"
            med = f"{kv.median_us:.1f} us" if kv.median_us is not None else "n/a"
            print(
                f"[run] {kv.name} on {ex.backend_label} ({ex.target}): status={kv.status} "
                f"{ora} median={med} digest={kv.digest[:16]}"
            )
    return 0 if res.status == "ok" else 1


def cmd_verify(args) -> int:
    ex = _build_executor(args)
    dims = _parse_kv_dims(args.dims)
    if getattr(args, "fwd_bwd", False):
        bench_dims = _parse_kv_dims(getattr(args, "bench_dims", None))
        res = ex.verify_attention_fwd_bwd(
            args.program,
            dims=dims,
            bench_dims=bench_dims,
            cta_group=getattr(args, "cta_group", None),
            nondet_dq=bool(getattr(args, "nondet_dq", False)),
            dry_run=args.dry_run,
            fresh=args.fresh,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        elif res.get("dry_run"):
            est = res["estimate"]
            art = res["bwd_artifact"]
            pf = res.get("preflight") or {}
            print(
                f"[verify --fwd-bwd dry-run] {art['name']} on {est['backend']} (target={art['target']}, cg={art['cta_group']}): "
                f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, preflight={'OK' if pf.get('ok', True) else 'FAIL'}, "
                f"typical~${est.get('typical_est_usd', 0.0):.4f}, worst_case=${est['worst_case_usd']:.4f}"
            )
            return 0
        else:
            verdict = res["verdict"]
            kv = verdict["kernels"][0] if verdict.get("kernels") else {}
            ph = (kv.get("stage_metrics") or {}).get("phases_us") or {}
            ph_s = f", fwd={ph.get('fwd')}us, bwd={ph.get('bwd')}us" if ph else ""
            print(
                f"[verify --fwd-bwd] {args.program} on {res['backend']} ({res['target']}): "
                f"{'PASS' if res['passed'] else 'FAIL'} "
                f"(oracle_pass={kv.get('oracle_pass')}, rel_l2_err={kv.get('rel_l2_err')}, "
                f"total={kv.get('median_us')}us{ph_s})"
            )
        return 0 if res.get("dry_run") or res.get("passed") else 1
    if getattr(args, "backward", False):
        bench_dims = _parse_kv_dims(getattr(args, "bench_dims", None))
        res = ex.verify_attention_bwd(
            args.program,
            dims=dims,
            bench_dims=bench_dims,
            cta_group=getattr(args, "cta_group", None),
            nondet_dq=bool(getattr(args, "nondet_dq", False)),
            dry_run=args.dry_run,
            fresh=args.fresh,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        elif res.get("dry_run"):
            est = res["estimate"]
            art = res["artifact"]
            pf = res.get("preflight") or {}
            print(
                f"[verify --backward dry-run] {art['name']} on {est['backend']} (target={art['target']}, cg={art['cta_group']}): "
                f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, preflight={'OK' if pf.get('ok', True) else 'FAIL'} "
                f"(regs={art.get('regs')}, stack={art.get('stack_bytes')}B), "
                f"typical~${est.get('typical_est_usd', 0.0):.4f}, worst_case=${est['worst_case_usd']:.4f}"
            )
            return 0
        else:
            verdict = res["verdict"]
            kv = verdict["kernels"][0] if verdict.get("kernels") else {}
            hit_s = " [VERDICT CACHE HIT $0.00]" if res.get("verdict_cache_hit") else ""
            med_s = f", median={kv.get('median_us')}us" if kv.get("median_us") is not None else ""
            print(
                f"[verify --backward] {args.program} on {res['backend']} ({res['target']}): "
                f"{'PASS' if res['passed'] else 'FAIL'}{hit_s} "
                f"(oracle_pass={kv.get('oracle_pass')}, rel_l2_err={kv.get('rel_l2_err')}, "
                f"max_abs_err={kv.get('max_abs_err')}{med_s})"
            )
        return 0 if res.get("dry_run") or res.get("passed") else 1
    scalars = _parse_kv_scalars(args.scalars)
    pins = _parse_pins(getattr(args, "pin", None))
    res = ex.verify(
        args.program,
        dims=dims,
        scalars=scalars,
        pins=pins,
        write_record=args.write_record,
        record_dir=args.record_dir,
        dry_run=args.dry_run,
        fresh=args.fresh,
        catalog=args.catalog,
        use_tuned=bool(getattr(args, "use_tuned", False)),
    )
    if args.json:
        print(json.dumps(res, indent=2))
    elif res.get("dry_run"):
        est = res["estimate"]
        art = res["artifact"]
        pf = res.get("preflight") or {}
        print(
            f"[verify dry-run] {art['name']} on {est['backend']} (target={est['target']}): "
            f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, preflight={'OK' if pf.get('ok', True) else 'FAIL'}, "
            f"typical~${est.get('typical_est_usd', 0.0):.4f}, worst_case=${est['worst_case_usd']:.4f}"
        )
        return 0
    else:
        verdict = res["verdict"]
        kv = verdict["kernels"][0] if verdict.get("kernels") else {}
        hit_s = " [VERDICT CACHE HIT $0.00]" if res.get("verdict_cache_hit") else ""
        print(
            f"[verify] {args.program} on {res['backend']} ({res['target']}): "
            f"{'PASS' if res['passed'] else 'FAIL'}{hit_s} "
            f"(oracle_checked={kv.get('oracle_checked')}, oracle_pass={kv.get('oracle_pass')}, "
            f"max_abs_err={kv.get('max_abs_err')})"
        )
        if res.get("record_path"):
            print(f"  record written: {res['record_path']}")
    return 0 if res.get("dry_run") or res.get("passed") else 1


def cmd_bench(args) -> int:
    ex = _build_executor(args)
    dims = _parse_kv_dims(args.dims)
    if getattr(args, "fwd_bwd", False):
        bench_dims = _parse_kv_dims(getattr(args, "bench_dims", None))
        res = ex.verify_attention_fwd_bwd(
            args.program,
            dims=dims,
            bench_dims=bench_dims,
            cta_group=getattr(args, "cta_group", None),
            nondet_dq=bool(getattr(args, "nondet_dq", False)),
            reps=args.reps,
            warmup=args.warmup,
            input_mode=args.input_mode,
            dry_run=args.dry_run,
            fresh=args.fresh,
            cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
        )
        if args.json:
            print(json.dumps(res, indent=2))
            return 0 if (res.get("dry_run") or res.get("passed")) else 1
        if res.get("dry_run"):
            est = res["estimate"]
            art = res["bwd_artifact"]
            print(
                f"[bench --fwd-bwd dry-run] {art['name']} on {est['backend']} (target={art['target']}): "
                f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, reps={args.reps}, typical~${est.get('typical_est_usd', 0.0):.4f}"
            )
            return 0
        kv = res["verdict"]["kernels"][0]
        ph = (kv.get("stage_metrics") or {}).get("phases_us") or {}
        ph_s = f" (fwd={ph.get('fwd')}us, bwd={ph.get('bwd')}us)" if ph else ""
        print(
            f"[bench --fwd-bwd] {kv['name']} on {res['backend']} ({res['target']}): "
            f"median={kv['median_us']:.2f} us{ph_s} mode={kv['timing_mode']} status={kv['status']} "
            f"regs={kv['regs']} lmem={kv['lmem_bytes']}B"
        )
        return 0 if res.get("passed") else 1
    if getattr(args, "backward", False):
        bench_dims = _parse_kv_dims(getattr(args, "bench_dims", None))
        res = ex.verify_attention_bwd(
            args.program,
            dims=dims,
            bench_dims=bench_dims,
            cta_group=getattr(args, "cta_group", None),
            nondet_dq=bool(getattr(args, "nondet_dq", False)),
            reps=args.reps,
            warmup=args.warmup,
            input_mode=args.input_mode,
            dry_run=args.dry_run,
            fresh=args.fresh,
            cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
        )
        if args.json:
            print(json.dumps(res, indent=2))
            return 0 if (res.get("dry_run") or res.get("passed")) else 1
        if res.get("dry_run"):
            est = res["estimate"]
            art = res["artifact"]
            print(
                f"[bench --backward dry-run] {art['name']} on {est['backend']} (target={art['target']}): "
                f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, reps={args.reps}, typical~${est.get('typical_est_usd', 0.0):.4f}"
            )
            return 0
        kv = res["verdict"]["kernels"][0]
        ci = f" ci95=[{kv['ci95_low_us']:.2f},{kv['ci95_high_us']:.2f}]" if kv.get("ci95_low_us") is not None else ""
        print(
            f"[bench --backward] {kv['name']} on {res['backend']} ({res['target']}): "
            f"median={kv['median_us']:.2f} us{ci} mode={kv['timing_mode']} status={kv['status']} "
            f"regs={kv['regs']} lmem={kv['lmem_bytes']}B"
        )
        return 0 if res.get("passed") else 1
    scalars = _parse_kv_scalars(args.scalars)
    pins = _parse_pins(getattr(args, "pin", None))
    res = ex.bench(
        args.program,
        dims=dims,
        scalars=scalars,
        pins=pins,
        reps=args.reps,
        warmup=args.warmup,
        input_mode=args.input_mode,
        dry_run=args.dry_run,
        fresh=args.fresh,
        catalog=args.catalog,
        use_tuned=bool(getattr(args, "use_tuned", False)),
        cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
    )
    if isinstance(res, dict):
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            est = res["estimate"]
            art = res["artifact"]
            print(
                f"[bench dry-run] {art['name']} on {est['backend']} (target={est['target']}): "
                f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, reps={args.reps}, "
                f"typical~${est.get('typical_est_usd', 0.0):.4f}, worst_case=${est['worst_case_usd']:.4f}"
            )
        return 0
    if args.json:
        print(json.dumps(res.to_dict(), indent=2))
    else:
        for kv in res.kernels:
            med = f"{kv.median_us:.2f} us" if kv.median_us is not None else "n/a"
            ci = (
                f" ci95=[{kv.ci95_low_us:.2f},{kv.ci95_high_us:.2f}]"
                if (kv.ci95_low_us is not None and kv.ci95_high_us is not None)
                else ""
            )
            iqr = f"{kv.iqr_us:.2f} us" if kv.iqr_us is not None else "n/a"
            print(
                f"[bench] {kv.name} on {ex.backend_label} ({ex.target}): "
                f"median={med}{ci} iqr={iqr} mode={kv.timing_mode} status={kv.status} regs={kv.regs} lmem={kv.lmem_bytes}B"
            )
    return 0 if res.status == "ok" else 1


def cmd_compare(args) -> int:
    ex = _build_executor(args)
    dims = _parse_kv_dims(args.dims)
    scalars = _parse_kv_scalars(args.scalars)
    base_pins = _parse_pins(getattr(args, "base_pin", None))
    cand_pins = _parse_pins(getattr(args, "cand_pin", None))
    base_target = cand_target = None
    if getattr(args, "targets", None):
        parts = [p.strip() for p in str(args.targets).split(",") if p.strip()]
        if len(parts) != 2:
            print(f"--targets expects two comma-separated targets (e.g. sm_100f,sm_103f), got {args.targets!r}", file=sys.stderr)
            return 2
        base_target, cand_target = parts[0], parts[1]
    cand_prog = args.candidate if args.candidate is not None else args.base
    if getattr(args, "backward", False):
        bench_dims = _parse_kv_dims(getattr(args, "bench_dims", None))
        res = ex.compare_attention_bwd(
            args.base,
            cand_prog,
            dims=dims,
            bench_dims=bench_dims,
            base_target=base_target,
            cand_target=cand_target,
            cta_group=getattr(args, "cta_group", None),
            nondet_dq=bool(getattr(args, "nondet_dq", False)),
            reps=args.reps,
            warmup=args.warmup,
            input_mode=args.input_mode,
            dry_run=args.dry_run,
            fresh=args.fresh,
            cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            interleaved=not bool(getattr(args, "no_interleaved", False)),
        )
    else:
        res = ex.compare(
            args.base,
            cand_prog,
            dims=dims,
            scalars=scalars,
            base_pins=base_pins,
            cand_pins=cand_pins,
            base_target=base_target,
            cand_target=cand_target,
            reps=args.reps,
            warmup=args.warmup,
            input_mode=args.input_mode,
            dry_run=args.dry_run,
            fresh=args.fresh,
            catalog=args.catalog,
            cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            interleaved=not bool(getattr(args, "no_interleaved", False)),
        )
    if args.json:
        print(json.dumps(res, indent=2))
        return 0 if (res.get("dry_run") or res.get("status") == "ok") else 1
    if res.get("dry_run"):
        est = res["estimate"]
        print(
            f"[compare dry-run] {res['base']['name']} vs {res['candidate']['name']} "
            f"on {est['backend']} ({res['target']}): ptx_changed={res['ptx_changed']}, "
            f"bundle={res['bundle_bytes'] / 1024:.1f} KiB, typical~${est['typical_est_usd']:.4f} (1 container)"
        )
        return 0
    print(
        f"[compare] on {res['backend']} ({res['target']}): "
        f"speedup={res['speedup']}x | ptx_changed={res['ptx_changed']} | bit_exact={res['bit_exact']}"
    )
    for row in res.get("rows", []):
        med = f"{row['median_us']:.2f} us" if row["median_us"] is not None else "n/a"
        ci = (
            f" [{row['ci95_low_us']:.2f},{row['ci95_high_us']:.2f}]"
            if (row.get("ci95_low_us") is not None and row.get("ci95_high_us") is not None)
            else ""
        )
        spd = f"{row['speedup_vs_ref']:.3f}x" if row["speedup_vs_ref"] is not None else "1.000x"
        print(
            f"  {row['name']:<32s} {med:>10s}{ci} ({spd:>7s}) REG={row['regs']} STACK={row['stack_bytes']}B "
            f"oracle={row['oracle_pass']} digest={row['digest']}"
        )
    return 0 if res.get("status") == "ok" else 1


def cmd_batch(args) -> int:
    spec_path = Path(args.spec)
    raw = json.loads(spec_path.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else raw.get("kernels", [])
    if not items:
        print(f"No kernel entries found in {spec_path}", file=sys.stderr)
        return 2
    ex = _build_executor(args)
    sess = ex.session(
        job=args.job or f"batch:{spec_path.stem}",
        input_mode=args.input_mode,
        ref_kernel=args.ref_kernel or (raw.get("ref_kernel", "") if isinstance(raw, dict) else ""),
        jobs=args.jobs,
        dry_run=args.dry_run,
    )
    with sess:
        for it in items:
            sess.add(
                it["program"],
                dims=it.get("dims"),
                scalars=it.get("scalars"),
                pins=it.get("pins"),
                reps=int(it.get("reps", args.reps)),
                warmup=int(it.get("warmup", args.warmup)),
                fresh=bool(it.get("fresh", args.fresh)),
                catalog=it.get("catalog", args.catalog),
            )
    if args.dry_run:
        out = {
            "dry_run": True,
            "count": len(sess.artifacts),
            "bundle_bytes": len(sess.bundles[0].archive_bytes) if sess.bundles else 0,
            "preflights": [pf.to_dict() for pf in sess.preflights],
            "estimate": ex.estimate(n_kernels=len(sess.artifacts)),
        }
        if args.json:
            print(json.dumps(out, indent=2))
        else:
            est = out["estimate"]
            print(
                f"[batch dry-run] {out['count']} kernels in 1 container on {est['backend']} ({est['target']}): "
                f"bundle={out['bundle_bytes'] / 1024:.1f} KiB, typical~${est['typical_est_usd']:.4f}"
            )
        return 0
    rows = sess.comparison_table()
    v = sess.verdicts[0]
    if args.json:
        print(json.dumps({"rows": rows, "verdict": v.to_dict()}, indent=2))
    else:
        print(f"[batch] {len(rows)} kernels on {ex.backend_label} ({ex.target}): status={v.status}")
        for row in rows:
            med = f"{row['median_us']:.2f} us" if row["median_us"] is not None else "n/a"
            spd = f"{row['speedup_vs_ref']:.3f}x" if row["speedup_vs_ref"] is not None else "  n/a "
            print(
                f"  {row['name']:<32s} {med:>10s} ({spd:>7s}) REG={row['regs']} STACK={row['stack_bytes']}B "
                f"oracle={row['oracle_pass']} status={row['status']}"
            )
    return 0 if v.status == "ok" else 1


def cmd_tune(args) -> int:
    ex = _build_executor(args)
    dims = _parse_kv_dims(args.dims)
    if getattr(args, "backward", False):
        bench_dims = _parse_kv_dims(getattr(args, "bench_dims", None))
        rep = ex.autotune_attention_bwd(
            args.program,
            max_candidates=args.max_candidates,
            dims=dims,
            bench_dims=bench_dims,
            nondet_dq=bool(getattr(args, "nondet_dq", False)),
            reps=args.reps,
            warmup=args.warmup,
            jobs=args.jobs,
            input_mode=args.input_mode,
            dry_run=args.dry_run,
            fresh=args.fresh,
            save=not bool(getattr(args, "no_save", False)),
            cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            interleaved=not bool(getattr(args, "no_interleaved", False)),
        )
    else:
        scalars = _parse_kv_scalars(args.scalars)
        base_pins = _parse_pins(getattr(args, "pin", None))
        rep = ex.autotune(
            args.program,
            base_pins=base_pins,
            max_candidates=args.max_candidates,
            dims=dims,
            scalars=scalars,
            reps=args.reps,
            warmup=args.warmup,
            jobs=args.jobs,
            input_mode=args.input_mode,
            dry_run=args.dry_run,
            fresh=args.fresh,
            save=not bool(getattr(args, "no_save", False)),
            catalog=args.catalog,
            cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            interleaved=not bool(getattr(args, "no_interleaved", False)),
        )
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.format_table())
    return 0 if (rep.dry_run or bool(rep.best_label)) else 1


def cmd_init(args) -> int:
    from sleek.remote.templates import scaffold_kernel_file

    dst = scaffold_kernel_file(args.kind, args.path, force=args.force)
    print(f"[init] created {args.kind} starter: {dst}")
    print(f"  Next: sleek inspect {dst} --target sm_100f")
    return 0


def cmd_cache(args) -> int:
    from sleek.remote.aot_cache import default_aot_cache_dir, list_aot_cache, prune_aot_cache

    cdir = Path(args.cache_dir) if args.cache_dir else default_aot_cache_dir()
    action = args.cache_action or "list"
    if action == "path":
        print(str(cdir))
        return 0
    if action == "prune":
        if not args.all and args.keep_days is None:
            print("Specify --keep-days N or --all to prune cached AOT artifacts.", file=sys.stderr)
            return 2
        res = prune_aot_cache(cdir, keep_days=args.keep_days, all_entries=args.all)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"[cache prune] removed={res['removed']}, remaining={res['remaining']}, "
                f"freed={res['freed_bytes'] / 1024:.1f} KiB ({res['cache_dir']})"
            )
        return 0

    entries = list_aot_cache(cdir)
    if args.json:
        print(json.dumps({"cache_dir": str(cdir), "count": len(entries), "entries": entries}, indent=2))
        return 0
    total_kb = sum(e["size_bytes"] for e in entries) / 1024.0
    print(f"Sleek AOT cache ({len(entries)} entries, {total_kb:.1f} KiB): {cdir}")
    for e in entries:
        print(
            f"  {e['target']:<8s} {e['name']:<32s} {e['size_bytes'] / 1024:6.1f} KiB  "
            f"glibc={e['max_glibc'] or '?':<7s} ptx={e['ptx_norm'][:12]}"
        )
    return 0


def cmd_spend(args) -> int:
    from sleek.remote.budget import BudgetLedger, default_ledger_path
    from sleek.remote.executor import DEFAULT_MODAL_MAX_USD

    cap = args.max_usd
    if cap is None:
        env_cap = os.environ.get("SLEEK_MODAL_MAX_USD")
        cap = float(env_cap) if env_cap else DEFAULT_MODAL_MAX_USD
    ledger = BudgetLedger(args.ledger or default_ledger_path(), cap_usd=cap)
    summary = ledger.summary(recent=args.recent)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(f"Sleek Modal spend ledger: {summary['ledger_path']}")
    print(
        f"  spent: ${summary['spent_usd']:.4f} | cap: ${summary['cap_usd']:.2f} | "
        f"remaining: ${summary['remaining_usd']:.4f} | runs: {summary['runs']}"
    )
    if summary["by_gpu"]:
        parts = [f"{g}: {d['runs']}x (${d['cost_usd']:.4f}, {d['wall_s']:.1f}s)" for g, d in sorted(summary["by_gpu"].items())]
        print("  by gpu: " + ", ".join(parts))
    for r in summary["recent"]:
        print(
            f"  {r['timestamp_utc']}  {r['gpu']:<5s}  ${r['cost_usd']:.4f}  {r['wall_s']:6.2f}s  "
            f"{r['status']:<7s}  {r['job']}"
        )
    return 0


def _add_backend_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--backend",
        default="local",
        help="Execution backend: 'local' (default) or 'modal:B200', 'modal:B300', 'modal:H100', 'modal:L4'",
    )
    p.add_argument("--target", default=None, help="Target architecture (e.g. sm_120a, sm_100f, sm_103f)")
    p.add_argument("--max-usd", type=float, default=None, help="Hard USD spend cap for Modal (default: $0.50)")
    p.add_argument("--ledger", default=None, help="Path to Markdown spend ledger (default: $SLEEK_HOME/modal_ledger.md)")
    p.add_argument("--timeout", type=int, default=120, help="Remote container timeout in seconds (default: 120)")
    p.add_argument("--cache-dir", default=None, help="Override AOT .so cache directory")
    p.add_argument("--runtime-lib", default=None, help="Explicit path to libcute_dsl_runtime.so")
    p.add_argument("--wheel", default=None, help="Optional Sleek .whl to install inside remote Modal container")
    p.add_argument("--catalog", default=None, help="Optional custom catalog .py path")
    p.add_argument("--fresh", action="store_true", help="Bypass cached .so and verdict cache")
    p.add_argument("--allow-spill", action="store_true", help="Allow local-memory stack spills during CPU preflight")
    p.add_argument("--no-verdict-cache", action="store_true", help="Disable local verdict cache lookup")
    p.add_argument("--dry-run", action="store_true", help="Build .so bundle and print cost estimate without launching GPU")
    p.add_argument("--json", action="store_true", help="Emit JSON output")


def _add_exec_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("program", help="Catalog program name (e.g. bf16_gemm) or user kernel path (file.py[:symbol])")
    _add_backend_args(p)
    p.add_argument("--dims", default=None, help="Comma-separated dimensions, e.g. M=1024,N=1024,K=1024")
    p.add_argument("--scalars", default=None, help="Comma-separated scalar args, e.g. eps=1e-6")
    p.add_argument("--pin", action="append", default=None, help="Plan pin override KEY=VAL (repeatable)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="sleek",
        description="Sleek: verified Blackwell GPU kernels, PTX checks, and local/Modal .so execution",
    )
    sub = ap.add_subparsers(dest="cmd")

    doc = sub.add_parser("doctor", help="Inspect installation, active GPU, bundled records, and extras")
    doc.add_argument("--no-gpu", action="store_true", help="Skip live CUDA round-trip check")

    cat = sub.add_parser("catalog", help="List shipped Sleek programs and verification status")
    cat.add_argument("--target", default="sm_100f", help="Target architecture for record status (default: sm_100f)")
    cat.add_argument("--filter", default=None, help="Substring filter on program names")
    cat.add_argument("--catalog", default=None, help="Optional custom catalog .py path")
    cat.add_argument("--json", action="store_true", help="Emit JSON output")

    exp = sub.add_parser("explain", help="Print CPU-only plan, mathform, and provenance for a program")
    exp.add_argument("program", help="Catalog program name or user kernel path (file.py[:symbol])")
    exp.add_argument("--target", default=None, help="Target architecture (e.g. sm_120a, sm_100f, sm_103f)")
    exp.add_argument("--pin", action="append", default=None, help="Plan pin override KEY=VAL (repeatable)")
    exp.add_argument("--catalog", default=None, help="Optional custom catalog .py path")

    bld = sub.add_parser("build", help="Compile a program on CPU into the content-addressed .so cache")
    bld.add_argument("program", help="Catalog program name or user kernel path (file.py[:symbol])")
    bld.add_argument("--target", default="sm_100f", help="Target architecture (default: sm_100f)")
    bld.add_argument("--pin", action="append", default=None, help="Plan pin override KEY=VAL (repeatable)")
    bld.add_argument("--cache-dir", default=None, help="Override AOT .so cache directory")
    bld.add_argument("--catalog", default=None, help="Optional custom catalog .py path")
    bld.add_argument("--fresh", action="store_true", help="Ignore existing cache entry")
    bld.add_argument("--json", action="store_true", help="Emit JSON output")

    ins = sub.add_parser("inspect", help="CPU-only static REG/STACK spill, SASS mix, fence_lint, and GLIBC preflight")
    ins.add_argument("program", help="Catalog name, file.py[:symbol], or compiled .so/.o/.cubin/.ptx path")
    ins.add_argument("--target", default="sm_100f", help="Target architecture (default: sm_100f)")
    ins.add_argument("--pin", action="append", default=None, help="Plan pin override KEY=VAL (repeatable)")
    ins.add_argument("--allow-spill", action="store_true", help="Do not fail preflight on STACK > 0")
    ins.add_argument("--cache-dir", default=None, help="Override AOT .so cache directory")
    ins.add_argument("--catalog", default=None, help="Optional custom catalog .py path")
    ins.add_argument("--fresh", action="store_true", help="Ignore existing cache entry")
    ins.add_argument("--json", action="store_true", help="Emit JSON output")

    aud = sub.add_parser(
        "audit",
        help="Blackwell static audit for any .ptx, .cubin/.o/.so, or .py kernel (fence_lint, REG/STACK, SASS, GLIBC)",
    )
    aud.add_argument("path", help="Path to .ptx, .cubin, .o, .so, file.py[:symbol], or catalog program name")
    aud.add_argument("--target", default=None, help="Target architecture (auto-detected from .ptx, default sm_100f for .py)")
    aud.add_argument("--pin", action="append", default=None, help="Plan pin override KEY=VAL (repeatable)")
    aud.add_argument("--allow-spill", action="store_true", help="Do not fail audit on STACK > 0")
    aud.add_argument("--modal", default=None, help="Optional Modal GPU to benchmark after passing audit (e.g. B200, B300)")
    aud.add_argument("--dims", default=None, help="Comma-separated dimensions for --modal bench")
    aud.add_argument("--reps", type=int, default=40, help="Timed repetitions for --modal bench (default: 40)")
    aud.add_argument("--warmup", type=int, default=10, help="Warmup launches for --modal bench (default: 10)")
    aud.add_argument("--max-usd", type=float, default=None, help="Hard USD spend cap for --modal")
    aud.add_argument("--ledger", default=None, help="Spend ledger path for --modal")
    aud.add_argument("--cache-dir", default=None, help="Override AOT .so cache directory")
    aud.add_argument("--catalog", default=None, help="Optional custom catalog .py path")
    aud.add_argument("--fresh", action="store_true", help="Ignore existing cache entry")
    aud.add_argument("--json", action="store_true", help="Emit JSON output")

    run_p = sub.add_parser("run", help="Compile locally (.so cache) and execute on local GPU or Modal")
    _add_exec_args(run_p)
    run_p.add_argument("--reps", type=int, default=10, help="Timed repetitions (default: 10)")
    run_p.add_argument("--warmup", type=int, default=3, help="Warmup launches (default: 3)")
    run_p.add_argument("--input-mode", choices=("oracle", "minimal"), default="oracle", help="Bundle payload mode")
    run_p.add_argument("--use-tuned", action="store_true", help="Apply cached winning schedule pins from TuneCache")

    ver_p = sub.add_parser("verify", help="Verify a program on local GPU or Modal and optionally write a Schema-3 record")
    _add_exec_args(ver_p)
    ver_p.add_argument("--write-record", action="store_true", help="Write Schema-3 verification record JSON on PASS")
    ver_p.add_argument("--record-dir", default=None, help="Directory for written verification records")
    ver_p.add_argument("--use-tuned", action="store_true", help="Apply cached winning schedule pins from TuneCache")
    ver_p.add_argument("--backward", action="store_true", help="Verify 3-kernel tcgen05 attention backward pipeline for an AttentionVariant")
    ver_p.add_argument("--fwd-bwd", action="store_true", help="Verify end-to-end 4-stage fwd -> bwd attention pipeline (O, LSE, dQ, dK, dV)")
    ver_p.add_argument("--bench-dims", default=None, help="Optional separate timing dims for --backward/--fwd-bwd (e.g. T=2048)")
    ver_p.add_argument("--cta-group", type=int, choices=(1, 2), default=None, help="Override tcgen05 CTA group for --backward")
    ver_p.add_argument("--nondet-dq", action="store_true", help="Use opt-in non-deterministic dQ mode for --backward")

    bn_p = sub.add_parser("bench", help="Benchmark a program from cached .so on local GPU or Modal")
    _add_exec_args(bn_p)
    bn_p.add_argument("--reps", type=int, default=40, help="Timed repetitions (default: 40)")
    bn_p.add_argument("--warmup", type=int, default=10, help="Warmup launches (default: 10)")
    bn_p.add_argument("--input-mode", choices=("minimal", "oracle"), default="minimal", help="Bundle payload mode")
    bn_p.add_argument("--use-tuned", action="store_true", help="Apply cached winning schedule pins from TuneCache")
    bn_p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture and time direct launches")
    bn_p.add_argument("--backward", action="store_true", help="Benchmark 3-kernel tcgen05 attention backward pipeline for an AttentionVariant")
    bn_p.add_argument("--fwd-bwd", action="store_true", help="Benchmark end-to-end 4-stage fwd -> bwd attention pipeline")
    bn_p.add_argument("--bench-dims", default=None, help="Optional separate timing dims for --backward/--fwd-bwd (e.g. T=2048)")
    bn_p.add_argument("--cta-group", type=int, choices=(1, 2), default=None, help="Override tcgen05 CTA group for --backward")
    bn_p.add_argument("--nondet-dq", action="store_true", help="Use opt-in non-deterministic dQ mode for --backward")

    cmp_p = sub.add_parser("compare", help="A/B compare two kernels (or two targets) in ONE interleaved container")
    cmp_p.add_argument("base", help="Baseline catalog program or user kernel path (file.py[:symbol])")
    cmp_p.add_argument("candidate", nargs="?", default=None, help="Candidate program (defaults to base when comparing pins/targets)")
    _add_backend_args(cmp_p)
    cmp_p.add_argument("--targets", default=None, help="Compare two targets in one container (e.g. sm_100f,sm_103f on modal:B300)")
    cmp_p.add_argument("--dims", default=None, help="Comma-separated shared dimensions")
    cmp_p.add_argument("--scalars", default=None, help="Comma-separated shared scalar args")
    cmp_p.add_argument("--base-pin", action="append", default=None, help="Plan pin override for baseline (repeatable)")
    cmp_p.add_argument("--cand-pin", action="append", default=None, help="Plan pin override for candidate (repeatable)")
    cmp_p.add_argument("--reps", type=int, default=40, help="Timed repetitions (default: 40)")
    cmp_p.add_argument("--warmup", type=int, default=10, help="Warmup launches (default: 10)")
    cmp_p.add_argument("--input-mode", choices=("oracle", "minimal"), default="oracle", help="Bundle payload mode")
    cmp_p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    cmp_p.add_argument("--no-interleaved", action="store_true", help="Disable alternating A/B interleaved timing")
    cmp_p.add_argument("--backward", action="store_true", help="Compare 3-kernel tcgen05 attention backward pipelines in ONE container")
    cmp_p.add_argument("--bench-dims", default=None, help="Optional separate timing dims for --backward (e.g. T=2048)")
    cmp_p.add_argument("--cta-group", type=int, choices=(1, 2), default=None, help="Override tcgen05 CTA group for --backward")
    cmp_p.add_argument("--nondet-dq", action="store_true", help="Use opt-in non-deterministic dQ mode for --backward")

    bat_p = sub.add_parser("batch", help="Run a JSON sweep of kernels/shapes/pins in ONE container")
    bat_p.add_argument("spec", help="Path to JSON batch specification file")
    _add_backend_args(bat_p)
    bat_p.add_argument("--job", default=None, help="Optional ledger job label")
    bat_p.add_argument("--ref-kernel", default=None, help="Reference kernel name for speedup column")
    bat_p.add_argument("--jobs", type=int, default=4, help="Parallel CPU compile workers (default: 4)")
    bat_p.add_argument("--reps", type=int, default=20, help="Default timed repetitions (default: 20)")
    bat_p.add_argument("--warmup", type=int, default=5, help="Default warmup launches (default: 5)")
    bat_p.add_argument("--input-mode", choices=("oracle", "minimal"), default="oracle", help="Bundle payload mode")

    ini_p = sub.add_parser("init", help="Scaffold a ready-to-run gemm, fused, attention, or external kernel file")
    ini_p.add_argument("kind", choices=("gemm", "fused", "attention", "external"), help="Starter template kind")
    ini_p.add_argument("path", help="Destination .py file path")
    ini_p.add_argument("--force", action="store_true", help="Overwrite existing file")

    tn_p = sub.add_parser("tune", help="CPU-pruned, single-container schedule autotuner on local GPU or Modal")
    _add_exec_args(tn_p)
    tn_p.add_argument("--max-candidates", type=int, default=6, help="Max legal schedule candidates to try (default: 6)")
    tn_p.add_argument("--jobs", type=int, default=4, help="Parallel CPU compile workers (default: 4)")
    tn_p.add_argument("--reps", type=int, default=30, help="Timed repetitions per candidate (default: 30)")
    tn_p.add_argument("--warmup", type=int, default=5, help="Warmup launches per candidate (default: 5)")
    tn_p.add_argument("--input-mode", choices=("oracle", "minimal"), default="oracle", help="Bundle payload mode")
    tn_p.add_argument("--no-save", action="store_true", help="Do not save winning pins to local TuneCache")
    tn_p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture")
    tn_p.add_argument("--no-interleaved", action="store_true", help="Disable alternating interleaved timing")
    tn_p.add_argument("--backward", action="store_true", help="Autotune 3-kernel tcgen05 attention backward schedules in ONE container")
    tn_p.add_argument("--bench-dims", default=None, help="Optional separate timing dims for --backward (e.g. T=2048)")
    tn_p.add_argument("--nondet-dq", action="store_true", help="Autotune opt-in non-deterministic dQ mode for --backward")

    ca_p = sub.add_parser("cache", help="Inspect or prune the local content-addressed AOT .so cache")
    ca_p.add_argument("cache_action", nargs="?", choices=("list", "path", "prune"), default="list")
    ca_p.add_argument("--cache-dir", default=None, help="Override AOT .so cache directory")
    ca_p.add_argument("--keep-days", type=float, default=None, help="For prune: delete entries older than N days")
    ca_p.add_argument("--all", action="store_true", help="For prune: delete all cached entries")
    ca_p.add_argument("--json", action="store_true", help="Emit JSON output")

    sp_p = sub.add_parser("spend", help="Summarize Modal GPU spend from the local Markdown ledger")
    sp_p.add_argument("--ledger", default=None, help="Path to Markdown spend ledger (default: $SLEEK_HOME/modal_ledger.md)")
    sp_p.add_argument("--max-usd", type=float, default=None, help="Cap used for remaining calculation")
    sp_p.add_argument("--recent", type=int, default=10, help="Number of recent runs to show (default: 10)")
    sp_p.add_argument("--json", action="store_true", help="Emit JSON output")

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    dispatch = {
        "doctor": cmd_doctor,
        "catalog": cmd_catalog,
        "explain": cmd_explain,
        "build": cmd_build,
        "inspect": cmd_inspect,
        "audit": cmd_audit,
        "run": cmd_run,
        "verify": cmd_verify,
        "bench": cmd_bench,
        "compare": cmd_compare,
        "batch": cmd_batch,
        "tune": cmd_tune,
        "init": cmd_init,
        "cache": cmd_cache,
        "spend": cmd_spend,
    }
    fn = dispatch.get(args.cmd)
    if fn is None:
        ap.print_help()
        return 0
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
