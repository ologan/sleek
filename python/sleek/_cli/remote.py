# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Execution, benchmarking, autotuning, cache, and spend CLI commands for ``sleek``."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from .local import _parse_kv_dims, _parse_kv_scalars, _parse_pins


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
        if getattr(args, "json", False):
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
        if getattr(args, "json", False):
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
