# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Local CPU/inspection CLI commands (doctor, catalog, explain, build, inspect, audit, init, skills)."""
from __future__ import annotations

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


def _cli_tool_version(name: str) -> str:
    import re
    import shutil
    import subprocess

    path = shutil.which(name)
    if not path:
        return "not found"
    try:
        out = subprocess.check_output([path, "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
        m = re.search(r"release\s+([\d.]+),\s*V([\d.]+)", out)
        if m:
            return f"{m.group(1)} (V{m.group(2)})"
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        return lines[-1] if lines else "unknown"
    except Exception:
        return "unknown"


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

    dev_arch = None if args.no_gpu else R.active_device_arch()
    dev_name = "skipped (--no-gpu)" if args.no_gpu else "none (CPU-only)"
    cuda_drv: str = "unavailable"
    graph_caps: dict[str, bool] = {}
    locality_dict: dict[str, Any] | None = None
    if not args.no_gpu:
        try:
            drv_maj, drv_min = sleek.cuda.driver_version()
            cuda_drv = f"{drv_maj}.{drv_min}"
            graph_caps = sleek.cuda.graph_capabilities()
            if graph_caps.get("green_contexts"):
                locality_dict = sleek.cuda.locality_info().to_dict()
        except Exception:
            cuda_drv = "unavailable"
            graph_caps = {}
            locality_dict = None
    else:
        cuda_drv = "skipped (--no-gpu)"

    from sleek.ptx import parse_ptxas_version

    ptxas_v = parse_ptxas_version()["display"]
    nvdisasm_v = _cli_tool_version("nvdisasm")
    cuobjdump_v = _cli_tool_version("cuobjdump")

    if dev_arch is not None:
        try:
            import importlib

            dev_name = str(importlib.import_module("sleek._native").device_name())
        except Exception:
            dev_name = dev_arch

    matching_records = 0
    if dev_arch is not None:
        for tgt, cnt in per_target.items():
            if R.target_matches_device(tgt, dev_arch):
                matching_records += cnt

    numa_info: dict[str, Any] | None = None
    try:
        numa_info = sleek.numa.doctor_summary(probe_cuda=not args.no_gpu)
    except Exception:
        numa_info = None

    bundled_skills: list[str] = []
    try:
        from sleek._skills import list_skills

        bundled_skills = [s.name for s in list_skills()]
    except Exception:
        bundled_skills = []

    shipped = len(shipped_names())
    catalog_ok = os.path.isfile(P.CATALOG)
    data_ok = os.path.isdir(P.LOCKS) and bool(per_target)

    gpu_check = "skipped (no active CUDA device or --no-gpu)"
    if catalog_ok and data_ok and dev_arch is not None and not args.no_gpu:
        x = sleek.from_numpy(np.arange(16, dtype=np.float32)).to("cuda")
        y = x.to("cpu").numpy()
        assert int(y.sum()) == 120, f"GPU round-trip failed: sum={y.sum()}"
        gpu_check = f"PASS (torch-free CUDA round-trip on {dev_arch})"

    ok = catalog_ok and data_ok
    if getattr(args, "json", False):
        payload = {
            "ok": ok,
            "version": sleek_v,
            "install_kind": install_kind,
            "package": pkg_file,
            "data_root": str(P.ROOT),
            "sleek_home": str(P.sleek_home()),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sleek_ptx": ptx_v,
            "cutlass_dsl": cutlass_v,
            "modal": modal_v,
            "cuda_driver_api": cuda_drv,
            "ptxas": ptxas_v,
            "cuobjdump": cuobjdump_v,
            "nvdisasm": nvdisasm_v,
            "graph_capabilities": graph_caps,
            "locality": locality_dict,
            "numa": numa_info,
            "device": dev_name,
            "target": dev_arch,
            "catalog_programs": shipped,
            "records": per_target,
            "matching_records": matching_records,
            "by_class": per_class,
            "skills": bundled_skills,
            "gpu_check": gpu_check,
        }
        print(json.dumps(payload, indent=2))
        return 0 if ok else 1

    print(f"Sleek {sleek_v} ({install_kind})")
    print(f"  package:    {pkg_file}")
    print(f"  data root:  {P.ROOT}")
    print(f"  sleek home: {P.sleek_home()}")
    print(
        f"  python:     {platform.python_version()} | numpy: {np.__version__} | "
        f"sleek-ptx: {ptx_v} | cutlass-dsl: {cutlass_v} | modal: {modal_v}"
    )
    print(f"  cuda tools: driver={cuda_drv} | ptxas={ptxas_v} | cuobjdump={cuobjdump_v} | nvdisasm={nvdisasm_v}")
    if graph_caps:
        enabled = [k for k, v in sorted(graph_caps.items()) if v]
        disabled = [k for k, v in sorted(graph_caps.items()) if not v]
        cap_s = f"{len(enabled)}/{len(graph_caps)} active"
        if disabled:
            cap_s += f" (missing: {', '.join(disabled)})"
        print(f"  graphs 13+: {cap_s}")
    if locality_dict is not None:
        mps_tag = "MPS active" if locality_dict["mps_active"] else "MPS off"
        print(
            f"  locality:   {locality_dict['locality_domain_count']} domain(s), "
            f"uniform={locality_dict['per_domain_uniform_sms']} SMs, max={locality_dict['per_domain_max_sms']} SMs, "
            f"cosched_align={locality_dict['coscheduled_alignment']} ({mps_tag})"
        )
    if numa_info is not None:
        print(f"  numa:       {numa_info['summary']}")
    print(f"  device:     {dev_name} (target: {dev_arch or 'none'})")
    print(f"  catalog:    {shipped} shipped site programs")
    print(f"  records:    {per_target or 'none'}" + (f" ({matching_records} apply to {dev_arch})" if dev_arch else ""))
    print(f"  by class:   {per_class}")
    skills_txt = f"{len(bundled_skills)} bundled ({', '.join(bundled_skills)})" if bundled_skills else "none"
    print(f"  skills:     {skills_txt}")

    if not catalog_ok:
        print(f"ERROR: catalog missing at {P.CATALOG}", file=sys.stderr)
        return 1
    if not data_ok:
        print(f"ERROR: bundled locks/baselines missing under {P.ROOT}", file=sys.stderr)
        return 1

    print(f"  gpu check:  {gpu_check}")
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


def cmd_explain(args) -> int:
    import sleek
    from sleek.dsl._core.explain import explain as dsl_explain
    from sleek.remote.aot_cache import (
        _is_attention_variant_obj,
        _is_external_kernel_obj,
        _is_program_obj,
        _load_program_from_file,
        parse_program_spec,
        resolve_program,
    )

    raw_variant = None
    fspec = parse_program_spec(args.program) if isinstance(args.program, str) else None
    try:
        if fspec is not None:
            fpath, sym = fspec
            loaded = _load_program_from_file(fpath, sym)
            if _is_attention_variant_obj(loaded):
                raw_variant = loaded
                prog = loaded.program(target=args.target or "sm_100f", catalog=args.catalog)
            else:
                prog = loaded
        else:
            prog, _ = resolve_program(args.program, catalog=args.catalog, target=args.target)
    except KeyError:
        print(
            f"[explain] unknown catalog program {args.program!r} (run `sleek catalog` to list shipped programs, "
            "or pass a user kernel path like path/to/kernel.py[:symbol])",
            file=sys.stderr,
        )
        return 2
    except (FileNotFoundError, ValueError, AttributeError, TypeError) as exc:
        print(f"[explain] {exc}", file=sys.stderr)
        return 2

    if _is_external_kernel_obj(prog):
        print(sleek.explain(prog))
        return 0
    if args.target and _is_program_obj(prog):
        prog.target = args.target
    pins = _parse_pins(getattr(args, "pin", None))
    if pins and _is_program_obj(prog):
        prog.pin(pins, "sleek explain --pin")
    if raw_variant is not None:
        eff_t = args.target or getattr(prog, "target", "sm_100f")
        print(raw_variant.explain(target=eff_t))
        print()
    print(dsl_explain(prog))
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


def _run_inspection(args, *, label: str) -> int:
    """Shared static preflight inspection engine backing both ``sleek inspect`` and ``sleek audit``."""
    from types import SimpleNamespace

    from sleek.dsl._core.base import TARGETS
    from sleek.dsl.arch import describe_target, hardware_budget
    from sleek.dsl.inspect import format_inspection_report, inspect_artifact
    from sleek.remote.aot_cache import compile_program_aot

    spec = args.path if label == "audit" else args.program
    target_arg = args.target or ""
    p_cand = Path(spec)
    art = None
    if p_cand.is_file() and p_cand.suffix.lower() in (".ptx", ".cubin", ".o", ".so", ".fatbin"):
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
            spec,
            target=tgt,
            pins=pins,
            fresh=args.fresh,
            cache_dir=args.cache_dir,
            catalog=args.catalog,
            allow_spill=bool(args.allow_spill),
        )
        rep = inspect_artifact(art, max_stack_bytes=(-1 if args.allow_spill else 0))
        eff_tgt = tgt
        budget = hardware_budget(tgt) if tgt in TARGETS else None

    modal_res = None
    modal_gpu = getattr(args, "modal", None)
    if modal_gpu and rep.preflight_ok:
        if art is None:
            print(
                f"[{label}] --modal requires a Python kernel (.py[:symbol]) or catalog program, "
                "not a raw .ptx/.cubin/.o/.so binary",
                file=sys.stderr,
            )
            return 2
        from .remote import _build_executor

        gpu = str(modal_gpu).strip()
        backend = gpu if gpu.startswith("modal:") else f"modal:{gpu}"
        ex_args = SimpleNamespace(
            backend=backend,
            target=eff_tgt or None,
            max_usd=args.max_usd,
            ledger=args.ledger,
            timeout=120,
            cache_dir=args.cache_dir,
            runtime_lib=None,
            wheel=None,
            allow_spill=bool(args.allow_spill),
            no_verdict_cache=False,
        )
        ex = _build_executor(ex_args)
        dims = _parse_kv_dims(args.dims)
        pins = _parse_pins(getattr(args, "pin", None))
        modal_res = ex.bench(
            spec,
            dims=dims,
            pins=pins,
            reps=args.reps,
            warmup=args.warmup,
            fresh=args.fresh,
            catalog=args.catalog,
        )

    json_key = "audit" if label == "audit" else "inspection"
    if args.json:
        payload: dict[str, Any] = {json_key: rep.to_dict(), "hardware_budget": budget}
        if modal_res is not None:
            payload["modal_bench"] = modal_res.to_dict() if hasattr(modal_res, "to_dict") else modal_res
        print(json.dumps(payload, indent=2))
        return 0 if rep.preflight_ok else 1

    if budget:
        print(describe_target(budget["target"]))
    report_txt = format_inspection_report(rep)
    if label != "inspect":
        report_txt = report_txt.replace("[inspect]", f"[{label}]", 1)
    print(report_txt)
    if modal_res is not None:
        med = getattr(modal_res, "median_ms", None)
        tflops = getattr(modal_res, "tflops", None)
        cost = getattr(modal_res, "cost_usd", None)
        parts = [f"backend=modal:{modal_gpu}"]
        if med is not None:
            parts.append(f"median={med:.3f} ms")
        if tflops is not None:
            parts.append(f"tflops={tflops:.1f}")
        if cost is not None:
            parts.append(f"cost=${cost:.4f}")
        print("  [modal] " + " | ".join(parts))
    return 0 if rep.preflight_ok else 1


def cmd_inspect(args) -> int:
    return _run_inspection(args, label="inspect")


def cmd_audit(args) -> int:
    return _run_inspection(args, label="audit")


def cmd_init(args) -> int:
    from sleek.remote.templates import scaffold_kernel_file

    dst = scaffold_kernel_file(args.kind, args.path, force=args.force)
    print(f"[init] created {args.kind} starter: {dst}")
    if args.kind == "autograd":
        print(f"  Next: python3 {dst}          (CPU gradcheck + SlabPlan; add --gpu for Blackwell CUDAGraph)")
    else:
        print(f"  Next: sleek inspect {dst} --target sm_100f")
    return 0


def cmd_skills(args) -> int:
    from sleek._skills import install_skills, list_skills, resolve_target_dirs, skills_dir

    action = getattr(args, "skills_action", None) or "list"
    if action == "path":
        try:
            print(str(skills_dir()))
        except FileNotFoundError as exc:
            print(f"[skills] {exc}", file=sys.stderr)
            return 1
        return 0

    if action == "install":
        try:
            targets = resolve_target_dirs(
                claude=bool(args.claude),
                all_targets=bool(args.all),
                global_install=bool(args.global_install),
                dest=args.dest,
            )
            res = install_skills(
                target_dirs=targets,
                names=args.skill,
                force=bool(args.force),
                dry_run=bool(args.dry_run),
            )
        except ValueError as exc:
            print(f"[skills] {exc}", file=sys.stderr)
            return 2
        except (FileExistsError, FileNotFoundError) as exc:
            print(f"[skills] {exc}", file=sys.stderr)
            return 1
        if getattr(args, "json", False):
            print(json.dumps(res, indent=2))
            return 0
        tag = "[skills install dry-run]" if res["dry_run"] else "[skills install]"
        for item in res["installed"]:
            print(f"{tag} {item['action']:<9s} {item['name']} -> {item['dest']} ({len(item['files'])} files)")
        for item in res["skipped"]:
            print(f"{tag} skipped   {item['name']} -> {item['dest']} ({item['reason']})")
        return 0

    try:
        root = skills_dir()
        items = list_skills(root)
    except FileNotFoundError as exc:
        print(f"[skills] {exc}", file=sys.stderr)
        return 1
    if getattr(args, "json", False):
        print(json.dumps({"source_dir": str(root), "skills": [s.to_dict() for s in items]}, indent=2))
        return 0
    print(f"Sleek bundled Agent Skills ({len(items)}) from {root}:")
    for s in items:
        desc = s.description if len(s.description) <= 100 else s.description[:97] + "..."
        print(f"  {s.name:<24s} ({len(s.files)} file{'s' if len(s.files) != 1 else ''})  {desc}")
    print("Install into this repo: sleek skills install   (add --claude, --all, or --global)")
    return 0


def cmd_synthesize(args) -> int:
    from sleek.dsl._core.catalog import load_catalog
    from sleek.dsl.synthesize import (
        attention_bwd_schedule_space,
        attention_fwd_schedule_space,
        gemm_schedule_space,
        synthesize_blockwise_fp8_schedules,
        synthesize_fp8_attn_schedules,
        synthesize_program_schedules,
        synthesize_schedules,
    )

    spec = str(args.kind_or_program).strip()
    target = str(args.target or "sm_100f")
    head_dim = int(args.head_dim)
    top_k = int(args.top_k)
    do_compile = bool(args.compile)

    if spec in ("gemm", "attn_fwd", "attn_bwd") and do_compile:
        print(
            f"[synthesize] --compile is not supported for abstract POR-only schedule space {spec!r}; "
            "omit --compile for CPU resource/POR synthesis, or use a compilable emitter/program "
            "(blockwise_fp8, fp8_attn, or a catalog program such as bf16_gemm)",
            file=sys.stderr,
        )
        return 2

    if spec == "gemm":
        space = gemm_schedule_space(target=target)
        report = synthesize_schedules(space, compile_top_k=top_k)
    elif spec == "attn_fwd":
        space = attention_fwd_schedule_space(target=target, head_dim=head_dim)
        report = synthesize_schedules(space, compile_top_k=top_k)
    elif spec == "attn_bwd":
        space = attention_bwd_schedule_space(target=target, head_dim=head_dim)
        report = synthesize_schedules(space, compile_top_k=top_k)
    elif spec == "blockwise_fp8":
        report = synthesize_blockwise_fp8_schedules(
            target=target,
            compile_top_k=top_k,
            compile=do_compile,
        )
    elif spec == "fp8_attn":
        report = synthesize_fp8_attn_schedules(
            target=target,
            head_dim=head_dim,
            compile_top_k=top_k,
            compile=do_compile,
        )
    else:
        cat = load_catalog(args.catalog)
        if spec not in set(cat.names()):
            print(
                f"[synthesize] unknown schedule kind or catalog program {spec!r} "
                "(use one of gemm, attn_fwd, attn_bwd, blockwise_fp8, fp8_attn, or run `sleek catalog`)",
                file=sys.stderr,
            )
            return 2
        prog = cat.program(spec)
        report = synthesize_program_schedules(
            prog,
            target=target,
            compile_top_k=top_k,
            compile=do_compile,
        )

    if getattr(args, "json", False):
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(report.explain())
    return 0 if len(report.survivors()) >= 1 else 1
