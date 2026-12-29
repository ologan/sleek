# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI command for ``sleek bench mod.py::fn [--vs mod.py::baseline]``."""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

__all__ = ["add_bench_subparser", "cmd_bench", "load_callable_spec"]


def load_callable_spec(spec: str, *, require_callable: bool = True) -> tuple[str, Any]:
    """Load an object formatted as ``path/to/mod.py::attr[.subattr]`` (also accepts single ``:``)."""
    sep = "::" if "::" in spec else ":"
    if sep not in spec:
        raise ValueError(
            f"Expected 'module.py::callable' spec, got {spec!r}"
        )
    mod_path_s, attr_path = spec.split(sep, 1)
    mod_path = Path(mod_path_s).resolve()
    if not mod_path.is_file():
        raise FileNotFoundError(f"Module file not found: {mod_path}")
    attr_path = attr_path.strip()
    if not attr_path:
        raise ValueError(f"Missing callable name in spec {spec!r}")
    mod_name = f"_sleek_cli_bench_{abs(hash(str(mod_path)))}"
    mod_spec = importlib.util.spec_from_file_location(mod_name, str(mod_path))
    if mod_spec is None or mod_spec.loader is None:
        raise ImportError(f"Cannot load module from {mod_path}")
    mod = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_name] = mod
    mod_spec.loader.exec_module(mod)
    obj: Any = mod
    for part in attr_path.split("."):
        if not hasattr(obj, part):
            raise AttributeError(f"{mod_path} has no attribute {attr_path!r} (missing {part!r})")
        obj = getattr(obj, part)
    if require_callable and not callable(obj):
        raise TypeError(f"{spec!r} resolved to non-callable {type(obj).__name__}")
    return f"{mod_path.stem}::{attr_path}", obj


def add_bench_subparser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "bench",
        help="Interleaved A/B benchmark with median, 95%% CI, roofline stats, and SVG chart",
    )
    p.add_argument("target_spec", metavar="MOD.py::FN", help="Callable to benchmark")
    p.add_argument("--vs", dest="baseline_spec", default=None, metavar="MOD.py::BASE", help="Baseline callable for interleaved A/B comparison")
    p.add_argument("--target", default=None, help="SM target for roofline preset (e.g. sm_100f, sm_120a)")
    p.add_argument("--no-graph", action="store_true", help="Benchmark eagerly on CPU/host without CUDA Graph capture")
    p.add_argument("--no-l2-flush", action="store_true", help="Disable L2 cache flush between replays")
    p.add_argument("--no-rotate", action="store_true", help="Disable interleaved A/B round rotation")
    p.add_argument("--rounds", type=int, default=7, help="Interleaved timing rounds (default: 7)")
    p.add_argument("--warmup", type=int, default=2, help="Warmup iterations (default: 2)")
    p.add_argument("--launches", type=int, default=None, help="Launches per replay window")
    p.add_argument("--flush-l2-mb", type=int, default=None, help="Explicit L2 flush buffer size in MiB")
    p.add_argument("--bytes", dest="work_bytes", type=int, default=0, help="Bytes transferred per call for TB/s roofline")
    p.add_argument("--flops", dest="work_flops", type=int, default=0, help="FLOPs executed per call for TFLOP/s roofline")
    p.add_argument("--precision", default="bf16", help="Compute precision for roofline (fp32, bf16, fp8, nvfp4)")
    p.add_argument("--svg", default=None, metavar="PATH", help="Write SVG latency/roofline chart to PATH")
    p.add_argument("--json", action="store_true", help="Emit JSON report")
    return p


def cmd_bench(args: argparse.Namespace) -> int:
    from sleek.bench import WorkSpec, bench

    cand_label, cand_fn = load_callable_spec(args.target_spec)
    base_label = None
    base_fn = None
    if args.baseline_spec:
        base_label, base_fn = load_callable_spec(args.baseline_spec)

    work = WorkSpec(
        bytes=int(getattr(args, "work_bytes", 0) or 0),
        flops=int(getattr(args, "work_flops", 0) or 0),
        precision=str(getattr(args, "precision", "bf16") or "bf16"),
    )
    rep = bench(
        cand_fn,
        baseline=base_fn,
        graph=not bool(args.no_graph),
        l2_flush=not bool(args.no_l2_flush),
        rotate=not bool(args.no_rotate),
        work=work,
        rounds=int(args.rounds),
        warmup=int(args.warmup),
        launches=args.launches,
        flush_l2_mb=getattr(args, "flush_l2_mb", None),
        target=args.target,
        name=cand_label,
        baseline_name=base_label,
    )
    if args.svg:
        rep.save_svg(args.svg)
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2))
    else:
        print(rep.explain())
        if args.svg:
            print(f"  svg                 : {args.svg}")
    failed = bool(rep.candidate.error) or bool(rep.baseline is not None and rep.baseline.error)
    return 1 if failed else 0
