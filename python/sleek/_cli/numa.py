# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI command for ``sleek numa`` (show, probe, init, exec)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

__all__ = ["add_numa_subparser", "cmd_numa"]


def add_numa_subparser(sub: argparse._SubParsersAction) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "numa",
        help="Inspect host NUMA/GPU topology, empirically probe transfers, save config, or exec pinned",
    )
    p.add_argument("--json", action="store_true", help="Emit JSON output (for default show action)")
    p.add_argument("--device", type=int, default=None, help="Filter/target GPU device ordinal (for default show action)")
    nsub = p.add_subparsers(dest="numa_action")

    sh = nsub.add_parser("show", help="Show NUMA nodes, memoryless dies, GPUs, current affinity, and recommended bindings")
    sh.add_argument("--device", type=int, default=argparse.SUPPRESS, help="Focus on a specific GPU device ordinal")
    sh.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")

    pr = nsub.add_parser("probe", help="Benchmark pinned HtoD/DtoH bandwidth & latency across RAM-bearing NUMA nodes")
    pr.add_argument("--device", type=int, default=argparse.SUPPRESS, help="Target GPU device ordinal (default: all visible GPUs)")
    pr.add_argument("--size-mb", type=int, default=32, help="Large transfer size in MiB (default: 32)")
    pr.add_argument("--small-kb", type=int, default=64, help="Small latency packet size in KiB (default: 64)")
    pr.add_argument("--reps", type=int, default=16, help="Timed repetitions per direction/size (default: 16)")
    pr.add_argument("--warmup", type=int, default=4, help="Warmup iterations (default: 4)")
    pr.add_argument(
        "--save",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Save measured config to PATH (or ~/.config/sleek/numa.json if PATH omitted)",
    )
    pr.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")

    ini = nsub.add_parser("init", help="Generate and save ~/.config/sleek/numa.json (probes GPU unless --no-probe)")
    ini.add_argument("--no-probe", action="store_true", help="Derive config from sysfs topology without GPU transfer probing")
    ini.add_argument("--path", default=None, help="Destination JSON config path (default: ~/.config/sleek/numa.json)")
    ini.add_argument("--size-mb", type=int, default=32, help="Large transfer size in MiB when probing (default: 32)")
    ini.add_argument("--reps", type=int, default=16, help="Timed repetitions when probing (default: 16)")
    ini.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")

    ex = nsub.add_parser("exec", help="Apply NUMA CPU + memory policy directly and exec a command (no numactl required)")
    ex.add_argument(
        "--role",
        choices=("gpu", "cpu", "gpu_feeder", "cpu_offload"),
        required=True,
        help="NUMA placement role: 'gpu' (quiet transfer station) or 'cpu' (offload off GPU node)",
    )
    ex.add_argument("--device", type=int, default=0, help="Target GPU device ordinal (default: 0)")
    ex.add_argument("--strict", action="store_true", help="Fail instead of warning if CPU affinity or set_mempolicy is denied")
    ex.add_argument("--config", default=None, help="Optional path to saved numa.json config")
    ex.add_argument("command", nargs=argparse.REMAINDER, help="Command to execute (separate with '--')")

    return p


def _cmd_show(args: argparse.Namespace) -> int:
    from sleek import numa

    topo = numa.detect_topology()
    cfg_path = numa.default_config_path()
    cfg_status = "none"
    cfg = None
    try:
        cfg = numa.load_config(cfg_path)
        if cfg is not None:
            cfg_status = (
                "matching (measured)" if (cfg.topology_fingerprint == topo.fingerprint and cfg.measured)
                else "matching (topology)" if cfg.topology_fingerprint == topo.fingerprint
                else f"stale (saved={cfg.topology_fingerprint}, live={topo.fingerprint})"
            )
    except Exception as exc:
        cfg_status = f"invalid ({exc})"
        cfg = None

    target_dev = getattr(args, "device", None)
    if target_dev is not None and topo.gpus and topo.gpu(target_dev) is None:
        avail = [g.device_index for g in topo.gpus]
        print(f"[numa] GPU device {target_dev} not found (available: {avail})", file=sys.stderr)
        return 2

    if target_dev is not None:
        dev_ids = [int(target_dev)]
    elif topo.gpus:
        dev_ids = [g.device_index for g in topo.gpus]
    else:
        dev_ids = [0]

    feeders = {
        idx: numa.plan_for_device(idx, role="gpu_feeder", topology=topo, config=cfg)
        for idx in dev_ids
    }
    offload = numa.plan_for_device(target_dev, role="cpu_offload", topology=topo, config=cfg)

    aff = numa.current_cpu_affinity()
    aff_nodes: list[int] = []
    if aff is not None:
        aff_set = set(aff)
        aff_nodes = [n.node_id for n in topo.nodes if n.cpus and (set(n.cpus) & aff_set)]

    doc = numa.doctor_summary(topology=topo)

    if getattr(args, "json", False):
        payload: dict[str, Any] = {
            "topology": topo.to_dict(),
            "current_affinity": {
                "cpus": list(aff) if aff is not None else None,
                "cpulist": numa.format_id_list(aff) if aff is not None else None,
                "nodes": aff_nodes,
                "mems_allowed": list(numa.current_mems_allowed() or ()),
            },
            "config": {
                "path": str(cfg_path),
                "status": cfg_status,
            },
            "health": doc,
            "gpu_feeders": {str(k): v.to_dict() for k, v in sorted(feeders.items())},
            "cpu_offload": offload.to_dict(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(topo.explain())
    aff_s = numa.format_id_list(aff) if aff is not None else "unavailable"
    nodes_s = numa.format_id_list(aff_nodes) if aff_nodes else "none"
    print(f"\nCurrent process: cpus=[{aff_s}] (nodes=[{nodes_s}])")
    print(f"Saved config:    {cfg_path} ({cfg_status})")
    print(f"Health:          {doc['summary']}")
    print("\nRecommended placements:")
    for idx, pl in sorted(feeders.items()):
        print(f"  [gpu_feeder:{idx}]")
        for line in pl.explain().splitlines():
            print(f"    {line}")
        print(f"    sleek:   sleek numa exec --role gpu --device {idx} -- <cmd...>")
    print("  [cpu_offload]")
    for line in offload.explain().splitlines():
        print(f"    {line}")
    print("    sleek:   sleek numa exec --role cpu -- <cmd...>")
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    from sleek import numa

    topo = numa.detect_topology()
    try:
        results = numa.benchmark_transfers(
            devices=args.device,
            size_mb=args.size_mb,
            small_kb=args.small_kb,
            reps=args.reps,
            warmup=args.warmup,
            topology=topo,
        )
    except (RuntimeError, ValueError) as exc:
        print(f"[numa probe] {exc}", file=sys.stderr)
        return 1

    saved_path: Path | None = None
    cfg: numa.NumaConfig | None = None
    if args.save is not None:
        cfg = numa._config_from_benchmarks(topo, results)
        dst = None if args.save == "" else Path(args.save)
        saved_path = numa.save_config(cfg, dst)

    if getattr(args, "json", False):
        payload: dict[str, Any] = {
            "topology_fingerprint": topo.fingerprint,
            "size_mb": int(args.size_mb),
            "small_kb": int(args.small_kb),
            "reps": int(args.reps),
            "benchmarks": [b.to_dict() for b in results],
            "saved_path": str(saved_path) if saved_path is not None else None,
        }
        print(json.dumps(payload, indent=2))
        return 0

    for b in results:
        print(
            f"GPU {b.device_index}: {b.gpu_name} ({b.pci_bus_id or 'unknown-pci'}) "
            f"[reported_node={b.reported_numa_node}, best_node={b.best_node}]"
        )
        print(
            f"  {'Node':<6s} {'CPUs':<16s} {'HtoD GB/s':>10s} {'DtoH GB/s':>10s} "
            f"{f'{args.small_kb}KB HtoD us':>13s} {f'{args.small_kb}KB DtoH us':>13s}  Status"
        )
        for m in b.measurements:
            cpus_s = numa.format_id_list(m.cpus) or "-"
            tag = "BEST" if m.mem_node == b.best_node else ""
            if m.mem_node == b.reported_numa_node:
                tag = f"{tag} (ACPI)".strip()
            print(
                f"  {m.mem_node:<6d} {cpus_s:<16s} {m.htod_gbps:10.2f} {m.dtoh_gbps:10.2f} "
                f"{m.small_htod_us:13.2f} {m.small_dtoh_us:13.2f}  {tag}"
            )
        best_m = next((m for m in b.measurements if m.mem_node == b.best_node), None)
        dtoh_vals = [m.dtoh_gbps for m in b.measurements if m.dtoh_gbps > 0]
        dtoh_lat_vals = [m.small_dtoh_us for m in b.measurements if m.small_dtoh_us > 0]
        dtoh_sp = (best_m.dtoh_gbps / min(dtoh_vals)) if (best_m and dtoh_vals) else 1.0
        dtoh_lat_sp = (max(dtoh_lat_vals) / best_m.small_dtoh_us) if (best_m and best_m.small_dtoh_us > 0 and dtoh_lat_vals) else 1.0
        print(
            f"  Speedup vs worst: HtoD={b.speedup_htod_vs_worst:.2f}x, DtoH={dtoh_sp:.2f}x | "
            f"small-packet latency: HtoD={b.speedup_latency_vs_worst:.2f}x, DtoH={dtoh_lat_sp:.2f}x"
        )
    if saved_path is not None:
        print(f"Saved measured NUMA config to: {saved_path}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    from sleek import numa

    dst = Path(args.path).expanduser() if args.path else numa.default_config_path()
    cfg = numa.generate_config(
        probe_gpu=not bool(args.no_probe),
        save_path=dst,
        size_mb=args.size_mb,
        reps=args.reps,
    )
    if getattr(args, "json", False):
        print(json.dumps({"path": str(dst), "config": cfg.to_dict()}, indent=2))
        return 0
    print(f"[numa init] wrote {dst}")
    print(cfg.explain())
    return 0


def _cmd_exec(args: argparse.Namespace) -> int:
    from sleek import numa

    cmd = list(args.command or [])
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        print("[numa exec] missing command (usage: sleek numa exec --role gpu|cpu -- <cmd...>)", file=sys.stderr)
        return 2

    role = "gpu_feeder" if args.role in ("gpu", "gpu_feeder") else "cpu_offload"
    try:
        pl = numa.plan_for_device(
            device=args.device,
            role=role,
            config_path=args.config,
        )
        binding = numa.apply(pl, strict=bool(args.strict))
    except (OSError, ValueError) as exc:
        print(f"[numa exec] {exc}", file=sys.stderr)
        return 1

    for w in binding.warnings:
        print(f"[numa exec] WARN: {w}", file=sys.stderr)

    try:
        os.execvp(cmd[0], cmd)
    except FileNotFoundError:
        print(f"[numa exec] command not found: {cmd[0]}", file=sys.stderr)
        return 127
    except OSError as exc:
        print(f"[numa exec] failed to exec {cmd[0]!r}: {exc}", file=sys.stderr)
        return 126
    return 0


def cmd_numa(args: argparse.Namespace) -> int:
    action = getattr(args, "numa_action", None) or "show"
    if action == "show":
        return _cmd_show(args)
    if action == "probe":
        return _cmd_probe(args)
    if action == "init":
        return _cmd_init(args)
    if action == "exec":
        return _cmd_exec(args)
    print(f"[numa] unknown action: {action!r}", file=sys.stderr)
    return 2
