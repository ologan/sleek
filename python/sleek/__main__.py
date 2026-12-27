# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CLI entrypoint for ``sleek`` / ``python -m sleek``."""
from __future__ import annotations

import argparse

from ._cli import (
    add_serve_subparser,
    add_verify_port_subparser,
    cmd_audit,
    cmd_batch,
    cmd_bench,
    cmd_build,
    cmd_cache,
    cmd_catalog,
    cmd_compare,
    cmd_doctor,
    cmd_explain,
    cmd_init,
    cmd_inspect,
    cmd_run,
    cmd_serve,
    cmd_skills,
    cmd_spend,
    cmd_synthesize,
    cmd_tune,
    cmd_verify,
    cmd_verify_port,
)
from ._cli.numa import add_numa_subparser, cmd_numa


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
    from sleek import __version__

    ap = argparse.ArgumentParser(
        prog="sleek",
        description="Sleek: verified Blackwell GPU kernels, PTX checks, and local/Modal .so execution",
    )
    ap.add_argument("-V", "--version", action="version", version=f"%(prog)s {__version__}")
    sub = ap.add_subparsers(dest="cmd")

    doc = sub.add_parser("doctor", help="Inspect installation, active GPU, bundled records, and extras")
    doc.add_argument("--no-gpu", action="store_true", help="Skip CUDA device probing and live round-trip check")
    doc.add_argument("--json", action="store_true", help="Emit JSON output")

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

    ini_p = sub.add_parser("init", help="Scaffold a ready-to-run gemm, fused, attention, external, or autograd starter")
    ini_p.add_argument(
        "kind",
        choices=("gemm", "fused", "attention", "external", "autograd"),
        help="Starter template kind",
    )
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

    sk_p = sub.add_parser("skills", help="List or install Sleek's bundled Agent Skills")
    sk_p.add_argument("--json", action="store_true", help="Emit JSON output (for default list action)")
    sk_sub = sk_p.add_subparsers(dest="skills_action")

    sk_list = sk_sub.add_parser("list", help="List bundled Sleek Agent Skills")
    sk_list.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")

    sk_sub.add_parser("path", help="Print path to Sleek's bundled skills directory")

    sk_ins = sk_sub.add_parser(
        "install",
        help="Install bundled skills into .agents/skills/ (default), .claude/skills/, or both",
    )
    sk_ins.add_argument("--claude", action="store_true", help="Install into .claude/skills/ instead of .agents/skills/")
    sk_ins.add_argument("--all", action="store_true", help="Install into both .agents/skills/ and .claude/skills/")
    sk_ins.add_argument(
        "--global",
        dest="global_install",
        action="store_true",
        help="Install into user home (~/.agents/skills/ or ~/.claude/skills/) instead of current directory",
    )
    sk_ins.add_argument("--dest", default=None, help="Install into an explicit target directory")
    sk_ins.add_argument(
        "--skill",
        action="append",
        default=None,
        help="Install only specific skill name(s), e.g. --skill sleek-kernels (repeatable)",
    )
    sk_ins.add_argument("--force", action="store_true", help="Overwrite existing skill directories")
    sk_ins.add_argument("--dry-run", action="store_true", help="Print planned installs without writing files")
    sk_ins.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="Emit JSON output")

    syn_p = sub.add_parser(
        "synthesize",
        help="Tier-2 Peled-POR offline schedule synthesizer (resource + POR + optional CPU compile/lint/dedup)",
    )
    syn_p.add_argument(
        "kind_or_program",
        help="Schedule space kind (gemm, attn_fwd, attn_bwd, blockwise_fp8, fp8_attn) or catalog program name",
    )
    syn_p.add_argument("--target", default="sm_100f", help="Target architecture (default: sm_100f)")
    syn_p.add_argument("--head-dim", type=int, default=128, help="Head dimension for attention spaces (default: 128)")
    syn_p.add_argument("--top-k", type=int, default=8, help="Max POR-verified survivors to compile (default: 8)")
    syn_p.add_argument("--compile", action="store_true", help="Compile top-k survivors on CPU (0 B spill + fence_lint + ptx_norm dedup)")
    syn_p.add_argument("--json", action="store_true", help="Emit JSON output")
    syn_p.add_argument("--catalog", default=None, help="Optional custom catalog .py path")

    add_serve_subparser(sub)
    add_verify_port_subparser(sub)
    add_numa_subparser(sub)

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
        "skills": cmd_skills,
        "synthesize": cmd_synthesize,
        "serve": cmd_serve,
        "verify-port": cmd_verify_port,
        "numa": cmd_numa,
    }
    fn = dispatch.get(args.cmd)
    if fn is None:
        ap.print_help()
        return 0
    return fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
