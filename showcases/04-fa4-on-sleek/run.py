#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 Tri Dao and the FlashAttention contributors. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Showcase 4: FlashAttention-4 on Sleek — wheel-runnable, zero-PyTorch, clean-room Tier-2 showcase.

Attribution & Licensing (Tier 2):
  This showcase and its optional reference comparison helper carry explicit FlashAttention
  BSD-3-Clause attribution (see ``docs/dsl/FLASH-ATTENTION-BSD-3-Clause.txt`` and
  ``docs/dsl/LICENSING.md``). All Sleek code in this directory is clean-room (zero copied lines)
  and runs with zero PyTorch imports in its default wheel-runnable path (``SLEEK_DSL_BLOCK=torch``).

What this script verifies end-to-end:
  Step 1 (CPU Planning, Uncapped Peled-POR Verification, & Schema-3 Audit):
    - Plans SM100/SM103 ``tcgen05`` FA4 forward (``attn_prefill_tc_gqa_b128_d128`` in exact default
      and opt-in ``OPT_CONTRACT`` fast modes) and 5-MMA KV-outer backward (``D=64`` & ``D=128`` in
      deterministic default and opt-in ``OPT_CONTRACT("attn_bwd_nondet_dq")`` modes).
    - Runs uncapped Peled-POR state-space verification (``stage_cap=None``, ``truncated=False``)
      via ``build_tcgen05_attn_spec`` and ``build_tcgen05_attn_bwd_spec``.
    - Audits committed ``sm_100f`` Schema-3 baseline records (``verified.pass == True``,
      ``lint == "pass"``, ``0`` tcgen05 lint violations).
    - Prints a deterministic ``SHOWCASE_04_CPU_DIGEST=<64-hex-sha256>``.

  Step 2 (Zero-PyTorch GPU Execution — Oracle Parity, Determinism, 0xA5 Canaries, CUDA-Graph TF/s):
    - On datacenter Blackwell (``sm_100f`` / ``sm_103a``, B200/B300): executes ``tcgen05`` forward
      (``attn_prefill_tc_gqa_b128_d128``) and backward (``D=64`` & ``D=128`` when catalog-registered)
      with float64-oracle parity, 2-run bit-exact determinism, ``0xA5`` guard canary checks, and
      CUDA-Graph ``TF/s``, printing ``SHOWCASE_04_FWD_DIGEST`` and ``SHOWCASE_04_BWD_DIGEST``.
    - On local Blackwell (``sm_120a``): executes live zero-PyTorch ``attn_prefill_tc_gqa_d64`` and
      ``attn_prefill_tc_gqa_d128`` with float64-oracle parity, 2-run bit-exact determinism,
      ``0xA5`` guard canaries, and CUDA-Graph ``TF/s`` (printing ``SHOWCASE_04_FWD_DIGEST``),
      while cleanly reporting that ``sm_100f``-only ``tcgen05`` kernels skip GPU execution on
      ``sm_120a``.

  Step 3 (Optional ``--compare-fa4`` Isolated Reference Comparison):
    - Delegates to ``bench_fa4_ref.py`` in a child subprocess for same-session interleaved
      ``A,B,A,B`` timing and ``rel_l2`` parity against unmodified upstream ``flash_attn.cute``.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import argparse
import dataclasses
import hashlib
import inspect
import json
import math
import statistics
import subprocess
import tempfile
import time
import os
import sys

import numpy as np

import sleek
import sleek.hosted as hosted
from sleek.dsl import Catalog, make_plan
from sleek.dsl._core import paths as dsl_paths
from sleek.dsl._core import rewrite as dsl_rewrite
from sleek.dsl._core.plan.attn_bwd import plan_attn_bwd
from sleek.dsl._core.ws import build_tcgen05_attn_spec
from sleek.dsl._core.ws.tcgen05_attn_bwd import build_tcgen05_attn_bwd_spec
from sleek.dsl._oracle.formats import round_bf16
from sleek.dsl._oracle.model_oracles import attention_prefill_oracle, attn_bwd_gqa_f64
from sleek.dsl._verify import records as verify_records


CANARY_BYTE: int = 0xA5
CANARY_PAD_BYTES: int = 4096

FWD_SCHEMA3_CANDIDATES: tuple[str, ...] = (
    "attn_prefill_tc_gqa_b128_d128",
    "attn_prefill_tc_gqa_b128_d64",
    "attn_prefill_tc_gqa_d128",
    "attn_prefill_tc_gqa_d64",
)

BWD_SCHEMA3_CANDIDATES: tuple[str, ...] = (
    "attn_bwd_tc_gqa_d64",
    "attn_bwd_tc_gqa_d128",
    "attn_bwd_tc_gqa_d64_nondet",
    "attn_bwd_tc_gqa_d128_nondet",
)

LOCAL_FWD_GPU_CONFIGS: tuple[dict[str, Any], ...] = (
    {"program": "attn_prefill_tc_gqa_d64", "T": 512, "Hq": 8, "Hkv": 2, "D": 64},
    {"program": "attn_prefill_tc_gqa_d128", "T": 512, "Hq": 8, "Hkv": 2, "D": 128},
)


def _baseline_path(target: str, name: str) -> Path:
    return Path(dsl_paths.BASELINES) / target / f"{name}.json"


def _load_baseline(target: str, name: str) -> dict[str, Any] | None:
    fp = _baseline_path(target, name)
    if not fp.is_file():
        return None
    return json.loads(fp.read_text(encoding="utf-8"))


def _resolve_active_arch() -> str:
    return verify_records.active_device_arch() or "unknown"


def _is_datacenter_sm100(arch: str) -> bool:
    return arch.startswith(("sm_100", "sm_103"))


def _causal_attn_flops(batch: int, seq_len: int, h_q: int, head_dim: int, *, is_bwd: bool = False) -> float:
    # Causal forward: 2 * B * Hq * T^2 * D (half of dense 4 * B * Hq * T^2 * D).
    # Causal backward: 5 * B * Hq * T^2 * D (half of dense 10 * B * Hq * T^2 * D).
    coeff = 5.0 if is_bwd else 2.0
    return coeff * float(batch) * float(h_q) * float(seq_len) * float(seq_len) * float(head_dim)


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    g = np.asarray(got, dtype=np.float64).ravel()
    r = np.asarray(ref, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(r))
    diff = float(np.linalg.norm(g - r))
    if denom == 0.0:
        return diff
    return diff / denom


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def _f32_to_bf16_tensor_cuda(arr_f32: np.ndarray) -> Any:
    return sleek.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32)).to(sleek.bfloat16).to("cuda")


def _alloc_canary_output(
    shape: tuple[int, ...],
    dtype: Any,
    elem_bytes: int,
    *,
    pad_bytes: int = CANARY_PAD_BYTES,
) -> tuple[Any, Any, int, int]:
    """Allocate a device buffer framed by ``0xA5`` prefix/suffix guard canaries."""
    numel = 1
    for dim in shape:
        numel *= int(dim)
    payload_bytes = numel * int(elem_bytes)
    total_bytes = pad_bytes + payload_bytes + pad_bytes
    host_buf = np.full((total_bytes,), CANARY_BYTE, dtype=np.uint8)
    backing = sleek.from_numpy(host_buf).to("cuda")
    payload_u8 = backing[pad_bytes : pad_bytes + payload_bytes]
    view = payload_u8.view(dtype).reshape(shape)
    return backing, view, payload_bytes, pad_bytes


def _check_canary_output(backing: Any, payload_bytes: int, pad_bytes: int = CANARY_PAD_BYTES) -> tuple[bool, int, int]:
    """Verify both prefix and suffix ``0xA5`` guard canaries remain untouched."""
    raw = backing.to("cpu").numpy()
    pre_bad = int(np.count_nonzero(raw[:pad_bytes] != CANARY_BYTE))
    post_bad = int(np.count_nonzero(raw[pad_bytes + payload_bytes :] != CANARY_BYTE))
    return (pre_bad == 0 and post_bad == 0), pre_bad, post_bad


def _detect_fast_fwd_contracts() -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Safely detect available opt-in forward OPT_CONTRACT names and rewrite rules."""
    contracts: list[str] = []
    rules: list[str] = []
    avail_contracts = getattr(dsl_rewrite, "CONTRACT_TO_RULES", {}) or {}
    avail_rules = getattr(dsl_rewrite, "REWRITE_RULES", {}) or {}

    if "attn_rescale_skip" in avail_contracts:
        contracts.append("attn_rescale_skip")
    if "attn_ex2_emu" in avail_contracts:
        contracts.append("attn_ex2_emu")
        if "attn_ex2_emu_f32x2" in avail_rules:
            rules.append("attn_ex2_emu_f32x2")
        elif "attn_ex2_emu" in avail_rules:
            rules.append("attn_ex2_emu")
    if "attn_fast_softmax" in avail_contracts:
        contracts.append("attn_fast_softmax")
        if "attn_fast_softmax" in avail_rules:
            rules.append("attn_fast_softmax")
    return tuple(contracts), tuple(rules)


def _extract_plan_feature_flags(plan: Any) -> dict[str, Any]:
    """Safely extract available attention plan metadata across pipeline versions."""
    keys = (
        "mma_op",
        "tcgen05.q_stage",
        "tcgen05.kv_stages",
        "tcgen05.attn_cta_group",
        "tcgen05.attn_sched",
        "tcgen05.attn_unified_softmax",
        "tcgen05.attn_clc_stages",
        "tcgen05.attn_ring_pipeline",
        "tcgen05.attn_pack_gqa_4d",
        "tcgen05.attn_clc_late_claim",
        "tcgen05.bwd_cta_group",
        "attn.fast_softmax",
        "attn.bwd_nondet_dq",
        "attn.bwd_dq_mode",
        "attn.bwd_pack_factor",
        "attn.bwd_spt",
    )
    out: dict[str, Any] = {}
    for k in keys:
        val = plan.get(k)
        if val is not None:
            out[k] = val
    return out


# --------------------------------------------------------------------------- Step 1: CPU Verification
def verify_cpu_plans_and_por(mode: str = "all") -> dict[str, Any]:
    """Plan FA4 forward & backward kernels on ``sm_100f``, run uncapped Peled-POR, and audit Schema-3."""
    cat = Catalog()
    fwd_rows: list[dict[str, Any]] = []

    want_exact = mode in ("exact", "all")
    want_fast = mode in ("fast", "all")

    # 1a. Forward sm_100f exact & fast plans + uncapped Peled-POR
    if want_exact:
        prog_exact = cat.program("attn_prefill_tc_gqa_b128_d128")
        prog_exact.target = "sm_100f"
        pl_exact = make_plan(prog_exact)
        spec_exact = build_tcgen05_attn_spec(prog_exact, pl_exact)
        por_exact = spec_exact.verify(stage_cap=None, max_states=50_000)
        assert por_exact["ok"] is True, f"Forward exact POR failed: {por_exact}"
        assert por_exact["bfs"]["truncated"] is False, f"Forward exact POR truncated: {por_exact}"
        fwd_rows.append({
            "variant": "fwd_b128_d128_exact",
            "program": "attn_prefill_tc_gqa_b128_d128",
            "mode": "exact",
            "contracts": [],
            "plan_hash": pl_exact.hash()[:16],
            "numeric_hash": pl_exact.numeric_hash()[:16],
            "por_ok": True,
            "por_states": int(por_exact["bfs"]["total_states"]),
            "por_truncated": bool(por_exact["bfs"]["truncated"]),
            "smem_bytes": int(spec_exact.smem_bytes),
            "tmem_cols": int(spec_exact.tmem_cols),
            "features": _extract_plan_feature_flags(pl_exact),
        })

    if want_fast:
        fast_contracts, fast_rules = _detect_fast_fwd_contracts()
        prog_fast = cat.program("attn_prefill_tc_gqa_b128_d128")
        prog_fast.target = "sm_100f"
        if fast_contracts:
            prog_fast.graph = dataclasses.replace(prog_fast.graph, contracts=fast_contracts)
        if fast_rules:
            prog_fast.pin({"rewrite.rules": fast_rules}, "showcase_04 opt-in fast forward contracts")
        pl_fast = make_plan(prog_fast)
        spec_fast = build_tcgen05_attn_spec(prog_fast, pl_fast)
        por_fast = spec_fast.verify(stage_cap=None, max_states=50_000)
        assert por_fast["ok"] is True, f"Forward fast POR failed: {por_fast}"
        assert por_fast["bfs"]["truncated"] is False, f"Forward fast POR truncated: {por_fast}"
        fwd_rows.append({
            "variant": "fwd_b128_d128_fast",
            "program": "attn_prefill_tc_gqa_b128_d128",
            "mode": "fast",
            "contracts": list(fast_contracts),
            "rewrite_rules": list(fast_rules),
            "plan_hash": pl_fast.hash()[:16],
            "numeric_hash": pl_fast.numeric_hash()[:16],
            "por_ok": True,
            "por_states": int(por_fast["bfs"]["total_states"]),
            "por_truncated": bool(por_fast["bfs"]["truncated"]),
            "smem_bytes": int(spec_fast.smem_bytes),
            "tmem_cols": int(spec_fast.tmem_cols),
            "features": _extract_plan_feature_flags(pl_fast),
        })

    # 1b. Backward sm_100f D=64 & D=128 plans + uncapped Peled-POR (det & nondet; 1-CTA + 2-CTA if available)
    bwd_sig = inspect.signature(build_tcgen05_attn_bwd_spec)
    bwd_plan_sig = inspect.signature(plan_attn_bwd)
    supports_bwd_2cta = "cta_group" in bwd_sig.parameters

    bwd_modes: list[tuple[str, bool, tuple[str, ...]]] = []
    if want_exact:
        bwd_modes.append(("exact", False, ()))
    if want_fast:
        bwd_modes.append(("fast", True, ("attn_bwd_nondet_dq",)))

    bwd_rows: list[dict[str, Any]] = []
    for head_dim in (64, 128):
        cta_groups = (1, 2) if (supports_bwd_2cta and head_dim == 128) else (1,)
        for cta_group in cta_groups:
            for mode_tag, nondet_dq, contracts in bwd_modes:
                plan_kw: dict[str, Any] = {
                    "target": "sm_100f",
                    "nondet_dq": nondet_dq,
                    "contracts": contracts,
                }
                if cta_group > 1 and "cta_group" in bwd_plan_sig.parameters:
                    plan_kw["cta_group"] = cta_group
                elif cta_group > 1 and "pins" in bwd_plan_sig.parameters:
                    plan_kw["pins"] = {"tcgen05.bwd_cta_group": (cta_group, "showcase_04 2-cta bwd")}
                try:
                    pl_bwd = plan_attn_bwd(head_dim, **plan_kw)
                except Exception:
                    if cta_group > 1:
                        continue
                    raise

                spec_kw: dict[str, Any] = {
                    "head_dim": head_dim,
                    "nondet_dq": nondet_dq,
                    "target": "sm_100f",
                }
                if supports_bwd_2cta:
                    spec_kw["cta_group"] = cta_group
                spec_bwd = build_tcgen05_attn_bwd_spec(**spec_kw)
                por_bwd = spec_bwd.verify(stage_cap=None, max_states=50_000)
                assert por_bwd["ok"] is True, f"Backward D={head_dim} {mode_tag} cta={cta_group} POR failed: {por_bwd}"
                assert por_bwd["bfs"]["truncated"] is False, (
                    f"Backward D={head_dim} {mode_tag} cta={cta_group} POR truncated: {por_bwd}"
                )
                bwd_rows.append({
                    "variant": f"bwd_d{head_dim}_{mode_tag}_{cta_group}cta",
                    "head_dim": head_dim,
                    "cta_group": cta_group,
                    "mode": mode_tag,
                    "deterministic": not nondet_dq,
                    "contracts": list(contracts),
                    "plan_hash": pl_bwd.hash()[:16],
                    "numeric_hash": pl_bwd.numeric_hash()[:16],
                    "por_ok": True,
                    "por_states": int(por_bwd["bfs"]["total_states"]),
                    "por_truncated": bool(por_bwd["bfs"]["truncated"]),
                    "smem_bytes": int(spec_bwd.smem_bytes),
                    "tmem_cols": int(spec_bwd.tmem_cols),
                    "warps": sum(int(r.warps) for r in spec_bwd.roles),
                    "features": _extract_plan_feature_flags(pl_bwd),
                })

    # 1c. Schema-3 sm_100f record audit (gracefully detects present fwd & bwd records)
    schema3_rows: list[dict[str, Any]] = []
    for nm in FWD_SCHEMA3_CANDIDATES + BWD_SCHEMA3_CANDIDATES:
        rec = _load_baseline("sm_100f", nm)
        if rec is None:
            continue
        assert rec.get("schema") == 3, f"{nm}: expected Schema 3, got {rec.get('schema')}"
        ver = rec.get("verified") or {}
        assert ver.get("pass") is True, f"{nm}: verified.pass != True"
        lint = rec.get("lint") or {}
        tc5 = lint.get("tcgen05") or {}
        assert lint.get("lint") == "pass", f"{nm}: lint != pass"
        assert int(tc5.get("violations", 0)) == 0, f"{nm}: tcgen05 lint violations != 0"
        probes = rec.get("probes") or []
        schema3_rows.append({
            "program": nm,
            "schema": int(rec["schema"]),
            "class": str(rec.get("class") or ""),
            "deterministic": bool(rec.get("deterministic", True)),
            "plan": str(rec.get("plan") or "")[:16],
            "numeric_hash": str(rec.get("numeric_hash") or "")[:16],
            "probes": len(probes),
            "lint": str(lint.get("lint") or ""),
            "tcgen05_violations": int(tc5.get("violations", 0)),
            "same_digest_as": list(rec.get("same_digest_as") or []),
            "verified_on": list(rec.get("verified_on") or []),
        })
    assert any(r["program"] == "attn_prefill_tc_gqa_b128_d128" for r in schema3_rows), (
        "Missing committed sm_100f Schema-3 record for attn_prefill_tc_gqa_b128_d128"
    )

    digest_payload = json.dumps(
        {
            "mode": mode,
            "forward": [
                (r["variant"], r["plan_hash"], r["numeric_hash"], r["por_states"], r["por_truncated"])
                for r in fwd_rows
            ],
            "backward": [
                (r["variant"], r["plan_hash"], r["numeric_hash"], r["por_states"], r["por_truncated"])
                for r in bwd_rows
            ],
            "schema3": [
                (r["program"], r["plan"], r["numeric_hash"], r["probes"])
                for r in schema3_rows
            ],
        },
        sort_keys=True,
    ).encode("utf-8")
    cpu_digest = hashlib.sha256(digest_payload).hexdigest()

    return {
        "mode": mode,
        "forward_specs": fwd_rows,
        "backward_specs": bwd_rows,
        "schema3_records": schema3_rows,
        "cpu_digest": cpu_digest,
    }


def format_cpu_summary(cpu: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("Step 1 (CPU sm_100f plans, uncapped Peled-POR, & Schema-3 audit):")
    hdr = f"  {'Variant':<26} {'Mode':<6} {'PlanHash':<16} {'POR States':>10} {'Trunc':<5} {'SMEM B':>8} {'TMEM':>5}"
    lines.append(hdr)
    lines.append("  " + "-" * (len(hdr) - 2))
    for r in cpu["forward_specs"] + cpu["backward_specs"]:
        lines.append(
            f"  {r['variant']:<26} {r['mode']:<6} {r['plan_hash']:<16} "
            f"{r['por_states']:>10} {str(r['por_truncated']):<5} {r['smem_bytes']:>8} {r['tmem_cols']:>5}"
        )
    rec_names = ", ".join(f"{r['program']}({r['probes']}p)" for r in cpu["schema3_records"])
    lines.append(f"  Schema-3 sm_100f records audited ({len(cpu['schema3_records'])}): {rec_names}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- Step 2: Zero-PyTorch GPU Verification
def _time_cuda_graph_median_ms(fn, stream, *, warmup: int = 4, iters: int = 15) -> float:
    fn()
    stream.synchronize()
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g, stream=stream):
        fn()
    for _ in range(warmup):
        g.replay()
    stream.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        e0 = sleek.cuda.Event(enable_timing=True)
        e1 = sleek.cuda.Event(enable_timing=True)
        e0.record(stream)
        g.replay()
        e1.record(stream)
        e1.synchronize()
        samples.append(float(e0.elapsed_time(e1)))
    return float(statistics.median(samples))


def _run_forward_kernel_verify(
    program_name: str,
    *,
    seq_len: int,
    h_q: int,
    h_kv: int,
    head_dim: int,
    seed: int = 404,
) -> dict[str, Any]:
    """Verify a Sleek forward attention kernel against float64 oracle, 2-run determinism, 0xA5 canaries, and CUDA-Graph TF/s."""
    rng = np.random.default_rng(seed)
    scale = 1.0 / math.sqrt(float(head_dim))

    q_f32 = round_bf16((rng.standard_normal((seq_len, h_q * head_dim)) * 0.25).astype(np.float32))
    k_f32 = round_bf16((rng.standard_normal((seq_len, h_kv * head_dim)) * 0.25).astype(np.float32))
    v_f32 = round_bf16((rng.standard_normal((seq_len, h_kv * head_dim)) * 0.25).astype(np.float32))

    q_d = _f32_to_bf16_tensor_cuda(q_f32)
    k_d = _f32_to_bf16_tensor_cuda(k_f32)
    v_d = _f32_to_bf16_tensor_cuda(v_f32)

    o_back, o_d, o_bytes, o_pad = _alloc_canary_output((seq_len, h_q * head_dim), sleek.bfloat16, 2)
    lse_back, lse_d, lse_bytes, lse_pad = _alloc_canary_output((seq_len, h_q), sleek.float32, 4)

    kern = hosted.kernel(program_name)
    prep = kern.prepare(
        q=q_d,
        k=k_d,
        v=v_d,
        o=o_d,
        lse=lse_d,
        t_len=seq_len,
        tkv=seq_len,
        h_q=h_q,
        h_kv=h_kv,
        q_offset=0,
        window=0,
        scale=scale,
    )

    st = sleek.cuda.Stream()
    with sleek.cuda.stream(st):
        # Run 1
        prep()
        st.synchronize()
        o_can_ok_1, o_pre_1, o_post_1 = _check_canary_output(o_back, o_bytes, o_pad)
        lse_can_ok_1, lse_pre_1, lse_post_1 = _check_canary_output(lse_back, lse_bytes, lse_pad)
        assert o_can_ok_1 and lse_can_ok_1, (
            f"{program_name}: 0xA5 canary corrupted on run 1: o=({o_pre_1},{o_post_1}), lse=({lse_pre_1},{lse_post_1})"
        )
        o_raw_1 = o_d.view(sleek.uint16).to("cpu").numpy().copy()
        lse_raw_1 = lse_d.to("cpu").numpy().copy()

        # Run 2 (determinism check)
        o_d.zero_()
        lse_d.zero_()
        prep()
        st.synchronize()
        o_can_ok_2, o_pre_2, o_post_2 = _check_canary_output(o_back, o_bytes, o_pad)
        lse_can_ok_2, lse_pre_2, lse_post_2 = _check_canary_output(lse_back, lse_bytes, lse_pad)
        assert o_can_ok_2 and lse_can_ok_2, (
            f"{program_name}: 0xA5 canary corrupted on run 2: o=({o_pre_2},{o_post_2}), lse=({lse_pre_2},{lse_post_2})"
        )
        o_raw_2 = o_d.view(sleek.uint16).to("cpu").numpy().copy()
        lse_raw_2 = lse_d.to("cpu").numpy().copy()

        o_bit_diffs = int(np.count_nonzero(o_raw_1 != o_raw_2))
        lse_bit_diffs = int(np.count_nonzero(lse_raw_1.view(np.uint32) != lse_raw_2.view(np.uint32)))
        assert o_bit_diffs == 0 and lse_bit_diffs == 0, (
            f"{program_name}: non-deterministic across 2 runs: o_diffs={o_bit_diffs}, lse_diffs={lse_bit_diffs}"
        )

        # CUDA-Graph timing
        median_ms = _time_cuda_graph_median_ms(prep, st)

    o_got_f32 = _bf16_u16_to_f32(o_raw_1)
    assert np.all(np.isfinite(o_got_f32)), f"{program_name}: non-finite values in o"
    assert np.all(np.isfinite(lse_raw_1)), f"{program_name}: non-finite values in lse"

    # Float64 oracle parity
    o_ref, lse_ref = attention_prefill_oracle(
        q_f32,
        k_f32,
        v_f32,
        h_q=h_q,
        h_kv=h_kv,
        head_dim=head_dim,
        scale=scale,
        q_offset=0,
        window=0,
    )
    o_rel_l2 = _rel_l2(o_got_f32, o_ref)
    lse_rel_l2 = _rel_l2(lse_raw_1, lse_ref)
    o_max_abs = float(np.max(np.abs(o_got_f32.astype(np.float64) - o_ref.astype(np.float64))))
    assert o_rel_l2 < 1.5e-2, f"{program_name}: o rel_l2={o_rel_l2:.6f} exceeds bound"
    assert lse_rel_l2 < 1.5e-2, f"{program_name}: lse rel_l2={lse_rel_l2:.6f} exceeds bound"

    flops = _causal_attn_flops(1, seq_len, h_q, head_dim, is_bwd=False)
    tflops = (flops / (median_ms * 1e-3)) / 1e12 if median_ms > 0.0 else 0.0

    h = hashlib.sha256()
    h.update(program_name.encode("utf-8"))
    h.update(o_raw_1.tobytes())
    h.update(lse_raw_1.tobytes())

    return {
        "program": program_name,
        "shape": {"B": 1, "T": seq_len, "Hq": h_q, "Hkv": h_kv, "D": head_dim},
        "canary_ok": True,
        "two_run_bit_diffs": 0,
        "o_rel_l2": round(o_rel_l2, 6),
        "o_max_abs": round(o_max_abs, 6),
        "lse_rel_l2": round(lse_rel_l2, 6),
        "median_graph_ms": round(median_ms, 4),
        "tflops": round(tflops, 2),
        "output_digest": h.hexdigest()[:24],
        "_raw_digest_bytes": o_raw_1.tobytes() + lse_raw_1.tobytes(),
    }


def _try_run_sm100_backward_catalog(mode: str, seq_len: int) -> dict[str, Any]:
    """Run catalog-registered ``attn_bwd_tc_gqa_*`` kernels on ``sm_100f`` if present in Catalog."""
    cat = Catalog()
    available = set(cat.names())
    want_names: list[tuple[str, int, bool]] = []
    if mode in ("exact", "all"):
        want_names.extend([
            ("attn_bwd_tc_gqa_d64", 64, True),
            ("attn_bwd_tc_gqa_d128", 128, True),
        ])
    if mode in ("fast", "all"):
        want_names.extend([
            ("attn_bwd_tc_gqa_d64_nondet", 64, False),
            ("attn_bwd_tc_gqa_d128_nondet", 128, False),
        ])

    present = [(nm, d, det) for nm, d, det in want_names if nm in available]
    if not present:
        return {
            "status": "catalog_bwd_not_yet_registered",
            "note": "Backward tcgen05 specs passed uncapped CPU Peled-POR; catalog GPU execution activates once attn_bwd_tc_gqa_{d64,d128} are registered.",
            "kernels": [],
            "bwd_digest": None,
        }

    # Verify a representative float64-oracle check shape on each registered catalog backward kernel
    oracle_t = min(seq_len, 256)
    h_q, h_kv = 8, 2
    rows: list[dict[str, Any]] = []
    digest_h = hashlib.sha256()

    for nm, head_dim, is_det in present:
        rng = np.random.default_rng(700 + head_dim + (0 if is_det else 1))
        scale = 1.0 / math.sqrt(float(head_dim))
        q4 = round_bf16((rng.standard_normal((1, h_q, oracle_t, head_dim)) * 0.25).astype(np.float32))
        k4 = round_bf16((rng.standard_normal((1, h_kv, oracle_t, head_dim)) * 0.25).astype(np.float32))
        v4 = round_bf16((rng.standard_normal((1, h_kv, oracle_t, head_dim)) * 0.25).astype(np.float32))
        do4 = round_bf16((rng.standard_normal((1, h_q, oracle_t, head_dim)) * 0.25).astype(np.float32))

        dq_ref, dk_ref, dv_ref, delta_ref = attn_bwd_gqa_f64(q4, k4, v4, do4, scale=scale, causal=True)
        # Forward lse for bwd inputs
        q2 = np.transpose(q4[0], (1, 0, 2)).reshape(oracle_t, h_q * head_dim)
        k2 = np.transpose(k4[0], (1, 0, 2)).reshape(oracle_t, h_kv * head_dim)
        v2 = np.transpose(v4[0], (1, 0, 2)).reshape(oracle_t, h_kv * head_dim)
        _, lse2 = attention_prefill_oracle(
            q2, k2, v2, h_q=h_q, h_kv=h_kv, head_dim=head_dim, scale=scale, q_offset=0, window=0
        )
        lse4 = np.transpose(lse2, (1, 0))[None, :, :].astype(np.float32)

        q_d = _f32_to_bf16_tensor_cuda(q4)
        k_d = _f32_to_bf16_tensor_cuda(k4)
        v_d = _f32_to_bf16_tensor_cuda(v4)
        do_d = _f32_to_bf16_tensor_cuda(do4)
        lse_d = sleek.from_numpy(np.ascontiguousarray(lse4, dtype=np.float32)).to("cuda")
        delta_d = sleek.from_numpy(np.ascontiguousarray(delta_ref.astype(np.float32))).to("cuda")

        dq_back, dq_d, dq_bytes, dq_pad = _alloc_canary_output(q4.shape, sleek.bfloat16, 2)
        dk_back, dk_d, dk_bytes, dk_pad = _alloc_canary_output(k4.shape, sleek.bfloat16, 2)
        dv_back, dv_d, dv_bytes, dv_pad = _alloc_canary_output(v4.shape, sleek.bfloat16, 2)

        kern = hosted.kernel(nm)
        try:
            prep = kern.prepare(
                q=q_d, k=k_d, v=v_d, do=do_d, lse=lse_d, delta=delta_d,
                dq=dq_d, dk=dk_d, dv=dv_d,
                scale=scale,
            )
        except Exception as exc:
            rows.append({
                "program": nm,
                "head_dim": head_dim,
                "deterministic": is_det,
                "status": "abi_mismatch_skipped",
                "detail": str(exc),
            })
            continue

        st = sleek.cuda.Stream()
        with sleek.cuda.stream(st):
            prep()
            st.synchronize()
            ok_q, _, _ = _check_canary_output(dq_back, dq_bytes, dq_pad)
            ok_k, _, _ = _check_canary_output(dk_back, dk_bytes, dk_pad)
            ok_v, _, _ = _check_canary_output(dv_back, dv_bytes, dv_pad)
            assert ok_q and ok_k and ok_v, f"{nm}: 0xA5 canary corrupted"
            dq1 = dq_d.view(sleek.uint16).to("cpu").numpy().copy()
            dk1 = dk_d.view(sleek.uint16).to("cpu").numpy().copy()
            dv1 = dv_d.view(sleek.uint16).to("cpu").numpy().copy()

            dq_d.zero_()
            dk_d.zero_()
            dv_d.zero_()
            prep()
            st.synchronize()
            dq2 = dq_d.view(sleek.uint16).to("cpu").numpy().copy()
            dk2 = dk_d.view(sleek.uint16).to("cpu").numpy().copy()
            dv2 = dv_d.view(sleek.uint16).to("cpu").numpy().copy()

            bit_diffs = (
                int(np.count_nonzero(dq1 != dq2))
                + int(np.count_nonzero(dk1 != dk2))
                + int(np.count_nonzero(dv1 != dv2))
            )
            if is_det:
                assert bit_diffs == 0, f"{nm}: deterministic backward had {bit_diffs} bit diffs across 2 runs"

            median_ms = _time_cuda_graph_median_ms(prep, st)

        dq_rel = _rel_l2(_bf16_u16_to_f32(dq1), dq_ref)
        dk_rel = _rel_l2(_bf16_u16_to_f32(dk1), dk_ref)
        dv_rel = _rel_l2(_bf16_u16_to_f32(dv1), dv_ref)
        assert dq_rel < 2.5e-2 and dk_rel < 2.5e-2 and dv_rel < 2.5e-2, (
            f"{nm}: backward rel_l2 out of bound: dq={dq_rel:.5f} dk={dk_rel:.5f} dv={dv_rel:.5f}"
        )
        flops = _causal_attn_flops(1, oracle_t, h_q, head_dim, is_bwd=True)
        tflops = (flops / (median_ms * 1e-3)) / 1e12 if median_ms > 0.0 else 0.0

        digest_h.update(nm.encode("utf-8"))
        digest_h.update(dq1.tobytes() + dk1.tobytes() + dv1.tobytes())
        rows.append({
            "program": nm,
            "head_dim": head_dim,
            "deterministic": is_det,
            "canary_ok": True,
            "two_run_bit_diffs": bit_diffs,
            "dq_rel_l2": round(dq_rel, 6),
            "dk_rel_l2": round(dk_rel, 6),
            "dv_rel_l2": round(dv_rel, 6),
            "median_graph_ms": round(median_ms, 4),
            "tflops": round(tflops, 2),
        })

    return {
        "status": "ok",
        "kernels": rows,
        "bwd_digest": digest_h.hexdigest() if rows else None,
    }


def run_gpu_verification(*, mode: str = "all", seq_len: int = 512) -> dict[str, Any]:
    """Execute zero-PyTorch Sleek attention verification on the active Blackwell GPU."""
    arch = _resolve_active_arch()
    t0 = time.perf_counter()
    hosted.reset_launch_stats()

    fwd_results: list[dict[str, Any]] = []
    fwd_digest_h = hashlib.sha256()

    if _is_datacenter_sm100(arch):
        bench_t = max(seq_len, 512)
        r_fwd = _run_forward_kernel_verify(
            "attn_prefill_tc_gqa_b128_d128",
            seq_len=bench_t,
            h_q=32,
            h_kv=8,
            head_dim=128,
            seed=404,
        )
        fwd_digest_h.update(r_fwd.pop("_raw_digest_bytes"))
        fwd_results.append(r_fwd)
        bwd_section = _try_run_sm100_backward_catalog(mode, bench_t)
    else:
        for cfg in LOCAL_FWD_GPU_CONFIGS:
            r_fwd = _run_forward_kernel_verify(
                cfg["program"],
                seq_len=min(seq_len, int(cfg["T"])),
                h_q=int(cfg["Hq"]),
                h_kv=int(cfg["Hkv"]),
                head_dim=int(cfg["D"]),
                seed=404 + int(cfg["D"]),
            )
            fwd_digest_h.update(r_fwd.pop("_raw_digest_bytes"))
            fwd_results.append(r_fwd)
        bwd_section = {
            "status": "skipped_requires_sm100f",
            "note": (
                f"Active GPU is {arch}; sm_100f-only tcgen05 b128_d128 forward and "
                "5-MMA backward kernels require B200/B300 (sm_100f/sm_103a) and were "
                "verified via uncapped Peled-POR in Step 1."
            ),
            "kernels": [],
            "bwd_digest": None,
        }

    stats = hosted.launch_stats()
    return {
        "active_arch": arch,
        "is_datacenter_sm100": _is_datacenter_sm100(arch),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "launch_stats_by_class": dict(stats.get("by_class") or {}),
        "forward": fwd_results,
        "fwd_digest": fwd_digest_h.hexdigest(),
        "backward": bwd_section,
    }


# --------------------------------------------------------------------------- Step 3: Isolated --compare-fa4
def run_compare_fa4_subprocess(
    *,
    mode: str,
    seq_len: int,
    fa4_root: str | None = None,
) -> dict[str, Any]:
    """Delegate head-to-head FlashAttention-4 comparison to isolated ``bench_fa4_ref.py`` subprocess."""
    helper = Path(__file__).resolve().with_name("bench_fa4_ref.py")
    if not helper.is_file():
        raise FileNotFoundError(f"Missing isolated FA4 comparison helper: {helper}")

    env = dict(os.environ)
    # Upstream flash_attn.cute depends on PyTorch; unblock only inside the isolated child process.
    env.pop("SLEEK_DSL_BLOCK", None)

    with tempfile.NamedTemporaryFile(prefix="showcase_04_fa4_cmp_", suffix=".json", delete=False) as tf:
        tmp_json = Path(tf.name)

    cmd = [
        sys.executable,
        str(helper),
        "--mode",
        mode,
        "--seq-len",
        str(seq_len),
        "--json",
        str(tmp_json),
    ]
    if fa4_root:
        cmd.extend(["--fa4-root", fa4_root])

    try:
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode != 0:
            return {
                "status": "error",
                "returncode": int(proc.returncode),
                "stdout": proc.stdout[-1500:],
                "stderr": proc.stderr[-1500:],
            }
        data = json.loads(tmp_json.read_text(encoding="utf-8"))
        data["helper_stdout"] = proc.stdout.strip()
        return data
    finally:
        if tmp_json.exists():
            tmp_json.unlink()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Showcase 4: FlashAttention-4 on Sleek (wheel-runnable, zero-PyTorch default path)"
    )
    ap.add_argument(
        "--cpu-only",
        action="store_true",
        help="Run Step 1 only (sm_100f plans, uncapped Peled-POR, and Schema-3 audit) without a GPU",
    )
    ap.add_argument(
        "--mode",
        choices=("exact", "fast", "all"),
        default="all",
        help="Select exact bit-exact defaults, opt-in OPT_CONTRACT fast variants, or both (default: all)",
    )
    ap.add_argument(
        "--seq-len",
        type=int,
        default=512,
        help="Sequence length for live GPU verification & timing (default: 512)",
    )
    ap.add_argument(
        "--compare-fa4",
        action="store_true",
        help="Invoke isolated bench_fa4_ref.py subprocess for interleaved A,B,A,B timing vs upstream flash_attn.cute",
    )
    ap.add_argument(
        "--fa4-root",
        type=str,
        default=None,
        help="Optional directory containing flash_attn/cute for --compare-fa4",
    )
    ap.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Optional path to write full JSON summary",
    )
    ap.add_argument("--show-stats", action="store_true", help="Print wall-time and phase breakdown stats")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    cpu_res = verify_cpu_plans_and_por(mode=args.mode)
    t_cpu = time.perf_counter() - t0
    summary: dict[str, Any] = {
        "showcase": "04-fa4-on-sleek",
        "sleek_file": os.path.realpath(sleek.__file__),
        "mode": args.mode,
        "step_1_cpu": cpu_res,
    }

    print(format_cpu_summary(cpu_res))
    print(f"SHOWCASE_04_CPU_DIGEST={cpu_res['cpu_digest']}")

    t_gpu = 0.0
    if not args.cpu_only:
        tg0 = time.perf_counter()
        gpu_res = run_gpu_verification(mode=args.mode, seq_len=args.seq_len)
        t_gpu = time.perf_counter() - tg0
        summary["step_2_gpu"] = gpu_res
        print(
            f"Step 2 (Zero-PyTorch GPU verification on {gpu_res['active_arch']}, "
            f"{gpu_res['elapsed_s']:.2f} s, launch_stats={gpu_res['launch_stats_by_class']}):"
        )
        for fr in gpu_res["forward"]:
            sh = fr["shape"]
            print(
                f"  - {fr['program']:<30} T={sh['T']} H={sh['Hq']}/{sh['Hkv']} D={sh['D']} "
                f"rel_l2={fr['o_rel_l2']:.5f} bit_diffs={fr['two_run_bit_diffs']} "
                f"canary={fr['canary_ok']} {fr['median_graph_ms']:.4f} ms ({fr['tflops']:.2f} TF/s)"
            )
        bwd = gpu_res["backward"]
        if bwd["status"] == "ok":
            for br in bwd["kernels"]:
                print(
                    f"  - {br['program']:<30} D={br['head_dim']} det={br['deterministic']} "
                    f"dq/dk/dv_rel_l2={br['dq_rel_l2']:.5f}/{br['dk_rel_l2']:.5f}/{br['dv_rel_l2']:.5f} "
                    f"{br['median_graph_ms']:.4f} ms ({br['tflops']:.2f} TF/s)"
                )
        else:
            print(f"  - backward: {bwd['status']} ({bwd.get('note', '')})")

        print(f"SHOWCASE_04_FWD_DIGEST={gpu_res['fwd_digest']}")
        if bwd.get("bwd_digest"):
            print(f"SHOWCASE_04_BWD_DIGEST={bwd['bwd_digest']}")

    if args.compare_fa4:
        cmp_res = run_compare_fa4_subprocess(
            mode=args.mode,
            seq_len=args.seq_len,
            fa4_root=args.fa4_root,
        )
        summary["step_3_compare_fa4"] = cmp_res
        print(f"Step 3 (--compare-fa4 isolated subprocess): status={cmp_res.get('status')}")
        if cmp_res.get("helper_stdout"):
            print(cmp_res["helper_stdout"])

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if args.show_stats:
        wall = time.perf_counter() - t0
        gpu_s = f", step2_gpu={t_gpu:.2f}s" if not args.cpu_only else ""
        print(f"[stats] showcase=04 wall={wall:.2f}s (step1_cpu={t_cpu:.2f}s{gpu_s}) | mode={args.mode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
