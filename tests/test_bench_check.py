# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-CPU, torch-free tests for ``sleek.bench``, ``sleek._cli.bench``, and ``sleek.check``."""
from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np
import pytest

from sleek import bench as _bench_mod, check as _check_mod
from sleek._cli import bench as _cli_bench

# --------------------------------------------------------------------------- sleek.bench

def test_bench_cpu_interleaved_roofline_and_svg(tmp_path: Path):
    x = np.ones(1024, dtype=np.float32)

    def fast_fn():
        return float(x[0])

    def slow_fn():
        s = 0.0
        for _ in range(200):
            s += float(x[0])
        return s

    # Deterministic injected timer proving interleaved rotation & speedup CI math
    call_log: list[str] = []

    def fake_timer(call, *, rounds, warmup, launches):
        val = call()
        tag = "slow" if val > 10.0 else "fast"
        call_log.append(tag)
        return [100.0 if tag == "slow" else 25.0]

    rep = _bench_mod.bench(
        fast_fn,
        baseline=slow_fn,
        graph=False,
        l2_flush=True,
        rotate=True,
        rounds=6,
        warmup=1,
        work={"bytes": 100 * 1024 * 1024, "flops": 50 * 1024 * 1024 * 1024, "precision": "bf16"},
        target="sm_100f",
        name="cand_fast",
        baseline_name="base_slow",
        timer=fake_timer,
    )
    # Iteration 0: fast, slow; Iteration 1: slow, fast; ...
    assert call_log[:4] == ["fast", "slow", "slow", "fast"]
    assert rep.candidate.median_us == pytest.approx(25.0)
    assert rep.baseline is not None and rep.baseline.median_us == pytest.approx(100.0)
    assert rep.speedup == pytest.approx(4.0)
    assert rep.speedup_ci95 == (pytest.approx(4.0), pytest.approx(4.0))
    assert rep.candidate.achieved_tb_s is not None and rep.candidate.achieved_tb_s > 0.0
    assert rep.candidate.achieved_tflops is not None and rep.candidate.achieved_tflops > 0.0
    assert rep.candidate.bottleneck in ("memory-bound", "compute-bound", "balanced")

    txt = rep.explain()
    assert "cand_fast" in txt and "4.000x" in txt and "TB/s" in txt
    svg_txt = rep.svg()
    assert svg_txt.startswith("<svg ") and svg_txt.endswith("</svg>")
    assert "cand_fast" in svg_txt and "base_slow" in svg_txt
    svg_path = rep.save_svg(tmp_path / "chart.svg")
    assert svg_path.is_file() and "<svg" in svg_path.read_text(encoding="utf-8")


def test_bench_graph_true_fails_loud_without_cuda(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        _bench_mod.bench(lambda: 1, graph=True)


def test_bench_cli_spec_and_json_output(tmp_path: Path, capsys):
    mod = tmp_path / "sample_ops.py"
    mod.write_text(
        "def cand():\n"
        "    return sum(range(10))\n"
        "def base():\n"
        "    return sum(range(20))\n",
        encoding="utf-8",
    )
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    _cli_bench.add_bench_subparser(sub)
    svg_out = tmp_path / "bench.svg"
    args = parser.parse_args(
        [
            "bench",
            f"{mod}::cand",
            "--vs",
            f"{mod}::base",
            "--no-graph",
            "--rounds",
            "5",
            "--warmup",
            "1",
            "--bytes",
            "4096",
            "--svg",
            str(svg_out),
            "--json",
        ]
    )
    rc = _cli_bench.cmd_bench(args)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["candidate"]["name"].endswith("::cand")
    assert payload["baseline"]["name"].endswith("::base")
    assert payload["speedup"] is not None
    assert svg_out.is_file()


def test_device_roofline_sm_targets():
    b200 = _bench_mod.device_roofline("sm_100f")
    b300 = _bench_mod.device_roofline("sm_103f")
    r5070 = _bench_mod.device_roofline("sm_120a", num_sms=70)
    r5090 = _bench_mod.device_roofline("sm_120a", num_sms=170)
    assert b200.hbm_tb_s == pytest.approx(8.0)
    assert b300.peak_tflops_nvfp4 > b200.peak_tflops_nvfp4
    assert r5090.hbm_tb_s > r5070.hbm_tb_s


# --------------------------------------------------------------------------- sleek.check

def test_check_bit_conversions_bf16_fp8_fp4():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(64).astype(np.float32) * 3.0

    # BF16 round-trip
    bf_bits = _check_mod.f32_to_bf16(x)
    assert bf_bits.dtype == np.uint16
    bf_rt = _check_mod.bf16_to_f32(bf_bits)
    rep_bf = _check_mod.check(bf_rt, x, tol="bf16")
    assert rep_bf.passed, rep_bf.explain()

    # FP8 E4M3FN saturates at 448 and decodes NaN at 0x7F
    vals = np.array([0.0, -0.0, 1.0, -2.5, 448.0, 1000.0, float("nan")], dtype=np.float32)
    e4 = _check_mod.f32_to_fp8(vals, "float8_e4m3fn")
    dec4 = _check_mod.fp8_to_f64(e4, "float8_e4m3fn")
    assert dec4[2] == 1.0 and dec4[3] == -2.5 and dec4[4] == 448.0 and dec4[5] == 448.0
    assert math.isnan(dec4[6])

    # FP8 E5M2 keeps infinities
    e5 = _check_mod.f32_to_fp8(np.array([float("inf"), float("-inf"), 1.5], dtype=np.float32), "float8_e5m2")
    dec5 = _check_mod.fp8_to_f64(e5, "float8_e5m2")
    assert math.isinf(dec5[0]) and dec5[0] > 0 and math.isinf(dec5[1]) and dec5[1] < 0 and dec5[2] == 1.5

    # NVFP4 pack/unpack
    fp4_in = np.array([-6.0, -3.0, -0.5, 0.0, 0.5, 1.5, 4.0, 6.0], dtype=np.float32)
    packed = _check_mod.f32_to_fp4_x2(fp4_in)
    assert packed.shape == (4,) and packed.dtype == np.uint8
    unpacked = _check_mod.fp4_x2_to_f64(packed)
    np.testing.assert_array_equal(unpacked, fp4_in.astype(np.float64))


def test_check_ulp_exact_nan_inf_subnormal_and_signed_zero():
    a = np.array([1.0, 2.0, float("nan"), float("inf"), 1e-40], dtype=np.float32)
    b = np.array([np.nextafter(np.float32(1.0), np.float32(2.0)), 2.0, float("nan"), float("inf"), 1e-40], dtype=np.float32)

    rep_ulp2 = _check_mod.check(a, b, tol=_check_mod.ulp(2))
    assert rep_ulp2.passed and rep_ulp2.max_ulp == 1
    assert rep_ulp2.nan_actual == 1 and rep_ulp2.nan_mismatch == 0
    assert rep_ulp2.inf_actual == 1 and rep_ulp2.inf_mismatch == 0
    assert rep_ulp2.subnormal_actual == 1

    rep_exact = _check_mod.check(a, b, tol="exact")
    assert not rep_exact.passed and rep_exact.bit_diff_count == 1
    assert rep_exact.first_diff_index == (0,)

    # -0.0 and +0.0 have ULP distance 0, bit diff 1
    pz = np.array([0.0], dtype=np.float32)
    nz = np.array([-0.0], dtype=np.float32)
    assert _check_mod.max_ulp_diff(pz, nz) == 0
    rep_z_exact = _check_mod.check(pz, nz, tol="exact")
    assert not rep_z_exact.passed and rep_z_exact.bit_diff_count == 1
    assert _check_mod.check(pz, nz, tol=_check_mod.ulp(0)).passed

    # NaN mismatch fails ulp check
    rep_nan = _check_mod.check(np.array([1.0], np.float32), np.array([float("nan")], np.float32), tol=_check_mod.ulp(4))
    assert not rep_nan.passed and rep_nan.nan_mismatch == 1

    # float64 -0.0/+0.0 and 1-ULP spacing
    pz64 = np.array([0.0], dtype=np.float64)
    nz64 = np.array([-0.0], dtype=np.float64)
    assert _check_mod.max_ulp_diff(pz64, nz64) == 0
    sub64 = np.array([np.nextafter(np.float64(0.0), np.float64(1.0))], dtype=np.float64)
    assert _check_mod.max_ulp_diff(sub64, nz64) == 1


def test_check_edge_shape_probes_catch_tail_bug():
    assert _check_mod.EDGE_SHAPE_PROBES == (1, 17, 127, 128, 129, 255, 256, 257)

    def ref(x):
        return x * 2.0

    def buggy_tail(x):
        out = x * 2.0
        if out.shape[0] % 128 != 0:
            out[-1] += 1.0
        return out

    rep = _check_mod.check(
        buggy_tail,
        ref,
        inputs=lambda n: np.ones(n, dtype=np.float32),
        tol="exact",
        probes=8,
    )
    assert not rep.passed
    assert len(rep.probe_results) == 8
    by_n = {p.shape_hint: p.passed for p in rep.probe_results}
    assert by_n[128] is True and by_n[256] is True
    assert by_n[1] is False and by_n[129] is False
    assert "edge_probes:" in rep.explain()


def test_core_modules_have_no_torch_or_testing_imports():
    root = Path(__file__).resolve().parents[1] / "python" / "sleek"
    for rel in ("bench.py", "check.py", "probe.py", "bisect.py"):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name != "torch" and not a.name.startswith("torch."), (rel, a.name)
                    assert a.name != "sleek.testing", (rel, a.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "torch" and not mod.startswith("torch."), (rel, mod)
                assert mod != "testing" and not mod.startswith("sleek.testing"), (rel, mod)


def test_bench_svg_escapes_xss_in_name_and_precision():
    xss_name = "<script>alert(1)</script>"
    xss_prec = "<IMG SRC=X>"
    rep = _bench_mod.bench(
        lambda: 1,
        graph=False,
        rounds=5,
        warmup=0,
        work={"bytes": 1024, "flops": 2048, "precision": xss_prec},
        name=xss_name,
        timer=lambda call, **kw: [10.0],
    )
    svg = rep.svg()
    assert "<script>" not in svg and "<IMG SRC=X>" not in svg
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in svg
    assert "&lt;IMG SRC=X&gt;" in svg


def test_check_mixed_dtype_fp4_exact_and_probe_edge_cases():
    # Mixed dtype ULP computes float64 distance rather than aliasing f32 bytes as uint64
    f32 = np.array([1.0, 2.0], dtype=np.float32)
    f64 = np.array([1.0, 2.0], dtype=np.float64)
    assert _check_mod.max_ulp_diff(f32, f64) == 0

    # Explicit dtype byte-width mismatch fails loud with ValueError (no IndexError)
    with pytest.raises(ValueError, match="element width"):
        _check_mod.check(
            np.array([0x3F80], dtype=np.uint16),
            np.array([1.0], dtype=np.float32),
            dtype="bfloat16",
            tol="exact",
        )

    # FP4 exact diff reports packed byte index & raw byte values
    p_a = np.array([0x12], dtype=np.uint8)
    p_b = np.array([0x13], dtype=np.uint8)
    rep_fp4 = _check_mod.check(p_a, p_b, dtype="float4_e2m1fn_x2", tol="exact")
    assert not rep_fp4.passed
    assert rep_fp4.first_diff_index == (0,)
    assert rep_fp4.first_diff_actual == 0x12 and rep_fp4.first_diff_expected == 0x13

    # probes=0 with callable factory fails loud instead of asserting
    with pytest.raises(ValueError, match="probes=0"):
        _check_mod.check(lambda x: x, lambda x: x, inputs=lambda n: np.ones(n, np.float32), probes=0)

    # All-raising probes return a failed ParityReport cleanly (no AssertionError)
    def _boom(_x):
        raise RuntimeError("boom")

    rep_fail = _check_mod.check(_boom, lambda x: x, inputs=lambda n: np.ones(n, np.float32), probes=2)
    assert not rep_fail.passed and "boom" in rep_fail.error and len(rep_fail.probe_results) == 2

