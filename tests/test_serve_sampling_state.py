# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for ``sleek.models.serve.GpuSamplingState`` and ``make_gpu_sample_step_top_kp_kernel``.

Covers:
  1. CPU validation (exact 4-tuple return from ``validate_sampling_params``), deterministic
     ``lowbias32_u32`` / SHA-256 seed derivation, and CPU oracle edge cases.
  2. CPU ``GpuSamplingState`` lifecycle, exact-dtype snapshot/restore, 1-D & strided 2-D
     ``out_tokens`` bounds/stride validation, ``slot_offset`` cohort resampling, and
     strict ``logits`` / scalar validation.
  3. ``sleek.aot._registry`` ``"models_serve"`` stdlib-only lazy registration and
     per-device ``_RUNNER_CACHE`` keying via ``_native.primary_device_ordinal()``.
  4. Domain-agnostic (``I9``), BSD-3 SPDX header, zero-``torch``, and no-local-path hygiene.
  5. Two-target ``sm_120a`` / ``sm_100f`` AOT compilation (``pdl=True`` & ``pdl=False``):
     ``stack_bytes == 0``, ``regs <= 36``, ``sleek-ptx check --max-stack 0 --strict``,
     ``SLK-PDL-003`` / ``entry_wait_ok`` / ``#3389`` symbol checks.
  6. Air-gapped ``SLEEK_AOT_OFFLINE=1`` single-polarity ``ensure_compiled()`` behavior.
  7. Live GPU parity & stress tests: 0-bit CPU/GPU parity across ``V in {1, 2, 3, 255, 256,
     257, 513, 131072}``, ``-0.0/+0.0``, ``NaN``, ``-inf``, ``+inf``, ``max_out=0``,
     ``pos_write_offset=-1``, strided 2-D ``out_tokens``, ``B=1`` eager vs ``B=16``
     ``CUDAGraph.replay_n(16)`` (``pdl=True`` & ``pdl=False``), ``move_slot`` compaction,
     ``slot_offset`` mid-serving cohort resample, sparse-tail 511-empty-chunk warp-skew
     stress, nucleus support zero-tail draws, and capture-time cold-miss ``CaptureError``.
"""
from __future__ import annotations

import ast
import hashlib
import math
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
from _helpers import has_cuda

import sleek
from sleek import CaptureError
from sleek._aot import compile_cute_factory_aot, dsl_ptx_for
from sleek.models import serve as sv
from sleek.models.serve import _sampler as sampler_mod, _sampling_state as ss_mod
from sleek.ptx import resolve_target
from sleek_ptx import lint_text, pdl_lint_text

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return np.ascontiguousarray(((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16))


def _to_bf16_gpu(arr_f32: np.ndarray) -> sleek.Tensor:
    u16 = _f32_to_bf16_u16(arr_f32)
    return sleek.from_numpy(u16).to("cuda").view(sleek.bfloat16)


def _gpu_target() -> str:
    return str(resolve_target(None))


# ---------------------------------------------------------------------------
# 1. CPU validation, seed derivation, oracle & registry tests
# ---------------------------------------------------------------------------


def test_validate_sampling_params_exact_4tuple_and_underflow() -> None:
    res = sv.validate_sampling_params(temperature=1.0, top_p=0.95, top_k=0, seed=42)
    assert isinstance(res, tuple) and len(res) == 4
    assert res == (1.0, 0.95, 0, 42)
    assert sv.validate_sampling_params() == (0.0, 1.0, 0, None)

    cfg = sv.GpuSamplingConfig(temperature=0.8, top_p=0.9, top_k=16, seed=7)
    assert (cfg.temperature, cfg.top_p, cfg.top_k, cfg.seed) == (0.8, 0.9, 16, 7)
    assert sv.compute_inv_temperature_f32(0.0) == 0.0
    assert sv.compute_inv_temperature_f32(2.0) == pytest.approx(0.5)

    for bad_kw in (
        {"temperature": True},
        {"temperature": -0.1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": 1.0e45},
        {"top_p": True},
        {"top_p": 0.0},
        {"top_p": -0.5},
        {"top_p": 1.01},
        {"top_p": float("nan")},
        {"top_k": True},
        {"top_k": -1},
        {"top_k": 0x80000000},
        {"seed": True},
        {"seed": -1},
        {"seed": 0x100000000},
    ):
        with pytest.raises(ValueError):
            sv.validate_sampling_params(**bad_kw)  # type: ignore[arg-type]


def test_deterministic_seed_and_lowbias32() -> None:
    s0 = sv.derive_request_seed(0)
    assert isinstance(s0, int) and 0 < s0 <= 0xFFFFFFFF
    assert sv.derive_request_seed(0) == s0
    assert sv.derive_request_seed(1) != s0
    assert sv.derive_request_seed(123, base_seed=42) == 42
    exp_str = int.from_bytes(hashlib.sha256(b"req_abc").digest()[:4], "big")
    assert sv.derive_request_seed("req_abc") == exp_str
    assert sv.lowbias32_u32(0) == 0
    assert sv.lowbias32_u32(0x12345678) == sv.lowbias32_u32(0x12345678)


def test_cpu_oracle_edges_signed_zero_nan_inf_max_out_zero_and_skip_greedy() -> None:
    B, V, S = 7, 16, 8
    lg = np.full((B, V), -20.0, dtype=np.float32)
    # Row 0: greedy tie -> lowest index (3)
    lg[0, 3] = 5.0
    lg[0, 7] = 5.0
    # Row 1: sharp top-2 mass
    lg[1, 2] = 10.0
    lg[1, 4] = 9.5
    # Row 2: all -inf -> 0
    lg[2, :] = -np.inf
    # Row 3: all NaN -> 0
    lg[3, :] = np.nan
    # Row 4: top_k=1 -> deterministic argmax (11)
    lg[4, 11] = 8.0
    lg[4, 12] = 7.9
    # Row 5: -0.0 vs +0.0 greedy tie -> lowest index (1)
    lg[5, :] = -10.0
    lg[5, 1] = -0.0
    lg[5, 5] = +0.0
    # Row 6: +inf tie -> lowest +inf index (6)
    lg[6, :] = 1.0
    lg[6, 6] = np.inf
    lg[6, 13] = np.inf

    cur = np.full((B,), -1, dtype=np.int32)
    pos = np.full((B,), 3, dtype=np.int32)
    out = np.full((B, S), -9, dtype=np.int32)
    seed = np.array([11, 22, 33, 44, 55, 66, 77], dtype=np.uint32)
    step = np.zeros((B,), dtype=np.int32)
    inv_t = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    top_p = np.array([1.0, 0.95, 0.95, 0.95, 1.0, 1.0, 1.0], dtype=np.float32)
    top_k = np.array([1, 0, 0, 0, 1, 1, 1], dtype=np.int32)

    sv.sample_top_k_p_step_cpu(
        lg, cur, pos, out, seed, step, inv_t, top_p, top_k,
        max_out=S, advance_pos=0, pos_write_offset=-1, skip_greedy=1,
    )
    assert cur[0] == -1 and out[0, 2] == -9 and step[0] == 0 and pos[0] == 3
    assert cur[5] == -1 and cur[6] == -1 and step[5] == 0 and step[6] == 0
    assert cur[1] in (2, 4) and out[1, 2] == cur[1] and step[1] == 1 and pos[1] == 3
    assert cur[2] == 0 and out[2, 2] == 0
    assert cur[3] == 0 and out[3, 2] == 0
    assert cur[4] == 11 and out[4, 2] == 11

    sv.sample_top_k_p_step_cpu(
        lg, cur, pos, out, seed, step, inv_t, top_p, top_k,
        max_out=S, advance_pos=1, pos_write_offset=0, skip_greedy=0,
    )
    assert cur[0] == 3 and out[0, 3] == 3 and pos[0] == 4 and step[0] == 1
    assert cur[5] == 1 and out[5, 3] == 1
    assert cur[6] == 6 and out[6, 3] == 6

    # max_out=0 must never write out_tokens while still updating cur_tok, pos_dev, step_dev.
    out_guard = np.full((B, S), -5, dtype=np.int32)
    sv.sample_top_k_p_step_cpu(
        lg, cur, pos, out_guard, seed, step, inv_t, top_p, top_k,
        max_out=0, advance_pos=1, pos_write_offset=0, skip_greedy=0,
    )
    assert np.all(out_guard == -5)
    assert np.all(pos == 5)
    assert int(step[0]) == 2


def test_cpu_state_lifecycle_strided_out_tokens_and_slot_offset() -> None:
    st_a = sv.GpuSamplingState(max_batch=4, device="cpu")
    st_b = sv.GpuSamplingState(max_batch=4, device="cpu")
    assert st_a.cache_key() != st_b.cache_key()
    assert st_a.ensure_compiled() is None

    st_a.init_slot(1, temperature=1.0, top_p=0.95, top_k=0, seed=0xDEADBEEF, initial_step=3)
    saved = st_a.snapshot_state(4)
    assert saved["seed_dev"].dtype == np.uint32
    assert saved["step_dev"].dtype == np.int32
    assert saved["inv_temp_dev"].dtype == np.float32
    assert saved["top_p_dev"].dtype == np.float32
    assert saved["top_k_dev"].dtype == np.int32

    st_a.zero_state(4)
    assert int(st_a.seed_dev[1].cpu().numpy()) == 0
    assert int(st_a.top_k_dev[1].cpu().numpy()) == 1
    st_a.restore_state(saved)
    assert int(st_a.seed_dev[1].cpu().numpy()) == 0xDEADBEEF
    assert int(st_a.step_dev[1].cpu().numpy()) == 3
    assert float(st_a.top_p_dev[1].cpu().numpy()) == pytest.approx(0.95)

    st_a.move_slot(1, 0)
    assert int(st_a.seed_dev[0].cpu().numpy()) == 0xDEADBEEF
    assert int(st_a.step_dev[0].cpu().numpy()) == 3
    st_a.zero_range(1, 4)
    assert float(st_a.inv_temp_dev[1].cpu().numpy()) == 0.0
    assert int(st_a.top_k_dev[1].cpu().numpy()) == 1

    # End-to-end 1-D out_tokens on CPU
    lg = sleek.zeros((1, 64), dtype=sleek.bfloat16, device="cpu")
    lg_u16 = np.full((1, 64), 0xC100, dtype=np.uint16)  # -8.0
    lg_u16[0, 17] = 0x4120  # +10.0
    lg.view(sleek.uint16).copy_(sleek.from_numpy(lg_u16))
    ct = sleek.zeros((1,), dtype=sleek.int32, device="cpu")
    pd = sleek.zeros((1,), dtype=sleek.int32, device="cpu")
    ot1d = sleek.zeros((8,), dtype=sleek.int32, device="cpu")
    st_a(lg, ct, pd, ot1d, 1, max_out=8, advance_pos=1)
    assert int(ct[0].cpu().numpy()) == 17
    assert int(ot1d[0].cpu().numpy()) == 17
    assert int(pd[0].cpu().numpy()) == 1
    assert int(st_a.step_dev[0].cpu().numpy()) == 4

    # Strided 2-D out_tokens (stride(0)=12 > shape[1]=6, stride(1)=1) works on CPU & enforces max_out <= shape[1]
    st_s = sv.GpuSamplingState(max_batch=4, device="cpu")
    st_s.init_slot(0, temperature=0.0)
    st_s.init_slot(1, temperature=0.0)
    st_s.init_slot(2, temperature=1.0, top_p=0.95, seed=123, initial_step=0)
    st_s.init_slot(3, temperature=0.0)

    lg4 = np.full((4, 16), -12.0, dtype=np.float32)
    lg4[2, 5] = 9.0
    lg4[2, 9] = 8.5
    lg4[3, 14] = 9.0
    lg4_t = sleek.zeros((4, 16), dtype=sleek.bfloat16, device="cpu")
    lg4_t.view(sleek.uint16).copy_(sleek.from_numpy(_f32_to_bf16_u16(lg4)))

    out_full = sleek.full((4, 12), -7, dtype=sleek.int32, device="cpu")
    out_strided = out_full[:, :6]
    assert out_strided.stride() == (12, 1)
    cur4 = sleek.full((4,), -3, dtype=sleek.int32, device="cpu")
    pos4 = sleek.full((4,), 2, dtype=sleek.int32, device="cpu")

    # slot_offset=2 resamples rows [2:4] while leaving live rows [0:2] and row 3 (greedy) untouched!
    st_s.resample_cohort_token0(
        lg4_t[2:4], cur4[2:4], pos4[2:4], out_strided[2:4], 2, max_out=6, slot_offset=2
    )
    assert cur4.cpu().numpy()[0] == -3 and cur4.cpu().numpy()[1] == -3
    assert int(st_s.step_dev[0].cpu().numpy()) == 0 and int(st_s.step_dev[1].cpu().numpy()) == 0
    assert int(cur4.cpu().numpy()[2]) in (5, 9)
    assert int(out_full.cpu().numpy()[2, 1]) == int(cur4.cpu().numpy()[2])
    assert int(out_full.cpu().numpy()[2, 6]) == -7  # canary outside slice untouched
    assert int(st_s.step_dev[2].cpu().numpy()) == 1
    assert int(cur4.cpu().numpy()[3]) == -3  # greedy skipped via skip_greedy=1
    assert int(st_s.step_dev[3].cpu().numpy()) == 0


def test_cpu_bounds_stride_and_dtype_validation() -> None:
    st = sv.GpuSamplingState(max_batch=4, device="cpu")
    cur = sleek.zeros((2,), dtype=sleek.int32, device="cpu")
    pos = sleek.zeros((2,), dtype=sleek.int32, device="cpu")
    out = sleek.zeros((2, 4), dtype=sleek.int32, device="cpu")
    lg = sleek.zeros((2, 8), dtype=sleek.bfloat16, device="cpu")

    for bad_max_out in (5, -1, True):
        with pytest.raises(ValueError, match="max_out"):
            st(lg, cur, pos, out, 2, max_out=bad_max_out)  # type: ignore[arg-type]

    # Strided 2-D out_tokens max_out check uses shape[1], NOT stride(0).
    out_wide = sleek.zeros((2, 10), dtype=sleek.int32, device="cpu")
    out_narrow = out_wide[:, :4]
    with pytest.raises(ValueError, match="max_out"):
        st(lg, cur, pos, out_narrow, 2, max_out=5)

    # Transposed out_tokens (stride(1) != 1) must fail loudly.
    out_t = sleek.zeros((4, 2), dtype=sleek.int32, device="cpu").transpose(0, 1)
    with pytest.raises(ValueError, match="stride"):
        st(lg, cur, pos, out_t, 2, max_out=4)

    # Non-contiguous logits must fail loudly.
    lg_wide = sleek.zeros((2, 12), dtype=sleek.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="logits"):
        st(lg_wide[:, :8], cur, pos, out, 2, max_out=4)

    # Non-2-D / empty logits
    for bad_lg in (
        sleek.zeros((8,), dtype=sleek.bfloat16, device="cpu"),
        sleek.zeros((2, 4, 2), dtype=sleek.bfloat16, device="cpu"),
        sleek.zeros((2, 0), dtype=sleek.bfloat16, device="cpu"),
        sleek.zeros((0, 8), dtype=sleek.bfloat16, device="cpu"),
    ):
        with pytest.raises(ValueError, match="logits"):
            st(bad_lg, cur, pos, out, 1, max_out=4)

    # Non-bool i32 scalars
    with pytest.raises(ValueError, match="advance_pos"):
        st(lg, cur, pos, out, 2, max_out=4, advance_pos=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pos_write_offset"):
        st._run_kernel_or_cpu(
            lg, out, cur, pos, st.seed_dev, st.step_dev, st.inv_temp_dev, st.top_p_dev, st.top_k_dev,
            2, max_out=4, advance_pos=1, pos_write_offset=True, skip_greedy=0,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="skip_greedy"):
        st._run_kernel_or_cpu(
            lg, out, cur, pos, st.seed_dev, st.step_dev, st.inv_temp_dev, st.top_p_dev, st.top_k_dev,
            2, max_out=4, advance_pos=1, pos_write_offset=0, skip_greedy=2,
        )

    # Out-of-bounds slot_offset / b_nonempty
    with pytest.raises(ValueError, match="slot_offset"):
        st.resample_cohort_token0(lg, cur, pos, out, 1, max_out=4, slot_offset=4)
    with pytest.raises(ValueError, match="b_nonempty"):
        st.resample_cohort_token0(lg, cur, pos, out, 2, max_out=4, slot_offset=3)

    # Non-contiguous 1-D state vector
    cur_bad = sleek.zeros((4,), dtype=sleek.int32, device="cpu")[::2]
    with pytest.raises(ValueError, match="cur_tok"):
        st(lg, cur_bad, pos, out, 2, max_out=4)

    # Aliasing / overlap guards (write-write and write-read); max_out=0 skips out_tokens overlap.
    with pytest.raises(ValueError, match="overlap"):
        st(lg, cur, cur, out, 2, max_out=4)
    with pytest.raises(ValueError, match="overlap"):
        st(lg, out[0, :2], pos, out, 2, max_out=4)
    with pytest.raises(ValueError, match="overlap"):
        st(lg, st.step_dev[:2], pos, out, 2, max_out=4)
    with pytest.raises(ValueError, match="overlap"):
        st(lg, cur, st.top_k_dev[:2], out, 2, max_out=4)
    # max_out=0 does not write out_tokens, so overlapping out_tokens is allowed.
    out_alias = cur.view(1, 2)
    st(lg[:1], cur[:1], pos[:1], out_alias, 1, max_out=0)


def test_registry_models_serve_stdlib_only_and_runner_cache_keyed_by_device(monkeypatch) -> None:
    # 1. stdlib-only lazy registration of "models_serve"
    code = (
        "import sys\n"
        "import sleek.aot\n"
        "assert 'torch' not in sys.modules\n"
        "assert 'cutlass' not in sys.modules\n"
        "assert 'sleek.models.serve' not in sys.modules\n"
        "names = {e.name for e in sleek.aot.list_registered()}\n"
        "assert 'models_serve' in names\n"
        "specs = sleek.aot.list_specs(['models_serve'], target='sm_120a')\n"
        "assert len(specs) == 8\n"
        "assert any(s['name'] == 'sleek_serving_gpu_sample_step_top_kp' for s in specs)\n"
        "print('ok')\n"
    )
    env = os.environ.copy()
    env["SLEEK_DSL_BLOCK"] = "torch"
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok"

    # 2. _sampler._RUNNER_CACHE keys include active primary_device_ordinal()
    saved_cache = dict(sampler_mod._RUNNER_CACHE)
    sampler_mod._RUNNER_CACHE.clear()
    try:
        sentinel_0 = object()
        sentinel_1 = object()
        sampler_mod._RUNNER_CACHE[(0, "dummy_kind", "sm_120a", True)] = sentinel_0  # type: ignore[assignment]
        sampler_mod._RUNNER_CACHE[(1, "dummy_kind", "sm_120a", True)] = sentinel_1  # type: ignore[assignment]

        monkeypatch.setattr(sampler_mod._native, "primary_device_ordinal", lambda: 0)
        assert sampler_mod._get_serving_runner("dummy_kind", "ignored", {}, "ignored", "sm_120a", True) is sentinel_0
        monkeypatch.setattr(sampler_mod._native, "primary_device_ordinal", lambda: 1)
        assert sampler_mod._get_serving_runner("dummy_kind", "ignored", {}, "ignored", "sm_120a", True) is sentinel_1
    finally:
        sampler_mod._RUNNER_CACHE.clear()
        sampler_mod._RUNNER_CACHE.update(saved_cache)


def test_sampling_state_hygiene_domain_agnostic_and_spdx() -> None:
    path_re = re.compile("/ho" + "me/agent|/da" + "ta/agent|/Us" + "ers/")
    banned_terms = ("dor" + "y2?", "memod" + "ory", "prefill" + "_ws")
    banned_re = re.compile(r"\b(?:" + "|".join(banned_terms) + r")\b", re.IGNORECASE)
    for rel in (
        "python/sleek/models/serve/_sampling_state.py",
        "python/sleek/models/serve/_cute_kernels.py",
        "python/sleek/models/serve/_sampler.py",
        "python/sleek/models/serve/_speculative.py",
        "python/sleek/models/serve/__init__.py",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "SPDX-License-Identifier: BSD-3-Clause" in txt, f"Missing SPDX header in {rel}"
        assert not path_re.search(txt), f"Local path leaked in {rel}"
        assert not banned_re.search(txt), f"Domain-specific token leaked in {rel}"
        assert "import torch" not in txt and "from torch" not in txt, f"torch import leaked in {rel}"

    cute_txt = (REPO_ROOT / "python/sleek/models/serve/_cute_kernels.py").read_text(encoding="utf-8")
    cute_tree = ast.parse(cute_txt)
    for node in ast.walk(cute_tree):
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            assert all(alias.name != "annotations" for alias in node.names)


# ---------------------------------------------------------------------------
# 2. Two-target compile, spill, reg, PDL & sleek-ptx strict audit
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f"])
@pytest.mark.parametrize("pdl", [True, False])
def test_sample_step_kernel_compile_zero_spill_regs_and_strict_ptx(target: str, pdl: bool, tmp_path) -> None:
    tag = "" if pdl else "_nopdl"
    name = f"sleek_serving_gpu_sample_step_top_kp{tag}"
    art = compile_cute_factory_aot(
        "sleek.models.serve._cute_kernels",
        "make_gpu_sample_step_top_kp_kernel",
        factory_kwargs={"pdl": pdl},
        target=target,
        name=name,
        cache_dir=tmp_path,
        allow_spill=False,
    )
    assert art.so_path.is_file()
    assert isinstance(art.stack_bytes, int) and not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0, (
        f"{target} pdl={pdl}: stack_bytes={art.stack_bytes}"
    )
    assert isinstance(art.regs, int) and art.regs <= 36, f"{target} pdl={pdl}: regs={art.regs} > 36"

    ptx_src = dsl_ptx_for(art)
    assert f".target {target}" in ptx_src
    entries = re.findall(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_.$]+)", ptx_src, re.MULTILINE)
    assert entries and all("cutlass" not in e.lower() for e in entries), f"#3389 violation: {entries}"

    pdl_rep = pdl_lint_text(ptx_src)
    assert not pdl_rep.get("drain_violations"), f"SLK-PDL-003 violations: {pdl_rep}"
    assert not pdl_rep.get("violations"), f"PDL violations: {pdl_rep}"
    if pdl:
        assert pdl_rep.get("verdict") == "pass"
        assert pdl_rep.get("entry_wait_ok") is True
    else:
        assert pdl_rep.get("verdict") == "inactive"
        assert pdl_rep.get("wait_count") == 0 and pdl_rep.get("launch_count") == 0

    for rep in lint_text(ptx_src):
        for sub_key in ("mbar_elect", "barriers", "pdl", "tcgen05", "isa", "anti_hack", "cp_async", "bulk"):
            viols = rep.get(sub_key, {}).get("violations", [])
            assert not viols, f"{target} pdl={pdl} {sub_key}: {viols}"

    ptx_path = art.so_path.with_suffix(".ptx")
    chk = subprocess.run(
        [sys.executable, "-m", "sleek_ptx", "check", "--max-stack", "0", "--strict", str(ptx_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk.returncode == 0, f"sleek-ptx check failed: {chk.stdout} {chk.stderr}"


# ---------------------------------------------------------------------------
# 3. Offline SLEEK_AOT_OFFLINE=1 single-polarity ensure_compiled()
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_offline_single_polarity_ensure_compiled_and_empty_cache_fails(tmp_path, monkeypatch) -> None:
    target = _gpu_target()
    # 1. Empty cache under SLEEK_AOT_OFFLINE=1 must raise RuntimeError loudly.
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    saved_cache = dict(sampler_mod._RUNNER_CACHE)
    sampler_mod._RUNNER_CACHE.clear()
    try:
        monkeypatch.setenv("SLEEK_HOME", str(empty_home))
        monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
        st_empty = sv.GpuSamplingState(max_batch=1, device="cuda", target=target)
        with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
            st_empty.ensure_compiled()

        # 2. Populate ONLY pdl=False polarity into isolated SLEEK_HOME while online.
        single_home = tmp_path / "single_home"
        single_home.mkdir()
        monkeypatch.setenv("SLEEK_HOME", str(single_home))
        monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)
        compile_cute_factory_aot(
            "sleek.models.serve._cute_kernels",
            "make_gpu_sample_step_top_kp_kernel",
            factory_kwargs={"pdl": False},
            target=target,
            name="sleek_serving_gpu_sample_step_top_kp_nopdl",
            allow_spill=False,
        )

        # 3. Under SLEEK_AOT_OFFLINE=1 with cold _RUNNER_CACHE, ensure_compiled() loads pdl=False cleanly,
        #    while explicit pdl=True or default __call__(..., pdl=True) fails closed loudly.
        sampler_mod._RUNNER_CACHE.clear()
        monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
        st = sv.GpuSamplingState(max_batch=1, device="cuda", target=target)
        st.init_slot(0, temperature=0.0)
        runner = st.ensure_compiled()
        assert runner is not None
        assert "nopdl" in runner.name
        with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
            st.ensure_compiled(pdl=True)

        lg = _to_bf16_gpu(np.array([[1.0, 3.0, 2.0, 0.0]], dtype=np.float32))
        cur = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
        pos = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
        out = sleek.zeros((1, 4), dtype=sleek.int32, device="cuda")
        with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
            st(lg, cur, pos, out, 1, max_out=4, pdl=True)

        # pdl=False works end-to-end offline!
        st(lg, cur, pos, out, 1, max_out=4, pdl=False)
        sleek.cuda.synchronize()
        assert int(cur[0].cpu().numpy()) == 1
        assert int(out[0, 0].cpu().numpy()) == 1
        assert int(pos[0].cpu().numpy()) == 1
    finally:
        sampler_mod._RUNNER_CACHE.clear()
        sampler_mod._RUNNER_CACHE.update(saved_cache)


# ---------------------------------------------------------------------------
# 4. Live GPU parity, strided out_tokens, compaction, CUDAGraph & stress
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("V", [1, 2, 3, 255, 256, 257, 513, 131072])
def test_gpu_oracle_parity_exact_across_vocabs(V: int) -> None:
    target = _gpu_target()
    B, S = 8, 16
    rng = np.random.default_rng(1000 + V)
    lg = rng.normal(0.0, 2.5, size=(B, V)).astype(np.float32)
    if V >= 3:
        lg[0, 0] = 12.0
        lg[0, V - 1] = 12.0  # greedy tie -> lowest index 0
        lg[5, 0] = 9.0
        lg[5, 1] = 8.8
        lg[5, 2] = 8.5
    if V >= 2:
        lg[6, :] = -10.0
        lg[6, 0] = -0.0
        lg[6, 1] = +0.0
    lg[2, :] = -np.inf
    lg[3, :] = np.nan
    lg[4, V - 1] = np.inf

    st = sv.GpuSamplingState(max_batch=B, device="cuda", target=target)
    seeds = [101, 202, 303, 404, 505, 606, 707, 808]
    temps = [0.0, 1.0, 1.0, 1.0, 1.0, 0.8, 0.0, 1.0]
    tps = [1.0, 0.95, 0.95, 0.95, 0.95, 0.9, 1.0, 1.0]
    tks = [1, 0, 0, 0, 0, min(5, V), 1, 0]
    for b in range(B):
        st.init_slot(b, temperature=temps[b], top_p=tps[b], top_k=tks[b], seed=seeds[b], initial_step=b)

    d_lg = _to_bf16_gpu(lg)
    d_out_full = sleek.full((B, S + 4), -9, dtype=sleek.int32, device="cuda")
    d_out = d_out_full[:, :S]  # strided 2-D out_tokens: stride(0) = S + 4 > S
    d_cur = sleek.zeros((B,), dtype=sleek.int32, device="cuda")
    d_pos = sleek.from_numpy(np.full((B,), 4, dtype=np.int32)).to("cuda")

    c_out_full = np.full((B, S + 4), -9, dtype=np.int32)
    c_out = c_out_full[:, :S]
    c_cur = np.zeros((B,), dtype=np.int32)
    c_pos = np.full((B,), 4, dtype=np.int32)
    c_seed = np.asarray(seeds, dtype=np.uint32)
    c_step = np.arange(B, dtype=np.int32)
    c_inv = np.asarray([0.0 if t == 0.0 else float(np.float32(1.0 / t)) for t in temps], dtype=np.float32)
    c_tp = np.asarray(tps, dtype=np.float32)
    c_tk = np.asarray(tks, dtype=np.int32)
    sv.sample_top_k_p_step_cpu(
        lg, c_cur, c_pos, c_out, c_seed, c_step, c_inv, c_tp, c_tk,
        max_out=S, advance_pos=1, pos_write_offset=0, skip_greedy=0,
    )

    st(d_lg, d_cur, d_pos, d_out, B, max_out=S, advance_pos=1)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(d_cur.cpu().numpy(), c_cur)
    np.testing.assert_array_equal(d_pos.cpu().numpy(), c_pos)
    np.testing.assert_array_equal(d_out_full.cpu().numpy(), c_out_full)
    np.testing.assert_array_equal(st.step_dev.cpu().numpy(), c_step)

    # max_out=0 must leave out_tokens completely untouched while advancing cur_tok/pos_dev/step_dev.
    d_out_guard = sleek.full((B, S), -5, dtype=sleek.int32, device="cuda")
    sv.sample_top_k_p_step_cpu(
        lg, c_cur, c_pos, np.full((B, S), -5, dtype=np.int32), c_seed, c_step, c_inv, c_tp, c_tk,
        max_out=0, advance_pos=1, pos_write_offset=0, skip_greedy=0,
    )
    st(d_lg, d_cur, d_pos, d_out_guard, B, max_out=0, advance_pos=1)
    sleek.cuda.synchronize()
    assert np.all(d_out_guard.cpu().numpy() == -5)
    np.testing.assert_array_equal(d_cur.cpu().numpy(), c_cur)
    np.testing.assert_array_equal(d_pos.cpu().numpy(), c_pos)
    np.testing.assert_array_equal(st.step_dev.cpu().numpy(), c_step)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("pdl", [True, False])
def test_gpu_slot_indep_rng_compaction_and_replay_n16(pdl: bool) -> None:
    target = _gpu_target()
    B_big, V, S, N_STEPS = 16, 4096, 32, 16
    rng = np.random.default_rng(9 + int(pdl))
    row = rng.normal(0.0, 2.0, size=(V,)).astype(np.float32)
    lg_big = np.repeat(row[None, :], B_big, axis=0)
    d_lg_big = _to_bf16_gpu(lg_big)
    d_lg_1 = _to_bf16_gpu(row[None, :])

    # B=1 eager trajectory with 1-D out_tokens
    st1 = sv.GpuSamplingState(max_batch=1, device="cuda", target=target)
    st1.init_slot(0, temperature=1.0, top_p=0.95, top_k=0, seed=777, initial_step=0)
    c1 = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    p1 = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    o1 = sleek.zeros((S,), dtype=sleek.int32, device="cuda")
    for _ in range(N_STEPS):
        st1(d_lg_1, c1, p1, o1, 1, max_out=S, advance_pos=1, pdl=pdl)
    sleek.cuda.synchronize()
    seq_b1_eager = o1[:N_STEPS].cpu().numpy().copy()

    # B=16 CUDAGraph.replay_n(16) with same seed=777 placed in slot 5
    st16 = sv.GpuSamplingState(max_batch=B_big, device="cuda", target=target)
    st16.ensure_compiled(pdl=pdl)
    for b in range(B_big):
        st16.init_slot(b, temperature=1.0, top_p=0.95, top_k=0, seed=(777 if b == 5 else b + 10), initial_step=0)
    c16 = sleek.zeros((B_big,), dtype=sleek.int32, device="cuda")
    p16 = sleek.zeros((B_big,), dtype=sleek.int32, device="cuda")
    o16 = sleek.zeros((B_big, S), dtype=sleek.int32, device="cuda")

    stream = sleek.cuda.Stream()
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.stream(stream), sleek.cuda.graph(g, stream=stream):
        st16(d_lg_big, c16, p16, o16, B_big, max_out=S, advance_pos=1, stream=stream, pdl=pdl)
    if pdl and sleek.cuda.graph_capabilities().get("pdl_edges"):
        g.upgrade_pdl_edges()
    g.upload(stream)
    g.replay_n(N_STEPS, stream=stream)
    stream.synchronize()
    np.testing.assert_array_equal(o16[5, :N_STEPS].cpu().numpy(), seq_b1_eager)

    # Compaction parity: start in slot 1 for 5 steps, move_slot(1 -> 0), finish 11 more steps
    st_c = sv.GpuSamplingState(max_batch=4, device="cuda", target=target)
    st_c.init_slot(0, temperature=1.0, top_p=0.95, top_k=0, seed=11, initial_step=0)
    st_c.init_slot(1, temperature=1.0, top_p=0.95, top_k=0, seed=777, initial_step=0)
    cc = sleek.zeros((4,), dtype=sleek.int32, device="cuda")
    pc = sleek.zeros((4,), dtype=sleek.int32, device="cuda")
    oc = sleek.zeros((4, S), dtype=sleek.int32, device="cuda")
    for _ in range(5):
        st_c(d_lg_big[:2], cc[:2], pc[:2], oc[:2], 2, max_out=S, advance_pos=1, pdl=pdl)
    st_c.move_slot(1, 0)
    cc[0:1].copy_(cc[1:2])
    pc[0:1].copy_(pc[1:2])
    oc[0, :5].copy_(oc[1, :5])
    for _ in range(N_STEPS - 5):
        st_c(d_lg_big[:1], cc[:1], pc[:1], oc[:1], 1, max_out=S, advance_pos=1, pdl=pdl)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(oc[0, :N_STEPS].cpu().numpy(), seq_b1_eager)


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_gpu_resample_cohort_slot_offset_and_pos_write_offset() -> None:
    target = _gpu_target()
    B, V, S = 4, 256, 16
    rng = np.random.default_rng(314)
    lg = rng.normal(0.0, 2.0, size=(B, V)).astype(np.float32)
    d_lg = _to_bf16_gpu(lg)

    st = sv.GpuSamplingState(max_batch=B, device="cuda", target=target)
    st.init_slot(0, temperature=1.0, top_p=0.95, seed=11, initial_step=5)
    st.init_slot(1, temperature=1.0, top_p=0.95, seed=22, initial_step=6)
    st.init_slot(2, temperature=0.0, top_p=1.0, top_k=1, seed=0, initial_step=0)
    st.init_slot(3, temperature=1.0, top_p=0.95, seed=999, initial_step=0)

    d_cur = sleek.from_numpy(np.array([101, 102, -7, -7], dtype=np.int32)).to("cuda")
    d_pos = sleek.from_numpy(np.array([8, 9, 3, 3], dtype=np.int32)).to("cuda")
    d_out = sleek.full((B, S), -9, dtype=sleek.int32, device="cuda")

    st.resample_cohort_token0(
        d_lg[2:4], d_cur[2:4], d_pos[2:4], d_out[2:4], 2, max_out=S, slot_offset=2
    )
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(d_cur.cpu().numpy()[:3], np.array([101, 102, -7], dtype=np.int32))
    np.testing.assert_array_equal(d_pos.cpu().numpy(), np.array([8, 9, 3, 3], dtype=np.int32))
    np.testing.assert_array_equal(st.step_dev.cpu().numpy(), np.array([5, 6, 0, 1], dtype=np.int32))
    assert np.all(d_out.cpu().numpy()[:3] == -9)
    tok3 = int(d_cur[3].cpu().numpy())
    assert 0 <= tok3 < V and int(d_out[3, 2].cpu().numpy()) == tok3


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_gpu_nucleus_support_zero_tail_draws_v131072() -> None:
    target = _gpu_target()
    V, N_DRAWS, B = 131072, 4096, 16
    row = np.full((V,), -15.0, dtype=np.float32)
    top_ids = [10, 500, 12345, 77777, 131000]
    top_logits = [5.0, 4.5, 4.0, 3.0, 2.0]
    for tid, lv in zip(top_ids, top_logits, strict=True):
        row[tid] = lv
    ex = np.exp(np.asarray(top_logits, dtype=np.float64) - max(top_logits))
    probs = ex / np.sum(ex)
    keep_n = int(np.searchsorted(np.cumsum(probs), 0.95) + 1)
    nucleus = set(top_ids[:keep_n])
    nuc_probs = probs[:keep_n] / np.sum(probs[:keep_n])

    d_lg = _to_bf16_gpu(np.repeat(row[None, :], B, axis=0))
    st = sv.GpuSamplingState(max_batch=B, device="cuda", target=target)
    for b in range(B):
        st.init_slot(b, temperature=1.0, top_p=0.95, top_k=0, seed=1000 + b, initial_step=0)
    d_cur = sleek.zeros((B,), dtype=sleek.int32, device="cuda")
    d_pos = sleek.zeros((B,), dtype=sleek.int32, device="cuda")
    steps = N_DRAWS // B
    d_out = sleek.zeros((B, steps), dtype=sleek.int32, device="cuda")
    for _ in range(steps):
        st(d_lg, d_cur, d_pos, d_out, B, max_out=steps, advance_pos=1)
    sleek.cuda.synchronize()
    samples = d_out.cpu().numpy().reshape(-1).tolist()
    assert sum(1 for tok in samples if tok not in nucleus) == 0
    for tid, p_exp in zip(top_ids[:keep_n], nuc_probs, strict=True):
        p_obs = samples.count(tid) / float(len(samples))
        sigma = math.sqrt(p_exp * (1.0 - p_exp) / float(len(samples)))
        assert abs(p_obs - p_exp) <= 4.5 * sigma


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_gpu_sparse_tail_511_empty_chunks_and_capture_guards() -> None:
    target = _gpu_target()
    B, V, N_STEPS = 16, 131072, 32
    row = np.full((V,), -20.0, dtype=np.float32)
    tail_ids = (V - 3, V - 2, V - 1)
    row[tail_ids[0]] = 5.0
    row[tail_ids[1]] = 4.6
    row[tail_ids[2]] = 4.2
    d_lg = _to_bf16_gpu(np.repeat(row[None, :], B, axis=0))

    # Cold ensure_compiled() and cold _run_kernel_or_cpu() inside CUDAGraph capture must raise CaptureError.
    saved_cache = dict(sampler_mod._RUNNER_CACHE)
    sampler_mod._RUNNER_CACHE.clear()
    try:
        st_cold = sv.GpuSamplingState(max_batch=1, device="cuda", target=target)
        s_bad = sleek.cuda.Stream()
        g_bad = sleek.cuda.CUDAGraph()
        with pytest.raises(CaptureError, match="outside CUDA Graph capture"):
            with sleek.cuda.stream(s_bad), sleek.cuda.graph(g_bad, stream=s_bad):
                st_cold.ensure_compiled(stream=s_bad)

        c0 = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
        p0 = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
        o0 = sleek.zeros((1, 4), dtype=sleek.int32, device="cuda")
        g_bad2 = sleek.cuda.CUDAGraph()
        with pytest.raises(CaptureError):
            with sleek.cuda.stream(s_bad), sleek.cuda.graph(g_bad2, stream=s_bad):
                st_cold(d_lg[:1], c0, p0, o0, 1, max_out=4, stream=s_bad)
    finally:
        sampler_mod._RUNNER_CACHE.clear()
        sampler_mod._RUNNER_CACHE.update(saved_cache)

    # B=16 CUDAGraph.replay_n(32) hitting only chunk 511 (511 consecutive empty chunks first).
    st = sv.GpuSamplingState(max_batch=B, device="cuda", target=target)
    st.ensure_compiled(pdl=True)
    for b in range(B):
        st.init_slot(b, temperature=1.0, top_p=0.95, top_k=0, seed=5000 + b, initial_step=0)
    d_cur = sleek.zeros((B,), dtype=sleek.int32, device="cuda")
    d_pos = sleek.zeros((B,), dtype=sleek.int32, device="cuda")
    d_out = sleek.zeros((B, N_STEPS), dtype=sleek.int32, device="cuda")

    stream = sleek.cuda.Stream()
    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.stream(stream), sleek.cuda.graph(g, stream=stream):
        st(d_lg, d_cur, d_pos, d_out, B, max_out=N_STEPS, advance_pos=1, stream=stream, pdl=True)
    g.upload(stream)
    g.replay_n(N_STEPS, stream=stream)
    stream.synchronize()

    out_np = d_out.cpu().numpy()
    assert set(int(x) for x in out_np.reshape(-1)).issubset(set(tail_ids))
    np.testing.assert_array_equal(d_pos.cpu().numpy(), np.full((B,), N_STEPS, dtype=np.int32))
    np.testing.assert_array_equal(st.step_dev.cpu().numpy(), np.full((B,), N_STEPS, dtype=np.int32))

    # Slot-0 vs B=1 eager parity across all 32 steps.
    st1 = sv.GpuSamplingState(max_batch=1, device="cuda", target=target)
    st1.init_slot(0, temperature=1.0, top_p=0.95, top_k=0, seed=5000, initial_step=0)
    c1 = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    p1 = sleek.zeros((1,), dtype=sleek.int32, device="cuda")
    o1 = sleek.zeros((1, N_STEPS), dtype=sleek.int32, device="cuda")
    for _ in range(N_STEPS):
        st1(d_lg[:1], c1, p1, o1, 1, max_out=N_STEPS, advance_pos=1, pdl=True)
    sleek.cuda.synchronize()
    np.testing.assert_array_equal(out_np[0], o1[0].cpu().numpy())
    assert "torch" not in sys.modules
    assert ss_mod.GpuSamplingState is sv.GpuSamplingState


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_gpu_stream_variants_overlap_and_alignment_guards() -> None:
    target = _gpu_target()
    B, V, S = 2, 32, 8
    side = sleek.cuda.Stream()
    st = sv.GpuSamplingState(max_batch=B, device="cuda", target=target)
    lg = _to_bf16_gpu(np.full((B, V), -4.0, dtype=np.float32))
    d_cur = sleek.zeros((B,), dtype=sleek.int32, device="cuda")
    d_pos = sleek.from_numpy(np.array([2, 2], dtype=np.int32)).to("cuda")
    d_out = sleek.full((B, S), -9, dtype=sleek.int32, device="cuda")

    # Exercise stream=0, default_stream(), and explicit side Stream across lifecycle helpers.
    for s_arg in (0, sleek.cuda.default_stream(), side):
        st.ensure_compiled(stream=s_arg, pdl=True)
        st.init_slot(0, temperature=0.0, stream=s_arg)
        st.init_slot(1, temperature=1.0, top_p=0.95, seed=77, initial_step=0, stream=s_arg)
        saved = st.snapshot_state(B)
        st.move_slot(1, 0, stream=s_arg)
        st.zero_range(0, 1, stream=s_arg)
        st.restore_state(saved, stream=s_arg)
        st.resample_single_token0(
            lg[:1],
            d_cur[:1],
            d_pos[:1],
            d_out[:1],
            max_out=S,
            temperature=1.0,
            top_p=0.95,
            top_k=0,
            seed=99,
            stream=s_arg,
        )
        if s_arg is side:
            side.synchronize()
        else:
            sleek.cuda.synchronize()

    # Empty out_tokens (numel()==0) with max_out=0 succeeds cleanly (align check skipped).
    empty_out = sleek.empty((B, 0), dtype=sleek.int32, device="cuda")
    st(lg, d_cur, d_pos, empty_out, B, max_out=0, advance_pos=0, stream=side)
    side.synchronize()

    # Overlap rejection on GPU (write-write & write-read).
    with pytest.raises(ValueError, match="overlap"):
        st(lg, d_cur, d_cur, d_out, B, max_out=S, stream=side)
    with pytest.raises(ValueError, match="overlap"):
        st(lg, d_out[0, :B], d_pos, d_out, B, max_out=S, stream=side)
    with pytest.raises(ValueError, match="overlap"):
        st(lg, st.seed_dev.view(sleek.int32), d_pos, d_out, B, max_out=S, stream=side)

    # Misaligned pointer rejection on GPU (1-byte-shifted uint8 buffer viewed as int32/bfloat16).
    raw_bytes = sleek.zeros((B * V * 2 + 16,), dtype=sleek.uint8, device="cuda")
    unaligned_lg = raw_bytes[1 : 1 + B * V * 2].view(sleek.bfloat16).view(B, V)
    with pytest.raises(ValueError, match="aligned"):
        st(unaligned_lg, d_cur, d_pos, d_out, B, max_out=S, stream=side)
    raw_i32 = sleek.zeros((B * 4 + 16,), dtype=sleek.uint8, device="cuda")
    unaligned_cur = raw_i32[1 : 1 + B * 4].view(sleek.int32)
    with pytest.raises(ValueError, match="aligned"):
        st(lg, unaligned_cur, d_pos, d_out, B, max_out=S, stream=side)


def test_resample_cohort_token0_unaligned_slot_offset_contract_cpu() -> None:
    """Verify slot_offset % 4 != 0 (slot_offset=1, b_nonempty=2) matches slot_offset=0 bit-for-bit on CPU."""
    doc = sv.GpuSamplingState.resample_cohort_token0.__doc__ or ""
    assert "slot_offset % 4 != 0" in doc
    assert "assumed_align=4" in doc

    V, S = 32, 6
    rng = np.random.default_rng(2026)
    cohort_lg = rng.normal(0.0, 2.0, size=(2, V)).astype(np.float32)

    # Reference at slot_offset=0
    ref = sv.GpuSamplingState(max_batch=4, device="cpu")
    ref.init_slot(0, temperature=1.0, top_p=0.95, top_k=0, seed=101, initial_step=0)
    ref.init_slot(1, temperature=1.0, top_p=0.9, top_k=8, seed=202, initial_step=0)
    ref_lg = sleek.zeros((2, V), dtype=sleek.bfloat16, device="cpu")
    ref_lg.view(sleek.uint16).copy_(sleek.from_numpy(_f32_to_bf16_u16(cohort_lg)))
    ref_cur = sleek.full((2,), -3, dtype=sleek.int32, device="cpu")
    ref_pos = sleek.full((2,), 2, dtype=sleek.int32, device="cpu")
    ref_out = sleek.full((2, S), -7, dtype=sleek.int32, device="cpu")
    ref.resample_cohort_token0(ref_lg, ref_cur, ref_pos, ref_out, 2, max_out=S, slot_offset=0)

    # Unaligned cohort at slot_offset=1 behind greedy holder slot 0
    st = sv.GpuSamplingState(max_batch=4, device="cpu")
    st.init_slot(0, temperature=0.0)
    st.init_slot(1, temperature=1.0, top_p=0.95, top_k=0, seed=101, initial_step=0)
    st.init_slot(2, temperature=1.0, top_p=0.9, top_k=8, seed=202, initial_step=0)
    st.init_slot(3, temperature=0.0)
    lg4 = np.zeros((4, V), dtype=np.float32)
    lg4[1:3] = cohort_lg
    lg4_t = sleek.zeros((4, V), dtype=sleek.bfloat16, device="cpu")
    lg4_t.view(sleek.uint16).copy_(sleek.from_numpy(_f32_to_bf16_u16(lg4)))
    cur4 = sleek.full((4,), -3, dtype=sleek.int32, device="cpu")
    pos4 = sleek.full((4,), 2, dtype=sleek.int32, device="cpu")
    out4 = sleek.full((4, S), -7, dtype=sleek.int32, device="cpu")
    st.resample_cohort_token0(
        lg4_t[1:3], cur4[1:3], pos4[1:3], out4[1:3], 2, max_out=S, slot_offset=1
    )

    assert np.array_equal(cur4.cpu().numpy()[1:3], ref_cur.cpu().numpy())
    assert int(cur4.cpu().numpy()[0]) == -3 and int(cur4.cpu().numpy()[3]) == -3
    assert np.array_equal(out4.cpu().numpy()[1:3], ref_out.cpu().numpy())
    assert np.all(out4.cpu().numpy()[0] == -7) and np.all(out4.cpu().numpy()[3] == -7)
    assert np.array_equal(st.step_dev.cpu().numpy()[:4], np.array([0, 1, 1, 0], dtype=np.int32))


@pytest.mark.gpu
@pytest.mark.skipif(not has_cuda(), reason="CUDA required")
def test_gpu_resample_cohort_token0_unaligned_slot_offset() -> None:
    """Verify live CUDA 4B-aligned (non-16B-aligned) slot_offset=1, b_nonempty=2 parity."""
    V, S = 64, 6
    rng = np.random.default_rng(2027)
    cohort_lg = rng.normal(0.0, 2.0, size=(2, V)).astype(np.float32)

    ref = sv.GpuSamplingState(max_batch=4, device="cuda")
    ref.ensure_compiled(pdl=True)
    ref.init_slot(0, temperature=1.0, top_p=0.95, top_k=0, seed=101, initial_step=0)
    ref.init_slot(1, temperature=1.0, top_p=0.9, top_k=8, seed=202, initial_step=0)
    ref_lg = _to_bf16_gpu(cohort_lg)
    ref_cur = sleek.full((2,), -3, dtype=sleek.int32, device="cuda")
    ref_pos = sleek.full((2,), 2, dtype=sleek.int32, device="cuda")
    ref_out = sleek.full((2, S), -7, dtype=sleek.int32, device="cuda")
    ref.resample_cohort_token0(ref_lg, ref_cur, ref_pos, ref_out, 2, max_out=S, slot_offset=0)

    st = sv.GpuSamplingState(max_batch=4, device="cuda")
    st.ensure_compiled(pdl=True)
    st.init_slot(0, temperature=0.0)
    st.init_slot(1, temperature=1.0, top_p=0.95, top_k=0, seed=101, initial_step=0)
    st.init_slot(2, temperature=1.0, top_p=0.9, top_k=8, seed=202, initial_step=0)
    lg4 = np.zeros((4, V), dtype=np.float32)
    lg4[1:3] = cohort_lg
    lg4_t = _to_bf16_gpu(lg4)
    cur4 = sleek.full((4,), -3, dtype=sleek.int32, device="cuda")
    pos4 = sleek.full((4,), 2, dtype=sleek.int32, device="cuda")
    out4 = sleek.full((4, S), -7, dtype=sleek.int32, device="cuda")
    assert int(cur4[1:3].data_ptr()) % 16 != 0
    assert int(st.seed_dev[1:3].data_ptr()) % 16 != 0
    st.resample_cohort_token0(
        lg4_t[1:3], cur4[1:3], pos4[1:3], out4[1:3], 2, max_out=S, slot_offset=1
    )
    sleek.cuda.synchronize()

    assert np.array_equal(cur4.cpu().numpy()[1:3], ref_cur.cpu().numpy())
    assert int(cur4.cpu().numpy()[0]) == -3
    assert np.array_equal(out4.cpu().numpy()[1:3], ref_out.cpu().numpy())
    assert np.all(out4.cpu().numpy()[0] == -7)
    assert np.array_equal(st.step_dev.cpu().numpy()[:3], np.array([0, 1, 1], dtype=np.int32))
