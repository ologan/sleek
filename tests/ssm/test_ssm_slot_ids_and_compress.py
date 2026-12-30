# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU, compile/PTX/spill, and GPU verification for SSM ``state_slot_ids``, ``state_dtype="bfloat16"``, and INT8 state compression."""
from __future__ import annotations

import types

import numpy as np
import pytest

import sleek
import sleek_ptx
from sleek._aot import dsl_ptx_for
from sleek._errors import CaptureError
from sleek.cuda import CUDAGraph, graph, synchronize
from sleek.ssm import (
    _conv1d,
    _gdn_cute_common,
    _state_compress,
    causal_conv1d_l2norm_step,
    causal_conv1d_step,
    conv1d_aot_spec,
    gated_deltaproduct_step,
    gated_deltaproduct_step_fused,
    gated_deltaproduct_step_gated_norm,
    gdp_aot_spec,
    list_ssm_aot_specs,
    pack_state_int8,
    precompile_ssm_kernels,
    state_compress_aot_spec,
    unpack_state_int8,
)

_TARGETS = ("sm_120a", "sm_100f")
_FOUR_TARGETS = ("sm_120a", "sm_100f", "sm_103f", "sm_107f")


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except Exception:
        return False


def _bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u32_r = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u32_r.view(np.float32)


def _to_cuda(arr: np.ndarray, dt: str):
    if dt == "float32":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")
    if dt == "int32":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.int32)).to("cuda")
    if dt == "uint32":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.uint32)).to("cuda")
    if dt == "int8":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.int8)).to("cuda")
    if dt == "float16":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float16)).to("cuda")
    if dt == "bfloat16":
        u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
        u16 = (
            (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
        ).astype(np.uint16)
        return sleek.from_numpy(u16).view(sleek.bfloat16).to("cuda")
    raise ValueError(dt)


def _to_f32_np(t) -> np.ndarray:
    if t.dtype == sleek.bfloat16:
        u16 = t.view(sleek.uint16).cpu().numpy()
        return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return t.cpu().numpy().astype(np.float32, copy=False)


def _to_bits_u16(t) -> np.ndarray:
    return t.view(sleek.uint16).cpu().numpy().copy()


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = np.linalg.norm((got.astype(np.float64) - ref.astype(np.float64)).ravel())
    denom = np.linalg.norm(ref.astype(np.float64).ravel())
    return float(diff / max(denom, 1e-12))


def _check_ptx_strict(art, *, pdl: bool, label: str) -> None:
    assert type(art.stack_bytes) is int and art.stack_bytes == 0, f"spill in {label}: {art.stack_bytes}"
    ptx_src = dsl_ptx_for(art)
    assert ptx_src and ".entry" in ptx_src, f"missing PTX for {label}"
    rep = sleek_ptx.check_artifact(
        ptx_text=ptx_src,
        max_stack=0,
        strict=True,
        pdl_entry_wait=pdl,
        pdl_expected=pdl,
    )
    assert rep.get("ok", False), f"sleek-ptx check failed for {label}: {rep}"
    assert rep.get("errors", 1) == 0, f"sleek-ptx errors in {label}: {rep}"
    lints = sleek_ptx.lint_text(ptx_src)
    assert lints, f"empty sleek_ptx.lint_text for {label}"
    for fn in lints:
        pdl_info = fn.get("pdl", {})
        if pdl:
            assert pdl_info.get("active") and pdl_info.get("entry_wait_ok", False), f"PDL wait failed in {label}: {pdl_info}"
            assert not pdl_info.get("drain_violations", []), f"PDL drain failed in {label}: {pdl_info}"
        else:
            assert not pdl_info.get("active", False), f"unexpected PDL in {label}: {pdl_info}"
        bar_viols = fn.get("barriers", {}).get("violations", [])
        assert not bar_viols, f"barrier violations in {label}: {bar_viols}"


# ---------------------------------------------------------------------------
# 1. CPU ABI, Spec Versioning & Per-Device Cache-Key Tests
# ---------------------------------------------------------------------------


def test_default_step_abi_and_export_names_untouched():
    """Verify default has_slot_ids=False & state_dtype='float32' keep 20-arg ABI & names untouched."""
    assert len(_gdn_cute_common._ARG_STEP) == 20
    assert _gdn_cute_common._STEP_EXPECTED_PARAM_TYPES == (
        ("uint64_t",) * 13 + ("float",) * 3 + ("uint32_t",) * 4
    )
    assert len(_gdn_cute_common._ARG_STEP_SLOTS) == 22
    assert _gdn_cute_common._STEP_SLOTS_EXPECTED_PARAM_TYPES == (
        ("uint64_t",) * 13 + ("float",) * 3 + ("uint32_t",) * 4 + ("uint64_t", "uint32_t")
    )

    sp_def = gdp_aot_spec("step", "sm_120a", d_k=64, d_v=32, n_h=3)
    assert "has_slot_ids" not in sp_def["factory_kwargs"]
    assert "state_dtype" not in sp_def["factory_kwargs"]
    assert "_slots" not in sp_def["name"]
    assert "_sbf16" not in sp_def["name"]

    sp_slots = gdp_aot_spec("step", "sm_120a", d_k=64, d_v=32, n_h=3, has_slot_ids=True)
    assert sp_slots["factory_kwargs"]["has_slot_ids"] is True
    assert "_slots" in sp_slots["name"]
    assert "_sbf16" not in sp_slots["name"]

    sp_bf16 = gdp_aot_spec("step", "sm_120a", d_k=64, d_v=32, n_h=3, state_dtype="bfloat16")
    assert sp_bf16["factory_kwargs"]["state_dtype"] == "bfloat16"
    assert "_sbf16" in sp_bf16["name"]
    assert "_slots" not in sp_bf16["name"]

    sp_both = gdp_aot_spec("step", "sm_120a", d_k=64, d_v=32, n_h=3, has_slot_ids=True, state_dtype="bfloat16")
    assert sp_both["factory_kwargs"]["has_slot_ids"] is True
    assert sp_both["factory_kwargs"]["state_dtype"] == "bfloat16"
    assert "_sbf16_slots" in sp_both["name"]

    c_def = conv1d_aot_spec("step", "sm_120a", kernel_size=4, dtype="bfloat16")
    assert "has_slot_ids" not in c_def["factory_kwargs"]
    assert "_slots" not in c_def["name"]
    c_sl = conv1d_aot_spec("step", "sm_120a", kernel_size=4, dtype="bfloat16", has_slot_ids=True)
    assert c_sl["factory_kwargs"]["has_slot_ids"] is True
    assert "_slots" in c_sl["name"]

    l2_def = conv1d_aot_spec("l2norm_step", "sm_120a", kernel_size=4, dk=64)
    assert "has_slot_ids" not in l2_def["factory_kwargs"]
    assert "_slots" not in l2_def["name"]
    l2_sl = conv1d_aot_spec("l2norm_step", "sm_120a", kernel_size=4, dk=64, has_slot_ids=True)
    assert l2_sl["factory_kwargs"]["has_slot_ids"] is True
    assert "_slots" in l2_sl["name"]

    # Reject unsupported state_dtype
    with pytest.raises(TypeError, match="state_dtype"):
        gdp_aot_spec("step", "sm_120a", state_dtype="float16")


def test_per_device_cache_keys_and_slots_cabi_guard(monkeypatch):
    """Verify _LAUNCHER_CACHE and _RUNNER_CACHE key by primary_device_ordinal and check slots C-ABI."""
    monkeypatch.setattr(_gdn_cute_common, "_LAUNCHER_CACHE", {})
    monkeypatch.setattr(_conv1d, "_RUNNER_CACHE", {})
    monkeypatch.setattr(_state_compress, "_COMPRESS_CACHE", {})

    cur_dev = [0]
    monkeypatch.setattr(_gdn_cute_common, "_device_ordinal", lambda: cur_dev[0])
    monkeypatch.setattr(_conv1d, "_device_ordinal", lambda: cur_dev[0])
    monkeypatch.setattr(_state_compress, "_device_ordinal", lambda: cur_dev[0])

    calls = []
    good_params = [f"{t} a{i}" for i, t in enumerate(_gdn_cute_common._STEP_SLOTS_EXPECTED_PARAM_TYPES)] + [
        "cudaStream_t stream"
    ]
    bad_params = ["uint64_t bad", "cudaStream_t stream"]
    cur_params = [good_params]

    monkeypatch.setattr(
        _gdn_cute_common,
        "_compile_delta_step_aot",
        lambda *a, **kw: (calls.append(("gdn", cur_dev[0])), types.SimpleNamespace(name="g", target="sm_120a"))[1],
    )
    monkeypatch.setattr(
        _gdn_cute_common,
        "load_aot_cobject",
        lambda art: types.SimpleNamespace(params=cur_params[0], entry=lambda addr, n: None),
    )

    _gdn_cute_common._get_delta_step_launcher(
        "sm_120a", 64, 32, 3, "bfloat16", "float32", "float32", True, True, has_slot_ids=True
    )
    cur_dev[0] = 1
    _gdn_cute_common._get_delta_step_launcher(
        "sm_120a", 64, 32, 3, "bfloat16", "float32", "float32", True, True, has_slot_ids=True
    )
    assert calls == [("gdn", 0), ("gdn", 1)]
    assert len(_gdn_cute_common._LAUNCHER_CACHE) == 2

    # Mismatched C-ABI must raise RuntimeError when has_slot_ids=True
    cur_dev[0] = 2
    cur_params[0] = bad_params
    with pytest.raises(RuntimeError, match="C-ABI mismatch"):
        _gdn_cute_common._get_delta_step_launcher(
            "sm_120a", 64, 32, 3, "bfloat16", "float32", "float32", True, True, has_slot_ids=True
        )

    # Mismatched C-ABI must raise RuntimeError when has_slot_ids=False too (defense-in-depth)
    cur_dev[0] = 3
    with pytest.raises(RuntimeError, match="C-ABI mismatch"):
        _gdn_cute_common._get_delta_step_launcher(
            "sm_120a", 64, 32, 3, "bfloat16", "float32", "float32", True, True, has_slot_ids=False
        )

    # _conv1d._RUNNER_CACHE per-device keying
    conv_calls = []
    monkeypatch.setattr(
        _conv1d,
        "_compile_conv1d_aot",
        lambda qual, *, factory_kwargs, target, name: (
            conv_calls.append(cur_dev[0]),
            types.SimpleNamespace(name=name, target=target),
        )[1],
    )
    monkeypatch.setattr(
        _conv1d,
        "load_aot_cobject",
        lambda art: types.SimpleNamespace(
            params=[f"{t} a{i}" for i, t in enumerate(_conv1d._STEP_SLOTS_EXPECTED_PARAM_TYPES)]
            + ["cudaStream_t stream"],
            entry=lambda addr, n: None,
        ),
    )
    cur_dev[0] = 0
    _conv1d._get_step_kernel("sm_120a", 4, "bfloat16", "bfloat16", "bfloat16", False, "bfloat16", True, False, has_slot_ids=True)
    cur_dev[0] = 1
    _conv1d._get_step_kernel("sm_120a", 4, "bfloat16", "bfloat16", "bfloat16", False, "bfloat16", True, False, has_slot_ids=True)
    assert conv_calls == [0, 1]
    assert len(_conv1d._RUNNER_CACHE) == 2


def test_list_ssm_aot_specs_includes_slots_sbf16_and_compress():
    specs = list_ssm_aot_specs("sm_120a", pdl=True, families=("step",))
    names = {sp["name"] for sp in specs}
    assert any(n.startswith("sleek_causal_conv1d_step_") and "_slots" in n for n in names)
    assert any(n.startswith("sleek_causal_conv1d_l2norm_step_") and "_slots" in n for n in names)
    assert any(n.startswith("delta_step_") and "_slots" in n and "_sbf16" not in n for n in names)
    assert any(n.startswith("delta_step_") and "_sbf16_slots" in n for n in names)
    assert "ssm_pack_state_int8_f32_axv" in names
    assert "ssm_pack_state_int8_bf16_axv" in names
    assert "ssm_unpack_state_int8_f32_axv" in names
    assert "ssm_unpack_state_int8_bf16_axv" in names
    assert "ssm_pack_state_int8_f32_axv_slots" in names
    assert "ssm_unpack_state_int8_f32_axv_slots" in names

    # Public state_compress_aot_spec API checks
    sp_p = state_compress_aot_spec("pack_int8", "sm_120a", dtype="float32", scale_axis="v", pdl=True)
    assert sp_p["name"] == "ssm_pack_state_int8_f32_axv"
    assert "has_slot_ids" not in sp_p["factory_kwargs"]
    sp_ps = state_compress_aot_spec("pack_int8", "sm_120a", dtype="float32", scale_axis="v", has_slot_ids=True, pdl=True)
    assert sp_ps["name"] == "ssm_pack_state_int8_f32_axv_slots"
    assert sp_ps["factory_kwargs"]["has_slot_ids"] is True
    sp_u = state_compress_aot_spec("unpack_int8", "sm_89", out_dtype="bfloat16", scale_axis="k", pdl=True)
    assert sp_u["factory_kwargs"]["pdl"] is False
    assert sp_u["name"].endswith("_nopdl")
    with pytest.raises(ValueError, match="unknown kind"):
        state_compress_aot_spec("bogus", "sm_120a")


def test_conv1d_l2norm_step_validates_slot_ids_on_b0():
    """Verify state_slot_ids is validated even when B == 0."""
    class _FakeT:
        def __init__(self, shape, dtype="bfloat16", ptr=0x10000):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.is_cuda = True
            self._ptr = ptr
            self.device = types.SimpleNamespace(type="cuda", index=0)

        def data_ptr(self):
            return self._ptr

        def numel(self):
            out = 1
            for d in self.shape:
                out *= d
            return out

        def element_size(self):
            return 4 if self.dtype in ("float32", "int32") else 2

        def is_contiguous(self):
            return True

    D = 256
    with pytest.raises(ValueError, match="state_slot_ids must be 1-D \\(0,\\)"):
        causal_conv1d_l2norm_step(
            _FakeT((0, D)),
            _FakeT((D, 4)),
            _FakeT((2, 3, D)),
            _FakeT((0, 128)),
            _FakeT((0, 64)),
            _FakeT((0, 64)),
            state_slot_ids=_FakeT((2,), "int32"),
        )
    with pytest.raises(TypeError, match="state_slot_ids must have dtype in \\('int32',\\), got float32"):
        causal_conv1d_l2norm_step(
            _FakeT((0, D)),
            _FakeT((D, 4)),
            _FakeT((2, 3, D)),
            _FakeT((0, 128)),
            _FakeT((0, 64)),
            _FakeT((0, 64)),
            state_slot_ids=_FakeT((0,), "float32"),
        )


# ---------------------------------------------------------------------------
# 2. CPU Compile / 0 B Spill / sleek-ptx Strict Verification (sm_120a, sm_100f)
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", _TARGETS)
def test_compile_slots_sbf16_and_compress_zero_spill_pdl_strict(target: str, tmp_path):
    """Compile all new kernels on sm_120a & sm_100f and assert 0 B spills + sleek-ptx --strict PASS."""
    specs = [
        gdp_aot_spec("step", target, d_k=64, d_v=32, n_h=3, commit_state=True, has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        gdp_aot_spec("step", target, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        gdp_aot_spec("step", target, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, has_slot_ids=True, state_dtype="bfloat16", pdl=True, cache_dir=tmp_path),
        gdp_aot_spec("step", target, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, has_slot_ids=False, state_dtype="bfloat16", pdl=True, cache_dir=tmp_path),
        gdp_aot_spec("step", target, d_k=128, d_v=64, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, has_slot_ids=True, state_dtype="bfloat16", pdl=True, cache_dir=tmp_path),
        conv1d_aot_spec("step", target, kernel_size=4, dtype="bfloat16", silu=True, has_reset=True, commit_state=True, has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        conv1d_aot_spec("l2norm_step", target, kernel_size=4, dk=64, silu=True, has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        _state_compress._pack_state_int8_aot_spec(target, dtype="float32", scale_axis="v", pdl=True, cache_dir=tmp_path),
        _state_compress._pack_state_int8_aot_spec(target, dtype="float32", scale_axis="k", pdl=True, cache_dir=tmp_path),
        _state_compress._pack_state_int8_aot_spec(target, dtype="float32", scale_axis="head", pdl=True, cache_dir=tmp_path),
        _state_compress._pack_state_int8_aot_spec(target, dtype="bfloat16", scale_axis="v", pdl=True, cache_dir=tmp_path),
        _state_compress._unpack_state_int8_aot_spec(target, out_dtype="float32", scale_axis="v", pdl=True, cache_dir=tmp_path),
        _state_compress._unpack_state_int8_aot_spec(target, out_dtype="float32", scale_axis="k", pdl=True, cache_dir=tmp_path),
        _state_compress._unpack_state_int8_aot_spec(target, out_dtype="float32", scale_axis="head", pdl=True, cache_dir=tmp_path),
        _state_compress._unpack_state_int8_aot_spec(target, out_dtype="bfloat16", scale_axis="v", pdl=True, cache_dir=tmp_path),
        state_compress_aot_spec("pack_int8", target, dtype="float32", scale_axis="v", has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        state_compress_aot_spec("pack_int8", target, dtype="float32", scale_axis="k", has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        state_compress_aot_spec("pack_int8", target, dtype="float32", scale_axis="head", has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        state_compress_aot_spec("unpack_int8", target, out_dtype="float32", scale_axis="v", has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        state_compress_aot_spec("unpack_int8", target, out_dtype="float32", scale_axis="k", has_slot_ids=True, pdl=True, cache_dir=tmp_path),
        state_compress_aot_spec("unpack_int8", target, out_dtype="float32", scale_axis="head", has_slot_ids=True, pdl=True, cache_dir=tmp_path),
    ]
    arts = precompile_ssm_kernels(specs=specs, max_workers=4)
    assert len(arts) == len(specs)
    for sp, art in zip(specs, arts, strict=True):
        _check_ptx_strict(art, pdl=bool(sp["factory_kwargs"]["pdl"]), label=f"{target}:{sp['name']}")


@pytest.mark.compile
@pytest.mark.parametrize("target", _FOUR_TARGETS)
def test_compile_dk128_dv128_nh4_slots_sbf16_zero_spill_four_targets(target: str, tmp_path):
    """Verify maximum-size GDP step (128x128, n_h=4, gated_norm, slots, sbf16) has 0 B spills across 4 Blackwell targets."""
    sp = gdp_aot_spec(
        "step",
        target,
        d_k=128,
        d_v=128,
        n_h=4,
        fused_gates=True,
        gated_norm=True,
        commit_state=True,
        has_slot_ids=True,
        state_dtype="bfloat16",
        pdl=True,
        cache_dir=tmp_path,
    )
    arts = precompile_ssm_kernels(specs=[sp], max_workers=1)
    assert len(arts) == 1
    _check_ptx_strict(arts[0], pdl=True, label=f"{target}:{sp['name']}")


# ---------------------------------------------------------------------------
# 3. GPU Parity, Masked-Row CUDAGraph Replay, BF16 Drift & INT8 Outlier Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA unavailable")
def test_gdp_step_slot_ids_exact_parity_and_masked_gated_norm_cudagraph():
    """Exact 0-bit parity between dense [0..B-1] and permuted/masked state_slot_ids with gated_norm=True & gqa=2."""
    rng = np.random.default_rng(1234)
    B, num_slots, Hk, Hv, DK, DV, nh = 4, 7, 2, 4, 64, 32, 3
    q_np = _bf16_round_f32(rng.standard_normal((B, Hk, DK)).astype(np.float32) * 0.2)
    k_np = _bf16_round_f32(rng.standard_normal((B, nh, Hk, DK)).astype(np.float32) * 0.2)
    v_np = _bf16_round_f32(rng.standard_normal((B, nh, Hv, DV)).astype(np.float32) * 0.2)
    a_np = rng.standard_normal((B, Hv)).astype(np.float32) * 0.5
    b_np = rng.standard_normal((B, nh, Hv)).astype(np.float32) * 0.5
    alog_np = rng.uniform(-1.0, 0.5, size=(Hv,)).astype(np.float32)
    dtbias_np = rng.uniform(-0.5, 0.5, size=(Hv,)).astype(np.float32)
    z_np = _bf16_round_f32(rng.standard_normal((B, Hv, DV)).astype(np.float32) * 0.5)
    nw_np = _bf16_round_f32(rng.standard_normal((Hv, DV)).astype(np.float32) * 0.3 + 1.0)
    st_pool_np = rng.standard_normal((num_slots, Hv, DK, DV)).astype(np.float32) * 0.1

    # Row 0 -> slot 5, Row 1 -> -1 (masked), Row 2 -> slot 2, Row 3 -> 99 (OOB masked)
    slot_ids_np = np.array([5, -1, 2, 99], dtype=np.int32)
    valid_rows = [(0, 5), (2, 2)]
    dense_st_np = np.zeros((B, Hv, DK, DV), dtype=np.float32)
    for b_i, s_i in valid_rows:
        dense_st_np[b_i] = st_pool_np[s_i]

    q = _to_cuda(q_np, "bfloat16")
    k = _to_cuda(k_np, "bfloat16")
    v = _to_cuda(v_np, "bfloat16")
    a = _to_cuda(a_np, "float32")
    b = _to_cuda(b_np, "float32")
    alog = _to_cuda(alog_np, "float32")
    dtbias = _to_cuda(dtbias_np, "float32")
    z = _to_cuda(z_np, "bfloat16")
    nw = _to_cuda(nw_np, "bfloat16")
    slot_ids = _to_cuda(slot_ids_np, "int32")

    st_dense = _to_cuda(dense_st_np, "float32")
    out_dense = _to_cuda(np.full((B, Hv, DV), 1.5, dtype=np.float32), "bfloat16")
    pss_dense = _to_cuda(np.zeros((B * Hv,), dtype=np.float32), "float32")
    bar_dense = _to_cuda(np.zeros((B * Hk,), dtype=np.uint32), "uint32")

    st_pool = _to_cuda(st_pool_np, "float32")
    out_pool = _to_cuda(np.full((B, Hv, DV), 1.5, dtype=np.float32), "bfloat16")
    pss_pool = _to_cuda(np.zeros((B * Hv,), dtype=np.float32), "float32")
    bar_pool = _to_cuda(np.zeros((B * Hk,), dtype=np.uint32), "uint32")

    # Eager warmup (1 step)
    gated_deltaproduct_step_gated_norm(
        q, k, v, a, b, alog, dtbias, st_dense, z, nw, out_dense, pss_dense, bar_dense, n_h=nh
    )
    gated_deltaproduct_step_gated_norm(
        q, k, v, a, b, alog, dtbias, st_pool, z, nw, out_pool, pss_pool, bar_pool,
        n_h=nh, state_slot_ids=slot_ids,
    )
    synchronize()

    out_d_bits = _to_bits_u16(out_dense)
    out_p_bits = _to_bits_u16(out_pool)
    st_d_f = _to_f32_np(st_dense)
    st_p_f = _to_f32_np(st_pool)
    for b_i, s_i in valid_rows:
        assert np.array_equal(out_p_bits[b_i], out_d_bits[b_i]), f"out mismatch row {b_i}"
        assert np.array_equal(st_p_f[s_i], st_d_f[b_i]), f"state mismatch slot {s_i}"
    # Masked rows MUST be exact zeros in out and untouched in pool!
    assert np.all(out_p_bits[1] == 0)
    assert np.all(out_p_bits[3] == 0)
    for s_i in (0, 1, 3, 4, 6):
        assert np.array_equal(st_p_f[s_i], st_pool_np[s_i]), f"inactive slot {s_i} mutated!"

    # CUDAGraph replay_n(16) with masked rows and bar_slots ticket barrier!
    with graph(CUDAGraph()) as g_dense:
        gated_deltaproduct_step_gated_norm(
            q, k, v, a, b, alog, dtbias, st_dense, z, nw, out_dense, pss_dense, bar_dense, n_h=nh
        )
    with graph(CUDAGraph()) as g_pool:
        gated_deltaproduct_step_gated_norm(
            q, k, v, a, b, alog, dtbias, st_pool, z, nw, out_pool, pss_pool, bar_pool,
            n_h=nh, state_slot_ids=slot_ids,
        )
    assert isinstance(g_dense, CUDAGraph) and isinstance(g_pool, CUDAGraph)
    g_dense.replay_n(16)
    g_pool.replay_n(16)
    synchronize()

    out_d_bits = _to_bits_u16(out_dense)
    out_p_bits = _to_bits_u16(out_pool)
    st_d_f = _to_f32_np(st_dense)
    st_p_f = _to_f32_np(st_pool)
    for b_i, s_i in valid_rows:
        assert np.array_equal(out_p_bits[b_i], out_d_bits[b_i]), f"replay_n out mismatch row {b_i}"
        assert np.array_equal(st_p_f[s_i], st_d_f[b_i]), f"replay_n state mismatch slot {s_i}"
    assert np.all(out_p_bits[1] == 0) and np.all(out_p_bits[3] == 0)
    for s_i in (0, 1, 3, 4, 6):
        assert np.array_equal(st_p_f[s_i], st_pool_np[s_i]), f"replay_n mutated inactive slot {s_i}"

    # Verify CaptureError if cold allocation attempted
    with pytest.raises(CaptureError):
        with graph(CUDAGraph()):
            gated_deltaproduct_step_fused(q, k, v, a, b, alog, dtbias, st_pool, n_h=nh, state_slot_ids=slot_ids)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA unavailable")
def test_conv1d_step_and_l2norm_step_slot_ids_exact_parity():
    """Exact 0-bit parity on causal_conv1d_step & causal_conv1d_l2norm_step with permuted/masked slot_ids."""
    rng = np.random.default_rng(2026)
    B, num_slots, K = 4, 6, 4
    vd, kd, qd, DK = 256, 128, 128, 64
    D = vd + kd + qd

    x_np = _bf16_round_f32(rng.standard_normal((B, D)).astype(np.float32) * 0.5)
    w_np = _bf16_round_f32(rng.standard_normal((D, K)).astype(np.float32) * 0.3)
    bias_np = _bf16_round_f32(rng.standard_normal((D,)).astype(np.float32) * 0.1)
    st_pool_np = _bf16_round_f32(rng.standard_normal((num_slots, K - 1, D)).astype(np.float32) * 0.4)
    slot_ids_np = np.array([4, -1, 1, 6], dtype=np.int32)
    valid_rows = [(0, 4), (2, 1)]
    dense_st_np = np.zeros((B, K - 1, D), dtype=np.float32)
    for b_i, s_i in valid_rows:
        dense_st_np[b_i] = st_pool_np[s_i]

    x = _to_cuda(x_np, "bfloat16")
    w = _to_cuda(w_np, "bfloat16")
    bias = _to_cuda(bias_np, "bfloat16")
    slot_ids = _to_cuda(slot_ids_np, "int32")

    # 1. causal_conv1d_step
    st_d = _to_cuda(dense_st_np, "bfloat16")
    st_p = _to_cuda(st_pool_np, "bfloat16")
    out_d = _to_cuda(np.full((B, D), 2.0, dtype=np.float32), "bfloat16")
    out_p = _to_cuda(np.full((B, D), 2.0, dtype=np.float32), "bfloat16")
    causal_conv1d_step(x, w, st_d, bias=bias, silu=True, out=out_d)
    causal_conv1d_step(x, w, st_p, bias=bias, silu=True, state_slot_ids=slot_ids, out=out_p)
    synchronize()

    od_b, op_b = _to_bits_u16(out_d), _to_bits_u16(out_p)
    sd_b, sp_b = _to_bits_u16(st_d), _to_bits_u16(st_p)
    orig_b = _to_bits_u16(_to_cuda(st_pool_np, "bfloat16"))
    for b_i, s_i in valid_rows:
        assert np.array_equal(op_b[b_i], od_b[b_i])
        assert np.array_equal(sp_b[s_i], sd_b[b_i])
    assert np.all(op_b[1] == 0) and np.all(op_b[3] == 0)
    for s_i in (0, 2, 3, 5):
        assert np.array_equal(sp_b[s_i], orig_b[s_i])

    # 2. causal_conv1d_l2norm_step
    st_dl = _to_cuda(dense_st_np, "bfloat16")
    st_pl = _to_cuda(st_pool_np, "bfloat16")
    vd_out = _to_cuda(np.full((B, vd), 3.0, dtype=np.float32), "bfloat16")
    kd_out = _to_cuda(np.full((B, kd // DK, DK), 3.0, dtype=np.float32), "bfloat16")
    qd_out = _to_cuda(np.full((B, qd // DK, DK), 3.0, dtype=np.float32), "bfloat16")
    vp_out = _to_cuda(np.full((B, vd), 3.0, dtype=np.float32), "bfloat16")
    kp_out = _to_cuda(np.full((B, kd // DK, DK), 3.0, dtype=np.float32), "bfloat16")
    qp_out = _to_cuda(np.full((B, qd // DK, DK), 3.0, dtype=np.float32), "bfloat16")

    causal_conv1d_l2norm_step(x, w, st_dl, vd_out, kd_out, qd_out, dk=DK, silu=True)
    causal_conv1d_l2norm_step(x, w, st_pl, vp_out, kp_out, qp_out, dk=DK, silu=True, state_slot_ids=slot_ids)
    synchronize()

    for b_i, s_i in valid_rows:
        assert np.array_equal(_to_bits_u16(vp_out)[b_i], _to_bits_u16(vd_out)[b_i])
        assert np.array_equal(_to_bits_u16(kp_out)[b_i], _to_bits_u16(kd_out)[b_i])
        assert np.array_equal(_to_bits_u16(qp_out)[b_i], _to_bits_u16(qd_out)[b_i])
        assert np.array_equal(_to_bits_u16(st_pl)[s_i], _to_bits_u16(st_dl)[b_i])
    assert np.all(_to_bits_u16(vp_out)[1] == 0) and np.all(_to_bits_u16(vp_out)[3] == 0)
    assert np.all(_to_bits_u16(kp_out)[1] == 0) and np.all(_to_bits_u16(kp_out)[3] == 0)
    assert np.all(_to_bits_u16(qp_out)[1] == 0) and np.all(_to_bits_u16(qp_out)[3] == 0)
    for s_i in (0, 2, 3, 5):
        assert np.array_equal(_to_bits_u16(st_pl)[s_i], orig_b[s_i])


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA unavailable")
def test_gdp_step_state_dtype_bf16_256_step_drift():
    """Verify state_dtype='bfloat16' tracks FP32 closely over 256 autoregressive decode steps."""
    rng = np.random.default_rng(77)
    B, Hk, Hv, DK, DV, nh = 2, 2, 4, 64, 32, 3
    init_np = rng.standard_normal((B, Hv, DK, DV)).astype(np.float32) * 0.1
    st_f32 = _to_cuda(init_np, "float32")
    st_bf16 = _to_cuda(_bf16_round_f32(init_np), "bfloat16")
    out_f32 = _to_cuda(np.zeros((B, Hv, DV), dtype=np.float32), "bfloat16")
    out_bf16 = _to_cuda(np.zeros((B, Hv, DV), dtype=np.float32), "bfloat16")

    # Pre-generate gentle decaying step inputs
    qs = [_to_cuda(_bf16_round_f32(rng.standard_normal((B, Hk, DK)).astype(np.float32) * 0.15), "bfloat16") for _ in range(256)]
    ks = []
    for _ in range(256):
        raw = rng.standard_normal((B, nh, Hk, DK)).astype(np.float32)
        raw /= np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-6
        ks.append(_to_cuda(_bf16_round_f32(raw), "bfloat16"))
    vs = [_to_cuda(_bf16_round_f32(rng.standard_normal((B, nh, Hv, DV)).astype(np.float32) * 0.2), "bfloat16") for _ in range(256)]
    gs = [_to_cuda(rng.uniform(-0.08, -0.01, size=(B, Hv)).astype(np.float32), "float32") for _ in range(256)]
    bs = [_to_cuda(rng.uniform(0.05, 0.35, size=(B, nh, Hv)).astype(np.float32), "float32") for _ in range(256)]

    # Warmup & run 256 steps
    for t in range(256):
        gated_deltaproduct_step(qs[t], ks[t], vs[t], gs[t], bs[t], st_f32, n_h=nh, out=out_f32, state_dtype="float32")
        gated_deltaproduct_step(qs[t], ks[t], vs[t], gs[t], bs[t], st_bf16, n_h=nh, out=out_bf16, state_dtype="bfloat16")
    synchronize()

    out_rel = _rel_l2(_to_f32_np(out_bf16), _to_f32_np(out_f32))
    st_rel = _rel_l2(_to_f32_np(st_bf16), _to_f32_np(st_f32))
    assert out_rel < 0.05, f"256-step BF16 output drift too large: {out_rel}"
    assert st_rel < 0.05, f"256-step BF16 state drift too large: {st_rel}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA unavailable")
@pytest.mark.parametrize("scale_axis", ("v", "k", "head"))
@pytest.mark.parametrize("dt", ("float32", "bfloat16"))
def test_pack_unpack_state_int8_roundtrip_and_cudagraph(scale_axis: str, dt: str):
    """Verify pack_state_int8/unpack_state_int8 parity vs NumPy oracle across axes, dtypes, zero slices, and CUDAGraph."""
    rng = np.random.default_rng(4242)
    N, H, DK, DV = 3, 4, 64, 64
    arr = rng.standard_normal((N, H, DK, DV)).astype(np.float32) * 0.5
    # Include an all-zero slot to verify zero-division safety
    arr[1] = 0.0
    if dt == "bfloat16":
        arr = _bf16_round_f32(arr)

    st = _to_cuda(arr, dt)
    packed, scale = pack_state_int8(st, scale_axis=scale_axis)
    rec = unpack_state_int8(packed, scale, scale_axis=scale_axis, out_dtype=dt)
    synchronize()

    expected_sc_shape = {"v": (N, H, DV), "k": (N, H, DK), "head": (N, H)}[scale_axis]
    assert tuple(scale.shape) == expected_sc_shape
    assert tuple(packed.shape) == (N, H, DK, DV)
    assert packed.dtype == sleek.int8

    packed_np = packed.cpu().numpy()
    assert int(packed_np.min()) >= -127 and int(packed_np.max()) <= 127
    assert np.all(packed_np[1] == 0)

    rec_np = _to_f32_np(rec)
    assert np.all(rec_np[1] == 0.0)
    assert _rel_l2(rec_np, arr) < 0.015

    # Zero-alloc CUDAGraph capture & replay
    with graph(CUDAGraph()) as cg:
        pack_state_int8(st, packed, scale, scale_axis=scale_axis)
        unpack_state_int8(packed, scale, rec, scale_axis=scale_axis, out_dtype=dt)
    cg.replay_n(4)
    synchronize()
    assert np.allclose(_to_f32_np(rec), rec_np, atol=0.0, rtol=0.0)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA unavailable")
def test_pack_unpack_state_int8_1000x_dv_outliers_under_1pct():
    """Default scale_axis='v' keeps relative L2 error < 1% even with 1000x fixed dv-channel outliers."""
    rng = np.random.default_rng(9001)
    N, H, DK, DV = 4, 8, 64, 64
    arr = rng.standard_normal((N, H, DK, DV)).astype(np.float32)
    # Inject 1000x fixed outliers along two dv channels across all slots & heads
    arr[:, :, :, 3] *= 1000.0
    arr[:, :, :, 18] *= 1000.0

    st = _to_cuda(arr, "float32")
    packed_v, scale_v = pack_state_int8(st)  # default scale_axis="v"
    rec_v = unpack_state_int8(packed_v, scale_v)
    synchronize()

    assert tuple(scale_v.shape) == (N, H, DV)
    rec_v_np = _to_f32_np(rec_v)
    err_all = _rel_l2(rec_v_np, arr)
    # Also check non-outlier channels are NOT crushed!
    mask = np.ones(DV, dtype=bool)
    mask[[3, 18]] = False
    err_bulk = _rel_l2(rec_v_np[:, :, :, mask], arr[:, :, :, mask])
    assert err_all < 0.01, f"scale_axis='v' total rel L2 >= 1%: {err_all:.4%}"
    assert err_bulk < 0.01, f"scale_axis='v' non-outlier rel L2 >= 1%: {err_bulk:.4%}"

    # Contrast: head-wise scaling crushes non-outlier channels massively!
    packed_h, scale_h = pack_state_int8(st, scale_axis="head")
    rec_h = unpack_state_int8(packed_h, scale_h, scale_axis="head")
    synchronize()
    err_bulk_h = _rel_l2(_to_f32_np(rec_h)[:, :, :, mask], arr[:, :, :, mask])
    assert err_bulk_h > 0.5, f"expected head-wise scaling to fail on non-outlier channels, got {err_bulk_h:.4%}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA unavailable")
@pytest.mark.parametrize("scale_axis", ("v", "k", "head"))
def test_pack_unpack_state_int8_tiny_subnormal_and_nan(scale_axis: str):
    """Verify 2^24 prescaling on tiny normal/subnormal states (2e-37, 1.2e-38, 1e-40) and NaN propagation."""
    rng = np.random.default_rng(31415)
    N, H, DK, DV = 4, 2, 16, 16
    base = rng.uniform(-1.0, 1.0, size=(N, H, DK, DV)).astype(np.float32)
    base[:, :, 0, 0] = 1.0
    arr = np.empty_like(base)
    arr[0] = base[0] * np.float32(2e-37)
    arr[1] = base[1] * np.float32(1.2e-38)
    arr[2] = base[2] * np.float32(1e-40)
    arr[3] = base[3]
    arr[3, 0, 3, 5] = np.nan

    st = _to_cuda(arr, "float32")
    packed, scale = pack_state_int8(st, scale_axis=scale_axis)
    rec = unpack_state_int8(packed, scale, scale_axis=scale_axis, out_dtype="float32")
    synchronize()

    rec_np = _to_f32_np(rec)
    sc_np = scale.cpu().numpy()
    for n_i, mag in ((0, 2e-37), (1, 1.2e-38), (2, 1e-40)):
        err = _rel_l2(rec_np[n_i], arr[n_i])
        assert np.all(np.isfinite(rec_np[n_i])), f"non-finite output for mag={mag} axis={scale_axis}"
        assert err < 0.02, f"tiny state rel L2 too high for mag={mag} axis={scale_axis}: {err:.4%}"

    # NaN must propagate into scale and unpacked slice for slot 3 head 0, leaving head 1 finite.
    if scale_axis == "v":
        assert np.isnan(sc_np[3, 0, 5])
        assert np.all(np.isnan(rec_np[3, 0, :, 5]))
        assert np.all(np.isfinite(rec_np[3, 0, :, 4]))
    elif scale_axis == "k":
        assert np.isnan(sc_np[3, 0, 3])
        assert np.all(np.isnan(rec_np[3, 0, 3, :]))
        assert np.all(np.isfinite(rec_np[3, 0, 2, :]))
    else:
        assert np.isnan(sc_np[3, 0])
        assert np.all(np.isnan(rec_np[3, 0]))
    assert np.all(np.isfinite(rec_np[3, 1]))


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA unavailable")
@pytest.mark.parametrize("scale_axis", ("v", "k", "head"))
def test_pack_unpack_state_int8_slot_ids_masked(scale_axis: str):
    """Verify indirect slot_ids (incl. -1 & OOB masked no-ops) on pack_state_int8 and unpack_state_int8."""
    rng = np.random.default_rng(8888)
    num_slots, B, H, DK, DV = 5, 4, 3, 32, 32
    pool_np = rng.standard_normal((num_slots, H, DK, DV)).astype(np.float32) * 0.5
    slot_ids_np = np.array([3, -1, 0, 7], dtype=np.int32)
    sc_shape = {"v": (B, H, DV), "k": (B, H, DK), "head": (B, H)}[scale_axis]

    pool = _to_cuda(pool_np, "float32")
    slot_ids = _to_cuda(slot_ids_np, "int32")
    packed_sentinel = _to_cuda(np.full((B, H, DK, DV), 77, dtype=np.int8), "int8")
    scale_sentinel = _to_cuda(np.full(sc_shape, -9.0, dtype=np.float32), "float32")

    pack_state_int8(pool, packed_sentinel, scale_sentinel, scale_axis=scale_axis, slot_ids=slot_ids)
    # Dense oracle for active slots 3 and 0
    dense_in = _to_cuda(np.stack([pool_np[3], pool_np[0]], axis=0), "float32")
    pk_ref, sc_ref = pack_state_int8(dense_in, scale_axis=scale_axis)

    dst_init = np.full((num_slots, H, DK, DV), -42.0, dtype=np.float32)
    dst_pool = _to_cuda(dst_init, "float32")
    unpack_state_int8(packed_sentinel, scale_sentinel, dst_pool, scale_axis=scale_axis, slot_ids=slot_ids)
    rec_ref = unpack_state_int8(pk_ref, sc_ref, scale_axis=scale_axis)
    synchronize()

    pk_np = packed_sentinel.cpu().numpy()
    sc_np = scale_sentinel.cpu().numpy()
    pk_ref_np = pk_ref.cpu().numpy()
    sc_ref_np = sc_ref.cpu().numpy()
    assert np.array_equal(pk_np[0], pk_ref_np[0])
    assert np.array_equal(pk_np[2], pk_ref_np[1])
    assert np.array_equal(sc_np[0], sc_ref_np[0])
    assert np.array_equal(sc_np[2], sc_ref_np[1])
    # Masked rows (1 and 3) untouched (no-op)
    assert np.all(pk_np[1] == 77) and np.all(pk_np[3] == 77)
    assert np.all(sc_np[1] == -9.0) and np.all(sc_np[3] == -9.0)

    dst_np = _to_f32_np(dst_pool)
    rec_ref_np = _to_f32_np(rec_ref)
    assert np.array_equal(dst_np[3], rec_ref_np[0])
    assert np.array_equal(dst_np[0], rec_ref_np[1])
    for untouched in (1, 2, 4):
        assert np.all(dst_np[untouched] == -42.0)
