# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU & GPU verification suite for ``bv_tile=16`` forward state recurrence (GDN + GDP)."""
from __future__ import annotations

import numpy as np
import pytest

import sleek
import sleek_ptx
from sleek._aot import dsl_ptx_for
from sleek._errors import CaptureError
from sleek.cuda import CUDAGraph, graph, synchronize
from sleek.ptx import CompilePtxSpec, compile_ptx_batch
from sleek.ssm import (
    GDNWorkspace,
    GDPWorkspace,
    _gdn,
    _gdp,
    gated_deltanet_chunk_scan,
    gated_deltanet_reference_f64,
    gated_deltaproduct_bwd_reference_f64,
    gated_deltaproduct_chunk_scan,
    gated_deltaproduct_chunk_scan_bwd,
    gated_deltaproduct_reference_f64,
    gdn_aot_spec,
    gdp_aot_spec,
    list_ssm_aot_specs,
    precompile_ssm_kernels,
)
from sleek.ssm._delta_cute import make_delta_state_recurrence_kernel
from sleek.ssm._gdn_cute_common import _compile_state_rec_aot, _select_state_rec_bv_tile

_ALL_6_TARGETS = ("sm_120a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107f")


def _has_cuda() -> bool:
    try:
        return bool(sleek.cuda.is_available())
    except Exception:
        return False


def _bf16_round_f32(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    u32_r = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u32_r.view(np.float32)


def _round_io(arr: np.ndarray, dt: str) -> np.ndarray:
    if dt == "bfloat16":
        return _bf16_round_f32(arr)
    if dt == "float16":
        return np.ascontiguousarray(arr, dtype=np.float16).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def _to_cuda(arr: np.ndarray, dt: str):
    if dt == "float32":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to("cuda")
    if dt == "int32":
        return sleek.from_numpy(np.ascontiguousarray(arr, dtype=np.int32)).to("cuda")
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


def _rel_l2(got: np.ndarray, ref: np.ndarray) -> float:
    diff = np.linalg.norm((got.astype(np.float64) - ref.astype(np.float64)).ravel())
    denom = np.linalg.norm(ref.astype(np.float64).ravel())
    return float(diff / max(denom, 1e-12))


def _check_ptx_lint(ptx_src: str, pdl: bool, label: str) -> None:
    assert "atom." not in ptx_src, f"atomic instruction in {label}"
    reports = sleek_ptx.lint_text(ptx_src)
    assert reports, f"empty sleek_ptx.lint_text report for {label}"
    for fn in reports:
        for sec in (
            "mbar_elect",
            "barriers",
            "pdl",
            "tcgen05",
            "isa",
            "anti_hack",
            "cp_async",
            "bulk",
            "proxy_fence",
            "tensormap",
        ):
            viols = fn.get(sec, {}).get("violations", [])
            assert not viols, f"{sec} violations in {label}: {viols}"
        pdl_info = fn.get("pdl", {})
        if pdl:
            assert pdl_info.get("active") and pdl_info.get("entry_wait_ok", False), f"PDL failed in {label}: {pdl_info}"
            assert not pdl_info.get("drain_violations", []), f"PDL drain_violations in {label}: {pdl_info}"
        else:
            assert not pdl_info.get("active", False), f"Unexpected PDL in {label}: {pdl_info}"


# ---------------------------------------------------------------------------
# 1. CPU Unit Tests: Auto-Selection, Validation, AOT Specs & Autograd Lowering
# ---------------------------------------------------------------------------


def test_select_state_rec_bv_tile_policy():
    """Verify deterministic CUDAGraph-safe ``bv_tile`` selection boundaries."""
    # Qwen / GDP prefill: B=1, Hv=48, DV=64 -> 48*2 = 96 <= 128 -> bv_tile=16 (192 CTAs)
    assert _select_state_rec_bv_tile(1, 48, 64) == 16
    assert _select_state_rec_bv_tile(1, 64, 64) == 16
    assert _select_state_rec_bv_tile(1, 65, 64) == 32
    assert _select_state_rec_bv_tile(2, 48, 64) == 32
    assert _select_state_rec_bv_tile(1, 32, 128) == 16
    assert _select_state_rec_bv_tile(1, 33, 128) == 32
    # DV=32 stays bv_tile=32 under the auto-selection policy
    assert _select_state_rec_bv_tile(1, 48, 32) == 32
    assert _select_state_rec_bv_tile(1, 4, 32) == 32


def test_state_rec_bv_tile_validation_and_aot_specs():
    """Verify ``bv_tile`` validation, naming, default compat, and ``list_ssm_aot_specs`` emission."""
    sp32 = gdp_aot_spec("state_recurrence", "sm_120a", chunk_size=64, d_k=64, d_v=64, n_h=3)
    sp16 = gdp_aot_spec("state_recurrence", "sm_120a", chunk_size=64, d_k=64, d_v=64, n_h=3, bv_tile=16)
    assert sp32["factory_kwargs"]["bv_tile"] == 32
    assert sp16["factory_kwargs"]["bv_tile"] == 16
    assert "_bv16" not in sp32["name"]
    assert "_bv16" in sp16["name"]
    assert sp32["name"] != sp16["name"]

    gdn32 = gdn_aot_spec("state_recurrence", "sm_120a", chunk_size=64, d_k=64, d_v=64)
    gdn16 = gdn_aot_spec("state_recurrence", "sm_120a", chunk_size=64, d_k=64, d_v=64, bv_tile=16)
    assert gdn32["factory_kwargs"]["bv_tile"] == 32
    assert gdn16["factory_kwargs"]["bv_tile"] == 16
    assert gdn16["name"].startswith("delta_rec_c64_k64_v64_nh1_bv16")

    # list_ssm_aot_specs emits BOTH bv_tile=32 and bv_tile=16 when DV >= 64
    gdn_specs = list_ssm_aot_specs("sm_120a", pdl=True, families=("gdn",))
    gdn_rec_bvs = {
        sp["factory_kwargs"]["bv_tile"]
        for sp in gdn_specs
        if sp["qualname"] == "make_delta_state_recurrence_kernel" and sp["factory_kwargs"]["d_v"] >= 64
    }
    assert gdn_rec_bvs == {16, 32}

    gdp_specs = list_ssm_aot_specs("sm_120a", pdl=True, families=("gdp",))
    gdp_rec_bvs = {
        sp["factory_kwargs"]["bv_tile"]
        for sp in gdp_specs
        if sp["qualname"] == "make_delta_state_recurrence_kernel" and sp["factory_kwargs"]["d_v"] >= 64
    }
    assert gdp_rec_bvs == {16, 32}

    # Invalid bv_tile rejected cleanly
    for bad in (0, 8, 24, 64):
        with pytest.raises(ValueError, match="bv_tile"):
            make_delta_state_recurrence_kernel(bv_tile=bad)
        with pytest.raises(ValueError, match="bv_tile"):
            gdp_aot_spec("state_recurrence", "sm_120a", d_v=64, bv_tile=bad)
        with pytest.raises(ValueError, match="bv_tile"):
            gdn_aot_spec("state_recurrence", "sm_120a", d_v=64, bv_tile=bad)
    for bad_ty in (True, False, "16", 16.0):
        with pytest.raises(TypeError, match="bv_tile"):
            make_delta_state_recurrence_kernel(bv_tile=bad_ty)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="bv_tile"):
            gdp_aot_spec("state_recurrence", "sm_120a", d_v=64, bv_tile=bad_ty)  # type: ignore[arg-type]


def test_autograd_lower_emits_matching_bv_tile_for_offline_precompile(monkeypatch):
    """Verify ``autograd._lower.ssm`` enqueues the exact ``bv_tile`` selected at runtime with zero live compiles."""
    import sleek._aot as _aot
    import sleek.autograd as ag
    from sleek.autograd._gpu import plan_step_gpu_slabs
    from sleek.autograd._gpu_kernels import _KernelCache
    from sleek.autograd._lower import _OP_HANDLERS, _GpuLowerState

    def _forbid_compile(*_args, **_kwargs):
        raise AssertionError("precompile_only lowering unexpectedly triggered live AOT compilation")

    monkeypatch.setattr(_aot, "compile_program_aot", _forbid_compile)
    monkeypatch.setattr(_aot, "compile_cute_factory_aot", _forbid_compile)

    class _StubQueue:
        def __init__(self) -> None:
            self.keys: list[tuple[object, ...]] = []

        def add_ptx_task(self, key: tuple[object, ...], _fn) -> None:
            self.keys.append(key)

    for B, Hv, DV, want_bv in ((1, 8, 64, 16), (4, 48, 64, 32), (1, 8, 32, 32)):
        specs = {
            "q": ((B, 64, 4, 64), "bfloat16"),
            "k": ((B, 64, 3, 4, 64), "bfloat16"),
            "v": ((B, 64, 3, Hv, DV), "bfloat16"),
            "g": ((B, 64, Hv), "float32"),
            "beta": ((B, 64, 3, Hv), "float32"),
        }
        step = ag.value_and_grad(
            lambda q, k, v, g, beta: ag.mean_all(
                ag.mul(
                    ag.gated_deltaproduct_chunk_scan(q, k, v, g, beta, n_h=3, chunk_size=64),
                    ag.gated_deltaproduct_chunk_scan(q, k, v, g, beta, n_h=3, chunk_size=64),
                )
            ),
            specs=specs,
            argnums=(0, 1, 2, 3, 4),
        )
        sg, _ = plan_step_gpu_slabs(step, target="sm_120a")
        gdp_meta = next(m for m in step.block_meta if m.get("kind") == "gated_deltaproduct_chunk_scan")

        for phase_mode in ("both", "bwd_only"):
            q_stub = _StubQueue()
            st = _GpuLowerState(
                sg=sg,
                cache=_KernelCache(target="sm_120a", allow_spill=False),
                device="cuda",
                precompile_only=True,
                compile_queue=q_stub,
            )
            _OP_HANDLERS["gated_deltaproduct_chunk_scan"](
                st, {**gdp_meta, "block_name": "p0", "phase_mode": phase_mode}, plan_only=False
            )
            enqueued_bvs = [
                int(dict(ckey[7])["bv_tile"])
                for ckey in q_stub.keys
                if isinstance(ckey, tuple)
                and len(ckey) >= 8
                and ckey[0] == "ssm_aot"
                and ckey[2] == "make_delta_state_recurrence_kernel"
            ]
            assert enqueued_bvs and all(bv == want_bv for bv in enqueued_bvs), (
                B,
                Hv,
                DV,
                phase_mode,
                enqueued_bvs,
                want_bv,
            )

    for B, H, DV, want_bv in ((1, 8, 64, 16), (4, 48, 64, 32)):
        specs = {
            "q": ((B, 64, H, 64), "bfloat16"),
            "k": ((B, 64, H, 64), "bfloat16"),
            "v": ((B, 64, H, DV), "bfloat16"),
            "g": ((B, 64, H), "float32"),
            "beta": ((B, 64, H), "float32"),
        }
        step = ag.value_and_grad(
            lambda q, k, v, g, beta: ag.mean_all(ag.gated_deltanet_chunk_scan(q, k, v, g, beta, chunk_size=64)),
            specs=specs,
            argnums=(0, 1, 2, 3, 4),
        )
        sg, _ = plan_step_gpu_slabs(step, target="sm_120a")
        gdn_meta = next(m for m in step.block_meta if m.get("kind") == "gated_deltanet_chunk_scan")

        for phase_mode in ("both", "bwd_only"):
            q_stub = _StubQueue()
            st = _GpuLowerState(
                sg=sg,
                cache=_KernelCache(target="sm_120a", allow_spill=False),
                device="cuda",
                precompile_only=True,
                compile_queue=q_stub,
            )
            _OP_HANDLERS["gated_deltanet_chunk_scan"](
                st, {**gdn_meta, "block_name": "p1", "phase_mode": phase_mode}, plan_only=False
            )
            enqueued_bvs = [
                int(dict(ckey[7])["bv_tile"])
                for ckey in q_stub.keys
                if isinstance(ckey, tuple)
                and len(ckey) >= 8
                and ckey[0] == "ssm_aot"
                and ckey[2] == "make_delta_state_recurrence_kernel"
            ]
            assert enqueued_bvs and all(bv == want_bv for bv in enqueued_bvs), (
                B,
                H,
                DV,
                phase_mode,
                enqueued_bvs,
                want_bv,
            )


# ---------------------------------------------------------------------------
# 2. CPU Compile, 0 B Spill, Fence/PDL Lint & Offline Cache-Key Audit (6 Targets)
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", _ALL_6_TARGETS)
def test_bv16_state_recurrence_6target_zero_spills_and_lint(target):
    """Compile ``bv_tile=16`` state recurrence across all 6 Blackwell targets with 0 B spills and clean lint."""
    specs = [
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=64, n_h=3, io_dtype="bfloat16", has_doc_id=False, pdl=True, bv_tile=16),
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=64, n_h=3, io_dtype="bfloat16", has_doc_id=True, pdl=True, bv_tile=16),
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=64, n_h=3, io_dtype="float16", has_doc_id=False, pdl=False, bv_tile=16),
        gdp_aot_spec("state_recurrence", target, chunk_size=32, d_k=64, d_v=32, n_h=3, io_dtype="bfloat16", has_doc_id=True, pdl=True, bv_tile=16),
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=128, d_v=128, n_h=3, io_dtype="bfloat16", has_doc_id=True, pdl=True, bv_tile=16),
        gdn_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=64, io_dtype="bfloat16", has_doc_id=True, pdl=True, bv_tile=16),
        gdn_aot_spec("state_recurrence", target, chunk_size=64, d_k=128, d_v=128, io_dtype="bfloat16", has_doc_id=True, pdl=True, bv_tile=16),
    ]
    arts = precompile_ssm_kernels(specs=specs)
    ptx_specs = []
    for sp, art in zip(specs, arts, strict=True):
        lbl = f"{sp['name']}@{target}"
        assert (
            not isinstance(art.stack_bytes, bool) and art.stack_bytes is not None and art.stack_bytes == 0
        ), f"AOT stack_bytes in {lbl}: {art.stack_bytes}"
        ptx_src = dsl_ptx_for(art)
        assert "ldmatrix.sync.aligned.m8n8.x2" in ptx_src, f"expected ldmatrix.x2 in {lbl}"
        _check_ptx_lint(ptx_src, sp["factory_kwargs"]["pdl"], lbl)
        ptx_specs.append(CompilePtxSpec(ptx_src, target, allow_spill=False, lint=True))

    batch_res = compile_ptx_batch(ptx_specs)
    for sp, (_cubin, stats) in zip(specs, batch_res, strict=True):
        lbl = f"{sp['name']}@{target}"
        assert not isinstance(stats["stack_bytes"], bool) and stats["stack_bytes"] == 0, f"stack_bytes in {lbl}: {stats}"
        assert stats["spill_stores"] == 0, f"spill_stores in {lbl}: {stats}"
        assert stats["spill_loads"] == 0, f"spill_loads in {lbl}: {stats}"


@pytest.mark.compile
def test_bv16_offline_aot_cache_parity(tmp_path, monkeypatch):
    """Verify ``precompile_ssm_kernels`` with ``bv_tile=16`` hits cleanly under ``SLEEK_AOT_OFFLINE=1``."""
    sleek_home = tmp_path / "sleek_home"
    sleek_home.mkdir()
    monkeypatch.setenv("SLEEK_HOME", str(sleek_home))
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)

    specs = [
        gdp_aot_spec("state_recurrence", "sm_120a", chunk_size=64, d_k=64, d_v=64, n_h=3, io_dtype="bfloat16", has_doc_id=False, pdl=True, bv_tile=16),
        gdn_aot_spec("state_recurrence", "sm_120a", chunk_size=64, d_k=64, d_v=64, io_dtype="bfloat16", has_doc_id=True, pdl=True, bv_tile=16),
    ]
    arts = precompile_ssm_kernels(specs=specs, max_workers=2)
    assert len(arts) == 2

    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    a_gdp = _compile_state_rec_aot(
        "sm_120a", C=64, DK=64, DV=64, nh=3, io_dt="bfloat16", has_doc_id=False, pad_resets_state=False, pdl=True, bv_tile=16
    )
    assert a_gdp.so_path == arts[0].so_path
    a_gdn = _compile_state_rec_aot(
        "sm_120a", C=64, DK=64, DV=64, nh=1, io_dt="bfloat16", has_doc_id=True, pad_resets_state=True, pdl=True, bv_tile=16
    )
    assert a_gdn.so_path == arts[1].so_path


# ---------------------------------------------------------------------------
# 3. GPU Parity, Boundary, Doc-ID, CUDAGraph & Backward Tests
# ---------------------------------------------------------------------------


def _make_gdp_inputs(rng, B, T, Hk, Hv, DK, DV, nh, io_dtype="bfloat16", with_init=True):
    q = _round_io((rng.standard_normal((B, T, Hk, DK)) * 0.4).astype(np.float32), io_dtype)
    k = rng.standard_normal((B, T, nh, Hk, DK)).astype(np.float32)
    k = _round_io(k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6) * 0.75, io_dtype)
    v = _round_io((rng.standard_normal((B, T, nh, Hv, DV)) * 0.4).astype(np.float32), io_dtype)
    g = (-rng.uniform(0.02, 0.20, size=(B, T, Hv))).astype(np.float32)
    beta = rng.uniform(0.05, 1.95, size=(B, T, nh, Hv)).astype(np.float32)
    init = (rng.standard_normal((B, Hv, DK, DV)) * 0.2).astype(np.float32) if with_init else None
    return q, k, v, g, beta, init


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gdp_gpu_pp2048_bv16_vs_bv32_exact_parity(monkeypatch):
    """Exact bit-identical parity between auto ``bv_tile=16`` and ``bv_tile=32`` on target shape ``B=1, T=2048, Hk=16, Hv=48, DK=64, DV=64, n_h=3``."""
    B, T, Hk, Hv, DK, DV, nh, C = 1, 2048, 16, 48, 64, 64, 3, 64
    assert _select_state_rec_bv_tile(B, Hv, DV) == 16

    rng = np.random.default_rng(7701)
    q_np, k_np, v_np, g_np, beta_np, init_np = _make_gdp_inputs(rng, B, T, Hk, Hv, DK, DV, nh, "bfloat16", with_init=True)
    q = _to_cuda(q_np, "bfloat16")
    k = _to_cuda(k_np, "bfloat16")
    v = _to_cuda(v_np, "bfloat16")
    g = _to_cuda(g_np, "float32")
    beta = _to_cuda(beta_np, "float32")
    init = _to_cuda(init_np, "float32")

    out16, fin16, ws16 = gated_deltaproduct_chunk_scan(
        q, k, v, g, beta, n_h=nh, initial_state=init, chunk_size=C, return_final_state=True, save_intermediates=True
    )
    monkeypatch.setattr(_gdp, "_select_state_rec_bv_tile", lambda _b, _hv, _dv: 32)
    out32, fin32, ws32 = gated_deltaproduct_chunk_scan(
        q, k, v, g, beta, n_h=nh, initial_state=init, chunk_size=C, return_final_state=True, save_intermediates=True
    )
    synchronize()

    np.testing.assert_array_equal(_to_f32_np(out16), _to_f32_np(out32))
    np.testing.assert_array_equal(_to_f32_np(fin16), _to_f32_np(fin32))
    np.testing.assert_array_equal(_to_f32_np(ws16.h_states), _to_f32_np(ws32.h_states))
    np.testing.assert_array_equal(_to_f32_np(ws16.u_corr), _to_f32_np(ws32.u_corr))


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "cfg",
    [
        # Non-aligned T=137, GQA, bf16 + doc_id + init + pdl=True
        (1, 137, 2, 6, 64, 64, 3, 64, "bfloat16", True, True, True),
        # Non-aligned T=137, fp16, doc_id + init + pdl=False
        (1, 137, 2, 4, 64, 64, 3, 64, "float16", True, True, False),
        # C=32, DK=64, DV=64, nh=2, no doc_id, no init
        (2, 71, 2, 4, 64, 64, 2, 32, "bfloat16", False, False, True),
        # DK=128, DV=128, nh=3, doc_id + init
        (1, 95, 2, 4, 128, 128, 3, 64, "bfloat16", True, True, True),
        # Explicit bv_tile=16 on DV=32 (forced via monkeypatch)
        (1, 67, 2, 4, 64, 32, 3, 64, "bfloat16", True, True, True),
    ],
)
def test_gdp_gpu_bv16_parity_vs_bv32_and_f64_ref(cfg, monkeypatch):
    """Verify ``bv_tile=16`` matches ``bv_tile=32`` bit-for-bit AND matches ``float64`` oracle."""
    B, T, Hk, Hv, DK, DV, nh, C, io_dt, use_doc, use_init, use_pdl = cfg
    rng = np.random.default_rng(8800 + T + DV * 3 + (1 if io_dt == "float16" else 0))
    q_np, k_np, v_np, g_np, beta_np, init_np = _make_gdp_inputs(rng, B, T, Hk, Hv, DK, DV, nh, io_dt, with_init=use_init)
    doc_np = None
    if use_doc:
        doc_np = np.zeros((B, T), dtype=np.int32)
        doc_np[:, T // 4 : T // 2] = 1
        doc_np[:, T // 2 : T // 2 + 5] = -1  # padding tokens (GDP leaves state untouched, zeroes output)
        doc_np[:, T // 2 + 5 :] = 2

    ref_out, ref_fin = gated_deltaproduct_reference_f64(
        q_np, k_np, v_np, g_np, beta_np, n_h=nh, initial_state=init_np, doc_id=doc_np
    )

    q = _to_cuda(q_np, io_dt)
    k = _to_cuda(k_np, io_dt)
    v = _to_cuda(v_np, io_dt)
    g = _to_cuda(g_np, "float32")
    beta = _to_cuda(beta_np, "float32")
    init = _to_cuda(init_np, "float32") if use_init else None
    doc = _to_cuda(doc_np, "int32") if use_doc else None

    monkeypatch.setattr(_gdp, "_select_state_rec_bv_tile", lambda _b, _hv, _dv: 16)
    out16, fin16 = gated_deltaproduct_chunk_scan(
        q, k, v, g, beta, n_h=nh, initial_state=init, doc_id=doc, chunk_size=C, return_final_state=True, pdl=use_pdl
    )
    monkeypatch.setattr(_gdp, "_select_state_rec_bv_tile", lambda _b, _hv, _dv: 32)
    out32, fin32 = gated_deltaproduct_chunk_scan(
        q, k, v, g, beta, n_h=nh, initial_state=init, doc_id=doc, chunk_size=C, return_final_state=True, pdl=use_pdl
    )
    synchronize()

    o16 = _to_f32_np(out16)
    f16 = _to_f32_np(fin16)
    np.testing.assert_array_equal(o16, _to_f32_np(out32))
    np.testing.assert_array_equal(f16, _to_f32_np(fin32))

    tol = 2.5e-2 if io_dt == "bfloat16" else 6e-3
    assert _rel_l2(o16, ref_out) < tol, f"out rel_l2={_rel_l2(o16, ref_out):.4e} for {cfg}"
    assert _rel_l2(f16, ref_fin) < tol, f"fin rel_l2={_rel_l2(f16, ref_fin):.4e} for {cfg}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gdp_gpu_bv16_cudagraph_and_bwd_parity(monkeypatch):
    """Verify 0-alloc ``CUDAGraph`` capture, 0-bit eager-vs-graph parity, and bwd parity under ``bv_tile=16``."""
    B, T, Hk, Hv, DK, DV, nh, C = 1, 137, 2, 6, 64, 64, 3, 64
    assert _select_state_rec_bv_tile(B, Hv, DV) == 16

    rng = np.random.default_rng(9101)
    q_np, k_np, v_np, g_np, beta_np, init_np = _make_gdp_inputs(rng, B, T, Hk, Hv, DK, DV, nh, "bfloat16", with_init=True)
    dout_np = _round_io((rng.standard_normal((B, T, Hv, DV)) * 0.35).astype(np.float32), "bfloat16")
    dfin_np = (rng.standard_normal((B, Hv, DK, DV)) * 0.2).astype(np.float32)

    q = _to_cuda(q_np, "bfloat16")
    k = _to_cuda(k_np, "bfloat16")
    v = _to_cuda(v_np, "bfloat16")
    g = _to_cuda(g_np, "float32")
    beta = _to_cuda(beta_np, "float32")
    init = _to_cuda(init_np, "float32")
    dout = _to_cuda(dout_np, "bfloat16")
    dfin = _to_cuda(dfin_np, "float32")

    ws = GDPWorkspace.allocate(B, T, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype="bfloat16")
    out_eager = sleek.empty((B, T, Hv, DV), dtype=sleek.bfloat16, device="cuda")
    fin_eager = sleek.empty((B, Hv, DK, DV), dtype=sleek.float32, device="cuda")
    gated_deltaproduct_chunk_scan(
        q, k, v, g, beta, n_h=nh, initial_state=init, chunk_size=C, workspace=ws, out=out_eager, final_state=fin_eager
    )
    synchronize()

    # Missing workspace during capture must raise CaptureError
    bad_g = CUDAGraph()
    with pytest.raises(CaptureError):
        with graph(bad_g):
            gated_deltaproduct_chunk_scan(q, k, v, g, beta, n_h=nh, initial_state=init, chunk_size=C)

    # Pre-allocated capture & replay -> 0-bit identical to eager
    out_g = sleek.empty((B, T, Hv, DV), dtype=sleek.bfloat16, device="cuda")
    fin_g = sleek.empty((B, Hv, DK, DV), dtype=sleek.float32, device="cuda")
    ws_g = GDPWorkspace.allocate(B, T, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype="bfloat16")
    cg = CUDAGraph()
    with graph(cg):
        gated_deltaproduct_chunk_scan(
            q, k, v, g, beta, n_h=nh, initial_state=init, chunk_size=C, workspace=ws_g, out=out_g, final_state=fin_g
        )
    cg.replay()
    synchronize()
    np.testing.assert_array_equal(_to_f32_np(out_g), _to_f32_np(out_eager))
    np.testing.assert_array_equal(_to_f32_np(fin_g), _to_f32_np(fin_eager))

    # Backward recompute_fwd=True (uses bv_tile=16) matches bv_tile=32 bit-for-bit & matches f64 oracle
    grads16 = gated_deltaproduct_chunk_scan_bwd(
        dout, q, k, v, g, beta, n_h=nh, initial_state=init, dfinal_state=dfin, chunk_size=C, recompute_fwd=True
    )
    monkeypatch.setattr(_gdp, "_select_state_rec_bv_tile", lambda _b, _hv, _dv: 32)
    grads32 = gated_deltaproduct_chunk_scan_bwd(
        dout, q, k, v, g, beta, n_h=nh, initial_state=init, dfinal_state=dfin, chunk_size=C, recompute_fwd=True
    )
    synchronize()
    ref_tuple = gated_deltaproduct_bwd_reference_f64(
        q_np, k_np, v_np, g_np, beta_np, dout_np, n_h=nh, initial_state=init_np, dfinal_state=dfin_np
    )
    ref_grads = dict(zip(("dq", "dk", "dv", "dg", "dbeta", "dinitial_state"), ref_tuple, strict=True))
    for key in ("dq", "dk", "dv", "dg", "dbeta", "dinitial_state"):
        g16 = _to_f32_np(grads16[key])
        g32 = _to_f32_np(grads32[key])
        np.testing.assert_array_equal(g16, g32)
        assert _rel_l2(g16, ref_grads[key]) < 3e-2, f"{key} rel_l2={_rel_l2(g16, ref_grads[key]):.4e}"


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize(
    "cfg",
    [
        (1, 137, 8, 64, 64, 64, "bfloat16", True, True),
        (1, 137, 8, 64, 64, 64, "float16", True, False),
        (1, 95, 4, 128, 128, 64, "bfloat16", True, True),
        (2, 73, 4, 64, 128, 32, "bfloat16", False, True),
    ],
)
def test_gdn_gpu_bv16_pad_resets_state_and_cudagraph(cfg, monkeypatch):
    """Verify GDN (``n_h=1``, ``pad_resets_state=True``) ``bv_tile=16`` exact match vs ``bv_tile=32``, ``f64`` ref, and ``CUDAGraph``."""
    B, T, H, DK, DV, C, io_dt, use_doc, use_pdl = cfg
    assert _select_state_rec_bv_tile(B, H, DV) == 16

    rng = np.random.default_rng(9500 + T + DK + DV)
    q_np = _round_io((rng.standard_normal((B, T, H, DK)) * 0.4).astype(np.float32), io_dt)
    k_raw = rng.standard_normal((B, T, H, DK)).astype(np.float32)
    k_np = _round_io(k_raw / (np.linalg.norm(k_raw, axis=-1, keepdims=True) + 1e-6) * 0.75, io_dt)
    v_np = _round_io((rng.standard_normal((B, T, H, DV)) * 0.4).astype(np.float32), io_dt)
    g_np = (-rng.uniform(0.02, 0.20, size=(B, T, H))).astype(np.float32)
    beta_np = rng.uniform(0.05, 0.95, size=(B, T, H)).astype(np.float32)
    init_np = (rng.standard_normal((B, H, DK, DV)) * 0.2).astype(np.float32)
    doc_np = None
    if use_doc:
        doc_np = np.zeros((B, T), dtype=np.int32)
        doc_np[:, T // 3 : T // 2] = 1
        doc_np[:, T // 2 : T // 2 + 4] = -1  # GDN pad resets state!
        doc_np[:, T // 2 + 4 :] = 2

    ref_out, ref_fin = gated_deltanet_reference_f64(
        q_np, k_np, v_np, g_np, beta_np, initial_state=init_np, doc_id=doc_np
    )

    q = _to_cuda(q_np, io_dt)
    k = _to_cuda(k_np, io_dt)
    v = _to_cuda(v_np, io_dt)
    g = _to_cuda(g_np, "float32")
    beta = _to_cuda(beta_np, "float32")
    init = _to_cuda(init_np, "float32")
    doc = _to_cuda(doc_np, "int32") if use_doc else None

    out16, fin16 = gated_deltanet_chunk_scan(
        q, k, v, g, beta, initial_state=init, doc_id=doc, chunk_size=C, return_final_state=True, pdl=use_pdl
    )

    # CUDAGraph parity on GDN bv_tile=16
    ws_g = GDNWorkspace.allocate(B, T, H, DK, DV, chunk_size=C, io_dtype=io_dt)
    out_g = sleek.empty((B, T, H, DV), dtype=q.dtype, device="cuda")
    fin_g = sleek.empty((B, H, DK, DV), dtype=sleek.float32, device="cuda")
    cg = CUDAGraph()
    with graph(cg):
        gated_deltanet_chunk_scan(
            q, k, v, g, beta, initial_state=init, doc_id=doc, chunk_size=C, workspace=ws_g, out=out_g, final_state=fin_g, pdl=use_pdl
        )
    cg.replay()

    monkeypatch.setattr(_gdn, "_select_state_rec_bv_tile", lambda _b, _h, _dv: 32)
    out32, fin32 = gated_deltanet_chunk_scan(
        q, k, v, g, beta, initial_state=init, doc_id=doc, chunk_size=C, return_final_state=True, pdl=use_pdl
    )
    synchronize()

    o16 = _to_f32_np(out16)
    f16 = _to_f32_np(fin16)
    np.testing.assert_array_equal(o16, _to_f32_np(out32))
    np.testing.assert_array_equal(f16, _to_f32_np(fin32))
    np.testing.assert_array_equal(o16, _to_f32_np(out_g))
    np.testing.assert_array_equal(f16, _to_f32_np(fin_g))

    tol = 2.5e-2 if io_dt == "bfloat16" else 6e-3
    assert _rel_l2(o16, ref_out) < tol, f"GDN out rel_l2={_rel_l2(o16, ref_out):.4e} for {cfg}"
    assert _rel_l2(f16, ref_fin) < tol, f"GDN fin rel_l2={_rel_l2(f16, ref_fin):.4e} for {cfg}"
