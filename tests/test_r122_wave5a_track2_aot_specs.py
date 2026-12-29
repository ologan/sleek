# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU tests for release Wave 5A Part: ``sleek.ssm`` AOT APIs, autograd lowering, stub removal & regression quant GEMV."""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest

import sleek
import sleek.autograd as ag
import sleek.autograd._fast_norms as _fast_norms
import sleek.autograd._gpu_lower as _gpu_lower
import sleek.autograd._kernels as _ag_ptx
import sleek.autograd._kernels._mx8 as _mx8
import sleek.quant as sq
import sleek.ssm as ssm
from sleek._aot import compile_cute_factory_aot, dsl_ptx_for
from sleek.autograd._gpu import compile_step_gpu
from sleek.quant._gemv import _mxfp8_gemv_max_regs, _nvfp4_gemv_max_regs
from sleek.ssm import (
    _conv1d_aot as _conv1d_ptx,
    _fwd,
    _gdn_cute_common as _gdn_ptx_common,
    _gdp,
    conv1d_aot_spec,
    gdn_aot_spec,
    gdp_aot_spec,
    list_ssm_aot_specs,
    precompile_ssm_kernels,
    ssd_aot_spec,
)

# ---------------------------------------------------------------------------
# 1. Public Surface & Dead-Shim / Dead-Stub Retirement Checks
# ---------------------------------------------------------------------------


def test_ssm_retired_ptx_surface_and_deleted_shims():
    """Verify all legacy ``*_ptx`` / ``list_ssm_step_ptx_specs`` exports and pure-shim modules are removed."""
    assert "torch" not in sys.modules
    assert not any(name.endswith("_ptx") for name in ssm.__all__)
    assert "list_ssm_step_ptx_specs" not in ssm.__all__
    for pub in (
        "conv1d_aot_spec",
        "ssd_aot_spec",
        "gdn_aot_spec",
        "gdp_aot_spec",
        "list_ssm_aot_specs",
        "precompile_ssm_kernels",
    ):
        assert pub in ssm.__all__
        assert hasattr(ssm, pub)

    for deleted_mod in (
        "sleek.ssm._gdn_ptx",
        "sleek.ssm._gdn_ptx_fwd",
        "sleek.ssm._gdn_ptx_bwd",
        "sleek.ssm._gdp_ptx",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(deleted_mod)


def test_autograd_dead_ptx_snippets_and_removed_emitter_stubs_deleted():
    """Verify dead ``_mx8`` raw PTX snippets and ``_removed_emitter`` stubs are pruned cleanly."""
    assert _mx8.__all__ == ["mx8_scale_buffer_bytes", "validate_mx8_width"]
    assert _mx8.mx8_scale_buffer_bytes(128, 64) == 512
    assert _mx8.validate_mx8_width(128, kernel_name="test") == 128

    for removed in (
        "emit_mx8_pad_sr_only",
        "emit_mx8_partial_prologue",
        "emit_mx8_quant_and_store_from_u",
        "emit_mx8_row_scale_base",
        "emit_mx8_step_bf16_offset",
        "emit_pack_16_pair",
        "emit_unpack_16_pair",
        "_seq_raw_copy_or_cvt",
    ):
        assert not hasattr(_ag_ptx, removed), f"sleek.autograd._kernels still exposes {removed}"
        assert removed not in _ag_ptx.__all__, f"{removed} still in sleek.autograd._kernels.__all__"

    assert not hasattr(_gpu_lower, "_seq_raw_copy_or_cvt")
    assert "_seq_raw_copy_or_cvt" not in _gpu_lower.__all__

    for mod_name in (
        "sleek.autograd._kernels._gated_act",
        "sleek.autograd._kernels._gelu",
        "sleek.autograd._kernels._rmsnorm",
        "sleek.autograd._kernels._layernorm",
        "sleek.autograd._kernels._misc",
    ):
        mod = importlib.import_module(mod_name)
        assert not hasattr(mod, "_removed_emitter"), f"{mod_name} still defines _removed_emitter"

    assert not hasattr(_fast_norms, "_emit_gelu_tanh_fwd_op")
    assert not hasattr(_fast_norms, "_emit_fwd_load_block")
    assert not hasattr(_fast_norms, "_emit_ln_bwd_store")


# ---------------------------------------------------------------------------
# 2. SSM Typed AOT Spec Builders, Families, Pre-Hopper PDL Gating & 1:1 Cache Parity
# ---------------------------------------------------------------------------


def test_list_ssm_aot_specs_families_dedup_and_prehopper_pdl_gating(tmp_path):
    """Verify ``list_ssm_aot_specs`` families, deduplication, cache_dir, and pre-Hopper PDL gating."""
    cdir = tmp_path / "ssm_aot"
    by_fam = {
        fam: list_ssm_aot_specs("sm_120a", pdl=True, families=(fam,), cache_dir=cdir)
        for fam in ("step", "conv1d", "ssd", "gdn", "gdp")
    }
    for fam, specs in by_fam.items():
        assert len(specs) > 0, fam
        for sp in specs:
            assert sp["target"] == "sm_120a"
            assert sp["allow_spill"] is False
            assert sp["cache_dir"] == str(cdir)
            assert Path(sp["mod_file"]).is_file()
            assert sp["factory_kwargs"].get("pdl") is True

    all_specs = list_ssm_aot_specs("sm_120a", pdl=True, families=("all",), cache_dir=cdir)
    all_str = list_ssm_aot_specs("sm_120a", pdl=True, families="all", cache_dir=cdir)
    assert all_specs == all_str
    # Deduplication removes shared step/tri_inv specs across families
    assert len(all_specs) < sum(len(v) for v in by_fam.values())
    assert len(all_specs) >= max(len(v) for v in by_fam.values())

    # Pre-Hopper targets (sm_89 / sm_80) MUST gate pdl=False everywhere
    for pre_hopper in ("sm_89", "sm_80"):
        for sp in list_ssm_aot_specs(pre_hopper, pdl=True, families=("all",)):
            assert sp["factory_kwargs"].get("pdl") is False, (pre_hopper, sp["name"])
        assert conv1d_aot_spec("fwd", pre_hopper, pdl=True)["factory_kwargs"]["pdl"] is False
        assert ssd_aot_spec("chunk_cumsum", pre_hopper, pdl=True)["factory_kwargs"]["pdl"] is False
        assert gdn_aot_spec("tri_inv", pre_hopper, pdl=True)["factory_kwargs"]["pdl"] is False
        assert gdp_aot_spec("gates", pre_hopper, pdl=True)["factory_kwargs"]["pdl"] is False
        assert (
            _gdn_ptx_common._chunk_cumsum_aot_spec(
                pre_hopper, C=64, nh=1, g_dt="float32", b_dt="float32", has_doc_id=False, pad_resets_state=False, pdl=True
            )["factory_kwargs"]["pdl"]
            is False
        )

    with pytest.raises(ValueError, match="unknown family"):
        list_ssm_aot_specs("sm_120a", families=("bogus",))
    with pytest.raises(ValueError, match="non-empty"):
        list_ssm_aot_specs("sm_120a", families=())


def test_typed_ssm_aot_spec_builders_invariants_and_errors():
    """Verify exact runtime invariants on ``tri_inv`` ``max_regs`` and GDN vs GDP ``pad_resets_state``."""
    # tri_inv max_regs: 32 for C=32, 48 for C=64 (matches runtime 1:1)
    assert gdn_aot_spec("tri_inv", "sm_120a", chunk_size=32)["max_regs"] == 32
    assert gdn_aot_spec("tri_inv", "sm_120a", chunk_size=64)["max_regs"] == 48
    assert gdp_aot_spec("tri_inv", "sm_120a", chunk_size=32)["max_regs"] == 32
    assert gdp_aot_spec("tri_inv", "sm_120a", chunk_size=64)["max_regs"] == 48

    # GDN sets pad_resets_state=bool(has_doc_id), GDP always sets pad_resets_state=False
    for kind, extra in (
        ("chunk_cumsum", {}),
        ("chunk_a", {"d_k": 64}),
        ("chunk_tx", {"dim": 64, "mode": "u"}),
        ("state_recurrence", {"d_k": 64, "d_v": 64}),
        ("chunk_output", {"d_k": 64, "d_v": 64}),
        ("bwd_du_intra", {"d_k": 64, "d_v": 64}),
        ("bwd_state_recurrence", {"d_k": 64, "d_v": 64}),
        ("bwd_dm_da", {"d_v": 64}),
        ("bwd_dq", {"d_k": 64, "d_v": 64}),
        ("bwd_dk", {"d_k": 64, "d_v": 64}),
        ("bwd_dg_dbeta", {"d_k": 64, "d_v": 64}),
    ):
        assert gdn_aot_spec(kind, "sm_120a", has_doc_id=True, **extra)["factory_kwargs"]["pad_resets_state"] is True
        assert gdn_aot_spec(kind, "sm_120a", has_doc_id=False, **extra)["factory_kwargs"]["pad_resets_state"] is False
        assert gdp_aot_spec(kind, "sm_120a", has_doc_id=True, **extra)["factory_kwargs"]["pad_resets_state"] is False
        assert gdp_aot_spec(kind, "sm_120a", has_doc_id=False, **extra)["factory_kwargs"]["pad_resets_state"] is False

    # Unknown kind rejection on all 4 builders
    for builder in (conv1d_aot_spec, ssd_aot_spec, gdn_aot_spec, gdp_aot_spec):
        with pytest.raises(ValueError, match="unknown kind"):
            builder("not_a_kind", "sm_120a")

    # HIGH-2: Non-string target (e.g. None) must raise TypeError, never stringify to "None"
    with pytest.raises(TypeError, match="target"):
        conv1d_aot_spec("fwd", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="target"):
        ssd_aot_spec("state_passing", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="target"):
        gdn_aot_spec("tri_inv", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="target"):
        gdp_aot_spec("gates", None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="target"):
        list_ssm_aot_specs(None)  # type: ignore[arg-type]

    # MINOR-2: Internal-only kwargs rejected cleanly on conv1d_aot_spec / ssd_aot_spec
    with pytest.raises(TypeError, match="fn_name"):
        conv1d_aot_spec("fwd", "sm_120a", fn_name="bogus")
    with pytest.raises(TypeError, match="allow_f16"):
        conv1d_aot_spec("fwd", "sm_120a", allow_f16=False)
    with pytest.raises(TypeError, match="fn_name"):
        ssd_aot_spec("chunk_cumsum", "sm_120a", fn_name="bogus")
    with pytest.raises(TypeError, match="is_db"):
        ssd_aot_spec("bwd_dc", "sm_120a", is_db=True)


@pytest.mark.compile
def test_precompile_ssm_kernels_cache_dir_and_offline_runtime_parity(tmp_path, monkeypatch):
    """Verify ``precompile_ssm_kernels`` honors ``cache_dir``/``max_workers`` and matches runtime cache keys 1:1."""
    # 1. Explicit cache_dir test (including MEDIUM-1 override when spec dict has "cache_dir": None)
    explicit_dir = tmp_path / "explicit_aot"
    explicit_dir.mkdir()
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)
    sp_none_cd = {**ssd_aot_spec("state_passing", "sm_120a", pdl=True), "cache_dir": None}
    arts_exp = precompile_ssm_kernels(
        specs=[
            conv1d_aot_spec("copy_col_slice", "sm_120a", dtype="bfloat16", pdl=True),
            sp_none_cd,
        ],
        cache_dir=explicit_dir,
        max_workers=2,
    )
    assert len(arts_exp) == 2
    for art in arts_exp:
        assert Path(art.so_path).is_relative_to(explicit_dir)
        assert art.stack_bytes is not None and art.stack_bytes == 0

    # 2. Isolated SLEEK_HOME -> precompile public specs -> strict SLEEK_AOT_OFFLINE=1 runtime hit!
    sleek_home = tmp_path / "sleek_home"
    sleek_home.mkdir()
    monkeypatch.setenv("SLEEK_HOME", str(sleek_home))
    specs = [
        conv1d_aot_spec("fwd", "sm_120a", kernel_size=4, dtype="bfloat16", has_bias=False, silu=True, has_doc_id=False, vec2=True, pdl=True),
        ssd_aot_spec("chunk_cumsum", "sm_120a", chunk_size=64, dt_dtype="float32", has_dt_bias=False, dt_softplus=False, has_dt_limit=False, has_doc_id=False, pdl=True),
        gdn_aot_spec("tri_inv", "sm_120a", chunk_size=32, pdl=True),
        gdn_aot_spec("chunk_cumsum", "sm_120a", chunk_size=64, has_doc_id=True, pdl=True),
        gdp_aot_spec("chunk_cumsum", "sm_120a", chunk_size=64, n_h=3, has_doc_id=True, pdl=True),
        gdp_aot_spec("step", "sm_120a", d_k=64, d_v=32, n_h=3, commit_state=False, pdl=True),
    ]
    arts = precompile_ssm_kernels(specs=specs, max_workers=4)
    assert len(arts) == len(specs)
    assert all(a.stack_bytes is not None and a.stack_bytes == 0 for a in arts)

    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    # Every internal runtime compiler must hit the exact cached .so without compiling!
    tgt_c, qual_c, kw_c, ename_c = _conv1d_ptx._fwd_aot_spec(
        "sm_120a", kernel_size=4, dtype="bfloat16", has_bias=False, silu=True, has_doc_id=False, vec2=True, pdl=True
    )
    a_c1d = _conv1d_ptx._compile_conv1d_aot(qual_c, factory_kwargs=kw_c, target=tgt_c, name=ename_c)
    assert a_c1d.so_path == arts[0].so_path

    tgt_s, ename_s, fk_s, _ = _fwd._cumsum_spec(
        "sm_120a", chunk_size=64, dt_dtype="float32", has_dt_bias=False, dt_softplus=False, has_dt_limit=False, has_doc_id=False, pdl=True
    )
    a_ssd = compile_cute_factory_aot(
        _fwd._SSD_CUTE_MOD,
        "make_ssd_chunk_cumsum_kernel",
        factory_kwargs=fk_s,
        target=tgt_s,
        name=ename_s,
        allow_spill=False,
        mod_file=_fwd._SSD_CUTE_FILE,
    )
    assert a_ssd.so_path == arts[1].so_path

    a_tri = _gdn_ptx_common._compile_tri_inv_aot("sm_120a", C=32, pdl=True)
    assert a_tri.so_path == arts[2].so_path

    a_gdn = _gdn_ptx_common._compile_chunk_cumsum_aot(
        "sm_120a", C=64, nh=1, g_dt="float32", b_dt="float32", has_doc_id=True, pad_resets_state=True, pdl=True
    )
    assert a_gdn.so_path == arts[3].so_path

    a_gdp = _gdn_ptx_common._compile_chunk_cumsum_aot(
        "sm_120a", C=64, nh=3, g_dt="float32", b_dt="float32", has_doc_id=True, pad_resets_state=False, pdl=True
    )
    assert a_gdp.so_path == arts[4].so_path

    a_step = _gdn_ptx_common._compile_delta_step_aot(
        "sm_120a",
        DK=64,
        DV=32,
        nh=3,
        io_dt="bfloat16",
        g_dt="float32",
        b_dt="float32",
        commit_state=False,
        fused_gates=False,
        gate_param_dt="float32",
        gated_norm=False,
        norm_before_gate=False,
        norm_w_dt="bfloat16",
        pdl=True,
    )
    assert a_step.so_path == arts[5].so_path


# ---------------------------------------------------------------------------
# 3. Part.2: Autograd Lowerers Precompile Directly via CuTe AOT (Zero Double-Compile)
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_autograd_ssm_and_seq_lowerers_precompile_direct_aot_offline(tmp_path, monkeypatch):
    """Verify ``_lower/ssm.py`` and ``_lower/seq.py`` warm Layer-2 CuTe AOT directly without redundant ptxas."""
    sleek_home = tmp_path / "sleek_home"
    sleek_home.mkdir()
    ptx_cache = tmp_path / "ptx_cache"
    ptx_cache.mkdir()
    monkeypatch.setenv("SLEEK_HOME", str(sleek_home))
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)
    monkeypatch.setenv("SLEEK_PTX_CUBIN_CACHE", str(ptx_cache))
    monkeypatch.delenv("SLEEK_PTX_OFFLINE", raising=False)

    # Combined conv1d + gated_ema_scan + gather_rows + segment_broadcast step
    def fn(x, w, p, idx, seg_src, seg_ids, seg_starts, seg_ends):
        c = ag.causal_conv1d(x, w, silu=True)
        e = ag.gated_ema_scan(c, p)
        g = ag.gather_rows(e, idx)
        sb = ag.segment_broadcast(seg_src, seg_ids, seg_starts, seg_ends)
        return ag.add(ag.mean_all(g), ag.mean_all(sb))

    step = ag.value_and_grad(
        fn,
        specs={
            "x": ((2, 16, 32), "bfloat16"),
            "w": ((32, 4), "bfloat16"),
            "p": ((2, 16), "float32"),
            "idx": ((2, 8), "int32"),
            "seg_src": ((2, 4, 32), "bfloat16"),
            "seg_ids": ((2, 16), "int32"),
            "seg_starts": ((2, 4), "int32"),
            "seg_ends": ((2, 4), "int32"),
        },
        argnums=(0, 1, 2, 4),
        name="track2_2_ssm_seq_precompile",
    )
    step.precompile("sm_120a", micro_steps=1, allow_spill=False, enable_pdl=True)

    # Confirm strict offline AOT cache hits for both SSM (conv1d) and seq (EMA + gather + segment)
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    monkeypatch.setenv("SLEEK_PTX_OFFLINE", "1")
    from sleek.algorithms import _ema, _segment

    # 1. Re-running compile_step_gpu(..., precompile_only=True) in strict offline mode must succeed 100% from AOT cache!
    compile_step_gpu(step, target="sm_120a", precompile_only=True, enable_pdl=True)

    # 2. Direct runtime AOT compiler calls must also hit the exact cached .so files!
    sg_specs = step.step_graph.specs
    dw_dt = sg_specs["d_w"].dtype
    dh_dt = "float32"
    dx_dt = sg_specs["d_x"].dtype
    seg_out_dt = sg_specs["d_seg_src"].dtype
    arts_c1d = precompile_ssm_kernels(
        specs=[
            conv1d_aot_spec("fwd", "sm_120a", kernel_size=4, dtype="bfloat16", weight_dtype="bfloat16", has_bias=False, silu=True, has_doc_id=False, vec2=True),
            conv1d_aot_spec("bwd_fused", "sm_120a", kernel_size=4, dtype="bfloat16", weight_dtype="bfloat16", has_bias=False, silu=True, has_doc_id=False, vec2=True),
            conv1d_aot_spec("bwd_reduce", "sm_120a", kernel_size=4, has_bias=False, dw_dtype=dw_dt, dbias_dtype="float32"),
        ]
    )
    assert all(a.stack_bytes is not None and a.stack_bytes == 0 for a in arts_c1d)
    for art_seq in (
        _ema._compile_scan_fwd_aot("sm_120a", x_dtype="bfloat16", p_dtype="float32", out_dtype="bfloat16", scalar_p=True, tile_d=_ema._ema_fwd_tile_width()),
        _ema._compile_scan_bwd_aot("sm_120a", x_dtype="bfloat16", p_dtype="float32", h_dtype="bfloat16", dh_dtype=dh_dt, dx_dtype=dx_dt, dp_dtype="float32", scalar_p=True, tile_d=_ema._ema_bwd_tile_width(True)),
        _ema._compile_dp_reduce_aot("sm_120a", out_dtype="float32"),
        _segment._compile_gather_batched_aot("sm_120a", dtype="bfloat16"),
        _segment._compile_scatter_batched_aot("sm_120a", dtype=dh_dt, accumulate=False),
        _segment._compile_segment_broadcast_aot("sm_120a", dtype="bfloat16"),
        _segment._compile_segment_reduce_add_aot("sm_120a", dtype=dh_dt, out_dtype=seg_out_dt),
    ):
        assert art_seq.stack_bytes is not None and art_seq.stack_bytes == 0


def test_autograd_all_7_ssm_and_seq_lowerers_zero_ptxas_both_modes(monkeypatch):
    """MEDIUM-2: Exercise BOTH ``compile_queue=_CompileQueue()`` AND ``compile_queue=None, precompile_only=True``
    across all 4 SSM + 3 Seq AOT lowerers with mocks, asserting 0 ``ptxas`` calls in both modes."""
    import sleek.algorithms._ema as _ema
    import sleek.algorithms._segment as _segment
    import sleek.autograd._lower.seq as _lower_seq
    import sleek.autograd._lower.ssm as _lower_ssm
    import sleek.ptx as _ptx
    from sleek.autograd._gdn_ops import gated_deltanet_chunk_scan
    from sleek.autograd._gdp_ops import gated_deltaproduct_chunk_scan
    from sleek.autograd._gpu_kernels import _KernelCache
    from sleek.autograd._lower._common import _CompileQueue, _GpuLowerState

    ptxas_calls: list[str] = []
    aot_calls: list[str] = []

    def _forbid_ptxas(*args, **kwargs):
        ptxas_calls.append("ptxas")
        raise AssertionError("Redundant ptxas compilation invoked by SSM/Seq AOT lowerer!")

    monkeypatch.setattr(_ptx, "compile_ptx_to_cubin", _forbid_ptxas)
    monkeypatch.setattr(_ptx, "compile_ptx_batch", _forbid_ptxas)
    monkeypatch.setattr(_lower_seq, "compile_ptx_to_cubin", _forbid_ptxas)
    monkeypatch.setattr(_lower_ssm, "_make_cast_2d", lambda *a, **kw: (lambda **k: None))
    monkeypatch.setattr(_lower_seq, "_make_cast_2d", lambda *a, **kw: (lambda **k: None))

    def _mock_compile_factory(mod_name, qualname, **kw):
        aot_calls.append(f"{mod_name}:{qualname}")
        return types.SimpleNamespace(stack_bytes=0)

    def _mock_precompile_factories(specs, **kw):
        for sp in specs:
            aot_calls.append(f"{sp['mod_name']}:{sp['qualname']}")
        return [types.SimpleNamespace(stack_bytes=0) for _ in specs]

    monkeypatch.setattr(_lower_ssm, "compile_cute_factory_aot", _mock_compile_factory)
    monkeypatch.setattr(_lower_ssm, "precompile_cute_factories", _mock_precompile_factories)
    for fn_name in ("_compile_scan_fwd_aot", "_compile_scan_bwd_aot", "_compile_dp_reduce_aot"):
        monkeypatch.setattr(_ema, fn_name, lambda *a, _n=fn_name, **kw: (aot_calls.append(f"_ema:{_n}"), types.SimpleNamespace(stack_bytes=0))[1])
    for fn_name in (
        "_compile_gather_batched_aot",
        "_compile_scatter_batched_aot",
        "_compile_segment_broadcast_aot",
        "_compile_segment_reduce_add_aot",
    ):
        monkeypatch.setattr(_segment, fn_name, lambda *a, _n=fn_name, **kw: (aot_calls.append(f"_segment:{_n}"), types.SimpleNamespace(stack_bytes=0))[1])

    # Build minimal steps covering all 4 SSM ops and all 3 Seq AOT ops
    steps_and_lowerers = [
        (
            "mamba2_ssd_chunk_scan",
            _lower_ssm._lower_mamba2_ssd_chunk_scan,
            ag.value_and_grad(
                lambda x, dt, A, B_s, C_s, D, z: ag.mean_all(
                    ag.mamba2_ssd_chunk_scan(x, dt, A, B_s, C_s, chunk_size=64, D=D, z=z)
                ),
                specs={
                    "x": ((1, 64, 2, 64), "bfloat16"),
                    "dt": ((1, 64, 2), "float32"),
                    "A": ((2,), "float32"),
                    "B_s": ((1, 64, 1, 32), "bfloat16"),
                    "C_s": ((1, 64, 1, 32), "bfloat16"),
                    "D": ((2,), "float32"),
                    "z": ((1, 64, 2, 64), "bfloat16"),
                },
                argnums=(0, 1, 2, 3, 4, 5, 6),
            ),
        ),
        (
            "causal_conv1d",
            _lower_ssm._lower_causal_conv1d,
            ag.value_and_grad(
                lambda x, w: ag.mean_all(ag.causal_conv1d(x, w, silu=True)),
                specs={"x": ((1, 16, 32), "bfloat16"), "w": ((32, 4), "bfloat16")},
                argnums=(0, 1),
            ),
        ),
        (
            "gated_deltanet_chunk_scan",
            _lower_ssm._lower_gated_deltanet_chunk_scan,
            ag.value_and_grad(
                lambda q, k, v, g, beta: ag.mean_all(gated_deltanet_chunk_scan(q, k, v, g, beta, chunk_size=64)),
                specs={
                    "q": ((1, 64, 2, 64), "bfloat16"),
                    "k": ((1, 64, 2, 64), "bfloat16"),
                    "v": ((1, 64, 2, 64), "bfloat16"),
                    "g": ((1, 64, 2), "float32"),
                    "beta": ((1, 64, 2), "float32"),
                },
                argnums=(0, 1, 2, 3, 4),
            ),
        ),
        (
            "gated_deltaproduct_chunk_scan",
            _lower_ssm._lower_gated_deltaproduct_chunk_scan,
            ag.value_and_grad(
                lambda q, k, v, g, beta: ag.mean_all(
                    gated_deltaproduct_chunk_scan(q, k, v, g, beta, n_h=2, chunk_size=64)
                ),
                specs={
                    "q": ((1, 64, 1, 64), "bfloat16"),
                    "k": ((1, 64, 2, 1, 64), "bfloat16"),
                    "v": ((1, 64, 2, 2, 32), "bfloat16"),
                    "g": ((1, 64, 2), "float32"),
                    "beta": ((1, 64, 2, 2), "float32"),
                },
                argnums=(0, 1, 2, 3, 4),
            ),
        ),
        (
            "gated_ema_scan",
            _lower_seq._lower_gated_ema_scan,
            ag.value_and_grad(
                lambda x, p: ag.mean_all(ag.gated_ema_scan(x, p)),
                specs={"x": ((1, 16, 32), "bfloat16"), "p": ((1, 16), "float32")},
                argnums=(0, 1),
            ),
        ),
        (
            "gather_rows",
            _lower_seq._lower_gather_rows,
            ag.value_and_grad(
                lambda x, idx: ag.mean_all(ag.gather_rows(x, idx)),
                specs={"x": ((1, 16, 32), "bfloat16"), "idx": ((1, 8), "int32")},
                argnums=(0,),
            ),
        ),
        (
            "segment_broadcast",
            _lower_seq._lower_segment_broadcast,
            ag.value_and_grad(
                lambda src, ids, starts, ends: ag.mean_all(ag.segment_broadcast(src, ids, starts, ends)),
                specs={
                    "src": ((1, 4, 32), "bfloat16"),
                    "ids": ((1, 16), "int32"),
                    "starts": ((1, 4), "int32"),
                    "ends": ((1, 4), "int32"),
                },
                argnums=(0,),
            ),
        ),
    ]

    for kind, lower_fn, step in steps_and_lowerers:
        meta = next(m for m in step.block_meta if m["kind"] == kind)
        for use_queue in (True, False):
            aot_calls.clear()
            q = _CompileQueue() if use_queue else None
            st = _GpuLowerState(
                sg=step.step_graph,
                cache=_KernelCache("sm_120a", False),
                device="cuda:0",
                precompile_only=True,
                enable_pdl=True,
                compile_queue=q,
            )
            lower_fn(st, meta, plan_only=False)
            if q is not None:
                assert not q.ptx_specs, f"{kind} queued raw PTX specs instead of AOT tasks!"
                assert len(q.ptx_tasks) > 0, f"{kind} queued 0 AOT tasks!"
                for thunk in q.ptx_tasks.values():
                    thunk()
            assert len(aot_calls) > 0, f"{kind} (queue={use_queue}) made 0 AOT compile calls!"
            assert not ptxas_calls, f"{kind} (queue={use_queue}) invoked ptxas!"


# ---------------------------------------------------------------------------
# 4. Wave-4 Pass-2 Polish: Per-Device ``_gdp._CACHED_SM_COUNT`` & Eager gqa=1
# ---------------------------------------------------------------------------


def test_gdp_cached_sm_count_per_device_and_eager_gqa1_populates(monkeypatch):
    """Verify ``_gdp._CACHED_SM_COUNT`` is keyed by ``dev_idx`` and populated on eager ``gqa=1`` calls."""
    assert isinstance(_gdp._CACHED_SM_COUNT, dict)
    cache: dict[int, int] = {}
    monkeypatch.setattr(_gdp, "_CACHED_SM_COUNT", cache)

    queried: list[int] = []

    def _fake_props(dev: int = 0):
        queried.append(int(dev))
        return types.SimpleNamespace(multi_processor_count=70 if dev == 0 else 132)

    monkeypatch.setattr(sleek.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sleek.cuda, "get_device_properties", _fake_props)

    assert _gdp._max_gated_norm_gqa(None, dev_idx=0) == 70
    assert _gdp._max_gated_norm_gqa(None, dev_idx=1) == 132
    assert cache == {0: 70, 1: 132}
    assert queried == [0, 1]
    # Second call hits cache without re-querying driver
    assert _gdp._max_gated_norm_gqa(None, dev_idx=0) == 70
    assert queried == [0, 1]

    # Eager gated_norm=True with gqa == 1 must populate cache[dev_idx] before capture
    cache.clear()
    queried.clear()
    launched = []

    class _FakeRunner:
        def launch(self, *args, **kwargs):
            launched.append(args)

    class _FakeTensor:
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
            return 4 if self.dtype in ("float32", "int32", "uint32") else 2

        def is_contiguous(self):
            return True

    monkeypatch.setattr(_gdp, "_check_same_cuda_device", lambda items, fn: 0)
    monkeypatch.setattr(_gdp, "_check_primary_cuda_device", lambda dev, fn: None)
    monkeypatch.setattr(_gdp, "_check_writable", lambda name, buf, fn: None)
    monkeypatch.setattr(_gdp, "_ranges_overlap", lambda a, b: False)
    monkeypatch.setattr(_gdp, "_resolve_consistent_stream", lambda ref, st: None)
    monkeypatch.setattr(_gdp, "resolve_stream_handle", lambda ref=None, stream=None: 0)
    monkeypatch.setattr(_gdp, "_bump_version", lambda t: None)
    monkeypatch.setattr(_gdp, "resolve_target", lambda t: "sm_120a")
    monkeypatch.setattr(_gdp, "_get_delta_step_launcher", lambda *a, **kw: _FakeRunner())

    B, Hk, Hv, DK, DV, nh = 1, 2, 2, 64, 64, 2  # gqa == 1
    _gdp.gated_deltaproduct_step_gated_norm(
        _FakeTensor((B, Hk, DK), "bfloat16", 0x1000),
        _FakeTensor((B, nh, Hk, DK), "bfloat16", 0x2000),
        _FakeTensor((B, nh, Hv, DV), "bfloat16", 0x3000),
        _FakeTensor((B, Hv), "bfloat16", 0x4000),
        _FakeTensor((B, nh, Hv), "bfloat16", 0x5000),
        _FakeTensor((Hv,), "float32", 0x6000),
        _FakeTensor((Hv,), "float32", 0x7000),
        _FakeTensor((B, Hv, DK, DV), "float32", 0x8000),
        _FakeTensor((B, Hv, DV), "bfloat16", 0x9000),
        _FakeTensor((Hv, DV), "bfloat16", 0xA000),
        _FakeTensor((B, Hv, DV), "bfloat16", 0xB000),
        _FakeTensor((B * Hv,), "float32", 0xC000),
        _FakeTensor((B * Hk,), "uint32", 0xD000),
        n_h=nh,
    )
    assert cache == {0: 70}
    assert len(launched) == 1


# ---------------------------------------------------------------------------
# 5. regression: ``sleek.quant`` GEMV Epilogue / Bias / Subwarp AOT Spec Coverage
# ---------------------------------------------------------------------------


def test_b27_list_quant_gemv_aot_specs_defaults_and_extended_matrix():
    """Verify regression preserves defaults, SM10x CLC v8_256b specs, subwarp/epilogue/bias rules, and max_regs."""
    # 1. Default preservation on sm_120a (non-SM10x, use_l2=False, supports_clc=False)
    def_120 = sq.list_quant_gemv_aot_specs("sm_120a")
    # 2 dequant + 3 b_tiles * 3 wpr * 2 formats = 2 + 18 = 20
    assert len(def_120) == 20
    for sp in def_120[2:]:
        fk = sp["factory_kwargs"]
        assert fk["epilogue"] == "none"
        assert fk["bias_dtype"] == "none"
        assert fk["subwarp"] == 32
        assert fk["use_clc"] is False

    # 2. Default preservation on sm_100f (SM10x: use_l2=True, supports_clc=True)
    def_100 = sq.list_quant_gemv_aot_specs("sm_100f")
    # 2 dequant + 18 base + 2 v8_256b (wpr=1,2) + 1 nvfp4 CLC + 2 mxfp8 CLC (v8_256b in False/True) = 25
    assert len(def_100) == 25
    clc_mxfp8 = [
        sp for sp in def_100
        if sp["qualname"] == "make_mxfp8_gemv_kernel" and sp["factory_kwargs"].get("use_clc")
    ]
    assert {sp["factory_kwargs"]["v8_256b"] for sp in clc_mxfp8} == {False, True}

    # 3. Extended matrix (Dory 2.0 decode shapes: epilogues + bias_dtypes + subwarps)
    ext_100 = sq.list_quant_gemv_aot_specs(
        "sm_100f",
        epilogues=("none", "relu2", "row_mul", "res_add"),
        bias_dtypes=("none", "bfloat16"),
        b_tiles=(1, 4),
        warps_per_rows=(1, 2),
        subwarps=(8, 16, 32),
    )
    # Verify (wpr > 1) ALWAYS uses subwarp == 32, while wpr == 1 covers all subwarps
    seen_pairs: set[tuple[str, str, str, int, int, int, bool, bool]] = set()
    for sp in ext_100[2:]:
        fk = sp["factory_kwargs"]
        wpr, sw, bt = fk["warps_per_row"], fk["subwarp"], fk["b_tile"]
        v8 = bool(fk.get("v8_256b", False))
        clc = bool(fk.get("use_clc", False))
        if wpr > 1:
            assert sw == 32, sp
        if v8:
            assert bt == 1 and sw == 32 and wpr in (1, 2), sp
        if clc:
            assert bt == 1 and wpr == 1 and sw == 32, sp
        # Verify max_regs matches runtime helper 1:1
        if sp["qualname"] == "make_nvfp4_modelopt_gemv_kernel":
            assert sp["max_regs"] == _nvfp4_gemv_max_regs(bt, fk["x_dtype"], wpr, sw)
        else:
            assert sp["max_regs"] == _mxfp8_gemv_max_regs(bt, fk["x_dtype"], wpr, sw, v8)
        seen_pairs.add((sp["qualname"], fk["epilogue"], fk["bias_dtype"], bt, wpr, sw, v8, clc))

    # Every (epilogue, bias_dtype) must have (wpr=1, sw=8/16/32), (wpr=2, sw=32), v8_256b, and CLC (False/True)
    for epi in ("none", "relu2", "row_mul", "res_add"):
        for b_dt in ("none", "bfloat16"):
            for sw in (8, 16, 32):
                assert ("make_nvfp4_modelopt_gemv_kernel", epi, b_dt, 1, 1, sw, False, False) in seen_pairs
                assert ("make_mxfp8_gemv_kernel", epi, b_dt, 1, 1, sw, False, False) in seen_pairs
            assert ("make_mxfp8_gemv_kernel", epi, b_dt, 1, 1, 32, True, False) in seen_pairs
            assert ("make_mxfp8_gemv_kernel", epi, b_dt, 1, 1, 32, False, True) in seen_pairs
            assert ("make_mxfp8_gemv_kernel", epi, b_dt, 1, 1, 32, True, True) in seen_pairs
            assert ("make_nvfp4_modelopt_gemv_kernel", epi, b_dt, 1, 1, 32, False, True) in seen_pairs

    # HIGH-1 regression: SM10x v8_256b=True MUST be emitted for wpr=2 even when 32 not in subwarps
    wpr2_sw8 = sq.list_quant_gemv_aot_specs("sm_100f", b_tiles=(1,), warps_per_rows=(2,), subwarps=(8,))
    v8_wpr2 = [
        sp for sp in wpr2_sw8
        if sp["qualname"] == "make_mxfp8_gemv_kernel"
        and sp["factory_kwargs"].get("warps_per_row") == 2
        and sp["factory_kwargs"].get("subwarp") == 32
        and sp["factory_kwargs"].get("v8_256b") is True
        and sp["factory_kwargs"].get("use_clc") is False
    ]
    assert len(v8_wpr2) == 1
    assert not any(sp["factory_kwargs"].get("use_clc") for sp in wpr2_sw8[2:])

    # Invalid arguments raise ValueError
    with pytest.raises(ValueError):
        sq.list_quant_gemv_aot_specs("sm_120a", epilogues=("bad_epi",))
    with pytest.raises(ValueError):
        sq.list_quant_gemv_aot_specs("sm_120a", bias_dtypes=("int32",))
    with pytest.raises(ValueError):
        sq.list_quant_gemv_aot_specs("sm_120a", subwarps=(4,))
    with pytest.raises(ValueError):
        sq.list_quant_gemv_aot_specs("sm_120a", b_tiles=(2,))
    with pytest.raises(ValueError):
        sq.list_quant_gemv_aot_specs("sm_120a", warps_per_rows=(8,))

    # HIGH-2: bool / float truncation and bare strings rejected with TypeError
    from sleek.quant._gemv import _validate_gemv_args

    for kw in (
        {"b_tiles": (True,)},
        {"b_tiles": (1.5,)},
        {"warps_per_rows": (True,)},
        {"subwarps": (8.5,)},
        {"epilogues": "relu2"},
        {"bias_dtypes": "bfloat16"},
    ):
        with pytest.raises(TypeError):
            sq.list_quant_gemv_aot_specs("sm_120a", **kw)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _validate_gemv_args("test", "sm_120a", "bfloat16", "none", True, "none", 1, 32, False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _validate_gemv_args("test", "sm_120a", "bfloat16", "none", 1, "none", 1.5, 32, False)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        _validate_gemv_args("test", "sm_120a", "bfloat16", "none", 1, "none", 1, 8.5, False)  # type: ignore[arg-type]


@pytest.mark.compile
def test_b27_precompile_quant_kernels_offline_hit_fused_epilogue_subwarp_bias(tmp_path, monkeypatch):
    """Verify ``precompile_quant_kernels`` forwards regression GEMV kwargs and warms ``SLEEK_AOT_OFFLINE=1`` hits."""
    sleek_home = tmp_path / "sleek_home"
    sleek_home.mkdir()
    monkeypatch.setenv("SLEEK_HOME", str(sleek_home))
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)

    arts = sq.precompile_quant_kernels(
        "sm_120a",
        include_gemm=False,
        include_multi_linear=False,
        include_w4a16=False,
        gemv_epilogues=("row_mul", "res_add"),
        gemv_bias_dtypes=("bfloat16",),
        gemv_b_tiles=(1,),
        gemv_warps_per_rows=(1,),
        gemv_subwarps=(8,),
        max_workers=4,
    )
    # 2 dequant + 2 epilogues * 2 formats = 6
    assert len(arts) == 6
    for art in arts:
        assert art.stack_bytes is not None and art.stack_bytes == 0
        assert ".target sm_120a" in dsl_ptx_for(art)

    # Strict offline hit via runtime spec matching
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    from sleek.quant._common import _quant_gemv_tags
    from sleek.quant._gemv import _CUTE_GEMV_FILE, _CUTE_GEMV_MOD

    for epi in ("row_mul", "res_add"):
        art_hit = compile_cute_factory_aot(
            _CUTE_GEMV_MOD,
            "make_nvfp4_modelopt_gemv_kernel",
            factory_kwargs=dict(
                x_dtype="bfloat16",
                bias_dtype="bfloat16",
                b_tile=1,
                pdl=True,
                epilogue=epi,
                warps_per_row=1,
                subwarp=8,
                use_clc=False,
                l2_256b=False,
            ),
            target="sm_120a",
            name=f"sleek_nvfp4_modelopt_gemv_bfloat16_bbfloat16_bt1{_quant_gemv_tags(epi, 1, 8, True)}",
            max_regs=_nvfp4_gemv_max_regs(1, "bfloat16", 1, 8),
            allow_spill=False,
            mod_file=_CUTE_GEMV_FILE,
        )
        assert art_hit.stack_bytes is not None and art_hit.stack_bytes == 0
