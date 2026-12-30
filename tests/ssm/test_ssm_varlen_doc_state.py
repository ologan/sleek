# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU, compile/PTX/spill, and GPU parity/CUDAGraph tests for varlen SSM doc-state primitives."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import sleek
import sleek_ptx
from sleek._aot import dsl_ptx_for
from sleek.ptx import compile_ptx_to_cubin
from sleek.ssm import (
    GDPWorkspace,
    causal_conv1d,
    causal_conv1d_extract_state,
    causal_conv1d_reference_f64,
    conv1d_aot_spec,
    gated_deltaproduct_chunk_scan,
    gdp_aot_spec,
    list_ssm_aot_specs,
)
from sleek.ssm._gdn_cute_common import _chunk_cumsum_aot_spec, _state_rec_aot_spec


class _FakeCudaTensor:
    """Minimal CPU stub mimicking a contiguous CUDA tensor for pure-CPU host-guard tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str,
        *,
        ptr: int = 0x100000,
        device: str = "cuda:0",
        readonly: bool = False,
        host_arr: np.ndarray | None = None,
    ) -> None:
        self.shape = tuple(int(v) for v in shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.device = device
        self.is_cuda = device.startswith("cuda")
        self._ro = bool(readonly)
        self._host_arr = host_arr

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        out = 1
        for d in self.shape:
            out *= d
        return out

    def element_size(self) -> int:
        return 4 if self.dtype in ("float32", "int32") else 2

    def is_contiguous(self) -> bool:
        return True

    def cpu(self):
        if self._host_arr is None:
            raise RuntimeError("no host_arr attached")
        arr = self._host_arr

        class _HostView:
            def numpy(self) -> np.ndarray:
                return arr

        return _HostView()


# ---------------------------------------------------------------------------
# 1. Pure-CPU Reference, Spec Versioning & Host Guard Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("use_slot_map", [False, True])
@pytest.mark.parametrize("silu", [False, True])
def test_conv1d_ref_f64_varlen_doc_state_matches_per_doc(K: int, use_slot_map: bool, silu: bool):
    """Varlen causal_conv1d_reference_f64 matches sequential per-doc runs (incl. doc_len < K-1 & unused slots)."""
    rng = np.random.default_rng(7100 + K * 31 + int(use_slot_map) * 7 + int(silu))
    B, T, D = 2, 11, 6
    num_slots = 6
    # Row 0: doc 0 (len 1 < K-1), pad, doc 1 (len 2 < K-1), doc 2 (len 5)
    # Row 1: pad, doc 3 (len 4), doc 4 (len 1), pad
    doc_id = np.array(
        [
            [0, -1, 1, 1, 2, 2, 2, 2, 2, -1, -1],
            [-1, 3, 3, 3, 3, -1, 4, -1, -1, -1, -1],
        ],
        dtype=np.int32,
    )
    doc_slot_ids = np.array([5, 2, 0, 4, 1], dtype=np.int32) if use_slot_map else None
    x = rng.standard_normal((B, T, D))
    w = rng.standard_normal((D, K))
    b = rng.standard_normal((D,))
    st_in = rng.standard_normal((num_slots, K - 1, D))

    y_var, st_out = causal_conv1d_reference_f64(
        x,
        w,
        b,
        silu=silu,
        doc_id=doc_id,
        doc_slot_ids=doc_slot_ids,
        conv_state_in=st_in,
        return_final_state=True,
    )

    y_exp = np.zeros_like(x)
    st_exp = st_in.copy()
    for b_i in range(B):
        t = 0
        while t < T:
            d_val = int(doc_id[b_i, t])
            if d_val < 0:
                t += 1
                continue
            t0 = t
            while t + 1 < T and int(doc_id[b_i, t + 1]) == d_val:
                t += 1
            t1 = t
            slot = int(doc_slot_ids[d_val]) if doc_slot_ids is not None else d_val
            yd, sd = causal_conv1d_reference_f64(
                x[b_i : b_i + 1, t0 : t1 + 1, :],
                w,
                b,
                silu=silu,
                conv_state_in=st_in[slot : slot + 1],
                return_final_state=True,
            )
            y_exp[b_i, t0 : t1 + 1, :] = yd[0]
            st_exp[slot] = sd[0]
            t += 1

    np.testing.assert_allclose(y_var, y_exp, rtol=0.0, atol=1e-13)
    np.testing.assert_allclose(st_out, st_exp, rtol=0.0, atol=1e-13)
    # Unused slot 3 (when slot_map=True) or slot 5 (when slot_map=False) must remain untouched.
    unused = 3 if use_slot_map else 5
    np.testing.assert_array_equal(st_out[unused], st_in[unused])


def test_varlen_ssm_aot_specs_versioning_and_registry(tmp_path: Path):
    """Default ABI/export names remain unchanged; new varlen flags add explicit versioned suffixes."""
    cdir = tmp_path / "ssm_v2"
    # Default GDP specs must NOT carry any new suffixes or keys.
    cs_def = gdp_aot_spec("chunk_cumsum", "sm_120a", has_doc_id=True)
    assert "_ksg" not in cs_def["name"]
    assert "keep_start_gate" not in cs_def["factory_kwargs"]

    cs_ksg = gdp_aot_spec("chunk_cumsum", "sm_120a", has_doc_id=True, keep_start_gate=True)
    assert "_ksg" in cs_ksg["name"]
    assert cs_ksg["factory_kwargs"]["keep_start_gate"] is True
    assert cs_ksg["name"] != cs_def["name"]

    sr_def = gdp_aot_spec("state_recurrence", "sm_120a", has_doc_id=True)
    for tag in ("_slots", "_doc_state", "_sbf16"):
        assert tag not in sr_def["name"]
    for key in ("has_slot_ids", "doc_state", "state_dtype"):
        assert key not in sr_def["factory_kwargs"]

    sr_slots = gdp_aot_spec("state_recurrence", "sm_120a", has_doc_id=True, has_slot_ids=True)
    sr_ds = gdp_aot_spec("state_recurrence", "sm_120a", has_doc_id=True, doc_state=True)
    sr_ds_slots = gdp_aot_spec(
        "state_recurrence", "sm_120a", has_doc_id=True, doc_state=True, has_slot_ids=True
    )
    sr_bf16 = gdp_aot_spec(
        "state_recurrence", "sm_120a", has_doc_id=True, doc_state=True, state_dtype="bfloat16"
    )
    assert "_slots" in sr_slots["name"] and "_doc_state" not in sr_slots["name"]
    assert "_doc_state" in sr_ds["name"] and "_slots" not in sr_ds["name"]
    assert "_doc_state_slots" in sr_ds_slots["name"]
    assert "_sbf16_doc_state" in sr_bf16["name"]
    assert len({sr_def["name"], sr_slots["name"], sr_ds["name"], sr_ds_slots["name"], sr_bf16["name"]}) == 5

    # Incompatible flag combinations fail loud
    with pytest.raises(ValueError, match="keep_start_gate"):
        _chunk_cumsum_aot_spec(
            "sm_120a",
            C=64,
            nh=1,
            g_dt="float32",
            b_dt="float32",
            has_doc_id=True,
            pad_resets_state=True,
            pdl=True,
            keep_start_gate=True,
        )
    with pytest.raises(ValueError, match="doc_state"):
        _state_rec_aot_spec(
            "sm_120a",
            C=64,
            DK=64,
            DV=32,
            nh=3,
            io_dt="bfloat16",
            has_doc_id=False,
            pad_resets_state=False,
            pdl=True,
            doc_state=True,
        )

    # list_ssm_aot_specs includes all new varlen specs with required metadata and pre-Hopper PDL=False
    conv_specs = list_ssm_aot_specs("sm_120a", pdl=True, families=("conv1d",), cache_dir=cdir)
    conv_names = {sp["name"] for sp in conv_specs}
    assert conv1d_aot_spec("fwd", "sm_120a", has_doc_id=True, has_state_in=True, dtype="bfloat16", vec2=False)["name"] in conv_names
    assert conv1d_aot_spec("fwd", "sm_120a", has_doc_id=True, has_state_in=True, dtype="bfloat16", vec2=True)["name"] in conv_names
    assert conv1d_aot_spec("extract_state", "sm_120a", dtype="bfloat16", has_doc_id=True, has_state_in=False)["name"] in conv_names
    assert conv1d_aot_spec("extract_state", "sm_120a", dtype="bfloat16", has_doc_id=True, has_state_in=True)["name"] in conv_names

    gdp_specs = list_ssm_aot_specs("sm_120a", pdl=True, families=("gdp",), cache_dir=cdir)
    gdp_names = {sp["name"] for sp in gdp_specs}
    assert cs_ksg["name"] in gdp_names
    assert sr_slots["name"] in gdp_names
    assert sr_ds["name"] in gdp_names
    assert sr_ds_slots["name"] in gdp_names
    assert sr_bf16["name"] in gdp_names
    for sp in [*conv_specs, *gdp_specs]:
        assert Path(sp["mod_file"]).is_file()
        assert sp["allow_spill"] is False
        assert sp["cache_dir"] == str(cdir)
        assert sp["factory_kwargs"]["pdl"] is True

    for sp in list_ssm_aot_specs("sm_80", pdl=True, families=("conv1d", "gdp")):
        assert sp["factory_kwargs"]["pdl"] is False


def test_varlen_gdp_and_conv1d_extract_host_guards():
    """Verify host guards for doc_state alignment, in-place pool aliasing, state_dtype, and extract_state."""
    q = _FakeCudaTensor((1, 64, 2, 64), "bfloat16", ptr=0x100000)
    k = _FakeCudaTensor((1, 64, 3, 2, 64), "bfloat16", ptr=0x200000)
    v = _FakeCudaTensor((1, 64, 3, 2, 32), "bfloat16", ptr=0x300000)
    g = _FakeCudaTensor((1, 64, 2), "float32", ptr=0x400000)
    beta = _FakeCudaTensor((1, 64, 3, 2), "float32", ptr=0x500000)
    out = _FakeCudaTensor((1, 64, 2, 32), "bfloat16", ptr=0x600000)
    doc_unaligned = _FakeCudaTensor(
        (1, 64),
        "int32",
        ptr=0x700000,
        host_arr=np.array([[-1] + [0] * 63], dtype=np.int32),
    )
    doc_mixed_chunk = _FakeCudaTensor(
        (1, 64),
        "int32",
        ptr=0x700000,
        host_arr=np.array([[0] * 10 + [1] * 54], dtype=np.int32),
    )
    st_f32 = _FakeCudaTensor((4, 2, 64, 32), "float32", ptr=0x800000)
    st_f32_part = _FakeCudaTensor((4, 2, 64, 32), "float32", ptr=0x800010)
    st_bf16_unalign = _FakeCudaTensor((4, 2, 64, 32), "bfloat16", ptr=0x800002)

    # doc_state=True without doc_id fails loud
    with pytest.raises(ValueError, match="requires doc_id"):
        gated_deltaproduct_chunk_scan(
            q, k, v, g, beta, n_h=3, doc_state=True, initial_state=st_f32, out=out
        )
    # Chunk-alignment violations fail loud ONLY when validate_doc_alignment=True outside capture
    with pytest.raises(ValueError, match="chunk-aligned"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            g,
            beta,
            n_h=3,
            doc_id=doc_unaligned,
            doc_state=True,
            validate_doc_alignment=True,
            initial_state=st_f32,
            final_state=st_f32,
            out=out,
        )
    with pytest.raises(ValueError, match="multiple distinct"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            g,
            beta,
            n_h=3,
            doc_id=doc_mixed_chunk,
            doc_state=True,
            validate_doc_alignment=True,
            initial_state=st_f32,
            final_state=st_f32,
            out=out,
        )
    # Duplicate non-contiguous runs of the same doc_id across chunks rejected
    doc_dup_runs = _FakeCudaTensor(
        (1, 192),
        "int32",
        ptr=0x700000,
        host_arr=np.array([[0] * 64 + [-1] * 64 + [0] * 64], dtype=np.int32),
    )
    with pytest.raises(ValueError, match="duplicate"):
        gated_deltaproduct_chunk_scan(
            _FakeCudaTensor((1, 192, 2, 64), "bfloat16", ptr=0x100000),
            _FakeCudaTensor((1, 192, 3, 2, 64), "bfloat16", ptr=0x200000),
            _FakeCudaTensor((1, 192, 3, 2, 32), "bfloat16", ptr=0x300000),
            _FakeCudaTensor((1, 192, 2), "float32", ptr=0x400000),
            _FakeCudaTensor((1, 192, 3, 2), "float32", ptr=0x500000),
            n_h=3,
            doc_id=doc_dup_runs,
            doc_state=True,
            validate_doc_alignment=True,
            initial_state=st_f32,
            final_state=st_f32,
            out=_FakeCudaTensor((1, 192, 2, 32), "bfloat16", ptr=0x600000),
        )
    # g / beta alignment check (4B for float32)
    with pytest.raises(ValueError, match="g pointer"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            _FakeCudaTensor((1, 64, 2), "float32", ptr=0x400002),
            beta,
            n_h=3,
            out=out,
        )
    with pytest.raises(ValueError, match="beta pointer"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            g,
            _FakeCudaTensor((1, 64, 3, 2), "float32", ptr=0x500002),
            n_h=3,
            out=out,
        )
    # Partial overlap rejected (even when exact same-buffer initial_state is final_state is permitted)
    with pytest.raises(ValueError, match="alias or overlap"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            g,
            beta,
            n_h=3,
            doc_id=doc_unaligned,
            doc_state=True,
            initial_state=st_f32,
            final_state=st_f32_part,
            out=out,
        )
    # state_dtype="bfloat16" rejects FP32 state and 2-byte-only BF16 pointer
    with pytest.raises(TypeError, match="bfloat16"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            g,
            beta,
            n_h=3,
            doc_id=doc_unaligned,
            doc_state=True,
            state_dtype="bfloat16",
            initial_state=st_f32,
            out=out,
        )
    with pytest.raises(ValueError, match="4-byte aligned"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            g,
            beta,
            n_h=3,
            doc_id=doc_unaligned,
            doc_state=True,
            state_dtype="bfloat16",
            initial_state=st_bf16_unalign,
            out=out,
        )
    # causal_conv1d_extract_state varlen guards
    x0 = _FakeCudaTensor((1, 0, 16), "bfloat16", ptr=0x100000)
    x1 = _FakeCudaTensor((1, 4, 16), "bfloat16", ptr=0x100000)
    d0 = _FakeCudaTensor((1, 0), "int32", ptr=0x200000)
    d1 = _FakeCudaTensor((1, 4), "int32", ptr=0x200000)
    cs1 = _FakeCudaTensor((2, 3, 16), "bfloat16", ptr=0x300000)
    cs2 = _FakeCudaTensor((3, 3, 16), "bfloat16", ptr=0x400000)
    with pytest.raises(ValueError, match="seq_len"):
        causal_conv1d_extract_state(x0, cs1, doc_id=d0)
    with pytest.raises(ValueError, match="doc_slot_ids requires doc_id"):
        causal_conv1d_extract_state(x1, cs1, doc_slot_ids=_FakeCudaTensor((2,), "int32", ptr=0x500000))
    with pytest.raises(ValueError, match="num_slots"):
        causal_conv1d_extract_state(x1, cs2, conv_state_in=cs1, doc_id=d1)
    with pytest.raises(ValueError, match="determine num_slots"):
        causal_conv1d_extract_state(x1, doc_id=d1, kernel_size=4)


def test_varlen_gdp_zero_sync_default_and_torch_capture_skip(monkeypatch: pytest.MonkeyPatch):
    """Default doc_state=True performs zero D2H/sync; opt-in skips during PyTorch stream capture."""
    import sys
    import types

    from sleek.ssm import _gdp

    cpu_calls = 0

    class _NoSyncDoc(_FakeCudaTensor):
        def cpu(self):
            nonlocal cpu_calls
            cpu_calls += 1
            raise AssertionError("doc_id.cpu() must NOT be called")

    q = _FakeCudaTensor((1, 64, 2, 64), "bfloat16", ptr=0x100000)
    k = _FakeCudaTensor((1, 64, 3, 2, 64), "bfloat16", ptr=0x200000)
    v = _FakeCudaTensor((1, 64, 3, 2, 32), "bfloat16", ptr=0x300000)
    g = _FakeCudaTensor((1, 64, 2), "float32", ptr=0x400000)
    beta = _FakeCudaTensor((1, 64, 3, 2), "float32", ptr=0x500000)
    out = _FakeCudaTensor((1, 64, 2, 32), "bfloat16", ptr=0x600000)
    doc = _NoSyncDoc((1, 64), "int32", ptr=0x700000)
    st = _FakeCudaTensor((4, 2, 64, 32), "float32", ptr=0x800000)
    ws = GDPWorkspace(
        batch_size=1,
        seq_len=64,
        nheads_v=2,
        d_k=64,
        d_v=32,
        n_h=3,
        chunk_size=64,
        io_dtype="bfloat16",
        g_cumsum=_FakeCudaTensor((1, 3, 2, 64), "float32", ptr=0x900000),
        beta_eff=_FakeCudaTensor((1, 3, 2, 64), "float32", ptr=0xA00000),
        t_mat=_FakeCudaTensor((1, 3, 2, 64, 64), "float32", ptr=0xB00000),
        w_mat=_FakeCudaTensor((1, 3, 2, 64, 64), "bfloat16", ptr=0xC00000),
        u_corr=_FakeCudaTensor((1, 3, 2, 64, 32), "bfloat16", ptr=0xD00000),
        h_states=_FakeCudaTensor((1, 3, 2, 64, 32), "float32", ptr=0xE00000),
    )

    class _NoopLauncher:
        def launch(self, *args, **kwargs):
            return None

    monkeypatch.setattr(_gdp, "resolve_target", lambda t: "sm_120a")
    monkeypatch.setattr(_gdp, "resolve_stream_handle", lambda **kw: 0)
    monkeypatch.setattr(_gdp, "_resolve_consistent_stream", lambda r, s: None)
    monkeypatch.setattr(_gdp, "_resolve_gdp_fwd_intermediates_launchers", lambda *a, **kw: (_NoopLauncher(),) * 6)
    monkeypatch.setattr(_gdp, "_get_chunk_out_launcher", lambda *a, **kw: _NoopLauncher())
    monkeypatch.setattr(_gdp, "_bump_version", lambda buf: None)

    # Default validate_doc_alignment=False: zero .cpu() / .synchronize() calls
    gated_deltaproduct_chunk_scan(
        q, k, v, g, beta, n_h=3, doc_id=doc, doc_state=True, initial_state=st, final_state=st, workspace=ws, out=out
    )
    assert cpu_calls == 0

    # Even with validate_doc_alignment=True, mocked PyTorch stream capture skips D2H cleanly
    # (also check uninitialized/unavailable PyTorch CUDA does not invoke is_current_stream_capturing).
    fake_torch_uninit = types.ModuleType("torch")
    fake_torch_uninit.cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        is_available=lambda: True,
        is_current_stream_capturing=lambda: (_ for _ in ()).throw(AssertionError("must not call")),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_uninit)
    with pytest.raises(RuntimeError, match="no host_arr attached"):
        gated_deltaproduct_chunk_scan(
            q,
            k,
            v,
            g,
            beta,
            n_h=3,
            doc_id=_FakeCudaTensor((1, 64), "int32", ptr=0x700000),
            doc_state=True,
            validate_doc_alignment=True,
            initial_state=st,
            final_state=st,
            workspace=ws,
            out=out,
        )

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(
        is_initialized=lambda: True,
        is_available=lambda: True,
        is_current_stream_capturing=lambda: True,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    gated_deltaproduct_chunk_scan(
        q,
        k,
        v,
        g,
        beta,
        n_h=3,
        doc_id=doc,
        doc_state=True,
        validate_doc_alignment=True,
        initial_state=st,
        final_state=st,
        workspace=ws,
        out=out,
    )
    assert cpu_calls == 0


def test_auto_alloc_out_of_place_pools_preserve_via_async_memcpy(monkeypatch: pytest.MonkeyPatch):
    """Auto-allocated out-of-place state pools async-copy input pool on eff_stream (CPU stub check)."""
    from sleek.ssm import _conv1d, _gdp

    copies: list[tuple[int, int, int, bool, object]] = []

    def _rec_memcpy(dst_p, src_p, nbytes, sync, stream=None):
        copies.append((int(dst_p), int(src_p), int(nbytes), bool(sync), stream))

    class _NoopLauncher:
        def launch(self, *args, **kwargs):
            return None

    # 1. causal_conv1d_extract_state auto-alloc with doc_id + conv_state_in
    monkeypatch.setattr(_conv1d._native, "memcpy", _rec_memcpy)
    monkeypatch.setattr(_conv1d, "resolve_target", lambda t: "sm_120a")
    monkeypatch.setattr(_conv1d, "_resolve_consistent_stream", lambda r, s: None)
    monkeypatch.setattr(_conv1d, "_stream_handle", lambda s: 0xBEEF)
    monkeypatch.setattr(_conv1d, "_get_extract_state_kernel", lambda *a, **kw: _NoopLauncher())
    monkeypatch.setattr(_conv1d, "_bump_version", lambda buf: None)
    monkeypatch.setattr(_conv1d, "alloc_like", lambda ref, sh, dtype: _FakeCudaTensor(sh, dtype, ptr=0x990000))

    st_in = _FakeCudaTensor((4, 3, 16), "bfloat16", ptr=0x550000)
    st_out = causal_conv1d_extract_state(
        _FakeCudaTensor((1, 8, 16), "bfloat16", ptr=0x110000),
        conv_state_in=st_in,
        doc_id=_FakeCudaTensor((1, 8), "int32", ptr=0x220000),
    )
    assert st_out.shape == (4, 3, 16)
    assert copies[-1] == (0x990000, 0x550000, 4 * 3 * 16 * 2, False, 0xBEEF)

    # 2. gated_deltaproduct_chunk_scan auto-alloc final_state with use_pool + initial_state
    monkeypatch.setattr(_gdp._native, "memcpy", _rec_memcpy)
    monkeypatch.setattr(_gdp, "resolve_target", lambda t: "sm_120a")
    monkeypatch.setattr(_gdp, "resolve_stream_handle", lambda **kw: 0xCAFE)
    monkeypatch.setattr(_gdp, "_resolve_consistent_stream", lambda r, s: None)
    monkeypatch.setattr(_gdp, "_resolve_gdp_fwd_intermediates_launchers", lambda *a, **kw: (_NoopLauncher(),) * 6)
    monkeypatch.setattr(_gdp, "_get_chunk_out_launcher", lambda *a, **kw: _NoopLauncher())
    monkeypatch.setattr(_gdp, "_bump_version", lambda buf: None)
    monkeypatch.setattr(_gdp, "alloc_like", lambda ref, sh, dtype: _FakeCudaTensor(sh, dtype, ptr=0xAA0000))

    ws = GDPWorkspace(
        batch_size=1,
        seq_len=64,
        nheads_v=2,
        d_k=64,
        d_v=32,
        n_h=3,
        chunk_size=64,
        io_dtype="bfloat16",
        g_cumsum=_FakeCudaTensor((1, 3, 2, 64), "float32", ptr=0x900000),
        beta_eff=_FakeCudaTensor((1, 3, 2, 64), "float32", ptr=0xA00000),
        t_mat=_FakeCudaTensor((1, 3, 2, 64, 64), "float32", ptr=0xB00000),
        w_mat=_FakeCudaTensor((1, 3, 2, 64, 64), "bfloat16", ptr=0xC00000),
        u_corr=_FakeCudaTensor((1, 3, 2, 64, 32), "bfloat16", ptr=0xD00000),
        h_states=_FakeCudaTensor((1, 3, 2, 64, 32), "float32", ptr=0xE00000),
    )
    init_p = _FakeCudaTensor((4, 2, 64, 32), "float32", ptr=0x660000)
    _o, fin_p = gated_deltaproduct_chunk_scan(
        _FakeCudaTensor((1, 64, 2, 64), "bfloat16", ptr=0x100000),
        _FakeCudaTensor((1, 64, 3, 2, 64), "bfloat16", ptr=0x200000),
        _FakeCudaTensor((1, 64, 3, 2, 32), "bfloat16", ptr=0x300000),
        _FakeCudaTensor((1, 64, 2), "float32", ptr=0x400000),
        _FakeCudaTensor((1, 64, 3, 2), "float32", ptr=0x500000),
        n_h=3,
        doc_id=_FakeCudaTensor((1, 64), "int32", ptr=0x700000),
        doc_state=True,
        initial_state=init_p,
        return_final_state=True,
        workspace=ws,
        out=_FakeCudaTensor((1, 64, 2, 32), "bfloat16", ptr=0x800000),
    )
    assert fin_p.shape == (4, 2, 64, 32)
    assert copies[-1] == (0xAA0000, 0x660000, 4 * 2 * 64 * 32 * 4, False, 0xCAFE)

    # 3. Exact stream 0 MUST be forwarded as int 0 (NOT None -> current_handle())!
    monkeypatch.setattr(_conv1d, "_stream_handle", lambda s: 0)
    causal_conv1d_extract_state(
        _FakeCudaTensor((1, 8, 16), "bfloat16", ptr=0x110000),
        conv_state_in=st_in,
        doc_id=_FakeCudaTensor((1, 8), "int32", ptr=0x220000),
    )
    assert copies[-1][4] == 0 and copies[-1][4] is not None

    monkeypatch.setattr(_gdp, "resolve_stream_handle", lambda **kw: 0)
    gated_deltaproduct_chunk_scan(
        _FakeCudaTensor((1, 64, 2, 64), "bfloat16", ptr=0x100000),
        _FakeCudaTensor((1, 64, 3, 2, 64), "bfloat16", ptr=0x200000),
        _FakeCudaTensor((1, 64, 3, 2, 32), "bfloat16", ptr=0x300000),
        _FakeCudaTensor((1, 64, 2), "float32", ptr=0x400000),
        _FakeCudaTensor((1, 64, 3, 2), "float32", ptr=0x500000),
        n_h=3,
        doc_id=_FakeCudaTensor((1, 64), "int32", ptr=0x700000),
        doc_state=True,
        initial_state=init_p,
        return_final_state=True,
        workspace=ws,
        out=_FakeCudaTensor((1, 64, 2, 32), "bfloat16", ptr=0x800000),
    )
    assert copies[-1][4] == 0 and copies[-1][4] is not None


# ---------------------------------------------------------------------------
# 2. CPU Compile / PTX / 0-B Spill / sleek-ptx Strict Audit (sm_120a & sm_100f)
# ---------------------------------------------------------------------------


def _compile_and_audit(spec: dict, target: str) -> None:
    from sleek._aot import compile_cute_factory_aot

    art = compile_cute_factory_aot(
        spec["mod_name"],
        spec["qualname"],
        factory_kwargs=spec["factory_kwargs"],
        target=target,
        name=spec["name"],
        allow_spill=False,
        mod_file=spec["mod_file"],
        frontend_next=True,
    )
    ptx = dsl_ptx_for(art)
    assert f".target {target}" in ptx, (target, spec["name"])
    pdl = sleek_ptx.pdl_lint_text(ptx)
    assert pdl["verdict"] == "pass" and pdl["entry_wait_ok"], (target, spec["name"], pdl)
    reps = sleek_ptx.lint_text(ptx)
    assert sleek_ptx.verdict(reps) in ("pass", "vacuous"), (
        target,
        spec["name"],
        sleek_ptx.reasons(reps),
    )
    cubin, stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
    assert len(cubin) > 0
    sb = stats["stack_bytes"]
    assert isinstance(sb, int) and not isinstance(sb, bool) and sb == 0, (
        target,
        spec["name"],
        stats,
    )
    assert stats["spill_stores"] == 0 and stats["spill_loads"] == 0, (target, spec["name"], stats)


@pytest.mark.compile
@pytest.mark.parametrize("target", ["sm_120a", "sm_100f"])
def test_varlen_conv1d_and_gdp_compile_ptx_zero_spills(target: str):
    """All new varlen conv1d & GDP kernels pass sleek-ptx --strict (PDL + BAR-002) with 0 B spills."""
    specs = [
        # Varlen conv1d fwd (scalar & vec2, K=2/4, bf16 & fp32)
        conv1d_aot_spec("fwd", target, kernel_size=2, dtype="bfloat16", has_doc_id=True, has_state_in=True, vec2=False, pdl=True),
        conv1d_aot_spec("fwd", target, kernel_size=4, dtype="bfloat16", has_doc_id=True, has_state_in=True, vec2=False, pdl=True),
        conv1d_aot_spec("fwd", target, kernel_size=4, dtype="bfloat16", has_doc_id=True, has_state_in=True, vec2=True, pdl=True),
        conv1d_aot_spec("fwd", target, kernel_size=4, dtype="float32", has_doc_id=True, has_state_in=True, vec2=True, pdl=True),
        # Varlen conv1d extract_state (with & without state_in, bf16 & fp32)
        conv1d_aot_spec("extract_state", target, dtype="bfloat16", has_doc_id=True, has_state_in=False, pdl=True),
        conv1d_aot_spec("extract_state", target, dtype="bfloat16", has_doc_id=True, has_state_in=True, pdl=True),
        conv1d_aot_spec("extract_state", target, dtype="float32", has_doc_id=True, has_state_in=True, pdl=True),
        # GDP chunk_cumsum keep_start_gate
        gdp_aot_spec("chunk_cumsum", target, chunk_size=64, n_h=3, has_doc_id=True, keep_start_gate=True, pdl=True),
        gdp_aot_spec("chunk_cumsum", target, chunk_size=32, n_h=1, has_doc_id=True, keep_start_gate=True, pdl=True),
        # GDP state_recurrence varlen variants (BV=32 & BV=16, FP32 & BF16 state I/O)
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, has_slot_ids=True, pdl=True),
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, doc_state=True, pdl=True),
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, doc_state=True, has_slot_ids=True, pdl=True),
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=64, n_h=3, bv_tile=16, has_doc_id=True, doc_state=True, has_slot_ids=True, pdl=True),
        gdp_aot_spec("state_recurrence", target, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, doc_state=True, state_dtype="bfloat16", pdl=True),
    ]
    for sp in specs:
        _compile_and_audit(sp, target)


# ---------------------------------------------------------------------------
# 3. Live GPU Parity & CUDAGraph Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("use_slot_map", [False, True])
def test_gpu_varlen_conv1d_doc_state_inplace_and_cudagraph(K: int, use_slot_map: bool):
    """Race-free 2-stage varlen causal_conv1d matches FP64 reference, handles doc_len < K-1 & in-place & CUDAGraph."""
    if not sleek.cuda.is_available():
        pytest.skip("CUDA unavailable")

    rng = np.random.default_rng(88000 + K * 17 + int(use_slot_map))
    B, T, D = 2, 137, 64
    num_slots = 8
    doc_np = np.full((B, T), -1, dtype=np.int32)
    # Row 0: doc 0 (len 1), pad, doc 1 (len 2), doc 2 spanning tile boundaries (len 120)
    doc_np[0, 0] = 0
    doc_np[0, 2:4] = 1
    doc_np[0, 4:124] = 2
    # Row 1: doc 3 (len 60), pad, doc 4 (len 1), doc 5 (len 2) starting mid-tile, pad
    doc_np[1, 0:60] = 3
    doc_np[1, 64] = 4
    doc_np[1, 65:67] = 5
    # Verify mid-tile doc starts (tile_t with T=137, 4 warps -> tile_t=35: 65 is mid-tile)
    doc_slots_np = np.array([6, 2, 0, 5, 7, 1], dtype=np.int32) if use_slot_map else None

    x_np = rng.standard_normal((B, T, D)).astype(np.float32)
    w_np = rng.standard_normal((D, K)).astype(np.float32)
    b_np = rng.standard_normal((D,)).astype(np.float32)
    st_in_np = rng.standard_normal((num_slots, K - 1, D)).astype(np.float32)

    y_ref, st_ref = causal_conv1d_reference_f64(
        x_np.astype(np.float64),
        w_np.astype(np.float64),
        b_np.astype(np.float64),
        silu=True,
        doc_id=doc_np,
        doc_slot_ids=doc_slots_np,
        conv_state_in=st_in_np.astype(np.float64),
        return_final_state=True,
    )

    x_g = sleek.from_numpy(x_np).to("cuda")
    w_g = sleek.from_numpy(w_np).to("cuda")
    b_g = sleek.from_numpy(b_np).to("cuda")
    doc_g = sleek.from_numpy(doc_np).to("cuda")
    ds_g = sleek.from_numpy(doc_slots_np).to("cuda") if doc_slots_np is not None else None
    st_g = sleek.from_numpy(st_in_np).to("cuda")
    out_g = sleek.empty((B, T, D), dtype=sleek.float32, device="cuda")

    # Warmup & in-place conv_state_out is conv_state_in
    causal_conv1d(
        x_g,
        w_g,
        b_g,
        silu=True,
        doc_id=doc_g,
        doc_slot_ids=ds_g,
        conv_state_in=st_g,
        conv_state_out=st_g,
        out=out_g,
    )
    sleek.cuda.synchronize()
    np.testing.assert_allclose(out_g.cpu().numpy(), y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(st_g.cpu().numpy(), st_ref, rtol=0.0, atol=0.0)

    # CUDAGraph capture & replay check (reset st_g to initial values before replay)
    st_g_cap = sleek.from_numpy(st_in_np).to("cuda")
    out_g_cap = sleek.empty((B, T, D), dtype=sleek.float32, device="cuda")
    # Warmup capture buffers
    causal_conv1d(
        x_g,
        w_g,
        b_g,
        silu=True,
        doc_id=doc_g,
        doc_slot_ids=ds_g,
        conv_state_in=st_g_cap,
        conv_state_out=st_g_cap,
        out=out_g_cap,
    )
    sleek.cuda.synchronize()
    st_g_cap.copy_(sleek.from_numpy(st_in_np).to("cuda"))
    sleek.cuda.synchronize()

    g_obj = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g_obj):
        causal_conv1d(
            x_g,
            w_g,
            b_g,
            silu=True,
            doc_id=doc_g,
            doc_slot_ids=ds_g,
            conv_state_in=st_g_cap,
            conv_state_out=st_g_cap,
            out=out_g_cap,
        )
    st_g_cap.copy_(sleek.from_numpy(st_in_np).to("cuda"))
    sleek.cuda.synchronize()
    g_obj.replay()
    sleek.cuda.synchronize()
    np.testing.assert_allclose(out_g_cap.cpu().numpy(), y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(st_g_cap.cpu().numpy(), st_ref, rtol=0.0, atol=0.0)

    # Masked/OOB slot IDs must skip state I/O without corrupting pool
    if use_slot_map:
        bad_slots = np.array([-1, 99, 0, -5, 100, 1], dtype=np.int32)
        st_safe_np = np.full((num_slots, K - 1, D), 3.25, dtype=np.float32)
        st_safe_g = sleek.from_numpy(st_safe_np).to("cuda")
        causal_conv1d(
            x_g,
            w_g,
            b_g,
            silu=True,
            doc_id=doc_g,
            doc_slot_ids=sleek.from_numpy(bad_slots).to("cuda"),
            conv_state_in=st_safe_g,
            conv_state_out=st_safe_g,
            out=out_g,
        )
        sleek.cuda.synchronize()
        st_after = st_safe_g.cpu().numpy()
        # Slots 2, 3, 4, 5, 6, 7 were either unused or targeted only by masked/OOB docs.
        for unused_slot in (2, 3, 4, 5, 6, 7):
            np.testing.assert_array_equal(st_after[unused_slot], st_safe_np[unused_slot])

        # Auto-allocated out-of-place pool in causal_conv1d_extract_state preserves untouched/masked slots bit-for-bit!
        st_auto_g = causal_conv1d_extract_state(
            x_g,
            conv_state_in=sleek.from_numpy(st_safe_np).to("cuda"),
            doc_id=doc_g,
            doc_slot_ids=sleek.from_numpy(bad_slots).to("cuda"),
        )
        sleek.cuda.synchronize()
        st_auto_np = st_auto_g.cpu().numpy()
        for unused_slot in (2, 3, 4, 5, 6, 7):
            np.testing.assert_array_equal(st_auto_np[unused_slot], st_safe_np[unused_slot])
        for active_slot in (0, 1):
            np.testing.assert_array_equal(st_auto_np[active_slot], st_after[active_slot])


def _rand_gdp_inputs(rng: np.random.Generator, B: int, T: int, Hk: int, Hv: int, DK: int, DV: int, nh: int):
    q = (rng.standard_normal((B, T, Hk, DK)) * 0.25).astype(np.float32)
    k = rng.standard_normal((B, T, nh, Hk, DK)).astype(np.float32)
    k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = (rng.standard_normal((B, T, nh, Hv, DV)) * 0.25).astype(np.float32)
    g = (-0.1 - np.abs(rng.standard_normal((B, T, Hv)) * 0.15)).astype(np.float32)
    beta = rng.uniform(0.05, 1.5, size=(B, T, nh, Hv)).astype(np.float32)
    return q, k, v, g, beta


@pytest.mark.gpu
def test_gpu_varlen_gdp_padded_slot_ids_and_inplace():
    """Padded ragged [B, T_chunk] batch with state_slot_ids[B] (incl. -1 mask & all-pad trailing chunk)."""
    if not sleek.cuda.is_available():
        pytest.skip("CUDA unavailable")

    rng = np.random.default_rng(91001)
    B, T, Hk, Hv, DK, DV, nh, C = 3, 64, 2, 4, 64, 32, 3, 64
    num_slots = 6
    # Row 0: 15 valid tokens + pad (all chunks >= 1 are all -1!)
    # Row 1: 45 valid tokens + pad
    # Row 2: 20 valid tokens (masked slot -1 -> must not read/write pool!)
    lens = [15, 45, 20]
    doc_np = np.full((B, T), -1, dtype=np.int32)
    for b_i, ln in enumerate(lens):
        doc_np[b_i, :ln] = b_i
    slots_np = np.array([4, 1, -1], dtype=np.int32)

    q_np, k_np, v_np, g_np, beta_np = _rand_gdp_inputs(rng, B, T, Hk, Hv, DK, DV, nh)
    pool_np = (rng.standard_normal((num_slots, Hv, DK, DV)) * 0.2).astype(np.float32)

    q_bf = sleek.from_numpy(q_np).to(sleek.bfloat16).to("cuda")
    k_bf = sleek.from_numpy(k_np).to(sleek.bfloat16).to("cuda")
    v_bf = sleek.from_numpy(v_np).to(sleek.bfloat16).to("cuda")
    g_g = sleek.from_numpy(g_np).to("cuda")
    beta_g = sleek.from_numpy(beta_np).to("cuda")
    doc_g = sleek.from_numpy(doc_np).to("cuda")
    slots_g = sleek.from_numpy(slots_np).to("cuda")
    pool_g = sleek.from_numpy(pool_np).to("cuda")

    out_g, fin_g = gated_deltaproduct_chunk_scan(
        q_bf,
        k_bf,
        v_bf,
        g_g,
        beta_g,
        n_h=nh,
        doc_id=doc_g,
        state_slot_ids=slots_g,
        initial_state=pool_g,
        final_state=pool_g,
        chunk_size=C,
    )
    sleek.cuda.synchronize()
    assert fin_g is pool_g
    out_got = out_g.cpu().to(sleek.float32).numpy()
    pool_got = pool_g.cpu().numpy()

    # Compare active rows against single-sequence chunk scan
    for b_i, slot in ((0, 4), (1, 1)):
        ln = lens[b_i]
        yb, sb = gated_deltaproduct_chunk_scan(
            sleek.from_numpy(q_np[b_i : b_i + 1, :ln]).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy(k_np[b_i : b_i + 1, :ln]).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy(v_np[b_i : b_i + 1, :ln]).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy(g_np[b_i : b_i + 1, :ln]).to("cuda"),
            sleek.from_numpy(beta_np[b_i : b_i + 1, :ln]).to("cuda"),
            n_h=nh,
            initial_state=sleek.from_numpy(pool_np[slot : slot + 1]).to("cuda"),
            chunk_size=C,
            return_final_state=True,
        )
        sleek.cuda.synchronize()
        np.testing.assert_allclose(out_got[b_i, :ln], yb.cpu().to(sleek.float32).numpy()[0], rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(pool_got[slot], sb.cpu().numpy()[0], rtol=2e-2, atol=2e-2)

    # All untouched slots (0, 2, 3, 5) remain bit-identical!
    for untouched in (0, 2, 3, 5):
        np.testing.assert_array_equal(pool_got[untouched], pool_np[untouched])

    # Auto-allocated out-of-place pool (final_state=None, return_final_state=True) preserves untouched slots bit-for-bit!
    pool_src_g = sleek.from_numpy(pool_np).to("cuda")
    _out_oop, pool_oop = gated_deltaproduct_chunk_scan(
        q_bf,
        k_bf,
        v_bf,
        g_g,
        beta_g,
        n_h=nh,
        doc_id=doc_g,
        state_slot_ids=slots_g,
        initial_state=pool_src_g,
        return_final_state=True,
        chunk_size=C,
    )
    sleek.cuda.synchronize()
    assert pool_oop is not pool_src_g
    pool_oop_np = pool_oop.cpu().numpy()
    for untouched in (0, 2, 3, 5):
        np.testing.assert_array_equal(pool_oop_np[untouched], pool_np[untouched])
    np.testing.assert_array_equal(pool_oop_np[4], pool_got[4])
    np.testing.assert_array_equal(pool_oop_np[1], pool_got[1])


@pytest.mark.gpu
@pytest.mark.parametrize("dv,bv", [(32, 32), (64, 16)])
@pytest.mark.parametrize("state_dtype", ["float32", "bfloat16"])
def test_gpu_varlen_gdp_doc_state_keep_start_gate_and_cudagraph(dv: int, bv: int, state_dtype: str):
    """Chunk-aligned doc_state=True with keep_start_gate=True, non-zero init at t_start > 0, all-pad chunks & CUDAGraph."""
    if not sleek.cuda.is_available():
        pytest.skip("CUDA unavailable")

    rng = np.random.default_rng(92000 + dv * 7 + (1 if state_dtype == "bfloat16" else 0))
    B, T, Hk, Hv, DK, DV, nh, C = 1, 256, 2, 4, 64, dv, 3, 64
    num_slots = 5
    # With nh=3, C=64: (t_start * 3) % 64 == 0 -> t_start in {0, 64, 128, 192}.
    # Doc 0: [0, 20) (partial chunk 0, chunks 1..2 are ALL -1 padding!)
    # Doc 1: [64, 128) (full 64 tokens starting at t_start=64 > 0 with non-zero initial_state!)
    # Doc 2: [128, 149) (21 tokens, s=384..446 -> ends at chunk 6; chunk 7..8 ALL -1!)
    # Chunk 9..11 ([192, 256)): ALL -1 trailing padding!
    doc_np = np.full((B, T), -1, dtype=np.int32)
    doc_np[0, 0:20] = 0
    doc_np[0, 64:128] = 1
    doc_np[0, 128:149] = 2
    slot_map_np = np.array([3, 1, 4], dtype=np.int32)

    q_np, k_np, v_np, g_np, beta_np = _rand_gdp_inputs(rng, B, T, Hk, Hv, DK, DV, nh)
    # Make g[t_start] strongly negative so keep_start_gate=False visibly diverges from True!
    g_np[0, 64, :] = -1.25
    g_np[0, 128, :] = -0.95
    pool_np = (rng.standard_normal((num_slots, Hv, DK, DV)) * 0.4).astype(np.float32)

    q_bf = sleek.from_numpy(q_np).to(sleek.bfloat16).to("cuda")
    k_bf = sleek.from_numpy(k_np).to(sleek.bfloat16).to("cuda")
    v_bf = sleek.from_numpy(v_np).to(sleek.bfloat16).to("cuda")
    g_g = sleek.from_numpy(g_np).to("cuda")
    beta_g = sleek.from_numpy(beta_np).to("cuda")
    doc_g = sleek.from_numpy(doc_np).to("cuda")
    smap_g = sleek.from_numpy(slot_map_np).to("cuda")

    st_sleek_dt = sleek.bfloat16 if state_dtype == "bfloat16" else sleek.float32
    pool_init_np = (
        sleek.from_numpy(pool_np).to(sleek.bfloat16).to(sleek.float32).numpy()
        if state_dtype == "bfloat16"
        else pool_np
    )
    pool_g = sleek.from_numpy(pool_init_np).to(st_sleek_dt).to("cuda")
    ws = GDPWorkspace.allocate(B, T, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype="bfloat16", ref=q_bf)
    out_g = sleek.empty((B, T, Hv, DV), dtype=sleek.bfloat16, device="cuda")

    # Confirm exact doc_state + keep_start_gate=True + in-place pool update
    gated_deltaproduct_chunk_scan(
        q_bf,
        k_bf,
        v_bf,
        g_g,
        beta_g,
        n_h=nh,
        doc_id=doc_g,
        state_slot_ids=smap_g,
        doc_state=True,
        keep_start_gate=True,
        state_dtype=state_dtype,
        initial_state=pool_g,
        final_state=pool_g,
        workspace=ws,
        out=out_g,
        chunk_size=C,
    )
    sleek.cuda.synchronize()
    out_got = out_g.cpu().to(sleek.float32).numpy()
    pool_got = pool_g.cpu().to(sleek.float32).numpy()

    tol = 3e-2 if state_dtype == "bfloat16" else 2e-2
    for d_idx, (t0, t1) in enumerate(((0, 20), (64, 128), (128, 149))):
        slot = int(slot_map_np[d_idx])
        yd, sd = gated_deltaproduct_chunk_scan(
            sleek.from_numpy(q_np[:, t0:t1]).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy(k_np[:, t0:t1]).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy(v_np[:, t0:t1]).to(sleek.bfloat16).to("cuda"),
            sleek.from_numpy(g_np[:, t0:t1]).to("cuda"),
            sleek.from_numpy(beta_np[:, t0:t1]).to("cuda"),
            n_h=nh,
            initial_state=sleek.from_numpy(pool_init_np[slot : slot + 1]).to("cuda"),
            chunk_size=C,
            return_final_state=True,
        )
        sleek.cuda.synchronize()
        np.testing.assert_allclose(out_got[0, t0:t1], yd.cpu().to(sleek.float32).numpy()[0], rtol=tol, atol=tol)
        np.testing.assert_allclose(pool_got[slot], sd.cpu().numpy()[0], rtol=tol, atol=tol)

    # Untouched slots (0, 2) must remain bit-identical!
    for untouched in (0, 2):
        np.testing.assert_array_equal(pool_got[untouched], pool_init_np[untouched])

    # Prove keep_start_gate=False visibly diverges at doc 1 (t_start=64, g=-1.25)!
    if state_dtype == "float32" and dv == 32:
        pool_no_ksg = sleek.from_numpy(pool_init_np).to("cuda")
        out_no_ksg = sleek.empty((B, T, Hv, DV), dtype=sleek.bfloat16, device="cuda")
        gated_deltaproduct_chunk_scan(
            q_bf,
            k_bf,
            v_bf,
            g_g,
            beta_g,
            n_h=nh,
            doc_id=doc_g,
            state_slot_ids=smap_g,
            doc_state=True,
            keep_start_gate=False,
            initial_state=pool_no_ksg,
            final_state=pool_no_ksg,
            out=out_no_ksg,
            chunk_size=C,
        )
        sleek.cuda.synchronize()
        diff = np.max(np.abs(out_no_ksg.cpu().to(sleek.float32).numpy()[0, 64:128] - out_got[0, 64:128]))
        assert float(diff) > 0.05, f"expected keep_start_gate=False to diverge on doc 1, got max diff={diff}"

        # CUDAGraph capture & replay check
        g_obj = sleek.cuda.CUDAGraph()
        pool_cap = sleek.from_numpy(pool_init_np).to("cuda")
        out_cap = sleek.empty((B, T, Hv, DV), dtype=sleek.bfloat16, device="cuda")
        with sleek.cuda.graph(g_obj):
            gated_deltaproduct_chunk_scan(
                q_bf,
                k_bf,
                v_bf,
                g_g,
                beta_g,
                n_h=nh,
                doc_id=doc_g,
                state_slot_ids=smap_g,
                doc_state=True,
                keep_start_gate=True,
                initial_state=pool_cap,
                final_state=pool_cap,
                workspace=ws,
                out=out_cap,
                chunk_size=C,
            )
        pool_cap.copy_(sleek.from_numpy(pool_init_np).to("cuda"))
        sleek.cuda.synchronize()
        g_obj.replay()
        sleek.cuda.synchronize()
        np.testing.assert_array_equal(out_cap.cpu().to(sleek.float32).numpy(), out_got)
        np.testing.assert_array_equal(pool_cap.cpu().numpy(), pool_got)
