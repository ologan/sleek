# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for Sleek v0.2.3 single-CTA NVFP4 amax fast path and L1::no_allocate decode GEMVs.

Covers:
  1. CPU unit tests (cutlass-free): ``nvfp4_amax_use_single_cta`` thresholds & mathematical invariants,
     ``launch_nvfp4_amax`` single-CTA vs 2-stage dispatch, capture ``_capture.keep`` safety, and
     unchanged ``list_nvfp4_quant_aot_specs`` counts.
  2. 6-target CuTe AOT compile + 0-spill + fence/PDL lint tests across
     ``sm_120a``, ``sm_100a``, ``sm_100f``, ``sm_103a``, ``sm_103f``, ``sm_107f``.
  3. Live GPU 0-bit parity, edge values (zeros, subnormals ``1e-43``, ``±inf``, ``NaN``, unaligned,
     ``numel==0``), ``CUDAGraph`` node-count reduction (1 node vs 2 nodes; 2 nodes for
     ``quantize_blockscaled``), ``SLEEK_AOT_OFFLINE=1``, and ``L1::no_allocate`` GEMV parity.
"""
from __future__ import annotations

import contextlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import sleek
import sleek.cuda as C
import sleek.quant as Q
from sleek import _capture
from sleek._aot import (
    CuteAotLauncher,
    compile_cute_factory_aot,
    dsl_ptx_for,
    load_aot_cobject,
    precompile_cute_factories,
)
from sleek.dsl import NVFP4_RNE
from sleek.ptx import resolve_target, supports_clc, supports_l2_256b_hint, supports_pdl
from sleek.quant._blockscaled import (
    _allocate_missing_nvfp4_workspace_and_sbuf,
    _supports_single_cta_amax,
    launch_nvfp4_amax,
    list_nvfp4_quant_aot_specs,
    nvfp4_amax_grid_x,
    nvfp4_amax_use_single_cta,
    quantize_blockscaled,
)
from sleek.quant._blockscaled._nvfp4_cute import make_nvfp4_amax_part, nvfp4_amax_part_spec
from sleek.quant._gemv import _CUTE_GEMV_FILE, _CUTE_GEMV_MOD, list_multi_linear_aot_specs

SIX_TARGETS: tuple[str, ...] = ("sm_120a", "sm_100a", "sm_100f", "sm_103a", "sm_103f", "sm_107f")


def _has_gpu() -> bool:
    try:
        return bool(C.is_available())
    except Exception:
        return False


_SKIP_GPU = pytest.mark.skipif(not _has_gpu(), reason="CUDA GPU not available")


class _MockCudaBuf:
    """Minimal mock CUDA buffer supporting version tracking for CPU dispatch tests."""

    def __init__(self, shape: tuple[int, ...], dtype: str = "bfloat16", ptr: int = 0x100000) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.is_cuda = True
        self.device = "cuda:0"
        self._base = SimpleNamespace(version=0)

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return True

    def stride(self) -> tuple[int, ...]:
        st: list[int] = []
        acc = 1
        for d in reversed(self.shape):
            st.append(acc)
            acc *= max(1, int(d))
        return tuple(reversed(st))


class _RecCobj:
    """Recording fake CObject for CuteAotLauncher CPU unit tests."""

    def __init__(self, tag: str, log: list[tuple[str, tuple[Any, ...], tuple[Any, ...]]]) -> None:
        self.tag = tag
        self._log = log

    def call(self, *args: Any, stream: Any = None, ref: Any = None, keep_tensors: tuple[Any, ...] = ()) -> None:
        self._log.append((self.tag, args, tuple(keep_tensors)))


def _make_rec_aot_launcher(name: str, tag: str, log: list[tuple[str, tuple[Any, ...], tuple[Any, ...]]]) -> CuteAotLauncher:
    art = SimpleNamespace(name=name, target="sm_120a", stack_bytes=0, regs=32)
    cobj = _RecCobj(tag, log)

    class _FakeAot(CuteAotLauncher):
        def __init__(self, artifact: Any, c_obj: Any) -> None:
            self.artifact = artifact
            self.name = str(artifact.name)
            self.target = str(artifact.target)
            self._cobj = c_obj

        def call(self, *args: Any, stream: Any = None, ref: Any = None, keep_tensors: tuple[Any, ...] = ()) -> None:
            if _capture.depth > 0:
                _capture.keep(self._cobj, *keep_tensors)
            self._cobj.call(*args, stream=stream, ref=ref, keep_tensors=keep_tensors)

    return _FakeAot(art, cobj)


# ---------------------------------------------------------------------------
# 1. CPU Unit Tests (cutlass-free; runs in wheel CI without nvidia-cutlass-dsl)
# ---------------------------------------------------------------------------


def test_nvfp4_amax_use_single_cta_thresholds_and_invariants() -> None:
    """Verify single-CTA crossover thresholds, bool rejection, and grid_x==1 invariant."""
    assert nvfp4_amax_use_single_cta(0) is False
    assert nvfp4_amax_use_single_cta(1) is True
    assert nvfp4_amax_use_single_cta(2048) is True
    assert nvfp4_amax_use_single_cta(16384, in_dtype="bfloat16", aligned_32b=True) is True
    assert nvfp4_amax_use_single_cta(16400, in_dtype="bfloat16", aligned_32b=True) is False
    assert nvfp4_amax_use_single_cta(16384, in_dtype="float16", aligned_32b=True) is True
    assert nvfp4_amax_use_single_cta(8192, in_dtype="float32", aligned_32b=True) is True
    assert nvfp4_amax_use_single_cta(8208, in_dtype="float32", aligned_32b=True) is False

    # Unaligned pointers stay single-CTA ONLY when grid_x == 1 (<= 2048 elems)
    assert nvfp4_amax_use_single_cta(2048, in_dtype="bfloat16", aligned_32b=False) is True
    assert nvfp4_amax_use_single_cta(2064, in_dtype="bfloat16", aligned_32b=False) is False
    assert nvfp4_amax_use_single_cta(2048, in_dtype="float32", aligned_32b=False) is True
    assert nvfp4_amax_use_single_cta(2064, in_dtype="float32", aligned_32b=False) is False

    # Row-RHT thresholds
    assert nvfp4_amax_use_single_cta(4096, rht_mode="row", in_dtype="bfloat16") is True
    assert nvfp4_amax_use_single_cta(4112, rht_mode="row", in_dtype="bfloat16") is False
    assert nvfp4_amax_use_single_cta(2048, rht_mode="row", in_dtype="float32") is True
    assert nvfp4_amax_use_single_cta(2064, rht_mode="row", in_dtype="float32") is False

    # Col-RHT strip thresholds (1 strip = 16x128)
    assert nvfp4_amax_use_single_cta(16 * 128, rht_mode="col", rows=16, cols=128, in_dtype="bfloat16") is True
    assert nvfp4_amax_use_single_cta(16 * 256, rht_mode="col", rows=16, cols=256, in_dtype="bfloat16") is True
    assert nvfp4_amax_use_single_cta(16 * 384, rht_mode="col", rows=16, cols=384, in_dtype="bfloat16") is False
    assert nvfp4_amax_use_single_cta(16 * 128, rht_mode="col", rows=16, cols=128, in_dtype="float32") is True
    assert nvfp4_amax_use_single_cta(16 * 256, rht_mode="col", rows=16, cols=256, in_dtype="float32") is False

    # Strict bool rejection and invalid mode/dtype rejection
    for bad_call in (
        lambda: nvfp4_amax_use_single_cta(True),  # type: ignore[arg-type]
        lambda: nvfp4_amax_use_single_cta(np.bool_(True)),  # type: ignore[arg-type]
        lambda: nvfp4_amax_use_single_cta(256, rht_mode="col", rows=True, cols=16),  # type: ignore[arg-type]
        lambda: nvfp4_amax_use_single_cta(256, rht_mode="col", rows=16, cols=False),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError, match="not bool"):
            bad_call()
    with pytest.raises(ValueError, match="rht_mode"):
        nvfp4_amax_use_single_cta(256, rht_mode="bad")
    with pytest.raises(ValueError):
        nvfp4_amax_use_single_cta(256, in_dtype="int8")

    # Mathematical safety invariant:
    #   (A) Whenever numel > 0 and nvfp4_amax_grid_x == 1 -> use_single_cta MUST be True
    #   (B) Whenever numel > 0 and not use_single_cta -> nvfp4_amax_grid_x MUST be >= 2
    for dt in ("bfloat16", "float16", "float32"):
        for aligned in (True, False):
            for mode in ("none", "row", "col"):
                for r in (1, 16, 32, 64, 128):
                    for c in (16, 64, 128, 256, 512, 1536, 3072):
                        if mode == "col" and (r % 16 != 0):
                            continue
                        n = r * c
                        gx = nvfp4_amax_grid_x(n, rht_mode=mode, rows=r, cols=c)
                        sc = nvfp4_amax_use_single_cta(
                            n, rht_mode=mode, rows=r, cols=c, in_dtype=dt, aligned_32b=aligned
                        )
                        if gx == 1:
                            assert sc is True, (dt, aligned, mode, r, c, gx, sc)
                        if not sc:
                            assert gx >= 2, (dt, aligned, mode, r, c, gx, sc)


def test_launch_nvfp4_amax_single_cta_dispatch_and_capture_keep_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 1-launch single-CTA vs 2-launch dispatch, unaligned fallback, mock compat, and capture keeps."""
    log: list[tuple[str, tuple[Any, ...], tuple[Any, ...]]] = []
    nk_part = _make_rec_aot_launcher("sleek_nvfp4_amax_part_s1_bfloat16_none_pdl", "part", log)
    nk_fin = _make_rec_aot_launcher("sleek_nvfp4_amax_finalize_pdl", "fin", log)

    part_buf = _MockCudaBuf((256,), "float32", 0x200000)
    s_buf = _MockCudaBuf((2,), "float32", 0x300000)

    # 1. Small aligned tensor (8x1536 = 12288 <= 16384) -> 1 launch directly into s_buf, 0 finalize calls
    x_small = _MockCudaBuf((8, 1536), "bfloat16", 0x100000)
    launch_nvfp4_amax(x_small, part_buf, s_buf, rows=8, cols=1536, nk_part=nk_part, nk_fin=nk_fin)
    assert len(log) == 1
    assert log[0][0] == "part"
    assert log[0][1] == (0x100000, 0x300000, 12288, 1)
    assert log[0][2] == (x_small, s_buf)
    assert s_buf._base.version == 1

    # 2. Small tensor with part_buf=None (non-capturing) works cleanly on 1-launch path
    log.clear()
    launch_nvfp4_amax(x_small, None, s_buf, rows=8, cols=1536, nk_part=nk_part, nk_fin=nk_fin)
    assert len(log) == 1 and log[0][0] == "part" and log[0][1][1] == 0x300000

    # 3. Unaligned x with numel=4096 (> 2048) -> falls back to 2-stage (gx=2)
    log.clear()
    x_unaligned_big = _MockCudaBuf((4, 1024), "bfloat16", 0x100002)
    launch_nvfp4_amax(x_unaligned_big, part_buf, s_buf, rows=4, cols=1024, nk_part=nk_part, nk_fin=nk_fin)
    assert [e[0] for e in log] == ["part", "fin"]
    assert log[0][1] == (0x100002, 0x200000, 4096, 2)
    assert log[1][1] == (0x200000, 0x300000, 2)

    # 4. Unaligned x with numel=2048 (gx==1) -> MUST use single-CTA 1-launch (invariant!)
    log.clear()
    x_unaligned_small = _MockCudaBuf((2, 1024), "bfloat16", 0x100002)
    launch_nvfp4_amax(x_unaligned_small, part_buf, s_buf, rows=2, cols=1024, nk_part=nk_part, nk_fin=nk_fin)
    assert len(log) == 1 and log[0][0] == "part" and log[0][1] == (0x100002, 0x300000, 2048, 1)

    # 5. Large tensor (64x3072 = 196608) -> 2-stage (gx=96)
    log.clear()
    x_large = _MockCudaBuf((64, 3072), "bfloat16", 0x100000)
    launch_nvfp4_amax(x_large, part_buf, s_buf, rows=64, cols=3072, nk_part=nk_part, nk_fin=nk_fin)
    assert [e[0] for e in log] == ["part", "fin"]
    assert log[0][1] == (0x100000, 0x200000, 196608, 96)
    assert log[1][1] == (0x200000, 0x300000, 96)

    # 6. rht_mode="row": small (4096) -> 1 launch; large (8192) -> 2 launches
    log.clear()
    x_r_sm = _MockCudaBuf((16, 256), "bfloat16", 0x100000)
    launch_nvfp4_amax(x_r_sm, part_buf, s_buf, rows=16, cols=256, rht_mode="row", nk_part=nk_part, nk_fin=nk_fin)
    assert len(log) == 1 and log[0][1] == (0x100000, 0x300000, 256, 0x5A3C, 1)

    log.clear()
    x_r_lg = _MockCudaBuf((32, 256), "bfloat16", 0x100000)
    launch_nvfp4_amax(x_r_lg, part_buf, s_buf, rows=32, cols=256, rht_mode="row", nk_part=nk_part, nk_fin=nk_fin)
    assert [e[0] for e in log] == ["part", "fin"] and log[0][1][-1] == 4

    # 7. rht_mode="col": 2 strips (16x256) -> 1 launch; 4 strips (16x512) -> 2 launches
    log.clear()
    launch_nvfp4_amax(x_r_sm, part_buf, s_buf, rows=16, cols=256, rht_mode="col", nk_part=nk_part, nk_fin=nk_fin)
    assert len(log) == 1 and log[0][1] == (0x100000, 0x300000, 16, 256, 0x5A3C, 1)

    log.clear()
    x_c_lg = _MockCudaBuf((16, 512), "bfloat16", 0x100000)
    launch_nvfp4_amax(x_c_lg, part_buf, s_buf, rows=16, cols=512, rht_mode="col", nk_part=nk_part, nk_fin=nk_fin)
    assert [e[0] for e in log] == ["part", "fin"] and log[0][1][-1] == 4

    # 8. numel == 0 -> calls ONLY nk_fin with n_parts=0
    log.clear()
    launch_nvfp4_amax(None, part_buf, s_buf, rows=0, cols=64, nk_part=nk_part, nk_fin=nk_fin)
    assert len(log) == 1 and log[0][0] == "fin" and log[0][1] == (0x200000, 0x300000, 0)

    # 9. Non-CuteAotLauncher custom mock keeps backward-compatible 2-stage dispatch
    custom_calls: list[str] = []

    class _CustomMock:
        def __init__(self, tag: str) -> None:
            self.tag = tag

        def call(self, *args: Any, **kw: Any) -> None:
            custom_calls.append(self.tag)

    launch_nvfp4_amax(x_small, part_buf, s_buf, rows=8, cols=1536, nk_part=_CustomMock("p"), nk_fin=_CustomMock("f"))
    assert custom_calls == ["p", "f"]

    # 10. Capture mode pins (cobj_part, x, s_buf) without touching nk_fin
    kept: list[Any] = []
    monkeypatch.setattr(_capture, "depth", 1)
    monkeypatch.setattr(_capture, "keep", lambda *objs: kept.extend(objs))
    log.clear()
    launch_nvfp4_amax(x_small, part_buf, s_buf, rows=8, cols=1536, nk_part=nk_part, nk_fin=nk_fin)
    assert len(log) == 1 and log[0][0] == "part"
    assert nk_part._cobj in kept and x_small in kept and s_buf in kept
    assert nk_fin._cobj not in kept


def test_nvfp4_quant_aot_spec_count_unchanged_cpu() -> None:
    """Single-CTA amax fusion adds ZERO extra AOT specs across all 6 Blackwell targets."""
    for tgt in SIX_TARGETS:
        specs_def = list_nvfp4_quant_aot_specs(tgt, in_dtypes=("bfloat16",))
        specs_full = list_nvfp4_quant_aot_specs(
            tgt, in_dtypes=("bfloat16",), include_rht=True, include_sr=True, include_single_emit=True
        )
        assert len(specs_def) == 10, (tgt, len(specs_def))
        assert len(specs_full) == 18, (tgt, len(specs_full))


def test_nvfp4_amax_offline_abi_isolation_and_legacy_default_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prove legacy default=False, _s1_ name/kwargs offline ABI isolation, and eager part_buf skip."""
    import sleek.quant._blockscaled as bs_mod
    from sleek.quant._blockscaled import _NVFP4_FILE, _NVFP4_MOD

    # 1. make_nvfp4_amax_part default stays backwards-compatible (write_sbuf_if_single_cta=False)
    sig = inspect.signature(make_nvfp4_amax_part)
    assert sig.parameters["write_sbuf_if_single_cta"].default is False

    # 2. nvfp4_amax_part_spec distinguishes _s1_ single-CTA vs legacy 2-stage names & factory_kwargs
    fk_s1, name_s1 = nvfp4_amax_part_spec("sm_120a", in_dtype="bfloat16", rht_mode="none", pdl=True)
    assert name_s1 == "sleek_nvfp4_amax_part_s1_bfloat16_none_pdl"
    assert fk_s1["write_sbuf_if_single_cta"] is True

    fk_leg, name_leg = nvfp4_amax_part_spec(
        "sm_120a", in_dtype="bfloat16", rht_mode="none", pdl=True, write_sbuf_if_single_cta=False
    )
    assert name_leg == "sleek_nvfp4_amax_part_bfloat16_none_pdl"
    assert fk_leg["write_sbuf_if_single_cta"] is False

    # 3. _supports_single_cta_amax accepts ONLY _s1_ launchers, rejecting legacy names (and staying 2-stage)
    log: list[tuple[str, tuple[Any, ...], tuple[Any, ...]]] = []
    nk_leg = _make_rec_aot_launcher("sleek_nvfp4_amax_part_bfloat16_none_pdl", "part", log)
    nk_s1 = _make_rec_aot_launcher("sleek_nvfp4_amax_part_s1_bfloat16_none_pdl", "part", log)
    nk_fin = _make_rec_aot_launcher("sleek_nvfp4_amax_finalize_pdl", "fin", log)
    assert _supports_single_cta_amax(nk_leg) is False
    assert _supports_single_cta_amax(nk_s1) is True

    x_small = _MockCudaBuf((8, 1536), "bfloat16", 0x100000)
    part_buf = _MockCudaBuf((256,), "float32", 0x200000)
    s_buf = _MockCudaBuf((2,), "float32", 0x300000)
    launch_nvfp4_amax(x_small, part_buf, s_buf, rows=8, cols=1536, nk_part=nk_leg, nk_fin=nk_fin)
    assert [e[0] for e in log] == ["part", "fin"]
    assert log[0][1] == (0x100000, 0x200000, 12288, 6)
    assert log[1][1] == (0x200000, 0x300000, 6)

    # 4. Under SLEEK_AOT_OFFLINE=1, v0.2.2-shaped cache entry MUST be rejected!
    cache_dir = tmp_path / "aot_cache"
    tgt_dir = cache_dir / "sm_120a"

    def _write_cache_entry(dir_name: str, export_nm: str, fk_dict: dict[str, Any]) -> None:
        edir = tgt_dir / dir_name
        edir.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema": "sleek.aot.v2",
            "kind": "cute_factory",
            "name": export_nm,
            "mod_name": _NVFP4_MOD,
            "qualname": "make_nvfp4_amax_part",
            "factory_kwargs_json": json.dumps(fk_dict, sort_keys=True, separators=(",", ":")),
            "arg_specs_json": "null",
            "min_blocks_per_mp": None,
            "max_regs": None,
            "nofma": False,
            "frontend_next": True,
            "target": "sm_120a",
            "stack_bytes": 0,
            "regs": 32,
            "cache_key": dir_name.removeprefix(f"{export_nm}_"),
        }
        (edir / "aot_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        (edir / f"{export_nm}.so").write_bytes(b"\x7fELF")
        (edir / f"{export_nm}.h").write_text("/* stub */\n", encoding="utf-8")
        (edir / f"{export_nm}.manifest.json").write_text("{}", encoding="utf-8")

    # (a) Authentic v0.2.2 cache entry (old export name, no write_sbuf_if_single_cta key)
    v022_fk = {k: v for k, v in fk_s1.items() if k != "write_sbuf_if_single_cta"}
    _write_cache_entry(
        "sleek_nvfp4_amax_part_bfloat16_none_pdl_0123456789abcdef",
        "sleek_nvfp4_amax_part_bfloat16_none_pdl",
        v022_fk,
    )
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1.*precompiled AOT artifact not found"):
        compile_cute_factory_aot(
            _NVFP4_MOD,
            "make_nvfp4_amax_part",
            factory_kwargs=fk_s1,
            target="sm_120a",
            name=name_s1,
            allow_spill=False,
            mod_file=str(_NVFP4_FILE),
            cache_dir=cache_dir,
        )

    # (b) Even a forged _s1_ directory lacking write_sbuf_if_single_cta=True MUST be rejected by factory_kwargs_json
    _write_cache_entry(
        "sleek_nvfp4_amax_part_s1_bfloat16_none_pdl_deadbeefcafebabe",
        name_s1,
        v022_fk,
    )
    _write_cache_entry(
        "sleek_nvfp4_amax_part_s1_bfloat16_none_pdl_baadf00d12345678",
        name_s1,
        fk_leg,
    )
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1.*precompiled AOT artifact not found"):
        compile_cute_factory_aot(
            _NVFP4_MOD,
            "make_nvfp4_amax_part",
            factory_kwargs=fk_s1,
            target="sm_120a",
            name=name_s1,
            allow_spill=False,
            mod_file=str(_NVFP4_FILE),
            cache_dir=cache_dir,
        )

    # (c) Authentic v0.2.3 _s1_ entry WITH write_sbuf_if_single_cta=True matches offline cleanly
    # once pinned in offline_index.json (P0-4 removes unindexed mtime fallback).
    _write_cache_entry(
        "sleek_nvfp4_amax_part_s1_bfloat16_none_pdl_feedface87654321",
        name_s1,
        fk_s1,
    )
    from sleek._aot import (
        _canonical_json,
        _factory_logical_key,
        _normalized_source_sha256,
        _resolve_ast_deps,
        pin_offline_index,
    )

    nvfp4_bytes = Path(_NVFP4_FILE).read_bytes()
    nvfp4_mod_sha = _normalized_source_sha256(nvfp4_bytes, filename=str(_NVFP4_FILE))
    _, nvfp4_deps_sha = _resolve_ast_deps(str(_NVFP4_FILE), root_bytes=nvfp4_bytes)
    lk_s1 = _factory_logical_key(
        name=name_s1,
        mod_name=_NVFP4_MOD,
        qualname="make_nvfp4_amax_part",
        factory_kwargs_json=_canonical_json(fk_s1),
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        min_blocks_per_mp=None,
        nofma=False,
        frontend_next=True,
    )
    pin_offline_index(
        cache_dir,
        "sm_120a",
        {
            lk_s1: {
                "kind": "cute_factory",
                "name": name_s1,
                "mod_name": _NVFP4_MOD,
                "qualname": "make_nvfp4_amax_part",
                "cache_key": "feedface87654321",
                "entry_dir": "sleek_nvfp4_amax_part_s1_bfloat16_none_pdl_feedface87654321",
                "mod_sha256": nvfp4_mod_sha,
                "deps_sha256": nvfp4_deps_sha,
                "max_regs": None,
                "effective_max_regs": None,
                "min_blocks_per_mp": None,
                "nofma": False,
                "frontend_next": True,
                "stack_bytes": 0,
            }
        },
    )
    art = compile_cute_factory_aot(
        _NVFP4_MOD,
        "make_nvfp4_amax_part",
        factory_kwargs=fk_s1,
        target="sm_120a",
        name=name_s1,
        allow_spill=False,
        mod_file=str(_NVFP4_FILE),
        cache_dir=cache_dir,
    )
    assert art.name == name_s1 and art.cache_key == "feedface87654321"

    # 5. _allocate_missing_nvfp4_workspace_and_sbuf skips part_buf allocation when need_part_buf=False
    allocs: list[tuple[tuple[int, ...], str]] = []

    class _SliceableBuf(_MockCudaBuf):
        def __getitem__(self, sl: slice) -> _MockCudaBuf:
            start = 0 if sl.start is None else int(sl.start)
            stop = self.shape[0] if sl.stop is None else int(sl.stop)
            return _MockCudaBuf((stop - start,), self.dtype, self._ptr + start * 4)

    def _fake_alloc(ref: Any, shape: tuple[int, ...], dtype: str = "float32") -> _SliceableBuf:
        allocs.append((tuple(shape), dtype))
        return _SliceableBuf(shape, dtype, 0x400000 + len(allocs) * 0x1000)

    monkeypatch.setattr(bs_mod, "alloc_like", _fake_alloc)
    p_skip, sb_skip, ts_skip, inv_skip = _allocate_missing_nvfp4_workspace_and_sbuf(
        x_small, None, None, None, None, eff_stream=None, fn_name="test", need_part_buf=False
    )
    assert p_skip is None and sb_skip is not None and ts_skip is not None and inv_skip is not None
    assert allocs == [((2,), "float32")]

    allocs.clear()
    p_req, sb_req, _, _ = _allocate_missing_nvfp4_workspace_and_sbuf(
        x_small, None, None, None, None, eff_stream=None, fn_name="test", need_part_buf=True
    )
    assert p_req is not None and sb_req is not None
    assert allocs == [((256,), "float32"), ((2,), "float32")]


def test_launch_nvfp4_amax_single_cta_6_scenarios_stream_probe_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """6-scenario mock stream probe (S1a/b/c, S2a/b, S3, S4, S5) on the single-CTA 1-launch path."""
    import sleek._hosted_launch as hl_mod
    import sleek._native as native_mod

    SLEEK_S = 0x1111
    TORCH_TS = 0x2222
    EXPLICIT_S2 = 0x3333
    state = {"sleek_h": 0, "torch_h": 0}

    class _FakeTorchStream:
        def __init__(self, h: int, device: Any = None) -> None:
            self.cuda_stream = int(h)
            self.device = device

    fake_torch_mod = SimpleNamespace(
        Tensor=type("_FakeTorchTensorBase", (), {}),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_stream=lambda dev=None: _FakeTorchStream(state["torch_h"], dev),
            ExternalStream=lambda h, device=None: _FakeTorchStream(h, device),
            default_stream=lambda dev=None: _FakeTorchStream(0, dev),
            stream=lambda s: contextlib.nullcontext(),
        ),
    )

    class _FakeTorchBuf(_MockCudaBuf):
        pass

    _FakeTorchBuf.__module__ = "torch"

    class _FakeSleekBuf(_MockCudaBuf):
        pass

    _FakeSleekBuf.__module__ = "sleek._tensor"

    monkeypatch.setitem(sys.modules, "torch", fake_torch_mod)
    monkeypatch.setattr(native_mod, "current_stream_handle", lambda: state["sleek_h"])

    events: list[tuple[str, int, tuple[Any, ...]]] = []

    class _StreamProbeAot(CuteAotLauncher):
        def __init__(self, name: str, tag: str) -> None:
            self.artifact = SimpleNamespace(name=name, target="sm_120a", stack_bytes=0, regs=32)
            self.name = name
            self.target = "sm_120a"
            self._cobj = SimpleNamespace(tag=tag)
            self._tag = tag
            self._native = native_mod
            self._capture = _capture
            self._hosted_launch = hl_mod
            self._cuda_stream_cls = C.Stream

        def call(self, *args: Any, stream: Any = None, ref: Any = None, keep_tensors: tuple[Any, ...] = ()) -> None:
            st_h = self._resolve_stream_arg(stream, args, keep_tensors, ref)
            if _capture.depth > 0:
                _capture.keep(self._cobj, *keep_tensors)
            events.append((self._tag, int(st_h), tuple(keep_tensors)))

    nk_part = _StreamProbeAot("sleek_nvfp4_amax_part_s1_bfloat16_none_pdl", "part")
    nk_fin = _StreamProbeAot("sleek_nvfp4_amax_finalize_pdl", "fin")

    x_sk = _FakeSleekBuf((8, 1536), "bfloat16", 0x100000)
    p_sk = _FakeSleekBuf((256,), "float32", 0x200000)
    s_sk = _FakeSleekBuf((2,), "float32", 0x300000)
    x_th = _FakeTorchBuf((8, 1536), "bfloat16", 0x400000)
    p_th = _FakeTorchBuf((256,), "float32", 0x500000)
    s_th = _FakeTorchBuf((2,), "float32", 0x600000)

    def _probe(x_t: Any, p_t: Any, s_t: Any, *, sleek_h: int, torch_h: int, cap: int, stream: Any) -> int:
        events.clear()
        state["sleek_h"] = sleek_h
        state["torch_h"] = torch_h
        monkeypatch.setattr(_capture, "depth", cap)
        launch_nvfp4_amax(x_t, p_t, s_t, rows=8, cols=1536, nk_part=nk_part, nk_fin=nk_fin, stream=stream)
        assert len(events) == 1 and events[0][0] == "part", f"expected single-CTA 1-launch, got {events}"
        assert events[0][2] == (x_t, s_t)
        return events[0][1]

    # S1a: sleek=0, torch=TS, cap=0, explicit stream=0 / default_stream() -> 0
    for st0 in (0, C.Stream(handle=0), fake_torch_mod.cuda.default_stream()):
        assert _probe(x_th, p_th, s_th, sleek_h=0, torch_h=TORCH_TS, cap=0, stream=st0) == 0

    # S1b: sleek=S, torch=0, cap=0, explicit stream=0 / default_stream() -> 0 (NOT S!)
    for st0 in (0, C.Stream(handle=0), fake_torch_mod.cuda.default_stream()):
        assert _probe(x_sk, p_sk, s_sk, sleek_h=SLEEK_S, torch_h=0, cap=0, stream=st0) == 0

    # S1c: sleek=S, torch=TS, cap=0, explicit stream=0 / default_stream() -> 0 (NOT S, NOT TS!)
    for st0 in (0, C.Stream(handle=0), fake_torch_mod.cuda.default_stream()):
        assert _probe(x_th, p_th, s_th, sleek_h=SLEEK_S, torch_h=TORCH_TS, cap=0, stream=st0) == 0

    # S2a: sleek=S, torch=0, cap=0, stream=None -> S
    assert _probe(x_sk, p_sk, s_sk, sleek_h=SLEEK_S, torch_h=0, cap=0, stream=None) == SLEEK_S
    assert _probe(x_th, p_th, s_th, sleek_h=SLEEK_S, torch_h=0, cap=0, stream=None) == SLEEK_S

    # S2b: sleek=S, torch=TS, cap=0, stream=None -> S (Sleek wins over torch!)
    assert _probe(x_th, p_th, s_th, sleek_h=SLEEK_S, torch_h=TORCH_TS, cap=0, stream=None) == SLEEK_S
    assert _probe(x_sk, p_sk, s_th, sleek_h=SLEEK_S, torch_h=TORCH_TS, cap=0, stream=None) == SLEEK_S

    # S3: sleek=S, torch=0 or TS, cap=1, stream=None -> S + _capture.keep pins (cobj_part, x, s_buf)
    kept: list[Any] = []
    monkeypatch.setattr(_capture, "keep", lambda *objs: kept.extend(objs))
    for th_h in (0, TORCH_TS):
        kept.clear()
        assert _probe(x_th, p_th, s_th, sleek_h=SLEEK_S, torch_h=th_h, cap=1, stream=None) == SLEEK_S
        assert nk_part._cobj in kept and x_th in kept and s_th in kept
        assert nk_fin._cobj not in kept

    # S4: explicit stream=s2 -> s2 regardless of ambient Sleek / torch streams
    for st2 in (EXPLICIT_S2, C.Stream(handle=EXPLICIT_S2), _FakeTorchStream(EXPLICIT_S2)):
        assert _probe(x_th, p_th, s_th, sleek_h=SLEEK_S, torch_h=TORCH_TS, cap=0, stream=st2) == EXPLICIT_S2

    # S5: sleek=0, torch=TS, cap=0, stream=None -> TS for torch / mixed live tensors, 0 for Sleek-only live tensors
    assert _probe(x_th, p_th, s_th, sleek_h=0, torch_h=TORCH_TS, cap=0, stream=None) == TORCH_TS
    assert _probe(x_sk, p_sk, s_th, sleek_h=0, torch_h=TORCH_TS, cap=0, stream=None) == TORCH_TS
    assert _probe(x_th, p_sk, s_sk, sleek_h=0, torch_h=TORCH_TS, cap=0, stream=None) == TORCH_TS
    assert _probe(x_sk, p_sk, s_sk, sleek_h=0, torch_h=TORCH_TS, cap=0, stream=None) == 0
    # Unreferenced torch part_buf on 1-launch path must NOT pull Sleek (x, s_buf) onto torch stream
    assert _probe(x_sk, p_th, s_sk, sleek_h=0, torch_h=TORCH_TS, cap=0, stream=None) == 0


# ---------------------------------------------------------------------------
# 2. 6-Target Compile + 0-Spill + Fence/PDL Lint Gate
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_nvfp4_amax_part_6target_compile_zero_spill_and_lint() -> None:
    """Compile all 9 nvfp4_amax_part (3 dtypes x 3 RHT modes) across all 6 Blackwell targets: 0 B spills, clean lint."""
    pytest.importorskip("cutlass")
    import sleek_ptx
    from sleek.quant._blockscaled import _NVFP4_FILE, _NVFP4_MOD

    specs: list[dict[str, Any]] = []
    for tgt in SIX_TARGETS:
        for dt in ("bfloat16", "float16", "float32"):
            for mode in ("none", "row", "col"):
                fk, name = nvfp4_amax_part_spec(tgt, in_dtype=dt, rht_mode=mode, pdl=True)
                assert name.startswith("sleek_nvfp4_amax_part_s1_") and fk["write_sbuf_if_single_cta"] is True
                specs.append(
                    dict(
                        mod_name=_NVFP4_MOD,
                        qualname="make_nvfp4_amax_part",
                        factory_kwargs=fk,
                        target=tgt,
                        name=name,
                        allow_spill=False,
                        mod_file=str(_NVFP4_FILE),
                    )
                )

    arts = precompile_cute_factories(specs)
    assert len(arts) == len(specs)
    for art in arts:
        assert art.stack_bytes == 0, f"{art.name}@{art.target}: stack_bytes={art.stack_bytes}"
        lint = art.lint or {}
        assert lint.get("lint") in ("pass", "vacuous"), f"{art.name}@{art.target}: fence_lint={lint}"
        assert lint.get("pdl_lint") == "pass", f"{art.name}@{art.target}: pdl_lint={lint}"
        ptx = dsl_ptx_for(art)
        assert "st.global.v2.f32" in ptx, f"{art.name}@{art.target}: missing single-CTA direct sbuf st.global.v2.f32"
        pdl_rep = sleek_ptx.pdl_lint_text(ptx)
        assert pdl_rep.get("verdict") == "pass" and pdl_rep.get("entry_wait_ok") is True, (art.name, pdl_rep)


@pytest.mark.compile
def test_make_nvfp4_amax_part_default_kwargs_stays_2stage_compile() -> None:
    """Default make_nvfp4_amax_part() (write_sbuf_if_single_cta=False) emits ZERO st.global.v2.f32 and stays 2-stage safe."""
    pytest.importorskip("cutlass")
    from sleek.quant._blockscaled import _NVFP4_FILE, _NVFP4_MOD

    # 1. Truly empty factory_kwargs={} -> exercises default write_sbuf_if_single_cta=False
    art_def = compile_cute_factory_aot(
        _NVFP4_MOD,
        "make_nvfp4_amax_part",
        factory_kwargs={},
        target="sm_120a",
        name="test_legacy_default_nvfp4_amax_part",
        allow_spill=False,
        mod_file=str(_NVFP4_FILE),
    )
    assert art_def.stack_bytes == 0
    ptx_def = dsl_ptx_for(art_def)
    assert "st.global.v2.f32" not in ptx_def
    assert "st.global.f32" in ptx_def

    # 2. Explicit nvfp4_amax_part_spec(..., write_sbuf_if_single_cta=False) across all 3 RHT modes
    specs: list[dict[str, Any]] = []
    for mode in ("none", "row", "col"):
        fk, name = nvfp4_amax_part_spec(
            "sm_120a", in_dtype="bfloat16", rht_mode=mode, pdl=True, write_sbuf_if_single_cta=False
        )
        assert name == f"sleek_nvfp4_amax_part_bfloat16_{mode}_pdl"
        assert fk["write_sbuf_if_single_cta"] is False
        specs.append(
            dict(
                mod_name=_NVFP4_MOD,
                qualname="make_nvfp4_amax_part",
                factory_kwargs=fk,
                target="sm_120a",
                name=name,
                allow_spill=False,
                mod_file=str(_NVFP4_FILE),
            )
        )
    arts = precompile_cute_factories(specs)
    for art in arts:
        assert art.stack_bytes == 0
        ptx = dsl_ptx_for(art)
        assert "st.global.v2.f32" not in ptx, f"{art.name}: unexpected st.global.v2.f32 on 2-stage spec"
        assert "st.global.f32" in ptx


@pytest.mark.compile
def test_l1na_decode_gemvs_6target_compile_zero_spill_and_lint() -> None:
    """Compile L1::no_allocate MXFP8, NVFP4, and multi_linear GEMVs across all 6 Blackwell targets."""
    pytest.importorskip("cutlass")
    import sleek_ptx

    specs: list[dict[str, Any]] = []
    meta: list[tuple[str, bool, bool]] = []  # (target, expect_l2, is_smem)
    for tgt in SIX_TARGETS:
        use_l2 = supports_l2_256b_hint(tgt)
        for qn, extra in (
            ("make_mxfp8_gemv_kernel", {"v8_256b": False}),
            ("make_nvfp4_modelopt_gemv_kernel", {}),
        ):
            for bt, wpr, sw, epi in (
                (1, 1, 32, "none"),
                (1, 2, 32, "none"),
                (1, 1, 16, "res_add"),
                (4, 1, 32, "none"),
                (4, 2, 32, "none"),
                (8, 1, 32, "none"),
                (8, 2, 32, "res_add"),
            ):
                fk = dict(
                    x_dtype="bfloat16",
                    bias_dtype="none",
                    b_tile=bt,
                    pdl=True,
                    epilogue=epi,
                    warps_per_row=wpr,
                    subwarp=sw,
                    use_clc=False,
                    l2_256b=use_l2,
                    **extra,
                )
                is_smem = bt > 1
                specs.append(
                    dict(
                        mod_name=_CUTE_GEMV_MOD,
                        qualname=qn,
                        factory_kwargs=fk,
                        target=tgt,
                        name=f"sleek_v023_{qn}_{tgt}_bt{bt}_w{wpr}_s{sw}_{epi}",
                        max_regs=(64 if is_smem else None),
                        allow_spill=False,
                        mod_file=str(_CUTE_GEMV_FILE),
                    )
                )
                meta.append((tgt, use_l2, is_smem))
            if supports_clc(tgt):
                fk_clc = dict(
                    x_dtype="bfloat16",
                    bias_dtype="none",
                    b_tile=1,
                    pdl=True,
                    epilogue="none",
                    warps_per_row=1,
                    subwarp=32,
                    use_clc=True,
                    l2_256b=use_l2,
                    **extra,
                )
                specs.append(
                    dict(
                        mod_name=_CUTE_GEMV_MOD,
                        qualname=qn,
                        factory_kwargs=fk_clc,
                        target=tgt,
                        name=f"sleek_v023_{qn}_{tgt}_clc",
                        allow_spill=False,
                        mod_file=str(_CUTE_GEMV_FILE),
                    )
                )
                meta.append((tgt, use_l2, False))

        for ml_sp in list_multi_linear_aot_specs(tgt, pdl=True):
            specs.append(ml_sp)
            meta.append((tgt, use_l2, ml_sp["factory_kwargs"]["b_tile"] > 1))

    arts = precompile_cute_factories(specs)
    assert len(arts) == len(specs)
    for (tgt, expect_l2, is_smem), art in zip(meta, arts, strict=True):
        assert art.stack_bytes == 0, f"{art.name}@{tgt}: stack_bytes={art.stack_bytes}"
        if is_smem:
            assert art.regs is not None and art.regs <= 64, f"{art.name}@{tgt}: regs={art.regs} > 64"
        lint = art.lint or {}
        assert lint.get("lint") != "fail", f"{art.name}@{tgt}: fence_lint failed: {lint}"
        assert lint.get("pdl_lint") == "pass", f"{art.name}@{tgt}: pdl_lint failed: {lint}"
        ptx = dsl_ptx_for(art)
        if expect_l2:
            assert "ld.global.nc.L1::no_allocate.L2::256B.v4.b32" in ptx, f"{art.name}@{tgt}: missing L1na+L2::256B"
        else:
            assert "ld.global.nc.L1::no_allocate.v4.b32" in ptx, f"{art.name}@{tgt}: missing L1::no_allocate"
            assert "L2::256B" not in ptx, f"{art.name}@{tgt}: unexpected L2::256B on {tgt}"
        pdl_rep = sleek_ptx.pdl_lint_text(ptx)
        assert pdl_rep.get("verdict") == "pass" and pdl_rep.get("entry_wait_ok") is True, (art.name, pdl_rep)


# ---------------------------------------------------------------------------
# 3. Live GPU 0-Bit Parity, Edge Values, CUDAGraph & Offline AOT Tests
# ---------------------------------------------------------------------------


def _to_cuda_dt(arr_f32: np.ndarray, dt: str):
    if dt == "bfloat16":
        u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
        u16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
        return sleek.from_numpy(u16).view(sleek.bfloat16).to("cuda")
    if dt == "float16":
        return sleek.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float16)).to("cuda")
    return sleek.from_numpy(np.ascontiguousarray(arr_f32, dtype=np.float32)).to("cuda")


def _bits_u32(t) -> np.ndarray:
    return t.view(sleek.uint32).cpu().numpy()


def _raw_bits_np(t, dtype_str: str) -> np.ndarray:
    if dtype_str in ("bfloat16", "float16"):
        return t.view(sleek.uint16).cpu().numpy()
    return t.view(sleek.uint32).cpu().numpy()


@pytest.mark.gpu
@_SKIP_GPU
def test_nvfp4_amax_single_cta_zero_bit_parity_all_modes_and_edge_cases_gpu() -> None:
    """Verify 0-bit exact parity vs 2-stage control across all 3 modes, 3 dtypes, edge values & poisoned part_buf."""
    pytest.importorskip("cutlass")
    from sleek.quant._blockscaled import _NVFP4_FILE, _NVFP4_MOD, get_nvfp4_amax_kernels

    tgt = str(resolve_target(None))
    use_pdl = supports_pdl(tgt)
    poison_val = np.uint32(0x7FC01234)
    poison_np = np.full((256,), poison_val, dtype=np.uint32)
    part_buf = sleek.empty((256,), dtype=sleek.float32, device="cuda")
    part_ctrl = sleek.empty((256,), dtype=sleek.float32, device="cuda")
    s_fast = sleek.empty((2,), dtype=sleek.float32, device="cuda")
    s_ctrl = sleek.empty((2,), dtype=sleek.float32, device="cuda")

    rng = np.random.default_rng(202302)

    for dt in ("bfloat16", "float16", "float32"):
        for mode in ("none", "row", "col"):
            fk_ctrl, _ = nvfp4_amax_part_spec(
                tgt, in_dtype=dt, rht_mode=mode, pdl=use_pdl, write_sbuf_if_single_cta=False
            )
            art_ctrl = compile_cute_factory_aot(
                _NVFP4_MOD,
                "make_nvfp4_amax_part",
                factory_kwargs=fk_ctrl,
                target=tgt,
                name=f"test_ctrl_nvfp4_amax_2stage_{dt}_{mode}",
                allow_spill=False,
                mod_file=str(_NVFP4_FILE),
            )
            nk_ctrl = CuteAotLauncher(art_ctrl, load_aot_cobject(art_ctrl))
            _, nk_fin = get_nvfp4_amax_kernels(tgt, in_dtype=dt, rht_mode=mode, pdl=use_pdl)

            if mode == "none":
                shapes = [(1, 17), (1, 256), (8, 1536), (16, 1024), (16, 1025), (32, 1024)]
            elif mode == "row":
                shapes = [(1, 16), (8, 256), (16, 256), (32, 256)]
            else:
                shapes = [(16, 128), (16, 256), (16, 512), (32, 256)]

            for r, c in shapes:
                arr = (rng.standard_normal((r, c)) * 1.75).astype(np.float32)
                x_d = _to_cuda_dt(arr, dt)
                part_buf.copy_(sleek.from_numpy(poison_np).view(sleek.float32).to("cuda"))

                launch_nvfp4_amax(x_d, part_buf, s_fast, rows=r, cols=c, in_dtype=dt, rht_mode=mode, pdl=use_pdl)
                launch_nvfp4_amax(
                    x_d, part_ctrl, s_ctrl, rows=r, cols=c, in_dtype=dt, rht_mode=mode,
                    nk_part=nk_ctrl, nk_fin=nk_fin, pdl=use_pdl,
                )
                C.synchronize()
                np.testing.assert_array_equal(
                    _bits_u32(s_fast), _bits_u32(s_ctrl), err_msg=f"0-bit mismatch dt={dt} mode={mode} shape={(r, c)}"
                )
                if nvfp4_amax_use_single_cta(r * c, rht_mode=mode, rows=r, cols=c, in_dtype=dt):
                    np.testing.assert_array_equal(
                        _bits_u32(part_buf), poison_np, err_msg=f"part_buf modified on single-CTA {dt}/{mode}/{(r, c)}"
                    )

            # Edge cases on small single-CTA tensor (16 x 128): zeros, subnormals, +-inf, NaN
            edge_r, edge_c = 16, 128
            edges: list[tuple[str, np.ndarray]] = [
                ("all_zeros", np.zeros((edge_r, edge_c), dtype=np.float32)),
                ("neg_zeros", np.full((edge_r, edge_c), -0.0, dtype=np.float32)),
                ("pos_inf", np.array([[np.inf] + [0.5] * (edge_c - 1)] + [[0.25] * edge_c] * (edge_r - 1), dtype=np.float32)),
                ("neg_inf", np.array([[0.25] * edge_c] * (edge_r - 1) + [[0.25] * (edge_c - 1) + [-np.inf]], dtype=np.float32)),
                ("nan_first", np.array([[np.nan] + [1.0] * (edge_c - 1)] + [[1.0] * edge_c] * (edge_r - 1), dtype=np.float32)),
                ("nan_last", np.array([[1.0] * edge_c] * (edge_r - 1) + [[1.0] * (edge_c - 1) + [np.nan]], dtype=np.float32)),
            ]
            if dt == "float32":
                # Below 1e-43 floor -> must clamp identically to finalize (s=1.0, inv=1.0)
                edges.append(("subnormal_1e-43", np.full((edge_r, edge_c), 1e-44, dtype=np.float32)))
                edges.append(("tiny_above_floor", np.full((edge_r, edge_c), 1e-40, dtype=np.float32)))
            elif dt == "bfloat16":
                edges.append(("bf16_subnormal", np.full((edge_r, edge_c), 1e-39, dtype=np.float32)))
            else:
                edges.append(("fp16_subnormal", np.full((edge_r, edge_c), 6e-8, dtype=np.float32)))

            for lbl, arr in edges:
                x_d = _to_cuda_dt(arr, dt)
                part_buf.copy_(sleek.from_numpy(poison_np).view(sleek.float32).to("cuda"))
                launch_nvfp4_amax(x_d, part_buf, s_fast, rows=edge_r, cols=edge_c, in_dtype=dt, rht_mode=mode, pdl=use_pdl)
                launch_nvfp4_amax(
                    x_d, part_ctrl, s_ctrl, rows=edge_r, cols=edge_c, in_dtype=dt, rht_mode=mode,
                    nk_part=nk_ctrl, nk_fin=nk_fin, pdl=use_pdl,
                )
                C.synchronize()
                np.testing.assert_array_equal(
                    _bits_u32(s_fast), _bits_u32(s_ctrl), err_msg=f"edge {lbl} mismatch dt={dt} mode={mode}"
                )
                np.testing.assert_array_equal(
                    _bits_u32(part_buf), poison_np, err_msg=f"edge {lbl} touched part_buf dt={dt} mode={mode}"
                )

            # Unaligned pointer check for rht_mode="none" (ptr % 32 != 0): both <= 2048 (1-launch) and > 2048 (2-stage)
            if mode == "none":
                base = _to_cuda_dt((rng.standard_normal((5000,)) * 2.0).astype(np.float32), dt)
                for n_un in (1024, 2048, 4096):
                    x_un = base[1 : 1 + n_un]
                    assert (int(x_un.data_ptr()) & 31) != 0
                    part_buf.copy_(sleek.from_numpy(poison_np).view(sleek.float32).to("cuda"))
                    launch_nvfp4_amax(x_un, part_buf, s_fast, rows=1, cols=n_un, in_dtype=dt, rht_mode="none", pdl=use_pdl)
                    launch_nvfp4_amax(
                        x_un, part_ctrl, s_ctrl, rows=1, cols=n_un, in_dtype=dt, rht_mode="none",
                        nk_part=nk_ctrl, nk_fin=nk_fin, pdl=use_pdl,
                    )
                    C.synchronize()
                    np.testing.assert_array_equal(
                        _bits_u32(s_fast), _bits_u32(s_ctrl), err_msg=f"unaligned n={n_un} dt={dt}"
                    )
                    if n_un <= 2048:
                        np.testing.assert_array_equal(_bits_u32(part_buf), poison_np)

            # numel == 0 check -> [1.0, 1.0] identically
            launch_nvfp4_amax(None, part_buf, s_fast, rows=0, cols=64, in_dtype=dt, rht_mode=mode, pdl=use_pdl)
            C.synchronize()
            np.testing.assert_array_equal(s_fast.cpu().numpy(), np.array([1.0, 1.0], dtype=np.float32))


@pytest.mark.gpu
@_SKIP_GPU
def test_nvfp4_amax_and_quantize_cudagraph_node_count_and_offline_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CUDAGraph node counts (1 node for small amax, 2 for large; 2 for small quantize_blockscaled) + offline AOT."""
    rng = np.random.default_rng(202303)
    part_buf = sleek.empty((256,), dtype=sleek.float32, device="cuda")
    s_buf = sleek.empty((2,), dtype=sleek.float32, device="cuda")

    # 1. Small amax (none, row, col) -> 1 graph node each + bit-exact replay
    for mode, (r, c) in (("none", (8, 1536)), ("row", (16, 256)), ("col", (16, 256))):
        x1 = _to_cuda_dt((rng.standard_normal((r, c)) * 1.5).astype(np.float32), "bfloat16")
        x2 = _to_cuda_dt((rng.standard_normal((r, c)) * 4.2).astype(np.float32), "bfloat16")
        x_buf = x1.clone()
        launch_nvfp4_amax(x_buf, part_buf, s_buf, rows=r, cols=c, in_dtype="bfloat16", rht_mode=mode)
        C.synchronize()

        g = C.CUDAGraph()
        with C.graph(g):
            launch_nvfp4_amax(x_buf, part_buf, s_buf, rows=r, cols=c, in_dtype="bfloat16", rht_mode=mode)
        assert g.nodes == 1, f"expected 1 graph node for single-CTA amax mode={mode} {(r, c)}, got {g.nodes}"

        x_buf.copy_(x2)
        g.replay()
        C.synchronize()
        got = _bits_u32(s_buf)

        s_ref = sleek.empty((2,), dtype=sleek.float32, device="cuda")
        launch_nvfp4_amax(x2, part_buf, s_ref, rows=r, cols=c, in_dtype="bfloat16", rht_mode=mode)
        C.synchronize()
        np.testing.assert_array_equal(got, _bits_u32(s_ref))

    # 2. Large amax (64x3072 = 196608) -> 2 graph nodes (part + finalize)
    x_lg = _to_cuda_dt((rng.standard_normal((64, 3072)) * 2.0).astype(np.float32), "bfloat16")
    launch_nvfp4_amax(x_lg, part_buf, s_buf, rows=64, cols=3072, in_dtype="bfloat16", rht_mode="none")
    C.synchronize()
    g_lg = C.CUDAGraph()
    with C.graph(g_lg):
        launch_nvfp4_amax(x_lg, part_buf, s_buf, rows=64, cols=3072, in_dtype="bfloat16", rht_mode="none")
    assert g_lg.nodes == 2, f"expected 2 graph nodes for large amax, got {g_lg.nodes}"

    # 3. quantize_blockscaled(NVFP4_RNE) on small (8, 1536) -> 2 graph nodes (1 amax + 1 quant), 0-bit replay + offline AOT
    xq1 = _to_cuda_dt((rng.standard_normal((8, 1536)) * 1.5).astype(np.float32), "bfloat16")
    xq2 = _to_cuda_dt((rng.standard_normal((8, 1536)) * 3.1).astype(np.float32), "bfloat16")
    xq_buf = xq1.clone()
    out_nv = quantize_blockscaled(xq_buf, NVFP4_RNE, workspace=part_buf)
    C.synchronize()

    # Verify SLEEK_AOT_OFFLINE=1 succeeds end-to-end with cached specs
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    g_q = C.CUDAGraph()
    with C.graph(g_q):
        quantize_blockscaled(xq_buf, NVFP4_RNE, out=out_nv, workspace=part_buf)
    assert g_q.nodes == 2, f"expected 2 graph nodes for small NVFP4 quantize_blockscaled, got {g_q.nodes}"

    xq_buf.copy_(xq2)
    g_q.replay()
    C.synchronize()
    ref_nv = quantize_blockscaled(xq2, NVFP4_RNE)
    C.synchronize()
    np.testing.assert_array_equal(out_nv.codes.view(sleek.uint8).cpu().numpy(), ref_nv.codes.view(sleek.uint8).cpu().numpy())
    np.testing.assert_array_equal(out_nv.scales.cpu().numpy(), ref_nv.scales.cpu().numpy())
    np.testing.assert_array_equal(_bits_u32(out_nv.tensor_scale), _bits_u32(ref_nv.tensor_scale))
    np.testing.assert_array_equal(_bits_u32(out_nv.inv_tensor_scale), _bits_u32(ref_nv.inv_tensor_scale))


@pytest.mark.gpu
@_SKIP_GPU
def test_l1na_mxfp8_nvfp4_multi_linear_gemv_parity_and_cudagraph_gpu() -> None:
    """Verify L1::no_allocate MXFP8, NVFP4, and multi_linear GEMVs maintain exact parity & CUDAGraph replay."""
    rng = np.random.default_rng(202304)
    N, K = 384, 1536

    # Build MXFP8 and NVFP4 weights via public packers
    w_mx_f32 = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
    w_mx_u8, sc_mx_u8 = Q.pack_mxfp8_np(w_mx_f32)
    w_mx_d = sleek.from_numpy(w_mx_u8).view(sleek.float8_e4m3fn).to("cuda")
    sc_mx_d = sleek.from_numpy(sc_mx_u8).to("cuda")
    w_mx_deq = Q.dequantize_mxfp8_np(w_mx_u8, sc_mx_u8)

    w_nv_f32 = (rng.standard_normal((N, K)) * 0.5).astype(np.float32)
    w_nv_u8, sc_nv_u8, s2_nv = Q.pack_nvfp4_modelopt_np(w_nv_f32)
    w_nv_d = sleek.from_numpy(w_nv_u8).to("cuda")
    sc_nv_d = sleek.from_numpy(sc_nv_u8).view(sleek.float8_e4m3fn).to("cuda")
    s2_nv_d = sleek.from_numpy(np.array(s2_nv, dtype=np.float32)).to("cuda")
    w_nv_deq = Q.dequantize_nvfp4_modelopt_np(w_nv_u8, sc_nv_u8, s2_nv)

    bias_f32 = (rng.standard_normal((N,)) * 0.1).astype(np.float32)
    bias_d = _to_cuda_dt(bias_f32, "bfloat16")

    for M in (1, 4, 8):
        x_f32 = (rng.standard_normal((M, K)) * 0.25).astype(np.float32)
        x_d = _to_cuda_dt(x_f32, "bfloat16")
        x_bf_f32 = (x_d.view(sleek.uint16).cpu().numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
        b_bf_f32 = (bias_d.view(sleek.uint16).cpu().numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)

        y_mx = Q.mxfp8_linear_infer(x_d, w_mx_d, sc_mx_d, bias=bias_d, split_k=1)
        y_nv = Q.nvfp4_modelopt_linear(x_d, w_nv_d, sc_nv_d, s2_nv_d, bias=bias_d, split_k=1)
        C.synchronize()

        ref_mx = x_bf_f32 @ w_mx_deq.T + b_bf_f32[None, :]
        ref_nv = x_bf_f32 @ w_nv_deq.T + b_bf_f32[None, :]
        got_mx = (y_mx.view(sleek.uint16).cpu().numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
        got_nv = (y_nv.view(sleek.uint16).cpu().numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
        np.testing.assert_allclose(got_mx, ref_mx, rtol=2e-2, atol=2e-2)
        np.testing.assert_allclose(got_nv, ref_nv, rtol=2e-2, atol=2e-2)

        # multi_linear_gemv across BF16 + MXFP8 + NVFP4 (0-bit parity vs standalone MXFP8/NVFP4)
        w_bf_d = _to_cuda_dt((rng.standard_normal((N, K)) * 0.5).astype(np.float32), "bfloat16")
        w_bf_f32 = (w_bf_d.view(sleek.uint16).cpu().numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
        out_bf = sleek.empty((M, N), dtype=sleek.bfloat16, device="cuda")
        out_mx = sleek.empty((M, N), dtype=sleek.bfloat16, device="cuda")
        out_nv = sleek.empty((M, N), dtype=sleek.bfloat16, device="cuda")
        desc_np, total_ctas = Q.build_multi_linear_desc(
            [
                {"fmt": "bf16", "N": N, "weight": w_bf_d, "out": out_bf},
                {"fmt": "mxfp8", "N": N, "weight": w_mx_d, "weight_scale": sc_mx_d, "bias": bias_d, "out": out_mx},
                {
                    "fmt": "nvfp4",
                    "N": N,
                    "weight": w_nv_d,
                    "weight_scale": sc_nv_d,
                    "weight_scale_2": s2_nv_d,
                    "bias": bias_d,
                    "out": out_nv,
                },
            ]
        )
        desc_d = sleek.from_numpy(desc_np).to("cuda")
        Q.multi_linear_gemv(x_d, desc_d, total_ctas, 3, use_clc=False)
        C.synchronize()
        got_bf = (out_bf.view(sleek.uint16).cpu().numpy().astype(np.uint32) << np.uint32(16)).view(np.float32)
        np.testing.assert_allclose(got_bf, x_bf_f32 @ w_bf_f32.T, rtol=2e-2, atol=2e-2)
        np.testing.assert_array_equal(_raw_bits_np(out_mx, "bfloat16"), _raw_bits_np(y_mx, "bfloat16"))
        np.testing.assert_array_equal(_raw_bits_np(out_nv, "bfloat16"), _raw_bits_np(y_nv, "bfloat16"))

    # CUDAGraph capture + replay on MXFP8 GEMV (M=1)
    x1 = _to_cuda_dt((rng.standard_normal((1, K)) * 0.25).astype(np.float32), "bfloat16")
    x2 = _to_cuda_dt((rng.standard_normal((1, K)) * 0.6).astype(np.float32), "bfloat16")
    x_buf = x1.clone()
    out_g = sleek.empty((1, N), dtype=sleek.bfloat16, device="cuda")
    Q.mxfp8_linear_infer(x_buf, w_mx_d, sc_mx_d, bias=bias_d, out=out_g)
    C.synchronize()

    g = C.CUDAGraph()
    with C.graph(g):
        Q.mxfp8_linear_infer(x_buf, w_mx_d, sc_mx_d, bias=bias_d, out=out_g)
    x_buf.copy_(x2)
    g.replay()
    C.synchronize()
    ref_g = Q.mxfp8_linear_infer(x2, w_mx_d, sc_mx_d, bias=bias_d)
    C.synchronize()
    np.testing.assert_array_equal(_raw_bits_np(out_g, "bfloat16"), _raw_bits_np(ref_g, "bfloat16"))
