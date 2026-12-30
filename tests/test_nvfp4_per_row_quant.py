# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU, multi-target CuTe AOT compile/PTX, and live GPU tests for per-row NVFP4 quant & Split-K reduce."""
from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import sleek
import sleek.quant._blockscaled as bs_mod
import sleek.splitk as sk_mod
import sleek_ptx
from sleek import _native
from sleek._aot import compile_cute_factory_aot, dsl_ptx_for
from sleek._errors import CaptureError
from sleek.dsl import FP8_BLOCK_1X128, MX8, NVFP4, NVFP4_MODELOPT, NVFP4_RNE, NVFP4_SM103, QuantPolicy
from sleek.quant._blockscaled import (
    BlockScaledTensor,
    get_nvfp4_quant_row_per_row_kernel,
    list_nvfp4_quant_aot_specs,
    list_nvfp4_quant_per_row_aot_specs,
    nvfp4_quant_row_per_row_spec,
    nvfp4_scale_buffer_bytes,
    quantize_blockscaled,
    validate_nvfp4_per_row_quant,
    validate_splitk_reduce_scaled,
)
from sleek.splitk import (
    get_splitk_reduce_scaled_kernel,
    list_splitk_reduce_scaled_aot_specs,
    splitk_reduce_scaled,
    splitk_reduce_scaled_spec,
)

FOUR_TARGETS = ("sm_120a", "sm_100f", "sm_103a", "sm_107f")
PKG_ROOT = Path(__file__).resolve().parents[1] / "python" / "sleek"
_ENTRY_PARAMS_RE = re.compile(r"\.visible\s+\.entry\s+[^(]+\((.*?)\)\s*(?:\.|\{)", re.S)
_SHL9_RE = re.compile(r"shl\.b64\s+(%rd\d+),\s*(%rd\d+),\s*9;")
_REG_DEF_RE = re.compile(r"^\s*([a-z0-9_.]+)\s+(%rd\d+),\s*(.+);")


class _MockCudaTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        dtype: str,
        ptr: int,
        *,
        is_cuda: bool = True,
        contiguous: bool = True,
        readonly: bool = False,
        device: str = "cuda:0",
    ) -> None:
        self.shape = tuple(shape)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self._ptr = int(ptr)
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._ro = readonly
        self.device = device if is_cuda else "cpu"
        self.stream = None
        self.recorded_streams: list[Any] = []
        self._version = 0

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= int(d)
        return n

    def element_size(self) -> int:
        if self.dtype in ("float32", "int32", "uint32"):
            return 4
        if self.dtype in ("bfloat16", "float16", "uint16"):
            return 2
        return 1

    def data_ptr(self) -> int:
        return self._ptr

    def is_contiguous(self) -> bool:
        return self._contiguous

    def is_readonly(self) -> bool:
        return self._readonly

    def record_stream(self, st: Any) -> None:
        self.recorded_streams.append(st)


class _FakeTorchTensor(_MockCudaTensor):
    __module__ = "torch"


def _has_cuda() -> bool:
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return False
    try:
        return bool(sleek.cuda.is_available())
    except Exception:
        return False


def _f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u32 = np.asarray(x, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even to BF16, preserving NaN payload sign/quiet bit
    lsb = (u32 >> 16) & 1
    bias = np.uint32(0x7FFF) + lsb
    is_nan = (u32 & 0x7F800000 == 0x7F800000) & (u32 & 0x007FFFFF != 0)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + bias)
    return (rounded >> 16).astype(np.uint16)


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def _ue4m3_decode_lut() -> np.ndarray:
    lut = np.zeros(128, dtype=np.float32)
    for code in range(128):
        exp = (code >> 3) & 0xF
        mant = code & 0x7
        if exp == 0xF and mant == 0x7:
            lut[code] = np.nan
        elif exp == 0:
            lut[code] = (mant / 8.0) * (2.0**-6)
        else:
            lut[code] = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_UE4M3_LUT = _ue4m3_decode_lut()
_E2M1_VALS = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _cvt_f32_to_ue4m3_rne(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact match to ``cvt.rn.satfinite.e4m3x2.f32`` for non-negative inputs (clamped to 448, NaN->0x7F)."""
    arr = np.asarray(x, dtype=np.float32)
    codes = np.empty(arr.shape, dtype=np.uint8)
    decs = np.empty(arr.shape, dtype=np.float32)
    finite_lut = _UE4M3_LUT[:127]
    flat = arr.reshape(-1)
    fc = codes.reshape(-1)
    fd = decs.reshape(-1)
    for i, v in enumerate(flat):
        if np.isnan(v):
            fc[i] = 0x7F
            fd[i] = np.nan
        elif v >= 448.0:
            fc[i] = 0x7E
            fd[i] = np.float32(448.0)
        elif v <= 0.0:
            fc[i] = 0
            fd[i] = np.float32(0.0)
        else:
            hi = int(np.searchsorted(finite_lut, v, side="left"))
            if hi == 0:
                best = 0
            elif hi >= len(finite_lut):
                best = len(finite_lut) - 1
            else:
                lo = hi - 1
                dl = abs(float(v) - float(finite_lut[lo]))
                dh = abs(float(finite_lut[hi]) - float(v))
                if dl < dh:
                    best = lo
                elif dh < dl:
                    best = hi
                else:
                    best = lo if (lo & 1) == 0 else hi
            fc[i] = best
            fd[i] = finite_lut[best]
    return codes, decs


def _cvt_f32_to_e2m1_rne(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    sign = (arr.view(np.uint32) >> 31) & 1
    mag = np.abs(arr)
    out = np.zeros(arr.shape, dtype=np.uint8)
    flat_m = mag.reshape(-1)
    flat_s = sign.reshape(-1)
    flat_o = out.reshape(-1)
    for i, a in enumerate(flat_m):
        if np.isnan(a):
            flat_o[i] = 0
            continue
        if a >= 6.0:
            k = 7
        else:
            hi = int(np.searchsorted(_E2M1_VALS, a, side="left"))
            lo = max(0, hi - 1)
            dl = abs(float(a) - float(_E2M1_VALS[lo]))
            dh = abs(float(_E2M1_VALS[hi]) - float(a))
            if dl < dh:
                k = lo
            elif dh < dl:
                k = hi
            else:
                k = lo if (lo & 1) == 0 else hi
        flat_o[i] = int(k | (int(flat_s[i]) << 3))
    return out


def _ref_nvfp4_per_row(x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact bit-for-bit reference for per-row NVFP4 1x16 RTN (``cutlass_128x4``)."""
    x = np.asarray(x_f32, dtype=np.float32)
    M, K = x.shape
    G = K // 16
    gt = (K + 63) // 64
    m_tiles = (M + 127) // 128
    q = np.zeros((M, K // 2), dtype=np.uint8)
    sf = np.zeros((m_tiles * gt * 512,), dtype=np.uint8)
    sa = np.zeros((M,), dtype=np.float32)
    min_s = np.float32(2.0**-116)
    one = np.float32(1.0)
    six = np.float32(6.0)
    c2688 = np.float32(2688.0)

    for r in range(M):
        row = x[r]
        amax = np.float32(np.max(np.abs(row))) if not np.isnan(row).any() else np.float32(np.nan)
        if not (amax < np.float32(np.inf)):
            s_row = np.float32(np.nan)
            inv_s = np.float32(np.nan)
        else:
            s_raw = np.float32(amax / c2688)
            s_row = one if s_raw < min_s else s_raw
            inv_s = np.float32(one / s_row)
        sa[r] = s_row
        rt = r >> 7
        rl = r & 31
        pi = (r >> 5) & 3
        for g in range(G):
            blk = row[g * 16 : (g + 1) * 16]
            bmax = np.float32(np.max(np.abs(blk))) if not np.isnan(blk).any() else np.float32(np.nan)
            sf_raw = np.float32(np.float32(bmax / six) * inv_s)
            sf_code_arr, sf_dec_arr = _cvt_f32_to_ue4m3_rne(np.array([sf_raw], dtype=np.float32))
            sf_code = int(sf_code_arr[0])
            sf_dec = np.float32(sf_dec_arr[0])
            gtile = g >> 2
            gloc = g & 3
            off = (rt * gt + gtile) * 512 + rl * 16 + pi * 4 + gloc
            sf[off] = sf_code
            if sf_dec > np.float32(0.0):
                rsc = np.float32(inv_s / sf_dec)
                scaled = (blk * rsc).astype(np.float32)
            else:
                scaled = np.zeros(16, dtype=np.float32)
            nibs = _cvt_f32_to_e2m1_rne(scaled)
            q[r, g * 8 : (g + 1) * 8] = nibs[0::2] | (nibs[1::2] << 4)
    return q, sf, sa


def _assert_wide_u64_sf_tile_math(ptx: str, target: str, name: str) -> None:
    defs: dict[str, tuple[str, str]] = {}
    shl9_srcs: list[str] = []
    for raw in ptx.splitlines():
        line = raw.strip()
        m_shl = _SHL9_RE.search(line)
        if m_shl:
            shl9_srcs.append(m_shl.group(2))
        m_def = _REG_DEF_RE.match(line)
        if m_def:
            defs[m_def.group(2)] = (m_def.group(1), m_def.group(3))
    assert shl9_srcs, (target, name, "expected shl.b64 ..., 9 scale-tile offset")
    for src in shl9_srcs:
        assert src in defs, (target, name, f"missing defining instruction for {src}")
        op, operands = defs[src]
        assert not op.startswith("cvt."), (target, name, f"32-bit overflow risk: {src} <- {op} {operands}")
        if op in ("mul.wide.u32", "mad.wide.u32"):
            continue
        if op in ("mad.lo.s64", "mad.lo.u64"):
            op_regs = re.findall(r"%rd\d+", operands)
            assert len(op_regs) >= 2 and all(
                defs.get(r, ("", ""))[0] == "cvt.u64.u32" for r in op_regs[:2]
            ), (target, name, f"64-bit {op} {operands} multiplicands must come from cvt.u64.u32")
            continue
        assert op in ("add.s64", "add.u64"), (target, name, f"unexpected 64-bit tile op {op} {operands}")
        op_regs = re.findall(r"%rd\d+", operands)
        assert any(defs.get(r, ("", ""))[0] in ("mul.wide.u32", "mad.wide.u32") for r in op_regs), (
            target,
            name,
            f"scale-tile {src} ({op} {operands}) lacks 64-bit mul.wide.u32 / mad.wide.u32 producer",
        )


def _assert_ptx_artifact_clean(
    art: Any,
    *,
    expect_pdl: bool,
    expect_param_count: int,
    expect_wide_sf_tile: bool = False,
    forbid_v8_l2_256b: bool = False,
) -> str:
    assert not isinstance(art.stack_bytes, bool) and art.stack_bytes == 0, (art.target, art.name, art.stack_bytes)
    assert art.regs is not None and art.regs > 0, (art.target, art.name, art.regs)
    ptx = dsl_ptx_for(art)
    assert ptx and ".visible .entry" in ptx, (art.target, art.name)
    if forbid_v8_l2_256b and not sleek.ptx.supports_v8_256b(art.target):
        assert re.search(r"L2::256B\.v8", ptx) is None, (
            art.target,
            art.name,
            "SM10x-only 256-bit v8 L2 cache hint emitted on sm_120a",
        )
    reports = sleek_ptx.lint_text(ptx)
    diags = sleek_ptx.diagnostics(reports, strict=True)
    verdict = sleek_ptx.verdict(
        reports,
        strict=True,
        require_pdl_entry_wait=expect_pdl,
        pdl_expected=expect_pdl,
    )
    assert verdict != "fail" and not diags, (art.target, art.name, verdict, diags)
    pdl = sleek_ptx.pdl_lint_text(ptx)
    if expect_pdl:
        assert pdl["verdict"] == "pass" and pdl["entry_wait_ok"], (art.target, art.name, pdl)
    else:
        assert "griddepcontrol" not in ptx, (art.target, art.name)
    m = _ENTRY_PARAMS_RE.search(ptx)
    assert m is not None
    got_params = len(re.findall(r"\.param\b", m.group(1)))
    assert got_params == expect_param_count, (art.target, art.name, got_params, expect_param_count)
    if expect_wide_sf_tile:
        _assert_wide_u64_sf_tile_math(ptx, art.target, art.name)
    # Verify sleek-ptx CLI strict gate
    if hasattr(art, "ptx_path") and art.ptx_path is not None and Path(art.ptx_path).exists():
        ptx_target = str(art.ptx_path)
    else:
        ptx_target = None
    if ptx_target is not None:
        proc = subprocess.run(
            [sys.executable, "-m", "sleek_ptx", "check", "--max-stack", "0", "--strict", ptx_target],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (art.target, art.name, proc.stdout, proc.stderr)
    return ptx


# ---------------------------------------------------------------------------
# 1. CPU Spec, Validation, ABI, Cache-Key & Dispatch Tests
# ---------------------------------------------------------------------------


def test_per_row_specs_and_default_counts_preserved_cpu() -> None:
    # Default AOT spec counts preserved (10 / 18 / 6)
    assert len(list_nvfp4_quant_aot_specs("sm_120a", in_dtypes=("bfloat16",))) == 10
    assert (
        len(
            list_nvfp4_quant_aot_specs(
                "sm_120a",
                in_dtypes=("bfloat16",),
                include_rht=True,
                include_sr=True,
                include_single_emit=True,
            )
        )
        == 18
    )
    assert len(list_splitk_reduce_scaled_aot_specs("sm_120a")) == 6

    # Per-row opt-in appends cleanly
    with_pr = list_nvfp4_quant_aot_specs("sm_120a", in_dtypes=("bfloat16",), include_per_row=True)
    assert len(with_pr) == 11
    sk_with_pr = list_splitk_reduce_scaled_aot_specs("sm_120a", include_per_row=True)
    assert len(sk_with_pr) == 12
    assert len({sp["name"] for sp in sk_with_pr}) == 12

    # Spec helper keeps frontend_next out of factory_kwargs & gates .L2::256B off sm_120a
    for tgt, want_l2 in (("sm_120a", False), ("sm_100f", True), ("sm_103a", True), ("sm_107f", True)):
        fk, nm = nvfp4_quant_row_per_row_spec(tgt, "bfloat16", pdl=True)
        assert nm == "sleek_nvfp4_qrow_perrow_bfloat16_pdl"
        assert fk["use_l2"] is want_l2
        assert "frontend_next" not in fk
        sps = list_nvfp4_quant_per_row_aot_specs(tgt, in_dtypes=("bfloat16",), pdl=None)
        assert len(sps) == 1
        assert sps[0]["frontend_next"] is True
        assert sps[0]["factory_kwargs"] == fk
        assert sps[0]["name"] == nm

    fk_np, nm_np = nvfp4_quant_row_per_row_spec("sm_120a", "float32", pdl=False)
    assert nm_np == "sleek_nvfp4_qrow_perrow_float32"
    assert fk_np["pdl"] is False and fk_np["use_l2"] is False

    # Split-K scalar spec untouched vs rowsa spec distinct
    fk_sc, nm_sc = splitk_reduce_scaled_spec("sm_120a", dt_out="bfloat16", accum=True, pdl=True)
    assert fk_sc == {"dt_out": "bfloat16", "accum": True, "pdl": True}
    assert nm_sc == "sleek_splitk_reduce_scaled_bfloat16_accum_pdl"
    fk_pr, nm_pr = splitk_reduce_scaled_spec("sm_120a", dt_out="bfloat16", accum=True, pdl=True, per_row_sa=True)
    assert fk_pr == {"dt_out": "bfloat16", "accum": True, "pdl": True, "per_row_sa": True}
    assert nm_pr == "sleek_splitk_reduce_scaled_rowsa_bfloat16_accum_pdl"


def test_validate_nvfp4_per_row_quant_and_quantize_blockscaled_guards_cpu() -> None:
    bx = _MockCudaTensor((17, 64), "bfloat16", 0x100000)
    bq = _MockCudaTensor((17, 32), "uint8", 0x200000)
    bsf = _MockCudaTensor((nvfp4_scale_buffer_bytes(17, 64),), "uint8", 0x300000)
    bsa = _MockCudaTensor((17,), "float32", 0x400000)
    bsa_2d = _MockCudaTensor((17, 1), "float32", 0x400000)

    assert validate_nvfp4_per_row_quant(bx, bq, bsf, bsa, m=17, k=64) == (17, 64, 128)
    assert validate_nvfp4_per_row_quant(bx, bq, bsf, bsa_2d, m=17, k=64, sf_layout="sm103_8x4x4") == (17, 64, 128)

    with pytest.raises(NotImplementedError, match="flat_2d"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, bsa, m=17, k=64, sf_layout="flat_2d")
    with pytest.raises(ValueError, match="sf_layout"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, bsa, m=17, k=64, sf_layout="bogus")
    with pytest.raises(ValueError, match="k % 16"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, bsa, m=17, k=24)
    with pytest.raises(ValueError, match="0x7FFFFC00"):
        validate_nvfp4_per_row_quant(None, None, None, None, m=1, k=0x7FFFFC00 + 16)
    with pytest.raises(ValueError, match="m_pad"):
        validate_nvfp4_per_row_quant(None, None, None, None, m=0x7FFFFF81, k=64)
    with pytest.raises(ValueError, match="sa_out shape"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, _MockCudaTensor((1,), "float32", 0x400000), m=17, k=64)
    with pytest.raises(TypeError, match="float32"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, _MockCudaTensor((17,), "bfloat16", 0x400000), m=17, k=64)
    with pytest.raises(ValueError, match="4-byte aligned"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, _MockCudaTensor((17,), "float32", 0x400002), m=17, k=64)
    with pytest.raises(RuntimeError, match="read-only"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, _MockCudaTensor((17,), "float32", 0x400000, readonly=True), m=17, k=64)
    with pytest.raises(ValueError, match="overlap|alias"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, _MockCudaTensor((17,), "float32", 0x100000), m=17, k=64)
    with pytest.raises(CaptureError, match="sa_out"):
        validate_nvfp4_per_row_quant(bx, bq, bsf, None, m=17, k=64, capturing=True)

    # quantize_blockscaled fail-loud matrix for scale_granularity
    with pytest.raises(ValueError, match="scale_granularity"):
        quantize_blockscaled(bx, NVFP4_RNE, scale_granularity="invalid", target="sm_120a")
    with pytest.raises(ValueError, match="scale_granularity"):
        quantize_blockscaled(bx, NVFP4_RNE, scale_granularity=True, target="sm_120a")  # type: ignore[arg-type]
    for bad_fmt in (MX8, FP8_BLOCK_1X128, NVFP4_MODELOPT, NVFP4):
        with pytest.raises(NotImplementedError):
            quantize_blockscaled(bx, bad_fmt, scale_granularity="per_row", target="sm_120a")
    with pytest.raises(NotImplementedError, match="axis=-1"):
        quantize_blockscaled(bx, NVFP4_RNE, axis=-2, scale_granularity="per_row", target="sm_120a")
    with pytest.raises(NotImplementedError, match="dual=True"):
        quantize_blockscaled(bx, NVFP4_RNE, dual=True, scale_granularity="per_row", target="sm_120a")
    with pytest.raises(NotImplementedError, match="quant_block_shape"):
        quantize_blockscaled(
            bx,
            NVFP4_RNE,
            QuantPolicy(quant_block_shape=(16, 16)),
            scale_granularity="per_row",
            target="sm_120a",
        )
    with pytest.raises(NotImplementedError, match="transform"):
        quantize_blockscaled(
            bx,
            NVFP4_RNE,
            QuantPolicy(transform="h16_rht"),
            scale_granularity="per_row",
            target="sm_120a",
        )
    with pytest.raises(NotImplementedError, match="rounding"):
        quantize_blockscaled(
            bx,
            NVFP4_RNE,
            QuantPolicy(rounding="rs_satfinite"),
            scale_granularity="per_row",
            target="sm_120a",
        )

    # Pre-allocated out with non-None inv_tensor_scale rejected for per_row
    out_with_inv = BlockScaledTensor(
        codes=bq,
        scales=bsf,
        format=NVFP4_RNE,
        logical_shape=(17, 64),
        block_axis=-1,
        tensor_scale=bsa,
        inv_tensor_scale=_MockCudaTensor((1,), "float32", 0x400004),
    )
    with pytest.raises(ValueError, match="inv_tensor_scale must be None"):
        quantize_blockscaled(bx, NVFP4_RNE, scale_granularity="per_row", out=out_with_inv, target="sm_120a")


def test_per_row_quant_and_splitk_dispatch_abi_and_stream_ref_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[tuple[str, Any]] = []
    seen_keys: list[tuple[Any, ...]] = []
    TORCH_STREAM = 0xBEEF

    class _FakeStream:
        def __init__(self, h: int) -> None:
            self.cuda_stream = h

    class _FakeCobj:
        def __init__(self, params: tuple[str, ...]) -> None:
            self.params = params

    class _FakeRunner:
        def __init__(self, name: str, params: tuple[str, ...]) -> None:
            self.name = name
            self._cobj = _FakeCobj(params)

        def call(self, *args, stream=None, ref=None, keep_tensors=()):
            events.append(("call", self.name, args, None if stream is None else int(stream.cuda_stream)))

    @contextlib.contextmanager
    def _rec_alloc(ref_t: Any, eff_st: Any):
        events.append(("alloc_ctx", ref_t, None if eff_st is None else int(eff_st.cuda_stream)))
        yield None

    def _rec_alloc_like(ref_t: Any, sh: tuple[int, ...], dtype: str = "float32"):
        events.append(("alloc_like", ref_t, sh, dtype))
        return _MockCudaTensor(sh, dtype, 0x500000 + len(events) * 0x10000)

    monkeypatch.setattr(_native, "primary_device_ordinal", lambda: 7)
    monkeypatch.setattr(bs_mod, "resolve_stream", lambda ref=None, stream=None: _FakeStream(TORCH_STREAM))
    monkeypatch.setattr(bs_mod, "_allocation_stream", _rec_alloc)
    monkeypatch.setattr(bs_mod, "alloc_like", _rec_alloc_like)
    monkeypatch.setattr(bs_mod, "_check_primary_if_device", lambda *a, **kw: None)

    good_pr_params = (
        "uint64_t p0",
        "uint64_t p1",
        "uint64_t p2",
        "uint64_t p3",
        "uint32_t m",
        "uint32_t k",
        "int32_t gx",
        "cudaStream_t stream",
    )

    def _fake_get_nv4(ckey, qualname, fk, **kw):
        seen_keys.append(ckey)
        return _FakeRunner(kw["export_name"], good_pr_params)

    monkeypatch.setattr(bs_mod, "_get_nvfp4_runner", _fake_get_nv4)
    x_t = _FakeTorchTensor((17, 64), "bfloat16", 0x100000)
    out = quantize_blockscaled(x_t, NVFP4_RNE, scale_granularity="per_row", workspace=None, target="sm_120a")
    assert out.inv_tensor_scale is None
    assert out.tensor_scale.shape == (17,)
    assert out.tensor_scale.dtype == "float32"
    assert seen_keys[-1][0] == "nvfp4_qrow_perrow" and seen_keys[-1][1] == 7
    assert events[0][0] == "alloc_ctx" and events[0][1] is x_t and events[0][2] == TORCH_STREAM

    # ABI mismatch fails loud
    monkeypatch.setattr(
        bs_mod,
        "_get_nvfp4_runner",
        lambda ckey, qn, fk, **kw: _FakeRunner(kw["export_name"], good_pr_params[:-2] + ("cudaStream_t",)),
    )
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        get_nvfp4_quant_row_per_row_kernel("sm_120a", in_dtype="bfloat16")

    # splitk_reduce_scaled validation & dispatch (scalar vs per-row + stream_ref)
    b_part = _MockCudaTensor((4, 3, 5), "float32", 0x100000)
    b_out = _MockCudaTensor((3, 5), "float32", 0x200000)
    b_sa1 = _MockCudaTensor((1,), "float32", 0x300000)
    b_sa3 = _MockCudaTensor((3,), "float32", 0x300000)
    b_sb = _MockCudaTensor((1,), "float32", 0x310000)
    assert validate_splitk_reduce_scaled(
        b_part, b_out, _MockCudaTensor((0,), "float32", 0x300000), b_sb,
        split_k=4, numel=0, per_row_sa=True, row_cols=0
    ) == (4, 0, 0)
    with pytest.raises(ValueError, match="row_cols"):
        validate_splitk_reduce_scaled(b_part, b_out, b_sa3, b_sb, split_k=4, numel=15, per_row_sa=True, row_cols=0)
    with pytest.raises(ValueError, match="divisible"):
        validate_splitk_reduce_scaled(b_part, b_out, b_sa3, b_sb, split_k=4, numel=15, per_row_sa=True, row_cols=4)
    with pytest.raises(ValueError, match="fewer than required 3"):
        validate_splitk_reduce_scaled(b_part, b_out, b_sa1, b_sb, split_k=4, numel=15, per_row_sa=True, row_cols=5)

    sk_events: list[tuple[str, Any]] = []
    sk_keys: list[tuple[Any, ...]] = []
    sk_sc_params = (
        "uint64_t a", "uint64_t b", "uint64_t c", "uint64_t d",
        "uint32_t sk", "uint32_t n", "int32_t gx", "cudaStream_t st",
    )
    sk_pr_params = (
        "uint64_t a", "uint64_t b", "uint64_t c", "uint64_t d",
        "uint32_t sk", "uint32_t n", "uint32_t N", "int32_t gx", "cudaStream_t st",
    )

    def _fake_sk_get(key, qn, fk, name, target, **kw):
        sk_keys.append(key)
        return _FakeRunner(name, sk_pr_params if fk.get("per_row_sa") else sk_sc_params)

    monkeypatch.setattr(sk_mod, "_get_runner", _fake_sk_get)
    monkeypatch.setattr(sk_mod, "resolve_stream", lambda ref=None, stream=None: _FakeStream(TORCH_STREAM))
    monkeypatch.setattr(
        sk_mod,
        "_allocation_stream",
        lambda ref_t, eff_st: _rec_alloc(ref_t, eff_st),
    )
    monkeypatch.setattr(sk_mod, "alloc_like", _rec_alloc_like)
    monkeypatch.setattr(sk_mod, "_check_primary_if_device", lambda *a, **kw: None)
    monkeypatch.setattr(sk_mod, "launch_splitk_reduce_scaled", lambda *a, **kw: sk_events.append(("launch", a, kw)))

    foreign_sa = _FakeTorchTensor((3,), "float32", 0x300000)
    events.clear()
    splitk_reduce_scaled(b_part, foreign_sa, b_sb, target="sm_120a")
    assert events[0][0] == "alloc_ctx" and events[0][1] is foreign_sa and events[0][2] == TORCH_STREAM
    assert events[1][0] == "alloc_like" and events[1][1] is foreign_sa
    assert sk_events[-1][2]["per_row_sa"] is True and sk_events[-1][2]["row_cols"] == 5

    # M=1 / (1,) / (1,1) / () -> scalar dispatch
    for sc_sh in ((), (1,), (1, 1)):
        splitk_reduce_scaled(
            _MockCudaTensor((4, 1, 5), "float32", 0x100000),
            _MockCudaTensor(sc_sh, "float32", 0x300000),
            b_sb,
            target="sm_120a",
        )
        assert sk_events[-1][2]["per_row_sa"] is False

    # Rank-2 partials with per-row s_a rejected; mismatched s_a shape rejected
    with pytest.raises(ValueError, match="rank >= 3"):
        splitk_reduce_scaled(_MockCudaTensor((4, 12), "float32", 0x100000), b_sa3, b_sb, target="sm_120a")
    with pytest.raises(ValueError, match="per-row s_a shape"):
        splitk_reduce_scaled(b_part, _MockCudaTensor((2,), "float32", 0x300000), b_sb, target="sm_120a")

    # Runner cache key includes device ordinal and per_row_sa
    get_splitk_reduce_scaled_kernel("sm_120a", dt_out="float32", accum=False, pdl=True, per_row_sa=False)
    get_splitk_reduce_scaled_kernel("sm_120a", dt_out="float32", accum=False, pdl=True, per_row_sa=True)
    assert sk_keys[-2][1] == 7 and sk_keys[-2][-2] is False
    assert sk_keys[-1][1] == 7 and sk_keys[-1][-2] is True

    monkeypatch.setattr(sk_mod, "_get_runner", lambda key, qn, fk, name, target, **kw: _FakeRunner(name, sk_sc_params))
    with pytest.raises(RuntimeError, match="ABI mismatch"):
        get_splitk_reduce_scaled_kernel("sm_120a", per_row_sa=True)


# ---------------------------------------------------------------------------
# 2. Multi-Target PTX, 0 B Spills & strict sleek-ptx Checks (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", FOUR_TARGETS)
def test_per_row_quant_and_splitk_reduce_four_targets_zero_spills(target: str) -> None:
    nv_file = PKG_ROOT / "quant" / "_blockscaled" / "_nvfp4_cute.py"
    sk_file = PKG_ROOT / "splitk" / "_reduce_cute.py"
    jobs: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for pdl in (True, False):
        kw, nm = nvfp4_quant_row_per_row_spec(target, "bfloat16", pdl=pdl)
        jobs.append(
            (
                {
                    "mod_name": "sleek.quant._blockscaled._nvfp4_cute",
                    "qualname": "make_nvfp4_quant_row_1x16_per_row",
                    "factory_kwargs": kw,
                    "target": target,
                    "name": nm,
                    "mod_file": nv_file,
                },
                {
                    "expect_pdl": pdl,
                    "expect_param_count": 6,
                    "expect_wide_sf_tile": True,
                    "forbid_v8_l2_256b": (target == "sm_120a"),
                },
            )
        )
        for dt_out, accum in (("float32", False), ("bfloat16", True)):
            kw_s, nm_s = splitk_reduce_scaled_spec(target, dt_out=dt_out, accum=accum, pdl=pdl, per_row_sa=True)
            jobs.append(
                (
                    {
                        "mod_name": "sleek.splitk._reduce_cute",
                        "qualname": "make_splitk_reduce_scaled_kernel",
                        "factory_kwargs": kw_s,
                        "target": target,
                        "name": nm_s,
                        "mod_file": sk_file,
                    },
                    {"expect_pdl": pdl, "expect_param_count": 7},
                )
            )

    if target == "sm_120a":
        for dt_in in ("float16", "float32"):
            kw, nm = nvfp4_quant_row_per_row_spec(target, dt_in, pdl=True)
            jobs.append(
                (
                    {
                        "mod_name": "sleek.quant._blockscaled._nvfp4_cute",
                        "qualname": "make_nvfp4_quant_row_1x16_per_row",
                        "factory_kwargs": kw,
                        "target": target,
                        "name": nm,
                        "mod_file": nv_file,
                    },
                    {
                        "expect_pdl": True,
                        "expect_param_count": 6,
                        "expect_wide_sf_tile": True,
                        "forbid_v8_l2_256b": True,
                    },
                )
            )

    def _run_one(item: tuple[dict[str, Any], dict[str, Any]]):
        sp, meta = item
        art = compile_cute_factory_aot(
            sp["mod_name"],
            sp["qualname"],
            factory_kwargs=sp["factory_kwargs"],
            target=sp["target"],
            name=sp["name"],
            allow_spill=False,
            mod_file=sp["mod_file"],
            frontend_next=True,
        )
        return art, meta

    workers = 1 if os.environ.get("PYTEST_XDIST_WORKER") else 6
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_run_one, jobs))

    for art, meta in results:
        _assert_ptx_artifact_clean(art, **meta)


# ---------------------------------------------------------------------------
# 3. Live RTX 5070 Ti GPU Correctness, Outlier Isolation, Padding & CUDAGraph
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("K", [32, 64, 96, 256, 512, 1024, 1056, 3072, 12288])
def test_gpu_nvfp4_per_row_quant_shapes_outlier_and_padding_zero(K: int) -> None:
    rng = np.random.default_rng(1234 + K)
    M = 3 if K >= 3072 else 129
    x_raw = (rng.standard_normal((M, K)) * 1.5).astype(np.float32)
    x_u16 = _f32_to_bf16_u16(x_raw)
    x_ref_f32 = _bf16_u16_to_f32(x_u16)

    # Inject a 1e4 outlier in row 1 (must NOT perturb row 0 bit-for-bit!)
    x_out_u16 = x_u16.copy()
    x_out_u16[1, 0] = _f32_to_bf16_u16(np.array([1e4], dtype=np.float32))[0]
    x_out_ref = _bf16_u16_to_f32(x_out_u16)

    x_g = sleek.from_numpy(x_u16).view(sleek.bfloat16).to("cuda")
    x_out_g = sleek.from_numpy(x_out_u16).view(sleek.bfloat16).to("cuda")

    # Pre-allocate dirty scale buffer filled with 0x7F to prove padding CTAs zero [M, M_pad)
    sf_bytes = nvfp4_scale_buffer_bytes(M, K)
    dirty_sf = sleek.from_numpy(np.full((sf_bytes,), 0x7F, dtype=np.uint8)).to("cuda")
    pre_out = BlockScaledTensor(
        codes=sleek.empty((M, K // 2), dtype=sleek.float4_e2m1fn_x2, device="cuda"),
        scales=dirty_sf,
        format=NVFP4_RNE,
        logical_shape=(M, K),
        block_axis=-1,
        tensor_scale=sleek.empty((M,), dtype=sleek.float32, device="cuda"),
        inv_tensor_scale=None,
    )

    res_base = quantize_blockscaled(x_g, NVFP4_RNE, scale_granularity="per_row", out=pre_out)
    res_out = quantize_blockscaled(x_out_g, NVFP4_RNE, scale_granularity="per_row")
    sleek.cuda.synchronize()

    q0 = res_base.codes.view(sleek.uint8).cpu().numpy()
    sf0 = res_base.scales.cpu().numpy()
    sa0 = res_base.tensor_scale.cpu().numpy()
    q1 = res_out.codes.view(sleek.uint8).cpu().numpy()
    sf1 = res_out.scales.cpu().numpy()
    sa1 = res_out.tensor_scale.cpu().numpy()

    # Exact row-0 bit-identity under 1e4 outlier in row 1
    assert np.array_equal(q0[0], q1[0]), f"K={K}: row 0 codes perturbed by row 1 outlier"
    assert sa0[0].view(np.uint32) == sa1[0].view(np.uint32), f"K={K}: row 0 sa perturbed by row 1 outlier"
    gt = (K + 63) // 64
    for gtile in range(gt):
        assert np.array_equal(sf0[gtile * 512 : gtile * 512 + 4], sf1[gtile * 512 : gtile * 512 + 4])

    # Bit-exact parity vs CPU reference across all rows including tail masking & zeroed padding CTAs
    if K <= 1056 or M <= 3:
        rq, rsf, rsa = _ref_nvfp4_per_row(x_ref_f32)
        assert np.array_equal(q0, rq), f"K={K}: q mismatch vs ref"
        assert np.array_equal(sf0, rsf), f"K={K}: sf mismatch vs ref (includes padding zero check)"
        assert np.array_equal(sa0.view(np.uint32), rsa.view(np.uint32)), f"K={K}: sa mismatch vs ref"
        rq1, rsf1, rsa1 = _ref_nvfp4_per_row(x_out_ref)
        assert np.array_equal(q1, rq1)
        assert np.array_equal(sf1, rsf1)
        assert np.array_equal(sa1.view(np.uint32), rsa1.view(np.uint32))
    else:
        # Still verify all padding rows [M, M_pad) in sf0 are strictly 0x00!
        m_pad = ((M + 127) // 128) * 128
        for r in range(M, m_pad):
            rt, rl, pi = r >> 7, r & 31, (r >> 5) & 3
            for gtile in range(gt):
                off = (rt * gt + gtile) * 512 + rl * 16 + pi * 4
                assert np.all(sf0[off : off + 4] == 0), (K, r, gtile, sf0[off : off + 4])


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_nvfp4_per_row_special_values_dtypes_sm103_and_unaligned_v8_fallback() -> None:
    # 1. Special IEEE values per row: normal, 0.0, subnormal, +Inf, -Inf, NaN
    M, K = 6, 128
    x_np = np.zeros((M, K), dtype=np.float32)
    x_np[0] = np.linspace(-3.0, 3.0, K, dtype=np.float32)
    x_np[1] = 0.0
    x_np[2] = np.float32(1e-40)
    x_np[3] = 1.0
    x_np[3, 5] = np.float32(np.inf)
    x_np[4] = 1.0
    x_np[4, 7] = np.float32(-np.inf)
    x_np[5] = 1.0
    x_np[5, 9] = np.float32(np.nan)

    x_g = sleek.from_numpy(x_np).to("cuda")
    res = quantize_blockscaled(x_g, NVFP4_RNE, scale_granularity="per_row")
    sleek.cuda.synchronize()
    q = res.codes.view(sleek.uint8).cpu().numpy()
    sf = res.scales.cpu().numpy()
    sa = res.tensor_scale.cpu().numpy()
    rq, rsf, rsa = _ref_nvfp4_per_row(x_np)
    assert np.array_equal(q, rq)
    assert np.array_equal(sf, rsf)
    assert np.isfinite(sa[0]) and sa[0] > 0
    assert sa[1] == 1.0 and sa[2] == 1.0
    assert np.isnan(sa[3]) and np.isnan(sa[4]) and np.isnan(sa[5])
    # All active scale groups in Inf/NaN rows are 0x7F
    for r in (3, 4, 5):
        for gtile in range(K // 64):
            off = gtile * 512 + r * 16
            assert np.all(sf[off : off + 4] == 0x7F)

    # 2. float16 & float32 K > 1024 + NVFP4_SM103 layout bit-identity
    rng = np.random.default_rng(77)
    for dt_np, _dt_sl in ((np.float16, sleek.float16), (np.float32, sleek.float32)):
        arr = (rng.standard_normal((5, 2048)) * 0.5).astype(dt_np)
        xg = sleek.from_numpy(arr).to("cuda")
        out_cut = quantize_blockscaled(xg, NVFP4_RNE, scale_granularity="per_row")
        out_103 = quantize_blockscaled(
            xg, NVFP4_SM103, QuantPolicy(scale_rule="nv_rne"), scale_granularity="per_row"
        )
        sleek.cuda.synchronize()
        rq, rsf, rsa = _ref_nvfp4_per_row(arr.astype(np.float32))
        assert np.array_equal(out_cut.codes.view(sleek.uint8).cpu().numpy(), rq)
        assert np.array_equal(out_cut.scales.cpu().numpy(), rsf)
        assert np.array_equal(out_cut.tensor_scale.cpu().numpy().view(np.uint32), rsa.view(np.uint32))
        assert np.array_equal(out_103.codes.view(sleek.uint8).cpu().numpy(), rq)
        assert np.array_equal(out_103.scales.cpu().numpy(), rsf)

    # 3. 16B-aligned (NOT 32B-aligned) input view at K=3072 -> exercises Pass 1 non-v8 fallback
    K_big = 3072
    parent = _f32_to_bf16_u16((rng.standard_normal((3 * K_big + 8,)) * 1.2).astype(np.float32))
    p_g = sleek.from_numpy(parent).view(sleek.bfloat16).to("cuda")
    # Shift by 8 BF16 elements (16 bytes) -> 16B aligned, NOT 32B aligned
    x_un = p_g[8 : 8 + 3 * K_big].reshape(3, K_big)
    assert (int(x_un.data_ptr()) % 32) == 16
    out_un = quantize_blockscaled(x_un, NVFP4_RNE, scale_granularity="per_row")
    sleek.cuda.synchronize()
    rq, rsf, rsa = _ref_nvfp4_per_row(_bf16_u16_to_f32(parent[8 : 8 + 3 * K_big].reshape(3, K_big)))
    assert np.array_equal(out_un.codes.view(sleek.uint8).cpu().numpy(), rq)
    assert np.array_equal(out_un.scales.cpu().numpy(), rsf)
    assert np.array_equal(out_un.tensor_scale.cpu().numpy().view(np.uint32), rsa.view(np.uint32))


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
@pytest.mark.parametrize("N", [64, 65, 67, 130])
@pytest.mark.parametrize("accum", [False, True])
def test_gpu_splitk_reduce_scaled_per_row_sa(N: int, accum: bool) -> None:
    rng = np.random.default_rng(900 + N + int(accum))
    sk, M = 5, 7
    part_np = rng.standard_normal((sk, M, N)).astype(np.float32)
    sa_np = rng.uniform(0.25, 4.0, size=(M,)).astype(np.float32)
    sb_np = np.array([0.75], dtype=np.float32)
    base_np = rng.standard_normal((M, N)).astype(np.float32)

    part_g = sleek.from_numpy(part_np).to("cuda")
    sa_g = sleek.from_numpy(sa_np).to("cuda")
    sa2d_g = sa_g.reshape(M, 1)
    sb_g = sleek.from_numpy(sb_np).to("cuda")

    want_sum = np.zeros((M, N), dtype=np.float32)
    for s in range(sk):
        want_sum = (want_sum + part_np[s]).astype(np.float32)
    want_scaled = (want_sum * (sa_np[:, None] * sb_np[0])).astype(np.float32)
    want = (base_np + want_scaled).astype(np.float32) if accum else want_scaled

    for sa_in in (sa_g, sa2d_g):
        if accum:
            out_g = sleek.from_numpy(base_np.copy()).to("cuda")
            splitk_reduce_scaled(part_g, sa_in, sb_g, out=out_g, accum=True)
        else:
            out_g = splitk_reduce_scaled(part_g, sa_in, sb_g, out_dtype="float32")
        sleek.cuda.synchronize()
        np.testing.assert_allclose(out_g.cpu().numpy(), want, rtol=1e-6, atol=1e-6)

    # Also check bfloat16 output for non-accum
    if not accum:
        out_bf = splitk_reduce_scaled(part_g, sa_g, sb_g, out_dtype="bfloat16")
        sleek.cuda.synchronize()
        got_bf = _bf16_u16_to_f32(out_bf.view(sleek.uint16).cpu().numpy())
        np.testing.assert_allclose(got_bf, want, rtol=1e-2, atol=1e-2)


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_gpu_cudagraph_per_row_quant_and_splitk_reduce() -> None:
    rng = np.random.default_rng(2026)
    M, K, N, sk = 19, 3072, 67, 4
    x1 = sleek.from_numpy(_f32_to_bf16_u16((rng.standard_normal((M, K)) * 1.1).astype(np.float32))).view(
        sleek.bfloat16
    ).to("cuda")
    x2 = sleek.from_numpy(_f32_to_bf16_u16((rng.standard_normal((M, K)) * 2.3).astype(np.float32))).view(
        sleek.bfloat16
    ).to("cuda")
    x_buf = x1.clone()

    # Warm & pre-allocate
    out_q = quantize_blockscaled(x_buf, NVFP4_RNE, scale_granularity="per_row", workspace=None)
    part_g = sleek.from_numpy(rng.standard_normal((sk, M, N)).astype(np.float32)).to("cuda")
    sb_g = sleek.from_numpy(np.array([1.5], dtype=np.float32)).to("cuda")
    out_sk = splitk_reduce_scaled(part_g, out_q.tensor_scale, sb_g, out_dtype="float32")
    sleek.cuda.synchronize()

    # Poison scales with 0x7F before replay to prove graph replay re-zeroes padding CTAs
    out_q.scales.copy_(sleek.from_numpy(np.full(out_q.scales.shape, 0x7F, dtype=np.uint8)).to("cuda"))

    g = sleek.cuda.CUDAGraph()
    with sleek.cuda.graph(g):
        quantize_blockscaled(x_buf, NVFP4_RNE, scale_granularity="per_row", out=out_q, workspace=None)
        splitk_reduce_scaled(part_g, out_q.tensor_scale, sb_g, out=out_sk)

    x_buf.copy_(x2)
    g.replay()
    sleek.cuda.synchronize()

    ref_q = quantize_blockscaled(x2, NVFP4_RNE, scale_granularity="per_row")
    ref_sk = splitk_reduce_scaled(part_g, ref_q.tensor_scale, sb_g, out_dtype="float32")
    sleek.cuda.synchronize()

    assert np.array_equal(out_q.codes.view(sleek.uint8).cpu().numpy(), ref_q.codes.view(sleek.uint8).cpu().numpy())
    assert np.array_equal(out_q.scales.cpu().numpy(), ref_q.scales.cpu().numpy())
    assert np.array_equal(
        out_q.tensor_scale.cpu().numpy().view(np.uint32),
        ref_q.tensor_scale.cpu().numpy().view(np.uint32),
    )
    assert np.array_equal(out_sk.cpu().numpy().view(np.uint32), ref_sk.cpu().numpy().view(np.uint32))
