# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-2 MXFP8 (row, col, dual) AOT compilation and zero-allocation runtime dispatch.

Compiles Layer-2 ``@sleek.dsl.kernel`` MX8 ``Program``s (``MX8``, ``MX8_E5M2``, ``MXFP8_FLAT``,
and ``MX8_E5M2.flat()``) through :func:`sleek._aot.compile_program_aot` +
:class:`sleek._aot.CuteAotLauncher` + :func:`sleek._aot.get_cached_aot_launcher`.

Strict Layer-2 DAG: imports only Layer 0..2 modules. Zero top-level ``cutlass``, ``cuda``,
``torch``, or ``numpy`` imports.
"""
from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any

from ... import _capture, _native
from ..._aot import (
    AotArtifact,
    CuteAotLauncher,
    compile_program_aot,
    get_cached_aot_launcher,
    load_aot_cobject,
    resolve_stream_handle,
)
from ..._tensor_checks import (
    _allocation_stream,
    _bump_version,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _pick_stream_ref,
    _record_foreign_stream,
)
from ...dsl._core.base import dt
from ...dsl._core.blockscaled import MX8, MX8_E5M2, MXFP8_FLAT, BlockScaled
from ...ptx import alloc_like, resolve_stream, resolve_target, supports_pdl
from ._tensor import BlockScaledTensor
from ._validation import (
    cutlass_128x4_scale_bytes,
    validate_mx8_col_quant,
    validate_mx8_dual_quant,
    validate_mx8_row_quant,
)

__all__ = [
    "build_mx8_program",
    "clear_mx8_launcher_cache",
    "get_mx8_launcher",
    "list_mx8_quant_configs",
    "quantize_mx8_col",
    "quantize_mx8_dual",
    "quantize_mx8_row",
]

_MX_RUNNER_LOCK = threading.Lock()
_MX_RUNNER_CACHE: dict[tuple[Any, ...], CuteAotLauncher] = {}

_MX_MODES = ("row", "col", "dual")
_MX_ROW_COL_IN_DTYPES = ("bfloat16", "float16", "float32")
_MX_DUAL_IN_DTYPES = ("bfloat16", "float16")
_MX_ELEM_DTYPES = ("float8_e4m3fn", "float8_e5m2")


def _normalize_mx_format(fmt: BlockScaled, *, mode: str, fn_name: str) -> tuple[BlockScaled, str]:
    """Validate and normalize an MXFP8 ``BlockScaled`` descriptor for ``mode``."""
    if not isinstance(fmt, BlockScaled):
        raise TypeError(f"{fn_name}: fmt must be a BlockScaled instance, got {type(fmt).__name__}")
    if fmt.is_2d_block or fmt.block_shape != (1, 32):
        raise ValueError(f"{fn_name}: MXFP8 requires block_shape=(1, 32), got {fmt.block_shape} ({fmt.name})")
    if fmt.scale != dt.e8m0:
        raise ValueError(f"{fn_name}: MXFP8 requires e8m0 scales, got {fmt.scale.name} ({fmt.name})")
    if fmt.rule != "mx":
        raise ValueError(f"{fn_name}: MXFP8 requires rule='mx', got {fmt.rule!r} ({fmt.name})")
    if fmt.rounding != "rn_satfinite":
        raise NotImplementedError(
            f"{fn_name}: MXFP8 rounding {fmt.rounding!r} is not supported (only 'rn_satfinite')"
        )
    if fmt.tensor_scale is not None:
        raise ValueError(f"{fn_name}: MXFP8 does not support tensor_scale={fmt.tensor_scale} ({fmt.name})")
    if fmt.elem == dt.e4m3:
        code_dt = "float8_e4m3fn"
    elif fmt.elem == dt.e5m2:
        code_dt = "float8_e5m2"
    else:
        raise NotImplementedError(
            f"{fn_name}: unsupported MX element dtype {fmt.elem.name!r} ({fmt.name}); "
            "expected float8_e4m3fn or float8_e5m2"
        )
    if mode == "row":
        if fmt.layout not in ("cutlass_128x4", "flat_2d"):
            raise ValueError(
                f"{fn_name}: unsupported MXFP8 row scale layout {fmt.layout!r}; "
                "expected 'cutlass_128x4' or 'flat_2d'"
            )
    else:
        if fmt.layout != "cutlass_128x4":
            raise ValueError(
                f"{fn_name}: MXFP8 {mode} quantization requires layout='cutlass_128x4', got {fmt.layout!r}"
            )
    return fmt, code_dt


def _mx_export_name(mode: str, in_dtype: str, code_dt: str, layout: str, use_pdl: bool) -> str:
    dt_tag = {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}[in_dtype]
    el_tag = "e4m3" if code_dt == "float8_e4m3fn" else "e5m2"
    lay_tag = "c128x4" if layout == "cutlass_128x4" else "flat2d"
    pdl_tag = "_pdl" if use_pdl else ""
    return f"sleek_mx8_{mode}_{dt_tag}_{el_tag}_{lay_tag}{pdl_tag}"


def _canonical_mx_bs(code_dt: str, layout: str) -> BlockScaled:
    base = MX8 if code_dt == "float8_e4m3fn" else MX8_E5M2
    if layout == "flat_2d":
        return MXFP8_FLAT if code_dt == "float8_e4m3fn" else MX8_E5M2.flat()
    return base


def build_mx8_program(
    mode: str,
    in_dtype: str,
    fmt: BlockScaled = MX8,
    *,
    pdl: bool = True,
):
    """Build a Layer-2 ``@sleek.dsl.kernel`` ``Program`` for MXFP8 row, col, or dual quantization."""
    m_norm = str(mode).strip().lower()
    if m_norm not in _MX_MODES:
        raise ValueError(f"build_mx8_program: unsupported mode {mode!r}; expected one of {_MX_MODES}")
    in_norm = str(in_dtype).strip().lower()
    allowed_in = _MX_DUAL_IN_DTYPES if m_norm == "dual" else _MX_ROW_COL_IN_DTYPES
    if in_norm not in allowed_in:
        raise ValueError(f"build_mx8_program({m_norm!r}): in_dtype must be in {allowed_in}, got {in_dtype!r}")
    norm_fmt, code_dt = _normalize_mx_format(fmt, mode=m_norm, fn_name="build_mx8_program")
    bs = _canonical_mx_bs(code_dt, norm_fmt.layout)

    from ...dsl._core.lang import BF16, F16, F32, Dim
    from ...dsl._core.mathform import kernel

    R, C = Dim("R"), Dim("C")
    in_spec = {"bfloat16": BF16, "float16": F16, "float32": F32}[in_norm]
    use_pdl = bool(pdl)
    pins = [({"pdl": True}, "pdl")] if use_pdl else []
    prog_name = _mx_export_name(m_norm, in_norm, code_dt, bs.layout, use_pdl)

    if m_norm == "row":
        def _mx_fn(x):
            return {"q": bs(x)}
    elif m_norm == "col":
        bs_col = bs.along(R)

        def _mx_fn(x):
            return {"q": bs_col(x)}
    else:
        bs_col = bs.along(R)

        def _mx_fn(x):
            return {"qr": bs(x), "qc": bs_col(x)}

    _mx_fn.__name__ = prog_name
    _mx_fn.__annotations__ = {"x": in_spec[R, C]}
    return kernel(pins=pins)(_mx_fn)


def _compile_mx_program_adapter(
    _mod_name: str,
    _qualname: str,
    *,
    factory_kwargs: dict[str, Any] | None = None,
    target: str,
    name: str,
    allow_spill: bool = False,
    mod_file: Any = None,
    cache_dir: str | Path | None = None,
    **_extra: Any,
) -> AotArtifact:
    del _mod_name, _qualname, mod_file, _extra
    fk = dict(factory_kwargs or {})
    mode = str(fk["mode"])
    in_dtype = str(fk["in_dtype"])
    code_dt = str(fk["code_dt"])
    layout = str(fk["layout"])
    use_pdl = bool(fk["pdl"])
    bs = _canonical_mx_bs(code_dt, layout)
    prog = build_mx8_program(mode, in_dtype, bs, pdl=use_pdl)
    art = compile_program_aot(prog, target=str(target), cache_dir=cache_dir)
    sb = art.stack_bytes
    if not allow_spill:
        if sb is None or isinstance(sb, bool) or not isinstance(sb, int) or sb != 0:
            raise RuntimeError(
                f"MX8 AOT kernel {name!r} ({target}): invalid or non-zero local-memory stack spill (STACK={sb!r})"
            )
    lint = art.lint
    if isinstance(lint, dict):
        if lint.get("lint") == "fail":
            raise RuntimeError(f"MX8 AOT kernel {name!r} ({target}): sleek-ptx fence_lint FAILED ({lint})")
        if lint.get("pdl_lint") == "fail":
            raise RuntimeError(f"MX8 AOT kernel {name!r} ({target}): sleek-ptx pdl_lint FAILED ({lint})")
    return art


def get_mx8_launcher(
    target: str,
    mode: str,
    in_dtype: str,
    fmt: BlockScaled = MX8,
    *,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
    cache: dict[Any, Any] | None = None,
    lock: Any | None = None,
    compile_fn: Any | None = None,
    load_fn: Any | None = None,
) -> CuteAotLauncher:
    """Return a cached :class:`CuteAotLauncher` for an MXFP8 row/col/dual ``Program``.

    Raises :class:`CaptureError` on an uncached miss during CUDA Graph capture.
    """
    m_norm = str(mode).strip().lower()
    if m_norm not in _MX_MODES:
        raise ValueError(f"get_mx8_launcher: unsupported mode {mode!r}; expected one of {_MX_MODES}")
    in_norm = str(in_dtype).strip().lower()
    allowed_in = _MX_DUAL_IN_DTYPES if m_norm == "dual" else _MX_ROW_COL_IN_DTYPES
    if in_norm not in allowed_in:
        raise ValueError(f"get_mx8_launcher({m_norm!r}): in_dtype must be in {allowed_in}, got {in_dtype!r}")
    norm_fmt, code_dt = _normalize_mx_format(fmt, mode=m_norm, fn_name="get_mx8_launcher")
    eff_target = str(target)
    use_pdl = bool(pdl) and supports_pdl(eff_target)
    export_name = _mx_export_name(m_norm, in_norm, code_dt, norm_fmt.layout, use_pdl)
    resolved_cd = str(Path(cache_dir).expanduser().resolve()) if cache_dir is not None else None
    ckey = ("mx8_prog", eff_target, m_norm, in_norm, code_dt, norm_fmt.layout, use_pdl, resolved_cd)
    return get_cached_aot_launcher(
        ckey,
        __name__,
        "build_mx8_program",
        {
            "mode": m_norm,
            "in_dtype": in_norm,
            "code_dt": code_dt,
            "layout": norm_fmt.layout,
            "pdl": use_pdl,
        },
        target=eff_target,
        export_name=export_name,
        allow_spill=False,
        pdl=use_pdl,
        cache_dir=cache_dir,
        cache=_MX_RUNNER_CACHE if cache is None else cache,
        lock=_MX_RUNNER_LOCK if lock is None else lock,
        compile_fn=_compile_mx_program_adapter if compile_fn is None else compile_fn,
        load_fn=load_aot_cobject if load_fn is None else load_fn,
    )


def clear_mx8_launcher_cache() -> None:
    """Clear the in-process MX8 AOT launcher cache (for testing)."""
    with _MX_RUNNER_LOCK:
        _MX_RUNNER_CACHE.clear()


def list_mx8_quant_configs() -> list[tuple[str, str, BlockScaled]]:
    """Return canonical ``(mode, in_dtype, fmt)`` MXFP8 quantization configs for audits & warmup."""
    configs: list[tuple[str, str, BlockScaled]] = []
    for in_dt in _MX_ROW_COL_IN_DTYPES:
        configs.append(("row", in_dt, MX8))
        configs.append(("row", in_dt, MX8_E5M2))
        configs.append(("row", in_dt, MXFP8_FLAT))
        configs.append(("col", in_dt, MX8))
        configs.append(("col", in_dt, MX8_E5M2))
    for in_dt in _MX_DUAL_IN_DTYPES:
        configs.append(("dual", in_dt, MX8))
        configs.append(("dual", in_dt, MX8_E5M2))
    return configs


def _validate_out_bst(
    out: Any,
    *,
    fmt: BlockScaled,
    expected_shape: tuple[int, int],
    expect_k_major: bool,
    arg_name: str,
    fn_name: str,
) -> tuple[Any, Any]:
    if not isinstance(out, BlockScaledTensor):
        raise TypeError(f"{fn_name}: {arg_name} must be a BlockScaledTensor or None, got {type(out).__name__}")
    ofmt = out.format
    if (
        ofmt.elem != fmt.elem
        or ofmt.scale != fmt.scale
        or ofmt.block_shape != fmt.block_shape
        or ofmt.layout != fmt.layout
        or ofmt.rule != fmt.rule
    ):
        raise ValueError(
            f"{fn_name}: {arg_name}.format ({ofmt.name}, elem={ofmt.elem.name}, layout={ofmt.layout!r}) "
            f"does not match requested format ({fmt.name}, elem={fmt.elem.name}, layout={fmt.layout!r})"
        )
    if out.logical_shape != expected_shape:
        raise ValueError(
            f"{fn_name}: {arg_name}.logical_shape {out.logical_shape} != expected {expected_shape}"
        )
    if out.is_k_major != expect_k_major:
        raise ValueError(
            f"{fn_name}: {arg_name}.is_k_major={out.is_k_major} != expected {expect_k_major}"
        )
    return out.codes, out.scales


def _check_primary_if_device(items: list[tuple[str, Any]], fn_name: str) -> None:
    with_dev = [(nm, t) for nm, t in items if t is not None and getattr(t, "device", None) is not None]
    if with_dev:
        dev_idx = _check_same_cuda_device(with_dev, fn_name)
        _check_primary_cuda_device(dev_idx, fn_name)


def _zero_fresh_scale_buf(buf: Any, st_handle: int) -> None:
    if callable(getattr(buf, "numel", None)):
        nbytes = int(buf.numel())
    elif hasattr(buf, "shape"):
        nbytes = math.prod(int(d) for d in buf.shape) if len(buf.shape) > 0 else 1
    else:
        nbytes = 0
    if nbytes > 0:
        if _capture.depth > 0:
            _capture.keep(buf)
        _native.memset(int(buf.data_ptr()), 0, 1, nbytes, stream=int(st_handle))


def quantize_mx8_row(
    x: Any,
    fmt: BlockScaled = MX8,
    *,
    out: BlockScaledTensor | None = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
    cache_dir: str | Path | None = None,
) -> BlockScaledTensor:
    """Quantize 2-D ``x: [M, K]`` (BF16/FP16/FP32) to row-wise 1x32 MXFP8 (``cutlass_128x4`` or ``flat_2d``)."""
    fn = "quantize_mx8_row"
    norm_fmt, code_dt = _normalize_mx_format(fmt, mode="row", fn_name=fn)
    q = None
    q_sf = None
    if out is not None:
        if not isinstance(out, BlockScaledTensor):
            raise TypeError(f"{fn}: out must be a BlockScaledTensor or None, got {type(out).__name__}")
        if hasattr(x, "shape") and len(x.shape) == 2:
            exp_sh = (int(x.shape[0]), int(x.shape[1]))
            q, q_sf = _validate_out_bst(
                out, fmt=norm_fmt, expected_shape=exp_sh, expect_k_major=True, arg_name="out", fn_name=fn
            )
        else:
            q, q_sf = out.codes, out.scales

    M, K, in_dt = validate_mx8_row_quant(
        x,
        q,
        q_sf,
        sf_layout=norm_fmt.layout,
        dtype_name=code_dt,
        capturing=(_capture.depth > 0),
    )
    live_items = [("x", x), ("q", q), ("q_sf", q_sf)]
    _check_primary_if_device(live_items, fn)

    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    runner = get_mx8_launcher(eff_target, "row", in_dt, norm_fmt, pdl=pdl, cache_dir=cache_dir)

    if out is None:
        sf_shape: tuple[int, ...] = (
            (M, K // 32) if norm_fmt.layout == "flat_2d" else (cutlass_128x4_scale_bytes(M, K // 32),)
        )
        with _allocation_stream(x, eff_stream) as foreign_ext:
            q = alloc_like(x, (M, K), dtype=code_dt)
            q_sf = alloc_like(x, sf_shape, dtype="uint8")
            _record_foreign_stream(q, foreign_ext)
            _record_foreign_stream(q_sf, foreign_ext)
        out = BlockScaledTensor(codes=q, scales=q_sf, format=norm_fmt, logical_shape=(M, K), block_axis=-1)

    has_pad = norm_fmt.layout == "cutlass_128x4" and ((M % 128) != 0 or ((K // 32) % 4) != 0)
    if has_pad:
        _zero_fresh_scale_buf(q_sf, st_handle)

    runner.launch(st_handle, x, q, q_sf, keep_tensors=(x, q, q_sf))
    _bump_version(q)
    _bump_version(q_sf)
    return out


def quantize_mx8_col(
    x: Any,
    fmt: BlockScaled = MX8,
    *,
    out: BlockScaledTensor | None = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
    cache_dir: str | Path | None = None,
) -> BlockScaledTensor:
    """Quantize 2-D ``x: [M, K]`` (BF16/FP16/FP32) to column-wise 32x1 MXFP8 (``cutlass_128x4`` only)."""
    fn = "quantize_mx8_col"
    norm_fmt, code_dt = _normalize_mx_format(fmt, mode="col", fn_name=fn)
    q = None
    q_sf = None
    if out is not None:
        if not isinstance(out, BlockScaledTensor):
            raise TypeError(f"{fn}: out must be a BlockScaledTensor or None, got {type(out).__name__}")
        if hasattr(x, "shape") and len(x.shape) == 2:
            exp_sh = (int(x.shape[0]), int(x.shape[1]))
            q, q_sf = _validate_out_bst(
                out, fmt=norm_fmt, expected_shape=exp_sh, expect_k_major=False, arg_name="out", fn_name=fn
            )
        else:
            q, q_sf = out.codes, out.scales

    M, K, in_dt = validate_mx8_col_quant(
        x,
        q,
        q_sf,
        sf_layout=norm_fmt.layout,
        dtype_name=code_dt,
        capturing=(_capture.depth > 0),
    )
    live_items = [("x", x), ("q", q), ("q_sf", q_sf)]
    _check_primary_if_device(live_items, fn)

    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    runner = get_mx8_launcher(eff_target, "col", in_dt, norm_fmt, pdl=pdl, cache_dir=cache_dir)

    if out is None:
        sf_shape = (cutlass_128x4_scale_bytes(K, M // 32),)
        with _allocation_stream(x, eff_stream) as foreign_ext:
            q = alloc_like(x, (M, K), dtype=code_dt)
            q_sf = alloc_like(x, sf_shape, dtype="uint8")
            _record_foreign_stream(q, foreign_ext)
            _record_foreign_stream(q_sf, foreign_ext)
        out = BlockScaledTensor(codes=q, scales=q_sf, format=norm_fmt, logical_shape=(M, K), block_axis=-2)

    has_pad = norm_fmt.layout == "cutlass_128x4" and ((K % 128) != 0 or ((M // 32) % 4) != 0)
    if has_pad:
        _zero_fresh_scale_buf(q_sf, st_handle)

    runner.launch(st_handle, x, q, q_sf, keep_tensors=(x, q, q_sf))
    _bump_version(q)
    _bump_version(q_sf)
    return out


def quantize_mx8_dual(
    x: Any,
    fmt: BlockScaled = MX8,
    *,
    out_row: BlockScaledTensor | None = None,
    out_col: BlockScaledTensor | None = None,
    pdl: bool = True,
    target: str | None = None,
    stream: Any = None,
    cache_dir: str | Path | None = None,
) -> tuple[BlockScaledTensor, BlockScaledTensor]:
    """Quantize 2-D ``x: [M, K]`` (BF16/FP16 only) to dual row + col MXFP8 in a single kernel launch."""
    fn = "quantize_mx8_dual"
    norm_fmt, code_dt = _normalize_mx_format(fmt, mode="dual", fn_name=fn)
    qr = qr_sf = qc = qc_sf = None
    if out_row is not None:
        if not isinstance(out_row, BlockScaledTensor):
            raise TypeError(f"{fn}: out_row must be a BlockScaledTensor or None, got {type(out_row).__name__}")
        if hasattr(x, "shape") and len(x.shape) == 2:
            exp_sh = (int(x.shape[0]), int(x.shape[1]))
            qr, qr_sf = _validate_out_bst(
                out_row, fmt=norm_fmt, expected_shape=exp_sh, expect_k_major=True, arg_name="out_row", fn_name=fn
            )
        else:
            qr, qr_sf = out_row.codes, out_row.scales
    if out_col is not None:
        if not isinstance(out_col, BlockScaledTensor):
            raise TypeError(f"{fn}: out_col must be a BlockScaledTensor or None, got {type(out_col).__name__}")
        if hasattr(x, "shape") and len(x.shape) == 2:
            exp_sh = (int(x.shape[0]), int(x.shape[1]))
            qc, qc_sf = _validate_out_bst(
                out_col, fmt=norm_fmt, expected_shape=exp_sh, expect_k_major=False, arg_name="out_col", fn_name=fn
            )
        else:
            qc, qc_sf = out_col.codes, out_col.scales

    M, K, in_dt = validate_mx8_dual_quant(
        x,
        qr,
        qc,
        qr_sf,
        qc_sf,
        sf_layout=norm_fmt.layout,
        dtype_name=code_dt,
        capturing=(_capture.depth > 0),
    )
    live_items = [("x", x), ("qr", qr), ("qc", qc), ("qr_sf", qr_sf), ("qc_sf", qc_sf)]
    _check_primary_if_device(live_items, fn)

    eff_target = str(resolve_target(target))
    stream_ref = _pick_stream_ref(live_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)
    st_handle = resolve_stream_handle(ref=stream_ref, stream=eff_stream)
    runner = get_mx8_launcher(eff_target, "dual", in_dt, norm_fmt, pdl=pdl, cache_dir=cache_dir)

    if out_row is None or out_col is None:
        with _allocation_stream(x, eff_stream) as foreign_ext:
            if out_row is None:
                qr = alloc_like(x, (M, K), dtype=code_dt)
                qr_sf = alloc_like(x, (cutlass_128x4_scale_bytes(M, K // 32),), dtype="uint8")
                _record_foreign_stream(qr, foreign_ext)
                _record_foreign_stream(qr_sf, foreign_ext)
                out_row = BlockScaledTensor(
                    codes=qr, scales=qr_sf, format=norm_fmt, logical_shape=(M, K), block_axis=-1
                )
            if out_col is None:
                qc = alloc_like(x, (M, K), dtype=code_dt)
                qc_sf = alloc_like(x, (cutlass_128x4_scale_bytes(K, M // 32),), dtype="uint8")
                _record_foreign_stream(qc, foreign_ext)
                _record_foreign_stream(qc_sf, foreign_ext)
                out_col = BlockScaledTensor(
                    codes=qc, scales=qc_sf, format=norm_fmt, logical_shape=(M, K), block_axis=-2
                )

    has_r_pad = norm_fmt.layout == "cutlass_128x4" and ((M % 128) != 0 or ((K // 32) % 4) != 0)
    has_c_pad = norm_fmt.layout == "cutlass_128x4" and ((K % 128) != 0 or ((M // 32) % 4) != 0)
    if has_r_pad:
        _zero_fresh_scale_buf(qr_sf, st_handle)
    if has_c_pad:
        _zero_fresh_scale_buf(qc_sf, st_handle)

    # Verified dual host(...) arg order: (x, qr, qr_sf, qc, qc_sf, stream)
    runner.launch(st_handle, x, qr, qr_sf, qc, qc_sf, keep_tensors=(x, qr, qr_sf, qc, qc_sf))
    _bump_version(qr)
    _bump_version(qr_sf)
    _bump_version(qc)
    _bump_version(qc_sf)
    assert out_row is not None and out_col is not None
    return out_row, out_col
