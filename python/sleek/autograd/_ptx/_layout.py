# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) layout kernels: ``gqa_fold_dkv``, ``qkv_split_transpose``, ``transpose_4d_12``."""
from __future__ import annotations

from typing import Any

from .._cute_w1a_rt import (
    _CuteAotKernel,
    compile_cute_w1a_cubin,
    generate_cute_w1a_ptx,
    load_cute_w1a_kernel,
)
from ._common import (
    cached_cubin,
    dtype_name,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)

_LAYOUT_DTYPES = ("bfloat16", "float16", "float32")
_LAYOUT_SUPPORTED_DTYPES = _LAYOUT_DTYPES


def _layout_elem_bytes(dt: str) -> int:
    if dt == "float32":
        return 4
    if dt in ("bfloat16", "float16"):
        return 2
    raise ValueError(f"Layout kernels support bfloat16/float16/float32, got {dt!r}")


def _validate_layout_dtype(dt: str, label: str) -> str:
    s = str(dt)
    if s not in _LAYOUT_SUPPORTED_DTYPES:
        raise ValueError(f"{label} supports bfloat16/float16/float32, got {dt!r}")
    return s


# Temporary import-compat stubs for `_fast_norms.py` during Wave 1 migration.
def _emit_copy_or_cast_scalar(*_args: Any, **_kwargs: Any) -> None:
    raise NotImplementedError("Removed in R122 Wave 1A: layout kernels now compile via CuTe DSL.")


def _emit_copy_or_cast_vec(*_args: Any, **_kwargs: Any) -> None:
    raise NotImplementedError("Removed in R122 Wave 1A: layout kernels now compile via CuTe DSL.")


def _emit_copy_or_cast_vec8(*_args: Any, **_kwargs: Any) -> None:
    raise NotImplementedError("Removed in R122 Wave 1A: layout kernels now compile via CuTe DSL.")


def _unwrap_arg(a: Any) -> Any:
    if isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str):
        return a[1]
    if hasattr(a, "data_ptr"):
        return int(a.data_ptr())
    return a


def _collect_tensors(args: list[Any]) -> tuple[Any, ...]:
    return tuple(
        a
        for a in args
        if not (isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], str)) and hasattr(a, "data_ptr")
    )


def _gqa_fold_launch_adapter(
    k: _CuteAotKernel,
    grid: tuple[int, ...],
    block: tuple[int, ...],
    args: list[Any],
    stream: Any,
) -> None:
    del block
    if len(args) != 6:
        raise TypeError(f"gqa_fold_dkv expects 6 kernel args, got {len(args)}")
    keep = _collect_tensors(args)
    ref = keep[0] if keep else None
    dk_in, dv_in, dk_out, dv_out, td4, ratio = (_unwrap_arg(x) for x in args)
    k.call(
        int(dk_in),
        int(dv_in),
        int(dk_out),
        int(dv_out),
        int(td4),
        int(ratio),
        int(grid[0]),
        int(grid[1]),
        stream=stream,
        ref=ref,
        keep_tensors=keep,
    )


def _qkv_launch_adapter(
    k: _CuteAotKernel,
    grid: tuple[int, ...],
    block: tuple[int, ...],
    args: list[Any],
    stream: Any,
) -> None:
    keep = _collect_tensors(args)
    ref = keep[0] if keep else None
    vals = [_unwrap_arg(x) for x in args]
    k.call(
        *vals,
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        stream=stream,
        ref=ref,
        keep_tensors=keep,
    )


# ---------------------------------------------------------------------------
# gqa_fold_dkv
# ---------------------------------------------------------------------------


def generate_gqa_fold_dkv_ptx(target: str = "sm_120a", pdl: bool = False) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for deterministic BF16 GQA dK/dV fold."""
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    return generate_cute_w1a_ptx(
        "make_gqa_fold_dkv",
        factory_kwargs={"pdl": use_pdl},
        target=tgt,
        name=f"w1a_gqa_fold_dkv_pdl{int(use_pdl)}",
    )


@cached_cubin(maxsize=16)
def compile_gqa_fold_dkv_cubin(
    target: str = "sm_120a",
    pdl: bool = False,
    allow_spill: bool = False,
    lint: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Compile CuTe-DSL ``gqa_fold_dkv`` on CPU and return ``(kname, cubin, stats, ptx)``."""
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    return compile_cute_w1a_cubin(
        "make_gqa_fold_dkv",
        factory_kwargs={"pdl": use_pdl},
        target=tgt,
        name=f"w1a_gqa_fold_dkv_pdl{int(use_pdl)}",
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


@cached_cubin(maxsize=16)
def _get_gqa_fold_dkv_cached(target: str, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    use_pdl = bool(pdl) and supports_pdl(target)
    return load_cute_w1a_kernel(
        "make_gqa_fold_dkv",
        factory_kwargs={"pdl": use_pdl},
        target=target,
        name=f"w1a_gqa_fold_dkv_pdl{int(use_pdl)}",
        pdl=use_pdl,
        allow_spill=allow_spill,
        launch_adapter=_gqa_fold_launch_adapter,
    )


def get_gqa_fold_dkv_kernel(
    target: str | None = None,
    pdl: bool = False,
    *,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    """Return cached Layer-2 CuTe-AOT ``gqa_fold_dkv`` kernel (with ``.launch(...)`` compat)."""
    tgt = str(resolve_target(target))
    return _get_gqa_fold_dkv_cached(tgt, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


# ---------------------------------------------------------------------------
# qkv_split_transpose_{fwd,bwd}
# ---------------------------------------------------------------------------


def generate_qkv_split_transpose_fwd_ptx(
    target: str,
    dt: str,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for ``qkv_split_transpose_fwd``."""
    eff_dt = _validate_layout_dtype(dt, "qkv_split_transpose_fwd")
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_v8 = supports_v8_256b(tgt)
    return generate_cute_w1a_ptx(
        "make_qkv_split_transpose_fwd",
        factory_kwargs={"dt": eff_dt, "pdl": use_pdl, "use_v8": use_v8},
        target=tgt,
        name=f"w1a_qkv_split_fwd_{eff_dt}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        max_regs=48,
    )


@cached_cubin(maxsize=32)
def compile_qkv_split_transpose_fwd_cubin(
    target: str,
    dt: str,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Compile CuTe-DSL ``qkv_split_transpose_fwd`` on CPU and return ``(kname, cubin, stats, ptx)``."""
    eff_dt = _validate_layout_dtype(dt, "qkv_split_transpose_fwd")
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_v8 = supports_v8_256b(tgt)
    return compile_cute_w1a_cubin(
        "make_qkv_split_transpose_fwd",
        factory_kwargs={"dt": eff_dt, "pdl": use_pdl, "use_v8": use_v8},
        target=tgt,
        name=f"w1a_qkv_split_fwd_{eff_dt}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        max_regs=48,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


def generate_qkv_split_transpose_bwd_ptx(
    target: str,
    dt_in: str,
    dt_out: str | None = None,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for ``qkv_split_transpose_bwd``."""
    eff_in = _validate_layout_dtype(dt_in, "qkv_split_transpose_bwd")
    eff_out = eff_in if dt_out is None else _validate_layout_dtype(dt_out, "qkv_split_transpose_bwd")
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_v8 = supports_v8_256b(tgt)
    return generate_cute_w1a_ptx(
        "make_qkv_split_transpose_bwd",
        factory_kwargs={"dt_in": eff_in, "dt_out": eff_out, "pdl": use_pdl, "use_v8": use_v8},
        target=tgt,
        name=f"w1a_qkv_split_bwd_{eff_in}_{eff_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        max_regs=48,
    )


@cached_cubin(maxsize=48)
def compile_qkv_split_transpose_bwd_cubin(
    target: str,
    dt_in: str,
    dt_out: str | None = None,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Compile CuTe-DSL ``qkv_split_transpose_bwd`` on CPU and return ``(kname, cubin, stats, ptx)``."""
    eff_in = _validate_layout_dtype(dt_in, "qkv_split_transpose_bwd")
    eff_out = eff_in if dt_out is None else _validate_layout_dtype(dt_out, "qkv_split_transpose_bwd")
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_v8 = supports_v8_256b(tgt)
    return compile_cute_w1a_cubin(
        "make_qkv_split_transpose_bwd",
        factory_kwargs={"dt_in": eff_in, "dt_out": eff_out, "pdl": use_pdl, "use_v8": use_v8},
        target=tgt,
        name=f"w1a_qkv_split_bwd_{eff_in}_{eff_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        max_regs=48,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


# ---------------------------------------------------------------------------
# transpose_4d_12
# ---------------------------------------------------------------------------


def generate_transpose_4d_12_ptx(
    target: str,
    dt_in: str,
    dt_out: str | None = None,
    *,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for ``transpose_4d_12``."""
    eff_in = _validate_layout_dtype(dt_in, "transpose_4d_12")
    eff_out = eff_in if dt_out is None else _validate_layout_dtype(dt_out, "transpose_4d_12")
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_v8 = supports_v8_256b(tgt)
    return generate_cute_w1a_ptx(
        "make_transpose_4d_12",
        factory_kwargs={"dt_in": eff_in, "dt_out": eff_out, "pdl": use_pdl, "use_v8": use_v8},
        target=tgt,
        name=f"w1a_transpose_4d_12_{eff_in}_{eff_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        max_regs=48,
    )


@cached_cubin(maxsize=48)
def compile_transpose_4d_12_cubin(
    target: str,
    dt_in: str,
    dt_out: str | None = None,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Compile CuTe-DSL ``transpose_4d_12`` on CPU and return ``(kname, cubin, stats, ptx)``."""
    eff_in = _validate_layout_dtype(dt_in, "transpose_4d_12")
    eff_out = eff_in if dt_out is None else _validate_layout_dtype(dt_out, "transpose_4d_12")
    tgt = str(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    use_v8 = supports_v8_256b(tgt)
    return compile_cute_w1a_cubin(
        "make_transpose_4d_12",
        factory_kwargs={"dt_in": eff_in, "dt_out": eff_out, "pdl": use_pdl, "use_v8": use_v8},
        target=tgt,
        name=f"w1a_transpose_4d_12_{eff_in}_{eff_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        max_regs=48,
        allow_spill=bool(allow_spill),
        lint=bool(lint),
    )


# ---------------------------------------------------------------------------
# Cached kernel getters & launchers
# ---------------------------------------------------------------------------


@cached_cubin(maxsize=32)
def _get_qkv_fwd_cached(target: str, dt: str, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    return load_cute_w1a_kernel(
        "make_qkv_split_transpose_fwd",
        factory_kwargs={"dt": dt, "pdl": use_pdl, "use_v8": use_v8},
        target=target,
        name=f"w1a_qkv_split_fwd_{dt}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        pdl=use_pdl,
        max_regs=48,
        allow_spill=allow_spill,
        launch_adapter=_qkv_launch_adapter,
    )


def get_qkv_split_transpose_fwd_kernel(
    target: str | None,
    dt: str,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    eff_dt = _validate_layout_dtype(dt, "qkv_split_transpose_fwd")
    return _get_qkv_fwd_cached(tgt, eff_dt, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


@cached_cubin(maxsize=48)
def _get_qkv_bwd_cached(target: str, dt_in: str, dt_out: str, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    return load_cute_w1a_kernel(
        "make_qkv_split_transpose_bwd",
        factory_kwargs={"dt_in": dt_in, "dt_out": dt_out, "pdl": use_pdl, "use_v8": use_v8},
        target=target,
        name=f"w1a_qkv_split_bwd_{dt_in}_{dt_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        pdl=use_pdl,
        max_regs=48,
        allow_spill=allow_spill,
        launch_adapter=_qkv_launch_adapter,
    )


def get_qkv_split_transpose_bwd_kernel(
    target: str | None,
    dt_in: str,
    dt_out: str | None = None,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    eff_in = _validate_layout_dtype(dt_in, "qkv_split_transpose_bwd")
    eff_out = eff_in if dt_out is None else _validate_layout_dtype(dt_out, "qkv_split_transpose_bwd")
    return _get_qkv_bwd_cached(tgt, eff_in, eff_out, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


@cached_cubin(maxsize=48)
def _get_t4d12_cached(target: str, dt_in: str, dt_out: str, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    return load_cute_w1a_kernel(
        "make_transpose_4d_12",
        factory_kwargs={"dt_in": dt_in, "dt_out": dt_out, "pdl": use_pdl, "use_v8": use_v8},
        target=target,
        name=f"w1a_transpose_4d_12_{dt_in}_{dt_out}_v{8 if use_v8 else 4}_pdl{int(use_pdl)}",
        pdl=use_pdl,
        max_regs=48,
        allow_spill=allow_spill,
        launch_adapter=_qkv_launch_adapter,
    )


def get_transpose_4d_12_kernel(
    target: str | None,
    dt_in: str,
    dt_out: str | None = None,
    *,
    pdl: bool = True,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    eff_in = _validate_layout_dtype(dt_in, "transpose_4d_12")
    eff_out = eff_in if dt_out is None else _validate_layout_dtype(dt_out, "transpose_4d_12")
    return _get_t4d12_cached(tgt, eff_in, eff_out, bool(pdl) and supports_pdl(tgt), bool(allow_spill))


def launch_qkv_split_transpose_fwd(
    qkv: Any,
    q: Any,
    k: Any,
    v: Any,
    *,
    b: int,
    t: int,
    hq: int,
    hkv: int,
    d: int,
    nk: Any | None = None,
    dt: str | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch CuTe-AOT PDL ``qkv_split_transpose`` forward kernel (zero-PyTorch, graph-safe)."""
    bi, ti, hqi, hkvi, di = int(b), int(t), int(hq), int(hkv), int(d)
    if bi <= 0 or ti <= 0 or di <= 0 or hqi <= 0 or hkvi <= 0:
        return
    eff_dt = dtype_name(qkv) if dt is None else str(dt)
    if nk is None:
        tgt = str(resolve_target(target))
        use_pdl = bool(pdl) and supports_pdl(tgt)
        nk = get_qkv_split_transpose_fwd_kernel(tgt, eff_dt, pdl=use_pdl)
    elem_b = _layout_elem_bytes(eff_dt)
    d_bytes = di * elem_b
    qkv_ptr = int(qkv.data_ptr())
    q_ptr = int(q.data_ptr())
    k_ptr = int(k.data_ptr())
    v_ptr = int(v.data_ptr())
    ptr_or = qkv_ptr | q_ptr | k_ptr | v_ptr
    allow_v8 = supports_v8_256b(nk.target)
    if allow_v8 and ((d_bytes % 32) == 0) and ((ptr_or & 31) == 0):
        use_v4 = 2
        bx = min(d_bytes // 32, 256)
    elif ((d_bytes % 16) == 0) and ((ptr_or & 15) == 0):
        use_v4 = 1
        bx = min(d_bytes // 16, 256)
    else:
        use_v4 = 0
        bx = min(di, 256)
    by = max(1, min(ti, 256 // bx))
    gx = (ti + by - 1) // by
    gy = min(hqi + 2 * hkvi, 65535)
    gz = min(bi, 65535)
    nk.call(
        qkv_ptr,
        q_ptr,
        k_ptr,
        v_ptr,
        bi,
        ti,
        hqi,
        hkvi,
        di,
        use_v4,
        gx,
        gy,
        gz,
        bx,
        by,
        stream=stream,
        ref=qkv,
        keep_tensors=(qkv, q, k, v),
    )


def launch_qkv_split_transpose_bwd(
    dq: Any | None,
    dk: Any | None,
    dv: Any | None,
    dqkv: Any,
    *,
    b: int,
    t: int,
    hq: int,
    hkv: int,
    d: int,
    nk: Any | None = None,
    dt_in: str | None = None,
    dt_out: str | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch CuTe-AOT PDL ``qkv_split_transpose`` backward kernel accepting nullable ``dq, dk, dv``."""
    bi, ti, hqi, hkvi, di = int(b), int(t), int(hq), int(hkv), int(d)
    if bi <= 0 or ti <= 0 or di <= 0 or hqi <= 0 or hkvi <= 0:
        return
    eff_dt_out = dtype_name(dqkv) if dt_out is None else str(dt_out)
    if dt_in is None:
        first_src = next((src for src in (dq, dk, dv) if src is not None), None)
        eff_dt_in = dtype_name(first_src) if first_src is not None else eff_dt_out
    else:
        eff_dt_in = str(dt_in)
    if nk is None:
        tgt = str(resolve_target(target))
        use_pdl = bool(pdl) and supports_pdl(tgt)
        nk = get_qkv_split_transpose_bwd_kernel(tgt, eff_dt_in, eff_dt_out, pdl=use_pdl)
    dq_ptr = int(dq.data_ptr()) if dq is not None else 0
    dk_ptr = int(dk.data_ptr()) if dk is not None else 0
    dv_ptr = int(dv.data_ptr()) if dv is not None else 0
    dqkv_ptr = int(dqkv.data_ptr())
    src_or = dq_ptr | dk_ptr | dv_ptr
    allow_v8 = supports_v8_256b(nk.target)
    if eff_dt_in == eff_dt_out:
        elem_b = _layout_elem_bytes(eff_dt_out)
        d_bytes = di * elem_b
        if allow_v8 and ((d_bytes % 32) == 0) and (((src_or | dqkv_ptr) & 31) == 0):
            use_v4 = 2
            vec_cnt = d_bytes // 32
        elif ((d_bytes % 16) == 0) and (((src_or | dqkv_ptr) & 15) == 0):
            use_v4 = 1
            vec_cnt = d_bytes // 16
        else:
            use_v4 = 0
            vec_cnt = di
    else:
        in_b = _layout_elem_bytes(eff_dt_in)
        out_b = _layout_elem_bytes(eff_dt_out)
        if (
            allow_v8
            and ((di % 8) == 0)
            and ((src_or & (8 * in_b - 1)) == 0)
            and ((dqkv_ptr & (8 * out_b - 1)) == 0)
        ):
            use_v4 = 2
            vec_cnt = di // 8
        elif ((di % 4) == 0) and ((src_or & (4 * in_b - 1)) == 0) and ((dqkv_ptr & (4 * out_b - 1)) == 0):
            use_v4 = 1
            vec_cnt = di // 4
        else:
            use_v4 = 0
            vec_cnt = di
    bx = min(vec_cnt, 256)
    by = max(1, min(ti, 256 // bx))
    gx = (ti + by - 1) // by
    gy = min(hqi + 2 * hkvi, 65535)
    gz = min(bi, 65535)
    nk.call(
        dq_ptr,
        dk_ptr,
        dv_ptr,
        dqkv_ptr,
        bi,
        ti,
        hqi,
        hkvi,
        di,
        use_v4,
        gx,
        gy,
        gz,
        bx,
        by,
        stream=stream,
        ref=dqkv,
        keep_tensors=(dq, dk, dv, dqkv),
    )


def launch_transpose_4d_12(
    x: Any,
    y: Any,
    *,
    b: int | None = None,
    d1: int | None = None,
    d2: int | None = None,
    d3: int | None = None,
    nk: Any | None = None,
    dt_in: str | None = None,
    dt_out: str | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch CuTe-AOT PDL 4-D axis-(1,2) transpose ``x[B, D1, D2, D3] -> y[B, D2, D1, D3]``."""
    bi = int(x.shape[0]) if b is None else int(b)
    d1i = int(x.shape[1]) if d1 is None else int(d1)
    d2i = int(x.shape[2]) if d2 is None else int(d2)
    d3i = int(x.shape[3]) if d3 is None else int(d3)
    if bi <= 0 or d1i <= 0 or d2i <= 0 or d3i <= 0:
        return
    eff_dt_in = dtype_name(x) if dt_in is None else str(dt_in)
    eff_dt_out = dtype_name(y) if dt_out is None else str(dt_out)
    if nk is None:
        tgt = str(resolve_target(target))
        use_pdl = bool(pdl) and supports_pdl(tgt)
        nk = get_transpose_4d_12_kernel(tgt, eff_dt_in, eff_dt_out, pdl=use_pdl)
    x_ptr, y_ptr = int(x.data_ptr()), int(y.data_ptr())
    allow_v8 = supports_v8_256b(nk.target)
    if eff_dt_in == eff_dt_out:
        elem_b = _layout_elem_bytes(eff_dt_out)
        d_bytes = d3i * elem_b
        if allow_v8 and ((d_bytes % 32) == 0) and (((x_ptr | y_ptr) & 31) == 0):
            use_v4 = 2
            vec_cnt = d_bytes // 32
        elif ((d_bytes % 16) == 0) and (((x_ptr | y_ptr) & 15) == 0):
            use_v4 = 1
            vec_cnt = d_bytes // 16
        else:
            use_v4 = 0
            vec_cnt = d3i
    else:
        in_b = _layout_elem_bytes(eff_dt_in)
        out_b = _layout_elem_bytes(eff_dt_out)
        if (
            allow_v8
            and ((d3i % 8) == 0)
            and ((x_ptr & (8 * in_b - 1)) == 0)
            and ((y_ptr & (8 * out_b - 1)) == 0)
        ):
            use_v4 = 2
            vec_cnt = d3i // 8
        elif ((d3i % 4) == 0) and ((x_ptr & (4 * in_b - 1)) == 0) and ((y_ptr & (4 * out_b - 1)) == 0):
            use_v4 = 1
            vec_cnt = d3i // 4
        else:
            use_v4 = 0
            vec_cnt = d3i
    tile_d1 = 1 if d1i > d2i else 0
    d_fast = d1i if tile_d1 else d2i
    d_slow = d2i if tile_d1 else d1i
    bx = min(vec_cnt, 256)
    by = max(1, min(d_fast, 256 // bx))
    gx = (d_fast + by - 1) // by
    gy = min(d_slow, 65535)
    gz = min(bi, 65535)
    nk.call(
        x_ptr,
        y_ptr,
        bi,
        d1i,
        d2i,
        d3i,
        use_v4,
        tile_d1,
        gx,
        gy,
        gz,
        bx,
        by,
        stream=stream,
        ref=x,
        keep_tensors=(x, y),
    )


__all__ = [
    "_emit_copy_or_cast_scalar",
    "_emit_copy_or_cast_vec",
    "_emit_copy_or_cast_vec8",
    "compile_gqa_fold_dkv_cubin",
    "compile_qkv_split_transpose_bwd_cubin",
    "compile_qkv_split_transpose_fwd_cubin",
    "compile_transpose_4d_12_cubin",
    "generate_gqa_fold_dkv_ptx",
    "generate_qkv_split_transpose_bwd_ptx",
    "generate_qkv_split_transpose_fwd_ptx",
    "generate_transpose_4d_12_ptx",
    "get_gqa_fold_dkv_kernel",
    "get_qkv_split_transpose_bwd_kernel",
    "get_qkv_split_transpose_fwd_kernel",
    "get_transpose_4d_12_kernel",
    "launch_qkv_split_transpose_bwd",
    "launch_qkv_split_transpose_fwd",
    "launch_transpose_4d_12",
]
