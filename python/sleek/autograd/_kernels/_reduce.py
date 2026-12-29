# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) partial-reduction and vectorized cross-entropy backward kernels."""
from __future__ import annotations

from typing import Any

from .._cute_norms_rt import (
    _CuteAotKernel,
    compile_cute_w2a_cubin,
    generate_cute_w2a_ptx,
    load_cute_w2a_kernel,
)
from ._common import (
    cached_cubin,
    resolve_stream,
    resolve_target,
    supports_pdl,
)

_DT_TAG = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}


def _partial_dw_reduce_spec(dt_out: str) -> tuple[dict[str, Any], str]:
    if dt_out not in ("float32", "bfloat16", "float16"):
        raise ValueError(f"Unsupported dt_out for partial_dw_reduce: {dt_out!r}")
    return {"dt_out": str(dt_out)}, f"w2a_partial_dw_reduce_{_DT_TAG[str(dt_out)]}"


def _partial_dw_reduce_v4_spec(target: str, accum: bool, pdl: bool) -> tuple[dict[str, Any], str]:
    do_acc = bool(accum)
    use_pdl = bool(pdl) and supports_pdl(target)
    acc_tag = "accum" if do_acc else "set"
    pdl_tag = "_pdl" if use_pdl else ""
    return {"accum": do_acc, "pdl": use_pdl}, f"w2a_partial_dw_reduce_v4_{acc_tag}{pdl_tag}"


def _xent_bwd_vec4_spec(dt_targets: str, dt_dx: str, dt_logits: str) -> tuple[dict[str, Any], str]:
    if dt_logits not in ("bfloat16", "float16"):
        raise ValueError(f"Unsupported logits dtype for fast CE backward: {dt_logits!r}")
    if dt_dx not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"Unsupported dx dtype for fast CE backward: {dt_dx!r}")
    if dt_targets not in ("int32", "int64"):
        raise ValueError(f"Unsupported targets dtype for fast CE backward: {dt_targets!r}")
    name = f"w2a_xent_bwd_vec4_{dt_targets}_{_DT_TAG[dt_logits]}_{_DT_TAG[dt_dx]}"
    return {"dt_targets": str(dt_targets), "dt_dx": str(dt_dx), "dt_logits": str(dt_logits)}, name


def generate_partial_dw_reduce_ptx(*, target: str, dt_out: str) -> tuple[str, str]:
    """Deterministic 4x-pipelined ascending sum of ``dw_part[0..grid_x-1, col] -> dw[col]`` with PDL."""
    kw, name = _partial_dw_reduce_spec(dt_out)
    return generate_cute_w2a_ptx("misc", "make_partial_dw_reduce", factory_kwargs=kw, target=str(target), name=name, max_regs=48)


def generate_partial_dw_reduce_v4_ptx(
    target: str,
    *,
    accum: bool = False,
    pdl: bool = True,
) -> tuple[str, str]:
    """Vectorized 128-bit ``v4.f32`` deterministic ascending split-K ``dW`` reducer (``accum=False | True``)."""
    kw, name = _partial_dw_reduce_v4_spec(str(target), accum, pdl)
    return generate_cute_w2a_ptx("misc", "make_partial_dw_reduce_v4", factory_kwargs=kw, target=str(target), name=name, max_regs=48)


def generate_xent_bwd_vec4_ptx(
    *,
    target: str,
    dt_targets: str,
    dt_dx: str = "bfloat16",
    dt_logits: str = "bfloat16",
) -> tuple[str, str]:
    """Vectorized 4-elem-per-load (``v2.b32``) single-pass CE backward using saved ``lse`` (BF16/FP16 logits)."""
    kw, name = _xent_bwd_vec4_spec(dt_targets, dt_dx, dt_logits)
    return generate_cute_w2a_ptx("misc", "make_xent_bwd_vec4", factory_kwargs=kw, target=str(target), name=name)


@cached_cubin(maxsize=16)
def compile_partial_dw_reduce_cubin(target: str, dt_out: str, allow_spill: bool = False, lint: bool = True):
    del lint
    kw, name = _partial_dw_reduce_spec(dt_out)
    return compile_cute_w2a_cubin(
        "misc",
        "make_partial_dw_reduce",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=48,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=64)
def compile_partial_dw_reduce_v4_cubin(
    target: str,
    *,
    accum: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    del lint
    kw, name = _partial_dw_reduce_v4_spec(str(target), accum, pdl)
    return compile_cute_w2a_cubin(
        "misc",
        "make_partial_dw_reduce_v4",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=48,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=64)
def compile_xent_bwd_vec4_cubin(
    target: str,
    dt_targets: str,
    allow_spill: bool = False,
    dt_dx: str = "bfloat16",
    dt_logits: str = "bfloat16",
):
    kw, name = _xent_bwd_vec4_spec(dt_targets, dt_dx, dt_logits)
    return compile_cute_w2a_cubin(
        "misc",
        "make_xent_bwd_vec4",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=32)
def _get_partial_dw_reduce_cached(target: str, dt_out: str, allow_spill: bool) -> _CuteAotKernel:
    kw, name = _partial_dw_reduce_spec(dt_out)
    return load_cute_w2a_kernel(
        "misc",
        "make_partial_dw_reduce",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=True,
        max_regs=48,
        allow_spill=allow_spill,
        grid_dims=1,
    )


def get_partial_dw_reduce_kernel(
    target: str | None,
    dt_out: str,
    allow_spill: bool = False,
) -> _CuteAotKernel:
    tgt = str(resolve_target(target))
    return _get_partial_dw_reduce_cached(tgt, str(dt_out), bool(allow_spill))


@cached_cubin(maxsize=64)
def _get_partial_dw_reduce_v4_cached(target: str, accum: bool, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    kw, name = _partial_dw_reduce_v4_spec(target, accum, pdl)
    return load_cute_w2a_kernel(
        "misc",
        "make_partial_dw_reduce_v4",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=48,
        allow_spill=allow_spill,
        grid_dims=1,
    )


def get_partial_dw_reduce_v4_kernel(
    target: str | None,
    *,
    accum: bool = False,
    pdl: bool = True,
    allow_spill: bool = False,
) -> Any:
    tgt = str(resolve_target(target))
    return _get_partial_dw_reduce_v4_cached(tgt, bool(accum), bool(pdl), bool(allow_spill))


@cached_cubin(maxsize=64)
def _get_xent_bwd_vec4_cached(
    target: str,
    dt_targets: str,
    dt_dx: str,
    dt_logits: str,
    allow_spill: bool,
) -> _CuteAotKernel:
    kw, name = _xent_bwd_vec4_spec(dt_targets, dt_dx, dt_logits)
    return load_cute_w2a_kernel(
        "misc",
        "make_xent_bwd_vec4",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=False,
        allow_spill=allow_spill,
        grid_dims=1,
    )


def get_fast_xent_bwd_vec4_kernel(
    target: str | None,
    dt_targets: str,
    allow_spill: bool = False,
    *,
    dt_dx: str = "bfloat16",
    dt_logits: str = "bfloat16",
) -> Any:
    tgt = str(resolve_target(target))
    return _get_xent_bwd_vec4_cached(tgt, str(dt_targets), str(dt_dx), str(dt_logits), bool(allow_spill))


def launch_partial_dw_reduce_v4(
    partials_f32: Any,
    out_f32: Any,
    split_k: int,
    numel: int,
    *,
    accum: bool = False,
    nk: Any | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch vectorized ``v4.f32`` deterministic split-K ``dW`` reducer (``accum=False | True``, PDL, graph-safe)."""
    n_el = int(numel)
    sk = int(split_k)
    if n_el < 0 or sk < 0:
        raise ValueError(f"launch_partial_dw_reduce_v4 requires split_k >= 0 and numel >= 0, got {(sk, n_el)}")
    if n_el == 0:
        return
    if nk is None:
        nk = get_partial_dw_reduce_v4_kernel(target, accum=bool(accum), pdl=bool(pdl))
    eff_stream = resolve_stream(ref=partials_f32, stream=stream)
    n_quads = (n_el + 3) // 4
    gx = (n_quads + 255) // 256
    if isinstance(nk, _CuteAotKernel):
        nk.call(
            int(partials_f32.data_ptr()),
            int(out_f32.data_ptr()),
            sk,
            n_el,
            int(gx),
            stream=eff_stream,
            ref=partials_f32,
            keep_tensors=(partials_f32, out_f32),
        )
        return
    nk.launch(
        (int(gx), 1, 1),
        (256, 1, 1),
        [partials_f32, out_f32, ("u32", sk), ("u32", n_el)],
        stream=eff_stream,
        pdl=bool(pdl),
    )


def launch_fast_xent_bwd_vec4(
    nk: Any,
    logits: Any,
    targets: Any,
    lse: Any,
    d_loss: Any,
    dx: Any,
    *,
    m: int,
    v: int,
    inv_m: float,
    stream: Any = None,
) -> None:
    """Launch vectorized 4-BF16 saved-LSE cross-entropy backward kernel (zero-PyTorch, graph-safe)."""
    if int(m) <= 0 or int(v) <= 0:
        return
    eff_stream = resolve_stream(ref=logits, stream=stream)
    if isinstance(nk, _CuteAotKernel):
        nk.call(
            int(logits.data_ptr()),
            int(targets.data_ptr()),
            int(lse.data_ptr()),
            int(d_loss.data_ptr()),
            int(dx.data_ptr()),
            int(m),
            int(v),
            float(inv_m),
            int(m),
            stream=eff_stream,
            ref=logits,
            keep_tensors=(logits, targets, lse, d_loss, dx),
        )
        return
    nk.launch(
        (int(m), 1, 1),
        (256, 1, 1),
        [
            logits,
            targets,
            lse,
            d_loss,
            dx,
            ("u32", int(m)),
            ("u32", int(v)),
            ("f32", float(inv_m)),
        ],
        stream=eff_stream,
    )


__all__ = [
    "compile_partial_dw_reduce_cubin",
    "compile_partial_dw_reduce_v4_cubin",
    "compile_xent_bwd_vec4_cubin",
    "generate_partial_dw_reduce_ptx",
    "generate_partial_dw_reduce_v4_ptx",
    "generate_xent_bwd_vec4_ptx",
    "get_fast_xent_bwd_vec4_kernel",
    "get_partial_dw_reduce_kernel",
    "get_partial_dw_reduce_v4_kernel",
    "launch_fast_xent_bwd_vec4",
    "launch_partial_dw_reduce_v4",
]
