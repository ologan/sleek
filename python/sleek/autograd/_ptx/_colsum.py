# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL (Layer-2 AOT) 2-stage SM-scaled Blackwell PDL 2-D column sum (``fast_colsum_2d``)."""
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
    dtype_name,
    resolve_sm_count,
    resolve_stream,
    resolve_target,
    supports_pdl,
    supports_v8_256b,
)
from ._reduce import (
    get_partial_dw_reduce_kernel,
    get_partial_dw_reduce_v4_kernel,
    launch_partial_dw_reduce_v4,
)

_DT_TAG = {"float32": "f32", "bfloat16": "bf16", "float16": "f16"}


def fast_colsum_gx(
    m: int,
    n: int,
    target: str | None = None,
    *,
    num_sms: int | None = None,
) -> int:
    """Return SM-scaled Stage-1 row-partition count ``gx in [1, min(m, 128)]`` for ``[m, n]`` colsum."""
    mi, ni = int(m), int(n)
    if mi <= 0 or ni <= 0:
        raise ValueError(f"fast_colsum_gx requires m >= 1 and n >= 1, got m={m}, n={n}")
    eff_sms = resolve_sm_count(target=target, num_sms=num_sms)
    if eff_sms <= 0:
        eff_sms = 64
    gy = max(1, (ni + 255) // 256)
    return min(mi, max(1, min(128, (4 * int(eff_sms)) // gy)))


def _colsum_max_regs(target: str) -> int:
    return 64 if "107" in str(target) else 40


def _colsum_part_spec(target: str, dt_in: str, pdl: bool) -> tuple[dict[str, Any], str]:
    if dt_in not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"generate_colsum_part_ptx supports 'bfloat16'/'float16'/'float32', got {dt_in!r}")
    use_v8 = supports_v8_256b(target)
    use_pdl = bool(pdl) and supports_pdl(target)
    name = f"w2a_colsum_part_{_DT_TAG[str(dt_in)]}_v{8 if use_v8 else 4}{'_pdl' if use_pdl else ''}"
    return {"dt_in": str(dt_in), "use_v8": use_v8, "pdl": use_pdl}, name


def generate_colsum_part_ptx(
    target: str,
    dt_in: str,
    pdl: bool = True,
) -> tuple[str, str]:
    """Generate CuTe-DSL-compiled PTX for Stage-1 SM-scaled PDL column-sum partial kernel."""
    kw, name = _colsum_part_spec(str(target), dt_in, pdl)
    return generate_cute_w2a_ptx(
        "misc",
        "make_colsum_part",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=_colsum_max_regs(str(target)),
    )


@cached_cubin(maxsize=32)
def compile_colsum_part_cubin(
    target: str,
    dt_in: str,
    pdl: bool = True,
    allow_spill: bool = False,
    lint: bool = True,
):
    del lint
    kw, name = _colsum_part_spec(str(target), dt_in, pdl)
    return compile_cute_w2a_cubin(
        "misc",
        "make_colsum_part",
        factory_kwargs=kw,
        target=str(target),
        name=name,
        max_regs=_colsum_max_regs(str(target)),
        allow_spill=bool(allow_spill),
    )


@cached_cubin(maxsize=32)
def _get_colsum_part_cached(target: str, dt_in: str, pdl: bool, allow_spill: bool) -> _CuteAotKernel:
    kw, name = _colsum_part_spec(target, dt_in, pdl)
    return load_cute_w2a_kernel(
        "misc",
        "make_colsum_part",
        factory_kwargs=kw,
        target=target,
        name=name,
        pdl=kw["pdl"],
        max_regs=_colsum_max_regs(target),
        allow_spill=allow_spill,
        grid_dims=2,
    )


def get_fast_colsum_kernels(
    target: str | None,
    dt_in: str,
    dt_out: str,
    allow_spill: bool = False,
    pdl: bool = True,
) -> tuple[Any, Any]:
    """Return cached ``(nk_part, nk_red)`` CuTe-AOT kernels for 2-stage PDL ``fast_colsum_2d``."""
    if dt_in not in ("bfloat16", "float16", "float32") or dt_out not in ("bfloat16", "float16", "float32"):
        raise ValueError(f"get_fast_colsum_kernels supports bfloat16/float16/float32, got {dt_in!r} -> {dt_out!r}")
    tgt = str(resolve_target(target))
    nk_part = _get_colsum_part_cached(tgt, str(dt_in), bool(pdl), bool(allow_spill))
    if dt_out == "float32":
        nk_red = get_partial_dw_reduce_v4_kernel(tgt, accum=False, pdl=bool(pdl), allow_spill=bool(allow_spill))
    else:
        nk_red = get_partial_dw_reduce_kernel(tgt, str(dt_out), allow_spill=bool(allow_spill))
    return nk_part, nk_red


def launch_fast_colsum_2d(
    x: Any,
    out: Any,
    part: Any,
    *,
    m: int | None = None,
    n: int | None = None,
    gx: int | None = None,
    nk_part: Any | None = None,
    nk_red: Any | None = None,
    dt_in: str | None = None,
    dt_out: str | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> None:
    """Launch 2-stage SM-scaled PDL CuTe-AOT column sum ``out[j] = sum_i x[i, j]`` (zero-PyTorch, graph-safe)."""
    eff_m = int(x.shape[0]) if m is None else int(m)
    eff_n = int(x.shape[1]) if n is None else int(n)
    if eff_m <= 0 or eff_n <= 0:
        return
    eff_dt_in = dtype_name(x) if dt_in is None else str(dt_in)
    eff_dt_out = dtype_name(out) if dt_out is None else str(dt_out)
    eff_gx = fast_colsum_gx(eff_m, eff_n, target=target) if gx is None else int(gx)
    if eff_gx <= 0:
        raise ValueError(f"launch_fast_colsum_2d requires gx >= 1, got {eff_gx}")
    use_pdl = bool(pdl)
    if nk_part is None or nk_red is None:
        nk_part, nk_red = get_fast_colsum_kernels(target, eff_dt_in, eff_dt_out, pdl=use_pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    gy_part = (eff_n + 127) // 128
    if isinstance(nk_part, _CuteAotKernel):
        nk_part.call(
            int(x.data_ptr()),
            int(part.data_ptr()),
            eff_m,
            eff_n,
            eff_gx,
            eff_gx,
            gy_part,
            stream=eff_stream,
            ref=x,
            keep_tensors=(x, part),
        )
    else:
        nk_part.launch(
            (eff_gx, gy_part, 1),
            (256, 1, 1),
            [x, part, ("u32", eff_m), ("u32", eff_n), ("u32", eff_gx)],
            stream=eff_stream,
            pdl=use_pdl,
        )
    if eff_dt_out == "float32":
        launch_partial_dw_reduce_v4(
            part, out, eff_gx, eff_n, accum=False, nk=nk_red, stream=eff_stream, pdl=use_pdl
        )
    else:
        gy_red = (eff_n + 255) // 256
        if isinstance(nk_red, _CuteAotKernel):
            nk_red.call(
                int(part.data_ptr()),
                int(out.data_ptr()),
                eff_gx,
                eff_n,
                gy_red,
                stream=eff_stream,
                ref=part,
                keep_tensors=(part, out),
            )
        else:
            nk_red.launch(
                (gy_red, 1, 1),
                (256, 1, 1),
                [part, out, ("u32", eff_gx), ("u32", eff_n)],
                stream=eff_stream,
                pdl=use_pdl,
            )


__all__ = [
    "compile_colsum_part_cubin",
    "fast_colsum_gx",
    "generate_colsum_part_ptx",
    "get_fast_colsum_kernels",
    "launch_fast_colsum_2d",
]
