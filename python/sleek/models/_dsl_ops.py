# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-4 declarative ``@sleek.dsl.kernel`` BF16 inference op wrappers.

Model-agnostic, zero-PyTorch (``SLEEK_DSL_BLOCK=torch`` clean), and zero top-level ``cutlass``
imports: compiles and caches CuTe DSL ``.so`` artifacts lazily on first GPU invocation (or ahead
of time via :func:`precompile_model_dsl_ops`) through ``sleek.compile(...)``, supporting
``SLEEK_AOT_OFFLINE=1``, ``SLEEK_PRECOMPILED_ONLY=1``, explicit ``stream=...`` forwarding,
``with sleek.cuda.stream(st):``, and zero-allocation ``CUDAGraph`` capture with Blackwell PDL.
"""
# NOTE: Do NOT add `from __future__ import annotations` here — `@sleek.dsl.kernel`
# inspects live evaluated `Spec` objects (e.g. `BF16[M, K]`) in parameter annotations.

import math
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import sleek
from .. import _capture, hosted, splitk
from .._errors import CaptureError
from .._tensor_checks import (
    _allocation_stream,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _is_exact_same_buffer,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
)
from ..ptx import alloc_like, dtype_name, is_sm10x_target, resolve_stream, resolve_target, supports_pdl

__all__ = [
    "BF16_GEMV_EPILOGUES",
    "adaln_rmsnorm_bf16",
    "bf16_gemv_dsl",
    "bias_gelu_bf16",
    "clear_dsl_op_cache",
    "copy_col_slice_bf16",
    "embed_gather_bf16",
    "encoder_embed_layernorm_bf16",
    "gated_rmsnorm_bf16",
    "linear_bf16",
    "list_model_dsl_programs",
    "loop_state_update_bf16",
    "precompile_model_dsl_ops",
    "relu2_bf16",
    "res_add_adaln_rmsnorm_bf16",
    "res_add_bias_layernorm_bf16",
    "res_add_rmsnorm_bf16",
    "residual_gate_add_bf16",
    "rms_norm_bf16",
    "row_bias_add_bf16",
    "row_mul_bf16",
    "select_bf16_gemv_schedule",
    "silu_bf16",
]

BF16_GEMV_EPILOGUES: tuple[str, ...] = ("none", "relu2", "row_mul", "res_add")

_COMPILED_LOCK = threading.RLock()
_COMPILED_CACHE: dict[tuple[Any, ...], Any] = {}
_HOSTED_LOCK = threading.RLock()
_HOSTED_CACHE: dict[tuple[str, str], Any] = {}
_LAST_LIVE_DEVICE_ARCH: str | None = None


def clear_dsl_op_cache() -> None:
    """Clear in-process compiled DSL kernel and hosted kernel caches."""
    global _LAST_LIVE_DEVICE_ARCH
    with _COMPILED_LOCK:
        _COMPILED_CACHE.clear()
    with _HOSTED_LOCK:
        _HOSTED_CACHE.clear()
        _LAST_LIVE_DEVICE_ARCH = None


def _check_cuda_contig(name: str, t: Any, expected_dt: str | tuple[str, ...], fn: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn}: {name} must live on CUDA")
    if hasattr(t, "is_contiguous") and callable(t.is_contiguous) and not t.is_contiguous():
        raise ValueError(f"{fn}: {name} must be contiguous")
    dt_s = dtype_name(t)
    allowed = (expected_dt,) if isinstance(expected_dt, str) else expected_dt
    if dt_s not in allowed:
        raise TypeError(f"{fn}: {name} must have dtype in {allowed}, got {dt_s!r}")
    return dt_s


def _check_cuda_dtype(name: str, t: Any, expected_dt: str | tuple[str, ...], fn: str) -> str:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn}: {name} must live on CUDA")
    dt_s = dtype_name(t)
    allowed = (expected_dt,) if isinstance(expected_dt, str) else expected_dt
    if dt_s not in allowed:
        raise TypeError(f"{fn}: {name} must have dtype in {allowed}, got {dt_s!r}")
    return dt_s


def _resolve_target_pdl(target: str | None, pdl: bool) -> tuple[str, bool]:
    eff_target = str(resolve_target(target))
    use_pdl = bool(pdl) and bool(supports_pdl(eff_target))
    return eff_target, use_pdl


def _get_compiled(cache_key: tuple[Any, ...], eff_target: str, builder: Callable[[str], Any]) -> Any:
    """Fetch or lazily compile a declarative ``@kernel`` into a cached ``CompiledKernel`` (0 capture allocs)."""
    full_key = (cache_key, eff_target)
    hit = _COMPILED_CACHE.get(full_key)
    if hit is not None:
        return hit
    if _capture.depth > 0:
        raise CaptureError(
            f"sleek.models._dsl_ops: kernel {cache_key!r} ({eff_target}) first seen during CUDA Graph capture; "
            "warm up eagerly before sleek.cuda.graph(...)"
        )
    with _COMPILED_LOCK:
        hit = _COMPILED_CACHE.get(full_key)
        if hit is not None:
            return hit
        prog = builder(eff_target)
        ck = sleek.compile(prog, target=eff_target)
        _COMPILED_CACHE[full_key] = ck
        return ck


def _try_hosted_kernel(name: str, htgt: str) -> Any | None:
    ckey = (name, htgt)
    hit = _HOSTED_CACHE.get(ckey)
    if ckey in _HOSTED_CACHE:
        return hit
    if _capture.depth > 0 and not hosted.is_cached(name, target=htgt):
        return None
    with _HOSTED_LOCK:
        if ckey in _HOSTED_CACHE:
            return _HOSTED_CACHE[ckey]
        try:
            kern = hosted.kernel(name, target=htgt)
        except (
            hosted.UnverifiedError,
            SystemExit,
            FileNotFoundError,
            OSError,
            RuntimeError,
            LookupError,
            ImportError,
        ):
            _HOSTED_CACHE[ckey] = None
            return None
        _HOSTED_CACHE[ckey] = kern
        return kern


def _hosted_live_device_arch() -> str | None:
    """Return active CUDA device arch using cached eager result during CUDA Graph capture (0 driver queries)."""
    global _LAST_LIVE_DEVICE_ARCH
    if _capture.depth > 0:
        with _HOSTED_LOCK:
            return _LAST_LIVE_DEVICE_ARCH
    from ..dsl._verify import records as _rec

    arch = _rec.active_device_arch()
    with _HOSTED_LOCK:
        _LAST_LIVE_DEVICE_ARCH = arch
    return arch


def _hosted_target_chain(
    raw_target: str | None,
    *,
    resolve_fn: Callable[[Any], str | None] | None = None,
) -> tuple[str, ...]:
    """Return ordered hosted lookup targets walking ``htgt -> TARGETS[t].parent``."""
    from ..dsl._core.base import TARGETS

    if resolve_fn is not None:
        htgt = resolve_fn(raw_target)
    else:
        htgt = resolve_target(
            raw_target,
            fallback=None,
            prefer_arch_specific=True,
            sm10_family=False,
            device_arch_fn=_hosted_live_device_arch,
        )
    chain: list[str] = []
    cur: str | None = str(htgt) if htgt else None
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        chain.append(cur)
        t_obj = TARGETS.get(cur)
        cur = t_obj.parent if t_obj is not None else None
    return tuple(chain)


def _try_hosted_tc_kernel(
    name: str,
    raw_target: str | None,
    *,
    lookup_fn: Callable[[str, str], Any | None] | None = None,
    resolve_fn: Callable[[Any], str | None] | None = None,
) -> Any | None:
    """Resolve a hosted Tensor-Core kernel along ``htgt -> TARGETS[t].parent``.

    Tries arch-specific targets first (e.g. ``sm_103a -> sm_103f -> sm_100f``,
    ``sm_100a -> sm_100f``, ``sm_121a -> sm_120a``) and catches ``UnverifiedError``
    so live B300 silicon falls through cleanly if parent baselines only verify B200.
    """
    fn = _try_hosted_kernel if lookup_fn is None else lookup_fn
    for cand_tgt in _hosted_target_chain(raw_target, resolve_fn=resolve_fn):
        try:
            hk = fn(name, cand_tgt)
        except hosted.UnverifiedError:
            continue
        if hk is not None:
            return hk
    return None


# ---------------------------------------------------------------------------
# 1. Declarative @sleek.dsl.kernel Program Builders (Lazy DSL Import)
# ---------------------------------------------------------------------------


def select_bf16_gemv_schedule(M: int, N: int, K: int) -> tuple[int, int, int]:
    """Select ``(b_tile, warps_per_row, lanes_per_row)`` matching Blackwell decode/verify heuristics.

    For ``M > 1`` with ``(wpr=1, lpr=32)``, routes directly to ``b_tile=8`` (uniformly guarded
    by ``m0 + bi < M`` with zero wasted loads) to avoid ptxas 13.5's 40-register occupancy-cliff
    8 B spill on ``sm_100a`` while preserving identical CTA grids and 0 B spills across all targets.
    """
    if K <= 256 and (K % 8) == 0 and N >= 512:
        wpr = 1
        lpr = 8 if K <= 64 else 16
    else:
        lpr = 32
        if N <= 512 and K >= 1024:
            wpr = 4
        elif 512 < N <= 3072 and K >= 3072:
            wpr = 2
        else:
            wpr = 1
    if M == 1:
        bt = 1
    elif M <= 4 and not (wpr == 1 and lpr == 32):
        bt = 4
    else:
        bt = 8
    return bt, wpr, lpr


def _gemv_prog_name(
    b_tile: int, epilogue: str, has_bias: bool, warps_per_row: int, lanes_per_row: int, pdl: bool
) -> str:
    w_tag = f"_w{warps_per_row}" if warps_per_row > 1 else ""
    l_tag = f"_l{lanes_per_row}" if lanes_per_row < 32 else ""
    b_tag = "_bias" if has_bias else ""
    e_tag = "" if epilogue == "none" else f"_{epilogue}"
    p_tag = "_pdl" if pdl else ""
    return f"mdl_bf16_gemv_bt{b_tile}{w_tag}{l_tag}{b_tag}{e_tag}{p_tag}"


def _build_bf16_gemv_program(
    target: str,
    *,
    b_tile: int,
    epilogue: str,
    has_bias: bool,
    warps_per_row: int,
    lanes_per_row: int,
    pdl: bool,
) -> Any:
    from sleek.dsl import BF16, dims, f32, kernel, relu2

    M, N, K = dims(M=None, N=None, K=None)
    name = _gemv_prog_name(b_tile, epilogue, has_bias, warps_per_row, lanes_per_row, pdl)
    pins = [
        (
            {
                "schedule": "gemv",
                "gemv.b_tile": int(b_tile),
                "gemv.warps_per_row": int(warps_per_row),
                "gemv.lanes_per_row": int(lanes_per_row),
                "gemv.pdl": bool(pdl),
            },
            "declarative BF16 GEMV schedule",
        )
    ]
    if epilogue == "none" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K]):
            return {"y": BF16(x @ w.T)}
        return _f
    if epilogue == "none" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N]):
            return {"y": BF16((x @ w.T) + f32(bias))}
        return _f
    if epilogue == "relu2" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K]):
            return {"y": BF16(relu2(x @ w.T))}
        return _f
    if epilogue == "relu2" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N]):
            return {"y": BF16(relu2((x @ w.T) + f32(bias)))}
        return _f
    if epilogue == "row_mul" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], scale: BF16[N]):
            return {"y": BF16((x @ w.T) * f32(scale))}
        return _f
    if epilogue == "row_mul" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N], scale: BF16[N]):
            return {"y": BF16(((x @ w.T) + f32(bias)) * f32(scale))}
        return _f
    if epilogue == "res_add" and not has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], res: BF16[M, N]):
            return {"y": BF16((x @ w.T) + f32(res))}
        return _f
    if epilogue == "res_add" and has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _f(x: BF16[M, K], w: BF16[N, K], bias: BF16[N], res: BF16[M, N]):
            return {"y": BF16(((x @ w.T) + f32(bias)) + f32(res))}
        return _f
    raise ValueError(f"unsupported BF16 GEMV epilogue {epilogue!r}")


def _build_rms_norm_program(target: str, *, pdl: bool) -> Any:
    from sleek.dsl import BF16, F32, dims, ex, f32, kernel

    M, D = dims(M=None, D=None)
    p_tag = "_pdl" if pdl else ""

    @kernel(name=f"mdl_rms_norm_bf16{p_tag}", target=target, pins=[({"row.threads": 256, "pdl": bool(pdl)}, "1-pass norm")])
    def _prog(x: BF16[M, D], weight: BF16[D], eps: F32.scalar):
        xf = f32(x)
        rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return {"out": BF16(xf * rstd * f32(weight))}

    return _prog


def _build_adaln_rmsnorm_program(target: str, *, has_input_mix: bool, pdl: bool) -> Any:
    from sleek.dsl import BF16, F32, dims, ex, f32, kernel

    M, D = dims(M=None, D=None)
    m_tag = "_mix" if has_input_mix else ""
    p_tag = "_pdl" if pdl else ""
    name = f"mdl_adaln_rmsnorm_bf16{m_tag}{p_tag}"
    pins = [({"row.threads": 256, "pdl": bool(pdl)}, "1-pass AdaLN norm")]
    if has_input_mix:
        @kernel(name=name, target=target, pins=pins)
        def _prog(
            x: BF16[M, D],
            norm_w: BF16[D],
            gamma: BF16[D],
            beta: BF16[D],
            h_in: BF16[M, D],
            input_mix: BF16[D],
            eps: F32.scalar,
        ):
            xf = f32(x)
            rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1, keepdims=True) + eps)
            return {
                "out": BF16(
                    (1.0 + f32(gamma)) * (xf * rstd * f32(norm_w)) + f32(beta) + f32(input_mix) * f32(h_in)
                )
            }
        return _prog

    @kernel(name=name, target=target, pins=pins)
    def _prog(x: BF16[M, D], norm_w: BF16[D], gamma: BF16[D], beta: BF16[D], eps: F32.scalar):
        xf = f32(x)
        rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1, keepdims=True) + eps)
        return {"out": BF16((1.0 + f32(gamma)) * (xf * rstd * f32(norm_w)) + f32(beta))}

    return _prog


def _build_res_add_rmsnorm_program(target: str, *, has_gate: bool, pdl: bool) -> Any:
    from sleek.dsl import BF16, F32, dims, dt, ex, f32, kernel, round_to

    M, D = dims(M=None, D=None)
    g_tag = "_gated" if has_gate else ""
    p_tag = "_pdl" if pdl else ""
    name = f"mdl_res_add_rmsnorm_bf16{g_tag}{p_tag}"
    pins = [({"row.threads": 256, "pdl": bool(pdl)}, "1-pass fused res_add + RMSNorm")]
    if has_gate:
        @kernel(name=name, target=target, pins=pins)
        def _prog(x: BF16[M, D], y: BF16[M, D], gate: BF16[D], weight: BF16[D], eps: F32.scalar):
            r = round_to(f32(x) + (1.0 + f32(gate)) * f32(y), dt.bf16)
            rf = f32(r)
            rstd = ex.rsqrt(ex.mean(rf * rf, axis=-1, keepdims=True) + eps)
            return {"out_res": BF16(r), "out_norm": BF16(rf * rstd * f32(weight))}
        return _prog

    @kernel(name=name, target=target, pins=pins)
    def _prog(x: BF16[M, D], y: BF16[M, D], weight: BF16[D], eps: F32.scalar):
        r = round_to(f32(x) + f32(y), dt.bf16)
        rf = f32(r)
        rstd = ex.rsqrt(ex.mean(rf * rf, axis=-1, keepdims=True) + eps)
        return {"out_res": BF16(r), "out_norm": BF16(rf * rstd * f32(weight))}

    return _prog


def _build_res_add_adaln_rmsnorm_program(target: str, *, has_gate: bool, has_input_mix: bool, pdl: bool) -> Any:
    from sleek.dsl import BF16, F32, dims, dt, ex, f32, kernel, round_to

    M, D = dims(M=None, D=None)
    g_tag = "_gated" if has_gate else ""
    m_tag = "_mix" if has_input_mix else ""
    p_tag = "_pdl" if pdl else ""
    name = f"mdl_res_add_adaln_rmsnorm_bf16{g_tag}{m_tag}{p_tag}"
    pins = [({"row.threads": 256, "pdl": bool(pdl)}, "1-pass fused res_add + AdaLN RMSNorm")]
    if has_gate and has_input_mix:
        @kernel(name=name, target=target, pins=pins)
        def _prog(
            x: BF16[M, D],
            y: BF16[M, D],
            gate: BF16[D],
            norm_w: BF16[D],
            gamma: BF16[D],
            beta: BF16[D],
            h_in: BF16[M, D],
            input_mix: BF16[D],
            eps: F32.scalar,
        ):
            r = round_to(f32(x) + (1.0 + f32(gate)) * f32(y), dt.bf16)
            rf = f32(r)
            rstd = ex.rsqrt(ex.mean(rf * rf, axis=-1, keepdims=True) + eps)
            return {
                "out_res": BF16(r),
                "out_norm": BF16(
                    (1.0 + f32(gamma)) * (rf * rstd * f32(norm_w)) + f32(beta) + f32(input_mix) * f32(h_in)
                ),
            }
        return _prog
    if has_gate and not has_input_mix:
        @kernel(name=name, target=target, pins=pins)
        def _prog(
            x: BF16[M, D],
            y: BF16[M, D],
            gate: BF16[D],
            norm_w: BF16[D],
            gamma: BF16[D],
            beta: BF16[D],
            eps: F32.scalar,
        ):
            r = round_to(f32(x) + (1.0 + f32(gate)) * f32(y), dt.bf16)
            rf = f32(r)
            rstd = ex.rsqrt(ex.mean(rf * rf, axis=-1, keepdims=True) + eps)
            return {
                "out_res": BF16(r),
                "out_norm": BF16((1.0 + f32(gamma)) * (rf * rstd * f32(norm_w)) + f32(beta)),
            }
        return _prog
    if not has_gate and has_input_mix:
        @kernel(name=name, target=target, pins=pins)
        def _prog(
            x: BF16[M, D],
            y: BF16[M, D],
            norm_w: BF16[D],
            gamma: BF16[D],
            beta: BF16[D],
            h_in: BF16[M, D],
            input_mix: BF16[D],
            eps: F32.scalar,
        ):
            r = round_to(f32(x) + f32(y), dt.bf16)
            rf = f32(r)
            rstd = ex.rsqrt(ex.mean(rf * rf, axis=-1, keepdims=True) + eps)
            return {
                "out_res": BF16(r),
                "out_norm": BF16(
                    (1.0 + f32(gamma)) * (rf * rstd * f32(norm_w)) + f32(beta) + f32(input_mix) * f32(h_in)
                ),
            }
        return _prog

    @kernel(name=name, target=target, pins=pins)
    def _prog(
        x: BF16[M, D],
        y: BF16[M, D],
        norm_w: BF16[D],
        gamma: BF16[D],
        beta: BF16[D],
        eps: F32.scalar,
    ):
        r = round_to(f32(x) + f32(y), dt.bf16)
        rf = f32(r)
        rstd = ex.rsqrt(ex.mean(rf * rf, axis=-1, keepdims=True) + eps)
        return {
            "out_res": BF16(r),
            "out_norm": BF16((1.0 + f32(gamma)) * (rf * rstd * f32(norm_w)) + f32(beta)),
        }

    return _prog


def _build_gated_rmsnorm_program(target: str, *, norm_before_gate: bool, pdl: bool) -> Any:
    from sleek.dsl import BF16, F32, dims, ex, f32, kernel, stdlib

    R, G, GS = dims(R=None, G=None, GS=None)
    n_tag = "_nbg" if norm_before_gate else ""
    p_tag = "_pdl" if pdl else ""
    name = f"mdl_gated_rmsnorm_bf16{n_tag}{p_tag}"
    pins = [({"row.threads": 256, "pdl": bool(pdl)}, "1-pass grouped 3-D gated RMSNorm")]
    if norm_before_gate:
        @kernel(name=name, target=target, pins=pins)
        def _prog(x: BF16[R, G, GS], z: BF16[R, G, GS], w: BF16[G, GS], eps: F32.scalar):
            xf = f32(x)
            rstd = ex.rsqrt(ex.mean(xf * xf, axis=-1, keepdims=True) + eps)
            return {"out": BF16(xf * rstd * f32(w) * stdlib.silu(f32(z)))}
        return _prog

    @kernel(name=name, target=target, pins=pins)
    def _prog(x: BF16[R, G, GS], z: BF16[R, G, GS], w: BF16[G, GS], eps: F32.scalar):
        u = f32(x) * stdlib.silu(f32(z))
        rstd = ex.rsqrt(ex.mean(u * u, axis=-1, keepdims=True) + eps)
        return {"out": BF16(u * rstd * f32(w))}

    return _prog


def _build_map_program(target: str, *, kind: str, pdl: bool) -> Any:
    from sleek.dsl import BF16, I32, dims, f32, kernel, stdlib

    M, D, V = dims(M=None, D=None, V=None)
    p_tag = "_pdl" if pdl else ""
    tail_pins = [({"map.tail": True, "pdl": bool(pdl)}, "tail-predicated vectorized map")]
    if kind == "embed_gather":
        @kernel(
            name=f"mdl_embed_gather_bf16{p_tag}",
            target=target,
            pins=[({"map.tail": True, "map.clamp_index": True, "pdl": bool(pdl)}, "OOB-clamped gather")],
        )
        def _prog(tokens: I32[M], table: BF16[V, D].by("tokens")):
            return {"out": BF16(table)}
        return _prog
    if kind == "relu2":
        @kernel(name=f"mdl_relu2_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D]):
            return {"out": BF16(stdlib.relu2(f32(x)))}
        return _prog
    if kind == "silu":
        @kernel(name=f"mdl_silu_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D]):
            return {"out": BF16(stdlib.silu(f32(x)))}
        return _prog
    if kind == "residual_gate_add":
        @kernel(name=f"mdl_residual_gate_add_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D], y: BF16[M, D], gate: BF16[D]):
            return {"out": BF16(f32(x) + (1.0 + f32(gate)) * f32(y))}
        return _prog
    if kind == "residual_add":
        @kernel(name=f"mdl_residual_add_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D], y: BF16[M, D]):
            return {"out": BF16(f32(x) + f32(y))}
        return _prog
    if kind == "row_bias_add":
        @kernel(name=f"mdl_row_bias_add_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D], bias: BF16[D]):
            return {"out": BF16(f32(x) + f32(bias))}
        return _prog
    if kind == "row_mul":
        @kernel(name=f"mdl_row_mul_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D], vec: BF16[D]):
            return {"out": BF16(f32(x) * f32(vec))}
        return _prog
    if kind == "copy_col_slice":
        @kernel(name=f"mdl_copy_col_slice_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(src: BF16[M, D]):
            return {"dst": BF16(src)}
        return _prog
    if kind == "bias_gelu":
        @kernel(name=f"mdl_bias_gelu_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D], bias: BF16[D]):
            return {"out": BF16(stdlib.gelu(f32(x) + f32(bias)))}
        return _prog
    if kind == "gelu":
        @kernel(name=f"mdl_gelu_bf16{p_tag}", target=target, pins=tail_pins)
        def _prog(x: BF16[M, D]):
            return {"out": BF16(stdlib.gelu(f32(x)))}
        return _prog
    raise ValueError(f"unsupported DSL map kind {kind!r}")


def _build_res_add_bias_layernorm_program(target: str, *, has_bias: bool, pdl: bool) -> Any:
    """Declarative fused ``(x + [bias] + residual) -> FP32 LayerNorm -> BF16`` ``@kernel``."""
    from sleek.dsl import BF16, F32, dims, ex, f32, kernel

    M, D = dims(M=None, D=None)
    b_tag = "_bias" if has_bias else ""
    p_tag = "_pdl" if pdl else ""
    name = f"mdl_res_add{b_tag}_layernorm_bf16{p_tag}"
    pins = [({"row.threads": 256, "pdl": bool(pdl)}, "fused res_add + LayerNorm")]
    if has_bias:
        @kernel(name=name, target=target, pins=pins)
        def _prog(
            x: BF16[M, D],
            residual: BF16[M, D],
            bias: BF16[D],
            ln_w: BF16[D],
            ln_b: BF16[D],
            eps: F32.scalar,
        ):
            u = f32(x) + f32(bias) + f32(residual)
            mean = ex.mean(u, axis=-1, keepdims=True)
            diff = u - mean
            rstd = ex.rsqrt(ex.mean(diff * diff, axis=-1, keepdims=True) + eps)
            return {"out": BF16(diff * rstd * f32(ln_w) + f32(ln_b))}
        return _prog

    @kernel(name=name, target=target, pins=pins)
    def _prog(
        x: BF16[M, D],
        residual: BF16[M, D],
        ln_w: BF16[D],
        ln_b: BF16[D],
        eps: F32.scalar,
    ):
        u = f32(x) + f32(residual)
        mean = ex.mean(u, axis=-1, keepdims=True)
        diff = u - mean
        rstd = ex.rsqrt(ex.mean(diff * diff, axis=-1, keepdims=True) + eps)
        return {"out": BF16(diff * rstd * f32(ln_w) + f32(ln_b))}

    return _prog


def _build_loop_state_update_program(target: str, *, has_exit_gate: bool, pdl: bool) -> Any:
    """Declarative 6-line adaptive-delta loop state update ``@kernel`` (CuTe DSL ``map.py``)."""
    from sleek.dsl import BF16, F32, dims, f32, kernel, stdlib

    M, D = dims(M=None, D=None)
    ex_tag = "_ex" if has_exit_gate else ""
    p_tag = "_pdl" if pdl else ""
    pins = [({"map.tail": True, "pdl": bool(pdl), "elems_per_thread": 2}, "tail+pdl+occ")]
    if has_exit_gate:
        @kernel(name=f"loop_state_update{ex_tag}{p_tag}", target=target, pins=pins)
        def _prog(
            s_prev: BF16[M, D],
            r_i: BF16[M, D],
            proj_out: BF16[M, D],
            base_alpha_raw: BF16[D],
            exit_gate: BF16[D],
            pi_i: F32.scalar,
        ):
            beta = stdlib.sigmoid(f32(proj_out)) * stdlib.softplus(f32(base_alpha_raw))
            g = (pi_i + f32(exit_gate)) * beta
            return {"out": BF16(f32(s_prev) + g * (f32(r_i) - f32(s_prev)))}
        return _prog

    @kernel(name=f"loop_state_update{ex_tag}{p_tag}", target=target, pins=pins)
    def _prog(
        s_prev: BF16[M, D],
        r_i: BF16[M, D],
        proj_out: BF16[M, D],
        base_alpha_raw: BF16[D],
        pi_i: F32.scalar,
    ):
        beta = stdlib.sigmoid(f32(proj_out)) * stdlib.softplus(f32(base_alpha_raw))
        g = pi_i * beta
        return {"out": BF16(f32(s_prev) + g * (f32(r_i) - f32(s_prev)))}

    return _prog


# ---------------------------------------------------------------------------
# 2. Public Model-Agnostic BF16 Linear, Norm, & Map Dispatch Wrappers
# ---------------------------------------------------------------------------


def _validate_bf16_linear_operands(
    x: Any,
    w: Any,
    out: Any,
    *,
    bias: Any,
    epilogue: str,
    epilogue_vec: Any,
    workspace: Any,
    stream: Any,
    fn: str,
) -> tuple[int, int, int, str, Any, Any, bool]:
    """Validate all BF16 linear operands, overlap invariants, unified stream, and allocate ``out`` safely."""
    if len(x.shape) != 2 or len(w.shape) != 2:
        raise ValueError(f"{fn}: expected 2-D x[M, K] and w[N, K], got {tuple(x.shape)} and {tuple(w.shape)}")
    M, K = int(x.shape[0]), int(x.shape[1])
    N, Kw = int(w.shape[0]), int(w.shape[1])
    if K != Kw:
        raise ValueError(f"{fn}: K mismatch x={K} vs w={Kw}")
    epi = str(epilogue)
    if epi not in BF16_GEMV_EPILOGUES:
        raise ValueError(f"{fn}: epilogue must be in {BF16_GEMV_EPILOGUES}, got {epilogue!r}")
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("w", w, "bfloat16", fn)

    read_items: list[tuple[str, Any]] = [("x", x), ("w", w)]
    if bias is not None:
        if len(bias.shape) != 1 or int(bias.shape[0]) != N:
            raise ValueError(f"{fn}: bias shape {tuple(bias.shape)} != ({N},)")
        _check_cuda_contig("bias", bias, "bfloat16", fn)
        read_items.append(("bias", bias))
    if epi == "row_mul":
        if epilogue_vec is None:
            raise ValueError(f"{fn}: epilogue='row_mul' requires 1-D BF16 epilogue_vec[{N}]")
        if len(epilogue_vec.shape) != 1 or int(epilogue_vec.shape[0]) != N:
            raise ValueError(f"{fn}: epilogue_vec shape {tuple(epilogue_vec.shape)} != ({N},)")
        _check_cuda_contig("epilogue_vec", epilogue_vec, "bfloat16", fn)
        read_items.append(("epilogue_vec", epilogue_vec))
    elif epi == "res_add":
        if epilogue_vec is not None:
            if not hasattr(epilogue_vec, "shape") or tuple(int(v) for v in epilogue_vec.shape) != (M, N):
                got_sh = getattr(epilogue_vec, "shape", type(epilogue_vec).__name__)
                raise ValueError(f"{fn}: epilogue_vec shape {got_sh} != {(M, N)}")
            _check_cuda_contig("epilogue_vec", epilogue_vec, "bfloat16", fn)
            read_items.append(("epilogue_vec", epilogue_vec))
        elif out is None:
            raise ValueError(f"{fn}: epilogue='res_add' requires pre-populated 'out' or 'epilogue_vec'")
    elif epilogue_vec is not None:
        raise ValueError(f"{fn}: epilogue_vec is only valid for epilogue in ('row_mul', 'res_add'), got {epi!r}")

    dev_items: list[tuple[str, Any]] = list(read_items)
    res_aliases_out = epi == "res_add" and epilogue_vec is None
    if out is not None:
        if tuple(int(v) for v in out.shape) != (M, N):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != {(M, N)}")
        _check_cuda_contig("out", out, "bfloat16", fn)
        _check_writable("out", out, fn)
        dev_items.append(("out", out))

    _check_same_cuda_device(dev_items, fn)

    if out is not None and M > 0 and N > 0:
        for nm, buf in read_items:
            if _ranges_overlap(out, buf):
                if epi == "res_add" and nm == "epilogue_vec" and int(out.data_ptr()) == int(buf.data_ptr()):
                    res_aliases_out = True
                    continue
                raise ValueError(f"{fn}: out must not alias or overlap {nm}")

    stream_items: list[tuple[str, Any]] = list(dev_items)
    if workspace is not None:
        ws_part = workspace.partials if isinstance(workspace, splitk.SplitKWorkspace) else workspace
        if hasattr(ws_part, "data_ptr"):
            stream_items.append(("workspace", ws_part))
    stream_ref = _pick_stream_ref(stream_items)
    eff_stream = resolve_stream(ref=stream_ref, stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(x, eff_stream) as foreign_ext:
            out = alloc_like(x, (M, N), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)

    return M, N, K, epi, out, eff_stream, res_aliases_out


def bf16_gemv_dsl(
    x: Any,
    w: Any,
    out: Any = None,
    *,
    bias: Any = None,
    epilogue: str = "none",
    epilogue_vec: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative CuTe ``@kernel`` BF16 GEMV/small-batch linear ``out[M, N] = epilogue(x @ w.T (+ bias))``."""
    fn = "bf16_gemv_dsl"
    M, N, K, epi, out, eff_stream, _ = _validate_bf16_linear_operands(
        x,
        w,
        out,
        bias=bias,
        epilogue=epilogue,
        epilogue_vec=epilogue_vec,
        workspace=None,
        stream=stream,
        fn=fn,
    )
    if M == 0 or N == 0:
        return out

    has_bias = bias is not None
    bt, wpr, lpr = select_bf16_gemv_schedule(M, N, K)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    ck = _get_compiled(
        ("gemv", bt, epi, has_bias, wpr, lpr, use_pdl),
        eff_target,
        lambda tgt: _build_bf16_gemv_program(
            tgt, b_tile=bt, epilogue=epi, has_bias=has_bias, warps_per_row=wpr, lanes_per_row=lpr, pdl=use_pdl
        ),
    )
    kw: dict[str, Any] = {"x": x, "w": w, "y": out}
    if has_bias:
        kw["bias"] = bias
    if epi == "row_mul":
        kw["scale"] = epilogue_vec
    elif epi == "res_add":
        kw["res"] = epilogue_vec if epilogue_vec is not None else out
    ck(stream=eff_stream, **kw)
    return out


def _validate_linear_bf16_splitk(
    split_k: int | str,
    batch_invariant: bool,
    fn: str,
) -> tuple[int | str, bool]:
    if not isinstance(batch_invariant, bool):
        raise TypeError(f"{fn}: batch_invariant must be a bool, got {type(batch_invariant).__name__}")
    if isinstance(split_k, str):
        if split_k.strip().lower() != "auto":
            raise ValueError(f"{fn}: split_k must be 'auto' or an integer >= 1, got {split_k!r}")
        return "auto", batch_invariant
    if isinstance(split_k, bool) or not isinstance(split_k, int):
        raise TypeError(f"{fn}: split_k must be 'auto' or an integer >= 1, got {type(split_k).__name__}")
    if split_k < 1 or split_k > 65535:
        raise ValueError(f"{fn}: split_k must be in 1..65535, got {split_k}")
    return int(split_k), batch_invariant


def _try_splitk_bf16_gemm(
    x: Any,
    w: Any,
    out: Any,
    *,
    M: int,
    N: int,
    K: int,
    bias: Any,
    epilogue_vec: Any,
    workspace: Any,
    raw_target: str | None,
    eff_target: str,
    eff_stream: Any,
    fn: str,
    split_k: int | str = "auto",
    batch_invariant: bool = False,
    pdl: bool = True,
) -> bool:
    """Try Blackwell CuTe AOT ``splitk_bf16_gemm`` for low/medium-M TC linear; return True if launched."""
    eff_sk_req, bi = _validate_linear_bf16_splitk(split_k, batch_invariant, fn)
    is_explicit_sk = eff_sk_req != "auto"
    if (not bi and not is_explicit_sk and M < 8) or M < 1 or N < 512 or K < 64 or (N % 16) != 0 or (K % 64) != 0:
        if is_explicit_sk and int(eff_sk_req) > 1:
            raise ValueError(
                f"{fn}: explicit split_k={eff_sk_req} requires N >= 512, K >= 64, N % 16 == 0, K % 64 == 0; "
                f"got M={M}, N={N}, K={K}"
            )
        return False
    if (int(x.data_ptr()) % 16) != 0 or (int(w.data_ptr()) % 16) != 0 or (int(out.data_ptr()) % 16) != 0:
        if is_explicit_sk and int(eff_sk_req) > 1:
            raise ValueError(f"{fn}: explicit split_k={eff_sk_req} requires 16-byte aligned x, w, and out pointers")
        return False

    # Hosted TC bf16_gemm uses 128x128 (sm_12x) or 2-CTA 256x256 tcgen05 (sm_10x) output tiles.
    # For low/medium M or narrow N those tiles severely under-utilize SMs (24/70 SMs on sm_120a,
    # 24/148 SMs on B200 sm_100a), where Split-K TC (tile_m in {16, 64}, BN=64, BK=64) wins 1.5x-4.4x.
    # Defer to hosted bf16_gemm only in the large-M/wide-N compute-bound prefill regime when neither
    # an explicit split_k nor batch_invariant=True is requested.
    hosted_m_thresh = 256 if is_sm10x_target(eff_target) else 513
    if (
        not is_explicit_sk
        and not bi
        and M >= hosted_m_thresh
        and N >= 2048
        and (M % 16) == 0
        and (N % 64) == 0
    ):
        if _try_hosted_tc_kernel("bf16_gemm", raw_target) is not None:
            return False

    if is_explicit_sk:
        sk = int(eff_sk_req)
        k_blocks = K // 64
        if sk > k_blocks:
            raise ValueError(
                f"{fn}: split_k={sk} exceeds available K-blocks ({k_blocks} = K//64); "
                f"use split_k <= {k_blocks} or split_k='auto'"
            )
    elif not bi and workspace is None and _capture.depth > 0:
        # Stay strictly zero-allocation and avoid driver probes during CUDA Graph capture.
        sk = 1
    else:
        sk = splitk.choose_split_k(M, N, K, precision="bf16", target=eff_target, batch_invariant=bi)
    ws_obj: splitk.SplitKWorkspace | None = None
    eff_sk = sk
    hard_sk = is_explicit_sk or bi

    if workspace is not None:
        if isinstance(workspace, splitk.SplitKWorkspace):
            if hard_sk:
                if eff_sk > 1 and int(workspace.split_k) < eff_sk:
                    raise ValueError(
                        f"{fn}: workspace.split_k={int(workspace.split_k)} < "
                        f"{'explicit' if is_explicit_sk else 'batch-invariant'} split_k={eff_sk}"
                    )
            else:
                eff_sk = max(1, min(sk, int(workspace.split_k)))
            if eff_sk > 1:
                workspace.validate(M, N, eff_sk, ref=x)
                for nm, buf in (("w", w), ("out", out), ("bias", bias), ("epilogue_vec", epilogue_vec)):
                    if buf is not None and _ranges_overlap(workspace.partials, buf):
                        raise ValueError(f"{fn}: workspace.partials must not alias or overlap {nm}")
                ws_obj = workspace
            else:
                ws_obj = None
        else:
            _check_cuda_tensor("workspace", workspace, ("float32",), fn)
            _check_writable("workspace", workspace, fn)
            if (int(workspace.data_ptr()) % 16) != 0:
                raise ValueError(f"{fn}: workspace pointer must be 16-byte aligned")
            check_items: list[tuple[str, Any]] = [("x", x), ("w", w), ("out", out)]
            if bias is not None:
                check_items.append(("bias", bias))
            if epilogue_vec is not None:
                check_items.append(("epilogue_vec", epilogue_vec))
            _check_same_cuda_device([*check_items, ("workspace", workspace)], fn)
            for nm, buf in check_items:
                if _ranges_overlap(workspace, buf):
                    raise ValueError(f"{fn}: workspace must not alias or overlap {nm}")
            mn = M * N
            cap_sk = int(workspace.numel()) // mn if mn > 0 else 0
            if hard_sk:
                if eff_sk > 1 and cap_sk < eff_sk:
                    raise ValueError(
                        f"{fn}: workspace has {int(workspace.numel())} float32 elements, "
                        f"but {'explicit' if is_explicit_sk else 'batch-invariant'} split_k={eff_sk} "
                        f"for M={M}, N={N} requires at least {eff_sk * mn}"
                    )
            else:
                eff_sk = min(sk, cap_sk)
            if eff_sk >= 2:
                ws_view = workspace.reshape((-1,))[: eff_sk * mn].reshape((eff_sk, M, N))
                ws_obj = splitk.SplitKWorkspace(M=M, N=N, split_k=eff_sk, partials=ws_view)
            else:
                eff_sk = 1
                ws_obj = None
    elif _capture.depth > 0:
        if hard_sk and eff_sk > 1:
            from .._errors import CaptureError

            raise CaptureError(
                f"{fn}: {'explicit' if is_explicit_sk else 'batch-invariant'} split_k={eff_sk} "
                f"requires a pre-allocated float32 'workspace' of at least {eff_sk * M * N} elements "
                f"during CUDA Graph capture"
            )
        # Stay strictly zero-allocation during CUDAGraph capture when caller omitted workspace.
        eff_sk = 1
        ws_obj = None

    sk_kwargs: dict[str, Any] = {
        "split_k": eff_sk,
        "mode": "deterministic",
        "out": out,
        "workspace": ws_obj,
        "target": eff_target,
        "stream": eff_stream,
    }
    if bi:
        sk_kwargs["batch_invariant"] = True
    if not pdl:
        sk_kwargs["pdl"] = False
    splitk.splitk_bf16_gemm(x, w, **sk_kwargs)
    return True


def linear_bf16(
    x: Any,
    w: Any,
    out: Any = None,
    *,
    bias: Any = None,
    epilogue: str = "none",
    epilogue_vec: Any = None,
    use_hosted_gemm: bool = True,
    workspace: Any = None,
    split_k: int | str = "auto",
    batch_invariant: bool = False,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """BF16 linear dispatch: ``bf16_gemv_dsl`` for small-M/narrow-N, Split-K TC ``splitk_bf16_gemm`` for ``M >= 8``, hosted TC ``bf16_gemm`` for large prefill."""
    fn = "linear_bf16"
    eff_sk_req, bi = _validate_linear_bf16_splitk(split_k, batch_invariant, fn)
    M, N, K, epi, out, eff_stream, res_aliases_out = _validate_bf16_linear_operands(
        x,
        w,
        out,
        bias=bias,
        epilogue=epilogue,
        epilogue_vec=epilogue_vec,
        workspace=workspace,
        stream=stream,
        fn=fn,
    )
    if M == 0 or N == 0:
        return out

    def _apply_post_epilogue() -> None:
        if bias is not None:
            row_bias_add_bf16(out, bias, out, target=target, stream=eff_stream, pdl=pdl)
        if epi == "relu2":
            relu2_bf16(out, out, target=target, stream=eff_stream, pdl=pdl)
        elif epi == "row_mul":
            row_mul_bf16(out, epilogue_vec, out, target=target, stream=eff_stream, pdl=pdl)
        elif epi == "res_add":
            residual_gate_add_bf16(out, epilogue_vec, out, gate=None, target=target, stream=eff_stream, pdl=pdl)

    if use_hosted_gemm and not res_aliases_out:
        eff_target, _ = _resolve_target_pdl(target, pdl)
        if _try_splitk_bf16_gemm(
            x,
            w,
            out,
            M=M,
            N=N,
            K=K,
            bias=bias,
            epilogue_vec=epilogue_vec,
            workspace=workspace,
            raw_target=target,
            eff_target=eff_target,
            eff_stream=eff_stream,
            fn=fn,
            split_k=eff_sk_req,
            batch_invariant=bi,
            pdl=bool(pdl),
        ):
            _apply_post_epilogue()
            return out

        if (
            eff_sk_req == "auto"
            and not bi
            and M >= 16
            and (M % 16) == 0
            and N >= 1024
            and K >= 64
            and (N % 64) == 0
            and (K % 64) == 0
        ):
            hk = _try_hosted_tc_kernel("bf16_gemm", target)
            if hk is not None:
                hk(a=x, b=w, c=out, stream=eff_stream)
                _apply_post_epilogue()
                return out
    elif isinstance(eff_sk_req, int) and eff_sk_req > 1:
        raise ValueError(
            f"{fn}: explicit split_k={eff_sk_req} requires use_hosted_gemm=True and non-aliasing residual output"
        )

    return bf16_gemv_dsl(
        x,
        w,
        out,
        bias=bias,
        epilogue=epi,
        epilogue_vec=epilogue_vec,
        target=target,
        stream=eff_stream,
        pdl=pdl,
    )


def rms_norm_bf16(
    x: Any,
    weight: Any,
    out: Any = None,
    *,
    eps: float = 1e-5,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative 1-pass reg-cached BF16 RMSNorm: ``out = BF16(RMSNorm(x) * weight)``."""
    fn = "rms_norm_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("weight", weight, "bfloat16", fn)
    M, D = int(x.shape[0]), int(x.shape[1])
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if M == 0 or D == 0:
        return out
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(("rms_norm", use_pdl), eff_target, lambda tgt: _build_rms_norm_program(tgt, pdl=use_pdl))
    ck(stream=eff_stream, x=x, weight=weight, out=out, eps=float(eps))
    return out


def adaln_rmsnorm_bf16(
    x: Any,
    norm_w: Any,
    gamma: Any,
    beta: Any,
    out: Any = None,
    *,
    h_in: Any = None,
    input_mix: Any = None,
    eps: float = 1e-5,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative 1-pass AdaLN-RMSNorm: ``BF16((1 + gamma) * RMSNorm(x, norm_w) + beta (+ input_mix * h_in))``."""
    fn = "adaln_rmsnorm_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("norm_w", norm_w, "bfloat16", fn)
    _check_cuda_contig("gamma", gamma, "bfloat16", fn)
    _check_cuda_contig("beta", beta, "bfloat16", fn)
    M, D = int(x.shape[0]), int(x.shape[1])
    if (h_in is None) != (input_mix is None):
        raise ValueError(f"{fn}: h_in and input_mix must both be provided or both be None")
    has_mix = h_in is not None and input_mix is not None
    if has_mix:
        _check_cuda_contig("h_in", h_in, "bfloat16", fn)
        _check_cuda_contig("input_mix", input_mix, "bfloat16", fn)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if M == 0 or D == 0:
        return out
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(
        ("adaln_rmsnorm", has_mix, use_pdl),
        eff_target,
        lambda tgt: _build_adaln_rmsnorm_program(tgt, has_input_mix=has_mix, pdl=use_pdl),
    )
    kw: dict[str, Any] = {"x": x, "norm_w": norm_w, "gamma": gamma, "beta": beta, "out": out, "eps": float(eps)}
    if has_mix:
        kw["h_in"] = h_in
        kw["input_mix"] = input_mix
    ck(stream=eff_stream, **kw)
    return out


def res_add_rmsnorm_bf16(
    x: Any,
    y: Any,
    weight: Any,
    out_res: Any = None,
    out_norm: Any = None,
    *,
    gate: Any = None,
    eps: float = 1e-5,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any]:
    """Declarative fused residual add + RMSNorm returning ``(out_res, out_norm)``."""
    fn = "res_add_rmsnorm_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("y", y, "bfloat16", fn)
    _check_cuda_contig("weight", weight, "bfloat16", fn)
    M, D = int(x.shape[0]), int(x.shape[1])
    has_gate = gate is not None
    if has_gate:
        _check_cuda_contig("gate", gate, "bfloat16", fn)
    if out_res is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out_res' must be pre-allocated during CUDA Graph capture")
        out_res = alloc_like(x, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out_res", out_res, "bfloat16", fn)
    if out_norm is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out_norm' must be pre-allocated during CUDA Graph capture")
        out_norm = alloc_like(x, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out_norm", out_norm, "bfloat16", fn)
    if M == 0 or D == 0:
        return out_res, out_norm
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(
        ("res_add_rmsnorm", has_gate, use_pdl),
        eff_target,
        lambda tgt: _build_res_add_rmsnorm_program(tgt, has_gate=has_gate, pdl=use_pdl),
    )
    kw: dict[str, Any] = {"x": x, "y": y, "weight": weight, "out_res": out_res, "out_norm": out_norm, "eps": float(eps)}
    if has_gate:
        kw["gate"] = gate
    ck(stream=eff_stream, **kw)
    return out_res, out_norm


def res_add_adaln_rmsnorm_bf16(
    x: Any,
    y: Any,
    norm_w: Any,
    gamma: Any,
    beta: Any,
    out_res: Any = None,
    out_norm: Any = None,
    *,
    gate: Any = None,
    h_in: Any = None,
    input_mix: Any = None,
    eps: float = 1e-5,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any]:
    """Declarative fused residual add + AdaLN-RMSNorm (+ optional ``input_mix * h_in``) returning ``(out_res, out_norm)``."""
    fn = "res_add_adaln_rmsnorm_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("y", y, "bfloat16", fn)
    _check_cuda_contig("norm_w", norm_w, "bfloat16", fn)
    _check_cuda_contig("gamma", gamma, "bfloat16", fn)
    _check_cuda_contig("beta", beta, "bfloat16", fn)
    M, D = int(x.shape[0]), int(x.shape[1])
    has_gate = gate is not None
    if has_gate:
        _check_cuda_contig("gate", gate, "bfloat16", fn)
    if (h_in is None) != (input_mix is None):
        raise ValueError(f"{fn}: h_in and input_mix must both be provided or both be None")
    has_mix = h_in is not None and input_mix is not None
    if has_mix:
        _check_cuda_contig("h_in", h_in, "bfloat16", fn)
        _check_cuda_contig("input_mix", input_mix, "bfloat16", fn)
    if out_res is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out_res' must be pre-allocated during CUDA Graph capture")
        out_res = alloc_like(x, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out_res", out_res, "bfloat16", fn)
    if out_norm is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out_norm' must be pre-allocated during CUDA Graph capture")
        out_norm = alloc_like(x, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out_norm", out_norm, "bfloat16", fn)
    if M == 0 or D == 0:
        return out_res, out_norm
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(
        ("res_add_adaln_rmsnorm", has_gate, has_mix, use_pdl),
        eff_target,
        lambda tgt: _build_res_add_adaln_rmsnorm_program(tgt, has_gate=has_gate, has_input_mix=has_mix, pdl=use_pdl),
    )
    kw: dict[str, Any] = {
        "x": x,
        "y": y,
        "norm_w": norm_w,
        "gamma": gamma,
        "beta": beta,
        "out_res": out_res,
        "out_norm": out_norm,
        "eps": float(eps),
    }
    if has_gate:
        kw["gate"] = gate
    if has_mix:
        kw["h_in"] = h_in
        kw["input_mix"] = input_mix
    ck(stream=eff_stream, **kw)
    return out_res, out_norm


def gated_rmsnorm_bf16(
    x: Any,
    z: Any,
    weight: Any,
    out: Any = None,
    *,
    num_groups: int | None = None,
    eps: float = 1e-5,
    norm_before_gate: bool = False,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative grouped 3-D BF16 gated RMSNorm (accepts 2-D ``[M, G*GS]`` or 3-D ``[M, G, GS]``)."""
    fn = "gated_rmsnorm_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("z", z, "bfloat16", fn)
    _check_cuda_contig("weight", weight, "bfloat16", fn)
    if len(x.shape) == 3:
        M, G, GS = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if num_groups is not None and int(num_groups) != G:
            raise ValueError(f"{fn}: num_groups={num_groups} != x.shape[1]={G}")
        x3, z3 = x, z.view((M, G, GS)) if len(z.shape) == 2 else z
        w2 = weight.view((G, GS)) if len(weight.shape) == 1 else weight
        out_shape = (M, G, GS)
    elif len(x.shape) == 2:
        M, D = int(x.shape[0]), int(x.shape[1])
        G = 1 if num_groups is None else int(num_groups)
        if G <= 0 or (D % G) != 0:
            raise ValueError(f"{fn}: D={D} not divisible by num_groups={G}")
        GS = D // G
        x3 = x.view((M, G, GS))
        z3 = z.view((M, G, GS))
        w2 = weight.view((G, GS))
        out_shape = (M, D)
    else:
        raise ValueError(f"{fn}: expected 2-D or 3-D x, got shape {tuple(x.shape)}")

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, out_shape, dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if M == 0 or G == 0 or GS == 0:
        return out
    out3 = out.view((M, G, GS)) if len(out.shape) == 2 else out
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    nbg = bool(norm_before_gate)
    ck = _get_compiled(
        ("gated_rmsnorm", nbg, use_pdl),
        eff_target,
        lambda tgt: _build_gated_rmsnorm_program(tgt, norm_before_gate=nbg, pdl=use_pdl),
    )
    ck(stream=eff_stream, x=x3, z=z3, w=w2, out=out3, eps=float(eps))
    return out


def embed_gather_bf16(
    tokens: Any,
    table: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative OOB-clamped BF16 embedding gather ``out[m, d] = table[clamp(tokens[m], 0, V-1), d]``."""
    fn = "embed_gather_bf16"
    _check_cuda_contig("tokens", tokens, "int32", fn)
    _check_cuda_contig("table", table, "bfloat16", fn)
    tok1 = tokens.view((int(tokens.numel()),)) if len(tokens.shape) != 1 else tokens
    M = int(tok1.shape[0])
    D = int(table.shape[1])
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(table, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if M == 0 or D == 0:
        return out
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=table, stream=stream)
    ck = _get_compiled(
        ("map", "embed_gather", use_pdl),
        eff_target,
        lambda tgt: _build_map_program(tgt, kind="embed_gather", pdl=use_pdl),
    )
    ck(stream=eff_stream, tokens=tok1, table=table, out=out)
    return out


def _as_2d(t: Any) -> tuple[Any, bool]:
    if len(t.shape) == 2:
        return t, False
    if len(t.shape) == 1:
        return t.view((1, int(t.shape[0]))), True
    return t.view((int(math.prod(t.shape[:-1])), int(t.shape[-1]))), True


def relu2_bf16(
    x: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative BF16 ``relu(x)^2`` elementwise map (128-bit vectorized + tail-predicated, PDL)."""
    fn = "relu2_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if int(x.numel()) == 0:
        return out
    x2, _ = _as_2d(x)
    o2, _ = _as_2d(out)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(("map", "relu2", use_pdl), eff_target, lambda tgt: _build_map_program(tgt, kind="relu2", pdl=use_pdl))
    ck(stream=eff_stream, x=x2, out=o2)
    return out


def silu_bf16(
    x: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative BF16 ``silu(x)`` elementwise map (128-bit vectorized + tail-predicated, PDL)."""
    fn = "silu_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if int(x.numel()) == 0:
        return out
    x2, _ = _as_2d(x)
    o2, _ = _as_2d(out)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(("map", "silu", use_pdl), eff_target, lambda tgt: _build_map_program(tgt, kind="silu", pdl=use_pdl))
    ck(stream=eff_stream, x=x2, out=o2)
    return out


def residual_gate_add_bf16(
    x: Any,
    y: Any,
    out: Any = None,
    *,
    gate: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative BF16 gated/ungated residual add ``BF16(x + (1 + gate) * y)`` or ``BF16(x + y)``."""
    fn = "residual_gate_add_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("y", y, "bfloat16", fn)
    has_gate = gate is not None
    if has_gate:
        _check_cuda_contig("gate", gate, "bfloat16", fn)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if int(x.numel()) == 0:
        return out
    x2, _ = _as_2d(x)
    y2, _ = _as_2d(y)
    o2, _ = _as_2d(out)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    kind = "residual_gate_add" if has_gate else "residual_add"
    ck = _get_compiled(("map", kind, use_pdl), eff_target, lambda tgt: _build_map_program(tgt, kind=kind, pdl=use_pdl))
    if has_gate:
        ck(stream=eff_stream, x=x2, y=y2, gate=gate, out=o2)
    else:
        ck(stream=eff_stream, x=x2, y=y2, out=o2)
    return out


def row_bias_add_bf16(
    x: Any,
    bias: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative BF16 broadcast 1-D bias add ``out[m, d] = BF16(x[m, d] + bias[d])``."""
    fn = "row_bias_add_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("bias", bias, "bfloat16", fn)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if int(x.numel()) == 0:
        return out
    x2, _ = _as_2d(x)
    o2, _ = _as_2d(out)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(
        ("map", "row_bias_add", use_pdl),
        eff_target,
        lambda tgt: _build_map_program(tgt, kind="row_bias_add", pdl=use_pdl),
    )
    ck(stream=eff_stream, x=x2, bias=bias, out=o2)
    return out


def row_mul_bf16(
    x: Any,
    vec: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative BF16 broadcast 1-D row multiply ``out[m, d] = BF16(x[m, d] * vec[d])``."""
    fn = "row_mul_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("vec", vec, "bfloat16", fn)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if int(x.numel()) == 0:
        return out
    x2, _ = _as_2d(x)
    o2, _ = _as_2d(out)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=x, stream=stream)
    ck = _get_compiled(
        ("map", "row_mul", use_pdl),
        eff_target,
        lambda tgt: _build_map_program(tgt, kind="row_mul", pdl=use_pdl),
    )
    ck(stream=eff_stream, x=x2, vec=vec, out=o2)
    return out


def copy_col_slice_bf16(
    src: Any,
    dst: Any = None,
    *,
    col_offset: int,
    width: int,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative BF16 2-D column-slice copy ``dst[m, 0:width] = src[m, col_offset:col_offset+width]``."""
    fn = "copy_col_slice_bf16"
    _check_cuda_dtype("src", src, "bfloat16", fn)
    if len(src.shape) != 2:
        raise ValueError(f"{fn}: expected 2-D src[M, total_w], got {tuple(src.shape)}")
    M, total_w = int(src.shape[0]), int(src.shape[1])
    off = int(col_offset)
    w = int(width)
    if off < 0 or w < 0 or (off + w) > total_w:
        raise ValueError(f"{fn}: slice [{off}:{off + w}] out of bounds for width {total_w}")
    if dst is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'dst' must be pre-allocated during CUDA Graph capture")
        dst = alloc_like(src, (M, w), dtype="bfloat16")
    else:
        _check_cuda_contig("dst", dst, "bfloat16", fn)
    if M == 0 or w == 0:
        return dst
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=src, stream=stream)
    src_view = src[:, off : off + w]
    ck = _get_compiled(
        ("map", "copy_col_slice", use_pdl),
        eff_target,
        lambda tgt: _build_map_program(tgt, kind="copy_col_slice", pdl=use_pdl),
    )
    ck(stream=eff_stream, src=src_view, dst=dst)
    return dst


def loop_state_update_bf16(
    s_prev: Any,
    r_i: Any,
    proj_out: Any,
    base_alpha_raw: Any,
    out: Any = None,
    *,
    pi_i: float = 1.0,
    exit_gate: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative fused adaptive-delta loop state update + optional exit gate."""
    fn = "loop_state_update_bf16"
    _check_cuda_contig("s_prev", s_prev, "bfloat16", fn)
    _check_cuda_contig("r_i", r_i, "bfloat16", fn)
    _check_cuda_contig("proj_out", proj_out, "bfloat16", fn)
    _check_cuda_contig("base_alpha_raw", base_alpha_raw, "bfloat16", fn)
    M, D = int(s_prev.shape[0]), int(s_prev.shape[1])
    has_ex = exit_gate is not None
    if has_ex:
        _check_cuda_contig("exit_gate", exit_gate, "bfloat16", fn)
    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        out = alloc_like(s_prev, (M, D), dtype="bfloat16")
    else:
        _check_cuda_contig("out", out, "bfloat16", fn)
    if M == 0 or D == 0:
        return out
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    eff_stream = resolve_stream(ref=s_prev, stream=stream)
    ck = _get_compiled(
        ("loop_state_update", has_ex, use_pdl),
        eff_target,
        lambda tgt: _build_loop_state_update_program(tgt, has_exit_gate=has_ex, pdl=use_pdl),
    )
    kw: dict[str, Any] = {
        "s_prev": s_prev,
        "r_i": r_i,
        "proj_out": proj_out,
        "base_alpha_raw": base_alpha_raw,
        "out": out,
        "pi_i": float(pi_i),
    }
    if has_ex:
        kw["exit_gate"] = exit_gate
    ck(stream=eff_stream, **kw)
    return out


def encoder_embed_layernorm_bf16(
    token_ids: Any,
    positions: Any,
    token_type_ids: Any,
    word_emb: Any,
    pos_emb: Any,
    type_emb: Any,
    ln_w: Any,
    ln_b: Any,
    out: Any = None,
    eps: float = 1e-12,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Fused ``word + pos + token_type`` embedding gather + FP32 LayerNorm -> BF16 (handles ``token_type_ids=None`` or int)."""
    from ._embed_cute import encoder_embed_layernorm_bf16 as _cute_encoder_embed_layernorm_bf16

    return _cute_encoder_embed_layernorm_bf16(
        token_ids,
        positions,
        token_type_ids,
        word_emb,
        pos_emb,
        type_emb,
        ln_w,
        ln_b,
        out,
        eps,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def res_add_bias_layernorm_bf16(
    x: Any,
    residual: Any,
    bias: Any,
    ln_w: Any,
    ln_b: Any,
    out: Any = None,
    eps: float = 1e-12,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative fused ``(x + [bias] + residual) -> FP32 LayerNorm -> BF16`` (``bias`` optional)."""
    fn = "res_add_bias_layernorm_bf16"
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f"{fn}: eps must be a finite positive float, got {type(eps).__name__} ({eps!r})")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"{fn}: eps must be finite and > 0, got {eps!r}")
    _check_cuda_contig("x", x, "bfloat16", fn)
    _check_cuda_contig("residual", residual, "bfloat16", fn)
    _check_cuda_contig("ln_w", ln_w, "bfloat16", fn)
    _check_cuda_contig("ln_b", ln_b, "bfloat16", fn)
    if len(x.shape) == 0:
        raise ValueError(f"{fn}: x must be at least 1-D, got 0-D")
    if tuple(int(v) for v in x.shape) != tuple(int(v) for v in residual.shape):
        raise ValueError(f"{fn}: x shape {tuple(x.shape)} != residual shape {tuple(residual.shape)}")
    x2, _ = _as_2d(x)
    r2, _ = _as_2d(residual)
    M, D = int(x2.shape[0]), int(x2.shape[1])
    if tuple(int(v) for v in ln_w.shape) != (D,) or tuple(int(v) for v in ln_b.shape) != (D,):
        raise ValueError(f"{fn}: ln_w/ln_b shapes must be ({D},), got {tuple(ln_w.shape)}/{tuple(ln_b.shape)}")

    has_bias = bias is not None
    items: list[tuple[str, Any]] = [("x", x), ("residual", residual), ("ln_w", ln_w), ("ln_b", ln_b)]
    if has_bias:
        _check_cuda_contig("bias", bias, "bfloat16", fn)
        if tuple(int(v) for v in bias.shape) != (D,):
            raise ValueError(f"{fn}: bias shape {tuple(bias.shape)} != ({D},)")
        items.append(("bias", bias))

    if out is not None:
        _check_cuda_contig("out", out, "bfloat16", fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != tuple(int(v) for v in x.shape):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != x shape {tuple(x.shape)}")
        items.append(("out", out))

    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(x, eff_stream) as foreign_ext:
            out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)
    elif M > 0 and D > 0:
        for nm, buf in (("bias", bias), ("ln_w", ln_w), ("ln_b", ln_b)):
            if buf is not None and _ranges_overlap(out, buf):
                raise ValueError(f"{fn}: out must not overlap broadcast input {nm}")
        for nm, buf in (("x", x), ("residual", residual)):
            if _ranges_overlap(out, buf) and not _is_exact_same_buffer(out, buf):
                raise ValueError(f"{fn}: out must not partially overlap {nm} (only exact in-place allowed)")

    if M == 0 or D == 0:
        return out
    o2, _ = _as_2d(out)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    ck = _get_compiled(
        ("res_add_bias_layernorm", has_bias, use_pdl),
        eff_target,
        lambda tgt: _build_res_add_bias_layernorm_program(tgt, has_bias=has_bias, pdl=use_pdl),
    )
    kw: dict[str, Any] = {"x": x2, "residual": r2, "ln_w": ln_w, "ln_b": ln_b, "out": o2, "eps": eps_f}
    if has_bias:
        kw["bias"] = bias
    ck(stream=eff_stream, **kw)
    return out


def bias_gelu_bf16(
    x: Any,
    bias: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Declarative fused ``(x + [bias]) -> exact erf FP32 GELU -> BF16`` (``bias`` optional)."""
    fn = "bias_gelu_bf16"
    _check_cuda_contig("x", x, "bfloat16", fn)
    if len(x.shape) == 0:
        raise ValueError(f"{fn}: x must be at least 1-D, got 0-D")
    x2, _ = _as_2d(x)
    M, D = int(x2.shape[0]), int(x2.shape[1])

    has_bias = bias is not None
    items: list[tuple[str, Any]] = [("x", x)]
    if has_bias:
        _check_cuda_contig("bias", bias, "bfloat16", fn)
        if tuple(int(v) for v in bias.shape) != (D,):
            raise ValueError(f"{fn}: bias shape {tuple(bias.shape)} != ({D},)")
        items.append(("bias", bias))

    if out is not None:
        _check_cuda_contig("out", out, "bfloat16", fn)
        _check_writable("out", out, fn)
        if tuple(int(v) for v in out.shape) != tuple(int(v) for v in x.shape):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != x shape {tuple(x.shape)}")
        items.append(("out", out))

    dev_idx = _check_same_cuda_device(items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    eff_stream = resolve_stream(ref=_pick_stream_ref(items), stream=stream)

    if out is None:
        if _capture.depth > 0:
            raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(x, eff_stream) as foreign_ext:
            out = alloc_like(x, tuple(int(v) for v in x.shape), dtype="bfloat16")
            _record_foreign_stream(out, foreign_ext)
    elif M > 0 and D > 0:
        if bias is not None and _ranges_overlap(out, bias):
            raise ValueError(f"{fn}: out must not overlap broadcast input bias")
        if _ranges_overlap(out, x) and not _is_exact_same_buffer(out, x):
            raise ValueError(f"{fn}: out must not partially overlap x (only exact in-place allowed)")

    if M == 0 or D == 0:
        return out
    o2, _ = _as_2d(out)
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    kind = "bias_gelu" if has_bias else "gelu"
    ck = _get_compiled(
        ("map", kind, use_pdl),
        eff_target,
        lambda tgt: _build_map_program(tgt, kind=kind, pdl=use_pdl),
    )
    if has_bias:
        ck(stream=eff_stream, x=x2, bias=bias, out=o2)
    else:
        ck(stream=eff_stream, x=x2, out=o2)
    return out


# ---------------------------------------------------------------------------
# 3. Offline AOT Precompilation Inventory (Gate 1 Air-Gapped Bundling)
# ---------------------------------------------------------------------------


def list_model_dsl_programs(
    target: str,
    *,
    pdl: bool = True,
) -> list[tuple[tuple[Any, ...], Any]]:
    """Return ``[(cache_key, Program), ...]`` for all declarative inference DSL kernels on ``target``."""
    eff_target, use_pdl = _resolve_target_pdl(target, pdl)
    progs: list[tuple[tuple[Any, ...], Any]] = []

    # 1. BF16 GEMV matrix across b_tile in {1, 4, 8} and all schedule shapes hit by inference models
    gemv_specs: list[tuple[str, bool, tuple[tuple[int, int], ...]]] = [
        ("none", False, ((1, 32), (2, 32), (4, 32), (1, 16), (1, 8))),
        ("none", True, ((1, 32), (2, 32), (4, 32), (1, 16))),
        ("relu2", False, ((1, 32), (2, 32), (4, 32), (1, 16))),
        ("row_mul", False, ((1, 32), (2, 32), (4, 32), (1, 16))),
        ("res_add", False, ((1, 32), (2, 32), (4, 32), (1, 16), (1, 8))),
    ]
    for bt in (1, 4, 8):
        for epi, hb, wl_list in gemv_specs:
            for wpr, lpr in wl_list:
                if bt == 4 and wpr == 1 and lpr == 32:
                    continue
                key = ("gemv", bt, epi, hb, wpr, lpr, use_pdl)
                progs.append(
                    (
                        key,
                        _build_bf16_gemv_program(
                            eff_target,
                            b_tile=bt,
                            epilogue=epi,
                            has_bias=hb,
                            warps_per_row=wpr,
                            lanes_per_row=lpr,
                            pdl=use_pdl,
                        ),
                    )
                )

    # 2. Five declarative cta_rows norms
    progs.append((("rms_norm", use_pdl), _build_rms_norm_program(eff_target, pdl=use_pdl)))
    for has_mix in (False, True):
        progs.append(
            (
                ("adaln_rmsnorm", has_mix, use_pdl),
                _build_adaln_rmsnorm_program(eff_target, has_input_mix=has_mix, pdl=use_pdl),
            )
        )
    for has_gate in (False, True):
        progs.append(
            (
                ("res_add_rmsnorm", has_gate, use_pdl),
                _build_res_add_rmsnorm_program(eff_target, has_gate=has_gate, pdl=use_pdl),
            )
        )
    for has_gate in (False, True):
        for has_mix in (False, True):
            progs.append(
                (
                    ("res_add_adaln_rmsnorm", has_gate, has_mix, use_pdl),
                    _build_res_add_adaln_rmsnorm_program(
                        eff_target, has_gate=has_gate, has_input_mix=has_mix, pdl=use_pdl
                    ),
                )
            )
    for nbg in (False, True):
        progs.append(
            (
                ("gated_rmsnorm", nbg, use_pdl),
                _build_gated_rmsnorm_program(eff_target, norm_before_gate=nbg, pdl=use_pdl),
            )
        )
    for has_bias in (False, True):
        progs.append(
            (
                ("res_add_bias_layernorm", has_bias, use_pdl),
                _build_res_add_bias_layernorm_program(eff_target, has_bias=has_bias, pdl=use_pdl),
            )
        )

    # 3. Vectorized tail-predicated map / gather ops
    for kind in (
        "embed_gather",
        "relu2",
        "silu",
        "residual_gate_add",
        "residual_add",
        "row_bias_add",
        "row_mul",
        "copy_col_slice",
        "bias_gelu",
        "gelu",
    ):
        progs.append((("map", kind, use_pdl), _build_map_program(eff_target, kind=kind, pdl=use_pdl)))

    # 4. Adaptive-delta loop state update declarative @kernel
    for has_ex in (False, True):
        progs.append(
            (
                ("loop_state_update", has_ex, use_pdl),
                _build_loop_state_update_program(eff_target, has_exit_gate=has_ex, pdl=use_pdl),
            )
        )

    return progs


def precompile_model_dsl_ops(
    target: str,
    *,
    pdl: bool = True,
    max_workers: int | None = None,
) -> list[Any]:
    """CPU-precompile all declarative inference DSL ``.so`` artifacts for ``target`` in parallel.

    Always invokes ``sleek.compile(...)`` (hitting disk cache on warm rebuilds) so offline bundle
    trackers capture every ``.so`` directory cleanly, and enforces ``0 B`` local-memory spills.
    """
    eff_target = str(resolve_target(target))
    items = list_model_dsl_programs(eff_target, pdl=pdl)
    if max_workers is None:
        env_lim = os.environ.get("SLEEK_CPU_LIMIT", "").strip()
        workers = int(env_lim) if (env_lim.isdigit() and int(env_lim) >= 1) else min(8, os.cpu_count() or 4)
    else:
        workers = max(1, int(max_workers))

    def _compile_one(item: tuple[tuple[Any, ...], Any]) -> tuple[tuple[Any, ...], Any]:
        ckey, prog = item
        ck = sleek.compile(prog, target=eff_target, allow_spill=False)
        return ckey, ck

    compiled: list[Any] = []
    if workers <= 1 or len(items) <= 1:
        pairs = [_compile_one(it) for it in items]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
            pairs = list(pool.map(_compile_one, items))

    with _COMPILED_LOCK:
        for ckey, ck in pairs:
            _COMPILED_CACHE[(ckey, eff_target)] = ck
            compiled.append(ck)
    return compiled
