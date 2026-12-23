# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Layer-5 runtime launchers for pure-PTX Blackwell FP8 (``E4M3``) attention (``sm_10x`` & ``sm_12x``)."""
from __future__ import annotations

import math
from typing import Any

from .dsl._core.base import EmitError, Where
from .dsl._core.emit.sm10x.attn.fp8 import fp8_attn_tcgen05_ptx, fp8_attn_tcgen05_smem_bytes
from .dsl._core.emit.sm12x.attn_fp8 import fp8_attn_sm12x_ptx
from .ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    encode_tma_3d_u8,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)

__all__ = [
    "launch_fp8_attn_sm12x",
    "launch_fp8_attn_tcgen05",
    "resolve_fp8_scale_arg",
]


def resolve_fp8_scale_arg(
    scale_obj: Any,
    *,
    name: str,
    B: int,
    H: int,
    D: int = 1,
    n_kv_blk: int = 1,
    granularity: str = "per_head",
    causal: bool = False,
    allow_causal_scale_leak: bool = False,
) -> tuple[Any, float, int, int]:
    """Normalize a Q/K/V FP8 scale argument into ``(ptr_arg, scalar_mult, b_stride, h_stride)`` (zero-copy)."""
    if scale_obj is None:
        return ("u64", 0), 1.0, 0, 0
    if isinstance(scale_obj, (int, float)) and not isinstance(scale_obj, bool):
        sc_f = float(scale_obj)
        if (
            name == "v_scale"
            and sc_f != 1.0
            and bool(causal)
            and granularity in ("per_channel", "per_block")
            and not bool(allow_causal_scale_leak)
        ):
            raise EmitError(
                "E-ATTN-CAUSAL-SCALE-LEAK",
                f"causal FP8 attention with v_scale_granularity={granularity!r} refuses non-1.0 scalar "
                f"v_scale={sc_f!r}: a single scalar acts as a shared per-tensor V scale across future keys",
                Where.here(),
                "pass a proper per-channel/per-block CUDA float32 v_scale tensor, use v_scale=None/1.0, "
                "set causal=False, or explicitly opt in with allow_causal_scale_leak=True "
                "(OPT_CONTRACT('attn_fp8_shared_v_scale'))",
            )
        return ("u64", 0), sc_f, 0, 0
    if not getattr(scale_obj, "is_cuda", False):
        raise TypeError(f"{name} must be None, float, or a CUDA float32 tensor, got {type(scale_obj).__name__}")
    if dtype_name(scale_obj) != "float32":
        raise TypeError(f"{name} must have dtype float32, got {dtype_name(scale_obj)}")
    if hasattr(scale_obj, "is_contiguous") and not scale_obj.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    shp = tuple(int(x) for x in scale_obj.shape)
    if granularity == "per_tensor":
        if shp in ((), (1,), (1, 1), (1, 1, 1), (1, 1, 1, 1)):
            return scale_obj, 1.0, 0, 0
        raise ValueError(f"{name} (per_tensor) expects shape (1,), got {shp}")
    if granularity == "per_head":
        if shp in ((), (1,)):
            return scale_obj, 1.0, 0, 0
        if shp == (H,):
            return scale_obj, 1.0, 0, 1
        if shp in ((B, H), (B, H, 1), (B, H, 1, 1)):
            return scale_obj, 1.0, H, 1
        raise ValueError(f"{name} (per_head) expects shape (1,), ({H},), or ({B}, {H}), got {shp}")
    if granularity == "per_channel":
        if shp == (D,):
            return scale_obj, 1.0, 0, 0
        if shp == (H, D):
            return scale_obj, 1.0, 0, D
        if shp in ((B, H, D), (B, H, 1, D)):
            return scale_obj, 1.0, H * D, D
        raise ValueError(f"{name} (per_channel) expects shape ({D},), ({H}, {D}), or ({B}, {H}, {D}), got {shp}")
    if granularity == "per_block":
        if shp == (H, n_kv_blk):
            return scale_obj, 1.0, 0, n_kv_blk
        if shp == (B, H, n_kv_blk):
            return scale_obj, 1.0, H * n_kv_blk, n_kv_blk
        raise ValueError(
            f"{name} (per_block) expects shape ({H}, {n_kv_blk}) or ({B}, {H}, {n_kv_blk}), got {shp}"
        )
    raise ValueError(f"unsupported scale granularity={granularity!r}")


def _get_fp8_tcgen05_kernel(
    target: str,
    *,
    head_dim: int,
    causal: bool,
    batched: bool,
    kv_stages: int,
    v_scale_granularity: str,
    bf16_diagonal_band: bool,
) -> NativeKernel:
    use_diag = bool(bf16_diagonal_band and causal)
    tag_c = "causal" if causal else "full"
    tag_b = "4d" if batched else "3d"
    tag_d = "_bf16diag" if use_diag else ""
    kname = f"sleek_fp8_attn_tcgen05_{tag_c}_{tag_b}_d{head_dim}_{v_scale_granularity}{tag_d}"

    def _compile() -> bytes:
        ptx = fp8_attn_tcgen05_ptx(
            target,
            head_dim=head_dim,
            causal=causal,
            batched=batched,
            kv_stages=kv_stages,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "attn_fp8_tcgen05",
        (target, head_dim, causal, batched, kv_stages, v_scale_granularity, use_diag),
        kname,
        _compile,
    )


def launch_fp8_attn_tcgen05(
    q: Any,
    k: Any,
    v: Any,
    *,
    q_scale: Any = None,
    k_scale: Any = None,
    v_scale: Any = None,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    v_bf16: Any = None,
    allow_causal_scale_leak: bool = False,
    causal: bool = True,
    scale: float | None = None,
    q_offset: int = 0,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    kv_stages: int = 2,
    target: str | None = None,
    stream: Any = None,
):
    """Launch pure-PTX 8.8 ``sm_100f``/``sm_103f`` FP8 (``E4M3``) ``tcgen05`` FlashAttention-4 forward.

    Default ``kv_stages=2`` (83 KiB SMEM -> 2 concurrent CTAs/SM, 512/512 TMEM cols/SM) was
    synthesized and verified by the offline schedule synthesizer (+56%–+64% faster than ``kv_stages=4`` on B200/B300, 0-bit exact).
    """
    batched = len(q.shape) == 4
    if batched:
        B, Hq, T, D = (int(x) for x in q.shape)
        _, Hkv, TKV, _ = (int(x) for x in k.shape)
        out_shape = (B, Hq, T, D)
        lse_shape = (B, Hq, T)
    else:
        B = 1
        T, Hq, D = (int(x) for x in q.shape)
        TKV, Hkv, _ = (int(x) for x in k.shape)
        out_shape = (T, Hq, D)
        lse_shape = (T, Hq)

    eff_target = str(resolve_target(target, fallback="sm_100f") or "sm_100f")
    swz = "128b" if D == 128 else "64b"
    kv_stages = int(kv_stages)

    out_t = out if out is not None else alloc_like(q, out_shape, dtype="bfloat16")
    if return_lse:
        lse_t = lse if lse is not None else alloc_like(q, lse_shape, dtype="float32")
        lse_arg: Any = lse_t
    elif lse is not None:
        lse_t = lse
        lse_arg = lse_t
    else:
        lse_t = None
        lse_arg = ("u64", 0)

    use_diag = bool(bf16_diagonal_band and causal)
    if use_diag and v_bf16 is None:
        raise ValueError("launch_fp8_attn_tcgen05: bf16_diagonal_band=True requires v_bf16 tensor")

    n_kv_blk = (TKV + 127) // 128
    qs_arg, qs_sc, qs_bs, qs_hs = resolve_fp8_scale_arg(
        q_scale, name="q_scale", B=B, H=Hq, granularity="per_head"
    )
    ks_arg, ks_sc, ks_bs, ks_hs = resolve_fp8_scale_arg(
        k_scale, name="k_scale", B=B, H=Hkv, granularity="per_head"
    )
    vs_arg, vs_sc, vs_bs, vs_hs = resolve_fp8_scale_arg(
        v_scale,
        name="v_scale",
        B=B,
        H=Hkv,
        D=D,
        n_kv_blk=max(1, n_kv_blk),
        granularity=v_scale_granularity,
        causal=causal,
        allow_causal_scale_leak=allow_causal_scale_leak,
    )
    vbf_arg: Any = v_bf16 if (use_diag and v_bf16 is not None) else ("u64", 0)

    if T == 0 or TKV == 0:
        if T > 0:
            out_t.zero_()
            if lse_t is not None:
                lse_t.fill_(float("-inf"))
        return (out_t, lse_t) if return_lse else out_t

    if batched:
        tmap_q = encode_tma_3d_u8(q.reshape((B * Hq, T, D)), box_d0=D, box_d1=128, box_d2=1, swizzle=swz)
        tmap_k = encode_tma_3d_u8(k.reshape((B * Hkv, TKV, D)), box_d0=D, box_d1=128, box_d2=1, swizzle=swz)
        tmap_v = encode_tma_3d_u8(v.reshape((B * Hkv, TKV, D)), box_d0=D, box_d1=128, box_d2=1, swizzle=swz)
    else:
        tmap_q = encode_tma_3d_u8(q, box_d0=D, box_d1=1, box_d2=128, swizzle=swz)
        tmap_k = encode_tma_3d_u8(k, box_d0=D, box_d1=1, box_d2=128, swizzle=swz)
        tmap_v = encode_tma_3d_u8(v, box_d0=D, box_d1=1, box_d2=128, swizzle=swz)

    eff_scale = ((1.0 / math.sqrt(float(D))) if scale is None else float(scale)) * qs_sc * ks_sc
    nk = _get_fp8_tcgen05_kernel(
        eff_target,
        head_dim=D,
        causal=causal,
        batched=batched,
        kv_stages=kv_stages,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
    )
    smem_bytes = fp8_attn_tcgen05_smem_bytes(
        head_dim=D, kv_stages=kv_stages, bf16_diagonal_band=use_diag
    )
    n_q_tiles = (T + 127) // 128
    if n_q_tiles > 0:
        eff_stream = resolve_stream(ref=q, stream=stream)
        nk.launch(
            (n_q_tiles, Hq, B),
            (192, 1, 1),
            [
                ("bytes", tmap_q),
                ("bytes", tmap_k),
                ("bytes", tmap_v),
                out_t,
                lse_arg,
                qs_arg,
                ks_arg,
                vs_arg,
                vbf_arg,
                ("u32", T),
                ("u32", TKV),
                ("u32", Hq),
                ("u32", Hkv),
                ("u32", Hq // Hkv),
                ("i32", int(q_offset)),
                ("f32", eff_scale),
                ("f32", vs_sc),
                ("u32", qs_bs),
                ("u32", qs_hs),
                ("u32", ks_bs),
                ("u32", ks_hs),
                ("u32", vs_bs),
                ("u32", vs_hs),
            ],
            smem=smem_bytes,
            stream=eff_stream,
        )
    return (out_t, lse_t) if return_lse else out_t


def _get_fp8_sm12x_kernel(
    target: str,
    *,
    head_dim: int,
    causal: bool,
    batched: bool,
    v_scale_granularity: str,
    bf16_diagonal_band: bool,
) -> NativeKernel:
    use_diag = bool(bf16_diagonal_band and causal)
    tag_c = "causal" if causal else "full"
    tag_b = "4d" if batched else "3d"
    tag_d = "_bf16diag" if use_diag else ""
    kname = f"sleek_fp8_attn_sm12x_{tag_c}_{tag_b}_d{head_dim}_{v_scale_granularity}{tag_d}"

    def _compile() -> bytes:
        ptx = fp8_attn_sm12x_ptx(
            target,
            head_dim=head_dim,
            causal=causal,
            batched=batched,
            v_scale_granularity=v_scale_granularity,
            bf16_diagonal_band=bf16_diagonal_band,
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False, lint=True)
        return cubin

    return get_native_kernel(
        "attn_fp8_sm12x",
        (target, head_dim, causal, batched, v_scale_granularity, use_diag),
        kname,
        _compile,
    )


def launch_fp8_attn_sm12x(
    q: Any,
    k: Any,
    v: Any,
    *,
    q_scale: Any = None,
    k_scale: Any = None,
    v_scale: Any = None,
    v_scale_granularity: str = "per_channel",
    bf16_diagonal_band: bool = False,
    v_bf16: Any = None,
    allow_causal_scale_leak: bool = False,
    causal: bool = True,
    scale: float | None = None,
    q_offset: int = 0,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    target: str | None = None,
    stream: Any = None,
):
    """Launch pure-PTX 8.8 ``sm_120a``/``sm_121a`` FP8 (``E4M3``) warp-MMA attention forward."""
    batched = len(q.shape) == 4
    if batched:
        B, Hq, T, D = (int(x) for x in q.shape)
        _, Hkv, TKV, _ = (int(x) for x in k.shape)
        out_shape = (B, Hq, T, D)
        lse_shape = (B, Hq, T)
    else:
        B = 1
        T, Hq, D = (int(x) for x in q.shape)
        TKV, Hkv, _ = (int(x) for x in k.shape)
        out_shape = (T, Hq, D)
        lse_shape = (T, Hq)

    eff_target = str(resolve_target(target, fallback="sm_120a") or "sm_120a")

    out_t = out if out is not None else alloc_like(q, out_shape, dtype="bfloat16")
    if return_lse:
        lse_t = lse if lse is not None else alloc_like(q, lse_shape, dtype="float32")
        lse_arg: Any = lse_t
    elif lse is not None:
        lse_t = lse
        lse_arg = lse_t
    else:
        lse_t = None
        lse_arg = ("u64", 0)

    use_diag = bool(bf16_diagonal_band and causal)
    if use_diag and v_bf16 is None:
        raise ValueError("launch_fp8_attn_sm12x: bf16_diagonal_band=True requires v_bf16 tensor")

    n_kv_blk = (TKV + 63) // 64
    qs_arg, qs_sc, qs_bs, qs_hs = resolve_fp8_scale_arg(
        q_scale, name="q_scale", B=B, H=Hq, granularity="per_head"
    )
    ks_arg, ks_sc, ks_bs, ks_hs = resolve_fp8_scale_arg(
        k_scale, name="k_scale", B=B, H=Hkv, granularity="per_head"
    )
    vs_arg, vs_sc, vs_bs, vs_hs = resolve_fp8_scale_arg(
        v_scale,
        name="v_scale",
        B=B,
        H=Hkv,
        D=D,
        n_kv_blk=max(1, n_kv_blk),
        granularity=v_scale_granularity,
        causal=causal,
        allow_causal_scale_leak=allow_causal_scale_leak,
    )
    vbf_arg: Any = v_bf16 if (use_diag and v_bf16 is not None) else ("u64", 0)

    eff_scale = ((1.0 / math.sqrt(float(D))) if scale is None else float(scale)) * qs_sc * ks_sc
    nk = _get_fp8_sm12x_kernel(
        eff_target,
        head_dim=D,
        causal=causal,
        batched=batched,
        v_scale_granularity=v_scale_granularity,
        bf16_diagonal_band=bf16_diagonal_band,
    )
    n_q_tiles = (T + 63) // 64
    if n_q_tiles > 0:
        eff_stream = resolve_stream(ref=q, stream=stream)
        nk.launch(
            (n_q_tiles, Hq, B),
            (128, 1, 1),
            [
                q,
                k,
                v,
                out_t,
                lse_arg,
                qs_arg,
                ks_arg,
                vs_arg,
                vbf_arg,
                ("u32", T),
                ("u32", TKV),
                ("u32", Hq),
                ("u32", Hkv),
                ("u32", Hq // Hkv),
                ("i32", int(q_offset)),
                ("f32", eff_scale),
                ("f32", vs_sc),
                ("u32", qs_bs),
                ("u32", qs_hs),
                ("u32", ks_bs),
                ("u32", ks_hs),
                ("u32", vs_bs),
                ("u32", vs_hs),
            ],
            smem=0,
            stream=eff_stream,
        )
    return (out_t, lse_t) if return_lse else out_t
