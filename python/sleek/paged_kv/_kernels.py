# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-PTX paged-KV kernel compilation caches and runtime launchers."""
from __future__ import annotations

import math
from typing import Any

from ..ptx import (
    NativeKernel,
    alloc_like,
    compile_ptx_to_cubin,
    dtype_name,
    get_native_kernel,
    resolve_stream,
    resolve_target,
)
from ._allocator import _BLOCK_SHIFT
from ._ptx_decode import paged_kv_decode_ptx
from ._ptx_prefill import paged_kv_prefill_ptx
from ._ptx_write import paged_kv_write_ptx, rope_and_write_paged_kv_ptx


def _get_decode_kernel(target: str, head_dim: int, block_size: int, has_softcap: bool) -> NativeKernel:
    sc_tag = "_sc" if has_softcap else ""
    kname = f"sleek_paged_kv_decode_bf16_d{head_dim}_bs{block_size}{sc_tag}"

    def _compile() -> bytes:
        ptx = paged_kv_decode_ptx(target, head_dim=head_dim, block_size=block_size, has_softcap=has_softcap)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("paged_kv", ("decode", target, head_dim, block_size, has_softcap), kname, _compile)


def _get_write_kernel(target: str, head_dim: int, block_size: int) -> NativeKernel:
    kname = f"sleek_paged_kv_write_bf16_d{head_dim}_bs{block_size}"

    def _compile() -> bytes:
        ptx = paged_kv_write_ptx(target, head_dim=head_dim, block_size=block_size)
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel("paged_kv", ("write", target, head_dim, block_size), kname, _compile)


def _get_rope_write_kernel(target: str, head_dim: int, block_size: int, interleaved: bool) -> NativeKernel:
    mode_tag = "il" if interleaved else "ni"
    kname = f"sleek_rope_write_paged_kv_bf16_d{head_dim}_bs{block_size}_{mode_tag}"

    def _compile() -> bytes:
        ptx = rope_and_write_paged_kv_ptx(
            target, head_dim=head_dim, block_size=block_size, interleaved=interleaved
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel(
        "paged_kv", ("rope_write", target, head_dim, block_size, bool(interleaved)), kname, _compile
    )


def _get_prefill_kernel(
    target: str, head_dim: int, block_size: int, has_softcap: bool, packed: bool
) -> NativeKernel:
    sc_tag = "_sc" if has_softcap else ""
    lay_tag = "pk" if packed else "pd"
    kname = f"sleek_paged_kv_prefill_{lay_tag}_bf16_d{head_dim}_bs{block_size}{sc_tag}"

    def _compile() -> bytes:
        ptx = paged_kv_prefill_ptx(
            target, head_dim=head_dim, block_size=block_size, has_softcap=has_softcap, packed=packed
        )
        cubin, _stats = compile_ptx_to_cubin(ptx, target=target, allow_spill=False)
        return cubin

    return get_native_kernel(
        "paged_kv", ("prefill", target, head_dim, block_size, bool(has_softcap), bool(packed)), kname, _compile
    )


def _dtype_str(t: Any) -> str:
    return dtype_name(t)


def _alloc_like(q: Any, shape: tuple[int, ...], *, fp32: bool = False):
    return alloc_like(q, shape, dtype=("float32" if fp32 else None))


def _check_cuda_tensor(name: str, t: Any, want_dt: str, fn_name: str) -> None:
    if not getattr(t, "is_cuda", False):
        raise TypeError(f"{fn_name}: {name} must live on CUDA")
    got_dt = _dtype_str(t)
    if got_dt != want_dt:
        raise TypeError(f"{fn_name}: {name} must be {want_dt}, got {got_dt}")
    if hasattr(t, "is_contiguous") and not t.is_contiguous():
        raise ValueError(f"{fn_name}: {name} must be contiguous")


def rope_and_write_paged_kv(
    q: Any,
    k: Any,
    v: Any,
    cos_sin: Any,
    positions: Any,
    k_cache: Any,
    v_cache: Any,
    slot_mapping: Any,
    *,
    interleaved: bool = False,
    q_out: Any = None,
    target: str | None = None,
    stream: int | None = None,
):
    """Fused pure-PTX zero-spill RoPE(Q, K) + Paged-KV cache scatter in a single kernel launch.

    Rotates ``q`` (in-place when ``q_out is None``, or into ``q_out``) and ``k`` using ``cos_sin[positions]``
    and writes rotated ``k`` and raw ``v`` directly into ``k_cache``/``v_cache`` at ``slot_mapping``.
    Accepts 3-D ``(N, Hq, D)`` / ``(N, Hkv, D)`` or 2-D ``(N, Hq*D)`` / ``(N, Hkv*D)`` tensors.
    Negative or out-of-range ``slot_mapping[i]`` skips KV writes safely; negative or out-of-range
    ``positions[i]`` skips token ``i``. Zero allocations — 100% ``CUDAGraph``-safe.
    """
    if len(k_cache.shape) != 4 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"rope_and_write_paged_kv expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    num_blocks, block_size, Hkv, D = (int(x) for x in k_cache.shape)
    if D not in (64, 128):
        raise ValueError(f"rope_and_write_paged_kv: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"rope_and_write_paged_kv: block_size={block_size} not supported (expected 16, 32, or 64)")

    if len(q.shape) == 3:
        N, Hq, Dq = (int(x) for x in q.shape)
        if Dq != D:
            raise ValueError(f"rope_and_write_paged_kv: q head_dim {Dq} != cache head_dim {D}")
    elif len(q.shape) == 2:
        N, q_dim = (int(x) for x in q.shape)
        if q_dim % D != 0:
            raise ValueError(f"rope_and_write_paged_kv: q width {q_dim} not divisible by head_dim {D}")
        Hq = q_dim // D
    else:
        raise ValueError(f"rope_and_write_paged_kv: q must be 2-D or 3-D, got {tuple(q.shape)}")

    for nm, t in (("k", k), ("v", v)):
        if len(t.shape) == 3:
            if tuple(int(x) for x in t.shape) != (N, Hkv, D):
                raise ValueError(f"rope_and_write_paged_kv: {nm} shape {tuple(t.shape)} != ({N}, {Hkv}, {D})")
        elif len(t.shape) == 2:
            if tuple(int(x) for x in t.shape) != (N, Hkv * D):
                raise ValueError(f"rope_and_write_paged_kv: {nm} shape {tuple(t.shape)} != ({N}, {Hkv * D})")
        else:
            raise ValueError(f"rope_and_write_paged_kv: {nm} must be 2-D or 3-D, got {tuple(t.shape)}")

    if len(cos_sin.shape) != 2 or int(cos_sin.shape[1]) != D:
        raise ValueError(f"rope_and_write_paged_kv: cos_sin must have shape (max_seq, {D}), got {tuple(cos_sin.shape)}")
    max_pos = int(cos_sin.shape[0])
    if len(positions.shape) != 1 or int(positions.shape[0]) != N:
        raise ValueError(f"rope_and_write_paged_kv: positions must have shape ({N},), got {tuple(positions.shape)}")
    if len(slot_mapping.shape) != 1 or int(slot_mapping.shape[0]) != N:
        raise ValueError(f"rope_and_write_paged_kv: slot_mapping must have shape ({N},), got {tuple(slot_mapping.shape)}")

    dst_q = q if q_out is None else q_out
    if tuple(dst_q.shape) != tuple(q.shape):
        raise ValueError(f"rope_and_write_paged_kv: q_out shape {tuple(dst_q.shape)} != q shape {tuple(q.shape)}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("q_out", dst_q, "bfloat16"),
        ("k", k, "bfloat16"),
        ("v", v, "bfloat16"),
        ("cos_sin", cos_sin, "float32"),
        ("positions", positions, "int32"),
        ("k_cache", k_cache, "bfloat16"),
        ("v_cache", v_cache, "bfloat16"),
        ("slot_mapping", slot_mapping, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "rope_and_write_paged_kv")

    if N == 0:
        return dst_q

    eff_target = str(resolve_target(target))
    eff_stream = resolve_stream(ref=q, stream=stream)
    nk = _get_rope_write_kernel(eff_target, D, block_size, bool(interleaved))
    nk.launch(
        grid=(N, Hq + Hkv, 1),
        block=(32, 1, 1),
        args=[
            q,
            k,
            v,
            cos_sin,
            positions,
            dst_q,
            k_cache,
            v_cache,
            slot_mapping,
            int(Hq),
            int(Hkv),
            int(max_pos),
            int(num_blocks * block_size),
        ],
        stream=eff_stream,
    )
    return dst_q


def paged_kv_prefill(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    page_table: Any,
    q_lens: Any,
    kv_lens: Any,
    *,
    scale: float | None = None,
    softcap: float = 0.0,
    causal: bool = True,
    out: Any = None,
    return_lse: bool = False,
    lse: Any = None,
    target: str | None = None,
    stream: int | None = None,
):
    """Pure-PTX zero-spill chunked causal Paged-KV prefill attention (supports prefix hits ``kv_len > q_len``).

    Accepts:
      - Packed varlen 3-D ``q: (total_q, Hq, D)`` with ``sum(q_lens) <= total_q`` (trailing rows zeroed), OR
      - Padded 4-D ``q: (B, Hq, Tq_max, D)`` with per-sequence ``q_lens[b] <= Tq_max``.
    Each sequence ``b`` has ``kv_lens[b]`` tokens stored in ``k_cache``/``v_cache`` via ``page_table[b, :]``;
    its current query chunk occupies positions ``kv_lens[b] - q_lens[b] .. kv_lens[b] - 1``.
    Zero allocations when ``out`` (and ``lse`` if ``return_lse=True``) are pre-allocated — CUDAGraph-safe.
    """
    if len(k_cache.shape) != 4 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"paged_kv_prefill expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    num_blocks, block_size, Hkv, Dk = (int(x) for x in k_cache.shape)
    if len(page_table.shape) != 2:
        raise ValueError(f"paged_kv_prefill: page_table must be 2-D (B, max_blocks), got {tuple(page_table.shape)}")
    B, max_blocks = (int(x) for x in page_table.shape)
    if len(q_lens.shape) != 1 or int(q_lens.shape[0]) != B:
        raise ValueError(f"paged_kv_prefill: q_lens must have shape (B={B},), got {tuple(q_lens.shape)}")
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"paged_kv_prefill: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    q_ndim = len(q.shape)
    if q_ndim == 3:
        packed = True
        total_q, Hq, D = (int(x) for x in q.shape)
        Tq = 1
        out_shape = (total_q, Hq, D)
        lse_shape = (total_q, Hq)
        grid = (total_q, Hq, 1)
    elif q_ndim == 4:
        packed = False
        Bq, Hq, Tq, D = (int(x) for x in q.shape)
        if Bq != B:
            raise ValueError(f"paged_kv_prefill: q batch {Bq} != page_table batch {B}")
        out_shape = (B, Hq, Tq, D)
        lse_shape = (B, Hq, Tq)
        grid = (B, Hq, Tq)
    else:
        raise ValueError(
            f"paged_kv_prefill expects 3-D (total_q, Hq, D) or 4-D (B, Hq, Tq_max, D) q, got {tuple(q.shape)}"
        )

    if D != Dk:
        raise ValueError(f"paged_kv_prefill: head_dim mismatch q={D} vs k_cache={Dk}")
    if D not in (64, 128):
        raise ValueError(f"paged_kv_prefill: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_prefill: block_size={block_size} not supported (expected 16, 32, or 64)")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"paged_kv_prefill: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0:
        raise ValueError(f"paged_kv_prefill: softcap must be finite and >= 0.0, got {softcap!r}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("k_cache", k_cache, "bfloat16"),
        ("v_cache", v_cache, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("q_lens", q_lens, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "paged_kv_prefill")

    if out is None:
        out = _alloc_like(q, out_shape, fp32=False)
    else:
        if tuple(int(x) for x in out.shape) != out_shape:
            raise ValueError(f"paged_kv_prefill: out shape {tuple(out.shape)} != expected {out_shape}")
        _check_cuda_tensor("out", out, "bfloat16", "paged_kv_prefill")

    if return_lse:
        if lse is None:
            lse = _alloc_like(q, lse_shape, fp32=True)
        else:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"paged_kv_prefill: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", "paged_kv_prefill")
        lse_arg: Any = lse
    elif lse is not None:
        if tuple(int(x) for x in lse.shape) != lse_shape:
            raise ValueError(f"paged_kv_prefill: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        _check_cuda_tensor("lse", lse, "float32", "paged_kv_prefill")
        lse_arg = lse
    else:
        lse_arg = ("u64", 0)

    if grid[0] == 0 or grid[2] == 0:
        return (out, lse) if return_lse else out

    eff_target = str(resolve_target(target))
    has_sc = sc > 0.0
    inv_sc = (1.0 / sc) if has_sc else 0.0
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    eff_stream = resolve_stream(ref=q, stream=stream)

    nk = _get_prefill_kernel(eff_target, D, block_size, has_sc, packed)
    nk.launch(
        grid=grid,
        block=(128, 1, 1),
        args=[
            q,
            k_cache,
            v_cache,
            page_table,
            q_lens,
            kv_lens,
            out,
            lse_arg,
            int(B),
            int(Hq),
            int(Hkv),
            int(Tq),
            int(max_blocks),
            1 if causal else 0,
            float(eff_scale),
            float(sc),
            float(inv_sc),
            int(num_blocks),
        ],
        stream=eff_stream,
    )
    return (out, lse) if return_lse else out


def paged_kv_decode(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    *,
    page_table: Any,
    kv_lens: Any,
    causal: bool = True,
    softcap: float = 0.0,
    scale: float | None = None,
    return_lse: bool = False,
    out: Any = None,
    lse: Any = None,
    target: str | None = None,
    stream: int | None = None,
):
    """Run Blackwell zero-spill Paged-KV GQA Decode on 4-D ``(B, Hq, Tq, D)`` or 3-D ``(B, Hq, D)`` queries.

    ``k_cache`` and ``v_cache`` have paged shape ``(num_blocks, block_size, Hkv, D)`` (BF16).
    ``page_table`` has shape ``(B, max_blocks)`` (int32) and ``kv_lens`` has shape ``(B,)`` (int32).
    Zero allocations when ``out`` (and ``lse`` if ``return_lse=True``) are pre-allocated — safe inside
    ``CUDAGraph`` even as ``kv_lens`` and ``page_table`` mutate in-place on GPU across decode steps.
    """
    q_ndim = len(q.shape)
    if q_ndim == 4:
        B, Hq, Tq, D = (int(x) for x in q.shape)
        out_shape = (B, Hq, Tq, D)
        lse_shape = (B, Hq, Tq)
    elif q_ndim == 3:
        B, Hq, D = (int(x) for x in q.shape)
        Tq = 1
        out_shape = (B, Hq, D)
        lse_shape = (B, Hq)
    else:
        raise ValueError(
            f"paged_kv_decode expects q with shape (B, Hq, Tq, D) or (B, Hq, D), got {tuple(q.shape)}"
        )

    if len(k_cache.shape) != 4 or tuple(k_cache.shape) != tuple(v_cache.shape):
        raise ValueError(
            f"paged_kv_decode expects matching 4-D k_cache/v_cache (num_blocks, block_size, Hkv, D), "
            f"got k_cache={tuple(k_cache.shape)}, v_cache={tuple(v_cache.shape)}"
        )
    num_blocks, block_size, Hkv, Dk = (int(x) for x in k_cache.shape)
    if D != Dk:
        raise ValueError(f"paged_kv_decode: head_dim mismatch q={D} vs k_cache={Dk}")
    if D not in (64, 128):
        raise ValueError(f"paged_kv_decode: head_dim={D} not supported (expected 64 or 128)")
    if block_size not in _BLOCK_SHIFT:
        raise ValueError(f"paged_kv_decode: block_size={block_size} not supported (expected 16, 32, or 64)")
    if Hkv <= 0 or Hq <= 0 or (Hq % Hkv) != 0:
        raise ValueError(f"paged_kv_decode: Hq={Hq} must be a positive multiple of Hkv={Hkv}")

    sc = float(softcap)
    if not math.isfinite(sc) or sc < 0.0:
        raise ValueError(f"paged_kv_decode: softcap must be finite and >= 0.0, got {softcap!r}")

    if len(page_table.shape) != 2 or int(page_table.shape[0]) != B:
        raise ValueError(
            f"paged_kv_decode: page_table must have shape (B={B}, max_blocks), got {tuple(page_table.shape)}"
        )
    max_blocks = int(page_table.shape[1])
    if len(kv_lens.shape) != 1 or int(kv_lens.shape[0]) != B:
        raise ValueError(f"paged_kv_decode: kv_lens must have shape (B={B},), got {tuple(kv_lens.shape)}")

    for name, t, want_dt in (
        ("q", q, "bfloat16"),
        ("k_cache", k_cache, "bfloat16"),
        ("v_cache", v_cache, "bfloat16"),
        ("page_table", page_table, "int32"),
        ("kv_lens", kv_lens, "int32"),
    ):
        _check_cuda_tensor(name, t, want_dt, "paged_kv_decode")

    if out is None:
        out = _alloc_like(q, out_shape, fp32=False)
    else:
        if tuple(int(x) for x in out.shape) != out_shape:
            raise ValueError(f"paged_kv_decode: out shape {tuple(out.shape)} != expected {out_shape}")
        _check_cuda_tensor("out", out, "bfloat16", "paged_kv_decode")

    if return_lse:
        if lse is None:
            lse = _alloc_like(q, lse_shape, fp32=True)
        else:
            if tuple(int(x) for x in lse.shape) != lse_shape:
                raise ValueError(f"paged_kv_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
            _check_cuda_tensor("lse", lse, "float32", "paged_kv_decode")
        lse_arg: Any = lse
    elif lse is not None:
        if tuple(int(x) for x in lse.shape) != lse_shape:
            raise ValueError(f"paged_kv_decode: lse shape {tuple(lse.shape)} != expected {lse_shape}")
        _check_cuda_tensor("lse", lse, "float32", "paged_kv_decode")
        lse_arg = lse
    else:
        lse_arg = ("u64", 0)

    if B == 0 or Tq == 0:
        return (out, lse) if return_lse else out

    eff_target = str(resolve_target(target))
    has_sc = sc > 0.0
    inv_sc = (1.0 / sc) if has_sc else 0.0
    eff_scale = float(scale) if scale is not None else (1.0 / math.sqrt(float(D)))
    eff_stream = resolve_stream(ref=q, stream=stream)

    nk = _get_decode_kernel(eff_target, D, block_size, has_sc)
    nk.launch(
        grid=(B, Hq, Tq),
        block=(256, 1, 1),
        args=[
            q,
            k_cache,
            v_cache,
            page_table,
            kv_lens,
            out,
            lse_arg,
            int(Hq),
            int(Hkv),
            int(Tq),
            int(max_blocks),
            1 if causal else 0,
            float(eff_scale),
            float(sc),
            float(inv_sc),
            int(num_blocks),
        ],
        stream=eff_stream,
    )
    return (out, lse) if return_lse else out
