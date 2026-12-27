# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrapper for absorbed paged MLA decode (``sleek.mla``)."""
from __future__ import annotations

import math

from .._common import (
    _allow_meta_device,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    torch,
)
from ._common import _as_torch_tensor, _ensure_primitive_custom_ops

_VALID_MLA_D_LATENT = (128, 256, 512)
_VALID_MLA_D_ROPE = (32, 64)
_VALID_MLA_BLOCK_SIZES = (16, 32, 64)


def _validate_mla_paged_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent_cache: torch.Tensor,
    k_pe_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    softcap: float,
    *,
    allow_meta: bool,
) -> float:
    fn = "sleek.torch.mla_paged_decode"
    _check_cuda_same_device(
        (
            ("q_nope", q_nope),
            ("q_pe", q_pe),
            ("kv_latent_cache", kv_latent_cache),
            ("k_pe_cache", k_pe_cache),
            ("page_table", page_table),
            ("kv_lens", kv_lens),
        ),
        fn,
        allow_meta=allow_meta,
    )
    if len(q_nope.shape) != 3 or len(q_pe.shape) != 3:
        raise ValueError(
            f"{fn} expects 3-D q_nope [B, H, D_latent] and q_pe [B, H, D_rope], "
            f"got q_nope={tuple(q_nope.shape)}, q_pe={tuple(q_pe.shape)}"
        )
    if len(kv_latent_cache.shape) != 3 or len(k_pe_cache.shape) != 3:
        raise ValueError(
            f"{fn} expects 3-D kv_latent_cache [num_blocks, block_size, D_latent] and "
            f"k_pe_cache [num_blocks, block_size, D_rope], "
            f"got kv_latent_cache={tuple(kv_latent_cache.shape)}, k_pe_cache={tuple(k_pe_cache.shape)}"
        )
    if q_nope.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: q_nope must have dtype bfloat16, got {q_nope.dtype}")
    if q_pe.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: q_pe must have dtype bfloat16, got {q_pe.dtype}")
    if kv_latent_cache.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: kv_latent_cache must have dtype bfloat16, got {kv_latent_cache.dtype}")
    if k_pe_cache.dtype != torch.bfloat16:
        raise TypeError(f"{fn}: k_pe_cache must have dtype bfloat16, got {k_pe_cache.dtype}")
    if page_table.dtype != torch.int32:
        raise TypeError(f"{fn}: page_table must have dtype int32, got {page_table.dtype}")
    if kv_lens.dtype != torch.int32:
        raise TypeError(f"{fn}: kv_lens must have dtype int32, got {kv_lens.dtype}")

    B, H, d_latent = q_nope.shape
    B_pe, H_pe, d_rope = q_pe.shape
    if B_pe != B or H_pe != H:
        raise ValueError(f"{fn}: q_pe leading dims {(B_pe, H_pe)} != q_nope {(B, H)}")
    if B < 0 or H <= 0:
        raise ValueError(f"{fn}: B must be >= 0 and H > 0, got B={B}, H={H}")

    num_blocks, block_size, ckv_d = kv_latent_cache.shape
    kpe_nb, kpe_bs, kpe_d = k_pe_cache.shape
    if num_blocks <= 0:
        raise ValueError(f"{fn}: num_blocks must be > 0, got {num_blocks}")
    if kpe_nb != num_blocks or kpe_bs != block_size:
        raise ValueError(
            f"{fn}: kv_latent_cache pool {(num_blocks, block_size)} != k_pe_cache {(kpe_nb, kpe_bs)}"
        )
    if ckv_d != d_latent:
        raise ValueError(f"{fn}: d_latent mismatch q_nope={d_latent} vs kv_latent_cache={ckv_d}")
    if kpe_d != d_rope:
        raise ValueError(f"{fn}: d_rope mismatch q_pe={d_rope} vs k_pe_cache={kpe_d}")
    if d_latent != 128 and d_latent != 256 and d_latent != 512:
        raise ValueError(f"{fn}: d_latent must be in {_VALID_MLA_D_LATENT}, got {d_latent}")
    if d_rope != 32 and d_rope != 64:
        raise ValueError(f"{fn}: d_rope must be in {_VALID_MLA_D_ROPE}, got {d_rope}")
    if block_size != 16 and block_size != 32 and block_size != 64:
        raise ValueError(
            f"{fn}: block_size must be a supported power of 2 in {_VALID_MLA_BLOCK_SIZES}, got {block_size}"
        )

    if len(page_table.shape) != 2 or page_table.shape[0] != B:
        raise ValueError(f"{fn}: page_table must have shape ({B}, max_blocks), got {tuple(page_table.shape)}")
    if len(kv_lens.shape) != 1 or kv_lens.shape[0] != B:
        raise ValueError(f"{fn}: kv_lens must have shape ({B},), got {tuple(kv_lens.shape)}")

    if isinstance(softcap, torch.SymFloat):
        return softcap
    sc = float(softcap)
    if not torch.compiler.is_compiling() and (not math.isfinite(sc) or sc < 0.0):
        raise ValueError(f"{fn}: softcap must be finite and >= 0.0, got {softcap!r}")
    return sc


def _register_mla_ops() -> None:
    from ...mla import mla_paged_decode as _core_mla_paged_decode

    @torch.library.custom_op("sleek::mla_paged_decode", mutates_args=())
    def _mla_paged_decode_op(
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_latent_cache: torch.Tensor,
        k_pe_cache: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        scale: float,
        has_scale: bool,
        softcap: float,
        target: str,
    ) -> torch.Tensor:
        sc = _validate_mla_paged_decode(
            q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=False
        )
        out = torch.empty(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device)
        _core_mla_paged_decode(
            q_nope,
            q_pe,
            kv_latent_cache,
            k_pe_cache,
            page_table=page_table,
            kv_lens=kv_lens,
            scale=(float(scale) if has_scale else None),
            softcap=sc,
            return_lse=False,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(q_nope),
        )
        return out

    @_mla_paged_decode_op.register_fake
    def _mla_paged_decode_fake(
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_latent_cache: torch.Tensor,
        k_pe_cache: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        scale: float,
        has_scale: bool,
        softcap: float,
        target: str,
    ) -> torch.Tensor:
        _validate_mla_paged_decode(
            q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=True
        )
        return q_nope.new_empty(q_nope.shape)

    _register_forward_only_autograd(
        _mla_paged_decode_op,
        "sleek.torch.mla_paged_decode supports forward/inference only and does not support autograd backward",
    )

    @torch.library.custom_op("sleek::mla_paged_decode_lse", mutates_args=())
    def _mla_paged_decode_lse_op(
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_latent_cache: torch.Tensor,
        k_pe_cache: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        scale: float,
        has_scale: bool,
        softcap: float,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sc = _validate_mla_paged_decode(
            q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=False
        )
        out = torch.empty(q_nope.shape, dtype=q_nope.dtype, device=q_nope.device)
        lse = torch.empty((int(q_nope.shape[0]), int(q_nope.shape[1])), dtype=torch.float32, device=q_nope.device)
        _core_mla_paged_decode(
            q_nope,
            q_pe,
            kv_latent_cache,
            k_pe_cache,
            page_table=page_table,
            kv_lens=kv_lens,
            scale=(float(scale) if has_scale else None),
            softcap=sc,
            return_lse=True,
            out=out,
            lse=lse,
            target=target or None,
            stream=_resolve_torch_stream(q_nope),
        )
        return out, lse

    @_mla_paged_decode_lse_op.register_fake
    def _mla_paged_decode_lse_fake(
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        kv_latent_cache: torch.Tensor,
        k_pe_cache: torch.Tensor,
        page_table: torch.Tensor,
        kv_lens: torch.Tensor,
        scale: float,
        has_scale: bool,
        softcap: float,
        target: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_mla_paged_decode(
            q_nope, q_pe, kv_latent_cache, k_pe_cache, page_table, kv_lens, softcap, allow_meta=True
        )
        return (
            q_nope.new_empty(q_nope.shape),
            q_nope.new_empty((q_nope.shape[0], q_nope.shape[1]), dtype=torch.float32),
        )

    _register_forward_only_autograd(
        _mla_paged_decode_lse_op,
        "sleek.torch.mla_paged_decode supports forward/inference only and does not support autograd backward",
    )


def mla_paged_decode(
    q_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_latent_cache: torch.Tensor,
    k_pe_cache: torch.Tensor,
    page_table: torch.Tensor,
    kv_lens: torch.Tensor,
    *,
    scale: float | None = None,
    softcap: float = 0.0,
    return_lse: bool = False,
    target: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Blackwell zero-spill Absorbed Paged MLA Decode (``torch.compile(fullgraph=True)`` & ``CUDAGraph`` safe).

    Arguments:
      - ``q_nope``: ``[B, H, D_latent]`` (BF16) absorbed latent query.
      - ``q_pe``: ``[B, H, D_rope]`` (BF16) decoupled RoPE query.
      - ``kv_latent_cache``: ``[num_blocks, block_size, D_latent]`` (BF16) shared compressed KV pool.
      - ``k_pe_cache``: ``[num_blocks, block_size, D_rope]`` (BF16) shared RoPE key pool.
      - ``page_table``: ``[B, max_blocks]`` (int32) logical-to-physical block map.
      - ``kv_lens``: ``[B]`` (int32) per-sequence KV lengths.
    """
    if not torch.compiler.is_compiling():
        kv_latent_cache = _as_torch_tensor(kv_latent_cache)
        k_pe_cache = _as_torch_tensor(k_pe_cache)
    sc = _validate_mla_paged_decode(
        q_nope,
        q_pe,
        kv_latent_cache,
        k_pe_cache,
        page_table,
        kv_lens,
        softcap,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    has_scale = scale is not None
    scale_val = float(scale) if has_scale else 0.0
    args = (
        q_nope.contiguous(),
        q_pe.contiguous(),
        kv_latent_cache.contiguous(),
        k_pe_cache.contiguous(),
        page_table.contiguous(),
        kv_lens.contiguous(),
        scale_val,
        has_scale,
        sc,
        str(target or ""),
    )
    if return_lse:
        return torch.ops.sleek.mla_paged_decode_lse(*args)
    return torch.ops.sleek.mla_paged_decode(*args)
