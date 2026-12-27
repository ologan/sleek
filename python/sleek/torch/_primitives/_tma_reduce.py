# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrapper for hardware TMA bulk-atomic FP32 row reduction."""
from __future__ import annotations

from .._common import (
    _allow_meta_device,
    _check_cuda_same_device,
    _resolve_torch_stream,
    torch,
)
from ._common import (
    _ensure_primitive_custom_ops,
    _validate_encoded_pos_int,
    _validate_opt_pos_int,
)

_TMA_REDUCE_AUTOGRAD_ERR = (
    "sleek.torch.tma_reduce_add_rows is an in-place forward/epilogue primitive and does not "
    "support autograd; wrap in torch.no_grad() or a custom autograd.Function"
)


def _validate_tma_reduce_add_rows(
    src_tiles: torch.Tensor,
    dst: torch.Tensor,
    tile_indices: torch.Tensor | None,
    use_2d_tmap: bool,
    g_chunk: int,
    *,
    allow_meta: bool,
) -> int | None:
    fn = "sleek.torch.tma_reduce_add_rows"
    if torch.is_grad_enabled() and (src_tiles.requires_grad or dst.requires_grad):
        raise RuntimeError(_TMA_REDUCE_AUTOGRAD_ERR)
    _check_cuda_same_device(
        (("src_tiles", src_tiles), ("dst", dst), ("tile_indices", tile_indices)),
        fn,
        allow_meta=allow_meta,
    )
    if src_tiles.dtype != torch.float32 or dst.dtype != torch.float32:
        raise TypeError(
            f"{fn} requires float32 src_tiles and dst, got {src_tiles.dtype} and {dst.dtype}"
        )
    if tile_indices is not None and tile_indices.dtype != torch.int32:
        raise TypeError(f"{fn} requires int32 tile_indices, got {tile_indices.dtype}")
    if not dst.is_contiguous():
        raise ValueError(f"{fn}: dst must be contiguous (mutated in-place)")
    if len(src_tiles.shape) == 3:
        G, M, N = src_tiles.shape
    elif len(src_tiles.shape) == 2:
        G, N = src_tiles.shape
        M = 1
    else:
        raise ValueError(f"{fn} expects 2-D [G, N] or 3-D [G, M, N] src_tiles, got {tuple(src_tiles.shape)}")
    if len(dst.shape) == 2:
        M_dst, N_dst = dst.shape
    elif len(dst.shape) == 1:
        M_dst, N_dst = 1, dst.shape[0]
    else:
        raise ValueError(f"{fn} expects 1-D [N] or 2-D [M_dst, N] dst, got {tuple(dst.shape)}")
    if G <= 0 or M <= 0 or N <= 0 or M_dst <= 0 or N_dst <= 0:
        raise ValueError(
            f"{fn} requires positive dims, got src_tiles={tuple(src_tiles.shape)}, dst={tuple(dst.shape)}"
        )
    if N != N_dst:
        raise ValueError(f"{fn}: feature dim mismatch src_tiles.shape[-1]={N} vs dst.shape[-1]={N_dst}")
    if (N % 4) != 0:
        raise ValueError(f"{fn} requires N divisible by 4 (16-byte TMA alignment), got N={N}")
    if tile_indices is None:
        if M != M_dst:
            raise ValueError(f"{fn}: dst rows M_dst={M_dst} != src rows M={M} when tile_indices is None")
    else:
        if use_2d_tmap:
            raise ValueError(f"{fn}: use_2d_tmap=True does not support tile_indices")
        idx_shape = tuple(tile_indices.shape)
        if len(src_tiles.shape) == 2:
            valid_idx = len(idx_shape) == 1 and idx_shape[0] == G
        else:
            valid_idx = (len(idx_shape) == 2 and idx_shape[0] == G and idx_shape[1] == M) or (
                len(idx_shape) == 1 and idx_shape[0] == M
            )
        if not valid_idx:
            raise ValueError(
                f"{fn}: incompatible tile_indices shape {idx_shape} for src_tiles={tuple(src_tiles.shape)}"
            )
    return _validate_encoded_pos_int(g_chunk, "g_chunk", fn)


def _register_tma_reduce_ops() -> None:
    from ...tma_reduce import tma_reduce_add_rows as _core_tma_reduce_add_rows

    @torch.library.custom_op("sleek::tma_reduce_add_rows", mutates_args=("dst",))
    def _tma_reduce_add_rows_op(
        src_tiles: torch.Tensor,
        dst: torch.Tensor,
        tile_indices: torch.Tensor | None,
        use_2d_tmap: bool,
        g_chunk: int,
        noftz: bool,
        target: str,
    ) -> None:
        eff_chunk = _validate_tma_reduce_add_rows(
            src_tiles, dst, tile_indices, use_2d_tmap, g_chunk, allow_meta=False
        )
        _core_tma_reduce_add_rows(
            src_tiles,
            dst,
            tile_indices=tile_indices,
            use_2d_tmap=bool(use_2d_tmap),
            g_chunk=eff_chunk,
            noftz=bool(noftz),
            target=target or None,
            stream=_resolve_torch_stream(dst),
        )

    @_tma_reduce_add_rows_op.register_fake
    def _tma_reduce_add_rows_fake(
        src_tiles: torch.Tensor,
        dst: torch.Tensor,
        tile_indices: torch.Tensor | None,
        use_2d_tmap: bool,
        g_chunk: int,
        noftz: bool,
        target: str,
    ) -> None:
        _validate_tma_reduce_add_rows(
            src_tiles, dst, tile_indices, use_2d_tmap, g_chunk, allow_meta=True
        )
        return None

    # Non-functional (mutates_args) custom_ops cannot use register_autograd in PyTorch;
    # register an explicit Autograd dispatch kernel that fails loudly before any mutation.
    @torch.library.impl("sleek::tma_reduce_add_rows", "Autograd")
    def _tma_reduce_add_rows_autograd(
        src_tiles: torch.Tensor,
        dst: torch.Tensor,
        tile_indices: torch.Tensor | None,
        use_2d_tmap: bool,
        g_chunk: int,
        noftz: bool,
        target: str,
    ) -> None:
        if torch.is_grad_enabled() and (src_tiles.requires_grad or dst.requires_grad):
            raise RuntimeError(_TMA_REDUCE_AUTOGRAD_ERR)
        with torch._C._AutoDispatchBelowAutograd():
            torch.ops.sleek.tma_reduce_add_rows(
                src_tiles,
                dst,
                tile_indices,
                use_2d_tmap,
                g_chunk,
                noftz,
                target,
            )


def tma_reduce_add_rows(
    src_tiles: torch.Tensor,
    dst: torch.Tensor,
    *,
    tile_indices: torch.Tensor | None = None,
    use_2d_tmap: bool = False,
    g_chunk: int | None = None,
    noftz: bool = True,
    target: str | None = None,
) -> torch.Tensor:
    """In-place hardware TMA bulk-atomic FP32 reduce-add from ``src_tiles`` into ``dst`` (returns ``dst``).

    Forward/epilogue-only in-place primitive (does not support autograd; wrap in ``torch.no_grad()`` or
    a custom ``torch.autograd.Function`` when operating on tensors with ``requires_grad=True``).
    """
    fn = "sleek.torch.tma_reduce_add_rows"
    if torch.is_grad_enabled() and (src_tiles.requires_grad or dst.requires_grad):
        raise RuntimeError(_TMA_REDUCE_AUTOGRAD_ERR)
    enc_chunk = _validate_opt_pos_int(g_chunk, "g_chunk", fn)
    _validate_tma_reduce_add_rows(
        src_tiles,
        dst,
        tile_indices,
        bool(use_2d_tmap),
        enc_chunk,
        allow_meta=_allow_meta_device(),
    )
    _ensure_primitive_custom_ops()
    idx_c = tile_indices.contiguous() if tile_indices is not None else None
    torch.ops.sleek.tma_reduce_add_rows(
        src_tiles.contiguous(),
        dst,
        idx_c,
        bool(use_2d_tmap),
        enc_chunk,
        bool(noftz),
        str(target or ""),
    )
    return dst
