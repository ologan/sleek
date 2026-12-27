# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrappers for W4A16 (NF4 / NVFP4) groupwise weight packing and decode linear."""
from __future__ import annotations

import numpy as np

from ...quant import _normalize_w4_fmt
from .._common import (
    _allow_meta_device,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    torch,
)
from ._common import _ensure_primitive_custom_ops

_VALID_W4_GROUP_SIZES = (32, 64, 128)


def _normalize_w4_scale_dtype(scale_dtype: torch.dtype | str | None, weight_dtype: torch.dtype) -> str:
    if scale_dtype is None:
        return "bfloat16" if weight_dtype == torch.bfloat16 else "float32"
    if scale_dtype == torch.bfloat16 or scale_dtype in ("bfloat16", "bf16"):
        return "bfloat16"
    if scale_dtype == torch.float32 or scale_dtype in ("float32", "fp32", "f32"):
        return "float32"
    raise ValueError(
        f"sleek.torch.pack_w4_groupwise: scale_dtype must be torch.bfloat16, torch.float32, 'bfloat16', or 'float32', "
        f"got {scale_dtype!r}"
    )


def _validate_group_size(group_size: int, fn_name: str) -> int:
    if (
        isinstance(group_size, bool)
        or not isinstance(group_size, (int, torch.SymInt))
        or (group_size != 32 and group_size != 64 and group_size != 128)
    ):
        raise ValueError(f"{fn_name}: group_size must be in {_VALID_W4_GROUP_SIZES}, got {group_size!r}")
    return group_size


def _validate_pack_w4_groupwise(
    w: torch.Tensor,
    fmt: str,
    group_size: int,
    scale_dtype: str,
    *,
    allow_meta: bool,
) -> tuple[str, int]:
    fn = "sleek.torch.pack_w4_groupwise"
    _check_cuda_same_device((("w", w),), fn, allow_meta=allow_meta)
    gs = _validate_group_size(group_size, fn)
    eff_fmt = _normalize_w4_fmt(fmt)
    if len(w.shape) != 2:
        raise ValueError(f"{fn} expects 2-D weight [N, K], got {tuple(w.shape)}")
    if w.shape[0] <= 0 or w.shape[1] <= 0 or (w.shape[1] % gs) != 0:
        raise ValueError(f"{fn}: N={w.shape[0]} and K={w.shape[1]} must be positive with K divisible by group_size={gs}")
    if w.dtype not in (torch.bfloat16, torch.float32, torch.float16, torch.float64):
        raise TypeError(f"{fn}: unsupported weight dtype {w.dtype}")
    if scale_dtype not in ("bfloat16", "float32"):
        raise ValueError(f"{fn}: scale_dtype must be 'bfloat16' or 'float32', got {scale_dtype!r}")
    return eff_fmt, gs


def _validate_w4a16_linear(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    fmt: str,
    group_size: int,
    *,
    allow_meta: bool,
    allow_nd: bool,
) -> tuple[str, int]:
    fn = "sleek.torch.w4a16_linear"
    _check_cuda_same_device((("x", x), ("q_packed", q_packed), ("scales", scales)), fn, allow_meta=allow_meta)
    gs = _validate_group_size(group_size, fn)
    eff_fmt = _normalize_w4_fmt(fmt)
    if allow_nd:
        if len(x.shape) < 2:
            raise ValueError(f"{fn} expects x of rank >= 2 [..., K], got {tuple(x.shape)}")
    elif len(x.shape) not in (2, 3):
        raise ValueError(f"{fn} expects 2-D or 3-D x, got {tuple(x.shape)}")
    if len(q_packed.shape) != 2:
        raise ValueError(f"{fn} expects 2-D q_packed [N, K//2], got {tuple(q_packed.shape)}")
    if x.dtype != torch.bfloat16:
        raise TypeError(f"{fn} expects bfloat16 x, got {x.dtype}")
    if q_packed.dtype != torch.uint8:
        raise TypeError(f"{fn} expects uint8 q_packed, got {q_packed.dtype}")
    if scales.dtype not in (torch.bfloat16, torch.float32):
        raise TypeError(f"{fn} expects bfloat16 or float32 scales, got {scales.dtype}")
    k_dim = x.shape[-1]
    n_dim = q_packed.shape[0]
    if any(d <= 0 for d in x.shape) or n_dim <= 0 or k_dim <= 0 or (k_dim % gs) != 0 or q_packed.shape[1] * 2 != k_dim:
        raise ValueError(
            f"{fn}: positive dims required with K={k_dim} divisible by group_size={gs} "
            f"matching q_packed={tuple(q_packed.shape)}"
        )
    if len(scales.shape) != 2 or scales.shape[0] != n_dim or scales.shape[1] != k_dim // gs:
        raise ValueError(f"{fn}: scales shape {tuple(scales.shape)} != expected {(n_dim, k_dim // gs)}")
    return eff_fmt, gs


def _register_w4a16_ops() -> None:
    from ...quant import (
        pack_w4_groupwise as _core_pack_w4_groupwise,
        w4a16_linear as _core_w4a16_linear,
    )

    @torch.library.custom_op("sleek::pack_w4_groupwise", mutates_args=())
    def _pack_w4_groupwise_op(
        w: torch.Tensor,
        fmt: str,
        group_size: int,
        scale_dtype: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        eff_fmt, gs = _validate_pack_w4_groupwise(w, fmt, group_size, scale_dtype, allow_meta=False)
        w_np = w.detach().to(dtype=torch.float32, device="cpu").contiguous().numpy()
        packed_u8, scales_arr = _core_pack_w4_groupwise(
            w_np,
            group_size=gs,
            fmt=eff_fmt,
            scale_dtype=scale_dtype,
        )
        q_packed = torch.from_numpy(np.ascontiguousarray(packed_u8)).to(device=w.device)
        if scale_dtype == "bfloat16":
            scales = (
                torch.from_numpy(np.ascontiguousarray(scales_arr).view(np.int16))
                .view(torch.bfloat16)
                .to(device=w.device)
            )
        else:
            scales = torch.from_numpy(np.ascontiguousarray(scales_arr, dtype=np.float32)).to(device=w.device)
        return q_packed, scales

    @_pack_w4_groupwise_op.register_fake
    def _pack_w4_groupwise_fake(
        w: torch.Tensor,
        fmt: str,
        group_size: int,
        scale_dtype: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_pack_w4_groupwise(w, fmt, group_size, scale_dtype, allow_meta=True)
        sd = torch.bfloat16 if scale_dtype == "bfloat16" else torch.float32
        return (
            w.new_empty((w.shape[0], w.shape[1] // 2), dtype=torch.uint8),
            w.new_empty((w.shape[0], w.shape[1] // group_size), dtype=sd),
        )

    _register_forward_only_autograd(
        _pack_w4_groupwise_op,
        "sleek.torch.pack_w4_groupwise supports forward/inference only and does not support autograd backward",
    )

    @torch.library.custom_op("sleek::w4a16_linear", mutates_args=())
    def _w4a16_linear_op(
        x: torch.Tensor,
        q_packed: torch.Tensor,
        scales: torch.Tensor,
        fmt: str,
        group_size: int,
        target: str,
    ) -> torch.Tensor:
        eff_fmt, gs = _validate_w4a16_linear(
            x, q_packed, scales, fmt, group_size, allow_meta=False, allow_nd=False
        )
        out_shape = (*x.shape[:-1], int(q_packed.shape[0]))
        out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        _core_w4a16_linear(
            x,
            q_packed,
            scales,
            group_size=gs,
            fmt=eff_fmt,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(x),
        )
        return out

    @_w4a16_linear_op.register_fake
    def _w4a16_linear_fake(
        x: torch.Tensor,
        q_packed: torch.Tensor,
        scales: torch.Tensor,
        fmt: str,
        group_size: int,
        target: str,
    ) -> torch.Tensor:
        _validate_w4a16_linear(x, q_packed, scales, fmt, group_size, allow_meta=True, allow_nd=False)
        return x.new_empty((*x.shape[:-1], q_packed.shape[0]))

    _register_forward_only_autograd(
        _w4a16_linear_op,
        "sleek.torch.w4a16_linear supports forward/inference only and does not support autograd backward",
    )


def pack_w4_groupwise(
    w: torch.Tensor,
    *,
    fmt: str = "nvfp4",
    group_size: int = 64,
    scale_dtype: torch.dtype | str | None = None,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Offline groupwise 4-bit weight quantization helper (``nvfp4``/E2M1 or ``nf4``).

    Returns ``(q_packed[N, K//2], scales[N, K//gs])``. Safe for ``torch.compile(fullgraph=True)``,
    but NOT ``CUDAGraph``-capturable because packing uses host staging.
    """
    del target
    eff_sd = _normalize_w4_scale_dtype(scale_dtype, w.dtype)
    eff_fmt, gs = _validate_pack_w4_groupwise(
        w, fmt, group_size, eff_sd, allow_meta=_allow_meta_device()
    )
    _ensure_primitive_custom_ops()
    return torch.ops.sleek.pack_w4_groupwise(w.contiguous(), eff_fmt, gs, eff_sd)


def w4a16_linear(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    scales: torch.Tensor,
    *,
    fmt: str = "nvfp4",
    group_size: int = 64,
    target: str | None = None,
) -> torch.Tensor:
    """Blackwell W4A16 weight-only decode linear ``x @ dequant(q_packed, scales).T`` on 2-D / 3-D+ BF16 inputs."""
    eff_fmt, gs = _validate_w4a16_linear(
        x, q_packed, scales, fmt, group_size, allow_meta=_allow_meta_device(), allow_nd=True
    )
    _ensure_primitive_custom_ops()
    xc = x.contiguous()
    qp_c = q_packed.contiguous()
    sc_c = scales.contiguous()
    tgt = str(target or "")
    if len(xc.shape) in (2, 3):
        return torch.ops.sleek.w4a16_linear(xc, qp_c, sc_c, eff_fmt, gs, tgt)
    orig_prefix = xc.shape[:-1]
    k_dim = xc.shape[-1]
    n_dim = qp_c.shape[0]
    out2 = torch.ops.sleek.w4a16_linear(xc.reshape((-1, k_dim)), qp_c, sc_c, eff_fmt, gs, tgt)
    return out2.reshape((*orig_prefix, n_dim))
