# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrappers for differentiable channel-last causal depthwise 1-D convolution."""
from __future__ import annotations

from typing import Any

from ...ssm._conv1d import Conv1dBwdWorkspace
from .._common import (
    _allow_meta_device,
    _check_cuda_same_device,
    _register_forward_only_autograd,
    _resolve_torch_stream,
    torch,
)
from ._common import (
    _MAX_CUDA_GRID_X,
    _any_requires_grad,
    _check_no_byte_overlap,
    _ensure_primitive_custom_ops,
    _is_exact_same_torch_buffer,
    _wrap_sleek_or_torch,
    _ws_buf_dtype_name,
)

_VALID_CONV1D_KERNEL_SIZES = (2, 3, 4)
_MAX_CONV1D_CHANNELS = 65535 * 256
_CONV1D_STEP_AUTOGRAD_ERR = (
    "sleek.torch.causal_conv1d_step mutates conv_state in-place and does not support autograd; "
    "wrap in torch.no_grad() or a custom autograd.Function"
)
_CONV1D_BWD_WS_AUTOGRAD_ERR = (
    "sleek.torch.causal_conv1d_bwd: bwd_workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit bwd_workspace"
)
_CONV1D_OUT_AUTOGRAD_ERR = (
    "sleek.torch.causal_conv1d: explicit out buffer cannot be used under autograd; "
    "wrap in torch.no_grad() or omit out"
)


def _validate_causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
    fn_name: str = "sleek.torch.causal_conv1d",
) -> None:
    tensors = (("x", x), ("weight", weight), ("bias", bias), ("doc_id", doc_id))
    _check_cuda_same_device(tensors, fn_name, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")

    if len(x.shape) != 3:
        raise ValueError(f"{fn_name}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn_name}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, T, D = x.shape
    Dw, K = weight.shape
    if B <= 0 or T <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, T, D)):
            raise ValueError(f"{fn_name}: B, T, D must all be >= 1")
        raise ValueError(f"{fn_name}: B, T, D must all be >= 1, got B={B}, T={T}, D={D}")
    if Dw != D:
        raise ValueError(f"{fn_name}: weight channels ({Dw}) must match x channels ({D})")
    if K != 2 and K != 3 and K != 4:
        raise ValueError(
            f"{fn_name}: kernel_size K must be in {_VALID_CONV1D_KERNEL_SIZES}, got {K}"
        )
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, T, D)):
        if int(B) * int(T) > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn_name}: B * T ({int(B) * int(T)}) exceeds CUDA launch limit {_MAX_CUDA_GRID_X}"
            )
        if int(D) > _MAX_CONV1D_CHANNELS:
            raise ValueError(
                f"{fn_name}: channels ({int(D)}) exceeds 2-D grid limit {_MAX_CONV1D_CHANNELS}"
            )

    if x.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: x must have dtype float32 or bfloat16, got {x.dtype}")
    if weight.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: weight must have dtype float32 or bfloat16, got {weight.dtype}")
    if bias is not None:
        if len(bias.shape) != 1 or bias.shape[0] != D:
            raise ValueError(f"{fn_name}: bias must have shape ({D},), got {tuple(bias.shape)}")
        if bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn_name}: bias must have dtype float32 or bfloat16, got {bias.dtype}")
    if doc_id is not None:
        if len(doc_id.shape) != 2 or doc_id.shape[0] != B or doc_id.shape[1] != T:
            raise ValueError(f"{fn_name}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        if doc_id.dtype != torch.int32:
            raise TypeError(f"{fn_name}: doc_id must have dtype int32, got {doc_id.dtype}")


def _validate_causal_conv1d_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.causal_conv1d_bwd"
    _validate_causal_conv1d(
        x,
        weight,
        bias,
        doc_id,
        allow_meta=allow_meta,
        check_contiguous=check_contiguous,
        fn_name=fn,
    )
    _check_cuda_same_device((("x", x), ("dy", dy)), fn, allow_meta=allow_meta)
    if check_contiguous and not dy.is_contiguous():
        raise ValueError(f"{fn}: dy must be contiguous")
    B, T, D = x.shape
    if len(dy.shape) != 3 or dy.shape[0] != B or dy.shape[1] != T or dy.shape[2] != D:
        raise ValueError(f"{fn}: dy must have shape {(B, T, D)}, got {tuple(dy.shape)}")
    if dy.dtype != x.dtype:
        raise TypeError(f"{fn}: dy must have dtype matching x ({x.dtype}), got {dy.dtype}")


def _validate_conv1d_bwd_workspace(
    bwd_workspace: Any,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    has_bias: bool,
    allow_meta: bool,
) -> list[tuple[str, Any]] | None:
    fn = "sleek.torch.causal_conv1d_bwd"
    if not isinstance(bwd_workspace, Conv1dBwdWorkspace):
        raise TypeError(
            f"{fn}: bwd_workspace must be a Conv1dBwdWorkspace, got {type(bwd_workspace).__name__}"
        )

    B, T, D = x.shape
    K = weight.shape[1]
    want_x_dt = "float32" if x.dtype == torch.float32 else "bfloat16"

    named_bufs = bwd_workspace._named_buffers()
    if torch.is_grad_enabled() and any(
        isinstance(buf, torch.Tensor) and buf.requires_grad for _, buf in named_bufs
    ):
        raise RuntimeError(_CONV1D_BWD_WS_AUTOGRAD_ERR)
    if any(getattr(buf, "_ro", False) for _, buf in named_bufs):
        raise RuntimeError(f"{fn}: bwd_workspace contains a read-only buffer and cannot be mutated")

    if torch.compiler.is_compiling() or allow_meta:
        if bwd_workspace.dx is None or bwd_workspace.dw is None:
            raise ValueError(f"{fn}: bwd_workspace.dx and bwd_workspace.dw must be non-None")
        if has_bias and bwd_workspace.dbias is None:
            raise ValueError(f"{fn}: bwd_workspace.dbias is required when bias is provided")
        required: list[tuple[str, Any, tuple[Any, ...], tuple[str, ...]]] = [
            ("bwd_workspace.dx", bwd_workspace.dx, (B, T, D), (want_x_dt,)),
            ("bwd_workspace.dw", bwd_workspace.dw, (D, K), ("float32", "bfloat16")),
        ]
        if has_bias:
            required.append(("bwd_workspace.dbias", bwd_workspace.dbias, (D,), ("float32", "bfloat16")))
        for name, buf, want_shape, want_dts in required:
            if buf is None or not hasattr(buf, "shape"):
                raise ValueError(f"{fn}: {name} must be a valid tensor buffer")
            if getattr(buf, "_ro", False):
                raise RuntimeError(f"{fn}: {name} is read-only and cannot be mutated")
            got_dt = _ws_buf_dtype_name(buf)
            if got_dt not in want_dts:
                raise TypeError(
                    f"{fn}: {name} must have dtype in {want_dts}, got {getattr(buf, 'dtype', got_dt)}"
                )
            got_shape = buf.shape
            if len(got_shape) != len(want_shape) or any(
                g != w for g, w in zip(got_shape, want_shape, strict=True)
            ):
                if torch.compiler.is_compiling():
                    raise ValueError(
                        f"{fn}: bwd_workspace dimensions do not match inputs ({name} shape mismatch)"
                    )
                raise ValueError(
                    f"{fn}: bwd_workspace dimensions do not match inputs: "
                    f"{name} shape {tuple(got_shape)} != expected {tuple(want_shape)}"
                )
        return None

    bwd_workspace.validate(
        int(B),
        int(T),
        int(D),
        int(K),
        x_dtype=want_x_dt,
        has_bias=has_bias,
    )
    active_bufs = bwd_workspace._active_written_buffers(has_bias=has_bias)
    ref_idx = x.device.index if x.device.index is not None else int(torch.cuda.current_device())
    for name, buf in active_bufs:
        if isinstance(buf, torch.Tensor):
            _check_cuda_same_device((("x", x), (name, buf)), fn, allow_meta=False)
        else:
            b_dev = getattr(buf, "device", None)
            b_idx = getattr(b_dev, "index", None)
            if b_idx is None:
                from ... import cuda as _sleek_cuda

                b_idx = int(_sleek_cuda.current_device())
            if int(b_idx) != int(ref_idx):
                raise ValueError(
                    f"{fn}: all tensor arguments must be on the same device, "
                    f"got x.device={x.device!r} vs {name}.device=cuda:{int(b_idx)}"
                )
    return active_bufs


def _validate_causal_conv1d_step(
    x_t: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    bias: torch.Tensor | None,
    reset_flag: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.causal_conv1d_step"
    if torch.is_grad_enabled() and _any_requires_grad(x_t, weight, conv_state, bias, reset_flag):
        raise RuntimeError(_CONV1D_STEP_AUTOGRAD_ERR)
    tensors = (
        ("x_t", x_t),
        ("weight", weight),
        ("conv_state", conv_state),
        ("bias", bias),
        ("reset_flag", reset_flag),
    )
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if getattr(conv_state, "_ro", False):
        raise RuntimeError(f"{fn}: conv_state is read-only and cannot be mutated")
    if not conv_state.is_contiguous():
        raise ValueError(f"{fn}: conv_state must be contiguous (mutated in-place)")
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if len(x_t.shape) != 2:
        raise ValueError(f"{fn}: x_t must be 2-D [B, D], got {tuple(x_t.shape)}")
    if len(weight.shape) != 2:
        raise ValueError(f"{fn}: weight must be 2-D [D, K], got {tuple(weight.shape)}")
    B, D = x_t.shape
    Dw, K = weight.shape
    if B <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, D)):
            raise ValueError(f"{fn}: B and D must be >= 1")
        raise ValueError(f"{fn}: B and D must be >= 1, got B={B}, D={D}")
    if Dw != D:
        raise ValueError(f"{fn}: weight channels ({Dw}) must match x_t channels ({D})")
    if K != 2 and K != 3 and K != 4:
        raise ValueError(
            f"{fn}: kernel_size K must be in {_VALID_CONV1D_KERNEL_SIZES}, got {K}"
        )
    if (
        len(conv_state.shape) != 3
        or conv_state.shape[0] != B
        or conv_state.shape[1] != K - 1
        or conv_state.shape[2] != D
    ):
        raise ValueError(
            f"{fn}: conv_state must have shape {(B, K - 1, D)}, got {tuple(conv_state.shape)}"
        )
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, D)):
        if int(B) > _MAX_CUDA_GRID_X:
            raise ValueError(f"{fn}: B ({int(B)}) exceeds CUDA launch limit {_MAX_CUDA_GRID_X}")
        if int(D) > _MAX_CONV1D_CHANNELS:
            raise ValueError(
                f"{fn}: channels ({int(D)}) exceeds 2-D grid limit {_MAX_CONV1D_CHANNELS}"
            )

    if x_t.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: x_t must have dtype float32 or bfloat16, got {x_t.dtype}")
    if weight.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: weight must have dtype float32 or bfloat16, got {weight.dtype}")
    if conv_state.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(
            f"{fn}: conv_state must have dtype float32 or bfloat16, got {conv_state.dtype}"
        )
    if bias is not None:
        if len(bias.shape) != 1 or bias.shape[0] != D:
            raise ValueError(f"{fn}: bias must have shape ({D},), got {tuple(bias.shape)}")
        if bias.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: bias must have dtype float32 or bfloat16, got {bias.dtype}")
    if reset_flag is not None:
        if len(reset_flag.shape) != 1 or reset_flag.shape[0] != B:
            raise ValueError(f"{fn}: reset_flag must have shape ({B},), got {tuple(reset_flag.shape)}")
        if reset_flag.dtype != torch.int32:
            raise TypeError(f"{fn}: reset_flag must have dtype int32, got {reset_flag.dtype}")

    if not allow_meta and check_contiguous:
        _check_no_byte_overlap(
            (("conv_state", conv_state),),
            (("x_t", x_t), ("weight", weight), ("bias", bias), ("reset_flag", reset_flag)),
            fn,
        )


def _register_conv1d_ops() -> None:
    from ...ssm._conv1d import (
        causal_conv1d as _core_causal_conv1d,
        causal_conv1d_bwd as _core_causal_conv1d_bwd,
        causal_conv1d_step as _core_causal_conv1d_step,
    )

    @torch.library.custom_op("sleek::causal_conv1d", mutates_args=())
    def _causal_conv1d_op(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        silu: bool = True,
        doc_id: torch.Tensor | None = None,
        target: str = "",
    ) -> torch.Tensor:
        _validate_causal_conv1d(
            x,
            weight,
            bias,
            doc_id,
            allow_meta=False,
            check_contiguous=False,
        )
        xc = x.contiguous()
        wc = weight.contiguous()
        bc = bias.contiguous() if bias is not None else None
        docc = doc_id.contiguous() if doc_id is not None else None
        out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
        _core_causal_conv1d(
            xc,
            wc,
            bc,
            silu=bool(silu),
            doc_id=docc,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(xc),
        )
        return out

    @_causal_conv1d_op.register_fake
    def _causal_conv1d_fake(
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        silu: bool = True,
        doc_id: torch.Tensor | None = None,
        target: str = "",
    ) -> torch.Tensor:
        del silu, target
        _validate_causal_conv1d(
            x,
            weight,
            bias,
            doc_id,
            allow_meta=True,
            check_contiguous=False,
        )
        return x.new_empty(x.shape, dtype=x.dtype)

    @torch.library.custom_op("sleek::causal_conv1d_bwd", mutates_args=())
    def _causal_conv1d_bwd_op(
        dy: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        silu: bool = True,
        doc_id: torch.Tensor | None = None,
        target: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _validate_causal_conv1d_bwd(
            dy,
            x,
            weight,
            bias,
            doc_id,
            allow_meta=False,
            check_contiguous=False,
        )
        dyc = dy.contiguous()
        xc = x.contiguous()
        wc = weight.contiguous()
        bc = bias.contiguous() if bias is not None else None
        docc = doc_id.contiguous() if doc_id is not None else None
        res = _core_causal_conv1d_bwd(
            dyc,
            xc,
            wc,
            bc,
            silu=bool(silu),
            doc_id=docc,
            target=target or None,
            stream=_resolve_torch_stream(xc),
        )
        dbias_out = (
            res["dbias"]
            if res["dbias"] is not None
            else torch.empty((0,), dtype=torch.float32, device=xc.device)
        )
        return res["dx"], res["dw"], dbias_out

    @_causal_conv1d_bwd_op.register_fake
    def _causal_conv1d_bwd_fake(
        dy: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        silu: bool = True,
        doc_id: torch.Tensor | None = None,
        target: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del silu, target
        _validate_causal_conv1d_bwd(
            dy,
            x,
            weight,
            bias,
            doc_id,
            allow_meta=True,
            check_contiguous=False,
        )
        D = x.shape[2]
        K = weight.shape[1]
        dx = x.new_empty(x.shape, dtype=x.dtype)
        dw = x.new_empty((D, K), dtype=torch.float32)
        dbias = (
            x.new_empty((D,), dtype=torch.float32)
            if bias is not None
            else x.new_empty((0,), dtype=torch.float32)
        )
        return dx, dw, dbias

    _register_forward_only_autograd(
        _causal_conv1d_bwd_op,
        "sleek.torch.causal_conv1d_bwd does not support higher-order (double) backward",
    )

    def _causal_conv1d_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        del output
        x, weight, bias, silu, doc_id, target = inputs
        ctx.save_for_backward(x, weight, bias, doc_id)
        ctx.silu = bool(silu)
        ctx.target = str(target)

    def _causal_conv1d_backward(ctx: Any, grad_out: torch.Tensor | None):
        x, weight, bias, doc_id = ctx.saved_tensors
        needs = ctx.needs_input_grad
        if not (needs[0] or needs[1] or needs[2]):
            return (None,) * 6
        if grad_out is None:
            return (None,) * 6
        dy_c = grad_out.contiguous()
        if dy_c.dtype != x.dtype:
            dy_c = dy_c.to(x.dtype)
        dx, dw, dbias_out = torch.ops.sleek.causal_conv1d_bwd(
            dy_c,
            x.contiguous(),
            weight.contiguous(),
            bias.contiguous() if bias is not None else None,
            ctx.silu,
            doc_id.contiguous() if doc_id is not None else None,
            ctx.target,
        )
        grad_w: torch.Tensor | None = None
        if needs[1]:
            grad_w = dw if dw.dtype == weight.dtype else dw.to(weight.dtype)
        grad_bias: torch.Tensor | None = None
        if bias is not None and needs[2]:
            grad_bias = dbias_out if dbias_out.dtype == bias.dtype else dbias_out.to(bias.dtype)
        return (
            dx if needs[0] else None,
            grad_w,
            grad_bias,
            None,  # silu
            None,  # doc_id
            None,  # target
        )

    _causal_conv1d_op.register_autograd(
        _causal_conv1d_backward,
        setup_context=_causal_conv1d_setup_context,
    )

    @torch.library.custom_op("sleek::causal_conv1d_step", mutates_args=("conv_state",))
    def _causal_conv1d_step_op(
        x_t: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        bias: torch.Tensor | None = None,
        silu: bool = True,
        reset_flag: torch.Tensor | None = None,
        target: str = "",
    ) -> torch.Tensor:
        _validate_causal_conv1d_step(
            x_t,
            weight,
            conv_state,
            bias,
            reset_flag,
            allow_meta=False,
            check_contiguous=False,
        )
        xc = x_t.contiguous()
        wc = weight.contiguous()
        bc = bias.contiguous() if bias is not None else None
        rstc = reset_flag.contiguous() if reset_flag is not None else None
        _check_no_byte_overlap(
            (("conv_state", conv_state),),
            (("x_t", xc), ("weight", wc), ("bias", bc), ("reset_flag", rstc)),
            "sleek.torch.causal_conv1d_step",
        )
        out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
        _core_causal_conv1d_step(
            xc,
            wc,
            conv_state,
            bias=bc,
            silu=bool(silu),
            reset_flag=rstc,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(xc),
        )
        return out

    @_causal_conv1d_step_op.register_fake
    def _causal_conv1d_step_fake(
        x_t: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        bias: torch.Tensor | None = None,
        silu: bool = True,
        reset_flag: torch.Tensor | None = None,
        target: str = "",
    ) -> torch.Tensor:
        del silu, target
        _validate_causal_conv1d_step(
            x_t,
            weight,
            conv_state,
            bias,
            reset_flag,
            allow_meta=True,
            check_contiguous=False,
        )
        return x_t.new_empty(x_t.shape, dtype=x_t.dtype)

    @torch.library.impl("sleek::causal_conv1d_step", "Autograd")
    def _causal_conv1d_step_autograd(
        x_t: torch.Tensor,
        weight: torch.Tensor,
        conv_state: torch.Tensor,
        bias: torch.Tensor | None = None,
        silu: bool = True,
        reset_flag: torch.Tensor | None = None,
        target: str = "",
    ) -> torch.Tensor:
        if torch.is_grad_enabled() and _any_requires_grad(x_t, weight, conv_state, bias, reset_flag):
            raise RuntimeError(_CONV1D_STEP_AUTOGRAD_ERR)
        with torch._C._AutoDispatchBelowAutograd():
            return torch.ops.sleek.causal_conv1d_step(
                x_t,
                weight,
                conv_state,
                bias,
                silu,
                reset_flag,
                target,
            )


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    silu: bool = True,
    doc_id: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Differentiable Blackwell CuTe DSL Layer-2 AOT channel-last ``[B, T, D]`` causal depthwise 1-D convolution.

    Supports ``K in {2, 3, 4}``, ``float32`` / ``bfloat16`` inputs, optional fused SiLU, and
    optional ``doc_id: int32[B, T]`` document isolation (``< 0`` masked to 0). Safe for
    ``loss.backward()``, ``torch.compile(fullgraph=True)``, and ``torch.cuda.CUDAGraph``.
    """
    fn = "sleek.torch.causal_conv1d"
    allow_meta = _allow_meta_device()
    _validate_causal_conv1d(
        x,
        weight,
        bias,
        doc_id,
        allow_meta=allow_meta,
        check_contiguous=False,
        fn_name=fn,
    )
    B, T, D = x.shape

    if out is not None:
        if torch.is_grad_enabled() and _any_requires_grad(x, weight, bias, doc_id, out):
            raise RuntimeError(_CONV1D_OUT_AUTOGRAD_ERR)
        _check_cuda_same_device((("x", x), ("out", out)), fn, allow_meta=allow_meta)
        if getattr(out, "_ro", False):
            raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
        if not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if out.dtype != x.dtype:
            raise TypeError(f"{fn}: out must have dtype matching x ({x.dtype}), got {out.dtype}")
        if len(out.shape) != 3 or out.shape[0] != B or out.shape[1] != T or out.shape[2] != D:
            raise ValueError(f"{fn}: out must have shape {(B, T, D)}, got {tuple(out.shape)}")
        if not allow_meta:
            _check_no_byte_overlap(
                (("out", out),),
                (("x", x), ("weight", weight), ("bias", bias), ("doc_id", doc_id)),
                fn,
            )

    xc = x.contiguous()
    wc = weight.contiguous()
    bc = bias.contiguous() if bias is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    tgt = str(target or "")

    if out is not None:
        if not allow_meta:
            _check_no_byte_overlap(
                (("out", out),),
                (("x", xc), ("weight", wc), ("bias", bc), ("doc_id", docc)),
                fn,
            )
            from ...ssm._conv1d import causal_conv1d as _core_causal_conv1d

            _core_causal_conv1d(
                xc,
                wc,
                bc,
                silu=bool(silu),
                doc_id=docc,
                out=out,
                target=tgt or None,
                stream=_resolve_torch_stream(xc),
            )
            return out
        _ensure_primitive_custom_ops()
        res = torch.ops.sleek.causal_conv1d(xc, wc, bc, bool(silu), docc, tgt)
        out.copy_(res)
        return out

    _ensure_primitive_custom_ops()
    return torch.ops.sleek.causal_conv1d(xc, wc, bc, bool(silu), docc, tgt)


def causal_conv1d_bwd(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    silu: bool = True,
    doc_id: torch.Tensor | None = None,
    bwd_workspace: Conv1dBwdWorkspace | None = None,
    target: str | None = None,
) -> dict[str, torch.Tensor | None]:
    """Deterministic CuTe DSL Layer-2 AOT analytic backward for ``causal_conv1d``.

    Returns ``{"dx": dx, "dw": dw, "dbias": dbias}`` matching core ``sleek.ssm._conv1d.causal_conv1d_bwd``
    (``dbias`` is ``None`` when ``bias is None``). Supports optional pre-allocated
    ``Conv1dBwdWorkspace`` for 0-alloc eager & ``CUDAGraph`` execution (ignored under
    ``torch.compile`` / ``FakeTensorMode`` or active autograd on inputs, where the functional
    ``custom_op`` allocates FP32 ``dw``/``dbias``).
    """
    fn = "sleek.torch.causal_conv1d_bwd"
    allow_meta = _allow_meta_device()
    _validate_causal_conv1d_bwd(
        dy,
        x,
        weight,
        bias,
        doc_id,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    bws_bufs: list[tuple[str, Any]] | None = None
    if bwd_workspace is not None:
        bws_bufs = _validate_conv1d_bwd_workspace(
            bwd_workspace,
            x,
            weight,
            has_bias=(bias is not None),
            allow_meta=allow_meta,
        )

    if bws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            tuple(bws_bufs),
            (("dy", dy), ("x", x), ("weight", weight), ("bias", bias), ("doc_id", doc_id)),
            fn,
        )

    dyc = dy.contiguous()
    xc = x.contiguous()
    wc = weight.contiguous()
    bc = bias.contiguous() if bias is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    tgt = str(target or "")

    if bws_bufs is not None and not allow_meta:
        _check_no_byte_overlap(
            tuple(bws_bufs),
            (("dy", dyc), ("x", xc), ("weight", wc), ("bias", bc), ("doc_id", docc)),
            fn,
        )

    if (
        bws_bufs is not None
        and not allow_meta
        and not (torch.is_grad_enabled() and _any_requires_grad(dyc, xc, wc, bc, docc))
    ):
        from ...ssm._conv1d import causal_conv1d_bwd as _core_causal_conv1d_bwd

        raw_res = _core_causal_conv1d_bwd(
            dyc,
            xc,
            wc,
            bc,
            silu=bool(silu),
            doc_id=docc,
            bwd_workspace=bwd_workspace,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return {k: _wrap_sleek_or_torch(v) for k, v in raw_res.items()}

    _ensure_primitive_custom_ops()
    dx, dw, dbias_out = torch.ops.sleek.causal_conv1d_bwd(
        dyc, xc, wc, bc, bool(silu), docc, tgt
    )
    return {
        "dx": dx,
        "dw": dw,
        "dbias": dbias_out if bc is not None else None,
    }


def causal_conv1d_step(
    x_t: torch.Tensor,
    weight: torch.Tensor,
    conv_state: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    silu: bool = True,
    reset_flag: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Single-token O(1) causal depthwise 1-D conv decode mutating ``conv_state[B, K-1, D]`` IN-PLACE.

    Forward/inference-only in-place primitive (refuses autograd loudly; wrap in ``torch.no_grad()``
    or a custom ``torch.autograd.Function``). Safe for ``torch.compile(fullgraph=True)`` and
    ``torch.cuda.CUDAGraph`` capture/replay.
    """
    fn = "sleek.torch.causal_conv1d_step"
    if torch.is_grad_enabled() and _any_requires_grad(x_t, weight, conv_state, bias, reset_flag, out):
        raise RuntimeError(_CONV1D_STEP_AUTOGRAD_ERR)
    allow_meta = _allow_meta_device()
    _validate_causal_conv1d_step(
        x_t,
        weight,
        conv_state,
        bias,
        reset_flag,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    B, D = x_t.shape
    if out is not None:
        _check_cuda_same_device((("x_t", x_t), ("out", out)), fn, allow_meta=allow_meta)
        if getattr(out, "_ro", False):
            raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
        if not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if out.dtype != x_t.dtype:
            raise TypeError(f"{fn}: out must have dtype matching x_t ({x_t.dtype}), got {out.dtype}")
        if len(out.shape) != 2 or out.shape[0] != B or out.shape[1] != D:
            raise ValueError(f"{fn}: out must have shape {(B, D)}, got {tuple(out.shape)}")

    if not allow_meta:
        _check_no_byte_overlap(
            (("conv_state", conv_state),),
            (("x_t", x_t), ("weight", weight), ("bias", bias), ("reset_flag", reset_flag)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("conv_state", conv_state), ("weight", weight), ("bias", bias), ("reset_flag", reset_flag)),
                fn,
            )
            if not _is_exact_same_torch_buffer(out, x_t):
                _check_no_byte_overlap((("out", out),), (("x_t", x_t),), fn)

    xc = x_t.contiguous()
    wc = weight.contiguous()
    bc = bias.contiguous() if bias is not None else None
    rstc = reset_flag.contiguous() if reset_flag is not None else None
    tgt = str(target or "")

    if not allow_meta:
        _check_no_byte_overlap(
            (("conv_state", conv_state),),
            (("x_t", xc), ("weight", wc), ("bias", bc), ("reset_flag", rstc)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("conv_state", conv_state), ("weight", wc), ("bias", bc), ("reset_flag", rstc)),
                fn,
            )
            if not _is_exact_same_torch_buffer(out, xc):
                _check_no_byte_overlap((("out", out),), (("x_t", xc),), fn)

    if out is not None:
        if not allow_meta:
            from ...ssm._conv1d import causal_conv1d_step as _core_causal_conv1d_step

            _core_causal_conv1d_step(
                xc,
                wc,
                conv_state,
                bias=bc,
                silu=bool(silu),
                reset_flag=rstc,
                out=out,
                target=tgt or None,
                stream=_resolve_torch_stream(xc),
            )
            return out
        _ensure_primitive_custom_ops()
        res = torch.ops.sleek.causal_conv1d_step(xc, wc, conv_state, bc, bool(silu), rstc, tgt)
        out.copy_(res)
        return out

    _ensure_primitive_custom_ops()
    return torch.ops.sleek.causal_conv1d_step(xc, wc, conv_state, bc, bool(silu), rstc, tgt)
