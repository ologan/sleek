# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch custom_op wrappers for differentiable segmented gated EMA scan, backward, and step."""
from __future__ import annotations

from typing import Any

from ...algorithms._ema import EMABwdWorkspace
from ...ptx import dtype_name as _sleek_dtype_name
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
    _as_torch_tensor,
    _check_no_byte_overlap,
    _ensure_primitive_custom_ops,
    _is_exact_same_torch_buffer,
    _is_sleek_tensor,
    _tensor_storage_byte_range,
    _wrap_sleek_or_torch,
    _ws_buf_dtype_name,
)

_EMA_STEP_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_step mutates state in-place and does not support autograd; "
    "wrap in torch.no_grad() or a custom autograd.Function"
)
_EMA_BWD_WS_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_scan_bwd: workspace/bwd_workspace buffers cannot require grad under autograd; "
    "wrap in torch.no_grad() or omit workspace/bwd_workspace"
)
_EMA_OUT_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_scan: explicit out/final_state_out buffers cannot be used under autograd; "
    "wrap in torch.no_grad() or omit out/final_state_out"
)
_EMA_BWD_OUT_AUTOGRAD_ERR = (
    "sleek.torch.gated_ema_scan_bwd: explicit dx/dp/d_initial_state output buffers cannot be used under autograd; "
    "wrap in torch.no_grad() or omit dx/dp/d_initial_state"
)


def _validate_gated_ema_scan(
    x: torch.Tensor,
    p: torch.Tensor,
    seg_starts: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    count: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
    fn_name: str = "sleek.torch.gated_ema_scan",
) -> None:
    tensors = (
        ("x", x),
        ("p", p),
        ("seg_starts", seg_starts),
        ("doc_id", doc_id),
        ("count", count),
        ("initial_state", initial_state),
    )
    _check_cuda_same_device(tensors, fn_name, allow_meta=allow_meta)
    if check_contiguous:
        for name, t in tensors:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn_name}: {name} must be contiguous")

    if len(x.shape) != 3:
        raise ValueError(f"{fn_name}: x must be 3-D [B, T, D], got {tuple(x.shape)}")
    B, T, D = x.shape
    if B <= 0 or T <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, T, D)):
            raise ValueError(f"{fn_name}: B, T, D must all be >= 1")
        raise ValueError(f"{fn_name}: B, T, D must all be >= 1, got B={B}, T={T}, D={D}")
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, T, D)):
        if B > _MAX_CUDA_GRID_X or T > _MAX_CUDA_GRID_X or D > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn_name}: dimensions must be <= {_MAX_CUDA_GRID_X}, got B={B}, T={T}, D={D}"
            )
        n_d_tiles = (int(D) + 31) // 32
        if int(B) * n_d_tiles > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn_name}: launch gridDim.x={int(B) * n_d_tiles} exceeds CUDA limit {_MAX_CUDA_GRID_X}"
            )

    if x.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: x must have dtype float32 or bfloat16, got {x.dtype}")
    if p.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn_name}: p must have dtype float32 or bfloat16, got {p.dtype}")

    if len(p.shape) == 2:
        if p.shape[0] != B or p.shape[1] != T:
            raise ValueError(
                f"{fn_name}: p must have shape {(B, T)}, {(B, T, 1)}, or {(B, T, D)}, got {tuple(p.shape)}"
            )
    elif len(p.shape) == 3:
        if p.shape[0] != B or p.shape[1] != T or (p.shape[2] != D and p.shape[2] != 1):
            raise ValueError(
                f"{fn_name}: p must have shape {(B, T)}, {(B, T, 1)}, or {(B, T, D)}, got {tuple(p.shape)}"
            )
    else:
        raise ValueError(
            f"{fn_name}: p must have shape {(B, T)}, {(B, T, 1)}, or {(B, T, D)}, got {tuple(p.shape)}"
        )

    if seg_starts is not None:
        if seg_starts.dtype != torch.int32:
            raise TypeError(f"{fn_name}: seg_starts must have dtype int32, got {seg_starts.dtype}")
        if len(seg_starts.shape) != 2 or seg_starts.shape[0] != B or seg_starts.shape[1] != T:
            raise ValueError(f"{fn_name}: seg_starts must have shape {(B, T)}, got {tuple(seg_starts.shape)}")
    if doc_id is not None:
        if doc_id.dtype != torch.int32:
            raise TypeError(f"{fn_name}: doc_id must have dtype int32, got {doc_id.dtype}")
        if len(doc_id.shape) != 2 or doc_id.shape[0] != B or doc_id.shape[1] != T:
            raise ValueError(f"{fn_name}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
    if count is not None:
        if count.dtype != torch.int32:
            raise TypeError(f"{fn_name}: count must have dtype int32, got {count.dtype}")
        if len(count.shape) != 1 or count.shape[0] != B:
            raise ValueError(f"{fn_name}: count must have shape ({B},), got {tuple(count.shape)}")
    if initial_state is not None:
        if initial_state.dtype != torch.float32:
            raise TypeError(
                f"{fn_name}: initial_state must have dtype float32, got {initial_state.dtype}"
            )
        if len(initial_state.shape) != 2 or initial_state.shape[0] != B or initial_state.shape[1] != D:
            raise ValueError(
                f"{fn_name}: initial_state must have shape {(B, D)}, got {tuple(initial_state.shape)}"
            )


def _validate_gated_ema_scan_bwd(
    dh: torch.Tensor,
    x: torch.Tensor,
    p: torch.Tensor,
    h: torch.Tensor,
    seg_starts: torch.Tensor | None,
    doc_id: torch.Tensor | None,
    count: torch.Tensor | None,
    initial_state: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.gated_ema_scan_bwd"
    _validate_gated_ema_scan(
        x,
        p,
        seg_starts,
        doc_id,
        count,
        initial_state,
        allow_meta=allow_meta,
        check_contiguous=check_contiguous,
        fn_name=fn,
    )
    _check_cuda_same_device((("x", x), ("dh", dh), ("h", h)), fn, allow_meta=allow_meta)
    if check_contiguous:
        if not dh.is_contiguous():
            raise ValueError(f"{fn}: dh must be contiguous")
        if not h.is_contiguous():
            raise ValueError(f"{fn}: h must be contiguous")

    B, T, D = x.shape
    if len(dh.shape) != 3 or dh.shape[0] != B or dh.shape[1] != T or dh.shape[2] != D:
        raise ValueError(f"{fn}: dh must have shape {(B, T, D)}, got {tuple(dh.shape)}")
    if len(h.shape) != 3 or h.shape[0] != B or h.shape[1] != T or h.shape[2] != D:
        raise ValueError(f"{fn}: h must have shape {(B, T, D)}, got {tuple(h.shape)}")
    if dh.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: dh must have dtype float32 or bfloat16, got {dh.dtype}")
    if h.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: h must have dtype float32 or bfloat16, got {h.dtype}")

    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, T, D)):
        is_scalar_p = (len(p.shape) == 2) or (int(p.shape[2]) == 1 and int(D) != 1)
        if is_scalar_p and int(B) * int(T) > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn}: dp_reduce launch gridDim.x={int(B) * int(T)} exceeds CUDA limit {_MAX_CUDA_GRID_X}"
            )


def _validate_ema_bwd_workspace(
    workspace: Any,
    x: torch.Tensor,
    *,
    allow_meta: bool,
    fn_name: str = "sleek.torch.gated_ema_scan_bwd",
) -> Any:
    if not isinstance(workspace, EMABwdWorkspace):
        raise TypeError(f"{fn_name}: workspace must be an EMABwdWorkspace, got {type(workspace).__name__}")

    buf = workspace.dp_scratch
    if buf is None or not hasattr(buf, "shape"):
        raise ValueError(f"{fn_name}: workspace.dp_scratch must be a valid tensor buffer")
    if torch.is_grad_enabled() and isinstance(buf, torch.Tensor) and buf.requires_grad:
        raise RuntimeError(_EMA_BWD_WS_AUTOGRAD_ERR)
    if getattr(buf, "_ro", False):
        raise RuntimeError(f"{fn_name}: workspace.dp_scratch is read-only and cannot be mutated")

    B, T, D = x.shape
    want_tiles_32 = (D + 31) // 32
    want_tiles_128 = (D + 127) // 128
    want_shape = (B, T, want_tiles_32)
    legacy_shape = (B, T, want_tiles_128)

    if torch.compiler.is_compiling() or allow_meta:
        got_dt = _ws_buf_dtype_name(buf)
        if got_dt != "float32":
            raise TypeError(
                f"{fn_name}: workspace.dp_scratch must have dtype float32, got {getattr(buf, 'dtype', got_dt)}"
            )
        got_shape = buf.shape
        matches_32 = len(got_shape) == 3 and all(g == w for g, w in zip(got_shape, want_shape, strict=True))
        matches_128 = len(got_shape) == 3 and all(g == w for g, w in zip(got_shape, legacy_shape, strict=True))
        if not (matches_32 or matches_128):
            if torch.compiler.is_compiling():
                raise ValueError(
                    f"{fn_name}: workspace dimensions do not match inputs (workspace.dp_scratch shape mismatch)"
                )
            raise ValueError(
                f"{fn_name}: workspace dimensions do not match inputs: "
                f"workspace.dp_scratch shape {tuple(got_shape)} != expected {tuple(want_shape)}"
            )
        return None

    ref_dev = x.device
    if _is_sleek_tensor(buf):
        ws_dev = getattr(buf, "device", None)
        if not getattr(buf, "is_cuda", False):
            raise ValueError(
                f"{fn_name}: workspace.dp_scratch must live on a CUDA device, got device={ws_dev!r}"
            )
        ref_idx = ref_dev.index if ref_dev.index is not None else int(torch.cuda.current_device())
        ws_idx = getattr(ws_dev, "index", None)
        if ws_idx is None:
            from ... import cuda as _sleek_cuda

            ws_idx = int(_sleek_cuda.current_device())
        if int(ws_idx) != int(ref_idx):
            raise ValueError(
                f"{fn_name}: all tensor arguments must be on the same device, "
                f"got x.device={ref_dev!r} vs workspace.dp_scratch.device=cuda:{int(ws_idx)}"
            )
        ws_dt = _sleek_dtype_name(buf)
        if ws_dt != "float32":
            raise TypeError(f"{fn_name}: workspace.dp_scratch must have dtype float32, got {buf.dtype}")
        if not buf.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.dp_scratch must be contiguous")
        ws_buf = buf
    else:
        ws_buf = _as_torch_tensor(buf)
        if torch.is_grad_enabled() and ws_buf.requires_grad:
            raise RuntimeError(_EMA_BWD_WS_AUTOGRAD_ERR)
        _check_cuda_same_device((("x", x), ("workspace.dp_scratch", ws_buf)), fn_name, allow_meta=False)
        if ws_buf.dtype != torch.float32:
            raise TypeError(f"{fn_name}: workspace.dp_scratch must have dtype float32, got {ws_buf.dtype}")
        if not ws_buf.is_contiguous():
            raise ValueError(f"{fn_name}: workspace.dp_scratch must be contiguous")

    want_ints_32 = (int(B), int(T), int(want_tiles_32))
    want_ints_128 = (int(B), int(T), int(want_tiles_128))
    if tuple(int(v) for v in ws_buf.shape) not in (want_ints_32, want_ints_128):
        raise ValueError(
            f"{fn_name}: workspace.dp_scratch shape {tuple(ws_buf.shape)} != expected {want_ints_32}"
        )
    if (int(ws_buf.data_ptr()) % 4) != 0:
        raise ValueError(f"{fn_name}: workspace.dp_scratch pointer must be 4-byte aligned")
    return ws_buf


def _validate_gated_ema_step(
    state: torch.Tensor,
    x_t: torch.Tensor,
    p_t: torch.Tensor,
    reset_flag: torch.Tensor | None,
    *,
    allow_meta: bool,
    check_contiguous: bool,
) -> None:
    fn = "sleek.torch.gated_ema_step"
    if torch.is_grad_enabled() and _any_requires_grad(state, x_t, p_t, reset_flag):
        raise RuntimeError(_EMA_STEP_AUTOGRAD_ERR)
    tensors = (("state", state), ("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag))
    _check_cuda_same_device(tensors, fn, allow_meta=allow_meta)
    if getattr(state, "_ro", False):
        raise RuntimeError(f"{fn}: state is read-only and cannot be mutated")
    if not state.is_contiguous():
        raise ValueError(f"{fn}: state must be contiguous (mutated in-place)")
    if check_contiguous:
        for name, t in tensors[1:]:
            if t is not None and not t.is_contiguous():
                raise ValueError(f"{fn}: {name} must be contiguous")

    if len(state.shape) != 2:
        raise ValueError(f"{fn}: state must be 2-D [B, D], got {tuple(state.shape)}")
    B, D = state.shape
    if B <= 0 or D <= 0:
        if torch.compiler.is_compiling() or any(isinstance(v, torch.SymInt) for v in (B, D)):
            raise ValueError(f"{fn}: B and D must be >= 1")
        raise ValueError(f"{fn}: B and D must be >= 1, got B={B}, D={D}")
    if not torch.compiler.is_compiling() and not any(isinstance(v, torch.SymInt) for v in (B, D)):
        n_d_tiles = (int(D) + 31) // 32
        if int(B) * n_d_tiles > _MAX_CUDA_GRID_X:
            raise ValueError(
                f"{fn}: step launch gridDim.x={int(B) * n_d_tiles} exceeds CUDA limit {_MAX_CUDA_GRID_X}"
            )

    if state.dtype != torch.float32:
        raise TypeError(f"{fn}: state must have dtype float32, got {state.dtype}")
    if x_t.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: x_t must have dtype float32 or bfloat16, got {x_t.dtype}")
    if p_t.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"{fn}: p_t must have dtype float32 or bfloat16, got {p_t.dtype}")
    if len(x_t.shape) != 2 or x_t.shape[0] != B or x_t.shape[1] != D:
        raise ValueError(f"{fn}: x_t must have shape {(B, D)}, got {tuple(x_t.shape)}")

    if len(p_t.shape) == 1:
        if p_t.shape[0] != B:
            raise ValueError(
                f"{fn}: p_t must have shape ({B},), {(B, 1)}, or {(B, D)}, got {tuple(p_t.shape)}"
            )
    elif len(p_t.shape) == 2:
        if p_t.shape[0] != B or (p_t.shape[1] != D and p_t.shape[1] != 1):
            raise ValueError(
                f"{fn}: p_t must have shape ({B},), {(B, 1)}, or {(B, D)}, got {tuple(p_t.shape)}"
            )
    else:
        raise ValueError(
            f"{fn}: p_t must have shape ({B},), {(B, 1)}, or {(B, D)}, got {tuple(p_t.shape)}"
        )

    if reset_flag is not None:
        if reset_flag.dtype != torch.int32:
            raise TypeError(f"{fn}: reset_flag must have dtype int32, got {reset_flag.dtype}")
        if len(reset_flag.shape) != 1 or reset_flag.shape[0] != B:
            raise ValueError(f"{fn}: reset_flag must have shape ({B},), got {tuple(reset_flag.shape)}")

    if not allow_meta and check_contiguous:
        _check_no_byte_overlap(
            (("state", state),),
            (("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag)),
            fn,
        )


def _register_ema_ops() -> None:
    from ...algorithms._ema import (
        gated_ema_scan as _core_gated_ema_scan,
        gated_ema_scan_bwd as _core_gated_ema_scan_bwd,
        gated_ema_step as _core_gated_ema_step,
    )

    @torch.library.custom_op("sleek::gated_ema_scan", mutates_args=())
    def _gated_ema_scan_op(
        x: torch.Tensor,
        p: torch.Tensor,
        seg_starts: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        count: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        target: str = "",
    ) -> torch.Tensor:
        _validate_gated_ema_scan(
            x,
            p,
            seg_starts,
            doc_id,
            count,
            initial_state,
            allow_meta=False,
            check_contiguous=False,
        )
        xc = x.contiguous()
        pc = p.contiguous()
        segc = seg_starts.contiguous() if seg_starts is not None else None
        docc = doc_id.contiguous() if doc_id is not None else None
        cntc = count.contiguous() if count is not None else None
        initc = initial_state.contiguous() if initial_state is not None else None
        out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
        _core_gated_ema_scan(
            xc,
            pc,
            seg_starts=segc,
            doc_id=docc,
            count=cntc,
            initial_state=initc,
            return_final_state=False,
            out=out,
            target=target or None,
            stream=_resolve_torch_stream(xc),
        )
        return out

    @_gated_ema_scan_op.register_fake
    def _gated_ema_scan_fake(
        x: torch.Tensor,
        p: torch.Tensor,
        seg_starts: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        count: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        target: str = "",
    ) -> torch.Tensor:
        _validate_gated_ema_scan(
            x,
            p,
            seg_starts,
            doc_id,
            count,
            initial_state,
            allow_meta=True,
            check_contiguous=False,
        )
        return x.new_empty(x.shape, dtype=x.dtype)

    @torch.library.custom_op("sleek::gated_ema_scan_states", mutates_args=())
    def _gated_ema_scan_states_op(
        x: torch.Tensor,
        p: torch.Tensor,
        seg_starts: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        count: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        target: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_gated_ema_scan(
            x,
            p,
            seg_starts,
            doc_id,
            count,
            initial_state,
            allow_meta=False,
            check_contiguous=False,
        )
        xc = x.contiguous()
        pc = p.contiguous()
        segc = seg_starts.contiguous() if seg_starts is not None else None
        docc = doc_id.contiguous() if doc_id is not None else None
        cntc = count.contiguous() if count is not None else None
        initc = initial_state.contiguous() if initial_state is not None else None
        B_dim, _T_dim, D_dim = (int(v) for v in xc.shape)
        out = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
        fin = torch.empty((B_dim, D_dim), dtype=torch.float32, device=xc.device)
        _core_gated_ema_scan(
            xc,
            pc,
            seg_starts=segc,
            doc_id=docc,
            count=cntc,
            initial_state=initc,
            return_final_state=True,
            out=out,
            final_state_out=fin,
            target=target or None,
            stream=_resolve_torch_stream(xc),
        )
        return out, fin

    @_gated_ema_scan_states_op.register_fake
    def _gated_ema_scan_states_fake(
        x: torch.Tensor,
        p: torch.Tensor,
        seg_starts: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        count: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        target: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _validate_gated_ema_scan(
            x,
            p,
            seg_starts,
            doc_id,
            count,
            initial_state,
            allow_meta=True,
            check_contiguous=False,
        )
        return (
            x.new_empty(x.shape, dtype=x.dtype),
            x.new_empty((x.shape[0], x.shape[2]), dtype=torch.float32),
        )

    @torch.library.custom_op("sleek::gated_ema_scan_bwd", mutates_args=())
    def _gated_ema_scan_bwd_op(
        dh: torch.Tensor,
        x: torch.Tensor,
        p: torch.Tensor,
        h: torch.Tensor,
        seg_starts: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        count: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        target: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _validate_gated_ema_scan_bwd(
            dh,
            x,
            p,
            h,
            seg_starts,
            doc_id,
            count,
            initial_state,
            allow_meta=False,
            check_contiguous=False,
        )
        dhc = dh.contiguous()
        xc = x.contiguous()
        pc = p.contiguous()
        hc = h.contiguous()
        segc = seg_starts.contiguous() if seg_starts is not None else None
        docc = doc_id.contiguous() if doc_id is not None else None
        cntc = count.contiguous() if count is not None else None
        initc = initial_state.contiguous() if initial_state is not None else None
        dx = torch.empty(xc.shape, dtype=xc.dtype, device=xc.device)
        dp = torch.empty(pc.shape, dtype=pc.dtype, device=pc.device)
        d_init_buf = (
            torch.empty((int(xc.shape[0]), int(xc.shape[2])), dtype=torch.float32, device=xc.device)
            if initc is not None
            else None
        )
        _core_gated_ema_scan_bwd(
            dhc,
            xc,
            pc,
            hc,
            seg_starts=segc,
            doc_id=docc,
            count=cntc,
            initial_state=initc,
            dx=dx,
            dp=dp,
            d_initial_state=d_init_buf,
            target=target or None,
            stream=_resolve_torch_stream(xc),
        )
        d_init_out = (
            d_init_buf
            if d_init_buf is not None
            else torch.empty((0,), dtype=torch.float32, device=xc.device)
        )
        return dx, dp, d_init_out

    @_gated_ema_scan_bwd_op.register_fake
    def _gated_ema_scan_bwd_fake(
        dh: torch.Tensor,
        x: torch.Tensor,
        p: torch.Tensor,
        h: torch.Tensor,
        seg_starts: torch.Tensor | None = None,
        doc_id: torch.Tensor | None = None,
        count: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        target: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _validate_gated_ema_scan_bwd(
            dh,
            x,
            p,
            h,
            seg_starts,
            doc_id,
            count,
            initial_state,
            allow_meta=True,
            check_contiguous=False,
        )
        dx = x.new_empty(x.shape, dtype=x.dtype)
        dp = p.new_empty(p.shape, dtype=p.dtype)
        d_init = (
            x.new_empty((x.shape[0], x.shape[2]), dtype=torch.float32)
            if initial_state is not None
            else x.new_empty((0,), dtype=torch.float32)
        )
        return dx, dp, d_init

    _register_forward_only_autograd(
        _gated_ema_scan_bwd_op,
        "sleek.torch.gated_ema_scan_bwd does not support higher-order (double) backward",
    )

    def _gated_ema_scan_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        x, p, seg_starts, doc_id, count, initial_state, target = inputs
        h = output[0] if isinstance(output, tuple) else output
        ctx.save_for_backward(x, p, h, seg_starts, doc_id, count, initial_state)
        ctx.target = str(target)

    def _gated_ema_scan_states_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ctx.set_materialize_grads(False)
        _gated_ema_scan_setup_context(ctx, inputs, output)

    def _gated_ema_scan_backward(ctx: Any, grad_out: torch.Tensor | None):
        x, p, h, seg_starts, doc_id, count, initial_state = ctx.saved_tensors
        needs = ctx.needs_input_grad
        if not (needs[0] or needs[1] or needs[5]):
            return (None,) * 7
        if grad_out is None:
            return (None,) * 7
        dh_c = grad_out.contiguous()
        dx, dp, d_init = torch.ops.sleek.gated_ema_scan_bwd(
            dh_c,
            x.contiguous(),
            p.contiguous(),
            h.contiguous(),
            seg_starts.contiguous() if seg_starts is not None else None,
            doc_id.contiguous() if doc_id is not None else None,
            count.contiguous() if count is not None else None,
            initial_state.contiguous() if initial_state is not None else None,
            ctx.target,
        )
        return (
            dx if needs[0] else None,
            dp if needs[1] else None,
            None,  # seg_starts
            None,  # doc_id
            None,  # count
            d_init if (initial_state is not None and needs[5]) else None,
            None,  # target
        )

    def _gated_ema_scan_states_backward(
        ctx: Any,
        grad_out: torch.Tensor | None,
        grad_final_state: torch.Tensor | None,
    ):
        if grad_final_state is not None:
            raise NotImplementedError(
                "sleek.torch.gated_ema_scan: autograd backward through final_state is not supported; "
                "backpropagate through output h only"
            )
        return _gated_ema_scan_backward(ctx, grad_out)

    _gated_ema_scan_op.register_autograd(
        _gated_ema_scan_backward,
        setup_context=_gated_ema_scan_setup_context,
    )
    _gated_ema_scan_states_op.register_autograd(
        _gated_ema_scan_states_backward,
        setup_context=_gated_ema_scan_states_setup_context,
    )

    @torch.library.custom_op("sleek::gated_ema_step", mutates_args=("state",))
    def _gated_ema_step_op(
        state: torch.Tensor,
        x_t: torch.Tensor,
        p_t: torch.Tensor,
        reset_flag: torch.Tensor | None = None,
        target: str = "",
    ) -> None:
        _validate_gated_ema_step(
            state,
            x_t,
            p_t,
            reset_flag,
            allow_meta=False,
            check_contiguous=False,
        )
        xc = x_t.contiguous()
        pc = p_t.contiguous()
        rstc = reset_flag.contiguous() if reset_flag is not None else None
        _check_no_byte_overlap(
            (("state", state),),
            (("x_t", xc), ("p_t", pc), ("reset_flag", rstc)),
            "sleek.torch.gated_ema_step",
        )
        _core_gated_ema_step(
            state,
            xc,
            pc,
            reset_flag=rstc,
            out=None,
            target=target or None,
            stream=_resolve_torch_stream(state),
        )

    @_gated_ema_step_op.register_fake
    def _gated_ema_step_fake(
        state: torch.Tensor,
        x_t: torch.Tensor,
        p_t: torch.Tensor,
        reset_flag: torch.Tensor | None = None,
        target: str = "",
    ) -> None:
        _validate_gated_ema_step(
            state,
            x_t,
            p_t,
            reset_flag,
            allow_meta=True,
            check_contiguous=False,
        )
        return None

    @torch.library.impl("sleek::gated_ema_step", "Autograd")
    def _gated_ema_step_autograd(
        state: torch.Tensor,
        x_t: torch.Tensor,
        p_t: torch.Tensor,
        reset_flag: torch.Tensor | None = None,
        target: str = "",
    ) -> None:
        if torch.is_grad_enabled() and _any_requires_grad(state, x_t, p_t, reset_flag):
            raise RuntimeError(_EMA_STEP_AUTOGRAD_ERR)
        with torch._C._AutoDispatchBelowAutograd():
            torch.ops.sleek.gated_ema_step(state, x_t, p_t, reset_flag, target)


def gated_ema_scan(
    x: torch.Tensor,
    p: torch.Tensor,
    *,
    seg_starts: torch.Tensor | None = None,
    doc_id: torch.Tensor | None = None,
    count: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    return_final_state: bool = False,
    out: torch.Tensor | None = None,
    final_state_out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Blackwell CuTe DSL Layer-2 AOT segmented causal 1st-order gated EMA scan.

    Computes exact FP32 recurrence ``h[b, t, d] = (1 - p) * h_prev + p * x[b, t, d]`` without
    ``log(1 - p)`` or ``exp`` (exact at ``p = 0.0`` and ``p = 1.0``). Safe for ``loss.backward()``,
    ``torch.compile(fullgraph=True)``, and ``torch.cuda.CUDAGraph``.

    Arguments:
      - ``x``: ``[B, T, D]`` (``float32`` or ``bfloat16``) CUDA input sequence.
      - ``p``: ``[B, T]``, ``[B, T, 1]``, or ``[B, T, D]`` (``float32`` or ``bfloat16``) gate.
      - ``seg_starts``: optional ``int32[B, T]`` nonzero segment-reset mask.
      - ``doc_id``: optional ``int32[B, T]`` packed document IDs (``< 0`` masked to 0 + reset).
      - ``count``: optional ``int32[B]`` active prefix length per batch row.
      - ``initial_state``: optional ``float32[B, D]`` initial recurrence state.
      - ``return_final_state``: when ``True``, returns ``(h, final_state)`` with ``float32[B, D]``.
      - ``out`` / ``final_state_out``: optional pre-allocated CUDA buffers for 0-alloc inference /
        ``CUDAGraph`` capture (refused loudly under active autograd).
    """
    fn = "sleek.torch.gated_ema_scan"
    allow_meta = _allow_meta_device()
    _validate_gated_ema_scan(
        x,
        p,
        seg_starts,
        doc_id,
        count,
        initial_state,
        allow_meta=allow_meta,
        check_contiguous=False,
        fn_name=fn,
    )
    want_final = bool(return_final_state) or (final_state_out is not None)
    B, T, D = x.shape

    if out is not None or final_state_out is not None:
        if torch.is_grad_enabled() and _any_requires_grad(
            x, p, seg_starts, doc_id, count, initial_state, out, final_state_out
        ):
            raise RuntimeError(_EMA_OUT_AUTOGRAD_ERR)
        if out is not None:
            _check_cuda_same_device((("x", x), ("out", out)), fn, allow_meta=allow_meta)
            if getattr(out, "_ro", False):
                raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
            if not out.is_contiguous():
                raise ValueError(f"{fn}: out must be contiguous")
            if out.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"{fn}: out must have dtype float32 or bfloat16, got {out.dtype}")
            if len(out.shape) != 3 or out.shape[0] != B or out.shape[1] != T or out.shape[2] != D:
                raise ValueError(f"{fn}: out must have shape {(B, T, D)}, got {tuple(out.shape)}")
        if final_state_out is not None:
            _check_cuda_same_device(
                (("x", x), ("final_state_out", final_state_out)), fn, allow_meta=allow_meta
            )
            if getattr(final_state_out, "_ro", False):
                raise RuntimeError(f"{fn}: final_state_out is read-only and cannot be mutated")
            if not final_state_out.is_contiguous():
                raise ValueError(f"{fn}: final_state_out must be contiguous")
            if final_state_out.dtype != torch.float32:
                raise TypeError(
                    f"{fn}: final_state_out must have dtype float32, got {final_state_out.dtype}"
                )
            if (
                len(final_state_out.shape) != 2
                or final_state_out.shape[0] != B
                or final_state_out.shape[1] != D
            ):
                raise ValueError(
                    f"{fn}: final_state_out must have shape {(B, D)}, got {tuple(final_state_out.shape)}"
                )

    written_outs: list[tuple[str, torch.Tensor]] = []
    if out is not None:
        written_outs.append(("out", out))
    if final_state_out is not None:
        written_outs.append(("final_state_out", final_state_out))

    if written_outs and not allow_meta:
        if len(written_outs) == 2:
            _check_no_byte_overlap((written_outs[0],), (written_outs[1],), fn)
        _check_no_byte_overlap(
            tuple(written_outs),
            (
                ("x", x),
                ("p", p),
                ("seg_starts", seg_starts),
                ("doc_id", doc_id),
                ("count", count),
                ("initial_state", initial_state),
            ),
            fn,
        )

    xc = x.contiguous()
    pc = p.contiguous()
    segc = seg_starts.contiguous() if seg_starts is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    cntc = count.contiguous() if count is not None else None
    initc = initial_state.contiguous() if initial_state is not None else None
    tgt = str(target or "")

    if written_outs and not allow_meta:
        _check_no_byte_overlap(
            tuple(written_outs),
            (
                ("x", xc),
                ("p", pc),
                ("seg_starts", segc),
                ("doc_id", docc),
                ("count", cntc),
                ("initial_state", initc),
            ),
            fn,
        )
        from ...algorithms._ema import gated_ema_scan as _core_gated_ema_scan

        res = _core_gated_ema_scan(
            xc,
            pc,
            seg_starts=segc,
            doc_id=docc,
            count=cntc,
            initial_state=initc,
            return_final_state=want_final,
            out=out,
            final_state_out=final_state_out,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return res

    _ensure_primitive_custom_ops()
    if want_final:
        h_res, fin_res = torch.ops.sleek.gated_ema_scan_states(xc, pc, segc, docc, cntc, initc, tgt)
        if out is not None:
            out.copy_(h_res if out.dtype == h_res.dtype else h_res.to(out.dtype))
            h_res = out
        if final_state_out is not None:
            final_state_out.copy_(fin_res)
            fin_res = final_state_out
        return h_res, fin_res
    h_res = torch.ops.sleek.gated_ema_scan(xc, pc, segc, docc, cntc, initc, tgt)
    if out is not None:
        out.copy_(h_res if out.dtype == h_res.dtype else h_res.to(out.dtype))
        return out
    return h_res


def gated_ema_scan_bwd(
    dh: torch.Tensor,
    x: torch.Tensor,
    p: torch.Tensor,
    h: torch.Tensor,
    *,
    seg_starts: torch.Tensor | None = None,
    doc_id: torch.Tensor | None = None,
    count: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    dx: torch.Tensor | None = None,
    dp: torch.Tensor | None = None,
    d_initial_state: torch.Tensor | None = None,
    workspace: EMABwdWorkspace | None = None,
    bwd_workspace: EMABwdWorkspace | None = None,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Deterministic CuTe DSL Layer-2 AOT reverse-scan backward for ``gated_ema_scan``.

    Matches core ``sleek.algorithms._ema.gated_ema_scan_bwd(dh, x, p, h, ...)`` and returns
    ``(dx, dp, d_initial_state)`` where ``d_initial_state`` is ``float32[B, D]`` when
    ``initial_state`` or ``d_initial_state`` is provided, else ``None``. Accepts either
    ``workspace=`` or ``bwd_workspace=`` for an optional pre-allocated ``EMABwdWorkspace``
    (zero-alloc ``CUDAGraph`` scalar-gate reduction; ignored under ``torch.compile`` or active
    autograd on inputs).
    """
    fn = "sleek.torch.gated_ema_scan_bwd"
    if workspace is not None and bwd_workspace is not None and workspace is not bwd_workspace:
        raise ValueError(
            f"{fn}: specify at most one of workspace or bwd_workspace (got two distinct instances)"
        )
    eff_ws_obj = bwd_workspace if bwd_workspace is not None else workspace

    allow_meta = _allow_meta_device()
    _validate_gated_ema_scan_bwd(
        dh,
        x,
        p,
        h,
        seg_starts,
        doc_id,
        count,
        initial_state,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    B, T, D = x.shape

    ws_buf: Any = None
    if eff_ws_obj is not None:
        ws_buf = _validate_ema_bwd_workspace(eff_ws_obj, x, allow_meta=allow_meta, fn_name=fn)

    has_explicit_out = (dx is not None) or (dp is not None) or (d_initial_state is not None)
    if has_explicit_out:
        if torch.is_grad_enabled() and _any_requires_grad(
            dh, x, p, h, seg_starts, doc_id, count, initial_state, dx, dp, d_initial_state
        ):
            raise RuntimeError(_EMA_BWD_OUT_AUTOGRAD_ERR)
        if dx is not None:
            _check_cuda_same_device((("x", x), ("dx", dx)), fn, allow_meta=allow_meta)
            if getattr(dx, "_ro", False):
                raise RuntimeError(f"{fn}: dx is read-only and cannot be mutated")
            if not dx.is_contiguous():
                raise ValueError(f"{fn}: dx must be contiguous")
            if dx.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"{fn}: dx must have dtype float32 or bfloat16, got {dx.dtype}")
            if len(dx.shape) != 3 or dx.shape[0] != B or dx.shape[1] != T or dx.shape[2] != D:
                raise ValueError(f"{fn}: dx must have shape {(B, T, D)}, got {tuple(dx.shape)}")
        if dp is not None:
            _check_cuda_same_device((("x", x), ("dp", dp)), fn, allow_meta=allow_meta)
            if getattr(dp, "_ro", False):
                raise RuntimeError(f"{fn}: dp is read-only and cannot be mutated")
            if not dp.is_contiguous():
                raise ValueError(f"{fn}: dp must be contiguous")
            if dp.dtype not in (torch.float32, torch.bfloat16):
                raise TypeError(f"{fn}: dp must have dtype float32 or bfloat16, got {dp.dtype}")
            if len(dp.shape) != len(p.shape) or any(
                a != b for a, b in zip(dp.shape, p.shape, strict=True)
            ):
                raise ValueError(f"{fn}: dp must have shape {tuple(p.shape)}, got {tuple(dp.shape)}")
        if d_initial_state is not None:
            _check_cuda_same_device(
                (("x", x), ("d_initial_state", d_initial_state)), fn, allow_meta=allow_meta
            )
            if getattr(d_initial_state, "_ro", False):
                raise RuntimeError(f"{fn}: d_initial_state is read-only and cannot be mutated")
            if not d_initial_state.is_contiguous():
                raise ValueError(f"{fn}: d_initial_state must be contiguous")
            if d_initial_state.dtype != torch.float32:
                raise TypeError(
                    f"{fn}: d_initial_state must have dtype float32, got {d_initial_state.dtype}"
                )
            if (
                len(d_initial_state.shape) != 2
                or d_initial_state.shape[0] != B
                or d_initial_state.shape[1] != D
            ):
                raise ValueError(
                    f"{fn}: d_initial_state must have shape {(B, D)}, got {tuple(d_initial_state.shape)}"
                )

    written: list[tuple[str, Any]] = []
    if dx is not None:
        written.append(("dx", dx))
    if dp is not None:
        written.append(("dp", dp))
    if d_initial_state is not None:
        written.append(("d_initial_state", d_initial_state))
    if ws_buf is not None:
        written.append(("workspace.dp_scratch", ws_buf))

    if written and not allow_meta:
        for i in range(len(written)):
            wn1, wb1 = written[i]
            s1, e1 = _tensor_storage_byte_range(wb1)
            if s1 == e1:
                continue
            for j in range(i + 1, len(written)):
                wn2, wb2 = written[j]
                s2, e2 = _tensor_storage_byte_range(wb2)
                if s2 == e2:
                    continue
                if s1 < e2 and s2 < e1:
                    raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        _check_no_byte_overlap(
            tuple(written),
            (
                ("dh", dh),
                ("x", x),
                ("p", p),
                ("h", h),
                ("seg_starts", seg_starts),
                ("doc_id", doc_id),
                ("count", count),
                ("initial_state", initial_state),
            ),
            fn,
        )

    dhc = dh.contiguous()
    xc = x.contiguous()
    pc = p.contiguous()
    hc = h.contiguous()
    segc = seg_starts.contiguous() if seg_starts is not None else None
    docc = doc_id.contiguous() if doc_id is not None else None
    cntc = count.contiguous() if count is not None else None
    initc = initial_state.contiguous() if initial_state is not None else None
    tgt = str(target or "")

    if written and not allow_meta:
        _check_no_byte_overlap(
            tuple(written),
            (
                ("dh", dhc),
                ("x", xc),
                ("p", pc),
                ("h", hc),
                ("seg_starts", segc),
                ("doc_id", docc),
                ("count", cntc),
                ("initial_state", initc),
            ),
            fn,
        )

    if (
        (ws_buf is not None or has_explicit_out)
        and not allow_meta
        and not (
            torch.is_grad_enabled()
            and _any_requires_grad(dhc, xc, pc, hc, segc, docc, cntc, initc)
        )
    ):
        from ...algorithms._ema import gated_ema_scan_bwd as _core_gated_ema_scan_bwd

        ws_eff = (
            eff_ws_obj
            if (eff_ws_obj is not None and ws_buf is eff_ws_obj.dp_scratch)
            else (
                EMABwdWorkspace(
                    batch_size=int(xc.shape[0]),
                    seq_len=int(xc.shape[1]),
                    hidden_dim=int(xc.shape[2]),
                    dp_scratch=ws_buf,
                )
                if ws_buf is not None
                else None
            )
        )
        dx_r, dp_r, dinit_r = _core_gated_ema_scan_bwd(
            dhc,
            xc,
            pc,
            hc,
            seg_starts=segc,
            doc_id=docc,
            count=cntc,
            initial_state=initc,
            dx=dx,
            dp=dp,
            d_initial_state=d_initial_state,
            workspace=ws_eff,
            target=tgt or None,
            stream=_resolve_torch_stream(xc),
        )
        return (
            _wrap_sleek_or_torch(dx_r),
            _wrap_sleek_or_torch(dp_r),
            _wrap_sleek_or_torch(dinit_r),
        )

    _ensure_primitive_custom_ops()
    eff_init = (
        initc
        if initc is not None
        else (
            torch.zeros((B, D), dtype=torch.float32, device=xc.device)
            if d_initial_state is not None
            else None
        )
    )
    dx_out, dp_out, dinit_out = torch.ops.sleek.gated_ema_scan_bwd(
        dhc, xc, pc, hc, segc, docc, cntc, eff_init, tgt
    )
    if dx is not None:
        dx.copy_(dx_out if dx.dtype == dx_out.dtype else dx_out.to(dx.dtype))
        dx_out = dx
    if dp is not None:
        dp.copy_(dp_out if dp.dtype == dp_out.dtype else dp_out.to(dp.dtype))
        dp_out = dp
    if d_initial_state is not None:
        d_initial_state.copy_(dinit_out)
        return dx_out, dp_out, d_initial_state
    return dx_out, dp_out, (dinit_out if initc is not None else None)


def gated_ema_step(
    state: torch.Tensor,
    x_t: torch.Tensor,
    p_t: torch.Tensor,
    *,
    reset_flag: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    target: str | None = None,
) -> torch.Tensor:
    """Single-token O(1) gated EMA decode step mutating FP32 ``state[B, D]`` IN-PLACE.

    Forward/inference-only in-place primitive (refuses autograd loudly; wrap in ``torch.no_grad()``
    or a custom ``torch.autograd.Function``). Safe for ``torch.compile(fullgraph=True)`` and
    ``torch.cuda.CUDAGraph`` capture/replay with zero dynamic allocations.
    """
    fn = "sleek.torch.gated_ema_step"
    if torch.is_grad_enabled() and _any_requires_grad(state, x_t, p_t, reset_flag, out):
        raise RuntimeError(_EMA_STEP_AUTOGRAD_ERR)
    allow_meta = _allow_meta_device()
    _validate_gated_ema_step(
        state,
        x_t,
        p_t,
        reset_flag,
        allow_meta=allow_meta,
        check_contiguous=False,
    )
    B, D = state.shape
    if out is not None:
        _check_cuda_same_device((("state", state), ("out", out)), fn, allow_meta=allow_meta)
        if getattr(out, "_ro", False):
            raise RuntimeError(f"{fn}: out is read-only and cannot be mutated")
        if not out.is_contiguous():
            raise ValueError(f"{fn}: out must be contiguous")
        if out.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError(f"{fn}: out must have dtype float32 or bfloat16, got {out.dtype}")
        if len(out.shape) != 2 or out.shape[0] != B or out.shape[1] != D:
            raise ValueError(f"{fn}: out must have shape {(B, D)}, got {tuple(out.shape)}")

    if not allow_meta:
        _check_no_byte_overlap(
            (("state", state),),
            (("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("x_t", x_t), ("p_t", p_t), ("reset_flag", reset_flag)),
                fn,
            )
            if not _is_exact_same_torch_buffer(out, state):
                _check_no_byte_overlap((("out", out),), (("state", state),), fn)

    xc = x_t.contiguous()
    pc = p_t.contiguous()
    rstc = reset_flag.contiguous() if reset_flag is not None else None
    tgt = str(target or "")

    if not allow_meta:
        _check_no_byte_overlap(
            (("state", state),),
            (("x_t", xc), ("p_t", pc), ("reset_flag", rstc)),
            fn,
        )
        if out is not None:
            _check_no_byte_overlap(
                (("out", out),),
                (("x_t", xc), ("p_t", pc), ("reset_flag", rstc)),
                fn,
            )

    if out is None or (allow_meta and out is state) or (
        not allow_meta and _is_exact_same_torch_buffer(out, state)
    ):
        _ensure_primitive_custom_ops()
        torch.ops.sleek.gated_ema_step(state, xc, pc, rstc, tgt)
        return state if out is None else out

    if not allow_meta:
        from ...algorithms._ema import gated_ema_step as _core_gated_ema_step

        _core_gated_ema_step(
            state,
            xc,
            pc,
            reset_flag=rstc,
            out=out,
            target=tgt or None,
            stream=_resolve_torch_stream(state),
        )
        return out

    _ensure_primitive_custom_ops()
    torch.ops.sleek.gated_ema_step(state, xc, pc, rstc, tgt)
    out.copy_(state if out.dtype == torch.float32 else state.to(out.dtype))
    return out
