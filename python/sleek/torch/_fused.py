# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused Blackwell PyTorch custom_ops: ``rms_norm``, ``add_rms_norm``, ``swiglu``, ``cross_entropy``, ``linear_cross_entropy``."""
from __future__ import annotations

from typing import Any

from ._common import (
    _CACHE_LOCK,
    _assume_const,
    _get_kcache,
    _resolve_torch_stream,
    _torch_dt_name,
    torch,
)

_FUSED_OPS_READY = False


@_assume_const
def _ensure_fused_custom_ops() -> None:
    global _FUSED_OPS_READY
    if _FUSED_OPS_READY:
        return
    with _CACHE_LOCK:
        if _FUSED_OPS_READY:
            return

        from ..autograd._fast_norms import (
            fast_norm_max_ctas,
            get_fast_rmsnorm_bwd_kernels,
            get_fast_xent_bwd_vec4_kernel,
            launch_fast_rmsnorm_bwd,
            launch_fast_xent_bwd_vec4,
            rmsnorm_bwd_mode,
        )
        from ..autograd._gpu_kernels import (
            _make_add_rmsnorm_bwd_fused,
            _make_add_rmsnorm_fwd,
            _make_bf16_gemm,
            _make_colsum_2d,
            _make_rmsnorm_dx,
            _make_rmsnorm_fwd,
            _make_swiglu_bwd,
            _make_swiglu_fwd,
            _make_xent_bwd,
            _make_xent_fwd,
        )
        from ..autograd._linear_xent import (
            chunk_spans,
            get_chunk_xent_kernels,
            run_linear_cross_entropy_bwd,
            run_linear_cross_entropy_fwd,
        )

        # ---- 1. RMSNorm (cached FP32 rstd for backward) ----
        @torch.library.custom_op("sleek::rms_norm_fwd", mutates_args=())
        def _rms_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            m, d = int(x.shape[0]), int(x.shape[1])
            dt_x, dt_w = _torch_dt_name(x.dtype), _torch_dt_name(weight.dtype)
            kc = _get_kcache(target or None)
            fk = _make_rmsnorm_fwd(kc, dt_x, dt_w, dt_x, m, d, float(eps), save_rstd=True)
            y = torch.empty_like(x)
            rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
            fk(x=x, w=weight, y=y, rstd=rstd)
            return y, rstd

        @_rms_fwd.register_fake
        def _rms_fwd_fake(x: torch.Tensor, weight: torch.Tensor, eps: float, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), x.new_empty((x.shape[0],), dtype=torch.float32)

        @torch.library.custom_op("sleek::rms_norm_bwd", mutates_args=())
        def _rms_bwd(
            x: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor,
            eps: float,
            need_dx: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, d = int(x.shape[0]), int(x.shape[1])
            dt_x, dt_w, dt_dy = _torch_dt_name(x.dtype), _torch_dt_name(weight.dtype), _torch_dt_name(dy.dtype)
            dx = torch.empty_like(x) if need_dx else torch.empty((0,), dtype=x.dtype, device=x.device)
            if (
                need_dx
                and need_dw
                and 4 <= d <= 4096
                and (d % 4) == 0
                and dt_x == "bfloat16"
                and dt_w in ("bfloat16", "float32")
                and dt_dy == "bfloat16"
            ):
                gx = fast_norm_max_ctas(m, target=(target or None))
                dw_part = torch.empty((gx, d), dtype=torch.float32, device=x.device)
                dw = torch.empty((d,), dtype=weight.dtype, device=x.device)
                nk_bwd, nk_red = get_fast_rmsnorm_bwd_kernels(
                    target or None, False, dt_w, False, rmsnorm_bwd_mode(d), False
                )
                launch_fast_rmsnorm_bwd(
                    nk_bwd,
                    nk_red,
                    x,
                    weight,
                    dy,
                    rstd,
                    dx,
                    dw_part,
                    dw,
                    m=m,
                    d=d,
                    gx=gx,
                    stream=_resolve_torch_stream(x),
                )
                return dx, dw
            kc = _get_kcache(target or None)
            bk_row = _make_rmsnorm_dx(
                kc,
                dt_x,
                dt_w,
                dt_dy,
                dt_x if need_dx else None,
                m,
                d,
                float(eps),
                need_dg_row=need_dw,
                use_saved_rstd=True,
            )
            if need_dw:
                dg_row = torch.empty((m, d), dtype=torch.float32, device=x.device)
                s_part = torch.empty(((m + 3) // 4, d), dtype=torch.float32, device=x.device)
                dw_f32 = torch.empty((d,), dtype=torch.float32, device=x.device)
                bk_col = _make_colsum_2d(kc, "float32", "float32", m, d)
                if need_dx:
                    bk_row(x=x, w=weight, dy=dy, rstd=rstd, dx=dx, dg_row=dg_row)
                else:
                    bk_row(x=x, dy=dy, rstd=rstd, dg_row=dg_row)
                bk_col(x=dg_row, s=dw_f32, s_part=s_part)
                dw = dw_f32 if weight.dtype == torch.float32 else dw_f32.to(weight.dtype)
            else:
                if need_dx:
                    bk_row(x=x, w=weight, dy=dy, rstd=rstd, dx=dx)
                dw = torch.empty((0,), dtype=weight.dtype, device=x.device)
            return dx, dw

        @_rms_bwd.register_fake
        def _rms_bwd_fake(
            x: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor,
            eps: float,
            need_dx: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            dx = torch.empty_like(x) if need_dx else x.new_empty((0,))
            dw = torch.empty_like(weight) if need_dw else weight.new_empty((0,))
            return dx, dw

        def _rms_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
            x, weight, eps, target = inputs
            _y, rstd = output
            ctx.save_for_backward(x, weight, rstd)
            ctx.eps = float(eps)
            ctx.target = str(target)

        def _rms_backward(ctx: Any, grad_y: torch.Tensor, _grad_rstd: torch.Tensor | None):
            x, weight, rstd = ctx.saved_tensors
            need_dx, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1])
            dx, dw = torch.ops.sleek.rms_norm_bwd(
                x, weight, rstd, grad_y.contiguous(), ctx.eps, need_dx, need_dw, ctx.target
            )
            return (dx if need_dx else None), (dw if need_dw else None), None, None

        _rms_fwd.register_autograd(_rms_backward, setup_context=_rms_setup)

        # ---- 2. Fused Add + RMSNorm (cached rstd + fused residual backward) ----
        @torch.library.custom_op("sleek::add_rms_norm_fwd", mutates_args=())
        def _add_rms_fwd(
            x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, target: str
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m, d = int(x.shape[0]), int(x.shape[1])
            dt_x = _torch_dt_name(x.dtype)
            dt_r = _torch_dt_name(residual.dtype)
            dt_w = _torch_dt_name(weight.dtype)
            kc = _get_kcache(target or None)
            fk = _make_add_rmsnorm_fwd(kc, dt_x, dt_r, dt_w, dt_x, m, d, float(eps), save_rstd=True)
            y = torch.empty_like(x)
            h = torch.empty_like(x)
            rstd = torch.empty((m,), dtype=torch.float32, device=x.device)
            fk(x=x, res=residual, w=weight, y=y, h=h, rstd=rstd)
            return y, h, rstd

        @_add_rms_fwd.register_fake
        def _add_rms_fwd_fake(
            x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float, target: str
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return torch.empty_like(x), torch.empty_like(x), x.new_empty((x.shape[0],), dtype=torch.float32)

        @torch.library.custom_op("sleek::add_rms_norm_bwd", mutates_args=())
        def _add_rms_bwd(
            h: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor | None,
            dh_in: torch.Tensor | None,
            eps: float,
            need_dx: bool,
            need_dres: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            m, d = int(h.shape[0]), int(h.shape[1])
            dt_h, dt_w = _torch_dt_name(h.dtype), _torch_dt_name(weight.dtype)
            need_any_dx = need_dx or need_dres
            if dy is not None and need_any_dx and need_dw and 4 <= d <= 4096 and (d % 4) == 0:
                dt_dy = _torch_dt_name(dy.dtype)
                dt_dhi = _torch_dt_name(dh_in.dtype) if dh_in is not None else "bfloat16"
                if dt_h == "bfloat16" and dt_w in ("bfloat16", "float32") and dt_dy == "bfloat16" and dt_dhi == "bfloat16":
                    has_dhi = dh_in is not None
                    both_out = bool(need_dx and need_dres)
                    gx = fast_norm_max_ctas(m, target=(target or None))
                    dx = torch.empty_like(h)
                    dres = torch.empty_like(h) if both_out else None
                    dw_part = torch.empty((gx, d), dtype=torch.float32, device=h.device)
                    dw = torch.empty((d,), dtype=weight.dtype, device=h.device)
                    nk_bwd, nk_red = get_fast_rmsnorm_bwd_kernels(
                        target or None, has_dhi, dt_w, both_out, rmsnorm_bwd_mode(d), False
                    )
                    launch_fast_rmsnorm_bwd(
                        nk_bwd,
                        nk_red,
                        h,
                        weight,
                        dy,
                        rstd,
                        dx,
                        dw_part,
                        dw,
                        m=m,
                        d=d,
                        gx=gx,
                        dh_in=dh_in,
                        dres=dres,
                        stream=_resolve_torch_stream(h),
                    )
                    if both_out:
                        assert dres is not None
                        return dx, dres, dw
                    if need_dx:
                        return dx, torch.empty((0,), dtype=h.dtype, device=h.device), dw
                    return torch.empty((0,), dtype=h.dtype, device=h.device), dx, dw

            kc = _get_kcache(target or None)
            dx = torch.empty_like(h) if need_any_dx else torch.empty((0,), dtype=h.dtype, device=h.device)
            dw = torch.empty((0,), dtype=weight.dtype, device=h.device)
            if dy is None:
                if need_any_dx and dh_in is not None:
                    dx.copy_(dh_in)
                elif need_any_dx:
                    dx.zero_()
                if need_dw:
                    dw = torch.zeros_like(weight)
            elif dh_in is not None and need_any_dx:
                dt_dy, dt_dhi = _torch_dt_name(dy.dtype), _torch_dt_name(dh_in.dtype)
                bk = _make_add_rmsnorm_bwd_fused(
                    kc,
                    dt_h,
                    dt_w,
                    dt_dy,
                    dt_dhi,
                    dt_h,
                    m,
                    d,
                    float(eps),
                    need_dg_row=need_dw,
                    use_saved_rstd=True,
                )
                if need_dw:
                    dg_row = torch.empty((m, d), dtype=torch.float32, device=h.device)
                    s_part = torch.empty(((m + 3) // 4, d), dtype=torch.float32, device=h.device)
                    dw_f32 = torch.empty((d,), dtype=torch.float32, device=h.device)
                    bk(h=h, w=weight, dy=dy, dh_in=dh_in, rstd=rstd, dx=dx, dg_row=dg_row)
                    _make_colsum_2d(kc, "float32", "float32", m, d)(x=dg_row, s=dw_f32, s_part=s_part)
                    dw = dw_f32 if weight.dtype == torch.float32 else dw_f32.to(weight.dtype)
                else:
                    bk(h=h, w=weight, dy=dy, dh_in=dh_in, rstd=rstd, dx=dx)
            else:
                dt_dy = _torch_dt_name(dy.dtype)
                bk_row = _make_rmsnorm_dx(
                    kc,
                    dt_h,
                    dt_w,
                    dt_dy,
                    dt_h if need_any_dx else None,
                    m,
                    d,
                    float(eps),
                    need_dg_row=need_dw,
                    use_saved_rstd=True,
                )
                if need_dw:
                    dg_row = torch.empty((m, d), dtype=torch.float32, device=h.device)
                    s_part = torch.empty(((m + 3) // 4, d), dtype=torch.float32, device=h.device)
                    dw_f32 = torch.empty((d,), dtype=torch.float32, device=h.device)
                    if need_any_dx:
                        bk_row(x=h, w=weight, dy=dy, rstd=rstd, dx=dx, dg_row=dg_row)
                    else:
                        bk_row(x=h, dy=dy, rstd=rstd, dg_row=dg_row)
                    _make_colsum_2d(kc, "float32", "float32", m, d)(x=dg_row, s=dw_f32, s_part=s_part)
                    dw = dw_f32 if weight.dtype == torch.float32 else dw_f32.to(weight.dtype)
                elif need_any_dx:
                    bk_row(x=h, w=weight, dy=dy, rstd=rstd, dx=dx)
            dres = dx.clone() if (need_dres and need_dx) else (dx if need_dres else torch.empty((0,), dtype=h.dtype, device=h.device))
            out_dx = dx if need_dx else torch.empty((0,), dtype=h.dtype, device=h.device)
            return out_dx, dres, dw

        @_add_rms_bwd.register_fake
        def _add_rms_bwd_fake(
            h: torch.Tensor,
            weight: torch.Tensor,
            rstd: torch.Tensor,
            dy: torch.Tensor | None,
            dh_in: torch.Tensor | None,
            eps: float,
            need_dx: bool,
            need_dres: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            dx = torch.empty_like(h) if need_dx else h.new_empty((0,))
            dr = torch.empty_like(h) if need_dres else h.new_empty((0,))
            dw = torch.empty_like(weight) if need_dw else weight.new_empty((0,))
            return dx, dr, dw

        def _add_rms_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> None:
            _x, _res, weight, eps, target = inputs
            _y, h, rstd = output
            ctx.save_for_backward(h, weight, rstd)
            ctx.eps = float(eps)
            ctx.target = str(target)

        def _add_rms_backward(ctx: Any, grad_y: torch.Tensor | None, grad_h: torch.Tensor | None, _grad_rstd: torch.Tensor | None):
            h, weight, rstd = ctx.saved_tensors
            need_dx, need_dr, need_dw = bool(ctx.needs_input_grad[0]), bool(ctx.needs_input_grad[1]), bool(ctx.needs_input_grad[2])
            gy = grad_y.contiguous() if grad_y is not None else None
            gh = grad_h.contiguous() if grad_h is not None else None
            dx, dr, dw = torch.ops.sleek.add_rms_norm_bwd(
                h, weight, rstd, gy, gh, ctx.eps, need_dx, need_dr, need_dw, ctx.target
            )
            return (dx if need_dx else None), (dr if need_dr else None), (dw if need_dw else None), None, None

        _add_rms_fwd.register_autograd(_add_rms_backward, setup_context=_add_rms_setup)

        # ---- 3. Fused SwiGLU (silu(gate) * up) ----
        @torch.library.custom_op("sleek::swiglu_fwd", mutates_args=())
        def _swiglu_fwd(gate: torch.Tensor, up: torch.Tensor, target: str) -> torch.Tensor:
            m, n = int(gate.shape[0]), int(gate.shape[1])
            dt_g, dt_u = _torch_dt_name(gate.dtype), _torch_dt_name(up.dtype)
            kc = _get_kcache(target or None)
            fk = _make_swiglu_fwd(kc, dt_g, dt_u, dt_g, m, n)
            y = torch.empty_like(gate)
            fk(gate=gate, up=up, y=y)
            return y

        @_swiglu_fwd.register_fake
        def _swiglu_fwd_fake(gate: torch.Tensor, up: torch.Tensor, target: str) -> torch.Tensor:
            return torch.empty_like(gate)

        @torch.library.custom_op("sleek::swiglu_bwd", mutates_args=())
        def _swiglu_bwd(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = int(gate.shape[0]), int(gate.shape[1])
            dt_g, dt_u, dt_dy = _torch_dt_name(gate.dtype), _torch_dt_name(up.dtype), _torch_dt_name(dy.dtype)
            kc = _get_kcache(target or None)
            bk = _make_swiglu_bwd(kc, dt_g, dt_u, dt_dy, dt_g, dt_u, m, n)
            dg = torch.empty_like(gate)
            du = torch.empty_like(up)
            bk(gate=gate, up=up, dy=dy, dg=dg, du=du)
            return dg, du

        @_swiglu_bwd.register_fake
        def _swiglu_bwd_fake(gate: torch.Tensor, up: torch.Tensor, dy: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.empty_like(gate), torch.empty_like(up)

        def _swiglu_setup(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            del output
            gate, up, target = inputs
            ctx.save_for_backward(gate, up)
            ctx.target = str(target)

        def _swiglu_backward(ctx: Any, grad_y: torch.Tensor):
            gate, up = ctx.saved_tensors
            dg, du = torch.ops.sleek.swiglu_bwd(gate, up, grad_y.contiguous(), ctx.target)
            return (dg if ctx.needs_input_grad[0] else None), (du if ctx.needs_input_grad[1] else None), None

        _swiglu_fwd.register_autograd(_swiglu_backward, setup_context=_swiglu_setup)

        # ---- 4. Fused Cross-Entropy (saved-LSE single-pass backward) ----
        @torch.library.custom_op("sleek::xent_fwd", mutates_args=())
        def _xent_fwd(logits: torch.Tensor, targets: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            m, v = int(logits.shape[0]), int(logits.shape[1])
            dt_l, dt_t = _torch_dt_name(logits.dtype), _torch_dt_name(targets.dtype)
            kc = _get_kcache(target or None)
            fk = _make_xent_fwd(kc, dt_l, dt_t, m, v, save_lse=True)
            row_loss = torch.empty((m,), dtype=torch.float32, device=logits.device)
            lse = torch.empty((m,), dtype=torch.float32, device=logits.device)
            fk(logits=logits, targets=targets, row_loss=row_loss, lse=lse)
            return row_loss.mean(), lse

        @_xent_fwd.register_fake
        def _xent_fwd_fake(logits: torch.Tensor, targets: torch.Tensor, target: str) -> tuple[torch.Tensor, torch.Tensor]:
            return logits.new_empty((), dtype=torch.float32), logits.new_empty((logits.shape[0],), dtype=torch.float32)

        @torch.library.custom_op("sleek::xent_bwd", mutates_args=())
        def _xent_bwd(
            logits: torch.Tensor, targets: torch.Tensor, lse: torch.Tensor, d_loss: torch.Tensor, target: str
        ) -> torch.Tensor:
            m, v = int(logits.shape[0]), int(logits.shape[1])
            dt_l, dt_t = _torch_dt_name(logits.dtype), _torch_dt_name(targets.dtype)
            dx = torch.empty_like(logits)
            dl1 = d_loss.reshape(1).to(torch.float32).contiguous()
            if dt_l == "bfloat16" and (v % 4) == 0:
                nk = get_fast_xent_bwd_vec4_kernel(target or None, dt_t, False)
                launch_fast_xent_bwd_vec4(
                    nk,
                    logits,
                    targets,
                    lse,
                    dl1,
                    dx,
                    m=m,
                    v=v,
                    inv_m=1.0 / float(m),
                    stream=_resolve_torch_stream(logits),
                )
                return dx
            kc = _get_kcache(target or None)
            bk = _make_xent_bwd(kc, dt_l, dt_t, dt_l, m, v, use_saved_lse=True)
            bk(logits=logits, targets=targets, lse=lse, d_loss=dl1, inv_m=1.0 / float(m), dx=dx)
            return dx

        @_xent_bwd.register_fake
        def _xent_bwd_fake(
            logits: torch.Tensor, targets: torch.Tensor, lse: torch.Tensor, d_loss: torch.Tensor, target: str
        ) -> torch.Tensor:
            return torch.empty_like(logits)

        def _xent_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[torch.Tensor, torch.Tensor]) -> None:
            logits, targets, target = inputs
            _loss, lse = output
            ctx.save_for_backward(logits, targets, lse)
            ctx.target = str(target)

        def _xent_backward(ctx: Any, grad_loss: torch.Tensor, _grad_lse: torch.Tensor | None):
            logits, targets, lse = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None
            dx = torch.ops.sleek.xent_bwd(logits, targets, lse, grad_loss, ctx.target)
            return dx, None, None

        _xent_fwd.register_autograd(_xent_backward, setup_context=_xent_setup)

        # ---- 5. Fused Chunked Linear Cross-Entropy (delegated to shared runner in _linear_xent) ----
        @torch.library.custom_op("sleek::linear_xent_fwd", mutates_args=())
        def _lce_fwd(
            hidden: torch.Tensor,
            weight: torch.Tensor,
            targets: torch.Tensor,
            chunk_size: int,
            ignore_index: int,
            label_smoothing: float,
            z_loss: float,
            softcap: float,
            valid_vocab: int,
            recompute_logits: bool,
            pdl: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            m, d = int(hidden.shape[0]), int(hidden.shape[1])
            v = int(weight.shape[0])
            vv = int(valid_vocab)
            recomp = bool(recompute_logits)
            use_pdl = bool(pdl)
            bc = min(m, int(chunk_size))
            spans = chunk_spans(m, bc)
            dt_t = _torch_dt_name(targets.dtype)
            kc = _get_kcache(target or None)
            k_fwd = _make_bf16_gemm(kc, "lce_fwd", "bfloat16", "K", "K", bc, v, d, pdl=use_pdl)
            nk_fwd, nk_red, _ = get_chunk_xent_kernels(target or None, dt_t, False)

            buf = torch.empty((bc if recomp else m, v), dtype=torch.bfloat16, device=hidden.device)
            rl = torch.empty((m,), dtype=torch.float32, device=hidden.device)
            val = torch.empty((m,), dtype=torch.float32, device=hidden.device)
            lse = torch.empty((m,), dtype=torch.float32, device=hidden.device)
            loss_out = torch.empty((1,), dtype=torch.float32, device=hidden.device)
            inv_val = torch.empty((1,), dtype=torch.float32, device=hidden.device)

            run_linear_cross_entropy_fwd(
                hidden,
                weight,
                targets,
                buf=buf,
                row_loss=rl,
                valid=val,
                lse=lse,
                loss_out=loss_out,
                inv_valid=inv_val,
                k_fwd_gemm=k_fwd,
                nk_fwd=nk_fwd,
                nk_red=nk_red,
                spans=spans,
                vocab_size=v,
                valid_vocab=vv,
                ignore_index=int(ignore_index),
                label_smoothing=float(label_smoothing),
                z_loss=float(z_loss),
                softcap=float(softcap),
                recompute_logits=recomp,
                stream=_resolve_torch_stream(hidden),
                pdl=use_pdl,
            )
            saved_logits = hidden.new_empty((0, 0), dtype=torch.bfloat16) if recomp else buf
            return loss_out.reshape(()), lse, inv_val, saved_logits

        @_lce_fwd.register_fake
        def _lce_fwd_fake(
            hidden: torch.Tensor,
            weight: torch.Tensor,
            targets: torch.Tensor,
            chunk_size: int,
            ignore_index: int,
            label_smoothing: float,
            z_loss: float,
            softcap: float,
            valid_vocab: int,
            recompute_logits: bool,
            pdl: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            saved_logits = (
                hidden.new_empty((0, 0), dtype=torch.bfloat16)
                if recompute_logits
                else hidden.new_empty((hidden.shape[0], weight.shape[0]), dtype=torch.bfloat16)
            )
            return (
                hidden.new_empty((), dtype=torch.float32),
                hidden.new_empty((hidden.shape[0],), dtype=torch.float32),
                hidden.new_empty((1,), dtype=torch.float32),
                saved_logits,
            )

        @torch.library.custom_op("sleek::linear_xent_bwd", mutates_args=("saved_logits",))
        def _lce_bwd(
            hidden: torch.Tensor,
            weight: torch.Tensor,
            targets: torch.Tensor,
            lse: torch.Tensor,
            inv_valid: torch.Tensor,
            saved_logits: torch.Tensor,
            d_loss: torch.Tensor,
            chunk_size: int,
            ignore_index: int,
            label_smoothing: float,
            z_loss: float,
            softcap: float,
            valid_vocab: int,
            recompute_logits: bool,
            pdl: bool,
            need_dh: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, d = int(hidden.shape[0]), int(hidden.shape[1])
            v = int(weight.shape[0])
            vv = int(valid_vocab)
            recomp = bool(recompute_logits)
            use_pdl = bool(pdl)
            bc = min(m, int(chunk_size))
            spans = chunk_spans(m, bc)
            dt_t = _torch_dt_name(targets.dtype)
            kc = _get_kcache(target or None)
            k_fwd = _make_bf16_gemm(kc, "lce_fwd", "bfloat16", "K", "K", bc, v, d, pdl=use_pdl) if recomp else None
            k_dh = _make_bf16_gemm(kc, "lce_dh", "bfloat16", "K", "N", bc, d, v, pdl=use_pdl) if need_dh else None
            k_dw = (
                _make_bf16_gemm(kc, "lce_dw", "bfloat16", "M", "N", v, d, bc, accum=False, pdl=use_pdl)
                if need_dw
                else None
            )
            k_dw_acc = (
                _make_bf16_gemm(kc, "lce_dw", "bfloat16", "M", "N", v, d, bc, accum=True, pdl=use_pdl)
                if (need_dw and len(spans) > 1)
                else None
            )
            _, _, nk_bwd = get_chunk_xent_kernels(target or None, dt_t, False)

            buf = torch.empty((bc, v), dtype=torch.bfloat16, device=hidden.device) if recomp else saved_logits
            dh = torch.empty_like(hidden) if need_dh else hidden.new_empty((0,))
            dw = torch.empty_like(weight) if need_dw else weight.new_empty((0,))
            dl1 = d_loss.reshape(1).to(torch.float32).contiguous()

            run_linear_cross_entropy_bwd(
                hidden,
                weight,
                targets,
                buf=buf,
                lse=lse,
                inv_valid=inv_valid,
                d_loss=dl1,
                d_hidden=(dh if need_dh else None),
                d_weight=(dw if need_dw else None),
                k_fwd_gemm=k_fwd,
                nk_bwd=nk_bwd,
                k_dh=k_dh,
                k_dw=k_dw,
                k_dw_acc=k_dw_acc,
                spans=spans,
                vocab_size=v,
                valid_vocab=vv,
                ignore_index=int(ignore_index),
                label_smoothing=float(label_smoothing),
                z_loss=float(z_loss),
                softcap=float(softcap),
                recompute_logits=recomp,
                stream=_resolve_torch_stream(hidden),
                pdl=use_pdl,
            )
            return dh, dw

        @_lce_bwd.register_fake
        def _lce_bwd_fake(
            hidden: torch.Tensor,
            weight: torch.Tensor,
            targets: torch.Tensor,
            lse: torch.Tensor,
            inv_valid: torch.Tensor,
            saved_logits: torch.Tensor,
            d_loss: torch.Tensor,
            chunk_size: int,
            ignore_index: int,
            label_smoothing: float,
            z_loss: float,
            softcap: float,
            valid_vocab: int,
            recompute_logits: bool,
            pdl: bool,
            need_dh: bool,
            need_dw: bool,
            target: str,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return (
                torch.empty_like(hidden) if need_dh else hidden.new_empty((0,)),
                torch.empty_like(weight) if need_dw else weight.new_empty((0,)),
            )

        def _lce_setup(
            ctx: Any,
            inputs: tuple[Any, ...],
            output: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ) -> None:
            hidden, weight, targets, bc, ign, ls, zl, sc, vv, recomp, use_pdl, target = inputs
            _loss, lse, inv_val, saved_logits = output
            ctx.save_for_backward(hidden, weight, targets, lse, inv_val, saved_logits)
            ctx.meta = (int(bc), int(ign), float(ls), float(zl), float(sc), int(vv), bool(recomp), bool(use_pdl), str(target))

        def _lce_backward(
            ctx: Any,
            grad_loss: torch.Tensor,
            _g_lse: torch.Tensor | None,
            _g_iv: torch.Tensor | None,
            _g_logits: torch.Tensor | None,
        ):
            hidden, weight, targets, lse, inv_val, saved_logits = ctx.saved_tensors
            need_dh = bool(ctx.needs_input_grad[0])
            need_dw = bool(ctx.needs_input_grad[1])
            if not (need_dh or need_dw):
                return (None,) * 12
            bc, ign, ls, zl, sc, vv, recomp, use_pdl, tgt = ctx.meta
            dh, dw = torch.ops.sleek.linear_xent_bwd(
                hidden,
                weight,
                targets,
                lse,
                inv_val,
                saved_logits,
                grad_loss,
                bc,
                ign,
                ls,
                zl,
                sc,
                vv,
                recomp,
                use_pdl,
                need_dh,
                need_dw,
                tgt,
            )
            return (dh if need_dh else None, dw if need_dw else None, None, None, None, None, None, None, None, None, None, None)

        _lce_fwd.register_autograd(_lce_backward, setup_context=_lce_setup)
        _FUSED_OPS_READY = True


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    target: str | None = None,
) -> torch.Tensor:
    """Fused Blackwell RMSNorm on ``[..., D]`` CUDA tensors with cached FP32 ``rstd`` backward & ``torch.compile`` support."""
    if len(x.shape) < 2 or len(weight.shape) != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(f"sleek.torch.rms_norm expects x:[..., D] and weight:[D], got {tuple(x.shape)} and {tuple(weight.shape)}")
    _ensure_fused_custom_ops()
    orig_shape = x.shape
    x2 = x.contiguous().reshape((-1, x.shape[-1]))
    y2, _ = torch.ops.sleek.rms_norm_fwd(x2, weight.contiguous(), float(eps), str(target or ""))
    return y2.reshape(orig_shape)


def add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-5,
    target: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Blackwell residual-add + RMSNorm returning ``(y, h)`` with cached ``rstd`` and fused residual backward."""
    if x.shape != residual.shape or len(x.shape) < 2 or len(weight.shape) != 1 or x.shape[-1] != weight.shape[0]:
        raise ValueError(
            f"sleek.torch.add_rms_norm expects matching x/residual:[..., D] and weight:[D], "
            f"got {tuple(x.shape)}, {tuple(residual.shape)}, {tuple(weight.shape)}"
        )
    if x.dtype != residual.dtype:
        raise TypeError(f"sleek.torch.add_rms_norm requires matching dtypes for x ({x.dtype}) and residual ({residual.dtype})")
    _ensure_fused_custom_ops()
    orig_shape = x.shape
    x2 = x.contiguous().reshape((-1, x.shape[-1]))
    r2 = residual.contiguous().reshape((-1, residual.shape[-1]))
    y2, h2, _ = torch.ops.sleek.add_rms_norm_fwd(x2, r2, weight.contiguous(), float(eps), str(target or ""))
    return y2.reshape(orig_shape), h2.reshape(orig_shape)


def swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    target: str | None = None,
) -> torch.Tensor:
    """Fused Blackwell SwiGLU ``silu(gate) * up`` with single-kernel ``(dgate, dup)`` backward & ``torch.compile`` support."""
    if gate.shape != up.shape or len(gate.shape) < 1:
        raise ValueError(f"sleek.torch.swiglu expects matching non-scalar shapes, got {tuple(gate.shape)} and {tuple(up.shape)}")
    if gate.dtype != up.dtype:
        raise TypeError(f"sleek.torch.swiglu requires matching dtypes for gate ({gate.dtype}) and up ({up.dtype})")
    _ensure_fused_custom_ops()
    orig_shape = gate.shape
    d = gate.shape[-1]
    g2 = gate.contiguous().reshape((-1, d))
    u2 = up.contiguous().reshape((-1, d))
    y2 = torch.ops.sleek.swiglu_fwd(g2, u2, str(target or ""))
    return y2.reshape(orig_shape)


def cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    target: str | None = None,
) -> torch.Tensor:
    """Fused Blackwell mean cross-entropy from raw unnormalized logits ``[M, V]`` & ``targets:[M]`` (saved-LSE backward).

    Refuses tensors produced directly by ``softmax`` / ``log_softmax`` / ``sigmoid`` to prevent the
    silent double-softmax convergence bug.
    """
    if len(logits.shape) != 2 or len(targets.shape) != 1 or logits.shape[0] != targets.shape[0]:
        raise ValueError(
            f"sleek.torch.cross_entropy expects logits:[M, V] and targets:[M], "
            f"got {tuple(logits.shape)} and {tuple(targets.shape)}"
        )
    if not torch.compiler.is_compiling():
        gfn = getattr(logits, "grad_fn", None)
        if gfn is not None:
            gname = type(gfn).__name__.lower()
            if "softmax" in gname or "sigmoid" in gname:
                raise ValueError(
                    f"sleek.torch.cross_entropy expects raw unnormalized logits, not probabilities "
                    f"from {type(gfn).__name__}; pass raw logits directly"
                )
    _ensure_fused_custom_ops()
    loss, _ = torch.ops.sleek.xent_fwd(logits.contiguous(), targets.contiguous(), str(target or ""))
    return loss


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    chunk_size: int | str = "auto",
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
    z_loss: float = 0.0,
    softcap: float = 0.0,
    valid_vocab: int | None = None,
    recompute_logits: bool = True,
    pdl: bool = False,
    target: str | None = None,
) -> torch.Tensor:
    """Fused chunked Linear + Cross-Entropy without materializing ``[M, V]`` logits or ``d_logits``.

    Supports ``loss.backward()`` and ``torch.compile(fullgraph=True)`` on BF16 CUDA tensors,
    including ``ignore_index``, ``label_smoothing``, PaLM ``z_loss``, Gemma/Grok ``softcap``,
    padded vocabularies (``valid_vocab``), saved-logits backward (``recompute_logits=False``),
    and Blackwell PDL (``pdl=True``).
    """
    from ..autograd._linear_xent import choose_chunk_size

    if len(hidden.shape) != 2 or len(weight.shape) != 2 or len(targets.shape) != 1:
        raise ValueError(
            f"sleek.torch.linear_cross_entropy expects hidden:[M, D], weight:[V, D], targets:[M], "
            f"got {tuple(hidden.shape)}, {tuple(weight.shape)}, {tuple(targets.shape)}"
        )
    if hidden.shape[1] != weight.shape[1] or hidden.shape[0] != targets.shape[0]:
        raise ValueError(
            f"sleek.torch.linear_cross_entropy shape mismatch: hidden={tuple(hidden.shape)}, "
            f"weight={tuple(weight.shape)}, targets={tuple(targets.shape)}"
        )
    if hidden.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise TypeError(
            f"sleek.torch.linear_cross_entropy expects bfloat16 hidden/weight, got {hidden.dtype}, {weight.dtype}"
        )
    v = int(weight.shape[0])
    if valid_vocab is not None:
        if isinstance(valid_vocab, bool) or not isinstance(valid_vocab, int):
            raise TypeError(
                f"sleek.torch.linear_cross_entropy: valid_vocab must be an int or None, got {type(valid_vocab).__name__}"
            )
        vv = int(valid_vocab)
        if vv <= 0 or vv > v:
            raise ValueError(f"sleek.torch.linear_cross_entropy: valid_vocab ({vv}) must be in [1, {v}]")
    else:
        vv = v
    need_bwd = torch.is_grad_enabled() and (bool(hidden.requires_grad) or bool(weight.requires_grad))
    eff_recomp = True if not need_bwd else bool(recompute_logits)
    bc = choose_chunk_size(int(hidden.shape[0]), v, chunk_size)
    _ensure_fused_custom_ops()
    loss, _, _, _ = torch.ops.sleek.linear_xent_fwd(
        hidden.contiguous(),
        weight.contiguous(),
        targets.contiguous(),
        int(bc),
        int(ignore_index),
        float(label_smoothing),
        float(z_loss),
        float(softcap),
        int(vv),
        eff_recomp,
        bool(pdl),
        str(target or ""),
    )
    return loss


__all__ = [
    "rms_norm",
    "add_rms_norm",
    "swiglu",
    "cross_entropy",
    "linear_cross_entropy",
]
