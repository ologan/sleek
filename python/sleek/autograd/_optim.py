# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static-arena, 100% CUDA-Graph-capturable Blackwell ``AdamW`` optimizer with fused global grad-norm clipping."""
# NOTE: Omit `from __future__ import annotations` so Sleek `@kernel` decorators see live tensor-type annotations.
import math
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

from .. import _cpu_budget
from .._compile import compile as _sleek_compile
from .._dtype import bf16_u16_to_f32, f32_to_bf16_u16
from ..arena import Arena, Layout
from ..ptx import resolve_target, supports_pdl
from ..quant import lowbias32_np, sr_f32_to_bf16_u16_np
from ._checkpoint import load_checkpoint, save_checkpoint
from ._cute_optim import (
    precompile_optim_aot_batch,
    spec_adamw_bf16_sr_aot,
    spec_grad_scaler_tick_aot,
    spec_mt_adamw_aot,
    spec_mt_grad_sumsq_s1_aot,
    spec_mt_grad_sumsq_s2_aot,
    spec_seed_loss_scale_aot,
    spec_tick_u32_aot,
)
from ._optim_base import (
    StaticArenaOptimizer,
    _dsl_type,
    _estimate_scalar_and_clip_bytes,
    _get_or_compile_optim_kernel,
    _make_accum_scalar_kernel,
    _make_row_sumsq_kernel,
    _make_sum_1d_kernel,
    _optim_target_key,
    _to_2d,
    compile_mt_grad_sumsq_s1_cubin,
    compile_mt_grad_sumsq_s2_cubin,
)
from ._optim_mt_ptx import (
    MT_ADAMW_DESC_BYTES,
    MT_ADAMW_GRAD_DTYPES,
    can_use_mt_adamw_entry,
    compile_mt_adamw_cubin,
    mt_adamw_mode_for,
    pack_mt_adamw_descriptors,
    prepare_mt_adamw_launch,
    upload_mt_adamw_descriptors,
)
from ._sr_ptx import (
    compile_adamw_bf16_sr_cubin,
    compile_tick_u32_cubin,
    prepare_adamw_bf16_sr_launch,
)


def _needs_narrow(cols: int, *dtypes: str) -> bool:
    """Return True if ``cols`` is not 16-byte aligned for all listed dtypes (8 for BF16/FP16, 4 for FP32)."""
    align = 8 if any(dt in ("bfloat16", "float16") for dt in dtypes) else 4
    return (int(cols) % align) != 0


def _make_tick_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    with_clip: bool,
    target: str | None,
    allow_spill: bool,
    enable_pdl: bool = True,
):
    """1-element GPU kernel advancing ``(b1^t, b2^t)``, ``(inv_bc1, inv_bc2)``, and optional global clip scale."""
    use_pdl = bool(enable_pdl) and supports_pdl(_optim_target_key(target) or "")
    key = ("adamw_tick", with_clip, use_pdl)

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        R, C = dims(R=1, C=1)
        tick_pin = {"elems_per_thread": 1, "pdl": True} if use_pdl else {"elems_per_thread": 1}

        if with_clip:

            @kernel(
                name="ag_adamw_tick_clip",
                inplace={"b1p_out": "b1p", "b2p_out": "b2p"},
                pins=[(tick_pin, "1-elem scalar tick+clip")],
            )
            def fn(
                b1p: F32[R, C],
                b2p: F32[R, C],
                total_sq: F32[R, C],
                b1: F32.scalar,
                b2: F32.scalar,
                max_norm: F32.scalar,
            ):
                nb1 = f32(b1p) * b1
                nb2 = f32(b2p) * b2
                ib1 = 1.0 / (1.0 - nb1)
                ib2 = 1.0 / (1.0 - nb2)
                gn = ex.sqrt(f32(total_sq))
                cs = ex.where(gn > max_norm, max_norm / (gn + 1e-6), 1.0)
                return {
                    "b1p_out": F32(nb1),
                    "b2p_out": F32(nb2),
                    "inv_bc1": F32(ib1),
                    "inv_bc2": F32(ib2),
                    "grad_norm": F32(gn),
                    "clip_scale": F32(cs),
                }

        else:

            @kernel(
                name="ag_adamw_tick",
                inplace={"b1p_out": "b1p", "b2p_out": "b2p"},
                pins=[(tick_pin, "1-elem scalar tick")],
            )
            def fn(b1p: F32[R, C], b2p: F32[R, C], b1: F32.scalar, b2: F32.scalar):
                nb1 = f32(b1p) * b1
                nb2 = f32(b2p) * b2
                ib1 = 1.0 / (1.0 - nb1)
                ib2 = 1.0 / (1.0 - nb2)
                return {"b1p_out": F32(nb1), "b2p_out": F32(nb2), "inv_bc1": F32(ib1), "inv_bc2": F32(ib2)}

        return _sleek_compile(fn, target=target, allow_spill=allow_spill)

    return _get_or_compile_optim_kernel(cache, key, target=target, allow_spill=allow_spill, build_fn=_build)


class _AdamWKernelProxy:
    """Thin proxy over compiled AdamW ``CompiledKernel`` defaulting ``lr_scale=1.0`` when omitted."""

    __slots__ = ("_kernel",)

    def __init__(self, compiled_kernel: Any) -> None:
        self._kernel = compiled_kernel

    def prepare(self, raster: str = "N", **tensors: Any):
        if "lr_scale" not in tensors:
            tensors["lr_scale"] = 1.0
        return self._kernel.prepare(raster, **tensors)

    def __call__(self, raster: str = "N", *, stream: int | None = None, **tensors: Any) -> None:
        if "lr_scale" not in tensors:
            tensors["lr_scale"] = 1.0
        self._kernel(raster, stream=stream, **tensors)

    def __getattr__(self, item: str) -> Any:
        return getattr(self._kernel, item)

    def __repr__(self) -> str:
        return repr(self._kernel)


def _make_adamw_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    dt_p: str,
    dt_g: str,
    has_master: bool,
    narrow: bool,
    target: str | None,
    allow_spill: bool,
    enable_pdl: bool = True,
    with_found_inf: bool = False,
):
    use_pdl = bool(enable_pdl) and supports_pdl(_optim_target_key(target) or "")
    key = (
        ("adamw_dev_clip", dt_p, dt_g, has_master, narrow, use_pdl, True)
        if with_found_inf
        else ("adamw_dev_clip", dt_p, dt_g, has_master, narrow, use_pdl)
    )

    def _build():
        from ..dsl import F32, I32, dims, dt, ex, f32, kernel, round_to

        M, N = dims(M=1, N=4 if not narrow else 1)
        TP = _dsl_type(dt_p)
        TG = _dsl_type(dt_g)
        pin_dict: dict[str, Any] = {}
        if narrow:
            pin_dict["elems_per_thread"] = 1
        if use_pdl:
            pin_dict["pdl"] = True
        pins = [(pin_dict, "narrow/PDL adamw")] if pin_dict else ()
        sfx = f"{dt_p}_{dt_g}{'_m' if has_master else ''}{'_finf' if with_found_inf else ''}{'_s1' if narrow else ''}"

        if has_master and with_found_inf:

            @kernel(
                name=f"ag_adamw_devc_{sfx}",
                inplace={"w_out": "w", "m_out": "m", "v_out": "v"},
                pins=pins,
            )
            def fn(
                w: F32[M, N],
                g: TG[M, N],
                m: F32[M, N],
                v: F32[M, N],
                lr: F32.device_scalar,
                inv_bc1: F32.device_scalar,
                inv_bc2: F32.device_scalar,
                clip_scale: F32.device_scalar,
                found_inf: I32.device_scalar,
                lr_scale: F32.scalar,
                wd: F32.scalar,
                b1: F32.scalar,
                b2: F32.scalar,
                eps: F32.scalar,
            ):
                wv = f32(w)
                finf_t = ex.where(wv == wv, f32(found_inf), f32(found_inf))
                skip = finf_t != 0.0
                m_old = f32(m)
                v_old = f32(v)
                gv = f32(g) * clip_scale
                mv = b1 * m_old + (1.0 - b1) * gv
                vv = b2 * v_old + (1.0 - b2) * (gv * gv)
                m_hat = mv * inv_bc1
                v_hat = vv * inv_bc2
                lr_eff = lr * lr_scale
                w_cand = wv * (1.0 - lr_eff * wd) - lr_eff * (m_hat / (ex.sqrt(v_hat) + eps))
                w_new = ex.where(skip, wv, w_cand)
                mv_out = ex.where(skip, m_old, mv)
                vv_out = ex.where(skip, v_old, vv)
                if dt_p == "bfloat16":
                    p_new = TP(round_to(w_new, dt.bf16))
                elif dt_p == "float16":
                    p_new = TP(round_to(w_new, dt.f16))
                else:
                    p_new = TP(w_new)
                return {"p_out": p_new, "w_out": F32(w_new), "m_out": F32(mv_out), "v_out": F32(vv_out)}

        elif has_master:

            @kernel(
                name=f"ag_adamw_devc_{sfx}",
                inplace={"w_out": "w", "m_out": "m", "v_out": "v"},
                pins=pins,
            )
            def fn(
                w: F32[M, N],
                g: TG[M, N],
                m: F32[M, N],
                v: F32[M, N],
                lr: F32.device_scalar,
                inv_bc1: F32.device_scalar,
                inv_bc2: F32.device_scalar,
                clip_scale: F32.device_scalar,
                lr_scale: F32.scalar,
                wd: F32.scalar,
                b1: F32.scalar,
                b2: F32.scalar,
                eps: F32.scalar,
            ):
                wv = f32(w)
                gv = f32(g) * clip_scale
                mv = b1 * f32(m) + (1.0 - b1) * gv
                vv = b2 * f32(v) + (1.0 - b2) * (gv * gv)
                m_hat = mv * inv_bc1
                v_hat = vv * inv_bc2
                lr_eff = lr * lr_scale
                w_new = wv * (1.0 - lr_eff * wd) - lr_eff * (m_hat / (ex.sqrt(v_hat) + eps))
                if dt_p == "bfloat16":
                    p_new = TP(round_to(w_new, dt.bf16))
                elif dt_p == "float16":
                    p_new = TP(round_to(w_new, dt.f16))
                else:
                    p_new = TP(w_new)
                return {"p_out": p_new, "w_out": F32(w_new), "m_out": F32(mv), "v_out": F32(vv)}

        elif with_found_inf:

            @kernel(
                name=f"ag_adamw_devc_{sfx}",
                inplace={"p_out": "p", "m_out": "m", "v_out": "v"},
                pins=pins,
            )
            def fn(
                p: TP[M, N],
                g: TG[M, N],
                m: F32[M, N],
                v: F32[M, N],
                lr: F32.device_scalar,
                inv_bc1: F32.device_scalar,
                inv_bc2: F32.device_scalar,
                clip_scale: F32.device_scalar,
                found_inf: I32.device_scalar,
                lr_scale: F32.scalar,
                wd: F32.scalar,
                b1: F32.scalar,
                b2: F32.scalar,
                eps: F32.scalar,
            ):
                pv = f32(p)
                finf_t = ex.where(pv == pv, f32(found_inf), f32(found_inf))
                skip = finf_t != 0.0
                m_old = f32(m)
                v_old = f32(v)
                gv = f32(g) * clip_scale
                mv = b1 * m_old + (1.0 - b1) * gv
                vv = b2 * v_old + (1.0 - b2) * (gv * gv)
                m_hat = mv * inv_bc1
                v_hat = vv * inv_bc2
                lr_eff = lr * lr_scale
                p_cand = pv * (1.0 - lr_eff * wd) - lr_eff * (m_hat / (ex.sqrt(v_hat) + eps))
                p_new = ex.where(skip, pv, p_cand)
                mv_out = ex.where(skip, m_old, mv)
                vv_out = ex.where(skip, v_old, vv)
                if dt_p == "bfloat16":
                    p_out = TP(round_to(p_new, dt.bf16))
                elif dt_p == "float16":
                    p_out = TP(round_to(p_new, dt.f16))
                else:
                    p_out = TP(p_new)
                return {"p_out": p_out, "m_out": F32(mv_out), "v_out": F32(vv_out)}

        else:

            @kernel(
                name=f"ag_adamw_devc_{sfx}",
                inplace={"p_out": "p", "m_out": "m", "v_out": "v"},
                pins=pins,
            )
            def fn(
                p: TP[M, N],
                g: TG[M, N],
                m: F32[M, N],
                v: F32[M, N],
                lr: F32.device_scalar,
                inv_bc1: F32.device_scalar,
                inv_bc2: F32.device_scalar,
                clip_scale: F32.device_scalar,
                lr_scale: F32.scalar,
                wd: F32.scalar,
                b1: F32.scalar,
                b2: F32.scalar,
                eps: F32.scalar,
            ):
                pv = f32(p)
                gv = f32(g) * clip_scale
                mv = b1 * f32(m) + (1.0 - b1) * gv
                vv = b2 * f32(v) + (1.0 - b2) * (gv * gv)
                m_hat = mv * inv_bc1
                v_hat = vv * inv_bc2
                lr_eff = lr * lr_scale
                p_new = pv * (1.0 - lr_eff * wd) - lr_eff * (m_hat / (ex.sqrt(v_hat) + eps))
                if dt_p == "bfloat16":
                    p_out = TP(round_to(p_new, dt.bf16))
                elif dt_p == "float16":
                    p_out = TP(round_to(p_new, dt.f16))
                else:
                    p_out = TP(p_new)
                return {"p_out": p_out, "m_out": F32(mv), "v_out": F32(vv)}

        return _AdamWKernelProxy(_sleek_compile(fn, target=target, allow_spill=allow_spill))

    return _get_or_compile_optim_kernel(cache, key, target=target, allow_spill=allow_spill, build_fn=_build)


def _make_cast_to_f32_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    dt_in: str,
    narrow: bool,
    target: str | None,
    allow_spill: bool,
):
    key = ("cast_f32", dt_in, narrow)

    def _build():
        from ..dsl import F32, dims, f32, kernel

        M, N = dims(M=1, N=4 if not narrow else 1)
        TI = _dsl_type(dt_in)
        pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_init_master_{dt_in}{'_s1' if narrow else ''}", pins=pins)
        def fn(x: TI[M, N]):
            return {"y": F32(f32(x))}

        return _sleek_compile(fn, target=target, allow_spill=allow_spill)

    return _get_or_compile_optim_kernel(cache, key, target=target, allow_spill=allow_spill, build_fn=_build)


class AdamW(StaticArenaOptimizer):
    """Static-arena, 100% CUDA-Graph-capturable decoupled AdamW optimizer with optional fused global grad-norm clipping.

    Allocates first-moment ``m``, second-moment ``v``, optional FP32 ``master`` weights, and 16-byte-aligned
    device-side scalar state ``(lr, b1^t, b2^t, inv_bc1, inv_bc2, grad_norm, clip_scale)`` in static
    ``sleek.arena.Arena`` buffers. When ``max_grad_norm`` is set, computes the global L2 gradient norm
    completely on GPU and fuses ``g * clip_scale`` inside the AdamW update kernel with zero extra gradient
    passes, zero host syncs, and full ``CUDAGraph`` capture compatibility.
    """

    def __init__(
        self,
        params: dict[str, Any],
        *,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        param_lr_scales: Mapping[str, float] | None = None,
        param_wd_scales: Mapping[str, float] | None = None,
        max_grad_norm: float | None = None,
        master_weights: bool = True,
        stochastic_rounding: bool = False,
        seed: int = 0,
        use_hw_cvt_rs: bool | None = None,
        target: str | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
        enable_pdl: bool = True,
    ) -> None:
        import sleek

        self._init_base(
            params,
            name="AdamW",
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            param_lr_scales=param_lr_scales,
            param_wd_scales=param_wd_scales,
            max_grad_norm=max_grad_norm,
            seed=seed,
            use_hw_cvt_rs=use_hw_cvt_rs,
            allow_spill=allow_spill,
            locality_domain=locality_domain,
            enable_pdl=enable_pdl,
        )
        self.master_weights = bool(master_weights)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.target = target
        self._mt_desc_bufs: list[tuple[Any, Any]] = []
        self._mt_bucket_keys: tuple[tuple[str, str], ...] = ()
        self._mt_uses_fused: bool = False

        if self.is_numpy:
            self._np_m = {k: np.zeros(v.shape, dtype=np.float64) for k, v in self.params.items()}
            self._np_v = {k: np.zeros(v.shape, dtype=np.float64) for k, v in self.params.items()}
            if self.master_weights:
                self._np_master = {
                    k: (bf16_u16_to_f32(v).astype(np.float64) if v.dtype == np.uint16 else np.asarray(v, dtype=np.float64).copy())
                    for k, v in self.params.items()
                }
            else:
                self._np_master = {}
            self.arena = None
            self._has_master = self.master_weights
            n_copies = 3 if self.master_weights else 2
            self.state_bytes = sum(int(v.size) * 8 * n_copies for v in self.params.values())
            return

        # Allocate m, v (and optional FP32 master weights) in one static contiguous Arena
        layout_items = [(k, tuple(int(d) for d in v.shape)) for k, v in self.params.items()]
        self.layout = Layout([("params", layout_items)], align=16)
        need_master = self.master_weights and any(str(v.dtype.name) != "float32" for v in self.params.values())
        roles = {"m": sleek.float32, "v": sleek.float32}
        if need_master:
            roles["master"] = sleek.float32
        self.arena = Arena(self.layout, roles, device="cuda", locality_domain=self.locality_domain)
        self.arena.storage("m").fill_(0.0)
        self.arena.storage("v").fill_(0.0)
        self._has_master = need_master

        use_u32_tick = (
            self.stochastic_rounding
            and (not self._has_master)
            and any(str(v.dtype.name) == "bfloat16" for v in self.params.values())
        )
        self._init_gpu_scalars(alloc_step_u32=use_u32_tick)

        self.state_bytes = self.estimate_state_bytes(
            {k: (tuple(int(d) for d in v.shape), str(v.dtype.name)) for k, v in self.params.items()},
            master_weights=self.master_weights,
            max_grad_norm=self.max_grad_norm,
            stochastic_rounding=self.stochastic_rounding,
        )

        if need_master:
            for nm, p in self.params.items():
                p2 = _to_2d(p)
                m2 = _to_2d(self.arena.view("master", nm))
                dt_p = str(p.dtype.name)
                if dt_p == "float32":
                    m2.copy_(p2)
                else:
                    narrow = _needs_narrow(int(p2.shape[1]), dt_p)
                    ck = _make_cast_to_f32_kernel(
                        self._kernels,
                        dt_in=dt_p,
                        narrow=narrow,
                        target=self.target,
                        allow_spill=self.allow_spill,
                    )
                    ck(x=p2, y=m2)

    @property
    def supports_fused_grad_scale(self) -> bool:
        """``AdamW`` unconditionally applies ``_s_clip_scale`` and supports tick-folded gradient scaling."""
        return True

    def bind_grad_scaler(self, scaler: Any) -> None:
        """Bind (or detach) a :class:`GradScaler` and keep ``state_bytes`` synchronized."""
        super().bind_grad_scaler(scaler)
        if not self.is_numpy:
            self.state_bytes = self.estimate_state_bytes(
                {k: (tuple(int(d) for d in v.shape), str(v.dtype.name)) for k, v in self.params.items()},
                master_weights=self.master_weights,
                max_grad_norm=self.max_grad_norm,
                stochastic_rounding=self.stochastic_rounding,
                has_grad_scaler=self._has_active_grad_scaler(),
            )

    def reset_state(self) -> None:
        """Zero ``m``/``v`` moments, resync FP32 master weights from ``self.params``, and reset step counters in-place."""
        self.reset_step_state()
        if self.is_numpy:
            for nm, p in self.params.items():
                self._np_m[nm].fill(0.0)
                self._np_v[nm].fill(0.0)
                if self.master_weights and nm in self._np_master:
                    self._np_master[nm][...] = (
                        bf16_u16_to_f32(p).astype(np.float64) if p.dtype == np.uint16 else np.asarray(p, dtype=np.float64)
                    )
            return

        self.arena.storage("m").fill_(0.0)
        self.arena.storage("v").fill_(0.0)
        if self._has_master:
            for nm, p in self.params.items():
                p2 = _to_2d(p)
                m2 = _to_2d(self.arena.view("master", nm))
                dt_p = str(p.dtype.name)
                if dt_p == "float32":
                    m2.copy_(p2)
                else:
                    narrow = _needs_narrow(int(p2.shape[1]), dt_p)
                    ck = _make_cast_to_f32_kernel(
                        self._kernels,
                        dt_in=dt_p,
                        narrow=narrow,
                        target=self.target,
                        allow_spill=self.allow_spill,
                    )
                    ck(x=p2, y=m2)

    def _resolve_sr_target(self) -> str:
        prefer_arch = (self.target is None) and (self.use_hw_cvt_rs is not False)
        return str(resolve_target(self.target, prefer_arch_specific=prefer_arch))

    @staticmethod
    def estimate_state_bytes(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        master_weights: bool = True,
        max_grad_norm: float | None = None,
        stochastic_rounding: bool = False,
        has_grad_scaler: bool = False,
    ) -> int:
        """Compute exact GPU optimizer state bytes (``m``, ``v``, optional FP32 ``master``, scalars, clip scratch)."""
        layout_items = [(k, tuple(int(d) for d in sh)) for k, (sh, _dt) in param_specs.items()]
        layout = Layout([("params", layout_items)], align=16)
        need_master = bool(master_weights) and any(str(dt) != "float32" for _sh, dt in param_specs.values())
        n_roles = 3 if need_master else 2
        has_u32 = bool(stochastic_rounding) and (not need_master) and any(str(dt) == "bfloat16" for _sh, dt in param_specs.values())
        sc_bytes = _estimate_scalar_and_clip_bytes(
            param_specs,
            max_grad_norm=max_grad_norm,
            has_step_u32=has_u32,
            has_grad_scaler=bool(has_grad_scaler),
        )
        n_mt = sum(
            1
            for _sh, dt in param_specs.values()
            if mt_adamw_mode_for(str(dt), need_master and str(dt) != "float32", bool(stochastic_rounding)) is not None
        )
        mt_desc_bytes = n_mt * (MT_ADAMW_DESC_BYTES + 4)
        return int(layout.total) * 4 * n_roles + sc_bytes + mt_desc_bytes

    def explain(self) -> str:
        """Pure-CPU summary of optimizer state memory, layout, and hyperparameters."""
        clip_s = f", max_grad_norm={self.max_grad_norm:g}" if self.max_grad_norm is not None else ""
        sr_s = f", stochastic_rounding={self.stochastic_rounding}" if self.stochastic_rounding else ""
        grp_s = self._param_groups_explain_suffix()
        return (
            f"AdamW(params={len(self.param_names)}, lr={self.lr:g}, betas=({self.beta1:g}, {self.beta2:g}), "
            f"wd={self.weight_decay:g}, eps={self.eps:g}{clip_s}, master_weights={self.master_weights}{sr_s}{grp_s}, "
            f"state_bytes={self.state_bytes:,} B ({self.state_bytes / (1 << 20):.3f} MiB))"
        )

    def _build_clip_ops_for(self, grads: dict[str, Any], active_names: tuple[str, ...]) -> list[Any]:
        """Build clip / ``GradScaler`` sum-of-squares + Inf-check ops over ``active_names``."""
        if self.max_grad_norm is None and not self._has_active_grad_scaler():
            self._clip_uses_fused = False
            return []
        if not active_names:
            self._clip_uses_fused = False
            return [lambda _s=self._s_total_sq: _s.fill_(0.0)]
        if active_names == self.param_names:
            return self._build_clip_ops(grads, target=self.target)
        orig_names = self.param_names
        self.param_names = active_names
        try:
            return self._build_clip_ops(grads, target=self.target)
        finally:
            self.param_names = orig_names

    def prepare(self, grads: dict[str, Any]) -> None:
        """Compile and pre-bind all GPU ``Launch`` handles for ``grads`` without mutating weights or step state."""
        if self.is_numpy:
            return
        active_names = tuple(nm for nm in self.param_names if nm in grads and grads[nm] is not None)
        has_scaler = self._has_active_grad_scaler()
        scaler = self._grad_scaler if has_scaler else None
        scaler_tag = (
            (int(scaler._s_scale.data_ptr()), int(scaler._s_found_inf.data_ptr()))
            if scaler is not None and scaler._s_scale is not None
            else ()
        )
        gkey = (
            tuple(
                sorted(
                    (nm, int(grads[nm].data_ptr()), str(grads[nm].dtype.name), int(grads[nm].numel()))
                    for nm in active_names
                )
            ),
            scaler_tag,
        )
        if gkey == self._bound_key and self._bound_tick is not None:
            return

        import sleek

        if sleek.cuda.is_capturing():
            raise sleek.CaptureError(
                "AdamW.prepare: cannot allocate or rebind multi-tensor descriptor tables during CUDA Graph capture; "
                "call optimizer.prepare(grads) with stable gradient buffers before capture"
            )

        clip_ops = self._build_clip_ops_for(grads, active_names)
        with_clip = self.max_grad_norm is not None
        need_sr_tgt = (
            self.stochastic_rounding
            and (not self._has_master)
            and any(str(self.params[nm].dtype.name) == "bfloat16" for nm in active_names)
        )
        sr_tgt = self._resolve_sr_target() if need_sr_tgt else None

        if has_scaler:
            tick_tgt = str(resolve_target(self.target))
            self._bound_tick = self._build_scaler_tick_callable(target=tick_tgt)
        elif self._use_u32_tick:
            tick_tgt = str(resolve_target(self.target))
            self._bound_tick = self._build_tick_u32_callable(target=tick_tgt)
        else:
            tk = _make_tick_kernel(
                self._kernels,
                with_clip=with_clip,
                target=self.target,
                allow_spill=self.allow_spill,
                enable_pdl=self.enable_pdl,
            )
            b1p_2d = self._s_b1p.view(1, 1)
            b2p_2d = self._s_b2p.view(1, 1)
            if with_clip:
                self._bound_tick = tk.prepare(
                    b1p=b1p_2d,
                    b2p=b2p_2d,
                    total_sq=self._s_total_sq.view(1, 1),
                    b1=self.beta1,
                    b2=self.beta2,
                    max_norm=float(self.max_grad_norm),
                    b1p_out=b1p_2d,
                    b2p_out=b2p_2d,
                    inv_bc1=self._s_inv_bc1.view(1, 1),
                    inv_bc2=self._s_inv_bc2.view(1, 1),
                    grad_norm=self._s_grad_norm.view(1, 1),
                    clip_scale=self._s_clip_scale.view(1, 1),
                )
            else:
                self._bound_tick = tk.prepare(
                    b1p=b1p_2d,
                    b2p=b2p_2d,
                    b1=self.beta1,
                    b2=self.beta2,
                    b1p_out=b1p_2d,
                    b2p_out=b2p_2d,
                    inv_bc1=self._s_inv_bc1.view(1, 1),
                    inv_bc2=self._s_inv_bc2.view(1, 1),
                )

        mt_buckets: dict[tuple[str, str], list[tuple[Any, Any, Any, Any, Any | None, float, float]]] = {}
        fallback_updates: list[Any] = []
        found_inf_i32 = scaler._s_found_inf.view(sleek.int32) if scaler is not None else None
        for nm in active_names:
            p = self.params[nm]
            g = grads[nm]
            if int(p.numel()) == 0:
                continue
            m_t = self.arena.view("m", nm)
            v_t = self.arena.view("v", nm)
            dt_p = str(p.dtype.name)
            dt_g = str(g.dtype.name)
            use_master = self._has_master and dt_p != "float32"
            master_t = self.arena.view("master", nm) if use_master else None
            lr_scale = self.lr_scale_for(nm)
            wd_scale = self.wd_scale_for(nm)
            mt_mode = mt_adamw_mode_for(dt_p, use_master, self.stochastic_rounding)
            if mt_mode is not None and can_use_mt_adamw_entry(
                p,
                g,
                m_t,
                v_t,
                master_t,
                dt_p=dt_p,
                dt_g=dt_g,
                has_master=use_master,
                stochastic_rounding=self.stochastic_rounding,
            ):
                mt_buckets.setdefault((mt_mode, dt_g), []).append(
                    (p, g, m_t, v_t, master_t, lr_scale, wd_scale)
                )
                continue

            wd_eff = self.effective_wd_for(nm)
            if (not use_master) and self.stochastic_rounding and dt_p == "bfloat16":
                assert sr_tgt is not None
                use_pdl = bool(self.enable_pdl) and supports_pdl(sr_tgt)
                fallback_updates.append(
                    prepare_adamw_bf16_sr_launch(
                        target=sr_tgt,
                        dt_g=dt_g,
                        use_hw_cvt_rs=self.use_hw_cvt_rs,
                        allow_spill=self.allow_spill,
                        pdl=use_pdl,
                        p=p,
                        g=g,
                        m_t=m_t,
                        v_t=v_t,
                        s_lr=self._s_lr,
                        s_inv_bc1=self._s_inv_bc1,
                        s_inv_bc2=self._s_inv_bc2,
                        s_clip_scale=self._s_clip_scale,
                        step_buf=self._step_buf,
                        numel=int(p.numel()),
                        s_seed=self._s_seed,
                        param_id=self._param_ids[nm],
                        lr_scale=lr_scale,
                        wd_eff=wd_eff,
                        b1=self.beta1,
                        b2=self.beta2,
                        eps=self.eps,
                        found_inf=scaler._s_found_inf if has_scaler and scaler is not None else None,
                    )
                )
                continue
            p2 = _to_2d(p)
            g2 = _to_2d(g)
            m2 = _to_2d(m_t)
            v2 = _to_2d(v_t)
            narrow = _needs_narrow(int(p2.shape[1]), dt_p, dt_g)
            k = _make_adamw_kernel(
                self._kernels,
                dt_p=dt_p,
                dt_g=dt_g,
                has_master=use_master,
                narrow=narrow,
                target=self.target,
                allow_spill=self.allow_spill,
                enable_pdl=self.enable_pdl,
                with_found_inf=has_scaler,
            )
            extra_kw = {"found_inf": found_inf_i32} if has_scaler else {}
            if use_master:
                assert master_t is not None
                w2 = _to_2d(master_t)
                fallback_updates.append(
                    k.prepare(
                        w=w2,
                        g=g2,
                        m=m2,
                        v=v2,
                        lr=self._s_lr,
                        inv_bc1=self._s_inv_bc1,
                        inv_bc2=self._s_inv_bc2,
                        clip_scale=self._s_clip_scale,
                        lr_scale=lr_scale,
                        wd=wd_eff,
                        b1=self.beta1,
                        b2=self.beta2,
                        eps=self.eps,
                        p_out=p2,
                        w_out=w2,
                        m_out=m2,
                        v_out=v2,
                        **extra_kw,
                    )
                )
            else:
                fallback_updates.append(
                    k.prepare(
                        p=p2,
                        g=g2,
                        m=m2,
                        v=v2,
                        lr=self._s_lr,
                        inv_bc1=self._s_inv_bc1,
                        inv_bc2=self._s_inv_bc2,
                        clip_scale=self._s_clip_scale,
                        lr_scale=lr_scale,
                        wd=wd_eff,
                        b1=self.beta1,
                        b2=self.beta2,
                        eps=self.eps,
                        p_out=p2,
                        m_out=m2,
                        v_out=v2,
                        **extra_kw,
                    )
                )

        mt_updates: list[Any] = []
        mt_desc_bufs: list[tuple[Any, Any]] = []
        mt_bucket_keys: list[tuple[str, str]] = []
        if mt_buckets:
            mt_target = str(resolve_target(self.target))
            use_pdl_mt = bool(self.enable_pdl) and supports_pdl(mt_target)
            found_inf_t = scaler._s_found_inf if scaler is not None else None
            for (mode, dt_g), entries in mt_buckets.items():
                layout = pack_mt_adamw_descriptors(
                    entries,
                    mode=mode,
                    dt_g=dt_g,
                    target=mt_target,
                )
                if layout.total_chunks == 0:
                    continue
                desc_gpu, ends_gpu = upload_mt_adamw_descriptors(
                    layout,
                    locality_domain=self.locality_domain,
                )
                mt_desc_bufs.append((desc_gpu, ends_gpu))
                mt_bucket_keys.append((mode, dt_g))
                mt_keep = tuple(
                    t
                    for p_t, g_t, m_t, v_t, master_t, _lrs, _wds in entries
                    for t in (p_t, g_t, m_t, v_t, master_t)
                    if t is not None
                )
                mt_updates.append(
                    prepare_mt_adamw_launch(
                        target=mt_target,
                        mode=mode,
                        dt_g=dt_g,
                        pdl=use_pdl_mt,
                        allow_spill=self.allow_spill,
                        desc_gpu=desc_gpu,
                        ends_gpu=ends_gpu,
                        s_lr=self._s_lr,
                        s_inv_bc1=self._s_inv_bc1,
                        s_inv_bc2=self._s_inv_bc2,
                        s_clip_scale=self._s_clip_scale,
                        n_tensors=layout.n_tensors,
                        total_chunks=layout.total_chunks,
                        wd=self.weight_decay,
                        b1=self.beta1,
                        b2=self.beta2,
                        eps=self.eps,
                        found_inf=found_inf_t,
                        num_blocks=layout.num_blocks,
                        keep_tensors=mt_keep,
                    )
                )

        self._mt_desc_bufs = mt_desc_bufs
        self._mt_bucket_keys = tuple(mt_bucket_keys)
        self._mt_uses_fused = bool(mt_updates)
        self._bound_clip_ops = clip_ops
        self._bound_updates = mt_updates + fallback_updates
        self._bound_key = gkey

    @staticmethod
    def precompile_kernels(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        grad_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        *,
        target: str | None = None,
        max_grad_norm: float | None = None,
        master_weights: bool = True,
        stochastic_rounding: bool = False,
        use_hw_cvt_rs: bool | None = None,
        allow_spill: bool = False,
        enable_pdl: bool = True,
        with_grad_scaler: bool = False,
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile all ``AdamW`` GPU ``.so`` / PTX cubin kernels in parallel on CPU without touching any GPU."""
        cache: dict[tuple[Any, ...], Any] = {}
        g_specs = grad_specs or param_specs
        with_clip = max_grad_norm is not None
        need_sumsq = with_clip or bool(with_grad_scaler)
        eff_pdl = bool(enable_pdl)
        need_master = bool(master_weights) and any(dt != "float32" for _, dt in param_specs.values())
        use_u32_tick = (
            bool(stochastic_rounding)
            and (not need_master)
            and any(dt == "bfloat16" for _, dt in param_specs.values())
        )
        use_fused_clip = need_sumsq and len(param_specs) > 0 and all(
            str(g_specs[nm][1]) in ("float32", "bfloat16", "float16") for nm in param_specs
        )

        aot_specs: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        aot_entries: dict[tuple[Any, ...], Callable[[], tuple[str, bytes, dict[str, int], str]]] = {}
        kernel_tasks: dict[tuple[Any, ...], Callable[[dict[tuple[Any, ...], Any]], Any]] = {}

        sr_target: str | None = None
        if use_u32_tick:
            prefer_arch = (target is None) and (use_hw_cvt_rs is not False)
            sr_target = str(resolve_target(target, prefer_arch_specific=prefer_arch))
        if with_grad_scaler:
            from ._grad_scaler import (
                compile_grad_scaler_tick_cubin,
                compile_seed_loss_scale_cubin,
            )

            gs_tgt = str(resolve_target(target))
            aot_specs.append(spec_grad_scaler_tick_aot(target=gs_tgt, pdl=eff_pdl, allow_spill=allow_spill))
            aot_specs.append(spec_seed_loss_scale_aot(target=gs_tgt, pdl=eff_pdl, allow_spill=allow_spill))
            aot_entries[("grad_scaler_tick", gs_tgt, eff_pdl)] = lambda _t=gs_tgt: compile_grad_scaler_tick_cubin(
                _t, allow_spill, pdl=eff_pdl
            )
            aot_entries[("seed_loss_scale_f32", gs_tgt, eff_pdl)] = lambda _t=gs_tgt: compile_seed_loss_scale_cubin(
                _t, allow_spill, pdl=eff_pdl
            )
        elif use_u32_tick:
            tick_tgt = str(resolve_target(target))
            tk_key = ("tick_u32", tick_tgt, with_clip) if eff_pdl else ("tick_u32", tick_tgt, with_clip, False)
            tk_gs_key = (
                ("tick_u32_gscale", tick_tgt, with_clip)
                if eff_pdl
                else ("tick_u32_gscale", tick_tgt, with_clip, False)
            )
            aot_specs.append(
                spec_tick_u32_aot(
                    target=tick_tgt,
                    with_clip=with_clip,
                    with_grad_scale=False,
                    pdl=eff_pdl,
                    allow_spill=allow_spill,
                )
            )
            aot_specs.append(
                spec_tick_u32_aot(
                    target=tick_tgt,
                    with_clip=with_clip,
                    with_grad_scale=True,
                    pdl=eff_pdl,
                    allow_spill=allow_spill,
                )
            )
            aot_entries[tk_key] = lambda _t=tick_tgt: compile_tick_u32_cubin(
                _t, with_clip, allow_spill, pdl=eff_pdl
            )
            aot_entries[tk_gs_key] = lambda _t=tick_tgt: compile_tick_u32_cubin(
                _t, with_clip, allow_spill, with_grad_scale=True, pdl=eff_pdl
            )
        else:
            use_pdl_k = eff_pdl and supports_pdl(_optim_target_key(target) or "")
            kernel_tasks[("adamw_tick", with_clip, use_pdl_k)] = lambda c: _make_tick_kernel(
                c, with_clip=with_clip, target=target, allow_spill=allow_spill, enable_pdl=eff_pdl
            )

        if need_sumsq:
            if use_fused_clip:
                clip_tgt = str(resolve_target(target))
                aot_specs.append(spec_mt_grad_sumsq_s1_aot(target=clip_tgt, pdl=eff_pdl, allow_spill=allow_spill))
                aot_specs.append(spec_mt_grad_sumsq_s2_aot(target=clip_tgt, pdl=eff_pdl, allow_spill=allow_spill))
                s1_key = ("mt_grad_sumsq_s1", clip_tgt) if eff_pdl else ("mt_grad_sumsq_s1", clip_tgt, False)
                s2_key = ("mt_grad_sumsq_s2", clip_tgt) if eff_pdl else ("mt_grad_sumsq_s2", clip_tgt, False)
                aot_entries[s1_key] = lambda _t=clip_tgt: compile_mt_grad_sumsq_s1_cubin(
                    _t, allow_spill, pdl=eff_pdl
                )
                aot_entries[s2_key] = lambda _t=clip_tgt: compile_mt_grad_sumsq_s2_cubin(
                    _t, allow_spill, pdl=eff_pdl
                )
            else:
                kernel_tasks[("accum_scalar",)] = lambda c: _make_accum_scalar_kernel(
                    c, target=target, allow_spill=allow_spill
                )

        mt_target = str(resolve_target(target))
        use_pdl_mt = eff_pdl and supports_pdl(mt_target)
        use_pdl_adamw = eff_pdl and supports_pdl(_optim_target_key(target) or "")
        for nm, (psh, dt_p) in param_specs.items():
            gsh, dt_g = g_specs[nm]
            cols = int(psh[-1])
            narrow_cast = _needs_narrow(cols, dt_p)
            narrow = _needs_narrow(cols, dt_p, dt_g)
            use_master = need_master and dt_p != "float32"
            if use_master:
                ck_key = ("cast_f32", dt_p, narrow_cast)
                if ck_key not in kernel_tasks:
                    kernel_tasks[ck_key] = lambda c, _dt=dt_p, _n=narrow_cast: _make_cast_to_f32_kernel(
                        c, dt_in=_dt, narrow=_n, target=target, allow_spill=allow_spill
                    )
            if need_sumsq and not use_fused_clip:
                g_rows = int(math.prod(gsh[:-1])) if len(gsh) > 1 else 1
                g_cols = int(gsh[-1])
                align = 8 if dt_g in ("bfloat16", "float16") else 4
                narrow_rs = (g_cols % align) != 0
                rk = ("row_sumsq", dt_g, narrow_rs)
                if rk not in kernel_tasks:
                    kernel_tasks[rk] = lambda c, _dt=dt_g, _r=g_rows, _c=g_cols: _make_row_sumsq_kernel(
                        c, dt_g=_dt, rows=_r, cols=_c, target=target, allow_spill=allow_spill
                    )
                if g_rows > 1:
                    sk = ("sum_1d_f32", (g_rows % 4) != 0)
                    if sk not in kernel_tasks:
                        kernel_tasks[sk] = lambda c, _r=g_rows: _make_sum_1d_kernel(
                            c, cols=_r, target=target, allow_spill=allow_spill
                        )
            if (not use_master) and stochastic_rounding and dt_p == "bfloat16":
                assert sr_target is not None
                if eff_pdl:
                    sr_key = (
                        ("adamw_bf16_sr", sr_target, dt_g, use_hw_cvt_rs, True)
                        if with_grad_scaler
                        else ("adamw_bf16_sr", sr_target, dt_g, use_hw_cvt_rs)
                    )
                else:
                    sr_key = ("adamw_bf16_sr", sr_target, dt_g, use_hw_cvt_rs, bool(with_grad_scaler), False)
                if sr_key not in aot_entries:
                    aot_specs.append(
                        spec_adamw_bf16_sr_aot(
                            target=sr_target,
                            dt_g=dt_g,
                            use_hw_cvt_rs=use_hw_cvt_rs,
                            with_lr_scale=True,
                            device_seed=True,
                            with_found_inf=bool(with_grad_scaler),
                            pdl=eff_pdl,
                            allow_spill=allow_spill,
                        )
                    )
                    aot_entries[sr_key] = lambda _t=sr_target, _dg=dt_g: compile_adamw_bf16_sr_cubin(
                        _t,
                        _dg,
                        use_hw_cvt_rs,
                        allow_spill,
                        with_lr_scale=True,
                        device_seed=True,
                        with_found_inf=bool(with_grad_scaler),
                        pdl=eff_pdl,
                    )
            else:
                mt_mode = mt_adamw_mode_for(str(dt_p), use_master, bool(stochastic_rounding))
                if mt_mode is not None and str(dt_g) in MT_ADAMW_GRAD_DTYPES:
                    mt_key = ("mt_adamw", mt_target, mt_mode, str(dt_g), use_pdl_mt)
                    if mt_key not in aot_entries:
                        aot_specs.append(
                            spec_mt_adamw_aot(
                                target=mt_target,
                                mode=mt_mode,
                                dt_g=str(dt_g),
                                pdl=use_pdl_mt,
                                allow_spill=allow_spill,
                            )
                        )
                        aot_entries[mt_key] = (
                            lambda _t=mt_target, _m=mt_mode, _dg=str(dt_g), _p=use_pdl_mt: compile_mt_adamw_cubin(
                                _t,
                                _m,
                                _dg,
                                allow_spill,
                                pdl=_p,
                            )
                        )
                else:
                    ak = (
                        ("adamw_dev_clip", dt_p, dt_g, use_master, narrow, use_pdl_adamw, True)
                        if with_grad_scaler
                        else ("adamw_dev_clip", dt_p, dt_g, use_master, narrow, use_pdl_adamw)
                    )
                    if ak not in kernel_tasks:
                        kernel_tasks[ak] = (
                            lambda c, _dp=dt_p, _dg=dt_g, _m=use_master, _n=narrow: _make_adamw_kernel(
                                c,
                                dt_p=_dp,
                                dt_g=_dg,
                                has_master=_m,
                                narrow=_n,
                                target=target,
                                allow_spill=allow_spill,
                                enable_pdl=eff_pdl,
                                with_found_inf=bool(with_grad_scaler),
                            )
                        )

        if aot_specs:
            precompile_optim_aot_batch(aot_specs)
            for ckey, fetch_fn in aot_entries.items():
                cache[ckey] = fetch_fn()

        workers = _cpu_budget.max_workers()
        if len(kernel_tasks) <= 1 or workers <= 1:
            for fn in kernel_tasks.values():
                fn(cache)
        else:
            def _run_kt(item: tuple[tuple[Any, ...], Callable[[dict[tuple[Any, ...], Any]], Any]]):
                k, fn = item
                local_c: dict[tuple[Any, ...], Any] = {}
                val = fn(local_c)
                return k, val, local_c

            with ThreadPoolExecutor(max_workers=min(workers, len(kernel_tasks))) as pool:
                futs = [pool.submit(_run_kt, it) for it in kernel_tasks.items()]
                for fut in futs:
                    k, val, local_c = fut.result()
                    cache.update(local_c)
                    cache.setdefault(k, val)
        return cache

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize optimizer state into a flat dict of pure NumPy arrays (zero pickle, zero PyTorch)."""
        if self.is_numpy:
            b1p = float(self.beta1**self.step_count) if self.step_count > 0 else 1.0
            b2p = float(self.beta2**self.step_count) if self.step_count > 0 else 1.0
            inv_bc1 = 1.0 / (1.0 - b1p) if self.step_count > 0 else 1.0
            inv_bc2 = 1.0 / (1.0 - b2p) if self.step_count > 0 else 1.0
            out: dict[str, np.ndarray] = {
                "step_count": np.array([self.step_count], dtype=np.int64),
                "lr": np.array([self.lr], dtype=np.float64),
                "b1p": np.array([b1p], dtype=np.float64),
                "b2p": np.array([b2p], dtype=np.float64),
                "inv_bc1": np.array([inv_bc1], dtype=np.float64),
                "inv_bc2": np.array([inv_bc2], dtype=np.float64),
                "grad_norm": np.array([self._last_np_grad_norm], dtype=np.float64),
                "seed": np.array([self.seed], dtype=np.uint32),
            }
            for nm in self.param_names:
                out[f"m.{nm}"] = np.ascontiguousarray(self._np_m[nm], dtype=np.float64).copy()
                out[f"v.{nm}"] = np.ascontiguousarray(self._np_v[nm], dtype=np.float64).copy()
                if self.master_weights and nm in self._np_master:
                    out[f"master.{nm}"] = np.ascontiguousarray(self._np_master[nm], dtype=np.float64).copy()
            if self._grad_scaler is not None:
                for sk, sv in self._grad_scaler.state_dict().items():
                    out[f"grad_scaler.{sk}"] = sv
            return out

        out = self._gpu_scalar_state_dict()
        for nm in self.param_names:
            out[f"m.{nm}"] = np.ascontiguousarray(self.arena.view("m", nm).cpu().numpy(), dtype=np.float32).copy()
            out[f"v.{nm}"] = np.ascontiguousarray(self.arena.view("v", nm).cpu().numpy(), dtype=np.float32).copy()
            if self._has_master:
                out[f"master.{nm}"] = np.ascontiguousarray(
                    self.arena.view("master", nm).cpu().numpy(), dtype=np.float32
                ).copy()
        if self._grad_scaler is not None:
            for sk, sv in self._grad_scaler.state_dict().items():
                out[f"grad_scaler.{sk}"] = sv
        return out

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Restore optimizer state in-place into existing static buffers (preserves CUDAGraph pointer bindings)."""
        if "step_count" not in state or "lr" not in state:
            raise ValueError("AdamW.load_state_dict: missing required 'step_count' or 'lr' entry")
        step_val = int(np.asarray(state["step_count"]).reshape(-1)[0])
        lr_val = float(np.asarray(state["lr"]).reshape(-1)[0])
        self.step_count = step_val
        self.lr = lr_val

        for nm in self.param_names:
            for prefix in ("m", "v"):
                key = f"{prefix}.{nm}"
                if key not in state:
                    raise ValueError(f"AdamW.load_state_dict: missing state entry {key!r}")
                arr = np.asarray(state[key])
                want_shape = tuple(int(d) for d in self.params[nm].shape)
                if tuple(arr.shape) != want_shape:
                    raise ValueError(f"AdamW.load_state_dict: {key!r} shape {arr.shape} != expected {want_shape}")

        if self.is_numpy:
            if "grad_norm" in state:
                self._last_np_grad_norm = float(np.asarray(state["grad_norm"]).reshape(-1)[0])
            if "seed" in state:
                self.set_seed(int(np.asarray(state["seed"]).reshape(-1)[0]))
            for nm in self.param_names:
                self._np_m[nm][...] = np.asarray(state[f"m.{nm}"], dtype=np.float64)
                self._np_v[nm][...] = np.asarray(state[f"v.{nm}"], dtype=np.float64)
                if self.master_weights:
                    mk = f"master.{nm}"
                    if mk in state:
                        self._np_master[nm][...] = np.asarray(state[mk], dtype=np.float64)
                    else:
                        p = self.params[nm]
                        self._np_master[nm][...] = (
                            bf16_u16_to_f32(p).astype(np.float64) if p.dtype == np.uint16 else np.asarray(p, dtype=np.float64)
                        )
            if self._grad_scaler is not None:
                gs_sub = {k[12:]: v for k, v in state.items() if k.startswith("grad_scaler.")}
                if gs_sub:
                    self._grad_scaler.load_state_dict(gs_sub)
            return

        import sleek

        self._load_gpu_scalar_state(state, step_val=step_val, lr_val=lr_val)
        for nm in self.param_names:
            m_arr = np.ascontiguousarray(state[f"m.{nm}"], dtype=np.float32)
            v_arr = np.ascontiguousarray(state[f"v.{nm}"], dtype=np.float32)
            self.arena.view("m", nm).copy_(sleek.from_numpy(m_arr).to("cuda"))
            self.arena.view("v", nm).copy_(sleek.from_numpy(v_arr).to("cuda"))
            if self._has_master:
                mk = f"master.{nm}"
                if mk not in state:
                    raise ValueError(f"AdamW.load_state_dict: missing master weight entry {mk!r}")
                ms_arr = np.ascontiguousarray(state[mk], dtype=np.float32)
                if tuple(ms_arr.shape) != tuple(int(d) for d in self.params[nm].shape):
                    raise ValueError(f"AdamW.load_state_dict: {mk!r} shape mismatch")
                self.arena.view("master", nm).copy_(sleek.from_numpy(ms_arr).to("cuda"))
        if self._grad_scaler is not None:
            gs_sub = {k[12:]: v for k, v in state.items() if k.startswith("grad_scaler.")}
            if gs_sub:
                self._grad_scaler.load_state_dict(gs_sub)
        sleek.cuda.synchronize()

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        """Apply one AdamW update in-place across all managed parameters (100% CUDA-Graph-capturable)."""
        if lr is not None and float(lr) != self.lr:
            self.set_lr(float(lr))

        if self.is_numpy:
            active_names = tuple(nm for nm in self.param_names if nm in grads and grads[nm] is not None)
            if self._has_active_grad_scaler():
                scaler = self._grad_scaler
                inv_s = float(scaler._s_inv_scale[0])
                found_inf = False
                total_sq = 0.0
                for nm in active_names:
                    g_raw = grads[nm]
                    g_f64 = (
                        bf16_u16_to_f32(g_raw).astype(np.float64)
                        if isinstance(g_raw, np.ndarray) and g_raw.dtype == np.uint16
                        else np.asarray(g_raw, dtype=np.float64)
                    )
                    g_unsc = g_f64 * inv_s
                    if not (bool(np.all(np.isfinite(g_f64))) and bool(np.all(np.isfinite(g_unsc)))):
                        found_inf = True
                    else:
                        total_sq += float(np.sum(g_unsc * g_unsc))
                is_fin, gn, clip_scale = scaler.step_cpu(
                    total_sq=total_sq,
                    found_inf=found_inf,
                    grad_scale=float(self._grad_scale),
                    max_grad_norm=self.max_grad_norm,
                )
                if not is_fin:
                    return
                self._last_np_grad_norm = gn
            elif active_names == self.param_names:
                clip_scale = self._compute_np_clip_scale(grads, dtype=np.float64)
            elif not active_names:
                self._last_np_grad_norm = 0.0
                clip_scale = float(self._grad_scale)
            else:
                orig_names = self.param_names
                self.param_names = active_names
                try:
                    clip_scale = self._compute_np_clip_scale(grads, dtype=np.float64)
                finally:
                    self.param_names = orig_names

            self.step_count += 1
            t = self.step_count
            inv_bc1 = 1.0 / (1.0 - (self.beta1**t))
            inv_bc2 = 1.0 / (1.0 - (self.beta2**t))
            for nm in active_names:
                p_arr = self.params[nm]
                g_raw = grads[nm]
                g_f64 = (
                    bf16_u16_to_f32(g_raw).astype(np.float64)
                    if isinstance(g_raw, np.ndarray) and g_raw.dtype == np.uint16
                    else np.asarray(g_raw, dtype=np.float64)
                )
                g = g_f64 * clip_scale
                m = self.beta1 * self._np_m[nm] + (1.0 - self.beta1) * g
                v = self.beta2 * self._np_v[nm] + (1.0 - self.beta2) * (g * g)
                self._np_m[nm] = m
                self._np_v[nm] = v
                m_hat = m * inv_bc1
                v_hat = v * inv_bc2
                lr_eff = self.lr * self.lr_scale_for(nm)
                wd_eff = self.effective_wd_for(nm)
                if self.master_weights:
                    w = self._np_master[nm] * (1.0 - lr_eff * wd_eff) - lr_eff * (
                        m_hat / (np.sqrt(v_hat) + self.eps)
                    )
                    self._np_master[nm] = w
                    if p_arr.dtype == np.uint16:
                        p_arr.reshape(-1)[:] = f32_to_bf16_u16(w.astype(np.float32).reshape(-1))
                    else:
                        p_arr[...] = w.astype(p_arr.dtype)
                else:
                    w_cur = (
                        bf16_u16_to_f32(p_arr).astype(np.float64)
                        if p_arr.dtype == np.uint16
                        else np.asarray(p_arr, dtype=np.float64)
                    )
                    w_new = w_cur * (1.0 - lr_eff * wd_eff) - lr_eff * (
                        m_hat / (np.sqrt(v_hat) + self.eps)
                    )
                    if self.stochastic_rounding and p_arr.dtype != np.float16:
                        if lr_eff == 0.0 and p_arr.dtype != np.uint16:
                            p_arr[...] = w_new.astype(p_arr.dtype)
                        else:
                            idx_arr = np.arange(p_arr.size, dtype=np.uint32)
                            r_w = lowbias32_np(self.seed, t, self._param_ids[nm], idx_arr, 0)
                            sr_u16 = sr_f32_to_bf16_u16_np(
                                w_new.astype(np.float32).reshape(-1),
                                r_w & np.uint32(0xFFFF),
                            )
                            if p_arr.dtype == np.uint16:
                                p_arr.reshape(-1)[:] = sr_u16
                            else:
                                p_arr.reshape(-1)[:] = bf16_u16_to_f32(sr_u16).astype(p_arr.dtype)
                    elif p_arr.dtype == np.uint16:
                        p_arr.reshape(-1)[:] = f32_to_bf16_u16(w_new.astype(np.float32).reshape(-1))
                    else:
                        p_arr[...] = w_new.astype(p_arr.dtype)
            return

        self.prepare(grads)
        self.step_count += 1
        self._launch_clip_ops()
        self._bound_tick()
        for upd in self._bound_updates:
            upd()


__all__ = [
    "AdamW",
    "load_checkpoint",
    "save_checkpoint",
]
