# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static-arena, 100% CUDA-Graph-capturable Blackwell ``AdamW`` optimizer with fused global grad-norm clipping."""
# NOTE: Omit `from __future__ import annotations` so Sleek `@kernel` decorators see live tensor-type annotations.
import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .._compile import compile as _sleek_compile
from .._dtype import bf16_u16_to_f32, f32_to_bf16_u16
from ..arena import Arena, Layout
from ..ptx import get_native_kernel, resolve_target
from ..quant import lowbias32_np, sr_f32_to_bf16_u16_np
from ._checkpoint import load_checkpoint, save_checkpoint
from ._optim_base import (
    StaticArenaOptimizer,
    _dsl_type,
    _estimate_scalar_and_clip_bytes,
    _make_accum_scalar_kernel,
    _make_row_sumsq_kernel,
    _make_sum_1d_kernel,
    _to_2d,
)
from ._sr_ptx import compile_adamw_bf16_sr_cubin, compile_tick_u32_cubin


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
):
    """1-element GPU kernel advancing ``(b1^t, b2^t)``, ``(inv_bc1, inv_bc2)``, and optional global clip scale."""
    key = ("adamw_tick", with_clip)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, ex, f32, kernel

    R, C = dims(R=1, C=1)

    if with_clip:

        @kernel(
            name="ag_adamw_tick_clip",
            inplace={"b1p_out": "b1p", "b2p_out": "b2p"},
            pins=[({"elems_per_thread": 1}, "1-elem scalar tick+clip")],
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
            pins=[({"elems_per_thread": 1}, "1-elem scalar tick")],
        )
        def fn(b1p: F32[R, C], b2p: F32[R, C], b1: F32.scalar, b2: F32.scalar):
            nb1 = f32(b1p) * b1
            nb2 = f32(b2p) * b2
            ib1 = 1.0 / (1.0 - nb1)
            ib2 = 1.0 / (1.0 - nb2)
            return {"b1p_out": F32(nb1), "b2p_out": F32(nb2), "inv_bc1": F32(ib1), "inv_bc2": F32(ib2)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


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
):
    key = ("adamw_dev_clip", dt_p, dt_g, has_master, narrow)
    if key in cache:
        return cache[key]

    from ..dsl import F32, dims, dt, ex, f32, kernel, round_to

    M, N = dims(M=1, N=4 if not narrow else 1)
    TP = _dsl_type(dt_p)
    TG = _dsl_type(dt_g)
    pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()
    sfx = f"{dt_p}_{dt_g}{'_m' if has_master else ''}{'_s1' if narrow else ''}"

    if has_master:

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

    compiled = _AdamWKernelProxy(_sleek_compile(fn, target=target, allow_spill=allow_spill))
    cache[key] = compiled
    return compiled


def _make_cast_to_f32_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    dt_in: str,
    narrow: bool,
    target: str | None,
    allow_spill: bool,
):
    key = ("cast_f32", dt_in, narrow)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, f32, kernel

    M, N = dims(M=1, N=4 if not narrow else 1)
    TI = _dsl_type(dt_in)
    pins = [({"elems_per_thread": 1}, "narrow width")] if narrow else ()

    @kernel(name=f"ag_init_master_{dt_in}{'_s1' if narrow else ''}", pins=pins)
    def fn(x: TI[M, N]):
        return {"y": F32(f32(x))}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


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
        )
        self.master_weights = bool(master_weights)
        self.stochastic_rounding = bool(stochastic_rounding)
        self.target = target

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
    ) -> int:
        """Compute exact GPU optimizer state bytes (``m``, ``v``, optional FP32 ``master``, scalars, clip scratch)."""
        layout_items = [(k, tuple(int(d) for d in sh)) for k, (sh, _dt) in param_specs.items()]
        layout = Layout([("params", layout_items)], align=16)
        need_master = bool(master_weights) and any(str(dt) != "float32" for _sh, dt in param_specs.values())
        n_roles = 3 if need_master else 2
        has_u32 = bool(stochastic_rounding) and (not need_master) and any(str(dt) == "bfloat16" for _sh, dt in param_specs.values())
        sc_bytes = _estimate_scalar_and_clip_bytes(param_specs, max_grad_norm=max_grad_norm, has_step_u32=has_u32)
        return int(layout.total) * 4 * n_roles + sc_bytes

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

    def prepare(self, grads: dict[str, Any]) -> None:
        """Compile and pre-bind all GPU ``Launch`` handles for ``grads`` without mutating weights or step state."""
        if self.is_numpy:
            return
        gkey = tuple(int(grads[nm].data_ptr()) for nm in self.param_names)
        if gkey == self._bound_key and self._bound_tick is not None:
            return

        clip_ops = self._build_clip_ops(grads, target=self.target)
        with_clip = self.max_grad_norm is not None
        sr_tgt = self._resolve_sr_target() if self._use_u32_tick else None

        if self._use_u32_tick:
            assert sr_tgt is not None
            self._bound_tick = self._build_tick_u32_callable(target=sr_tgt)
        else:
            tk = _make_tick_kernel(self._kernels, with_clip=with_clip, target=self.target, allow_spill=self.allow_spill)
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

        updates = []
        for nm in self.param_names:
            p = self.params[nm]
            g = grads[nm]
            p2 = _to_2d(p)
            g2 = _to_2d(g)
            m2 = _to_2d(self.arena.view("m", nm))
            v2 = _to_2d(self.arena.view("v", nm))
            dt_p = str(p.dtype.name)
            dt_g = str(g.dtype.name)
            use_master = self._has_master and dt_p != "float32"
            lr_scale = self.lr_scale_for(nm)
            wd_eff = self.effective_wd_for(nm)
            if (not use_master) and self.stochastic_rounding and dt_p == "bfloat16":
                assert sr_tgt is not None
                kname, cubin, _, _ = compile_adamw_bf16_sr_cubin(
                    sr_tgt, dt_g, self.use_hw_cvt_rs, self.allow_spill, with_lr_scale=True
                )
                nk = get_native_kernel(
                    "optim",
                    ("adamw_bf16_sr_lrs", sr_tgt, dt_g, self.use_hw_cvt_rs),
                    kname,
                    cubin,
                )
                numel = int(p.numel())
                grid_x = (numel + 255) // 256
                sr_args: list[Any] = [
                    p,
                    g,
                    self.arena.view("m", nm),
                    self.arena.view("v", nm),
                    self._s_lr,
                    self._s_inv_bc1,
                    self._s_inv_bc2,
                    self._s_clip_scale,
                    self._step_buf,
                    ("u32", numel),
                    ("u32", self.seed),
                    ("u32", self._param_ids[nm]),
                    ("f32", lr_scale),
                    ("f32", wd_eff),
                    ("f32", self.beta1),
                    ("f32", self.beta2),
                    ("f32", self.eps),
                ]
                updates.append(lambda _nk=nk, _gx=grid_x, _a=sr_args: _nk.launch((_gx, 1, 1), (256, 1, 1), _a))
                continue
            narrow = _needs_narrow(int(p2.shape[1]), dt_p, dt_g)
            k = _make_adamw_kernel(
                self._kernels,
                dt_p=dt_p,
                dt_g=dt_g,
                has_master=use_master,
                narrow=narrow,
                target=self.target,
                allow_spill=self.allow_spill,
            )
            if use_master:
                w2 = _to_2d(self.arena.view("master", nm))
                updates.append(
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
                    )
                )
            else:
                updates.append(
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
                    )
                )
        self._bound_clip_ops = clip_ops
        self._bound_updates = updates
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
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile all ``AdamW`` GPU ``.so`` / PTX cubin kernels on CPU without touching any GPU."""
        cache: dict[tuple[Any, ...], Any] = {}
        g_specs = grad_specs or param_specs
        with_clip = max_grad_norm is not None
        need_master = bool(master_weights) and any(dt != "float32" for _, dt in param_specs.values())
        use_u32_tick = (
            bool(stochastic_rounding)
            and (not need_master)
            and any(dt == "bfloat16" for _, dt in param_specs.values())
        )
        sr_target: str | None = None
        if use_u32_tick:
            prefer_arch = (target is None) and (use_hw_cvt_rs is not False)
            sr_target = str(resolve_target(target, prefer_arch_specific=prefer_arch))
            cache[("tick_u32", sr_target, with_clip)] = compile_tick_u32_cubin(sr_target, with_clip, allow_spill)
        else:
            _make_tick_kernel(cache, with_clip=with_clip, target=target, allow_spill=allow_spill)
        if with_clip:
            _make_accum_scalar_kernel(cache, target=target, allow_spill=allow_spill)
        for nm, (psh, dt_p) in param_specs.items():
            gsh, dt_g = g_specs[nm]
            cols = int(psh[-1])
            narrow_cast = _needs_narrow(cols, dt_p)
            narrow = _needs_narrow(cols, dt_p, dt_g)
            use_master = need_master and dt_p != "float32"
            if use_master:
                _make_cast_to_f32_kernel(cache, dt_in=dt_p, narrow=narrow_cast, target=target, allow_spill=allow_spill)
            if with_clip:
                g_rows = int(math.prod(gsh[:-1])) if len(gsh) > 1 else 1
                g_cols = int(gsh[-1])
                _make_row_sumsq_kernel(cache, dt_g=dt_g, rows=g_rows, cols=g_cols, target=target, allow_spill=allow_spill)
                if g_rows > 1:
                    _make_sum_1d_kernel(cache, cols=g_rows, target=target, allow_spill=allow_spill)
            if (not use_master) and stochastic_rounding and dt_p == "bfloat16":
                assert sr_target is not None
                sr_key = ("adamw_bf16_sr", sr_target, dt_g, use_hw_cvt_rs)
                if sr_key not in cache:
                    cache[sr_key] = compile_adamw_bf16_sr_cubin(
                        sr_target, dt_g, use_hw_cvt_rs, allow_spill, with_lr_scale=True
                    )
            else:
                _make_adamw_kernel(
                    cache,
                    dt_p=dt_p,
                    dt_g=dt_g,
                    has_master=use_master,
                    narrow=narrow,
                    target=target,
                    allow_spill=allow_spill,
                )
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
            }
            for nm in self.param_names:
                out[f"m.{nm}"] = np.ascontiguousarray(self._np_m[nm], dtype=np.float64).copy()
                out[f"v.{nm}"] = np.ascontiguousarray(self._np_v[nm], dtype=np.float64).copy()
                if self.master_weights and nm in self._np_master:
                    out[f"master.{nm}"] = np.ascontiguousarray(self._np_master[nm], dtype=np.float64).copy()
            return out

        out = self._gpu_scalar_state_dict()
        for nm in self.param_names:
            out[f"m.{nm}"] = np.ascontiguousarray(self.arena.view("m", nm).cpu().numpy(), dtype=np.float32).copy()
            out[f"v.{nm}"] = np.ascontiguousarray(self.arena.view("v", nm).cpu().numpy(), dtype=np.float32).copy()
            if self._has_master:
                out[f"master.{nm}"] = np.ascontiguousarray(
                    self.arena.view("master", nm).cpu().numpy(), dtype=np.float32
                ).copy()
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
        sleek.cuda.synchronize()

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        """Apply one AdamW update in-place across all managed parameters (100% CUDA-Graph-capturable)."""
        if lr is not None and float(lr) != self.lr:
            self.set_lr(float(lr))

        if self.is_numpy:
            self.step_count += 1
            t = self.step_count
            inv_bc1 = 1.0 / (1.0 - (self.beta1**t))
            inv_bc2 = 1.0 / (1.0 - (self.beta2**t))
            clip_scale = self._compute_np_clip_scale(grads, dtype=np.float64)
            for nm in self.param_names:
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
                    if self.stochastic_rounding:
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
