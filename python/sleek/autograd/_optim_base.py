# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public static-arena GPU optimizer base class, L2 grad-norm clipping, and scalar/tick helpers.

Provides ``StaticArenaOptimizer``, the public base class inherited by ``sleek.autograd.AdamW`` and
available to external custom optimizers (e.g. quantized / low-bit / second-order optimizers) so they
automatically get:
  - 16-byte-aligned static device scalar arena (``lr``, ``b1p``, ``b2p``, ``inv_bc1``, ``inv_bc2``,
    ``inv_bc2_next``, ``grad_norm``, ``clip_scale``, ``total_sq``, ``param_sq``),
  - optional device ``uint32`` step counter + pure-PTX 1-thread ``tick_u32`` kernel (zero host syncs),
  - fused GPU global L2 gradient-norm reduction & clipping,
  - ``set_lr``, ``grad_norm``, ``reset_step_state``, ``bytes_per_param``, ``locality_domain``,
  - ``CUDAGraph``-safe in-place scalar serialization / restoration, and
  - CPU-only AOT precompilation helpers for shared clip and ``tick_u32`` kernels.
"""
# NOTE: Omit `from __future__ import annotations` so Sleek `@kernel` decorators see live tensor-type annotations.
import math
from collections.abc import Mapping
from typing import Any, Callable

import numpy as np

from .._compile import compile as _sleek_compile
from .._dtype import bf16_u16_to_f32
from ..arena import Arena, Layout
from ..ptx import get_native_kernel
from ._sr_ptx import compile_tick_u32_cubin

_SCALAR_ITEMS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("lr", (1,)),
    ("b1p", (1,)),
    ("b2p", (1,)),
    ("inv_bc1", (1,)),
    ("inv_bc2", (1,)),
    ("inv_bc2_next", (1,)),
    ("grad_norm", (1,)),
    ("clip_scale", (1,)),
    ("total_sq", (1,)),
    ("param_sq", (1,)),
)


def _dsl_type(dt_name: str):
    from ..dsl import BF16, F16, F32

    if dt_name == "bfloat16":
        return BF16
    if dt_name == "float16":
        return F16
    if dt_name == "float32":
        return F32
    raise TypeError(f"sleek.autograd optimizer: unsupported dtype {dt_name!r}")


def _to_2d(t: Any):
    """Zero-copy 2-D view ``(rows, cols)`` for Sleek map/reduction kernels."""
    if t.dim() == 2:
        return t
    if t.dim() == 1:
        return t.view(1, int(t.shape[0]))
    return t.view(int(math.prod(t.shape[:-1])), int(t.shape[-1]))


def _make_row_sumsq_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    dt_g: str,
    rows: int,
    cols: int,
    target: str | None,
    allow_spill: bool,
):
    """Per-row sum of squares ``row_sq[r] = sum_c g[r, c]^2`` (reduction family, dynamic shape)."""
    align = 8 if dt_g in ("bfloat16", "float16") else 4
    narrow = (int(cols) % align) != 0
    key = ("row_sumsq", dt_g, narrow)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, ex, f32, kernel

    M, N = dims(M=rows, N=cols)
    TG = _dsl_type(dt_g)
    pins = [({"reduce.vec": 1}, "narrow width")] if narrow else ()
    sfx = f"{dt_g}{'_s1' if narrow else ''}"

    @kernel(name=f"ag_row_sumsq_{sfx}", pins=pins)
    def fn(g: TG[M, N]):
        gv = f32(g)
        s = ex.sum(gv * gv)
        return {"row_sq": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_sum_1d_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    cols: int,
    target: str | None,
    allow_spill: bool,
):
    """Reduce a 1-row FP32 vector ``(1, cols)`` to scalar ``(1,)``."""
    narrow = (int(cols) % 4) != 0
    key = ("sum_1d_f32", narrow)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, ex, f32, kernel

    R, C = dims(R=1, C=cols)
    pins = [({"reduce.vec": 1}, "narrow width")] if narrow else ()

    @kernel(name=f"ag_opt_sum1d_f32{'_s1' if narrow else ''}", pins=pins)
    def fn(x: F32[R, C]):
        s = ex.sum(f32(x))
        return {"y": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _make_accum_scalar_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    target: str | None,
    allow_spill: bool,
):
    """1-element in-place scalar accumulation ``acc[0] += x[0]``."""
    key = ("accum_scalar",)
    if key in cache:
        return cache[key]
    from ..dsl import F32, dims, f32, kernel

    R, C = dims(R=1, C=1)

    @kernel(
        name="ag_opt_accum_scalar",
        inplace={"acc_out": "acc"},
        pins=[({"elems_per_thread": 1}, "1-elem scalar accum")],
    )
    def fn(acc: F32[R, C], x: F32[R, C]):
        s = f32(acc) + f32(x)
        return {"acc_out": F32(s)}

    compiled = _sleek_compile(fn, target=target, allow_spill=allow_spill)
    cache[key] = compiled
    return compiled


def _estimate_scalar_and_clip_bytes(
    param_specs: dict[str, tuple[tuple[int, ...], str]],
    *,
    max_grad_norm: float | None,
    has_step_u32: bool,
) -> int:
    """Compute exact bytes for the 10-slot scalar arena, optional ``step_u32``, and L2 clip scratch."""
    sc_layout = Layout([("scalars", list(_SCALAR_ITEMS))], align=16)
    extra = 4 if has_step_u32 else 0
    if max_grad_norm is not None:
        max_rows = 1
        for sh, _dt in param_specs.values():
            rows = int(math.prod(sh[:-1])) if len(sh) >= 2 else 1
            if rows > max_rows:
                max_rows = rows
        if max_rows > 1:
            extra += max_rows * 4
    return int(sc_layout.total) * 4 + extra


def _normalize_param_scales(
    param_names: tuple[str, ...],
    *,
    param_lr_scales: Mapping[str, float] | None = None,
    param_wd_scales: Mapping[str, float] | None = None,
    name: str = "StaticArenaOptimizer",
) -> tuple[dict[str, float], dict[str, float]]:
    """Validate and expand optional per-parameter LR / WD scale overrides for ``param_names``."""
    valid = set(param_names)

    def _expand(raw: Mapping[str, float] | None, label: str) -> dict[str, float]:
        out = {nm: 1.0 for nm in param_names}
        if raw is None:
            return out
        if not isinstance(raw, Mapping):
            raise TypeError(f"{name}: {label} must be a mapping[str, float] or None, got {type(raw).__name__}")
        unknown = sorted(k for k in raw if k not in valid)
        if unknown:
            raise ValueError(
                f"{name}: unknown parameter(s) in {label}: {unknown}; valid parameters: {sorted(valid)}"
            )
        for k, raw_v in raw.items():
            if isinstance(raw_v, bool):
                raise ValueError(f"{name}: {label}[{k!r}] must be a finite number >= 0.0, got bool {raw_v!r}")
            if not isinstance(raw_v, (int, float, np.integer, np.floating)):
                raise TypeError(
                    f"{name}: {label}[{k!r}] must be a real number >= 0.0, got {type(raw_v).__name__}"
                )
            v = float(raw_v)
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"{name}: {label}[{k!r}] must be finite and >= 0.0, got {raw_v!r}")
            out[k] = 0.0 if v == 0.0 else v
        return out

    return _expand(param_lr_scales, "param_lr_scales"), _expand(param_wd_scales, "param_wd_scales")


class StaticArenaOptimizer:
    """Public base class for static-arena, single-``CUDAGraph``-capturable Blackwell optimizers.

    Subclass contract for custom optimizers (compatible with ``ag.Trainer`` and zero-pickle checkpoints):
      1. Call ``self._init_base(params, name=..., lr=..., betas=..., eps=..., weight_decay=...,
         max_grad_norm=..., seed=..., use_hw_cvt_rs=..., allow_spill=..., locality_domain=...)``
         during ``__init__``.
      2. On CUDA (``not self.is_numpy``), allocate static ``sleek.arena.Arena`` state buffers
         (forwarding ``locality_domain=self.locality_domain``) and call
         ``self._init_gpu_scalars(alloc_step_u32=True)``.
      3. Set ``self.state_bytes`` (total optimizer state bytes) and optionally implement
         ``@staticmethod estimate_state_bytes(param_specs, *, max_grad_norm=None) -> int`` for
         pure-CPU ``Trainer.plan_memory(...)`` integration.
      4. Implement ``prepare(grads)``, ``step(grads, *, lr=None)``, ``state_dict()``,
         ``load_state_dict(state)``, and ``explain()``. During ``prepare`` / ``step``, call
         ``self._build_clip_ops``, ``self._build_tick_u32_callable``, and ``self._launch_clip_ops``
         for zero-sync ``CUDAGraph``-safe global L2 clipping and bias-correction ticks.
    """

    state_bytes: int = 0

    def _init_base(
        self,
        params: dict[str, Any],
        *,
        name: str,
        lr: float,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
        param_lr_scales: Mapping[str, float] | None = None,
        param_wd_scales: Mapping[str, float] | None = None,
        max_grad_norm: float | None = None,
        seed: int = 0,
        use_hw_cvt_rs: bool | None = None,
        allow_spill: bool = False,
        locality_domain: int | None = None,
    ) -> None:
        if not params:
            raise ValueError(f"{name} requires at least one parameter")
        if max_grad_norm is not None and float(max_grad_norm) <= 0.0:
            raise ValueError(f"max_grad_norm must be > 0, got {max_grad_norm}")

        self.params: dict[str, Any] = dict(params)
        self.param_names: tuple[str, ...] = tuple(self.params.keys())
        self.param_lr_scales, self.param_wd_scales = _normalize_param_scales(
            self.param_names,
            param_lr_scales=param_lr_scales,
            param_wd_scales=param_wd_scales,
            name=name,
        )
        self.lr: float = float(lr)
        self.beta1: float = float(betas[0])
        self.beta2: float = float(betas[1])
        self.eps: float = float(eps)
        self.weight_decay: float = float(weight_decay)
        self.max_grad_norm: float | None = None if max_grad_norm is None else float(max_grad_norm)
        self.seed: int = int(seed) & 0xFFFFFFFF
        self.use_hw_cvt_rs: bool | None = use_hw_cvt_rs
        self.allow_spill: bool = bool(allow_spill)
        self.locality_domain: int | None = locality_domain
        self.step_count: int = 0
        self.state_bytes: int = 0
        self._last_np_grad_norm: float = 0.0
        self._param_ids: dict[str, int] = {nm: idx + 1 for idx, nm in enumerate(self.param_names)}
        self._kernels: dict[tuple[Any, ...], Any] = {}
        self._bound_key: tuple[int, ...] | None = None
        self._bound_clip_ops: list[Any] = []
        self._bound_tick: Any = None
        self._bound_updates: list[Any] = []
        self._scalar_arena: Any = None
        self._step_buf: Any = None
        self._row_sq_buf: Any = None
        self._use_u32_tick: bool = False

        first = next(iter(self.params.values()))
        self.is_numpy: bool = isinstance(first, np.ndarray)

    def lr_scale_for(self, name: str) -> float:
        """Return the multiplicative learning-rate scale configured for parameter ``name``."""
        return self.param_lr_scales[name]

    def wd_scale_for(self, name: str) -> float:
        """Return the multiplicative weight-decay scale configured for parameter ``name``."""
        return self.param_wd_scales[name]

    def effective_wd_for(self, name: str) -> float:
        """Return the effective decoupled weight decay ``weight_decay * wd_scale_for(name)``."""
        return float(self.weight_decay * self.param_wd_scales[name])

    def _param_groups_explain_suffix(self) -> str:
        """Concise ``explain()`` clause when any parameter uses a non-unit LR or WD scale."""
        parts: list[str] = []
        n_lr = sum(1 for v in self.param_lr_scales.values() if v != 1.0)
        if n_lr:
            n_frozen = sum(1 for v in self.param_lr_scales.values() if v == 0.0)
            frz_s = f", frozen={n_frozen}" if n_frozen else ""
            parts.append(f"lr_scaled={n_lr}{frz_s}")
        n_wd = sum(1 for v in self.param_wd_scales.values() if v != 1.0)
        if n_wd:
            n_nowd = sum(1 for v in self.param_wd_scales.values() if v == 0.0)
            nowd_s = f", no_wd={n_nowd}" if n_nowd else ""
            parts.append(f"wd_scaled={n_wd}{nowd_s}")
        return f", param_groups=({'; '.join(parts)})" if parts else ""

    @property
    def total_params(self) -> int:
        """Total scalar parameter count managed by this optimizer."""
        return sum(int(v.size) if self.is_numpy else int(v.numel()) for v in self.params.values())

    @property
    def bytes_per_param(self) -> float:
        """Exact optimizer state footprint in bytes per managed parameter."""
        return float(self.state_bytes) / float(max(1, self.total_params))

    @staticmethod
    def estimate_scalar_and_clip_bytes(
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        *,
        max_grad_norm: float | None = None,
        has_step_u32: bool = True,
    ) -> int:
        """Compute exact bytes for the static scalar arena, optional ``step_u32``, and L2 clip scratch."""
        return _estimate_scalar_and_clip_bytes(
            param_specs,
            max_grad_norm=max_grad_norm,
            has_step_u32=has_step_u32,
        )

    @staticmethod
    def compile_tick_u32_cubin(
        target: str,
        with_clip: bool,
        allow_spill: bool = False,
    ) -> tuple[str, bytes, dict[str, int], str]:
        """Compile & spill-check the shared 1-thread GPU ``tick_u32`` kernel for ``target``."""
        return compile_tick_u32_cubin(target, with_clip, allow_spill)

    @staticmethod
    def precompile_shared_kernels(
        cache: dict[tuple[Any, ...], Any],
        param_specs: dict[str, tuple[tuple[int, ...], str]],
        grad_specs: dict[str, tuple[tuple[int, ...], str]] | None = None,
        *,
        target: str,
        max_grad_norm: float | None = None,
        use_u32_tick: bool = True,
        allow_spill: bool = False,
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile shared ``tick_u32`` and L2 grad-norm clipping kernels on CPU into ``cache``."""
        g_specs = grad_specs or param_specs
        with_clip = max_grad_norm is not None
        if use_u32_tick:
            cache[("tick_u32", target, with_clip)] = compile_tick_u32_cubin(target, with_clip, allow_spill)
        if with_clip:
            _make_accum_scalar_kernel(cache, target=target, allow_spill=allow_spill)
            for nm in param_specs:
                gsh, dt_g = g_specs[nm]
                g_rows = int(math.prod(gsh[:-1])) if len(gsh) > 1 else 1
                g_cols = int(gsh[-1])
                _make_row_sumsq_kernel(
                    cache,
                    dt_g=dt_g,
                    rows=g_rows,
                    cols=g_cols,
                    target=target,
                    allow_spill=allow_spill,
                )
                if g_rows > 1:
                    _make_sum_1d_kernel(cache, cols=g_rows, target=target, allow_spill=allow_spill)
        return cache

    def _init_gpu_scalars(self, *, alloc_step_u32: bool) -> None:
        """Allocate the 10-slot 16-byte-aligned scalar arena, optional ``step_u32``, and clip scratch on GPU."""
        import sleek

        sc_layout = Layout([("scalars", list(_SCALAR_ITEMS))], align=16)
        self._scalar_arena = Arena(
            sc_layout,
            {"s": sleek.float32},
            device="cuda",
            locality_domain=self.locality_domain,
        )
        self._s_lr = self._scalar_arena.view("s", "lr")
        self._s_b1p = self._scalar_arena.view("s", "b1p")
        self._s_b2p = self._scalar_arena.view("s", "b2p")
        self._s_inv_bc1 = self._scalar_arena.view("s", "inv_bc1")
        self._s_inv_bc2 = self._scalar_arena.view("s", "inv_bc2")
        self._s_inv_bc2_next = self._scalar_arena.view("s", "inv_bc2_next")
        self._s_grad_norm = self._scalar_arena.view("s", "grad_norm")
        self._s_clip_scale = self._scalar_arena.view("s", "clip_scale")
        self._s_total_sq = self._scalar_arena.view("s", "total_sq")
        self._s_param_sq = self._scalar_arena.view("s", "param_sq")

        self._s_lr.fill_(self.lr)
        self._s_b1p.fill_(1.0)
        self._s_b2p.fill_(1.0)
        self._s_inv_bc1.fill_(1.0)
        self._s_inv_bc2.fill_(1.0)
        self._s_inv_bc2_next.fill_(1.0)
        self._s_grad_norm.fill_(0.0)
        self._s_clip_scale.fill_(1.0)
        self._s_total_sq.fill_(0.0)
        self._s_param_sq.fill_(0.0)

        self._use_u32_tick = bool(alloc_step_u32)
        if alloc_step_u32:
            self._step_buf = sleek.zeros(
                (1,),
                dtype=sleek.uint32,
                device="cuda",
                locality_domain=self.locality_domain,
            )
        else:
            self._step_buf = None

        self._row_sq_buf = None
        if self.max_grad_norm is not None:
            max_rows = max(int(_to_2d(v).shape[0]) for v in self.params.values())
            if max_rows > 1:
                self._row_sq_buf = sleek.zeros(
                    max_rows,
                    dtype=sleek.float32,
                    device="cuda",
                    locality_domain=self.locality_domain,
                )

    def set_lr(self, lr: float) -> None:
        """Update the learning rate on device (graph-safe; no CUDA graph recapture required)."""
        self.lr = float(lr)
        if not self.is_numpy:
            self._s_lr.fill_(self.lr)

    def grad_norm(self) -> float:
        """Return the last computed global L2 gradient norm (requires ``max_grad_norm`` to be set)."""
        if self.is_numpy:
            return float(self._last_np_grad_norm)
        return float(self._s_grad_norm.cpu().numpy().reshape(-1)[0])

    def reset_step_state(self) -> None:
        """Reset bias-correction step counter and device powers ``(b1^t, b2^t)`` to ``t = 0``."""
        self.step_count = 0
        if not self.is_numpy:
            if self._step_buf is not None:
                self._step_buf.fill_(0)
            self._s_b1p.fill_(1.0)
            self._s_b2p.fill_(1.0)
            self._s_inv_bc1.fill_(1.0)
            self._s_inv_bc2.fill_(1.0)
            self._s_inv_bc2_next.fill_(1.0)
            self._s_grad_norm.fill_(0.0)
            self._s_clip_scale.fill_(1.0)

    def _build_clip_ops(self, grads: dict[str, Any], *, target: str | None) -> list[Any]:
        """Pre-bind global L2 gradient norm reduction ops into a zero-allocation launch list."""
        clip_ops: list[Any] = []
        if self.max_grad_norm is None:
            return clip_ops
        k_acc = _make_accum_scalar_kernel(self._kernels, target=target, allow_spill=self.allow_spill)
        tot_2d = self._s_total_sq.view(1, 1)
        psq_2d = self._s_param_sq.view(1, 1)
        bound_acc = k_acc.prepare(acc=tot_2d, x=psq_2d, acc_out=tot_2d)
        for nm in self.param_names:
            g2 = _to_2d(grads[nm])
            rows, cols = int(g2.shape[0]), int(g2.shape[1])
            dt_g = str(grads[nm].dtype.name)
            k_ss = _make_row_sumsq_kernel(
                self._kernels,
                dt_g=dt_g,
                rows=rows,
                cols=cols,
                target=target,
                allow_spill=self.allow_spill,
            )
            if rows == 1:
                clip_ops.append(k_ss.prepare(g=g2, row_sq=self._s_param_sq))
            else:
                rsq_slice = self._row_sq_buf[:rows]
                k_s1 = _make_sum_1d_kernel(
                    self._kernels,
                    cols=rows,
                    target=target,
                    allow_spill=self.allow_spill,
                )
                clip_ops.append(k_ss.prepare(g=g2, row_sq=rsq_slice))
                clip_ops.append(k_s1.prepare(x=rsq_slice.view(1, rows), y=self._s_param_sq))
            clip_ops.append(bound_acc)
        return clip_ops

    def _launch_clip_ops(self) -> None:
        if self.max_grad_norm is not None:
            self._s_total_sq.fill_(0.0)
            for op in self._bound_clip_ops:
                op()

    def _build_tick_u32_callable(self, *, target: str) -> Callable[[], None]:
        """Build a zero-argument callable launching the pure-PTX ``tick_u32`` kernel."""
        with_clip = self.max_grad_norm is not None
        tk_name, tk_cubin, _, _ = compile_tick_u32_cubin(target, with_clip, self.allow_spill)
        tk_nk = get_native_kernel("optim", ("tick_u32", target, with_clip), tk_name, tk_cubin)
        if with_clip:
            tick_args: list[Any] = [
                self._step_buf,
                self._s_b1p,
                self._s_b2p,
                self._s_inv_bc1,
                self._s_inv_bc2,
                self._s_inv_bc2_next,
                self._s_total_sq,
                self._s_grad_norm,
                self._s_clip_scale,
                ("f32", float(self.max_grad_norm)),
                ("f32", self.beta1),
                ("f32", self.beta2),
            ]
        else:
            tick_args = [
                self._step_buf,
                self._s_b1p,
                self._s_b2p,
                self._s_inv_bc1,
                self._s_inv_bc2,
                self._s_inv_bc2_next,
                ("f32", self.beta1),
                ("f32", self.beta2),
            ]
        return lambda _nk=tk_nk, _a=tick_args: _nk.launch((1, 1, 1), (1, 1, 1), _a)

    def _gpu_scalar_state_dict(self) -> dict[str, np.ndarray]:
        """Read live GPU scalar state (including device ``_step_buf`` when present) into host NumPy arrays."""
        import sleek

        sleek.cuda.synchronize()
        step_val = (
            int(self._step_buf.cpu().numpy().reshape(-1)[0])
            if self._step_buf is not None
            else int(self.step_count)
        )
        return {
            "step_count": np.array([step_val], dtype=np.int64),
            "lr": np.array([float(self._s_lr.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "b1p": np.array([float(self._s_b1p.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "b2p": np.array([float(self._s_b2p.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "inv_bc1": np.array([float(self._s_inv_bc1.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "inv_bc2": np.array([float(self._s_inv_bc2.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "inv_bc2_next": np.array([float(self._s_inv_bc2_next.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "grad_norm": np.array([float(self._s_grad_norm.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
            "clip_scale": np.array([float(self._s_clip_scale.cpu().numpy().reshape(-1)[0])], dtype=np.float32),
        }

    def _load_gpu_scalar_state(self, state: dict[str, np.ndarray], *, step_val: int, lr_val: float) -> None:
        """Restore device scalar buffers in-place (preserving ``CUDAGraph`` pointer bindings)."""
        b1p = (
            float(np.asarray(state["b1p"]).reshape(-1)[0])
            if "b1p" in state
            else (self.beta1**step_val if step_val > 0 else 1.0)
        )
        b2p = (
            float(np.asarray(state["b2p"]).reshape(-1)[0])
            if "b2p" in state
            else (self.beta2**step_val if step_val > 0 else 1.0)
        )
        inv_bc1 = (
            float(np.asarray(state["inv_bc1"]).reshape(-1)[0])
            if "inv_bc1" in state
            else (1.0 / (1.0 - b1p) if step_val > 0 else 1.0)
        )
        inv_bc2 = (
            float(np.asarray(state["inv_bc2"]).reshape(-1)[0])
            if "inv_bc2" in state
            else (1.0 / (1.0 - b2p) if step_val > 0 else 1.0)
        )
        inv_bc2_next = (
            float(np.asarray(state["inv_bc2_next"]).reshape(-1)[0])
            if "inv_bc2_next" in state
            else (1.0 / (1.0 - b2p * self.beta2))
        )
        gn = float(np.asarray(state["grad_norm"]).reshape(-1)[0]) if "grad_norm" in state else 0.0
        cs = float(np.asarray(state["clip_scale"]).reshape(-1)[0]) if "clip_scale" in state else 1.0

        if self._step_buf is not None:
            self._step_buf.fill_(step_val)
        self._s_lr.fill_(lr_val)
        self._s_b1p.fill_(b1p)
        self._s_b2p.fill_(b2p)
        self._s_inv_bc1.fill_(inv_bc1)
        self._s_inv_bc2.fill_(inv_bc2)
        self._s_inv_bc2_next.fill_(inv_bc2_next)
        self._s_grad_norm.fill_(gn)
        self._s_clip_scale.fill_(cs)

    def _compute_np_clip_scale(self, grads: dict[str, Any], *, dtype: Any = np.float64) -> float:
        """Compute NumPy global L2 gradient norm & clip scale and record ``_last_np_grad_norm``."""
        if self.max_grad_norm is None:
            return 1.0
        total_sq = 0.0
        for nm in self.param_names:
            g_raw = grads[nm]
            g_arr = (
                bf16_u16_to_f32(g_raw).astype(dtype)
                if isinstance(g_raw, np.ndarray) and g_raw.dtype == np.uint16
                else np.asarray(g_raw, dtype=dtype)
            )
            total_sq += float(np.sum(g_arr * g_arr))
        gn = math.sqrt(total_sq)
        self._last_np_grad_norm = gn
        if gn > self.max_grad_norm:
            return self.max_grad_norm / (gn + 1e-6)
        return 1.0

    def prepare(self, grads: dict[str, Any]) -> None:
        """Compile and pre-bind GPU launch handles for ``grads`` without mutating weights."""
        raise NotImplementedError

    def step(self, grads: dict[str, Any], *, lr: float | None = None) -> None:
        """Apply one optimizer step in-place across all managed parameters."""
        raise NotImplementedError

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize optimizer state into a flat dict of pure NumPy arrays (zero pickle)."""
        raise NotImplementedError

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        """Restore optimizer state in-place into static buffers (CUDAGraph-safe)."""
        raise NotImplementedError

    def explain(self) -> str:
        """Human-readable summary of optimizer configuration and exact state byte budget."""
        grp_s = self._param_groups_explain_suffix()
        return (
            f"{type(self).__name__}(params={len(self.param_names)}, elems={self.total_params:,}, "
            f"lr={self.lr:g}{grp_s}, state_bytes={self.state_bytes:,} B ({self.bytes_per_param:.3f} B/param))"
        )


__all__ = [
    "StaticArenaOptimizer",
    "_SCALAR_ITEMS",
    "_dsl_type",
    "_estimate_scalar_and_clip_bytes",
    "_make_accum_scalar_kernel",
    "_make_row_sumsq_kernel",
    "_make_sum_1d_kernel",
    "_normalize_param_scales",
    "_to_2d",
]
