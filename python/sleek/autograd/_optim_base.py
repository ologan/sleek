# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public static-arena GPU optimizer base class, L2 grad-norm clipping, and scalar/tick helpers.

Provides ``StaticArenaOptimizer``, the public base class inherited by ``sleek.autograd.AdamW`` and
available to external custom optimizers (e.g. quantized / low-bit / second-order optimizers) so they
automatically get:
  - 16-byte-aligned static device scalar arena (``lr``, ``b1p``, ``b2p``, ``inv_bc1``, ``inv_bc2``,
    ``inv_bc2_next``, ``grad_norm``, ``clip_scale``, ``total_sq``, ``param_sq``),
  - optional device ``uint32`` step counter + CuTe DSL Layer-2 AOT 1-thread ``tick_u32`` kernel (zero host syncs),
  - fused GPU global L2 gradient-norm reduction & clipping,
  - ``set_lr``, ``grad_norm``, ``reset_step_state``, ``bytes_per_param``, ``locality_domain``,
  - ``CUDAGraph``-safe in-place scalar serialization / restoration, and
  - CPU-only AOT precompilation helpers for shared clip and ``tick_u32`` kernels.
"""
# NOTE: Omit `from __future__ import annotations` so Sleek `@kernel` decorators see live tensor-type annotations.
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import numpy as np

from .. import _cpu_budget
from .._aot import dsl_ptx_for
from .._compile import compile as _sleek_compile
from .._dtype import bf16_u16_to_f32
from ..arena import Arena, Layout
from ..ptx import (
    resolve_target as _resolve_target,
    supports_pdl,
)
from ._cute_optim import (
    CuteScalarLaunch,
    _aot_to_cubin_tuple,
    _extract_ptx_entry_name,
    clear_cute_optim_aot_cache,
    compile_grad_scaler_tick_aot,
    compile_mt_grad_sumsq_s1_aot,
    compile_mt_grad_sumsq_s2_aot,
    compile_tick_u32_aot,
    precompile_optim_aot_batch,
    spec_grad_scaler_tick_aot,
    spec_mt_grad_sumsq_s1_aot,
    spec_mt_grad_sumsq_s2_aot,
    spec_seed_loss_scale_aot,
    spec_tick_u32_aot,
)
from ._kernels._common import cached_cubin
from ._mt_desc import (
    MT_CHUNK_ELEMS,
    MT_MAX_BLOCKS,
    MT_THREADS,
    can_use_mt_descriptors,
    pack_mt_descriptors,
    upload_mt_descriptors,
)
from ._sr_cute import compile_tick_u32_cubin

MAX_OPTIM_KERNEL_CACHE = 512
_GLOBAL_OPTIM_CACHE_LOCK = threading.RLock()
_GLOBAL_OPTIM_KERNEL_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

_MT_CLIP_CHUNK_ELEMS = MT_CHUNK_ELEMS
_MT_CLIP_THREADS = MT_THREADS
_MT_CLIP_MAX_BLOCKS = MT_MAX_BLOCKS


def _optim_device_id() -> int:
    """Return active CUDA device ordinal without initializing CUDA."""
    try:
        from .. import cuda

        if cuda.is_initialized():
            return int(cuda.current_device())
    except Exception:
        pass
    try:
        return int(os.environ.get("SLEEK_CUDA_DEVICE", "0") or 0)
    except ValueError:
        return 0


def _optim_env_context() -> tuple[int, str, str]:
    return (
        _optim_device_id(),
        os.environ.get("SLEEK_LINEINFO", ""),
        os.environ.get("SLEEK_PTXAS_ACF", ""),
    )


def _optim_target_key(target: str | None) -> str | None:
    if target is not None:
        return str(target)
    try:
        return str(_resolve_target(None))
    except Exception:
        return None


def _global_optim_cache_key(
    target: str | None,
    allow_spill: bool,
    key: tuple[Any, ...],
) -> tuple[Any, ...]:
    dev_id, lineinfo, acf = _optim_env_context()
    return (_optim_target_key(target), dev_id, lineinfo, acf, bool(allow_spill), key)


def _get_or_compile_optim_kernel(
    cache: dict[tuple[Any, ...], Any],
    key: tuple[Any, ...],
    *,
    target: str | None,
    allow_spill: bool,
    build_fn: Callable[[], Any],
):
    hit = cache.get(key)
    if hit is not None:
        return hit
    gkey = _global_optim_cache_key(target, allow_spill, key)
    with _GLOBAL_OPTIM_CACHE_LOCK:
        ghit = _GLOBAL_OPTIM_KERNEL_CACHE.get(gkey)
        if ghit is not None:
            _GLOBAL_OPTIM_KERNEL_CACHE.move_to_end(gkey)
    if ghit is not None:
        cache[key] = ghit
        return ghit
    compiled = build_fn()
    with _GLOBAL_OPTIM_CACHE_LOCK:
        existing = _GLOBAL_OPTIM_KERNEL_CACHE.setdefault(gkey, compiled)
        _GLOBAL_OPTIM_KERNEL_CACHE.move_to_end(gkey)
        while len(_GLOBAL_OPTIM_KERNEL_CACHE) > MAX_OPTIM_KERNEL_CACHE:
            _GLOBAL_OPTIM_KERNEL_CACHE.popitem(last=False)
    cache[key] = existing
    return existing


def clear_optim_kernel_cache() -> int:
    """Clear the process-wide optimizer GPU kernel cache and return the number of cleared entries."""
    with _GLOBAL_OPTIM_CACHE_LOCK:
        n = len(_GLOBAL_OPTIM_KERNEL_CACHE)
        _GLOBAL_OPTIM_KERNEL_CACHE.clear()
    n += clear_cute_optim_aot_cache()
    return n


def generate_mt_grad_sumsq_s1_ptx(*, target: str, pdl: bool = True) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for Stage-1 persistent MT global L2 grad sumsq."""
    art = compile_mt_grad_sumsq_s1_aot(target=target, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


def generate_mt_grad_sumsq_s2_ptx(*, target: str, pdl: bool = True) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for Stage-2 1-CTA deterministic reducer."""
    art = compile_mt_grad_sumsq_s2_aot(target=target, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


@cached_cubin(maxsize=32)
def compile_mt_grad_sumsq_s1_cubin(
    target: str,
    allow_spill: bool = False,
    pdl: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint CuTe DSL Stage-1 multi-tensor L2 grad-norm kernel."""
    art = compile_mt_grad_sumsq_s1_aot(target=target, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=48)


@cached_cubin(maxsize=32)
def compile_mt_grad_sumsq_s2_cubin(
    target: str,
    allow_spill: bool = False,
    pdl: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint CuTe DSL Stage-2 multi-tensor L2 grad-norm reducer."""
    art = compile_mt_grad_sumsq_s2_aot(target=target, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=32)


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
    ("seed", (1,)),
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

    def _build():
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

        return _sleek_compile(fn, target=target, allow_spill=allow_spill)

    return _get_or_compile_optim_kernel(cache, key, target=target, allow_spill=allow_spill, build_fn=_build)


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

    def _build():
        from ..dsl import F32, dims, ex, f32, kernel

        R, C = dims(R=1, C=cols)
        pins = [({"reduce.vec": 1}, "narrow width")] if narrow else ()

        @kernel(name=f"ag_opt_sum1d_f32{'_s1' if narrow else ''}", pins=pins)
        def fn(x: F32[R, C]):
            s = ex.sum(f32(x))
            return {"y": F32(s)}

        return _sleek_compile(fn, target=target, allow_spill=allow_spill)

    return _get_or_compile_optim_kernel(cache, key, target=target, allow_spill=allow_spill, build_fn=_build)


def _make_accum_scalar_kernel(
    cache: dict[tuple[Any, ...], Any],
    *,
    target: str | None,
    allow_spill: bool,
):
    """1-element in-place scalar accumulation ``acc[0] += x[0]``."""
    key = ("accum_scalar",)

    def _build():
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

        return _sleek_compile(fn, target=target, allow_spill=allow_spill)

    return _get_or_compile_optim_kernel(cache, key, target=target, allow_spill=allow_spill, build_fn=_build)


def _estimate_scalar_and_clip_bytes(
    param_specs: dict[str, tuple[tuple[int, ...], str]],
    *,
    max_grad_norm: float | None,
    has_step_u32: bool,
    has_grad_scaler: bool = False,
) -> int:
    """Compute exact bytes for the 11-slot scalar arena, optional ``step_u32``, and L2 clip scratch."""
    sc_layout = Layout([("scalars", list(_SCALAR_ITEMS))], align=16)
    extra = 4 if (has_step_u32 or has_grad_scaler) else 0
    if max_grad_norm is not None or has_grad_scaler:
        all_mt = len(param_specs) > 0 and all(
            str(dt) in ("float32", "bfloat16", "float16") for _sh, dt in param_specs.values()
        )
        if all_mt:
            total_chunks = sum(
                (int(math.prod(sh)) + _MT_CLIP_CHUNK_ELEMS - 1) // _MT_CLIP_CHUNK_ELEMS
                for sh, _dt in param_specs.values()
                if int(math.prod(sh)) > 0
            )
            num_blocks = min(total_chunks, _MT_CLIP_MAX_BLOCKS) if total_chunks > 0 else 0
            # desc_gpu (16B/tensor) + ends_gpu (4B/tensor) + part_sq_gpu (4B/block)
            extra += len(param_specs) * 20 + num_blocks * 4
        else:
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
      4. Implement ``prepare(grads)``, ``step(grads, *, lr=None)``, ``reset_state()``,
         ``state_dict()``, ``load_state_dict(state)``, and ``explain()``. During ``prepare`` /
         ``step``, call ``self._build_clip_ops``, ``self._build_tick_u32_callable``, and
         ``self._launch_clip_ops`` for zero-sync ``CUDAGraph``-safe global L2 clipping and
         bias-correction ticks. ``reset_state()`` MUST be overridden by every subclass (even
         stateless subclasses should explicitly call ``self.reset_step_state()``) so
         ``Trainer.reset_weights(...)`` never silently leaks stale state arenas.
    """

    state_bytes: int = 0
    _supports_fused_grad_scale: bool | None = None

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
        enable_pdl: bool = True,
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
        self.enable_pdl: bool = bool(enable_pdl)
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
        self._s_seed: Any = None
        self._step_buf: Any = None
        self._row_sq_buf: Any = None
        self._clip_desc_buf: Any = None
        self._clip_ends_buf: Any = None
        self._clip_part_sq_buf: Any = None
        self._clip_uses_fused: bool = False
        self._use_u32_tick: bool = False
        self._grad_scale: float = 1.0
        self._tick_bound_via_u32: bool = False
        self._tick_uses_grad_scale: bool = False
        self._bound_tick_target: str | None = None
        self._grad_scaler: Any = None
        self._scaler_reset_externally: bool = False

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
        has_grad_scaler: bool = False,
    ) -> int:
        """Compute exact bytes for the static scalar arena, optional ``step_u32``, and L2 clip scratch."""
        return _estimate_scalar_and_clip_bytes(
            param_specs,
            max_grad_norm=max_grad_norm,
            has_step_u32=has_step_u32,
            has_grad_scaler=has_grad_scaler,
        )

    @staticmethod
    def compile_tick_u32_cubin(
        target: str,
        with_clip: bool,
        allow_spill: bool = False,
        with_grad_scale: bool = False,
        pdl: bool = True,
    ) -> tuple[str, bytes, dict[str, int], str]:
        """Compile & spill-check the shared 1-thread GPU ``tick_u32`` kernel for ``target``."""
        return compile_tick_u32_cubin(target, with_clip, allow_spill, with_grad_scale, pdl=pdl)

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
        enable_pdl: bool = True,
        with_grad_scaler: bool = False,
    ) -> dict[tuple[Any, ...], Any]:
        """Precompile shared ``tick_u32`` and L2 grad-norm clipping kernels in parallel on CPU into ``cache``."""
        g_specs = grad_specs or param_specs
        with_clip = max_grad_norm is not None
        need_sumsq = with_clip or bool(with_grad_scaler)
        all_mt = need_sumsq and len(param_specs) > 0 and all(
            str(g_specs[nm][1]) in ("float32", "bfloat16", "float16") for nm in param_specs
        )
        eff_pdl = bool(enable_pdl)

        aot_specs: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        aot_entries: list[tuple[tuple[Any, ...], Callable[[], tuple[str, bytes, dict[str, int], str]]]] = []
        if use_u32_tick:
            aot_specs.append(
                spec_tick_u32_aot(target=target, with_clip=with_clip, with_grad_scale=False, pdl=eff_pdl, allow_spill=allow_spill)
            )
            aot_specs.append(
                spec_tick_u32_aot(target=target, with_clip=with_clip, with_grad_scale=True, pdl=eff_pdl, allow_spill=allow_spill)
            )
            tk_key = ("tick_u32", target, with_clip) if eff_pdl else ("tick_u32", target, with_clip, False)
            tk_gs_key = (
                ("tick_u32_gscale", target, with_clip)
                if eff_pdl
                else ("tick_u32_gscale", target, with_clip, False)
            )
            aot_entries.append(
                (
                    tk_key,
                    lambda: compile_tick_u32_cubin(target, with_clip, allow_spill, pdl=eff_pdl),
                )
            )
            aot_entries.append(
                (
                    tk_gs_key,
                    lambda: compile_tick_u32_cubin(target, with_clip, allow_spill, with_grad_scale=True, pdl=eff_pdl),
                )
            )
        if with_grad_scaler:
            from ._grad_scaler import (
                compile_grad_scaler_tick_cubin,
                compile_seed_loss_scale_cubin,
            )

            aot_specs.append(spec_grad_scaler_tick_aot(target=target, pdl=eff_pdl, allow_spill=allow_spill))
            aot_specs.append(spec_seed_loss_scale_aot(target=target, pdl=eff_pdl, allow_spill=allow_spill))
            aot_entries.append(
                (
                    ("grad_scaler_tick", target, eff_pdl),
                    lambda: compile_grad_scaler_tick_cubin(target, allow_spill, pdl=eff_pdl),
                )
            )
            aot_entries.append(
                (
                    ("seed_loss_scale_f32", target, eff_pdl),
                    lambda: compile_seed_loss_scale_cubin(target, allow_spill, pdl=eff_pdl),
                )
            )
        if need_sumsq and all_mt:
            aot_specs.append(spec_mt_grad_sumsq_s1_aot(target=target, pdl=eff_pdl, allow_spill=allow_spill))
            aot_specs.append(spec_mt_grad_sumsq_s2_aot(target=target, pdl=eff_pdl, allow_spill=allow_spill))
            s1_key = ("mt_grad_sumsq_s1", target) if eff_pdl else ("mt_grad_sumsq_s1", target, False)
            s2_key = ("mt_grad_sumsq_s2", target) if eff_pdl else ("mt_grad_sumsq_s2", target, False)
            aot_entries.append(
                (
                    s1_key,
                    lambda: compile_mt_grad_sumsq_s1_cubin(target, allow_spill, pdl=eff_pdl),
                )
            )
            aot_entries.append(
                (
                    s2_key,
                    lambda: compile_mt_grad_sumsq_s2_cubin(target, allow_spill, pdl=eff_pdl),
                )
            )

        if aot_specs:
            precompile_optim_aot_batch(aot_specs)
            for ckey, fetch_fn in aot_entries:
                cache[ckey] = fetch_fn()

        if need_sumsq and not all_mt:
            kernel_tasks: dict[tuple[Any, ...], Callable[[dict[tuple[Any, ...], Any]], Any]] = {}
            kernel_tasks[("accum_scalar",)] = lambda c: _make_accum_scalar_kernel(
                c, target=target, allow_spill=allow_spill
            )
            for nm in param_specs:
                gsh, dt_g = g_specs[nm]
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

    def _init_gpu_scalars(self, *, alloc_step_u32: bool) -> None:
        """Allocate the 11-slot 16-byte-aligned scalar arena, optional ``step_u32``, and clip scratch on GPU."""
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
        self._s_seed = self._scalar_arena.view("s", "seed").view(sleek.uint32)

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
        self._s_seed.fill_(self.seed)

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
            needs_legacy_buf = any(
                str(v.dtype.name) not in ("float32", "bfloat16", "float16") for v in self.params.values()
            )
            if needs_legacy_buf:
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

    def set_seed(self, seed: int) -> None:
        """Update the stochastic-rounding RNG seed on device (graph-safe; no CUDA graph recapture required)."""
        self.seed = int(seed) & 0xFFFFFFFF
        if not self.is_numpy and self._s_seed is not None:
            self._s_seed.fill_(self.seed)

    @property
    def grad_scale(self) -> float:
        """Multiplicative gradient scale folded into ``tick_u32`` / ``_s_clip_scale`` (default ``1.0``)."""
        return float(self._grad_scale)

    @property
    def supports_fused_grad_scale(self) -> bool:
        """Return True when this optimizer unconditionally applies ``_s_clip_scale`` and supports tick-folded scaling.

        Subclasses supporting tick-folded ``grad_scale`` should override this property to return ``True``.
        """
        explicit = getattr(self, "_supports_fused_grad_scale", None)
        if explicit is not None:
            return bool(explicit)
        return False

    @property
    def tick_uses_grad_scale(self) -> bool:
        """Return True when the currently bound GPU tick kernel folds ``grad_scale`` into ``_s_clip_scale``."""
        return bool(self._tick_uses_grad_scale)

    def can_use_fused_grad_scale_after_prepare(self) -> bool:
        """Return True when ``prepare(grads)`` bound ``_build_tick_u32_callable`` and every update reads ``_s_clip_scale``."""
        if type(self).supports_fused_grad_scale is not StaticArenaOptimizer.supports_fused_grad_scale:
            return bool(self.supports_fused_grad_scale)
        explicit = getattr(self, "_supports_fused_grad_scale", None)
        if explicit is not None:
            return bool(explicit)
        if self.is_numpy or not self._tick_bound_via_u32 or self._bound_tick_target is None:
            return False
        cs = getattr(self, "_s_clip_scale", None)
        if cs is None or not self._bound_updates:
            return False
        for upd in self._bound_updates:
            if isinstance(upd, tuple) and len(upd) >= 4 and isinstance(upd[3], (list, tuple)):
                if not any(arg is cs for arg in upd[3]):
                    return False
            else:
                return False
        return True

    def _can_use_fused_grad_scale_after_prepare(self) -> bool:
        """Deprecated alias for :meth:`can_use_fused_grad_scale_after_prepare`."""
        return self.can_use_fused_grad_scale_after_prepare()

    def set_grad_scale(self, grad_scale: float) -> None:
        """Configure scalar ``grad_scale`` (e.g. ``1 / micro_steps``) folded into ``tick_u32`` & ``_s_clip_scale``."""
        if isinstance(grad_scale, bool) or not isinstance(grad_scale, (int, float, np.integer, np.floating)):
            raise TypeError(f"grad_scale must be a finite positive float, got {type(grad_scale).__name__}")
        val = float(grad_scale)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"grad_scale must be finite and > 0.0, got {grad_scale!r}")
        prev = float(self._grad_scale)
        self._grad_scale = val
        if self.is_numpy:
            return
        cs = getattr(self, "_s_clip_scale", None)
        if cs is not None:
            cs.fill_(val)
        if val != 1.0 and not self._use_u32_tick:
            import sleek

            if self._step_buf is None:
                self._step_buf = sleek.zeros(
                    (1,),
                    dtype=sleek.uint32,
                    device="cuda",
                    locality_domain=self.locality_domain,
                )
                if self.step_count > 0:
                    self._step_buf.fill_(int(self.step_count))
            self._use_u32_tick = True
            self._bound_key = None
            self._bound_tick = None
            self._tick_uses_grad_scale = False
            return
        if val != prev:
            if self._tick_bound_via_u32 and self._bound_tick_target is not None and self._bound_key is not None:
                if self._has_active_grad_scaler():
                    self._bound_tick = self._build_scaler_tick_callable(target=self._bound_tick_target)
                else:
                    self._bound_tick = self._build_tick_u32_callable(target=self._bound_tick_target)
            else:
                self._bound_key = None
                self._bound_tick = None
                self._tick_uses_grad_scale = False

    @property
    def grad_scaler(self) -> Any:
        """Bound :class:`GradScaler` instance (or ``None`` when dynamic loss scaling is not attached)."""
        return self._grad_scaler

    def _has_active_grad_scaler(self) -> bool:
        sc = self._grad_scaler
        return sc is not None and bool(getattr(sc, "enabled", False))

    def bind_grad_scaler(self, scaler: Any) -> None:
        """Bind (or detach when ``None``) a zero-host-sync :class:`GradScaler` to this optimizer."""
        from ._grad_scaler import GradScaler

        if scaler is not None and not isinstance(scaler, GradScaler):
            raise TypeError(f"bind_grad_scaler: expected GradScaler or None, got {type(scaler).__name__}")
        self._grad_scaler = scaler
        self._scaler_reset_externally = False
        if scaler is not None:
            scaler.bind(device="cpu" if self.is_numpy else "cuda", locality_domain=self.locality_domain)
            if (not self.is_numpy) and scaler.enabled:
                if self._step_buf is None:
                    import sleek

                    self._step_buf = sleek.zeros(
                        (1,),
                        dtype=sleek.uint32,
                        device="cuda",
                        locality_domain=self.locality_domain,
                    )
                    if self.step_count > 0:
                        self._step_buf.fill_(int(self.step_count))
                self._use_u32_tick = True
        self._bound_key = None
        self._bound_tick = None
        self._tick_uses_grad_scale = False

    def grad_norm(self) -> float:
        """Return the last computed global L2 gradient norm (requires ``max_grad_norm`` to be set)."""
        if self.is_numpy:
            return float(self._last_np_grad_norm)
        return float(self._s_grad_norm.cpu().numpy().reshape(-1)[0])

    def reset_step_state(self) -> None:
        """Reset bias-correction step counter and device powers ``(b1^t, b2^t)`` to ``t = 0``."""
        self.step_count = 0
        self._last_np_grad_norm = 0.0
        if not self.is_numpy:
            if self._step_buf is not None:
                self._step_buf.fill_(0)
            self._s_b1p.fill_(1.0)
            self._s_b2p.fill_(1.0)
            self._s_inv_bc1.fill_(1.0)
            self._s_inv_bc2.fill_(1.0)
            self._s_inv_bc2_next.fill_(1.0)
            self._s_grad_norm.fill_(0.0)
            self._s_clip_scale.fill_(float(self._grad_scale))
            self._s_total_sq.fill_(0.0)
            self._s_param_sq.fill_(0.0)

    def reset_state(self) -> None:
        """Reset all optimizer state buffers and step counters in-place (preserving ``CUDAGraph`` pointers).

        Subclasses owning state arenas (e.g., moments, quantized states, or FP32 master weights)
        MUST override this method to zero moments and resynchronize master copies from ``self.params``
        (stateless subclasses should explicitly delegate to ``self.reset_step_state()``).
        """
        raise NotImplementedError(
            f"Subclasses owning state arenas must override reset_state() "
            f"({type(self).__name__} did not override reset_state(); call self.reset_step_state() if stateless)"
        )

    def _build_clip_ops(self, grads: dict[str, Any], *, target: str | None) -> list[Any]:
        """Pre-bind global L2 gradient norm & ``GradScaler`` Inf/NaN reduction ops into a zero-allocation launch list.

        When all gradients are contiguous CUDA ``float32``, ``bfloat16``, or ``float16`` tensors,
        collapses ``O(num_params)`` per-tensor launches into 2 CuTe DSL Layer-2 AOT PDL launches:
        ``sleek_mt_grad_sumsq_s1`` -> ``sleek_mt_grad_sumsq_s2``.
        """
        clip_ops: list[Any] = []
        self._clip_uses_fused = False
        has_scaler = self._has_active_grad_scaler()
        if self.max_grad_norm is None and not has_scaler:
            return clip_ops

        grad_list = [grads[nm] for nm in self.param_names]
        if can_use_mt_descriptors(grad_list, allowed_primary_dtypes=("float32", "bfloat16", "float16")):
            import sleek

            eff_target = str(_resolve_target(target))
            layout = pack_mt_descriptors(
                grad_list,
                max_blocks=_MT_CLIP_MAX_BLOCKS,
                blocks_per_sm=6,
                target=eff_target,
            )
            if layout.total_chunks == 0:
                self._clip_uses_fused = False
                return [lambda _s=self._s_total_sq: _s.fill_(0.0)]

            desc_gpu, ends_gpu = upload_mt_descriptors(layout, locality_domain=self.locality_domain)
            part_sq_gpu = sleek.zeros(
                (layout.num_blocks,),
                dtype=sleek.float32,
                device="cuda",
                locality_domain=self.locality_domain,
            )
            self._clip_desc_buf = desc_gpu
            self._clip_ends_buf = ends_gpu
            self._clip_part_sq_buf = part_sq_gpu

            use_pdl = bool(self.enable_pdl) and supports_pdl(eff_target)
            art_s1 = compile_mt_grad_sumsq_s1_aot(target=eff_target, pdl=use_pdl, allow_spill=self.allow_spill)
            art_s2 = compile_mt_grad_sumsq_s2_aot(target=eff_target, pdl=use_pdl, allow_spill=self.allow_spill)

            scaler = self._grad_scaler if has_scaler else None
            s1_launch = CuteScalarLaunch(
                art_s1,
                [
                    ("u64", desc_gpu),
                    ("u64", ends_gpu),
                    ("u64", part_sq_gpu),
                    ("u32", int(layout.n_tensors)),
                    ("u32", int(layout.total_chunks)),
                    ("u64", scaler._s_inv_scale if scaler is not None else 0),
                    ("u64", scaler._s_found_inf if scaler is not None else 0),
                    ("i32", int(layout.num_blocks)),
                ],
                keep_tensors=tuple(grad_list),
            )
            s2_launch = CuteScalarLaunch(
                art_s2,
                [
                    ("u64", part_sq_gpu),
                    ("u64", self._s_total_sq),
                    ("u32", int(layout.num_blocks)),
                ],
            )
            self._clip_uses_fused = True
            return [s1_launch, s2_launch]

        import sleek

        max_rows = max((int(_to_2d(grads[nm]).shape[0]) for nm in self.param_names), default=1)
        if max_rows > 1 and (self._row_sq_buf is None or int(self._row_sq_buf.numel()) < max_rows):
            self._row_sq_buf = sleek.zeros(
                max_rows,
                dtype=sleek.float32,
                device="cuda",
                locality_domain=self.locality_domain,
            )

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
        has_scaler = self._has_active_grad_scaler()
        if self.max_grad_norm is not None or has_scaler:
            if has_scaler and not self._scaler_reset_externally:
                self._grad_scaler.reset_found_inf()
            if not self._clip_uses_fused:
                self._s_total_sq.fill_(0.0)
            for op in self._bound_clip_ops:
                op()

    def _build_scaler_tick_callable(self, *, target: str, grad_scale: float | None = None) -> Callable[[], None]:
        """Build a zero-argument Layer-2 callable launching ``sleek_grad_scaler_tick`` (zero host syncs, PDL)."""
        scaler = self._grad_scaler
        assert scaler is not None and scaler.enabled
        eff_scale = float(self._grad_scale if grad_scale is None else grad_scale)
        max_gn = float(self.max_grad_norm) if self.max_grad_norm is not None else 0.0
        use_pdl = bool(self.enable_pdl) and supports_pdl(target)
        art = compile_grad_scaler_tick_aot(target=target, pdl=use_pdl, allow_spill=self.allow_spill)
        tick_launch = CuteScalarLaunch(
            art,
            [
                ("u64", scaler._s_found_inf),
                ("u64", self._s_total_sq),
                ("u64", scaler._s_scale),
                ("u64", scaler._s_inv_scale),
                ("u64", scaler._s_growth_tracker),
                ("u64", scaler._s_skipped_steps),
                ("u64", self._step_buf if self._step_buf is not None else 0),
                ("u64", self._s_b1p),
                ("u64", self._s_b2p),
                ("u64", self._s_inv_bc1),
                ("u64", self._s_inv_bc2),
                ("u64", self._s_inv_bc2_next),
                ("u64", self._s_grad_norm),
                ("u64", self._s_clip_scale),
                ("f32", eff_scale),
                ("f32", max_gn),
                ("f32", self.beta1),
                ("f32", self.beta2),
                ("f32", float(scaler.growth_factor)),
                ("f32", float(scaler.backoff_factor)),
                ("i32", int(scaler.growth_interval)),
                ("f32", float(scaler.min_scale)),
                ("f32", float(scaler.max_scale)),
            ],
        )
        self._tick_bound_via_u32 = True
        self._tick_uses_grad_scale = True
        self._bound_tick_target = str(target)
        return tick_launch

    def _build_tick_u32_callable(self, *, target: str, grad_scale: float | None = None) -> Callable[[], None]:
        """Build a zero-argument Layer-2 callable launching the CuTe DSL ``tick_u32`` kernel (with optional PDL)."""
        with_clip = self.max_grad_norm is not None
        eff_scale = float(self._grad_scale if grad_scale is None else grad_scale)
        with_grad_scale = eff_scale != 1.0
        use_pdl = bool(self.enable_pdl) and supports_pdl(target)
        art = compile_tick_u32_aot(
            target=target,
            with_clip=with_clip,
            with_grad_scale=with_grad_scale,
            pdl=use_pdl,
            allow_spill=self.allow_spill,
        )
        if with_clip:
            tick_args: list[tuple[str, Any]] = [
                ("u64", self._step_buf),
                ("u64", self._s_b1p),
                ("u64", self._s_b2p),
                ("u64", self._s_inv_bc1),
                ("u64", self._s_inv_bc2),
                ("u64", self._s_inv_bc2_next),
                ("u64", self._s_total_sq),
                ("u64", self._s_grad_norm),
                ("u64", self._s_clip_scale),
                ("f32", float(self.max_grad_norm)),
            ]
            if with_grad_scale:
                tick_args.append(("f32", eff_scale))
            tick_args.extend([("f32", self.beta1), ("f32", self.beta2)])
        elif with_grad_scale:
            tick_args = [
                ("u64", self._step_buf),
                ("u64", self._s_b1p),
                ("u64", self._s_b2p),
                ("u64", self._s_inv_bc1),
                ("u64", self._s_inv_bc2),
                ("u64", self._s_inv_bc2_next),
                ("u64", self._s_clip_scale),
                ("f32", eff_scale),
                ("f32", self.beta1),
                ("f32", self.beta2),
            ]
        else:
            tick_args = [
                ("u64", self._step_buf),
                ("u64", self._s_b1p),
                ("u64", self._s_b2p),
                ("u64", self._s_inv_bc1),
                ("u64", self._s_inv_bc2),
                ("u64", self._s_inv_bc2_next),
                ("f32", self.beta1),
                ("f32", self.beta2),
            ]
        tick_launch = CuteScalarLaunch(art, tick_args)
        self._tick_bound_via_u32 = True
        self._tick_uses_grad_scale = with_grad_scale
        self._bound_tick_target = str(target)
        return tick_launch

    def _gpu_scalar_state_dict(self) -> dict[str, np.ndarray]:
        """Read live GPU scalar state (including device ``_step_buf`` when present) into host NumPy arrays."""
        import sleek

        sleek.cuda.synchronize()
        step_val = (
            int(self._step_buf.cpu().numpy().reshape(-1)[0])
            if self._step_buf is not None
            else int(self.step_count)
        )
        seed_val = (
            int(self._s_seed.cpu().numpy().reshape(-1)[0])
            if self._s_seed is not None
            else int(self.seed)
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
            "seed": np.array([seed_val], dtype=np.uint32),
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
        cs = (
            float(np.asarray(state["clip_scale"]).reshape(-1)[0])
            if "clip_scale" in state
            else float(self._grad_scale)
        )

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
        if "seed" in state:
            self.set_seed(int(np.asarray(state["seed"]).reshape(-1)[0]))

    def _compute_np_clip_scale(self, grads: dict[str, Any], *, dtype: Any = np.float64) -> float:
        """Compute NumPy global L2 gradient norm & clip scale (including folded ``_grad_scale``) and record ``_last_np_grad_norm``."""
        gs = float(self._grad_scale)
        if self.max_grad_norm is None:
            return gs
        total_sq = 0.0
        for nm in self.param_names:
            g_raw = grads[nm]
            g_arr = (
                bf16_u16_to_f32(g_raw).astype(dtype)
                if isinstance(g_raw, np.ndarray) and g_raw.dtype == np.uint16
                else np.asarray(g_raw, dtype=dtype)
            )
            total_sq += float(np.sum(g_arr * g_arr))
        gn = math.sqrt(total_sq) * gs
        self._last_np_grad_norm = gn
        if gn > self.max_grad_norm:
            return (self.max_grad_norm / (gn + 1e-6)) * gs
        return gs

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
    "MAX_OPTIM_KERNEL_CACHE",
    "StaticArenaOptimizer",
    "_SCALAR_ITEMS",
    "_dsl_type",
    "_estimate_scalar_and_clip_bytes",
    "_get_or_compile_optim_kernel",
    "_global_optim_cache_key",
    "_make_accum_scalar_kernel",
    "_make_row_sumsq_kernel",
    "_make_sum_1d_kernel",
    "_normalize_param_scales",
    "_optim_device_id",
    "_optim_target_key",
    "_to_2d",
    "clear_optim_kernel_cache",
    "compile_mt_grad_sumsq_s1_cubin",
    "compile_mt_grad_sumsq_s2_cubin",
    "generate_mt_grad_sumsq_s1_ptx",
    "generate_mt_grad_sumsq_s2_ptx",
]
