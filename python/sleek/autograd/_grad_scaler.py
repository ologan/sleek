# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-host-sync, ``CUDAGraph``-safe dynamic FP16 ``GradScaler`` and CuTe DSL PDL tick/seed kernels.

Stores all dynamic loss-scaling state inside a single persistent 32-byte device (or NumPy) arena:
  - ``+0``  (4 B): ``_s_scale``          (``float32[1]``)
  - ``+4``  (4 B): ``_s_inv_scale``      (``float32[1]``)
  - ``+8``  (4 B): ``_s_growth_tracker`` (``int32[1]``)
  - ``+12`` (4 B): ``_s_found_inf``      (``uint32[1]``)
  - ``+16`` (8 B): ``_s_skipped_steps``  (``uint64[1]``)
  - ``+24`` (8 B): alignment padding     (total 32 B, 16-byte aligned)

Both ``sleek_seed_loss_scale_f32`` (seeds ``d_loss = *scale`` and resets ``*found_inf = 0``) and
``sleek_grad_scaler_tick`` (checks ``found_inf | !finite(total_sq)``, advances/freezes optimizer
step scalars, computes clipped unscaled ``clip_scale``, and updates dynamic loss scale + backoff /
growth / skipped-step counters) execute completely on GPU with zero host syncs, zero allocations,
and full ``CUDAGraph`` / ``replay_n`` compatibility.
"""
from __future__ import annotations

import math
import threading
from collections.abc import Mapping
from typing import Any

import numpy as np

from .. import _capture
from .._aot import dsl_ptx_for
from .._errors import CaptureError
from ..ptx import dtype_name, resolve_stream, resolve_target, supports_pdl
from ._cute_optim import (
    CuteScalarLaunch,
    _aot_to_cubin_tuple,
    _extract_ptx_entry_name,
    compile_grad_scaler_tick_aot,
    compile_seed_loss_scale_aot,
)
from ._kernels._common import cached_cubin

GRAD_SCALER_ARENA_BYTES: int = 32


def generate_grad_scaler_tick_ptx(
    *,
    target: str,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for 1-thread PDL ``sleek_grad_scaler_tick``."""
    art = compile_grad_scaler_tick_aot(target=target, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


def generate_seed_loss_scale_ptx(
    *,
    target: str,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for 1-thread PDL ``sleek_seed_loss_scale_f32``."""
    art = compile_seed_loss_scale_aot(target=target, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


@cached_cubin(maxsize=32)
def compile_grad_scaler_tick_cubin(
    target: str,
    allow_spill: bool = False,
    pdl: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint CuTe DSL ``sleek_grad_scaler_tick``."""
    art = compile_grad_scaler_tick_aot(target=target, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=48)


@cached_cubin(maxsize=32)
def compile_seed_loss_scale_cubin(
    target: str,
    allow_spill: bool = False,
    pdl: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint CuTe DSL ``sleek_seed_loss_scale_f32``."""
    art = compile_seed_loss_scale_aot(target=target, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(art, target=target, allow_spill=allow_spill, max_regs=32)


def _validate_positive_float(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"GradScaler: {name} must be a finite positive float, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"GradScaler: {name} must be finite and > 0.0, got {val!r}")
    return f


class GradScaler:
    """Zero-host-sync, ``CUDAGraph``-safe dynamic loss scaler for FP16 mixed-precision training.

    Maintains a persistent 32-byte static arena (``_s_scale``, ``_s_inv_scale``,
    ``_s_growth_tracker``, ``_s_found_inf``, ``_s_skipped_steps``) allocated lazily on
    :meth:`bind` for either CPU NumPy or CUDA execution. All hot-path scaling, overflow
    detection, backoff, growth, and step skipping execute strictly on device inside the
    captured ``CUDAGraph`` with zero host syncs and zero allocations.
    """

    ARENA_BYTES: int = GRAD_SCALER_ARENA_BYTES

    def __init__(
        self,
        init_scale: float = 65536.0,
        growth_factor: float = 2.0,
        backoff_factor: float = 0.5,
        growth_interval: int = 2000,
        min_scale: float = 1.0,
        max_scale: float = 16777216.0,
        enabled: bool = True,
    ) -> None:
        self.min_scale: float = _validate_positive_float(min_scale, "min_scale")
        self.max_scale: float = _validate_positive_float(max_scale, "max_scale")
        if self.max_scale < self.min_scale:
            raise ValueError(
                f"GradScaler: max_scale ({self.max_scale}) must be >= min_scale ({self.min_scale})"
            )
        raw_init = _validate_positive_float(init_scale, "init_scale")
        self.init_scale: float = float(min(max(raw_init, self.min_scale), self.max_scale))
        self.growth_factor: float = _validate_positive_float(growth_factor, "growth_factor")
        if self.growth_factor < 1.0:
            raise ValueError(f"GradScaler: growth_factor must be >= 1.0, got {growth_factor!r}")
        self.backoff_factor: float = _validate_positive_float(backoff_factor, "backoff_factor")
        if self.backoff_factor > 1.0:
            raise ValueError(f"GradScaler: backoff_factor must be in (0.0, 1.0], got {backoff_factor!r}")
        if isinstance(growth_interval, bool) or not isinstance(growth_interval, (int, np.integer)):
            raise TypeError(f"GradScaler: growth_interval must be an int >= 1, got {type(growth_interval).__name__}")
        gi = int(growth_interval)
        if gi < 1:
            raise ValueError(f"GradScaler: growth_interval must be >= 1, got {growth_interval!r}")
        self.growth_interval: int = gi
        self.enabled: bool = bool(enabled)

        # Host-staged values before bind() is called
        init_s = float(np.float32(self.init_scale)) if self.enabled else 1.0
        self._host_scale: float = init_s
        self._host_growth_tracker: int = 0
        self._host_found_inf: int = 0
        self._host_skipped_steps: int = 0

        # Lazily initialized persistent 32-byte arena views
        self._device: str | None = None
        self._locality_domain: int | None = None
        self._arena_buf: Any = None
        self._s_scale: Any = None
        self._s_inv_scale: Any = None
        self._s_growth_tracker: Any = None
        self._s_found_inf: Any = None
        self._s_skipped_steps: Any = None
        self._seed_launch_lock = threading.Lock()
        self._seed_launch_cache: dict[tuple[Any, ...], CuteScalarLaunch] = {}

    @property
    def is_bound(self) -> bool:
        """Return True once the 32-byte persistent arena has been allocated on CPU or CUDA."""
        return self._device is not None

    @property
    def is_cuda(self) -> bool:
        """Return True when bound to a CUDA device."""
        return self._device == "cuda"

    @property
    def device(self) -> str | None:
        """Bound backend (``"cuda"``, ``"cpu"``, or ``None`` before :meth:`bind`)."""
        return self._device

    def bind(
        self,
        *,
        device: str = "cuda",
        locality_domain: int | None = None,
    ) -> "GradScaler":
        """Lazily allocate and initialize the persistent 32-byte arena on ``"cpu"`` or ``"cuda"``.

        Idempotent when already bound to the same backend (preserving device buffer addresses
        for ``CUDAGraph`` safety).
        """
        norm = str(device).strip().lower()
        if norm.startswith("cuda"):
            backend = "cuda"
        elif norm in ("cpu", "numpy"):
            backend = "cpu"
        else:
            raise ValueError(f"GradScaler.bind: unsupported device {device!r}; expected 'cuda' or 'cpu'")

        if self._device == backend and self._arena_buf is not None:
            return self

        # Snapshot current values if migrating between backends
        cur_scale = self._read_scale_raw()
        cur_gt = self._read_growth_tracker_raw()
        cur_finf = self._read_found_inf_raw()
        cur_sk = self._read_skipped_steps_raw()

        if backend == "cpu":
            buf = np.zeros((GRAD_SCALER_ARENA_BYTES,), dtype=np.uint8)
            self._arena_buf = buf
            self._s_scale = buf[0:4].view(np.float32)
            self._s_inv_scale = buf[4:8].view(np.float32)
            self._s_growth_tracker = buf[8:12].view(np.int32)
            self._s_found_inf = buf[12:16].view(np.uint32)
            self._s_skipped_steps = buf[16:24].view(np.uint64)
            self._s_scale[0] = np.float32(cur_scale)
            self._s_inv_scale[0] = np.float32(1.0 / float(self._s_scale[0]))
            self._s_growth_tracker[0] = np.int32(cur_gt)
            self._s_found_inf[0] = np.uint32(cur_finf)
            self._s_skipped_steps[0] = np.uint64(cur_sk)
            self._device = "cpu"
            self._locality_domain = None
            return self

        import sleek

        buf_gpu = sleek.zeros(
            (GRAD_SCALER_ARENA_BYTES,),
            dtype=sleek.uint8,
            device=device,
            locality_domain=locality_domain,
        )
        self._arena_buf = buf_gpu
        self._s_scale = buf_gpu[0:4].view(sleek.float32)
        self._s_inv_scale = buf_gpu[4:8].view(sleek.float32)
        self._s_growth_tracker = buf_gpu[8:12].view(sleek.int32)
        self._s_found_inf = buf_gpu[12:16].view(sleek.uint32)
        self._s_skipped_steps = buf_gpu[16:24].view(sleek.uint64)

        sc_f32 = float(np.float32(cur_scale))
        self._s_scale.fill_(sc_f32)
        self._s_inv_scale.fill_(float(np.float32(1.0 / sc_f32)))
        self._s_growth_tracker.fill_(int(cur_gt))
        self._s_found_inf.fill_(int(cur_finf))
        self._s_skipped_steps.fill_(int(cur_sk))
        self._device = "cuda"
        self._locality_domain = locality_domain
        return self

    def _read_scale_raw(self) -> float:
        if not self.enabled:
            return 1.0
        if self._device == "cpu":
            return float(self._s_scale[0])
        if self._device == "cuda":
            return float(self._s_scale.cpu().numpy().reshape(-1)[0])
        return float(self._host_scale)

    def _read_inv_scale_raw(self) -> float:
        if not self.enabled:
            return 1.0
        if self._device == "cpu":
            return float(self._s_inv_scale[0])
        if self._device == "cuda":
            return float(self._s_inv_scale.cpu().numpy().reshape(-1)[0])
        return float(np.float32(1.0 / self._host_scale))

    def _read_growth_tracker_raw(self) -> int:
        if not self.enabled:
            return 0
        if self._device == "cpu":
            return int(self._s_growth_tracker[0])
        if self._device == "cuda":
            return int(self._s_growth_tracker.cpu().numpy().reshape(-1)[0])
        return int(self._host_growth_tracker)

    def _read_found_inf_raw(self) -> int:
        if not self.enabled:
            return 0
        if self._device == "cpu":
            return int(self._s_found_inf[0])
        if self._device == "cuda":
            return int(self._s_found_inf.cpu().numpy().reshape(-1)[0])
        return int(self._host_found_inf)

    def _read_skipped_steps_raw(self) -> int:
        if not self.enabled:
            return 0
        if self._device == "cpu":
            return int(self._s_skipped_steps[0])
        if self._device == "cuda":
            return int(self._s_skipped_steps.cpu().numpy().reshape(-1)[0])
        return int(self._host_skipped_steps)

    # Explicit host readback properties (never called on GPU hot path!)
    @property
    def scale(self) -> float:
        """Current dynamic loss scale (synchronizes on CUDA; avoid calling on hot path)."""
        return self._read_scale_raw()

    @property
    def inv_scale(self) -> float:
        """Current reciprocal loss scale ``1.0 / scale`` (synchronizes on CUDA)."""
        return self._read_inv_scale_raw()

    @property
    def growth_tracker(self) -> int:
        """Consecutive finite steps since the last growth or backoff (synchronizes on CUDA)."""
        return self._read_growth_tracker_raw()

    @property
    def skipped_steps(self) -> int:
        """Cumulative number of optimizer steps skipped due to Inf/NaN gradients (synchronizes on CUDA)."""
        return self._read_skipped_steps_raw()

    @property
    def found_inf(self) -> bool:
        """Whether the most recent step detected an Inf/NaN gradient (synchronizes on CUDA)."""
        return bool(self._read_found_inf_raw() != 0)

    def reset(self) -> None:
        """Reset scaler state in-place to initial scale and zero counters (preserves ``CUDAGraph`` addresses)."""
        sc_f32 = float(np.float32(self.init_scale)) if self.enabled else 1.0
        inv_f32 = float(np.float32(1.0 / sc_f32))
        self._host_scale = sc_f32
        self._host_growth_tracker = 0
        self._host_found_inf = 0
        self._host_skipped_steps = 0
        if self._device == "cpu":
            self._s_scale[0] = np.float32(sc_f32)
            self._s_inv_scale[0] = np.float32(inv_f32)
            self._s_growth_tracker[0] = np.int32(0)
            self._s_found_inf[0] = np.uint32(0)
            self._s_skipped_steps[0] = np.uint64(0)
        elif self._device == "cuda":
            self._s_scale.fill_(sc_f32)
            self._s_inv_scale.fill_(inv_f32)
            self._s_growth_tracker.fill_(0)
            self._s_found_inf.fill_(0)
            self._s_skipped_steps.fill_(0)

    def reset_found_inf(self, *, stream: Any = None) -> None:
        """Reset ``_s_found_inf`` to ``0`` in-place (zero host syncs, ``CUDAGraph``-safe)."""
        self._host_found_inf = 0
        if self._device == "cpu":
            self._s_found_inf[0] = np.uint32(0)
        elif self._device == "cuda":
            eff_s = resolve_stream(ref=self._s_found_inf, stream=stream) if stream is not None else None
            if eff_s is not None:
                import sleek

                with sleek.cuda.stream(eff_s):
                    self._s_found_inf.fill_(0)
            else:
                self._s_found_inf.fill_(0)

    def seed_loss_scale(
        self,
        d_loss: Any = None,
        *,
        reset_found_inf: bool = True,
        stream: Any = None,
        target: str | None = None,
        pdl: bool = True,
        allow_spill: bool = False,
    ) -> None:
        """Seed ``d_loss = *scale`` and optionally reset ``*found_inf = 0`` with zero host syncs.

        On CUDA, launches the 1-thread CuTe DSL Layer-2 AOT PDL kernel ``sleek_seed_loss_scale_f32`` so dynamic
        scale updates are picked up directly from device memory inside captured ``CUDAGraph``s and
        ``replay_n`` loops without host synchronization.
        """
        fn = "GradScaler.seed_loss_scale"
        if not self.enabled:
            eff_s = stream
            if d_loss is not None:
                if isinstance(d_loss, np.ndarray):
                    d_loss.fill(1.0)
                else:
                    from .._tensor_checks import _allocation_stream, _check_writable, _record_foreign_stream

                    _check_writable("d_loss", d_loss, fn)
                    eff_s = resolve_stream(ref=d_loss, stream=stream)
                    with _allocation_stream(d_loss, eff_s) as foreign_ext:
                        d_loss.fill_(1.0)
                        _record_foreign_stream(d_loss, foreign_ext)
            if reset_found_inf:
                self.reset_found_inf(stream=eff_s)
            return

        if self._device is None:
            is_gpu_dst = d_loss is not None and bool(getattr(d_loss, "is_cuda", False))
            if is_gpu_dst and _capture.depth > 0:
                raise CaptureError(
                    "GradScaler.seed_loss_scale: cannot lazily bind GradScaler during CUDA Graph capture; "
                    "call scaler.bind(device='cuda') and warm up seed_loss_scale outside sleek.cuda.graph(...) first."
                )
            self.bind(device="cuda" if is_gpu_dst else "cpu")

        if self._device == "cpu":
            if d_loss is not None:
                sc_val = float(self._s_scale[0])
                if isinstance(d_loss, np.ndarray):
                    d_loss.fill(sc_val)
                else:
                    from .._tensor_checks import _allocation_stream, _check_writable, _record_foreign_stream

                    _check_writable("d_loss", d_loss, fn)
                    eff_s = resolve_stream(ref=d_loss, stream=stream)
                    with _allocation_stream(d_loss, eff_s) as foreign_ext:
                        d_loss.fill_(sc_val)
                        _record_foreign_stream(d_loss, foreign_ext)
            if reset_found_inf:
                self._s_found_inf[0] = np.uint32(0)
            return

        from .._tensor_checks import (
            _allocation_stream,
            _bump_version,
            _check_primary_cuda_device,
            _check_same_cuda_device,
            _check_writable,
            _record_foreign_stream,
        )

        if d_loss is not None:
            if not getattr(d_loss, "is_cuda", False):
                raise TypeError(
                    f"{fn}: d_loss must live on CUDA when GradScaler is bound to CUDA, "
                    f"got {type(d_loss).__name__} (device={getattr(d_loss, 'device', 'cpu')!r})"
                )
            _check_writable("d_loss", d_loss, fn)
            dev_idx = _check_same_cuda_device([("scale", self._s_scale), ("d_loss", d_loss)], fn)
            _check_primary_cuda_device(dev_idx, fn)
            numel_fn = getattr(d_loss, "numel", None)
            n_el = int(numel_fn()) if callable(numel_fn) else int(math.prod(int(d) for d in d_loss.shape))
            if n_el < 1:
                raise ValueError(f"{fn}: d_loss must have at least 1 element, got numel={n_el}")
        elif self._s_scale is not None:
            _check_primary_cuda_device(_check_same_cuda_device([("scale", self._s_scale)], fn), fn)

        eff_target = str(resolve_target(target))
        use_pdl = bool(pdl) and supports_pdl(eff_target)
        dst_ptr = int(d_loss.data_ptr()) if d_loss is not None else 0
        dt_flag = 0
        if d_loss is not None:
            try:
                dt_nm = dtype_name(d_loss)
            except TypeError as exc:
                raise ValueError(
                    f"GradScaler.seed_loss_scale: unsupported d_loss dtype {getattr(d_loss, 'dtype', d_loss)!r}; "
                    "expected float32, bfloat16, or float16"
                ) from exc
            if dt_nm == "float32":
                dt_flag = 0
            elif dt_nm == "bfloat16":
                dt_flag = 1
            elif dt_nm == "float16":
                dt_flag = 2
            else:
                raise ValueError(
                    f"GradScaler.seed_loss_scale: unsupported d_loss dtype {dt_nm!r}; "
                    "expected float32, bfloat16, or float16"
                )
        finf_ptr = int(self._s_found_inf.data_ptr()) if reset_found_inf else 0
        ckey = (eff_target, use_pdl, bool(allow_spill), dst_ptr, dt_flag, finf_ptr, int(self._s_scale.data_ptr()))
        with self._seed_launch_lock:
            launcher = self._seed_launch_cache.get(ckey)
        if launcher is None:
            if _capture.depth > 0:
                raise CaptureError(
                    "GradScaler.seed_loss_scale: kernel was not warmed before CUDA Graph capture; "
                    "warm up outside sleek.cuda.graph(...) first."
                )
            art = compile_seed_loss_scale_aot(target=eff_target, pdl=use_pdl, allow_spill=allow_spill)
            dst_arg: Any = d_loss if d_loss is not None else 0
            finf_arg: Any = self._s_found_inf if reset_found_inf else 0
            built = CuteScalarLaunch(
                art,
                [
                    ("u64", dst_arg),
                    ("u64", self._s_scale),
                    ("u64", finf_arg),
                    ("u32", int(dt_flag)),
                ],
            )
            with self._seed_launch_lock:
                launcher = self._seed_launch_cache.get(ckey)
                if launcher is None:
                    if len(self._seed_launch_cache) >= 32:
                        self._seed_launch_cache.clear()
                    self._seed_launch_cache[ckey] = built
                    launcher = built
        stream_ref = d_loss if d_loss is not None else self._s_scale
        eff_s = resolve_stream(ref=stream_ref, stream=stream)
        with _allocation_stream(stream_ref, eff_s) as foreign_ext:
            launcher.launch(stream=eff_s)
            if d_loss is not None:
                _bump_version(d_loss)
                _record_foreign_stream(d_loss, foreign_ext)

    def step_cpu(
        self,
        *,
        total_sq: float,
        found_inf: bool = False,
        grad_scale: float = 1.0,
        max_grad_norm: float | None = None,
    ) -> tuple[bool, float, float]:
        """Execute one CPU NumPy scaler tick matching ``sleek_grad_scaler_tick`` semantics.

        Returns ``(is_finite, grad_norm, clip_scale)`` where ``clip_scale`` already incorporates
        both ``grad_scale / pre_growth_scale`` and optional global L2 clipping (or ``0.0`` when
        skipped). Updates the 32-byte NumPy arena in-place.
        """
        if self._device is None:
            self.bind(device="cpu")
        if self._device != "cpu":
            raise RuntimeError("GradScaler.step_cpu() requires a CPU-bound GradScaler")

        gs = float(grad_scale)
        if not self.enabled:
            gn = math.sqrt(max(0.0, float(total_sq))) * gs if math.isfinite(total_sq) else float(total_sq)
            cs = gs
            if max_grad_norm is not None and math.isfinite(gn) and gn > float(max_grad_norm):
                cs = (float(max_grad_norm) / (gn + 1e-6)) * gs
            return True, gn, cs

        is_bad = bool(found_inf) or (not math.isfinite(total_sq))
        self._s_found_inf[0] = np.uint32(1 if is_bad else 0)
        cur_scale = float(self._s_scale[0])

        if is_bad:
            new_scale = float(np.float32(max(self.min_scale, cur_scale * self.backoff_factor)))
            self._s_scale[0] = np.float32(new_scale)
            self._s_inv_scale[0] = np.float32(1.0 / new_scale)
            self._s_growth_tracker[0] = np.int32(0)
            self._s_skipped_steps[0] = np.uint64(int(self._s_skipped_steps[0]) + 1)
            return False, float("inf") if not math.isnan(total_sq) else float("nan"), 0.0

        gn = math.sqrt(float(total_sq)) * gs
        unscale = gs / cur_scale
        clip_factor = 1.0
        if max_grad_norm is not None and float(max_grad_norm) > 0.0 and gn > float(max_grad_norm):
            clip_factor = float(max_grad_norm) / (gn + 1e-6)
        eff_scale = clip_factor * unscale

        gt = int(self._s_growth_tracker[0]) + 1
        if gt >= self.growth_interval:
            new_scale = float(np.float32(min(self.max_scale, cur_scale * self.growth_factor)))
            self._s_scale[0] = np.float32(new_scale)
            self._s_inv_scale[0] = np.float32(1.0 / new_scale)
            self._s_growth_tracker[0] = np.int32(0)
        else:
            self._s_growth_tracker[0] = np.int32(gt)
            self._s_inv_scale[0] = np.float32(1.0 / cur_scale)
        return True, gn, eff_scale

    def state_dict(self) -> dict[str, np.ndarray]:
        """Serialize scaler state into a flat dict of pure NumPy arrays (zero pickle, zero PyTorch)."""
        if self._device == "cuda":
            import sleek

            sleek.cuda.synchronize()
        sc = float(np.float32(self._read_scale_raw()))
        inv_sc = float(np.float32(self._read_inv_scale_raw()))
        gt = int(self._read_growth_tracker_raw())
        finf = int(self._read_found_inf_raw())
        sk = int(self._read_skipped_steps_raw())
        return {
            "scale": np.array([sc], dtype=np.float32),
            "inv_scale": np.array([inv_sc], dtype=np.float32),
            "growth_tracker": np.array([gt], dtype=np.int32),
            "found_inf": np.array([finf], dtype=np.uint32),
            "skipped_steps": np.array([sk], dtype=np.uint64),
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore scaler state in-place (preserving ``CUDAGraph`` device buffer addresses)."""
        if "scale" not in state:
            raise ValueError("GradScaler.load_state_dict: missing required 'scale' entry")
        sc_raw = float(np.asarray(state["scale"]).reshape(-1)[0])
        if not math.isfinite(sc_raw) or sc_raw <= 0.0:
            raise ValueError(f"GradScaler.load_state_dict: invalid scale {sc_raw!r}")
        sc_f32 = float(np.float32(sc_raw)) if self.enabled else 1.0
        inv_f32 = float(np.float32(1.0 / sc_f32))
        gt = int(np.asarray(state["growth_tracker"]).reshape(-1)[0]) if "growth_tracker" in state else 0
        finf = int(np.asarray(state["found_inf"]).reshape(-1)[0]) if "found_inf" in state else 0
        sk = int(np.asarray(state["skipped_steps"]).reshape(-1)[0]) if "skipped_steps" in state else 0

        self._host_scale = sc_f32
        self._host_growth_tracker = gt
        self._host_found_inf = finf
        self._host_skipped_steps = sk
        if self._device == "cpu":
            self._s_scale[0] = np.float32(sc_f32)
            self._s_inv_scale[0] = np.float32(inv_f32)
            self._s_growth_tracker[0] = np.int32(gt)
            self._s_found_inf[0] = np.uint32(finf)
            self._s_skipped_steps[0] = np.uint64(sk)
        elif self._device == "cuda":
            import sleek

            self._s_scale.fill_(sc_f32)
            self._s_inv_scale.fill_(inv_f32)
            self._s_growth_tracker.fill_(gt)
            self._s_found_inf.fill_(finf)
            self._s_skipped_steps.fill_(sk)
            sleek.cuda.synchronize()

    def explain(self) -> str:
        """Concise human-readable summary of ``GradScaler`` configuration and bound device."""
        return (
            f"GradScaler(enabled={self.enabled}, init_scale={self.init_scale:g}, "
            f"growth_factor={self.growth_factor:g}, backoff_factor={self.backoff_factor:g}, "
            f"growth_interval={self.growth_interval}, min_scale={self.min_scale:g}, "
            f"max_scale={self.max_scale:g}, device={self._device}, arena_bytes={self.ARENA_BYTES})"
        )

    def __repr__(self) -> str:
        return self.explain()


__all__ = [
    "GRAD_SCALER_ARENA_BYTES",
    "GradScaler",
    "compile_grad_scaler_tick_cubin",
    "compile_seed_loss_scale_cubin",
    "generate_grad_scaler_tick_ptx",
    "generate_seed_loss_scale_ptx",
]
