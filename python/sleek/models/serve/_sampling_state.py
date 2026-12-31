# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CUDAGraph-safe per-slot GPU temperature / top-k / top-p token sampling state.

Manages per-slot device RNG counter and sampling parameter buffers backed by the
Layer-2 CuTe AOT ``sleek_serving_gpu_sample_step_top_kp`` kernel:
  - Exact 2-level 256-bin BF16 descending radix histogram with ``uint64`` ``2^24``
    fixed-point probability mass (zero ``O(V log V)`` sort, zero global scratch).
  - Slot-independent counter RNG: ``lowbias32(seed_dev[b], step_dev[b])`` never mixes
    slot index ``b``, guaranteeing 0-bit exact parity across slot compaction and
    batch sizes.
  - Commits ``out_tokens``, ``cur_tok``, ``pos_dev``, and ``step_dev`` in one launch.
  - Offline-safe ``ensure_compiled(stream=None, *, pdl=None)`` honoring
    ``SLEEK_AOT_OFFLINE=1`` / ``SLEEK_PRECOMPILED_ONLY=1``.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import math
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ._sampler import _get_serving_runner, _pdl_tag

_NEXT_SAMPLER_GEN = 0
_SEED_MIX_SALT = 0xA511E9B3
_RNG_STEP_SALT = 0x9E3779B9
_MAX_U32 = 0xFFFFFFFF
_MAX_I32 = 0x7FFFFFFF
_LOG2E_F32 = 1.4426950408889634
_SCALE_2POW24_F32 = 16777216.0
_INV_2POW24_F32 = 1.0 / 16777216.0


def _alloc_sampler_gen() -> int:
    global _NEXT_SAMPLER_GEN
    _NEXT_SAMPLER_GEN += 1
    return _NEXT_SAMPLER_GEN


def _is_bool(val: Any) -> bool:
    return isinstance(val, (bool, np.bool_))


def _require_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    if _is_bool(val) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer (not bool), got {val!r}")
    iv = int(val)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def _require_finite_float(
    val: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
) -> float:
    if _is_bool(val) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float (not bool), got {val!r}")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if min_val is not None:
        if strict_min and not (fv > min_val):
            raise ValueError(f"{name} must be > {min_val}, got {fv}")
        if not strict_min and fv < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {fv}")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {fv}")
    return fv


def lowbias32_u32(x: int) -> int:
    """Chris Wellons' deterministic 32-bit bijective integer hash."""
    v = int(x) & _MAX_U32
    v ^= v >> 16
    v = (v * 0x7FEB352D) & _MAX_U32
    v ^= v >> 15
    v = (v * 0x846CA68B) & _MAX_U32
    v ^= v >> 16
    return v & _MAX_U32


def derive_request_seed(req_id: int | str, base_seed: int | None = None) -> int:
    """Derive a deterministic ``uint32`` per-request RNG seed without Python ``hash()``."""
    if base_seed is not None:
        return _require_int(base_seed, "seed", min_val=0, max_val=_MAX_U32)
    if isinstance(req_id, str):
        digest = hashlib.sha256(req_id.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "big") & _MAX_U32
    rid = _require_int(req_id, "req_id", min_val=0)
    return lowbias32_u32((rid & _MAX_U32) ^ _SEED_MIX_SALT)


def compute_inv_temperature_f32(temperature: float) -> float:
    """Validate ``temperature`` (rejecting FP32 ``1/T`` underflow) and return FP32 ``1/T``."""
    temp = _require_finite_float(temperature, "temperature", min_val=0.0)
    if temp == 0.0:
        return 0.0
    with np.errstate(over="ignore", under="ignore"):
        inv_t = float(np.float32(1.0 / temp))
    if not math.isfinite(inv_t) or inv_t <= 0.0 or inv_t < float(np.finfo(np.float32).tiny):
        raise ValueError(
            f"temperature={temperature!r} is too large (1.0 / temperature underflows or overflows in float32)"
        )
    return inv_t


def _validate_top_p_f32(top_p: float) -> tuple[float, float]:
    tp = _require_finite_float(top_p, "top_p", min_val=0.0, max_val=1.0, strict_min=True)
    with np.errstate(under="ignore"):
        tp_f32 = float(np.float32(tp))
    if tp_f32 <= 0.0 or tp_f32 < float(np.finfo(np.float32).tiny):
        raise ValueError(f"top_p={top_p!r} underflows in float32")
    return tp, tp_f32


def _validate_sampling_params_with_inv_t(
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
) -> tuple[float, float, float, int, int | None]:
    temp = _require_finite_float(temperature, "temperature", min_val=0.0)
    inv_t = compute_inv_temperature_f32(temp) if temp > 0.0 else 0.0
    tp, _tp_f32 = _validate_top_p_f32(top_p)
    tk = _require_int(top_k, "top_k", min_val=0, max_val=_MAX_I32)
    eff_seed = None if seed is None else _require_int(seed, "seed", min_val=0, max_val=_MAX_U32)
    return temp, inv_t, tp, tk, eff_seed


def validate_sampling_params(
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
) -> tuple[float, float, int, int | None]:
    """Validate sampling parameters loudly and return normalized ``(temp, top_p, top_k, seed)``."""
    temp, _inv_t, tp, tk, eff_seed = _validate_sampling_params_with_inv_t(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        seed=seed,
    )
    return temp, tp, tk, eff_seed


@dataclass(frozen=True)
class GpuSamplingConfig:
    """Validated sampling configuration for ``GpuSamplingState``."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None

    def __post_init__(self) -> None:
        validate_sampling_params(
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            seed=self.seed,
        )


def _check_not_capturing(fn_name: str, what: str) -> None:
    from sleek import _capture
    from sleek._errors import CaptureError

    if _capture.depth > 0:
        raise CaptureError(
            f"{fn_name}: cannot perform {what} during CUDA Graph capture; "
            f"call outside sleek.cuda.graph(...)"
        )


def _validate_slot_snapshot_fields(
    *,
    seed: int,
    step: int,
    inv_temp: float,
    top_p: float,
    top_k: int,
) -> tuple[int, int, float, float, int]:
    seed_u = _require_int(seed, "seed", min_val=0, max_val=_MAX_U32)
    step_i = _require_int(step, "step", min_val=0, max_val=_MAX_I32)
    inv_f = _require_finite_float(inv_temp, "inv_temp", min_val=0.0)
    if inv_f == 0.0:
        eff_inv_f = 0.0
    else:
        with np.errstate(over="ignore", under="ignore"):
            eff_inv_f = float(np.float32(inv_f))
        if not math.isfinite(eff_inv_f) or eff_inv_f <= 0.0 or eff_inv_f < float(np.finfo(np.float32).tiny):
            raise ValueError(
                f"inv_temp={inv_temp!r} overflows or underflows in float32"
            )
    _tp_f, eff_tp_f = _validate_top_p_f32(top_p)
    tk_i = _require_int(top_k, "top_k", min_val=0, max_val=_MAX_I32)
    return seed_u, step_i, eff_inv_f, eff_tp_f, tk_i


@dataclass(frozen=True)
class SamplingSlotSnapshot:
    """Exact per-slot device RNG and sampling parameter snapshot storing raw FP32 ``inv_temp``."""

    seed: int
    step: int
    inv_temp: float
    top_p: float
    top_k: int

    def __post_init__(self) -> None:
        seed_u, step_i, eff_inv_f, eff_tp_f, tk_i = _validate_slot_snapshot_fields(
            seed=self.seed,
            step=self.step,
            inv_temp=self.inv_temp,
            top_p=self.top_p,
            top_k=self.top_k,
        )
        object.__setattr__(self, "seed", seed_u)
        object.__setattr__(self, "step", step_i)
        object.__setattr__(self, "inv_temp", eff_inv_f)
        object.__setattr__(self, "top_p", eff_tp_f)
        object.__setattr__(self, "top_k", tk_i)


@runtime_checkable
class SlotStateProtocol(Protocol):
    """Structural protocol for per-slot GPU serving state supporting graph capture and preemption."""

    def cache_key(self) -> tuple[Any, ...]: ...
    def move_slot(self, src: int, dst: int, *, stream: Any = None) -> None: ...
    def zero_range(self, start: int, end: int, *, stream: Any = None) -> None: ...
    def snapshot_state(self, eff_b: int, *, stream: Any = None) -> Any: ...
    def restore_state(self, saved: Any, *, stream: Any = None) -> None: ...
    def snapshot_slot(self, slot_idx: int, *, stream: Any = None) -> Any: ...
    def restore_slot(self, slot_idx: int, snap: Any, *, stream: Any = None) -> None: ...


def _bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32)


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = a.view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    return np.ascontiguousarray(((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype(np.uint16))


def _bf16_canonical_u16(h_u16: np.ndarray) -> np.ndarray:
    h = h_u16.astype(np.uint32)
    is_nan = (h & np.uint32(0x7FFF)) > np.uint32(0x7F80)
    h = np.where(is_nan, np.uint32(0xFF80), h)
    h = np.where(h == np.uint32(0x8000), np.uint32(0), h)
    return h


def _bf16_rev_key(h_canon: np.ndarray) -> np.ndarray:
    is_neg = (h_canon & np.uint32(0x8000)) != np.uint32(0)
    return np.where(is_neg, h_canon, h_canon ^ np.uint32(0x7FFF))


def sample_top_k_p_step_cpu(
    logits_f32: np.ndarray,
    cur_tok: np.ndarray,
    pos_dev: np.ndarray,
    out_tokens: np.ndarray,
    seed_dev: np.ndarray,
    step_dev: np.ndarray,
    inv_temp_dev: np.ndarray,
    top_p_dev: np.ndarray,
    top_k_dev: np.ndarray,
    *,
    max_out: int,
    advance_pos: int = 1,
    pos_write_offset: int = 0,
    skip_greedy: int = 0,
    simulate_bf16: bool = True,
) -> None:
    """Exact CPU oracle mirroring ``sleek_serving_gpu_sample_step_top_kp`` (incl. ``lowbias32`` & ``2^24`` mass)."""
    del simulate_bf16
    B, V = int(logits_f32.shape[0]), int(logits_f32.shape[1])
    for b in range(B):
        inv_t = float(np.float32(inv_temp_dev[b]))
        if int(skip_greedy) != 0 and inv_t <= 0.0:
            continue
        pos_cur = int(pos_dev[b])
        step_cur = int(step_dev[b])
        tp = min(1.0, max(0.0, float(np.float32(top_p_dev[b]))))
        tk_raw = int(top_k_dev[b])
        use_k = 0 < tk_raw < V

        h = _bf16_canonical_u16(_f32_to_bf16_u16(logits_f32[b].astype(np.float32)))
        fvals = (h.astype(np.uint32) << np.uint32(16)).view(np.float32)
        rev = _bf16_rev_key(h)
        f_max = float(np.max(fvals))

        tok_id = 0
        if inv_t <= 0.0 or tk_raw == 1 or tp <= 0.0:
            max_candidates = np.flatnonzero(fvals == f_max)
            tok_id = int(max_candidates[0]) if max_candidates.size > 0 else 0
        elif math.isnan(f_max) or (math.isinf(f_max) and f_max < 0.0):
            tok_id = 0
        else:
            max_is_inf = math.isinf(f_max) and f_max > 0.0
            if use_k:
                order = np.argsort(rev, kind="stable")
                k_th = int(rev[order[tk_raw - 1]])
                strict_cnt = int(np.sum(rev < k_th))
                k_bud = tk_raw - strict_cnt
                mask_k = rev < k_th
                tie_k = rev == k_th
            else:
                k_th = 0x10000
                k_bud = 0
                mask_k = np.ones((V,), dtype=bool)
                tie_k = np.zeros((V,), dtype=bool)

            def _weights(vals: np.ndarray) -> np.ndarray:
                if max_is_inf:
                    return np.where(np.isposinf(vals), np.float32(1.0), np.float32(0.0))
                ex = np.exp2((vals - np.float32(f_max)) * np.float32(inv_t) * np.float32(_LOG2E_F32)).astype(np.float32)
                return np.where(np.isfinite(ex), ex, np.float32(0.0))

            w_all = _weights(fvals)
            if tp < 1.0:
                w_q = np.rint(w_all * np.float32(_SCALE_2POW24_F32)).astype(np.uint64)
                kept_mass = np.zeros((V,), dtype=np.uint64)
                kept_mass[mask_k] = w_q[mask_k]
                if use_k and k_bud > 0:
                    tie_idxs = np.flatnonzero(tie_k)[:k_bud]
                    kept_mass[tie_idxs] = w_q[tie_idxs]
                nz_k = np.flatnonzero(kept_mass > 0)
                if nz_k.size == 0:
                    p_th = 0
                    p_bud = 0
                else:
                    order_rev = np.argsort(rev[nz_k], kind="stable")
                    rev_s = rev[nz_k][order_rev]
                    mass_s = kept_mass[nz_k][order_rev]
                    tot_mass = int(np.sum(mass_s, dtype=np.uint64))
                    tgt_mass = max(1, int(math.ceil(float(tot_mass) * float(tp))))
                    starts = np.empty(rev_s.size, dtype=bool)
                    starts[0] = True
                    starts[1:] = rev_s[1:] != rev_s[:-1]
                    grp_starts = np.flatnonzero(starts)
                    grp_sums = np.add.reduceat(mass_s, grp_starts)
                    cum_g = np.cumsum(grp_sums, dtype=np.uint64)
                    hit = int(np.searchsorted(cum_g, np.uint64(tgt_mass), side="left"))
                    if hit >= grp_starts.size:
                        hit = int(grp_starts.size - 1)
                    p_th = int(rev_s[grp_starts[hit]])
                    prev_cum = int(cum_g[hit - 1]) if hit > 0 else 0
                    one_w = int(mass_s[grp_starts[hit]])
                    rem = tgt_mass - prev_cum
                    if one_w > 0:
                        p_bud = max(1, (rem + one_w - 1) // one_w)
                    else:
                        end_idx = int(grp_starts[hit + 1]) if hit + 1 < grp_starts.size else int(rev_s.size)
                        p_bud = max(1, end_idx - int(grp_starts[hit]))
                eff_th = p_th
                eff_bud = p_bud
                if use_k and p_th == k_th:
                    eff_bud = min(p_bud, k_bud)
            else:
                eff_th = k_th
                eff_bud = k_bud

            if eff_th == 0x10000:
                elig_strict = np.ones((V,), dtype=bool)
                elig_tie = np.zeros((V,), dtype=bool)
            else:
                elig_strict = rev < eff_th
                elig_tie = rev == eff_th

            tie_idxs = np.flatnonzero(elig_tie)[:eff_bud]
            elig = elig_strict.copy()
            if tie_idxs.size > 0:
                elig[tie_idxs] = True
            z_weights = np.where(elig, w_all, np.float32(0.0))
            f_z = float(np.sum(z_weights, dtype=np.float32))
            if not math.isfinite(f_z) or f_z <= 0.0:
                tok_id = 0
            else:
                seed_u = int(seed_dev[b]) & _MAX_U32
                rng_u = lowbias32_u32(seed_u ^ lowbias32_u32((step_cur & _MAX_U32) ^ _RNG_STEP_SALT))
                u = float(rng_u >> 8) * _INV_2POW24_F32
                tgt = np.float32(u * f_z)
                nz_z = np.flatnonzero(z_weights > 0.0)
                if nz_z.size == 0:
                    tok_id = 0
                else:
                    cdf_arr = np.cumsum(z_weights[nz_z], dtype=np.float32)
                    idx_hit = int(np.searchsorted(cdf_arr, tgt, side="right"))
                    tok_id = int(nz_z[-1]) if idx_hit >= nz_z.size else int(nz_z[idx_hit])

        wpos = pos_cur + int(pos_write_offset)
        if 0 <= wpos < int(max_out):
            if out_tokens.ndim == 1:
                out_tokens[wpos] = tok_id
            else:
                out_tokens[b, wpos] = tok_id
        cur_tok[b] = tok_id
        pos_dev[b] = pos_cur + int(advance_pos)
        step_dev[b] = step_cur + 1


def _get_sample_step_runner(target: str, *, pdl: bool = True):
    from sleek.ptx import supports_pdl

    use_pdl = bool(pdl) and supports_pdl(target)
    return _get_serving_runner(
        "gpu_sample_step_top_kp",
        "make_gpu_sample_step_top_kp_kernel",
        {"pdl": use_pdl},
        f"sleek_serving_gpu_sample_step_top_kp{_pdl_tag(use_pdl)}",
        target,
        use_pdl,
    )


def _check_ptr_align(name: str, tensor: Any, elem_bytes: int) -> None:
    ptr = int(tensor.data_ptr())
    if (ptr % elem_bytes) != 0:
        raise ValueError(f"{name} pointer {ptr:#x} not {elem_bytes}-byte aligned")


class GpuSamplingState:
    """Per-slot device RNG & sampling state compatible with ``CUDAGraph`` capture and compaction."""

    def __init__(
        self,
        max_batch: int,
        *,
        device: str = "cuda",
        target: str | None = None,
    ) -> None:
        import sleek

        self.max_batch = _require_int(max_batch, "max_batch", min_val=1, max_val=_MAX_I32)
        self.device = str(device)
        self._is_cuda = self.device.startswith("cuda")
        self._target_override = target
        self._gen = _alloc_sampler_gen()
        self._warmed_polarities: set[tuple[int, str, bool]] = set()

        mb = self.max_batch
        # 5 main per-slot buffers + 5 dedicated 1-slot scratch buffers for single-row token-0 resample.
        self.seed_dev = sleek.zeros((mb,), dtype=sleek.uint32, device=self.device)
        self.step_dev = sleek.zeros((mb,), dtype=sleek.int32, device=self.device)
        self.inv_temp_dev = sleek.zeros((mb,), dtype=sleek.float32, device=self.device)
        self.top_p_dev = sleek.empty((mb,), dtype=sleek.float32, device=self.device)
        self.top_p_dev.fill_(1.0)
        self.top_k_dev = sleek.empty((mb,), dtype=sleek.int32, device=self.device)
        self.top_k_dev.fill_(1)

        self._single_seed_dev = sleek.zeros((1,), dtype=sleek.uint32, device=self.device)
        self._single_step_dev = sleek.zeros((1,), dtype=sleek.int32, device=self.device)
        self._single_inv_temp_dev = sleek.zeros((1,), dtype=sleek.float32, device=self.device)
        self._single_top_p_dev = sleek.empty((1,), dtype=sleek.float32, device=self.device)
        self._single_top_p_dev.fill_(1.0)
        self._single_top_k_dev = sleek.empty((1,), dtype=sleek.int32, device=self.device)
        self._single_top_k_dev.fill_(1)

    def _stream_cm(self, stream: Any, *, ref: Any = None):
        if not self._is_cuda:
            return contextlib.nullcontext()
        import sleek
        from sleek.ptx import resolve_stream

        eff_stream = resolve_stream(ref=ref, stream=stream)
        if eff_stream is not None:
            return sleek.cuda.stream(eff_stream)
        return contextlib.nullcontext()

    def _resolve_target(self) -> str:
        from sleek.ptx import resolve_target

        if self._target_override:
            return str(self._target_override)
        return str(resolve_target(None, fallback="sm_100f") or "sm_100f")

    def _warm_runners(self, items: list[tuple[int, str, bool, Any]], stream: Any) -> None:
        import sleek
        from sleek.ptx import resolve_stream

        need = [(d, t, p, r) for (d, t, p, r) in items if (d, t, p) not in self._warmed_polarities]
        if not need:
            return
        eff_stream = resolve_stream(stream=stream)
        cm = sleek.cuda.stream(eff_stream) if eff_stream is not None else contextlib.nullcontext()
        launched_any = False
        with cm:
            w_lg = sleek.zeros((1, 4), dtype=sleek.bfloat16, device=self.device)
            w_out = sleek.zeros((1, 1), dtype=sleek.int32, device=self.device)
            w_i1 = sleek.zeros((1,), dtype=sleek.int32, device=self.device)
            w_u1 = sleek.zeros((1,), dtype=sleek.uint32, device=self.device)
            w_f1 = sleek.zeros((1,), dtype=sleek.float32, device=self.device)
            try:
                for dev_id, tgt, pol, runner in need:
                    runner.launch(
                        (
                            w_lg,
                            w_out,
                            w_i1,
                            w_i1,
                            int(w_u1.data_ptr()),
                            int(w_i1.data_ptr()),
                            int(w_f1.data_ptr()),
                            int(w_f1.data_ptr()),
                            int(w_i1.data_ptr()),
                            1,
                            4,
                            1,
                            0,
                            0,
                            0,
                            1,
                        ),
                        stream=eff_stream,
                    )
                    launched_any = True
                    self._warmed_polarities.add((dev_id, tgt, pol))
            finally:
                if launched_any:
                    if eff_stream is not None:
                        eff_stream.synchronize()
                    else:
                        sleek.cuda.synchronize()

    def ensure_compiled(self, stream: Any = None, *, pdl: bool | None = None) -> Any:
        """Load and eagerly warm ``sleek_serving_gpu_sample_step_top_kp`` strictly outside capture.

        When ``pdl`` is explicitly provided, only that polarity (clamped to ``supports_pdl``) is
        loaded. When ``pdl is None``, online mode loads both polarities (when supported), whereas
        ``SLEEK_AOT_OFFLINE=1`` loads whichever of ``(True, False)`` are pinned in the offline
        cache and raises ``RuntimeError`` loudly if neither is present.
        """
        if not self._is_cuda:
            return None
        import sleek
        from sleek import _aot as sleek_aot
        from sleek import _native
        from sleek._errors import CaptureError
        from sleek.ptx import supports_pdl

        if sleek.cuda.is_capturing():
            raise CaptureError(
                "GpuSamplingState.ensure_compiled() must be called strictly outside CUDA Graph capture"
            )

        dev_id = int(_native.primary_device_ordinal())
        eff_target = self._resolve_target()
        pdl_ok = supports_pdl(eff_target)

        if pdl is not None:
            pol = bool(pdl) and pdl_ok
            runner = _get_sample_step_runner(eff_target, pdl=pol)
            self._warm_runners([(dev_id, eff_target, pol, runner)], stream=stream)
            return runner

        candidates = (True, False) if pdl_ok else (False,)
        offline, offline_flag = sleek_aot._is_offline_mode()
        if not offline:
            loaded = [(dev_id, eff_target, pol, _get_sample_step_runner(eff_target, pdl=pol)) for pol in candidates]
            self._warm_runners(loaded, stream=stream)
            return loaded[0][3]

        loaded = []
        errors: list[str] = []
        for pol in candidates:
            try:
                loaded.append((dev_id, eff_target, pol, _get_sample_step_runner(eff_target, pdl=pol)))
            except Exception as exc:
                errors.append(f"pdl={pol}: {exc}")
        if not loaded:
            raise RuntimeError(
                f"{offline_flag}: no cached serving sample-step artifact found for target "
                f"{eff_target!r} ({'; '.join(errors)})"
            )
        self._warm_runners(loaded, stream=stream)
        return loaded[0][3]

    def cache_key(self) -> tuple[Any, ...]:
        """Pointer-bound graph cache key (zero recapture when per-slot params or seeds change)."""
        return (
            type(self).__name__,
            int(self._gen),
            int(self.seed_dev.data_ptr()),
            int(self.step_dev.data_ptr()),
            int(self.inv_temp_dev.data_ptr()),
            int(self.top_p_dev.data_ptr()),
            int(self.top_k_dev.data_ptr()),
        )

    def _write_slot_buffers(
        self, si: int, seed_u: int, istep: int, inv_t: float, eff_tp: float, eff_tk: int
    ) -> None:
        import sleek

        self.seed_dev[si : si + 1].copy_(sleek.from_numpy(np.asarray([seed_u], dtype=np.uint32)))
        self.step_dev[si : si + 1].copy_(sleek.from_numpy(np.asarray([istep], dtype=np.int32)))
        self.inv_temp_dev[si : si + 1].copy_(sleek.from_numpy(np.asarray([inv_t], dtype=np.float32)))
        self.top_p_dev[si : si + 1].copy_(sleek.from_numpy(np.asarray([eff_tp], dtype=np.float32)))
        self.top_k_dev[si : si + 1].copy_(sleek.from_numpy(np.asarray([eff_tk], dtype=np.int32)))

    def _copy_slot_buffers(self, src: int, dst: int) -> None:
        self.seed_dev[dst : dst + 1].copy_(self.seed_dev[src : src + 1])
        self.step_dev[dst : dst + 1].copy_(self.step_dev[src : src + 1])
        self.inv_temp_dev[dst : dst + 1].copy_(self.inv_temp_dev[src : src + 1])
        self.top_p_dev[dst : dst + 1].copy_(self.top_p_dev[src : src + 1])
        self.top_k_dev[dst : dst + 1].copy_(self.top_k_dev[src : src + 1])

    def _zero_slot_buffers(self, start: int, end: int) -> None:
        self.seed_dev[start:end].zero_()
        self.step_dev[start:end].zero_()
        self.inv_temp_dev[start:end].zero_()
        self.top_p_dev[start:end].fill_(1.0)
        self.top_k_dev[start:end].fill_(1)

    def _restore_slot_buffers(self, saved: dict[str, np.ndarray], s_seed: np.ndarray, n: int) -> None:
        import sleek

        self.seed_dev[:n].copy_(sleek.from_numpy(s_seed))
        self.step_dev[:n].copy_(sleek.from_numpy(np.ascontiguousarray(saved["step_dev"], dtype=np.int32)))
        self.inv_temp_dev[:n].copy_(sleek.from_numpy(np.ascontiguousarray(saved["inv_temp_dev"], dtype=np.float32)))
        self.top_p_dev[:n].copy_(sleek.from_numpy(np.ascontiguousarray(saved["top_p_dev"], dtype=np.float32)))
        self.top_k_dev[:n].copy_(sleek.from_numpy(np.ascontiguousarray(saved["top_k_dev"], dtype=np.int32)))

    def _write_single_buffers(self, seed_u: int, inv_t: float, tp: float, tk: int) -> None:
        import sleek

        self._single_seed_dev.copy_(sleek.from_numpy(np.asarray([seed_u], dtype=np.uint32)))
        self._single_step_dev.zero_()
        self._single_inv_temp_dev.copy_(sleek.from_numpy(np.asarray([inv_t], dtype=np.float32)))
        self._single_top_p_dev.copy_(sleek.from_numpy(np.asarray([tp], dtype=np.float32)))
        self._single_top_k_dev.copy_(sleek.from_numpy(np.asarray([tk], dtype=np.int32)))

    @staticmethod
    def _run_cpu_fallback(
        lg_b: Any,
        out_2d: Any,
        ct_b: Any,
        pd_b: Any,
        sd_b: Any,
        st_b: Any,
        it_b: Any,
        tp_b: Any,
        tk_b: Any,
        *,
        max_out: int,
        advance_pos: int,
        pos_write_offset: int,
        skip_greedy: int,
    ) -> None:
        import sleek

        lg_raw = lg_b.view(sleek.uint16).cpu().numpy()
        lg_f32 = _bf16_u16_to_f32(lg_raw)
        out_np = np.asarray(out_2d.cpu().numpy(), dtype=np.int32).copy()
        ct_np = np.asarray(ct_b.cpu().numpy(), dtype=np.int32).copy()
        pd_np = np.asarray(pd_b.cpu().numpy(), dtype=np.int32).copy()
        st_np = np.asarray(st_b.cpu().numpy(), dtype=np.int32).copy()
        sample_top_k_p_step_cpu(
            lg_f32,
            ct_np,
            pd_np,
            out_np,
            np.asarray(sd_b.cpu().numpy(), dtype=np.uint32),
            st_np,
            np.asarray(it_b.cpu().numpy(), dtype=np.float32),
            np.asarray(tp_b.cpu().numpy(), dtype=np.float32),
            np.asarray(tk_b.cpu().numpy(), dtype=np.int32),
            max_out=max_out,
            advance_pos=advance_pos,
            pos_write_offset=pos_write_offset,
            skip_greedy=skip_greedy,
            simulate_bf16=True,
        )
        out_2d.copy_(sleek.from_numpy(out_np))
        ct_b.copy_(sleek.from_numpy(ct_np))
        pd_b.copy_(sleek.from_numpy(pd_np))
        st_b.copy_(sleek.from_numpy(st_np))

    def init_slot(
        self,
        slot_idx: int,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: int = 0,
        initial_step: int = 0,
        stream: Any = None,
    ) -> None:
        """Initialize sampling params for one slot (unconditionally safe for greedy ``T=0.0`` reuse)."""
        si = _require_int(slot_idx, "slot_idx", min_val=0, max_val=self.max_batch - 1)
        temp, inv_t, tp, tk, eff_seed = _validate_sampling_params_with_inv_t(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )
        istep = _require_int(initial_step, "initial_step", min_val=0, max_val=_MAX_I32)
        _check_not_capturing("GpuSamplingState.init_slot", "host-to-device slot initialization")
        if temp == 0.0:
            eff_inv_t = 0.0
            eff_tp = 1.0
            eff_tk = 1
            seed_u = 0
        else:
            eff_inv_t = inv_t
            eff_tp = tp
            eff_tk = tk
            seed_u = int(eff_seed or 0) & _MAX_U32
        with self._stream_cm(stream):
            self._write_slot_buffers(si, seed_u, istep, eff_inv_t, eff_tp, eff_tk)

    def move_slot(self, src: int, dst: int, stream: Any = None) -> None:
        """Copy all 5 sampling/RNG tensors from slot ``src`` to slot ``dst`` during compaction."""
        s = _require_int(src, "src", min_val=0, max_val=self.max_batch - 1)
        d = _require_int(dst, "dst", min_val=0, max_val=self.max_batch - 1)
        if s == d:
            return
        with self._stream_cm(stream):
            self._copy_slot_buffers(s, d)

    def zero_range(self, start: int, end: int, stream: Any = None) -> None:
        """Reset inactive pad slots ``[start:end]`` to safe deterministic greedy defaults."""
        a = _require_int(start, "start", min_val=0, max_val=self.max_batch)
        b = _require_int(end, "end", min_val=0, max_val=self.max_batch)
        if a >= b:
            return
        with self._stream_cm(stream):
            self._zero_slot_buffers(a, b)

    def _sync_stream_for_d2h(self, stream: Any) -> Any:
        if not self._is_cuda or stream is None:
            return None
        from sleek.ptx import resolve_stream

        eff_stream = resolve_stream(stream=stream)
        if eff_stream is not None:
            eff_stream.synchronize()
        return eff_stream

    def compact_slot(self, victim_idx: int, last_idx: int, *, stream: Any = None) -> None:
        """Compact active slots by moving ``last_idx`` into ``victim_idx`` (if distinct) and zeroing ``last_idx``."""
        vi = _require_int(victim_idx, "victim_idx", min_val=0, max_val=self.max_batch - 1)
        li = _require_int(last_idx, "last_idx", min_val=0, max_val=self.max_batch - 1)
        if vi > li:
            raise ValueError(f"victim_idx ({vi}) must be <= last_idx ({li})")
        if vi != li:
            self.move_slot(li, vi, stream=stream)
        self.zero_range(li, li + 1, stream=stream)

    def snapshot_slot(self, slot_idx: int, *, stream: Any = None) -> SamplingSlotSnapshot:
        """Snapshot exact RNG counter and raw sampling parameters for one slot (outside CUDA Graph capture).

        On CUDA, passing ``stream`` synchronizes that stream before D2H readback. When running
        under a non-default foreign CUDA stream (e.g., ``torch.cuda.stream(...)``), pass
        ``stream`` explicitly because ``stream=None`` synchronizes only Sleek's ambient stream.
        """
        si = _require_int(slot_idx, "slot_idx", min_val=0, max_val=self.max_batch - 1)
        _check_not_capturing("GpuSamplingState.snapshot_slot", "device-to-host slot snapshot")
        eff_stream = self._sync_stream_for_d2h(stream)
        with self._stream_cm(eff_stream):
            seed_v = int(np.asarray(self.seed_dev[si : si + 1].cpu().numpy(), dtype=np.uint32).reshape(-1)[0])
            step_v = int(np.asarray(self.step_dev[si : si + 1].cpu().numpy(), dtype=np.int32).reshape(-1)[0])
            inv_t_v = float(np.asarray(self.inv_temp_dev[si : si + 1].cpu().numpy(), dtype=np.float32).reshape(-1)[0])
            top_p_v = float(np.asarray(self.top_p_dev[si : si + 1].cpu().numpy(), dtype=np.float32).reshape(-1)[0])
            top_k_v = int(np.asarray(self.top_k_dev[si : si + 1].cpu().numpy(), dtype=np.int32).reshape(-1)[0])
        return SamplingSlotSnapshot(
            seed=seed_v,
            step=step_v,
            inv_temp=inv_t_v,
            top_p=top_p_v,
            top_k=top_k_v,
        )

    def restore_slot(self, slot_idx: int, snap: SamplingSlotSnapshot, *, stream: Any = None) -> None:
        """Restore exact RNG counter and raw sampling parameters into one slot from ``SamplingSlotSnapshot``."""
        si = _require_int(slot_idx, "slot_idx", min_val=0, max_val=self.max_batch - 1)
        if not isinstance(snap, SamplingSlotSnapshot):
            raise TypeError(f"snap must be a SamplingSlotSnapshot, got {type(snap).__name__}")
        seed_u, step_i, inv_f, tp_f, tk_i = _validate_slot_snapshot_fields(
            seed=snap.seed,
            step=snap.step,
            inv_temp=snap.inv_temp,
            top_p=snap.top_p,
            top_k=snap.top_k,
        )
        _check_not_capturing("GpuSamplingState.restore_slot", "host-to-device slot restore")
        with self._stream_cm(stream):
            self._write_slot_buffers(si, seed_u, step_i, inv_f, tp_f, tk_i)

    def zero_state(self, eff_b: int, stream: Any = None) -> None:
        self.zero_range(0, eff_b, stream=stream)

    def snapshot_state(self, eff_b: int, *, stream: Any = None) -> dict[str, np.ndarray]:
        """Snapshot exact per-tensor dtypes for ``[:eff_b]`` outside CUDA Graph capture.

        On CUDA, passing ``stream`` synchronizes that stream before D2H readback. When running
        under a non-default foreign CUDA stream (e.g., ``torch.cuda.stream(...)``), pass
        ``stream`` explicitly because ``stream=None`` synchronizes only Sleek's ambient stream.
        """
        n = _require_int(eff_b, "eff_b", min_val=1, max_val=self.max_batch)
        _check_not_capturing("GpuSamplingState.snapshot_state", "device-to-host state snapshot")
        eff_stream = self._sync_stream_for_d2h(stream)
        with self._stream_cm(eff_stream):
            return {
                "seed_dev": np.asarray(self.seed_dev[:n].cpu().numpy(), dtype=np.uint32).copy(),
                "step_dev": np.asarray(self.step_dev[:n].cpu().numpy(), dtype=np.int32).copy(),
                "inv_temp_dev": np.asarray(self.inv_temp_dev[:n].cpu().numpy(), dtype=np.float32).copy(),
                "top_p_dev": np.asarray(self.top_p_dev[:n].cpu().numpy(), dtype=np.float32).copy(),
                "top_k_dev": np.asarray(self.top_k_dev[:n].cpu().numpy(), dtype=np.int32).copy(),
            }

    def restore_state(self, saved: dict[str, np.ndarray], stream: Any = None) -> None:
        """Restore exact per-tensor dtypes outside CUDA Graph capture."""
        _check_not_capturing("GpuSamplingState.restore_state", "host-to-device state restore")
        s_seed = np.ascontiguousarray(saved["seed_dev"], dtype=np.uint32)
        if s_seed.ndim != 1:
            raise ValueError(f"saved['seed_dev'] must be 1-D, got shape {tuple(s_seed.shape)}")
        n = _require_int(int(s_seed.shape[0]), "saved['seed_dev'].shape[0]", min_val=1, max_val=self.max_batch)
        for key in ("step_dev", "inv_temp_dev", "top_p_dev", "top_k_dev"):
            arr = np.asarray(saved[key])
            if arr.shape != (n,):
                raise ValueError(f"saved[{key!r}] must have shape ({n},), got {tuple(arr.shape)}")
        with self._stream_cm(stream):
            self._restore_slot_buffers(saved, s_seed, n)

    @staticmethod
    def _validate_out_tokens(out_tokens: Any, eff_b: int) -> tuple[Any, int, int]:
        shape = tuple(int(d) for d in out_tokens.shape)
        if len(shape) == 1:
            if eff_b != 1:
                raise ValueError(f"out_tokens must be 2-D [B, max_seq] when active_batch={eff_b} > 1")
            if int(out_tokens.stride(0)) != 1:
                raise ValueError(
                    f"1-D out_tokens must be contiguous (stride(0) == 1), got stride={tuple(out_tokens.stride())}"
                )
            return out_tokens.view(1, shape[0]), shape[0], shape[0]
        if len(shape) == 2:
            if shape[0] < eff_b:
                raise ValueError(f"out_tokens.shape[0]={shape[0]} < active_batch={eff_b}")
            st0, st1 = int(out_tokens.stride(0)), int(out_tokens.stride(1))
            if st1 != 1 or st0 < shape[1]:
                raise ValueError(
                    f"2-D out_tokens requires stride(1)==1 and stride(0)>=shape[1] ({shape[1]}), "
                    f"got stride=({st0}, {st1})"
                )
            return out_tokens[:eff_b], shape[1], st0
        raise ValueError(f"out_tokens must be 1-D or 2-D, got shape {shape}")

    @staticmethod
    def _validate_state_vec(name: str, tensor: Any, eb: int) -> Any:
        shape = tuple(int(d) for d in tensor.shape)
        if len(shape) != 1 or shape[0] < eb:
            raise ValueError(f"{name} must be 1-D with length >= {eb}, got shape {shape}")
        if int(tensor.stride(0)) != 1:
            raise ValueError(f"{name} must be contiguous 1-D, got stride={tuple(tensor.stride())}")
        return tensor[:eb]

    def _run_kernel_or_cpu(
        self,
        logits: Any,
        out_tokens: Any,
        cur_tok: Any,
        pos_dev: Any,
        seed_dev: Any,
        step_dev: Any,
        inv_temp_dev: Any,
        top_p_dev: Any,
        top_k_dev: Any,
        eff_b: int,
        *,
        max_out: int,
        advance_pos: int,
        pos_write_offset: int,
        skip_greedy: int,
        stream: Any = None,
        pdl: bool = True,
    ) -> None:
        if len(logits.shape) != 2:
            raise ValueError(f"logits must be 2-D [B, V], got shape {tuple(logits.shape)}")
        b_avail = int(logits.shape[0])
        vocab = int(logits.shape[1])
        if b_avail < 1 or vocab < 1:
            raise ValueError(f"logits must have non-empty [B>=1, V>=1] shape, got {tuple(logits.shape)}")
        if vocab > _MAX_I32:
            raise ValueError(f"logits vocab size V={vocab} exceeds int32 limit ({_MAX_I32})")
        lg_st = tuple(int(s) for s in logits.stride())
        if lg_st != (vocab, 1):
            raise ValueError(f"logits must be contiguous with stride ({vocab}, 1), got stride {lg_st}")
        eb = _require_int(eff_b, "active_batch", min_val=1, max_val=min(b_avail, _MAX_I32))
        out_2d, max_out_cap, out_stride = self._validate_out_tokens(out_tokens, eb)
        if out_stride > _MAX_I32:
            raise ValueError(f"out_tokens stride(0)={out_stride} exceeds int32 limit ({_MAX_I32})")
        eff_max_out = _require_int(max_out, "max_out", min_val=0, max_val=max_out_cap)
        eff_adv = _require_int(advance_pos, "advance_pos", min_val=-_MAX_I32, max_val=_MAX_I32)
        eff_off = _require_int(pos_write_offset, "pos_write_offset", min_val=-_MAX_I32, max_val=_MAX_I32)
        eff_skip = _require_int(skip_greedy, "skip_greedy", min_val=0, max_val=1)
        lg_b = logits[:eb]
        ct_b = self._validate_state_vec("cur_tok", cur_tok, eb)
        pd_b = self._validate_state_vec("pos_dev", pos_dev, eb)
        sd_b = self._validate_state_vec("seed_dev", seed_dev, eb)
        st_b = self._validate_state_vec("step_dev", step_dev, eb)
        it_b = self._validate_state_vec("inv_temp_dev", inv_temp_dev, eb)
        tp_b = self._validate_state_vec("top_p_dev", top_p_dev, eb)
        tk_b = self._validate_state_vec("top_k_dev", top_k_dev, eb)

        from sleek._tensor_checks import _ranges_overlap

        writes: list[tuple[str, Any]] = [("cur_tok", ct_b), ("pos_dev", pd_b), ("step_dev", st_b)]
        if eff_max_out > 0:
            writes.insert(0, ("out_tokens", out_2d))
        reads: list[tuple[str, Any]] = [
            ("logits", lg_b),
            ("seed_dev", sd_b),
            ("inv_temp_dev", it_b),
            ("top_p_dev", tp_b),
            ("top_k_dev", tk_b),
        ]
        for i, (wn_a, wa) in enumerate(writes):
            for wn_b, wb in writes[i + 1 :]:
                if _ranges_overlap(wa, wb):
                    raise ValueError(f"GpuSamplingState: output buffers {wn_a} and {wn_b} must not overlap")
            for rn, rb in reads:
                if _ranges_overlap(wa, rb):
                    raise ValueError(f"GpuSamplingState: output buffer {wn_a} must not overlap input {rn}")

        if self._is_cuda:
            from sleek._tensor_checks import (
                _allocation_stream,
                _bump_version,
                _check_cuda_tensor,
                _check_primary_cuda_device,
                _check_same_cuda_device,
                _check_writable,
                _pick_stream_ref,
                _record_foreign_stream,
            )
            from sleek.ptx import dtype_name, resolve_stream, supports_pdl

            fn = "GpuSamplingState"
            _check_cuda_tensor("logits", lg_b, ("bfloat16",), fn)
            if not getattr(out_2d, "is_cuda", False):
                raise TypeError(f"{fn}: out_tokens must live on CUDA")
            if dtype_name(out_2d) != "int32":
                raise TypeError(f"{fn}: out_tokens must have dtype ('int32',), got {dtype_name(out_2d)}")
            _check_cuda_tensor("cur_tok", ct_b, ("int32",), fn)
            _check_cuda_tensor("pos_dev", pd_b, ("int32",), fn)
            _check_cuda_tensor("seed_dev", sd_b, ("uint32",), fn)
            _check_cuda_tensor("step_dev", st_b, ("int32",), fn)
            _check_cuda_tensor("inv_temp_dev", it_b, ("float32",), fn)
            _check_cuda_tensor("top_p_dev", tp_b, ("float32",), fn)
            _check_cuda_tensor("top_k_dev", tk_b, ("int32",), fn)
            tensors = [
                ("logits", lg_b),
                ("out_tokens", out_2d),
                ("cur_tok", ct_b),
                ("pos_dev", pd_b),
                ("seed_dev", sd_b),
                ("step_dev", st_b),
                ("inv_temp_dev", it_b),
                ("top_p_dev", tp_b),
                ("top_k_dev", tk_b),
            ]
            dev_idx = _check_same_cuda_device(tensors, fn)
            _check_primary_cuda_device(dev_idx, fn)
            _check_writable("out_tokens", out_2d, fn)
            _check_writable("cur_tok", ct_b, fn)
            _check_writable("pos_dev", pd_b, fn)
            _check_writable("step_dev", st_b, fn)
            _check_ptr_align("logits", lg_b, 2)
            if eff_max_out > 0:
                _check_ptr_align("out_tokens", out_2d, 4)
            _check_ptr_align("cur_tok", ct_b, 4)
            _check_ptr_align("pos_dev", pd_b, 4)
            _check_ptr_align("seed_dev", sd_b, 4)
            _check_ptr_align("step_dev", st_b, 4)
            _check_ptr_align("inv_temp_dev", it_b, 4)
            _check_ptr_align("top_p_dev", tp_b, 4)
            _check_ptr_align("top_k_dev", tk_b, 4)

            eff_target = self._resolve_target()
            use_pdl = bool(pdl) and supports_pdl(eff_target)
            # Direct lookup in _RUNNER_CACHE (raises CaptureError only on cold miss inside capture).
            runner = _get_sample_step_runner(eff_target, pdl=use_pdl)
            stream_ref = _pick_stream_ref(tensors)
            eff_stream = resolve_stream(ref=stream_ref, stream=stream)
            with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
                from sleek import _capture

                if _capture.depth > 0:
                    for state_buf in (sd_b, st_b, it_b, tp_b, tk_b):
                        _capture.keep(state_buf)
                runner.launch(
                    (
                        lg_b,
                        out_2d,
                        ct_b,
                        pd_b,
                        int(sd_b.data_ptr()),
                        int(st_b.data_ptr()),
                        int(it_b.data_ptr()),
                        int(tp_b.data_ptr()),
                        int(tk_b.data_ptr()),
                        eb,
                        vocab,
                        out_stride,
                        eff_max_out,
                        eff_adv,
                        eff_off,
                        eff_skip,
                    ),
                    stream=eff_stream,
                )
                _bump_version(out_2d)
                _bump_version(ct_b)
                _bump_version(pd_b)
                _bump_version(st_b)
                if foreign_ext is not None:
                    for _, buf in tensors:
                        _record_foreign_stream(buf, foreign_ext)
            return

        self._run_cpu_fallback(
            lg_b,
            out_2d,
            ct_b,
            pd_b,
            sd_b,
            st_b,
            it_b,
            tp_b,
            tk_b,
            max_out=eff_max_out,
            advance_pos=eff_adv,
            pos_write_offset=eff_off,
            skip_greedy=eff_skip,
        )

    def __call__(
        self,
        logits: Any,
        cur_tok: Any,
        pos_dev: Any,
        out_tokens: Any,
        eff_b: int,
        *,
        max_out: int,
        advance_pos: int = 1,
        stream: Any = None,
        pdl: bool = True,
    ) -> None:
        """CUDAGraph-safe decode sampling step committing ``out_tokens``, ``cur_tok``, ``pos_dev``, and ``step_dev``."""
        eb = _require_int(eff_b, "eff_b", min_val=1, max_val=self.max_batch)
        self._run_kernel_or_cpu(
            logits,
            out_tokens,
            cur_tok,
            pos_dev,
            self.seed_dev,
            self.step_dev,
            self.inv_temp_dev,
            self.top_p_dev,
            self.top_k_dev,
            eb,
            max_out=max_out,
            advance_pos=advance_pos,
            pos_write_offset=0,
            skip_greedy=0,
            stream=stream,
            pdl=pdl,
        )

    def resample_single_token0(
        self,
        logits_row0: Any,
        cur_tok_1: Any,
        pos_dev_1: Any,
        out_tokens: Any,
        *,
        max_out: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        stream: Any = None,
        pdl: bool = True,
    ) -> None:
        """Resample token 0 on row 0 using disjoint 1-slot scratch param buffers."""
        _temp, inv_t, tp, tk, eff_seed = _validate_sampling_params_with_inv_t(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )
        seed_u = int(eff_seed or 0) & _MAX_U32
        if self._is_cuda:
            import sleek
            from sleek._tensor_checks import _pick_stream_ref
            from sleek.ptx import resolve_stream

            stream_ref = _pick_stream_ref(
                [
                    ("logits", logits_row0),
                    ("out_tokens", out_tokens),
                    ("cur_tok", cur_tok_1),
                    ("pos_dev", pos_dev_1),
                ]
            )
            eff_stream: Any = resolve_stream(ref=stream_ref, stream=stream)
            cm = sleek.cuda.stream(eff_stream) if eff_stream is not None else contextlib.nullcontext()
        else:
            eff_stream = stream
            cm = contextlib.nullcontext()
        with cm:
            self._write_single_buffers(seed_u, inv_t, tp, tk)
        self._run_kernel_or_cpu(
            logits_row0,
            out_tokens,
            cur_tok_1,
            pos_dev_1,
            self._single_seed_dev,
            self._single_step_dev,
            self._single_inv_temp_dev,
            self._single_top_p_dev,
            self._single_top_k_dev,
            1,
            max_out=max_out,
            advance_pos=0,
            pos_write_offset=-1,
            skip_greedy=0,
            stream=eff_stream,
            pdl=pdl,
        )

    def resample_cohort_token0(
        self,
        logits: Any,
        cur_tok: Any,
        pos_dev: Any,
        out_tokens: Any,
        b_nonempty: int,
        *,
        max_out: int,
        slot_offset: int = 0,
        stream: Any = None,
        pdl: bool = True,
    ) -> None:
        """Resample token 0 over ``b_nonempty`` cohort rows backed by slots ``[slot_offset : slot_offset + b_nonempty]``.

        Callers pass ``logits``, ``cur_tok``, ``pos_dev``, and ``out_tokens`` sliced to start at
        ``slot_offset`` (length ``>= b_nonempty``); internal sampling/RNG state is sliced from
        ``[slot_offset : slot_offset + b_nonempty]`` so live rows ``0 .. slot_offset - 1`` are
        never overwritten. Greedy rows (``inv_temp == 0``) are skipped via ``skip_greedy=1``.

        Alignment contract:
            The built-in ``sleek_serving_gpu_sample_step_top_kp`` kernel performs scalar 2-byte
            ``bfloat16`` loads on ``logits`` and scalar 4-byte ``int32``/``uint32``/``float32``
            accesses on ``cur_tok``, ``pos_dev``, ``out_tokens``, and the five per-slot state
            vectors (``assumed_align=2`` for ``logits``, ``assumed_align=4`` for all 32-bit
            buffers). Unaligned cohort starts such as ``slot_offset % 4 != 0`` (e.g.,
            ``slot_offset=1, b_nonempty=2``) are therefore supported directly with zero hidden
            16-byte alignment requirement inside ``GpuSamplingState``. Custom ``@sleek.kernel``
            or ``_hosted_launch`` samplers with default ``align=16`` must stage or guard
            unaligned slices themselves.
        """
        so = _require_int(slot_offset, "slot_offset", min_val=0, max_val=self.max_batch - 1)
        bn = _require_int(b_nonempty, "b_nonempty", min_val=1, max_val=self.max_batch - so)
        end = so + bn
        self._run_kernel_or_cpu(
            logits,
            out_tokens,
            cur_tok,
            pos_dev,
            self.seed_dev[so:end],
            self.step_dev[so:end],
            self.inv_temp_dev[so:end],
            self.top_p_dev[so:end],
            self.top_k_dev[so:end],
            bn,
            max_out=max_out,
            advance_pos=0,
            pos_write_offset=-1,
            skip_greedy=1,
            stream=stream,
            pdl=pdl,
        )


__all__ = [
    "GpuSamplingConfig",
    "GpuSamplingState",
    "SamplingSlotSnapshot",
    "SlotStateProtocol",
    "compute_inv_temperature_f32",
    "derive_request_seed",
    "lowbias32_u32",
    "sample_top_k_p_step_cpu",
    "validate_sampling_params",
]
