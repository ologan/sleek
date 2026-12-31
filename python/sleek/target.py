# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Public Layer-2 Blackwell SM target resolution, ISA capability queries, and live SM count probing."""
from __future__ import annotations

import ctypes
import os
import re
import threading
from collections.abc import Callable
from typing import Any

__all__ = [
    "is_sm10x_target",
    "ptx_version_for",
    "resolve",
    "resolve_sm_count",
    "resolve_target",
    "supports_clc",
    "supports_f32x2",
    "supports_l2_256b_hint",
    "supports_pdl",
    "supports_v8_256b",
]

_SM_RE = re.compile(r"sm_(\d+)(\d)[af]?")

_TARGET_DEFAULT_SMS: dict[str, int] = {
    "sm_100": 148,
    "sm_103": 148,
    "sm_107": 148,
    "sm_110": 48,
    "sm_120": 70,
    "sm_121": 48,
}

_LIBCUDA_PROBE_LOCK = threading.RLock()
_LIBCUDA_PROBE_HANDLE: Any = None

def resolve_target(
    target: str | None = None,
    *,
    fallback: str | None = "sm_100f",
    prefer_arch_specific: bool = False,
    sm10_family: bool = False,
    device_arch_fn: Callable[[], str | None] | None = None,
) -> str | None:
    """Resolve the effective CUDA SM target string.

    Resolution priority:
      1. Explicit non-empty ``target`` argument.
      2. ``SLEEK_TARGET`` environment variable (when non-empty).
      3. Active CUDA device compute capability via ``sleek.cuda.get_device_capability()``
         (or ``device_arch_fn()`` when supplied by ``sleek.hosted``).
      4. ``fallback`` when no CUDA device is active.

    Default mapping from ``(major, minor)``:
      - ``(10, 7)`` -> ``"sm_107a"`` if ``prefer_arch_specific`` else ``"sm_107f"``
      - ``(11, 0)`` -> ``"sm_110a"`` if ``prefer_arch_specific`` else ``"sm_110f"``
      - ``(10, 3)`` -> ``"sm_103a"`` if ``prefer_arch_specific`` else ``"sm_103f"`` (``"sm_100f"`` if ``sm10_family``)
      - ``(10, 0)`` -> ``"sm_100a"`` if ``prefer_arch_specific`` else ``"sm_100f"``
      - ``(12, minor)`` -> ``f"sm_12{minor}a"``
      - ``(major, minor)`` -> ``f"sm_{major}{minor}a"``
    """
    if target is not None:
        s = str(target).strip()
        if s:
            return s
    env_target = os.environ.get("SLEEK_TARGET", "").strip()
    if env_target:
        return env_target

    major: int
    minor: int
    if device_arch_fn is not None:
        dev_arch = device_arch_fn()
        if not dev_arch:
            return fallback
        m = _SM_RE.fullmatch(str(dev_arch).strip())
        if not m:
            return fallback
        major, minor = int(m.group(1)), int(m.group(2))
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
            return fallback
        try:
            from . import cuda

            major, minor = cuda.get_device_capability()
        except Exception:
            return fallback

    if major == 10 and minor == 7:
        return "sm_107a" if prefer_arch_specific else "sm_107f"
    if major == 11 and minor == 0:
        return "sm_110a" if prefer_arch_specific else "sm_110f"
    if sm10_family and major == 10:
        return "sm_100f"
    if major == 10 and minor == 3:
        return "sm_103a" if prefer_arch_specific else "sm_103f"
    if major == 10 and minor == 0:
        return "sm_100a" if prefer_arch_specific else "sm_100f"
    if major == 10:
        return f"sm_10{minor}a" if prefer_arch_specific else "sm_100f"
    if major == 12:
        return f"sm_12{minor}a"
    return f"sm_{major}{minor}a"


def ptx_version_for(target: str | None) -> str:
    """Return the minimum PTX ISA version string for ``target`` (``"9.5"`` for ``sm_107*``/``sm_110*``, else ``"8.8"``)."""
    tgt = str(target or "").strip().lower()
    return "9.5" if tgt.startswith(("sm_107", "sm_110")) else "8.8"


def is_sm10x_target(target: str | None) -> bool:
    """Return True for datacenter Blackwell/Rubin/Thor targets (``sm_100*``, ``sm_103*``, ``sm_107*``, ``sm_110*``)."""
    return bool(target) and str(target).strip().lower().startswith(("sm_100", "sm_103", "sm_107", "sm_110"))


def supports_v8_256b(target: str | None) -> bool:
    """Return True for datacenter targets with native 256-bit ``ld/st.global.v8`` (``sm_100/103/107/110``)."""
    return is_sm10x_target(target)


def supports_clc(target: str | None = None) -> bool:
    """Return True for datacenter targets with hardware Cluster Launch Control (``sm_100/103/107/110``)."""
    return is_sm10x_target(target)


def supports_pdl(target: str | None) -> bool:
    """Return True when ``target`` supports Hopper/Blackwell Programmatic Dependent Launch (``sm_90+``)."""
    if not target:
        return False
    m = _SM_RE.fullmatch(str(target).strip().lower())
    return bool(m is not None and int(m.group(1)) >= 9)


def supports_f32x2(target: str | None) -> bool:
    """Return True when ``target`` supports Blackwell dual-issue ``.f32x2`` arithmetic (``sm_100+``)."""
    if not target:
        return False
    m = _SM_RE.fullmatch(str(target).strip().lower())
    return bool(m is not None and int(m.group(1)) >= 10)


def supports_l2_256b_hint(target: str | None) -> bool:
    """Return True when ``target`` supports ``.L2::256B`` global cache prefetch hints (``sm_100+``/``sm_120+``)."""
    if not target:
        return False
    m = _SM_RE.fullmatch(str(target).strip().lower())
    return bool(m is not None and int(m.group(1)) >= 10)


def _probe_live_device_cap_and_sms() -> tuple[int, int, int] | None:
    """Probe active device ``(major, minor, multi_processor_count)`` without creating a primary CUDA context."""
    global _LIBCUDA_PROBE_HANDLE
    if os.environ.get("CUDA_VISIBLE_DEVICES") == "":
        return None
    try:
        from . import memory_plan

        plan = memory_plan.active()
        if plan is not None:
            dev = plan.device
            sms = getattr(dev, "multi_processor_count", None)
            maj = getattr(dev, "major", None)
            minor = getattr(dev, "minor", None)
            if sms and int(sms) > 0 and maj is not None and minor is not None:
                return int(maj), int(minor), int(sms)
    except Exception:
        pass
    try:
        from . import cuda

        if cuda.is_initialized():
            maj, minor = cuda.get_device_capability()
            sms = int(cuda.get_device_properties().multi_processor_count)
            if sms > 0:
                return int(maj), int(minor), sms
    except Exception:
        pass
    if os.environ.get("SLEEK_FAST_NORM_NO_CUDA_PROBE") == "1":
        return None
    try:
        with _LIBCUDA_PROBE_LOCK:
            if _LIBCUDA_PROBE_HANDLE is None:
                _LIBCUDA_PROBE_HANDLE = ctypes.CDLL("libcuda.so.1")
            libcuda = _LIBCUDA_PROBE_HANDLE
        if int(libcuda.cuInit(0)) != 0:
            return None
        n_dev = ctypes.c_int(0)
        if int(libcuda.cuDeviceGetCount(ctypes.byref(n_dev))) != 0 or n_dev.value <= 0:
            return None
        ord_raw = os.environ.get("SLEEK_CUDA_DEVICE", "0").strip()
        dev_ord = int(ord_raw) if ord_raw.isdigit() else 0
        if dev_ord < 0 or dev_ord >= n_dev.value:
            dev_ord = 0
        dev = ctypes.c_int(0)
        if int(libcuda.cuDeviceGet(ctypes.byref(dev), dev_ord)) != 0:
            return None
        sms = ctypes.c_int(0)
        maj = ctypes.c_int(0)
        minor = ctypes.c_int(0)
        # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT=16, COMPUTE_CAPABILITY_MAJOR=75, MINOR=76
        if int(libcuda.cuDeviceGetAttribute(ctypes.byref(sms), 16, dev)) != 0 or sms.value <= 0:
            return None
        if int(libcuda.cuDeviceGetAttribute(ctypes.byref(maj), 75, dev)) != 0:
            return None
        if int(libcuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)) != 0:
            return None
        return int(maj.value), int(minor.value), int(sms.value)
    except Exception:
        return None


def resolve_sm_count(target: str | None = None, num_sms: int | None = None) -> int:
    """Resolve SM count from explicit ``num_sms``, live CUDA hardware (when matching ``target``), or offline table.

    Offline fallbacks align with ``sleek.dsl._core.base.CARDS`` / measured silicon: ``sm_100`` -> 148,
    ``sm_103`` -> 148 (measured B300 SXM6 AC; live hardware SM count is queried via CUDA when active),
    ``sm_107`` -> 148, ``sm_110`` -> 48, ``sm_120`` -> 70, ``sm_121`` -> 48, fallback -> 70.
    """
    if num_sms is not None and int(num_sms) > 0:
        return int(num_sms)
    explicit_tgt = str(target).strip().lower() if target is not None else ""
    env_tgt = os.environ.get("SLEEK_TARGET", "").strip().lower() if not explicit_tgt else ""
    eff_tgt = explicit_tgt or env_tgt

    live = _probe_live_device_cap_and_sms()
    if live is not None:
        maj, minor, live_sms = live
        live_prefix = f"sm_{maj}{minor}"
        if not eff_tgt or eff_tgt.startswith(live_prefix):
            return live_sms

    if eff_tgt:
        for prefix, default_sms in _TARGET_DEFAULT_SMS.items():
            if eff_tgt.startswith(prefix):
                return default_sms
    return 70




resolve = resolve_target
