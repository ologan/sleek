# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL Layer-2 AOT persistent multi-tensor ``AdamW`` compiler, launcher, and descriptor packer.

Collapses ``N`` per-tensor elementwise ``AdamW`` launches into 1--2 GPU-descriptor-table launches
grouped by ``(mode, grad_dtype)`` where ``mode`` is one of:
  - ``"f32"``: FP32 parameters in-place (``master_ptr == 0``),
  - ``"bf16_master"``: BF16 parameters backed by FP32 master weights (updates FP32 master + writes
    ``cvt.rn.bf16x2.f32`` to BF16 params),
  - ``"bf16_rtn"``: masterless BF16 parameters with IEEE round-to-nearest-even,
  - ``"f16_master"``: FP16 parameters backed by FP32 master weights (updates FP32 master + writes
    ``cvt.rn.f16x2.f32`` to FP16 params),
  - ``"f16_rtn"``: masterless FP16 parameters with IEEE round-to-nearest-even.

Descriptor layout (``desc_gpu``, 64 bytes = 16 ``uint32`` words / tensor, cache-line aligned):
  - ``+0``  (words 0..1):   ``uint64 p_ptr``
  - ``+8``  (words 2..3):   ``uint64 g_ptr``
  - ``+16`` (words 4..5):   ``uint64 m_ptr``
  - ``+24`` (words 6..7):   ``uint64 v_ptr``
  - ``+32`` (words 8..9):   ``uint64 master_ptr`` (``0`` when ``mode not in ("bf16_master", "f16_master")``)
  - ``+40`` (word 10):      ``uint32 numel``
  - ``+44`` (word 11):      ``uint32 flags`` (``MT_FLAG_ALIGNED`` when all active ptrs are 16B/8B aligned)
  - ``+48`` (word 12):      ``float32 lr_scale`` (IEEE-754 bits)
  - ``+52`` (word 13):      ``float32 wd_scale`` (IEEE-754 bits)
  - ``+56`` (words 14..15): ``uint64 pad`` (``0``)

Each CTA processes ``1024``-element chunks (``256`` threads x ``4`` elements/thread) via monotonic
binary search over prefix-sum ``ends_gpu`` using 128-bit ``ld/st.global.v4.f32`` (and 64-bit
``ld/st.global.v2.b32`` for BF16) with an exact scalar fallback for unaligned pointers and tails.
Device scalars ``(lr, inv_bc1, inv_bc2, clip_scale)`` are read from GPU memory after
``griddepcontrol.wait`` so dynamic LR schedules, fused global L2 grad clipping, and tick-folded
``1/K`` micro-step gradient scaling remain 100% ``CUDAGraph``-capturable with zero host syncs.
"""
from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._aot import dsl_ptx_for
from ..ptx import resolve_sm_count
from ._cute_optim import (
    CuteScalarLaunch,
    _aot_to_cubin_tuple,
    _extract_ptx_entry_name,
    _mt_adamw_max_regs,
    compile_mt_adamw_aot,
)
from ._kernels._common import cached_cubin
from ._mt_desc import (
    MT_CHUNK_ELEMS,
    MT_FLAG_ALIGNED,
    MT_MAX_NUMEL,
    MT_THREADS,
)

MT_ADAMW_DESC_BYTES: int = 64
MT_ADAMW_DESC_U32S: int = 16
MT_ADAMW_CHUNK_ELEMS: int = MT_CHUNK_ELEMS
MT_ADAMW_THREADS: int = MT_THREADS
MT_ADAMW_MAX_BLOCKS: int = 1024
MT_ADAMW_BLOCKS_PER_SM: int = 5
MT_ADAMW_MODES: tuple[str, ...] = ("f32", "bf16_master", "bf16_rtn", "f16_master", "f16_rtn")
MT_ADAMW_GRAD_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "float16")


@dataclass(frozen=True)
class MtAdamWDescriptorLayout:
    """Host-packed 64-byte/tensor descriptor table and monotonic cumulative chunk ends for MT ``AdamW``."""

    desc_np: np.ndarray
    ends_np: np.ndarray
    n_tensors: int
    total_chunks: int
    num_blocks: int
    mode: str
    dt_g: str


def mt_adamw_mode_for(dt_p: str, has_master: bool, stochastic_rounding: bool) -> str | None:
    """Return the multi-tensor ``AdamW`` kernel mode for ``(dt_p, has_master, stochastic_rounding)``, or ``None``."""
    if dt_p == "float32":
        return "f32"
    if dt_p == "bfloat16":
        if has_master:
            return "bf16_master"
        if not stochastic_rounding:
            return "bf16_rtn"
    if dt_p == "float16":
        if has_master:
            return "f16_master"
        if not stochastic_rounding:
            return "f16_rtn"
    return None


def can_use_mt_adamw_entry(
    p: Any,
    g: Any,
    m: Any,
    v: Any,
    master: Any | None,
    *,
    dt_p: str,
    dt_g: str,
    has_master: bool,
    stochastic_rounding: bool,
) -> bool:
    """Return True when a parameter/grad/state tuple is eligible for CuTe DSL Layer-2 AOT multi-tensor ``AdamW``."""
    mode = mt_adamw_mode_for(dt_p, has_master, stochastic_rounding)
    if mode is None or dt_g not in MT_ADAMW_GRAD_DTYPES:
        return False
    if has_master and master is None:
        return False
    numel = int(p.numel())
    if numel > MT_MAX_NUMEL:
        return False
    tensors = (p, g, m, v, master) if has_master else (p, g, m, v)
    for t in tensors:
        if not bool(getattr(t, "is_cuda", False)) or not t.is_contiguous() or int(t.numel()) != numel:
            return False
    if str(m.dtype.name) != "float32" or str(v.dtype.name) != "float32":
        return False
    if has_master and str(master.dtype.name) != "float32":
        return False
    return True


def _f32_to_u32(val: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", float(val)))[0])


def pack_mt_adamw_descriptors(
    entries: Sequence[tuple[Any, Any, Any, Any, Any | None, float, float]],
    *,
    mode: str,
    dt_g: str,
    chunk_elems: int = MT_ADAMW_CHUNK_ELEMS,
    max_blocks: int = MT_ADAMW_MAX_BLOCKS,
    blocks_per_sm: int = MT_ADAMW_BLOCKS_PER_SM,
    num_sms: int | None = None,
    target: str | None = None,
) -> MtAdamWDescriptorLayout:
    """Pack ``(p, g, m, v, master, lr_scale, wd_scale)`` tuples into a 64B/tensor table + ``ends_np``.

    Zero-element tensors are skipped cleanly; if all tensors are empty, returns a layout with
    ``n_tensors=0``, ``total_chunks=0``, and ``num_blocks=0``.
    """
    if mode not in MT_ADAMW_MODES:
        raise ValueError(f"pack_mt_adamw_descriptors: unsupported mode {mode!r}; expected one of {MT_ADAMW_MODES}")
    if dt_g not in MT_ADAMW_GRAD_DTYPES:
        raise ValueError(
            f"pack_mt_adamw_descriptors: unsupported grad dtype {dt_g!r}; expected one of {MT_ADAMW_GRAD_DTYPES}"
        )
    c_elems = int(chunk_elems)
    if c_elems <= 0:
        raise ValueError(f"chunk_elems must be > 0, got {chunk_elems}")

    p_align = 16 if mode == "f32" else 8
    g_align = 8 if dt_g in ("bfloat16", "float16") else 16
    use_master = mode in ("bf16_master", "f16_master")

    rows: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    ends_list: list[int] = []
    running_chunks = 0
    for p, g, m, v, master, lr_scale, wd_scale in entries:
        numel = int(p.numel())
        if numel <= 0:
            continue
        p_ptr = int(p.data_ptr())
        g_ptr = int(g.data_ptr())
        m_ptr = int(m.data_ptr())
        v_ptr = int(v.data_ptr())
        w_ptr = int(master.data_ptr()) if (use_master and master is not None) else 0
        aligned_ok = (
            (p_ptr % p_align) == 0
            and (g_ptr % g_align) == 0
            and (m_ptr % 16) == 0
            and (v_ptr % 16) == 0
            and ((not use_master) or (w_ptr % 16) == 0)
        )
        flags = MT_FLAG_ALIGNED if aligned_ok else 0
        running_chunks += (numel + c_elems - 1) // c_elems
        if running_chunks > 0xFFFFFFFF:
            raise ValueError(f"pack_mt_adamw_descriptors: total chunks {running_chunks} exceeds uint32 range")
        rows.append(
            (
                p_ptr,
                g_ptr,
                m_ptr,
                v_ptr,
                w_ptr,
                numel,
                flags,
                _f32_to_u32(lr_scale),
                _f32_to_u32(wd_scale),
            )
        )
        ends_list.append(running_chunks)

    n_active = len(rows)
    desc_np = np.zeros((n_active, MT_ADAMW_DESC_U32S), dtype=np.uint32)
    for idx, (p_ptr, g_ptr, m_ptr, v_ptr, w_ptr, numel, flags, lrs_u32, wds_u32) in enumerate(rows):
        desc_np[idx, 0] = p_ptr & 0xFFFFFFFF
        desc_np[idx, 1] = (p_ptr >> 32) & 0xFFFFFFFF
        desc_np[idx, 2] = g_ptr & 0xFFFFFFFF
        desc_np[idx, 3] = (g_ptr >> 32) & 0xFFFFFFFF
        desc_np[idx, 4] = m_ptr & 0xFFFFFFFF
        desc_np[idx, 5] = (m_ptr >> 32) & 0xFFFFFFFF
        desc_np[idx, 6] = v_ptr & 0xFFFFFFFF
        desc_np[idx, 7] = (v_ptr >> 32) & 0xFFFFFFFF
        desc_np[idx, 8] = w_ptr & 0xFFFFFFFF
        desc_np[idx, 9] = (w_ptr >> 32) & 0xFFFFFFFF
        desc_np[idx, 10] = numel
        desc_np[idx, 11] = flags
        desc_np[idx, 12] = lrs_u32
        desc_np[idx, 13] = wds_u32

    ends_np = np.asarray(ends_list, dtype=np.uint32)
    eff_sms = resolve_sm_count(target=target, num_sms=num_sms)
    cap_blocks = min(int(max_blocks), max(1, int(blocks_per_sm) * int(eff_sms))) if eff_sms > 0 else int(max_blocks)
    num_blocks = min(running_chunks, cap_blocks) if running_chunks > 0 else 0
    return MtAdamWDescriptorLayout(
        desc_np=desc_np,
        ends_np=ends_np,
        n_tensors=n_active,
        total_chunks=running_chunks,
        num_blocks=num_blocks,
        mode=mode,
        dt_g=dt_g,
    )


def upload_mt_adamw_descriptors(
    layout: MtAdamWDescriptorLayout,
    *,
    locality_domain: int | None = None,
) -> tuple[Any, Any]:
    """Allocate and upload ``(desc_gpu, ends_gpu)`` from an :class:`MtAdamWDescriptorLayout` (zero-PyTorch)."""
    import sleek

    desc_gpu = sleek.empty(
        layout.desc_np.shape,
        dtype=sleek.uint32,
        device="cuda",
        locality_domain=locality_domain,
    )
    desc_gpu.copy_(sleek.from_numpy(layout.desc_np))
    ends_gpu = sleek.empty(
        layout.ends_np.shape,
        dtype=sleek.uint32,
        device="cuda",
        locality_domain=locality_domain,
    )
    ends_gpu.copy_(sleek.from_numpy(layout.ends_np))
    return desc_gpu, ends_gpu


def generate_mt_adamw_ptx(
    *,
    target: str,
    mode: str,
    dt_g: str,
    pdl: bool = True,
) -> tuple[str, str]:
    """Return CuTe DSL Layer-2 AOT ``(entry_name, ptx)`` for persistent multi-tensor decoupled ``AdamW``."""
    if mode not in MT_ADAMW_MODES:
        raise ValueError(f"generate_mt_adamw_ptx: unsupported mode {mode!r}; expected one of {MT_ADAMW_MODES}")
    if dt_g not in MT_ADAMW_GRAD_DTYPES:
        raise ValueError(
            f"generate_mt_adamw_ptx: unsupported grad dtype {dt_g!r}; expected one of {MT_ADAMW_GRAD_DTYPES}"
        )
    art = compile_mt_adamw_aot(target=target, mode=mode, dt_g=dt_g, pdl=pdl, allow_spill=False)
    ptx = dsl_ptx_for(art)
    return _extract_ptx_entry_name(ptx, art.name), ptx


@cached_cubin(maxsize=64)
def compile_mt_adamw_cubin(
    target: str,
    mode: str,
    dt_g: str,
    allow_spill: bool = False,
    pdl: bool = True,
) -> tuple[str, bytes, dict[str, int], str]:
    """Pure-CPU compile, spill-check, and fence/PDL-lint a CuTe DSL multi-tensor ``AdamW`` kernel."""
    if mode not in MT_ADAMW_MODES:
        raise ValueError(f"compile_mt_adamw_cubin: unsupported mode {mode!r}; expected one of {MT_ADAMW_MODES}")
    if dt_g not in MT_ADAMW_GRAD_DTYPES:
        raise ValueError(
            f"compile_mt_adamw_cubin: unsupported grad dtype {dt_g!r}; expected one of {MT_ADAMW_GRAD_DTYPES}"
        )
    art = compile_mt_adamw_aot(target=target, mode=mode, dt_g=dt_g, pdl=pdl, allow_spill=allow_spill)
    return _aot_to_cubin_tuple(
        art,
        target=target,
        allow_spill=allow_spill,
        max_regs=_mt_adamw_max_regs(target),
    )


def prepare_mt_adamw_launch(
    *,
    target: str,
    mode: str,
    dt_g: str,
    pdl: bool,
    allow_spill: bool,
    desc_gpu: Any,
    ends_gpu: Any,
    s_lr: Any,
    s_inv_bc1: Any,
    s_inv_bc2: Any,
    s_clip_scale: Any,
    n_tensors: int,
    total_chunks: int,
    wd: float,
    b1: float,
    b2: float,
    eps: float,
    found_inf: Any | None,
    num_blocks: int,
    keep_tensors: tuple[Any, ...] = (),
) -> CuteScalarLaunch:
    """Prepare a zero-allocation Layer-2 ``CuteScalarLaunch`` handle for persistent multi-tensor ``AdamW``."""
    art = compile_mt_adamw_aot(target=target, mode=mode, dt_g=dt_g, pdl=pdl, allow_spill=allow_spill)
    finf_val = found_inf if found_inf is not None else 0
    typed_args: list[tuple[str, Any]] = [
        ("u64", desc_gpu),
        ("u64", ends_gpu),
        ("u64", s_lr),
        ("u64", s_inv_bc1),
        ("u64", s_inv_bc2),
        ("u64", s_clip_scale),
        ("u32", int(n_tensors)),
        ("u32", int(total_chunks)),
        ("f32", float(wd)),
        ("f32", float(b1)),
        ("f32", float(b2)),
        ("f32", float(eps)),
        ("u64", finf_val),
        ("i32", int(num_blocks)),
    ]
    return CuteScalarLaunch(art, typed_args, keep_tensors=tuple(t for t in keep_tensors if t is not None))


__all__ = [
    "MT_ADAMW_BLOCKS_PER_SM",
    "MT_ADAMW_CHUNK_ELEMS",
    "MT_ADAMW_DESC_BYTES",
    "MT_ADAMW_DESC_U32S",
    "MT_ADAMW_GRAD_DTYPES",
    "MT_ADAMW_MAX_BLOCKS",
    "MT_ADAMW_MODES",
    "MT_ADAMW_THREADS",
    "MtAdamWDescriptorLayout",
    "can_use_mt_adamw_entry",
    "compile_mt_adamw_cubin",
    "generate_mt_adamw_ptx",
    "mt_adamw_mode_for",
    "pack_mt_adamw_descriptors",
    "prepare_mt_adamw_launch",
    "upload_mt_adamw_descriptors",
]
