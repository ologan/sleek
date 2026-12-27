# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Pure-NumPy CPU reference oracle for GPU-side dynamic CSR ``BlockMask`` construction.

Standard-library only at import time (NumPy is imported lazily inside oracle helpers so
``sleek.dsl`` / ``sleek.dsl.block_mask`` stay pure-stdlib). Device-side CuTe DSL kernels,
allocation, caching, and CUDA launching live in :mod:`sleek.dsl._device.block_mask_gpu`.

Negative ``doc_id`` semantics:
  - Positions with ``doc_id[b, pos] < 0`` (e.g. ``-1`` padded tails in dynamic packed sequences)
    are treated as unconditionally masked (never match any query or key, including other ``-1``
    slots), so tiles consisting solely of ``doc_id < 0`` slots are classified ``0 (EMPTY)`` and
    skipped in ``O(1)``.
  - For non-negative ``doc_id >= 0``, tile states and CSR buffers match CPU
    :func:`sleek.dsl.block_mask.document_block_mask` / :func:`create_block_mask` bit-for-bit
    (including boundary partial tiles when ``L % q_block_size != 0`` or ``L % kv_block_size != 0``
    being marked ``1 (PARTIAL)`` rather than ``2 (FULL)``).
"""
from __future__ import annotations

from typing import Any

from .block_mask import _build_csr_from_state


def _make_doc_mask_mod(causal: bool, window: int) -> Any:
    """Build symbolic ``ScoreCond`` matching :func:`document_block_mask` for ``causal`` & ``window``."""
    w = int(window)
    if not causal and w <= 0:
        return None
    from .._core.score_mod import K_POS, Q_POS

    if causal and w > 0:
        return (K_POS <= Q_POS) & ((Q_POS - K_POS) < w)
    if causal:
        return K_POS <= Q_POS
    return abs(Q_POS - K_POS) < w


def document_block_mask_state_numpy(
    doc_id: Any,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    causal: bool = True,
    window: int = 0,
):
    """Exact CPU reference for GPU ``doc_block_state`` returning ``int8[B, 1, NQ, NKV]`` in ``{0, 1, 2}``.

    Element ``(q, k)`` is unmasked iff:
      1. ``doc_id[b, q] >= 0`` and ``doc_id[b, k] >= 0`` and ``doc_id[b, q] == doc_id[b, k]``
      2. ``(not causal) or (k <= q)``
      3. ``(window <= 0) or (abs(q - k) < window)`` (equivalent to ``(q - k) < window`` when causal)

    Boundary partial tiles (``q_hi - q_lo < q_block_size`` or ``k_hi - k_lo < kv_block_size``)
    are classified as ``1 (PARTIAL)`` when non-empty, matching :func:`create_block_mask` bit-for-bit.
    """
    import numpy as np

    qb = int(q_block_size)
    kb = int(kv_block_size)
    win = int(window)
    if qb <= 0 or kb <= 0:
        raise ValueError(f"q_block_size and kv_block_size must be positive, got ({qb}, {kb})")
    if win < 0:
        raise ValueError(f"window must be >= 0, got {win}")

    arr = np.asarray(doc_id, dtype=np.int32)
    if arr.ndim == 1:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"doc_id must be 1-D (L,) or 2-D (B, L), got shape {arr.shape}")
    B, L = int(arr.shape[0]), int(arr.shape[1])
    if B <= 0 or L <= 0:
        raise ValueError(f"doc_id batch_size and seq_len must be positive, got shape {arr.shape}")

    nq = (L + qb - 1) // qb
    nkv = (L + kb - 1) // kb
    state = np.zeros((B, 1, nq, nkv), dtype=np.int8)
    pos = np.arange(L, dtype=np.int32)

    for b in range(B):
        did_b = arr[b]
        valid_b = did_b >= 0
        for qi in range(nq):
            q0 = qi * qb
            q1 = min(L, q0 + qb)
            dq = did_b[q0:q1, None]
            vq = valid_b[q0:q1, None]
            qq = pos[q0:q1, None]
            q_full = (q1 - q0) == qb
            for ki in range(nkv):
                k0 = ki * kb
                k1 = min(L, k0 + kb)
                if causal and k0 >= q1:
                    continue
                if win > 0:
                    if (q0 - (k1 - 1)) >= win:
                        continue
                    if (not causal) and (k0 - (q1 - 1)) >= win:
                        continue
                dk = did_b[None, k0:k1]
                vk = valid_b[None, k0:k1]
                kk = pos[None, k0:k1]
                ok = vq & vk & (dq == dk)
                if causal:
                    ok = ok & (kk <= qq)
                if win > 0:
                    ok = ok & (np.abs(qq - kk) < win)
                if not ok.any():
                    state[b, 0, qi, ki] = 0
                elif ok.all() and q_full and ((k1 - k0) == kb):
                    state[b, 0, qi, ki] = 2
                else:
                    state[b, 0, qi, ki] = 1
    return state


def document_block_mask_csr_numpy(
    doc_id: Any,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    causal: bool = True,
    window: int = 0,
    pad_to_full: bool = False,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Exact CPU reference returning ``(block_state, kv_num, kv_idx, q_num, q_idx, q_sem)``.

    When ``pad_to_full=True``, pads ``kv_indices`` to trailing dim ``NKV`` and ``q_indices`` /
    ``q_sem_ranks`` to trailing dim ``NQ`` with zeros, matching the static GPU workspace shapes
    element-for-element.
    """
    import numpy as np

    state = document_block_mask_state_numpy(
        doc_id,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
        causal=causal,
        window=window,
    )
    kv_num, kv_idx, q_num, q_idx, q_sem = _build_csr_from_state(state)
    if pad_to_full:
        B, H, nq, nkv = state.shape
        if kv_idx.shape[3] < nkv:
            pad = np.zeros((B, H, nq, nkv), dtype=np.int32)
            pad[:, :, :, : kv_idx.shape[3]] = kv_idx
            kv_idx = pad
        if q_idx.shape[3] < nq:
            pad_qi = np.zeros((B, H, nkv, nq), dtype=np.int32)
            pad_qi[:, :, :, : q_idx.shape[3]] = q_idx
            q_idx = pad_qi
            pad_qs = np.zeros((B, H, nkv, nq), dtype=np.int32)
            pad_qs[:, :, :, : q_sem.shape[3]] = q_sem
            q_sem = pad_qs
    return state, kv_num, kv_idx, q_num, q_idx, q_sem


def _to_host_numpy(t: Any):
    """Copy a GPU or host tensor/array to a contiguous host NumPy array."""
    import numpy as np

    if hasattr(t, "cpu"):
        arr = t.cpu()
        if hasattr(arr, "numpy"):
            return np.ascontiguousarray(arr.numpy())
    if hasattr(t, "numpy"):
        return np.ascontiguousarray(t.numpy())
    return np.ascontiguousarray(t)


__all__ = [
    "document_block_mask_csr_numpy",
    "document_block_mask_state_numpy",
]
