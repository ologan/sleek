# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""FlexAttention-style CSR ``BlockMask`` for O(1) sparse KV/Q block skipping on Blackwell.

Standard-library only at import time (NumPy is imported lazily inside constructors).

Bit-31 encoding:
  Every entry in ``kv_indices`` (forward) and ``q_indices`` (backward) is a signed ``int32``:
    - ``raw < 0`` (bit 31 set, ``raw = idx | -0x80000000``): **FULL** block (all elements unmasked;
      kernels run the branchless unmasked fast path with zero elementwise mask overhead).
    - ``raw >= 0``: **PARTIAL** block (at least one element masked; kernels apply elementwise
      causal / window / ``mask_mod`` / ``doc_id`` masking).
    - Physical block index is always ``raw & 0x7FFFFFFF``.

Deterministic sparse backward (``q_sem_ranks``):
  For each KV block ``work_n`` and active Q-step ``s`` targeting Q-block ``qb``,
  ``q_sem_ranks[b, h, work_n, s]`` records the exact 0-based dense rank of ``work_n`` among
  all KV blocks that touch ``qb``. The SM10x ``tcgen05`` backward semaphore ``dq_sem`` waits
  on ``want_sem == q_sem_ranks[...]`` and increments by 1, giving bit-exact deterministic ``dQ``
  on arbitrary sparse masks with zero deadlock for both 1-CTA and 2-CTA schedules.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

FULL_BLOCK_BIT_U32 = 0x80000000
INDEX_MASK_I32 = 0x7FFFFFFF


def _encode_index(idx: int, is_full: bool) -> int:
    if is_full:
        # Signed int32 with bit 31 set (negative value)
        return int(idx) - 0x80000000
    return int(idx)


def _decode_index(raw: int) -> tuple[int, bool]:
    if raw < 0:
        return int(raw & INDEX_MASK_I32), True
    return int(raw), False


def _build_csr_from_state(state: Any) -> tuple[Any, Any, Any, Any, Any]:
    """Convert a 4-D ``int8`` block-state array ``(B, H, NQ, NKV)`` in ``{0=empty, 1=partial, 2=full}``
    into ``(kv_num_blocks, kv_indices, q_num_blocks, q_indices, q_sem_ranks)``.
    """
    import numpy as np

    B, H, nq, nkv = state.shape
    active = state > 0
    kv_num = active.sum(axis=3, dtype=np.int32)
    max_kv = max(1, int(kv_num.max()))
    kv_idx = np.zeros((B, H, nq, max_kv), dtype=np.int32)

    q_num = active.sum(axis=2, dtype=np.int32)
    max_q = max(1, int(q_num.max()))
    q_idx = np.zeros((B, H, nkv, max_q), dtype=np.int32)
    q_sem = np.zeros((B, H, nkv, max_q), dtype=np.int32)

    for b in range(B):
        for h in range(H):
            st_bh = state[b, h]
            # Forward CSR: active KV blocks per Q block
            for qb in range(nq):
                ks = np.flatnonzero(st_bh[qb] > 0)
                if ks.size:
                    full_flags = st_bh[qb, ks] == 2
                    enc = ks.astype(np.int32)
                    enc = np.where(full_flags, (enc.astype(np.uint32) | np.uint32(FULL_BLOCK_BIT_U32)).view(np.int32), enc)
                    kv_idx[b, h, qb, : ks.size] = enc
            # Backward CSR: active Q blocks per KV block + dense per-qb arrival rank
            qb_rank_counter = np.zeros((nq,), dtype=np.int32)
            for kb in range(nkv):
                qs = np.flatnonzero(st_bh[:, kb] > 0)
                if qs.size:
                    full_flags = st_bh[qs, kb] == 2
                    enc = qs.astype(np.int32)
                    enc = np.where(full_flags, (enc.astype(np.uint32) | np.uint32(FULL_BLOCK_BIT_U32)).view(np.int32), enc)
                    q_idx[b, h, kb, : qs.size] = enc
                    ranks = qb_rank_counter[qs]
                    q_sem[b, h, kb, : qs.size] = ranks
                    qb_rank_counter[qs] += 1
    return kv_num, kv_idx, q_num, q_idx, q_sem


@dataclass
class BlockMask:
    """Block-sparse CSR schedule for forward and deterministic backward Blackwell attention."""

    batch_size: int
    num_heads: int
    q_len: int
    kv_len: int
    q_block_size: int
    kv_block_size: int
    kv_num_blocks: Any  # int32[B_m, H_m, n_q_blocks]
    kv_indices: Any  # int32[B_m, H_m, n_q_blocks, max_kv_blocks]
    q_num_blocks: Any  # int32[B_m, H_m, n_kv_blocks]
    q_indices: Any  # int32[B_m, H_m, n_kv_blocks, max_q_blocks]
    q_sem_ranks: Any  # int32[B_m, H_m, n_kv_blocks, max_q_blocks]
    block_state: Any  # int8[B_m, H_m, n_q_blocks, n_kv_blocks] in {0, 1, 2}
    mask_mod: Any = None
    doc_id: Any = None
    doc_causal: bool = True
    doc_window: int = 0
    _adapt_cache: dict[tuple[int, int, int | None], BlockMask] = field(default_factory=dict, repr=False, compare=False)

    def explain(self) -> str:
        """Render a concise human-readable summary of tile geometry, sparsity, and mask semantics."""
        total = int(self.block_state.size)
        active = int((self.block_state > 0).sum())
        full = int((self.block_state == 2).sum())
        partial = active - full
        parts: list[str] = []
        if self.mask_mod is not None:
            from .._core.score_mod import ScoreCond, format_score_cond

            parts.append(
                f"mask_mod={format_score_cond(self.mask_mod)}"
                if isinstance(self.mask_mod, ScoreCond)
                else f"mask_mod={getattr(self.mask_mod, '__name__', type(self.mask_mod).__name__)}"
            )
        if self.doc_id is not None:
            parts.append(f"doc_id(shape={tuple(self.doc_id.shape)}, causal={self.doc_causal}, window={self.doc_window})")
        mode_s = " ; ".join(parts) if parts else "explicit block_state"
        return (
            f"BlockMask: B={self.batch_size}, H={self.num_heads}, Q={self.q_len}, KV={self.kv_len} "
            f"[tile={self.q_block_size}x{self.kv_block_size}, grid={self.n_q_blocks}x{self.n_kv_blocks}]\n"
            f"  sparsity : {self.sparsity * 100.0:.1f}% skipped ({active}/{total} active: "
            f"{full} FULL, {partial} PARTIAL)\n"
            f"  semantics: {mode_s}"
        )

    def __str__(self) -> str:
        return self.explain()

    @property
    def n_q_blocks(self) -> int:
        return int(self.kv_num_blocks.shape[2])

    @property
    def n_kv_blocks(self) -> int:
        return int(self.q_num_blocks.shape[2])

    @property
    def sparsity(self) -> float:
        """Fraction of ``(q_block, kv_block)`` tiles skipped completely (in ``[0.0, 1.0]``)."""
        total = int(self.block_state.size)
        if total == 0:
            return 0.0
        active = int((self.block_state > 0).sum())
        return float(total - active) / float(total)

    @property
    def full_fraction(self) -> float:
        """Fraction of active blocks marked ``FULL`` (zero elementwise mask overhead)."""
        active = int((self.block_state > 0).sum())
        if active == 0:
            return 0.0
        full = int((self.block_state == 2).sum())
        return float(full) / float(active)

    def adapt(self, q_block_size: int, kv_block_size: int, *, h_kv: int | None = None) -> BlockMask:
        """Return a ``BlockMask`` aligned to ``(q_block_size, kv_block_size)`` (and optional GQA ``h_kv``).

        Cached on the instance so repeated calls in a training loop cost <1 us.
        """
        qb_t = int(q_block_size)
        kb_t = int(kv_block_size)
        h_kv_t = int(h_kv) if h_kv is not None else None
        key = (qb_t, kb_t, h_kv_t)
        if qb_t == self.q_block_size and kb_t == self.kv_block_size and (
            h_kv_t is None or int(self.block_state.shape[1]) in (1, h_kv_t)
        ):
            return self
        cached = self._adapt_cache.get(key)
        if cached is not None:
            return cached

        import numpy as np

        st = self.block_state
        B, H, nq, nkv = st.shape

        # Adjust Q dimension
        if qb_t > self.q_block_size:
            if qb_t % self.q_block_size != 0:
                raise ValueError(f"Cannot coarsen q_block_size {self.q_block_size} -> {qb_t} (not divisible)")
            fq = qb_t // self.q_block_size
            pad_q = (-nq) % fq
            if pad_q:
                st = np.pad(st, ((0, 0), (0, 0), (0, pad_q), (0, 0)), mode="constant", constant_values=0)
            st_g = st.reshape(B, H, st.shape[2] // fq, fq, nkv)
            any_act = (st_g > 0).any(axis=3)
            all_full = (st_g == 2).all(axis=3)
            st = np.where(all_full, np.int8(2), np.where(any_act, np.int8(1), np.int8(0)))
        elif qb_t < self.q_block_size:
            if self.q_block_size % qb_t != 0:
                raise ValueError(f"Cannot refine q_block_size {self.q_block_size} -> {qb_t} (not divisible)")
            fq = self.q_block_size // qb_t
            target_nq = (self.q_len + qb_t - 1) // qb_t
            st = np.repeat(st, fq, axis=2)[:, :, :target_nq, :]

        # Adjust KV dimension
        nq_cur = st.shape[2]
        if kb_t > self.kv_block_size:
            if kb_t % self.kv_block_size != 0:
                raise ValueError(f"Cannot coarsen kv_block_size {self.kv_block_size} -> {kb_t} (not divisible)")
            fk = kb_t // self.kv_block_size
            pad_k = (-nkv) % fk
            if pad_k:
                st = np.pad(st, ((0, 0), (0, 0), (0, 0), (0, pad_k)), mode="constant", constant_values=0)
            st_g = st.reshape(B, H, nq_cur, st.shape[3] // fk, fk)
            any_act = (st_g > 0).any(axis=4)
            all_full = (st_g == 2).all(axis=4)
            st = np.where(all_full, np.int8(2), np.where(any_act, np.int8(1), np.int8(0)))
        elif kb_t < self.kv_block_size:
            if self.kv_block_size % kb_t != 0:
                raise ValueError(f"Cannot refine kv_block_size {self.kv_block_size} -> {kb_t} (not divisible)")
            fk = self.kv_block_size // kb_t
            target_nk = (self.kv_len + kb_t - 1) // kb_t
            st = np.repeat(st, fk, axis=3)[:, :, :, :target_nk]

        # When refining to smaller blocks with a symbolic mask_mod or doc_id, refine ONLY PARTIAL (1)
        # sub-blocks so parent EMPTY (0) and FULL (2) cells (e.g. strided sparsity) are strictly preserved!
        if (qb_t < self.q_block_size or kb_t < self.kv_block_size) and (
            self.mask_mod is not None or self.doc_id is not None
        ) and np.any(st == 1):
            if self.doc_id is not None and self.mask_mod is None:
                ref_bm = document_block_mask(
                    doc_id=self.doc_id,
                    causal=self.doc_causal,
                    window=self.doc_window,
                    q_block_size=qb_t,
                    kv_block_size=kb_t,
                )
            else:
                ref_bm = create_block_mask(
                    self.mask_mod,
                    B=int(st.shape[0]),
                    H=int(st.shape[1]),
                    Q_LEN=self.q_len,
                    KV_LEN=self.kv_len,
                    q_block_size=qb_t,
                    kv_block_size=kb_t,
                    doc_id=self.doc_id,
                )
            st = np.where(st == 1, ref_bm.block_state, st).astype(np.int8)

        # Optional GQA KV-group unioning for backward when H_m == H_q > H_kv
        if h_kv_t is not None and st.shape[1] not in (1, h_kv_t):
            if st.shape[1] % h_kv_t != 0:
                raise ValueError(f"BlockMask H={st.shape[1]} not divisible by h_kv={h_kv_t}")
            g = st.shape[1] // h_kv_t
            st_h = st.reshape(B, h_kv_t, g, st.shape[2], st.shape[3])
            any_act = (st_h > 0).any(axis=2)
            all_full = (st_h == 2).all(axis=2)
            st = np.where(all_full, np.int8(2), np.where(any_act, np.int8(1), np.int8(0)))

        kv_num, kv_idx, q_num, q_idx, q_sem = _build_csr_from_state(st)
        out = BlockMask(
            batch_size=int(st.shape[0]),
            num_heads=int(st.shape[1]),
            q_len=self.q_len,
            kv_len=self.kv_len,
            q_block_size=qb_t,
            kv_block_size=kb_t,
            kv_num_blocks=kv_num,
            kv_indices=kv_idx,
            q_num_blocks=q_num,
            q_indices=q_idx,
            q_sem_ranks=q_sem,
            block_state=st,
            mask_mod=self.mask_mod,
            doc_id=self.doc_id,
            doc_causal=self.doc_causal,
            doc_window=self.doc_window,
        )
        self._adapt_cache[key] = out
        return out

    def materialize_dense_mask(
        self,
        *,
        batch_size: int | None = None,
        num_heads: int | None = None,
    ):
        """Materialize the exact boolean ``[B, H, Q_LEN, KV_LEN]`` mask for float64 oracle verification."""
        import numpy as np

        from .._core.score_mod import trace_mask_mod
        from .model_oracles import eval_cond_numpy

        B = int(batch_size or self.batch_size)
        H = int(num_heads or self.num_heads)
        bm_b, bm_h, nq, nkv = self.block_state.shape
        qb, kb = self.q_block_size, self.kv_block_size
        out = np.zeros((B, H, self.q_len, self.kv_len), dtype=bool)
        q_grid = np.arange(self.q_len, dtype=np.int32)
        k_grid = np.arange(self.kv_len, dtype=np.int32)
        m_expr = None
        if self.mask_mod is not None:
            try:
                m_expr = trace_mask_mod(self.mask_mod)
            except Exception:
                m_expr = None
        doc_arr = None
        if self.doc_id is not None:
            doc_arr = np.asarray(self.doc_id, dtype=np.int32)
            if doc_arr.ndim == 1:
                doc_arr = np.broadcast_to(doc_arr[None, :], (B, self.q_len))

        for b in range(B):
            mb = b if bm_b > 1 else 0
            for h in range(H):
                mh = h if bm_h > 1 else 0
                st_bh = self.block_state[mb, mh]
                for qi in range(nq):
                    q0, q1 = qi * qb, min(self.q_len, (qi + 1) * qb)
                    if q0 >= q1:
                        continue
                    for ki in range(nkv):
                        s = int(st_bh[qi, ki])
                        if s == 0:
                            continue
                        k0, k1 = ki * kb, min(self.kv_len, (ki + 1) * kb)
                        if k0 >= k1:
                            continue
                        if s == 2:
                            out[b, h, q0:q1, k0:k1] = True
                        else:
                            qq = q_grid[q0:q1, None]
                            kk = k_grid[None, k0:k1]
                            ok = np.ones((q1 - q0, k1 - k0), dtype=bool)
                            if m_expr is not None:
                                ok &= eval_cond_numpy(m_expr, q_pos=qq, k_pos=kk, head=h, h_q=H, batch=b)
                            elif callable(self.mask_mod):
                                ok &= np.asarray(self.mask_mod(b, h, qq, kk), dtype=bool)
                            if doc_arr is not None:
                                ok &= (doc_arr[b, q0:q1, None] == doc_arr[b, None, k0:k1])
                            out[b, h, q0:q1, k0:k1] = ok
        return out


def create_block_mask(
    mask_mod: Callable | Any,
    B: int | None,
    H: int | None,
    Q_LEN: int,
    KV_LEN: int,
    *,
    q_block_size: int = 128,
    kv_block_size: int = 128,
    doc_id: Any = None,
) -> BlockMask:
    """Classify every ``(q_block, kv_block)`` tile into ``EMPTY / PARTIAL / FULL`` and build CSR indices.

    ``mask_mod`` may be:
      - A symbolic ``ScoreCond`` / 4-arg callable ``(q_pos, k_pos, head, h_q) -> ScoreCond``, OR
      - A vectorized NumPy callable ``(b, h, q_idx, kv_idx) -> bool array`` (FlexAttention signature).
    Pass ``B=None`` or ``H=None`` to broadcast across batch or heads (``B_m=1`` / ``H_m=1``).
    """
    import numpy as np

    from .._core.score_mod import ScoreCond, trace_mask_mod
    from .model_oracles import eval_cond_numpy

    bm_b = 1 if B is None else int(B)
    bm_h = 1 if H is None else int(H)
    ql = int(Q_LEN)
    kvl = int(KV_LEN)
    qb = int(q_block_size)
    kb = int(kv_block_size)
    nq = (ql + qb - 1) // qb
    nkv = (kvl + kb - 1) // kb

    sym_cond: ScoreCond | None = None
    if isinstance(mask_mod, ScoreCond):
        sym_cond = mask_mod
    elif mask_mod is not None:
        try:
            sym_cond = trace_mask_mod(mask_mod)
        except Exception:
            sym_cond = None

    doc_arr = None
    if doc_id is not None:
        doc_arr = np.asarray(doc_id, dtype=np.int32)
        if doc_arr.ndim == 1:
            doc_arr = doc_arr[None, :]
        if bm_b == 1 and doc_arr.shape[0] > 1:
            bm_b = int(doc_arr.shape[0])

    state = np.zeros((bm_b, bm_h, nq, nkv), dtype=np.int8)
    q_all = np.arange(ql, dtype=np.int32)
    k_all = np.arange(kvl, dtype=np.int32)

    for b in range(bm_b):
        for h in range(bm_h):
            for qi in range(nq):
                q0, q1 = qi * qb, min(ql, (qi + 1) * qb)
                qq = q_all[q0:q1, None]
                for ki in range(nkv):
                    k0, k1 = ki * kb, min(kvl, (ki + 1) * kb)
                    kk = k_all[None, k0:k1]
                    if sym_cond is not None:
                        ok = eval_cond_numpy(sym_cond, q_pos=qq, k_pos=kk, head=h, h_q=max(1, bm_h), batch=b)
                    elif callable(mask_mod):
                        ok = np.asarray(mask_mod(b, h, qq, kk), dtype=bool)
                    else:
                        ok = np.ones((q1 - q0, k1 - k0), dtype=bool)
                    if doc_arr is not None:
                        db = b if doc_arr.shape[0] > 1 else 0
                        ok = ok & (doc_arr[db, q0:q1, None] == doc_arr[db, None, k0:k1])
                    if not ok.any():
                        state[b, h, qi, ki] = 0
                    elif ok.all() and (q1 - q0 == qb) and (k1 - k0 == kb):
                        state[b, h, qi, ki] = 2
                    else:
                        state[b, h, qi, ki] = 1

    kv_num, kv_idx, q_num, q_idx, q_sem = _build_csr_from_state(state)
    return BlockMask(
        batch_size=bm_b,
        num_heads=bm_h,
        q_len=ql,
        kv_len=kvl,
        q_block_size=qb,
        kv_block_size=kb,
        kv_num_blocks=kv_num,
        kv_indices=kv_idx,
        q_num_blocks=q_num,
        q_indices=q_idx,
        q_sem_ranks=q_sem,
        block_state=state,
        mask_mod=sym_cond if sym_cond is not None else mask_mod,
        doc_id=doc_arr,
    )


def causal_block_mask(
    Q_LEN: int,
    KV_LEN: int | None = None,
    *,
    batch: int | None = None,
    heads: int | None = None,
    q_block_size: int = 128,
    kv_block_size: int = 128,
) -> BlockMask:
    """Standard lower-triangular causal ``BlockMask`` (broadcast across batch & heads by default)."""
    from .._core.score_mod import K_POS, Q_POS

    return create_block_mask(
        K_POS <= Q_POS,
        B=batch,
        H=heads,
        Q_LEN=Q_LEN,
        KV_LEN=Q_LEN if KV_LEN is None else KV_LEN,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
    )


def sliding_window_block_mask(
    window: int,
    Q_LEN: int,
    KV_LEN: int | None = None,
    *,
    batch: int | None = None,
    heads: int | None = None,
    causal: bool = True,
    q_block_size: int = 128,
    kv_block_size: int = 128,
) -> BlockMask:
    """Sliding-window ``BlockMask`` attending to ``window`` keys (inclusive)."""
    from .._core.score_mod import K_POS, Q_POS

    w = int(window)
    cond = ((K_POS <= Q_POS) & ((Q_POS - K_POS) < w)) if causal else (abs(Q_POS - K_POS) < w)
    return create_block_mask(
        cond,
        B=batch,
        H=heads,
        Q_LEN=Q_LEN,
        KV_LEN=Q_LEN if KV_LEN is None else KV_LEN,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
    )


def prefix_lm_block_mask(
    prefix_len: int,
    Q_LEN: int,
    KV_LEN: int | None = None,
    *,
    batch: int | None = None,
    heads: int | None = None,
    q_block_size: int = 128,
    kv_block_size: int = 128,
) -> BlockMask:
    """Prefix-LM ``BlockMask``: bidirectional on ``k < prefix_len``, causal on ``k >= prefix_len``."""
    from .._core.score_mod import K_POS, Q_POS

    p = int(prefix_len)
    cond = (K_POS < p) | (K_POS <= Q_POS)
    return create_block_mask(
        cond,
        B=batch,
        H=heads,
        Q_LEN=Q_LEN,
        KV_LEN=Q_LEN if KV_LEN is None else KV_LEN,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
    )


def document_block_mask(
    cu_seqlens: Any = None,
    seq_len: int | None = None,
    *,
    doc_id: Any = None,
    batch: int | None = None,
    heads: int | None = None,
    causal: bool = True,
    window: int = 0,
    q_block_size: int = 128,
    kv_block_size: int = 128,
) -> BlockMask:
    """Multi-document packed ``BlockMask`` from ``cu_seqlens`` or ``doc_id[B, T]``.

    Supports arbitrary unaligned document boundaries: cross-document blocks are skipped in O(1),
    interior same-document blocks run branchless ``FULL``, and boundary blocks run exact
    elementwise ``doc_id[b, q] == doc_id[b, k]`` masking.
    """
    import numpy as np

    from .._core.score_mod import K_POS, Q_POS

    if doc_id is None:
        if cu_seqlens is None:
            raise ValueError("document_block_mask requires either doc_id or cu_seqlens")
        cu = np.asarray(cu_seqlens, dtype=np.int32)
        if cu.ndim == 1:
            cu = cu[None, :]
        B_cu = int(cu.shape[0])
        T = int(seq_len) if seq_len is not None else int(cu[0, -1])
        B_eff = int(batch) if (batch is not None and B_cu == 1) else B_cu
        did = np.zeros((B_eff, T), dtype=np.int32)
        for b in range(B_eff):
            src_b = b if B_cu > 1 else 0
            for idx in range(cu.shape[1] - 1):
                lo, hi = int(cu[src_b, idx]), min(T, int(cu[src_b, idx + 1]))
                if lo < hi:
                    did[b, lo:hi] = idx
        doc_arr = did
    else:
        doc_arr = np.asarray(doc_id, dtype=np.int32)
        if doc_arr.ndim == 1:
            doc_arr = doc_arr[None, :]
    B, T = int(doc_arr.shape[0]), int(doc_arr.shape[1])
    if causal and int(window) > 0:
        cond = (K_POS <= Q_POS) & ((Q_POS - K_POS) < int(window))
    elif causal:
        cond = K_POS <= Q_POS
    elif int(window) > 0:
        cond = abs(Q_POS - K_POS) < int(window)
    else:
        cond = None
    bm = create_block_mask(
        cond,
        B=B,
        H=heads,
        Q_LEN=T,
        KV_LEN=T,
        q_block_size=q_block_size,
        kv_block_size=kv_block_size,
        doc_id=doc_arr,
    )
    bm.doc_causal = bool(causal)
    bm.doc_window = int(window)
    return bm


def strided_block_mask(
    Q_LEN: int,
    KV_LEN: int | None = None,
    *,
    local_blocks: int = 1,
    stride_blocks: int | None = None,
    stride: int | None = None,
    batch: int | None = None,
    heads: int | None = None,
    causal: bool = True,
    q_block_size: int = 128,
    kv_block_size: int = 128,
) -> BlockMask:
    """Block-sparse local + strided ``BlockMask`` (e.g. ~75% sparsity for ``stride=4``)."""
    import numpy as np

    ql = int(Q_LEN)
    kvl = ql if KV_LEN is None else int(KV_LEN)
    qb = int(q_block_size)
    kb = int(kv_block_size)
    st_blk = int(stride_blocks if stride_blocks is not None else (stride if stride is not None else 4))
    bm_b = 1 if batch is None else int(batch)
    bm_h = 1 if heads is None else int(heads)
    nq = (ql + qb - 1) // qb
    nkv = (kvl + kb - 1) // kb
    state1 = np.zeros((1, 1, nq, nkv), dtype=np.int8)
    for qi in range(nq):
        q_end = min(ql, (qi + 1) * qb)
        q_full = (q_end - qi * qb) == qb
        for ki in range(nkv):
            k_start = ki * kb
            k_end = min(kvl, (ki + 1) * kb)
            k_full = (k_end - k_start) == kb
            if causal and k_start >= q_end:
                continue
            is_local = abs(qi - ki) < int(local_blocks)
            is_strided = (ki % st_blk) == 0
            if not (is_local or is_strided):
                continue
            if causal and k_end > qi * qb:
                # Diagonal partial block
                state1[0, 0, qi, ki] = 1
            elif q_full and k_full:
                state1[0, 0, qi, ki] = 2
            else:
                state1[0, 0, qi, ki] = 1
    state = np.broadcast_to(state1, (bm_b, bm_h, nq, nkv)).copy()
    kv_num, kv_idx, q_num, q_idx, q_sem = _build_csr_from_state(state)
    from .._core.score_mod import K_POS, Q_POS

    return BlockMask(
        batch_size=bm_b,
        num_heads=bm_h,
        q_len=ql,
        kv_len=kvl,
        q_block_size=qb,
        kv_block_size=kb,
        kv_num_blocks=kv_num,
        kv_indices=kv_idx,
        q_num_blocks=q_num,
        q_indices=q_idx,
        q_sem_ranks=q_sem,
        block_state=state,
        mask_mod=(K_POS <= Q_POS) if causal else None,
        doc_id=None,
    )


__all__ = [
    "FULL_BLOCK_BIT_U32",
    "INDEX_MASK_I32",
    "BlockMask",
    "create_block_mask",
    "causal_block_mask",
    "sliding_window_block_mask",
    "prefix_lm_block_mask",
    "document_block_mask",
    "strided_block_mask",
]
