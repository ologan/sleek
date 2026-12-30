# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Unified CuTe-DSL (Layer-2 AOT) Chunkwise Gated DeltaProduct & O(1) Decode.

Implements chunkwise Gated DeltaProduct forward, exact reverse-mode analytic backward (with
``recompute_fwd=True/False``), and fused in-register O(1) single-token recurrent decode via Unified
CuTe DSL (Layer-2 AOT) with ``0 B`` local-memory stack spills, ``sleek_ptx.fence_lint`` and
``pdl_lint`` compliance across ``sm_120a``, ``sm_100f``, ``sm_100a``, and ``sm_103f``, 100% 0-bit
determinism (zero floating-point atomics), hardware PDL, GQA head broadcast (``H_v % H_k == 0``),
unclamped Householder ``beta`` (``[0, 2]``), full ``doc_id`` isolation, and zero-allocation
``CUDAGraph`` capture.
"""
from __future__ import annotations

import math
import sys
import threading
from typing import Any

from .. import _capture, _native
from .._aot import resolve_stream_handle
from .._errors import CaptureError
from ..ptx import (
    alloc_like,
    dtype_name,
    resolve_target,
    supports_pdl,
)
from ._fwd import (
    _FP32_OR_BF16,
    _IO_DTYPES,
    _MAX_SEQ_LEN,
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _is_exact_same_buffer,
    _pick_stream_ref,
    _ranges_overlap,
    _record_foreign_stream,
    _require_int_dim,
    _resolve_consistent_stream,
    _validate_chunk_size,
    _validate_f32_or_bf16,
    _validate_grid_x,
    _validate_io_dtype,
)
from ._gdn import _make_allocator
from ._gdn_cute_common import (
    _VALID_GDP_DK as _VALID_GDP_DK,
    _VALID_GDP_DV as _VALID_GDP_DV,
    _VALID_GDP_NH as _VALID_GDP_NH,
    _VALID_GDP_STEP_DK as _VALID_GDP_STEP_DK,
    _VALID_GDP_STEP_DV as _VALID_GDP_STEP_DV,
    _check_ptr_align,
    _get_bwd_dg_dbeta_launcher,
    _get_bwd_dk_launcher,
    _get_bwd_dm_da_launcher,
    _get_bwd_dq_launcher,
    _get_bwd_du_intra_launcher,
    _get_bwd_reduce_gqa_launcher,
    _get_bwd_state_rec_launcher,
    _get_chunk_a_launcher,
    _get_chunk_cumsum_launcher,
    _get_chunk_out_launcher,
    _get_chunk_tx_launcher,
    _get_delta_step_launcher,
    _get_gdp_gates_launcher,
    _get_pack_vkq_launcher,
    _get_state_rec_launcher,
    _get_tri_inv_launcher,
    _ptr,
    _select_state_rec_bv_tile,
    _validate_gdp_dk,
    _validate_gdp_dv,
    _validate_gdp_nh_val,
    _validate_gdp_step_dk,
    _validate_gdp_step_dv,
    _validate_state_rec_bv_tile,
    _validate_step_state_dtype,
)
from ._gdp_ref import (
    _resolve_gdp_scale_f64,
    gated_deltaproduct_bwd_reference_f64,
    gated_deltaproduct_reference_f64,
    gated_deltaproduct_step_reference_f64,
)

__all__ = [
    "GDPBwdWorkspace",
    "GDPWorkspace",
    "gated_deltaproduct_bwd_reference_f64",
    "gated_deltaproduct_chunk_scan",
    "gated_deltaproduct_chunk_scan_bwd",
    "gated_deltaproduct_reference_f64",
    "gated_deltaproduct_step",
    "gated_deltaproduct_step_fused",
    "gated_deltaproduct_step_gated_norm",
    "gated_deltaproduct_step_reference_f64",
    "gdp_gates",
    "pack_vkq",
]


_CACHED_SM_COUNT_LOCK = threading.Lock()
_CACHED_SM_COUNT: dict[int, int] = {}


def _max_gated_norm_gqa(eff_stream: Any = None, *, dev_idx: int = 0) -> int:
    """Return a safe co-residency upper bound on ``gqa`` for the cross-CTA ticket barrier.

    Never probes the CUDA driver during an active ``CUDAGraph`` capture (``_capture.depth > 0``).
    Respects Green Context ``stream.sm_count`` partitions when present.
    """
    dev = int(dev_idx)
    with _CACHED_SM_COUNT_LOCK:
        sm_count = _CACHED_SM_COUNT.get(dev)
    if sm_count is None and _capture.depth == 0:
        from .. import cuda as _cuda

        try:
            if _cuda.is_available():
                sm_count = int(_cuda.get_device_properties(dev).multi_processor_count)
                if sm_count > 0:
                    with _CACHED_SM_COUNT_LOCK:
                        _CACHED_SM_COUNT[dev] = sm_count
        except Exception:
            sm_count = None
    cap = sm_count if (sm_count is not None and sm_count > 0) else 16
    gc_sms = getattr(eff_stream, "sm_count", None)
    if gc_sms is not None and int(gc_sms) > 0:
        cap = min(cap, int(gc_sms))
    return max(1, int(cap))


def _validate_gdp_dims(
    batch_size: int,
    seq_len: int,
    nheads_k: int,
    nheads_v: int,
    d_k: int,
    d_v: int,
    n_h: int,
    chunk_size: int,
    fn_name: str,
) -> tuple[int, int, int, int, int, int, int, int, int]:
    B = _require_int_dim(batch_size, "batch_size", fn_name)
    T = _require_int_dim(seq_len, "seq_len", fn_name)
    Hk = _require_int_dim(nheads_k, "nheads_k", fn_name)
    Hv = _require_int_dim(nheads_v, "nheads_v", fn_name)
    DK = _validate_gdp_dk(d_k, "d_k", fn_name)
    DV = _validate_gdp_dv(d_v, "d_v", fn_name)
    nh = _validate_gdp_nh_val(n_h, fn_name)
    C = _validate_chunk_size(chunk_size, fn_name)
    if B <= 0:
        raise ValueError(f"{fn_name}: batch_size must be >= 1, got {B}")
    if T <= 0 or T * nh > _MAX_SEQ_LEN:
        raise ValueError(f"{fn_name}: seq_len * n_h must be in [1, {_MAX_SEQ_LEN}], got {T * nh}")
    if Hk <= 0 or Hv <= 0:
        raise ValueError(f"{fn_name}: nheads_k and nheads_v must be >= 1, got H_k={Hk}, H_v={Hv}")
    if Hv % Hk != 0:
        raise ValueError(f"{fn_name}: H_v={Hv} must be divisible by H_k={Hk}")
    s_len = T * nh
    nchunks = (s_len + C - 1) // C
    _validate_grid_x(B * nchunks * Hv * max(DK // 64, max(1, DV // 64)), "chunk_grid", fn_name)
    bv_tile = _select_state_rec_bv_tile(B, Hv, DV)
    _validate_grid_x(B * Hv * (DV // bv_tile), "state_grid", fn_name)
    return B, T, Hk, Hv, DK, DV, nh, C, nchunks


def _resolve_gdp_scale_f32(scale: float | None, d_k: int, fn_name: str) -> float:
    s = _resolve_gdp_scale_f64(scale, d_k, fn_name)
    if not math.isfinite(float(s)):
        raise ValueError(f"{fn_name}: scale must be finite, got {scale!r}")
    return float(s)


def _resolve_nh_arg(n_h: int | None, inferred: int, fn_name: str) -> int:
    if n_h is None:
        return _validate_gdp_nh_val(inferred, fn_name)
    nh = _validate_gdp_nh_val(n_h, fn_name)
    if nh != int(inferred):
        raise ValueError(f"{fn_name}: n_h={nh} does not match tensor n_h dimension {inferred}")
    return nh


# ---------------------------------------------------------------------------
# 1. Pre-allocated CUDAGraph-Safe GDPWorkspace & GDPBwdWorkspace
# ---------------------------------------------------------------------------


class GDPWorkspace:
    """Pre-allocated 6-buffer workspace for 0-alloc ``gated_deltaproduct_chunk_scan`` and backward.

    Chunk count is ``nchunks = (seq_len * n_h + chunk_size - 1) // chunk_size``.
    Buffers:
      - ``g_cumsum``: ``float32[B, nchunks, H_v, C]``
      - ``beta_eff``: ``float32[B, nchunks, H_v, C]``
      - ``t_mat``:    ``float32[B, nchunks, H_v, C, C]``
      - ``w_mat``:    ``io_dtype[B, nchunks, H_v, C, d_k]``
      - ``u_corr``:   ``io_dtype[B, nchunks, H_v, C, d_v]``
      - ``h_states``: ``float32[B, nchunks, H_v, d_k, d_v]``
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads_v: int,
        d_k: int,
        d_v: int,
        n_h: int = 3,
        chunk_size: int = 64,
        io_dtype: str = "bfloat16",
        g_cumsum: Any,
        beta_eff: Any,
        t_mat: Any,
        w_mat: Any,
        u_corr: Any,
        h_states: Any,
    ) -> None:
        fn = "GDPWorkspace"
        B, T, _, Hv, DK, DV, nh, C, nc = _validate_gdp_dims(
            batch_size, seq_len, nheads_v, nheads_v, d_k, d_v, n_h, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        self.batch_size = B
        self.seq_len = T
        self.nheads_v = Hv
        self.d_k = DK
        self.d_v = DV
        self.n_h = nh
        self.chunk_size = C
        self.nchunks = nc
        self.io_dtype = io_norm
        self.g_cumsum = g_cumsum
        self.beta_eff = beta_eff
        self.t_mat = t_mat
        self.w_mat = w_mat
        self.u_corr = u_corr
        self.h_states = h_states
        self.validate(B, T, Hv, DK, DV, nh, C, io_dtype=io_norm)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        nheads_v: int,
        d_k: int,
        d_v: int,
        *,
        n_h: int = 3,
        chunk_size: int = 64,
        io_dtype: str = "bfloat16",
        ref: Any = None,
    ) -> "GDPWorkspace":
        fn = "GDPWorkspace.allocate"
        if _capture.depth:
            raise CaptureError(
                f"{fn}: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate GDPWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, _, Hv, DK, DV, nh, C, nc = _validate_gdp_dims(
            batch_size, seq_len, nheads_v, nheads_v, d_k, d_v, n_h, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        _alloc = _make_allocator(ref, fn)
        return cls(
            batch_size=B,
            seq_len=T,
            nheads_v=Hv,
            d_k=DK,
            d_v=DV,
            n_h=nh,
            chunk_size=C,
            io_dtype=io_norm,
            g_cumsum=_alloc((B, nc, Hv, C), "float32"),
            beta_eff=_alloc((B, nc, Hv, C), "float32"),
            t_mat=_alloc((B, nc, Hv, C, C), "float32"),
            w_mat=_alloc((B, nc, Hv, C, DK), io_norm),
            u_corr=_alloc((B, nc, Hv, C, DV), io_norm),
            h_states=_alloc((B, nc, Hv, DK, DV), "float32"),
        )

    def _named_buffers(self) -> list[tuple[str, Any]]:
        return [
            ("workspace.g_cumsum", self.g_cumsum),
            ("workspace.beta_eff", self.beta_eff),
            ("workspace.t_mat", self.t_mat),
            ("workspace.w_mat", self.w_mat),
            ("workspace.u_corr", self.u_corr),
            ("workspace.h_states", self.h_states),
        ]

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        nheads_v: int,
        d_k: int,
        d_v: int,
        n_h: int,
        chunk_size: int,
        *,
        io_dtype: str,
    ) -> None:
        fn = "GDPWorkspace.validate"
        B, T, _, Hv, DK, DV, nh, C, nc = _validate_gdp_dims(
            batch_size, seq_len, nheads_v, nheads_v, d_k, d_v, n_h, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        specs = (
            ("g_cumsum", self.g_cumsum, (B, nc, Hv, C), ("float32",), 4),
            ("beta_eff", self.beta_eff, (B, nc, Hv, C), ("float32",), 4),
            ("t_mat", self.t_mat, (B, nc, Hv, C, C), ("float32",), 16),
            ("w_mat", self.w_mat, (B, nc, Hv, C, DK), (io_norm,), 16),
            ("u_corr", self.u_corr, (B, nc, Hv, C, DV), (io_norm,), 16),
            ("h_states", self.h_states, (B, nc, Hv, DK, DV), ("float32",), 8),
        )
        checked: list[tuple[str, Any]] = []
        for nm, buf, shape, dts, align in specs:
            _check_cuda_tensor(f"workspace.{nm}", buf, dts, fn)
            _check_writable(f"workspace.{nm}", buf, fn)
            if tuple(int(v) for v in buf.shape) != shape:
                raise ValueError(
                    f"{fn}: workspace.{nm} shape {tuple(buf.shape)} != expected {shape}"
                )
            _check_ptr_align(f"workspace.{nm}", buf, align, fn)
            checked.append((f"workspace.{nm}", buf))
        dev_idx = _check_same_cuda_device(checked, fn)
        _check_primary_cuda_device(dev_idx, fn)
        for i in range(len(checked)):
            n1, b1 = checked[i]
            for j in range(i + 1, len(checked)):
                n2, b2 = checked[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(f"{fn}: {n1} and {n2} must not alias or overlap in memory")

    def slice_for(self, batch_size: int, seq_len: int) -> "GDPWorkspace":
        """Return a zero-copy ``GDPWorkspace`` view for ``(batch_size, seq_len)`` (0 allocs, ``CUDAGraph``-safe).

        Requires ``batch_size * nchunks_need <= self.batch_size * self.nchunks`` with the same
        ``(nheads_v, d_k, d_v, n_h, chunk_size, io_dtype)``. Works identically on contiguous
        ``sleek.Tensor`` and ``torch.Tensor`` buffers.
        """
        fn = "GDPWorkspace.slice_for"
        B, T, _, Hv, DK, DV, nh, C, nc = _validate_gdp_dims(
            batch_size,
            seq_len,
            self.nheads_v,
            self.nheads_v,
            self.d_k,
            self.d_v,
            self.n_h,
            self.chunk_size,
            fn,
        )
        cap_chunks = self.batch_size * self.nchunks
        need_chunks = B * nc
        if need_chunks > cap_chunks:
            raise ValueError(
                f"{fn}: requested batch_size * nchunks = {B} * {nc} = {need_chunks} "
                f"exceeds workspace capacity {self.batch_size} * {self.nchunks} = {cap_chunks} "
                f"(B_cap={self.batch_size}, T_cap={self.seq_len}, n_h={nh}, C={C})"
            )

        def _slice_buf(name: str, buf: Any, tail: tuple[int, ...]) -> Any:
            if hasattr(buf, "is_contiguous") and not buf.is_contiguous():
                raise ValueError(f"{fn}: workspace.{name} must be contiguous for zero-copy slicing")
            need = need_chunks
            for d in tail:
                need *= d
            sliced = buf.reshape(-1)[:need].reshape(B, nc, *tail)
            if need > 0 and int(sliced.data_ptr()) != int(buf.data_ptr()):
                raise RuntimeError(
                    f"{fn}: workspace.{name} slice_for failed zero-copy invariant "
                    f"(sliced ptr {int(sliced.data_ptr()):#x} != base ptr {int(buf.data_ptr()):#x})"
                )
            return sliced

        return type(self)(
            batch_size=B,
            seq_len=T,
            nheads_v=Hv,
            d_k=DK,
            d_v=DV,
            n_h=nh,
            chunk_size=C,
            io_dtype=self.io_dtype,
            g_cumsum=_slice_buf("g_cumsum", self.g_cumsum, (Hv, C)),
            beta_eff=_slice_buf("beta_eff", self.beta_eff, (Hv, C)),
            t_mat=_slice_buf("t_mat", self.t_mat, (Hv, C, C)),
            w_mat=_slice_buf("w_mat", self.w_mat, (Hv, C, DK)),
            u_corr=_slice_buf("u_corr", self.u_corr, (Hv, C, DV)),
            h_states=_slice_buf("h_states", self.h_states, (Hv, DK, DV)),
        )

    @property
    def nbytes(self) -> int:
        return sum(int(b.numel()) * int(b.element_size()) for _, b in self._named_buffers())

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"GDPWorkspace(B={self.batch_size}, T={self.seq_len}, H_v={self.nheads_v}, "
            f"d_k={self.d_k}, d_v={self.d_v}, n_h={self.n_h}, C={self.chunk_size}, "
            f"io_dtype={self.io_dtype}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


class GDPBwdWorkspace:
    """Pre-allocated intermediate & gradient workspace for 0-alloc ``gated_deltaproduct_chunk_scan_bwd``."""

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads_k: int,
        nheads_v: int,
        d_k: int,
        d_v: int,
        n_h: int = 3,
        chunk_size: int = 64,
        io_dtype: str = "bfloat16",
        g_dtype: str = "float32",
        beta_dtype: str | None = None,
        dh_states: Any,
        du_corr: Any,
        r_bar: Any,
        dm_mat: Any,
        sa_mat: Any,
        dg_carry_part: Any,
        dg_q_part: Any,
        dbeta_u_part: Any,
        dbeta_k_part: Any,
        dg_kstate_part: Any,
        dg_kneg_part: Any,
        dq: Any,
        dk: Any,
        dv: Any,
        dg: Any,
        dbeta: Any,
        dq_hv: Any = None,
        dk_hv: Any = None,
        dinitial_state: Any = None,
    ) -> None:
        fn = "GDPBwdWorkspace"
        B, T, Hk, Hv, DK, DV, nh, C, nc = _validate_gdp_dims(
            batch_size, seq_len, nheads_k, nheads_v, d_k, d_v, n_h, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
        b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
        self.batch_size = B
        self.seq_len = T
        self.nheads_k = Hk
        self.nheads_v = Hv
        self.d_k = DK
        self.d_v = DV
        self.n_h = nh
        self.chunk_size = C
        self.nchunks = nc
        self.io_dtype = io_norm
        self.g_dtype = g_norm
        self.beta_dtype = b_norm
        self.dh_states = dh_states
        self.du_corr = du_corr
        self.r_bar = r_bar
        self.dm_mat = dm_mat
        self.sa_mat = sa_mat
        self.dg_carry_part = dg_carry_part
        self.dg_q_part = dg_q_part
        self.dbeta_u_part = dbeta_u_part
        self.dbeta_k_part = dbeta_k_part
        self.dg_kstate_part = dg_kstate_part
        self.dg_kneg_part = dg_kneg_part
        self.dq_hv = dq_hv
        self.dk_hv = dk_hv
        self.dq = dq
        self.dk = dk
        self.dv = dv
        self.dg = dg
        self.dbeta = dbeta
        self.dinitial_state = dinitial_state
        self.validate(
            B,
            T,
            Hk,
            Hv,
            DK,
            DV,
            nh,
            C,
            io_dtype=io_norm,
            g_dtype=g_norm,
            beta_dtype=b_norm,
            has_initial_state=(dinitial_state is not None),
        )

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        nheads_k: int,
        nheads_v: int,
        d_k: int,
        d_v: int,
        *,
        n_h: int = 3,
        chunk_size: int = 64,
        io_dtype: str = "bfloat16",
        g_dtype: str = "float32",
        beta_dtype: str | None = None,
        has_initial_state: bool = False,
        ref: Any = None,
    ) -> "GDPBwdWorkspace":
        fn = "GDPBwdWorkspace.allocate"
        if _capture.depth:
            raise CaptureError(
                f"{fn}: cannot allocate backward workspace buffers during CUDA Graph capture; "
                "pre-allocate GDPBwdWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, Hk, Hv, DK, DV, nh, C, nc = _validate_gdp_dims(
            batch_size, seq_len, nheads_k, nheads_v, d_k, d_v, n_h, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
        b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
        _alloc = _make_allocator(ref, fn)
        k_tiles = DK // 64
        v_tiles = max(1, DV // 64)
        sv_tiles = DV // 32
        need_gqa = Hv > Hk
        return cls(
            batch_size=B,
            seq_len=T,
            nheads_k=Hk,
            nheads_v=Hv,
            d_k=DK,
            d_v=DV,
            n_h=nh,
            chunk_size=C,
            io_dtype=io_norm,
            g_dtype=g_norm,
            beta_dtype=b_norm,
            dh_states=_alloc((B, nc, Hv, DK, DV), "float32"),
            du_corr=_alloc((B, nc, Hv, C, DV), io_norm),
            r_bar=_alloc((B, nc, Hv, C, DV), io_norm),
            dm_mat=_alloc((B, nc, Hv, C, C), "float32"),
            sa_mat=_alloc((B, nc, Hv, C, C), "float32"),
            dg_carry_part=_alloc((B, nc, Hv, sv_tiles), "float32"),
            dg_q_part=_alloc((B, nc, Hv, k_tiles, C), "float32"),
            dbeta_u_part=_alloc((B, nc, Hv, v_tiles, C), "float32"),
            dbeta_k_part=_alloc((B, nc, Hv, k_tiles, C), "float32"),
            dg_kstate_part=_alloc((B, nc, Hv, k_tiles, C), "float32"),
            dg_kneg_part=_alloc((B, nc, Hv, k_tiles, C), "float32"),
            dq_hv=_alloc((B, T, Hv, DK), io_norm) if need_gqa else None,
            dk_hv=_alloc((B, T, nh, Hv, DK), io_norm) if need_gqa else None,
            dq=_alloc((B, T, Hk, DK), io_norm),
            dk=_alloc((B, T, nh, Hk, DK), io_norm),
            dv=_alloc((B, T, nh, Hv, DV), io_norm),
            dg=_alloc((B, T, Hv), g_norm),
            dbeta=_alloc((B, T, nh, Hv), b_norm),
            dinitial_state=_alloc((B, Hv, DK, DV), "float32") if has_initial_state else None,
        )

    def _named_buffers(self) -> list[tuple[str, Any]]:
        fields = (
            ("dh_states", self.dh_states),
            ("du_corr", self.du_corr),
            ("r_bar", self.r_bar),
            ("dm_mat", self.dm_mat),
            ("sa_mat", self.sa_mat),
            ("dg_carry_part", self.dg_carry_part),
            ("dg_q_part", self.dg_q_part),
            ("dbeta_u_part", self.dbeta_u_part),
            ("dbeta_k_part", self.dbeta_k_part),
            ("dg_kstate_part", self.dg_kstate_part),
            ("dg_kneg_part", self.dg_kneg_part),
            ("dq_hv", self.dq_hv),
            ("dk_hv", self.dk_hv),
            ("dq", self.dq),
            ("dk", self.dk),
            ("dv", self.dv),
            ("dg", self.dg),
            ("dbeta", self.dbeta),
            ("dinitial_state", self.dinitial_state),
        )
        return [(f"bwd_workspace.{nm}", b) for nm, b in fields if b is not None]

    def _active_written_buffers(self, *, has_initial_state: bool) -> list[tuple[str, Any]]:
        bufs = [(nm, b) for nm, b in self._named_buffers() if nm != "bwd_workspace.dinitial_state"]
        if has_initial_state and self.dinitial_state is not None:
            bufs.append(("bwd_workspace.dinitial_state", self.dinitial_state))
        return bufs

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        nheads_k: int,
        nheads_v: int,
        d_k: int,
        d_v: int,
        n_h: int,
        chunk_size: int,
        *,
        io_dtype: str,
        g_dtype: str | None = None,
        beta_dtype: str | None = None,
        has_initial_state: bool = False,
    ) -> None:
        fn = "GDPBwdWorkspace.validate"
        B, T, Hk, Hv, DK, DV, nh, C, nc = _validate_gdp_dims(
            batch_size, seq_len, nheads_k, nheads_v, d_k, d_v, n_h, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        want_g_dts = (
            (_validate_f32_or_bf16(g_dtype, "g_dtype", fn),) if g_dtype is not None else _FP32_OR_BF16
        )
        want_b_dts = (
            (_validate_f32_or_bf16(beta_dtype, "beta_dtype", fn),)
            if beta_dtype is not None
            else _FP32_OR_BF16
        )
        k_tiles = DK // 64
        v_tiles = max(1, DV // 64)
        sv_tiles = DV // 32

        specs: list[tuple[str, Any, tuple[int, ...], tuple[str, ...], int]] = [
            ("dh_states", self.dh_states, (B, nc, Hv, DK, DV), ("float32",), 8),
            ("du_corr", self.du_corr, (B, nc, Hv, C, DV), (io_norm,), 16),
            ("r_bar", self.r_bar, (B, nc, Hv, C, DV), (io_norm,), 16),
            ("dm_mat", self.dm_mat, (B, nc, Hv, C, C), ("float32",), 8),
            ("sa_mat", self.sa_mat, (B, nc, Hv, C, C), ("float32",), 8),
            ("dg_carry_part", self.dg_carry_part, (B, nc, Hv, sv_tiles), ("float32",), 4),
            ("dg_q_part", self.dg_q_part, (B, nc, Hv, k_tiles, C), ("float32",), 4),
            ("dbeta_u_part", self.dbeta_u_part, (B, nc, Hv, v_tiles, C), ("float32",), 4),
            ("dbeta_k_part", self.dbeta_k_part, (B, nc, Hv, k_tiles, C), ("float32",), 4),
            ("dg_kstate_part", self.dg_kstate_part, (B, nc, Hv, k_tiles, C), ("float32",), 4),
            ("dg_kneg_part", self.dg_kneg_part, (B, nc, Hv, k_tiles, C), ("float32",), 4),
            ("dq", self.dq, (B, T, Hk, DK), (io_norm,), 4),
            ("dk", self.dk, (B, T, nh, Hk, DK), (io_norm,), 4),
            ("dv", self.dv, (B, T, nh, Hv, DV), (io_norm,), 4),
            ("dg", self.dg, (B, T, Hv), want_g_dts, 2),
            ("dbeta", self.dbeta, (B, T, nh, Hv), want_b_dts, 2),
        ]
        if Hv > Hk:
            if self.dq_hv is None or self.dk_hv is None:
                raise ValueError(
                    f"{fn}: bwd_workspace.dq_hv and dk_hv are required when H_v ({Hv}) > H_k ({Hk})"
                )
            specs.append(("dq_hv", self.dq_hv, (B, T, Hv, DK), (io_norm,), 4))
            specs.append(("dk_hv", self.dk_hv, (B, T, nh, Hv, DK), (io_norm,), 4))
        if has_initial_state:
            if self.dinitial_state is None:
                raise ValueError(
                    f"{fn}: bwd_workspace.dinitial_state is required when initial_state is provided"
                )
            specs.append(("dinitial_state", self.dinitial_state, (B, Hv, DK, DV), ("float32",), 8))

        checked: list[tuple[str, Any]] = []
        for nm, buf, shape, dts, align in specs:
            got_dt = _check_cuda_tensor(f"bwd_workspace.{nm}", buf, dts, fn)
            _check_writable(f"bwd_workspace.{nm}", buf, fn)
            if tuple(int(v) for v in buf.shape) != shape:
                raise ValueError(
                    f"{fn}: bwd_workspace.{nm} shape {tuple(buf.shape)} != expected {shape}"
                )
            req_align = max(align, 4) if got_dt == "float32" else align
            _check_ptr_align(f"bwd_workspace.{nm}", buf, req_align, fn)
            checked.append((f"bwd_workspace.{nm}", buf))
        dev_idx = _check_same_cuda_device(checked, fn)
        _check_primary_cuda_device(dev_idx, fn)
        for i in range(len(checked)):
            n1, b1 = checked[i]
            for j in range(i + 1, len(checked)):
                n2, b2 = checked[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(f"{fn}: {n1} and {n2} must not alias or overlap in memory")

    @property
    def nbytes(self) -> int:
        return sum(int(b.numel()) * int(b.element_size()) for _, b in self._named_buffers())

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"GDPBwdWorkspace(B={self.batch_size}, T={self.seq_len}, H_k={self.nheads_k}, "
            f"H_v={self.nheads_v}, d_k={self.d_k}, d_v={self.d_v}, n_h={self.n_h}, "
            f"C={self.chunk_size}, io_dtype={self.io_dtype}, g_dtype={self.g_dtype}, "
            f"beta_dtype={self.beta_dtype}, vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 3. Shared Forward Intermediates Launcher (Stages 1..5)
# ---------------------------------------------------------------------------


def _record_foreign_buffers(bufs: Any, foreign_ext: Any) -> None:
    if foreign_ext is None:
        return
    seen: set[int] = set()
    for buf in bufs:
        if buf is None:
            continue
        bid = id(buf)
        if bid not in seen:
            seen.add(bid)
            _record_foreign_stream(buf, foreign_ext)


def _validate_doc_id_chunk_aligned(
    doc_id: Any, B: int, T: int, nh: int, C: int, eff_stream: Any, fn_name: str
) -> None:
    """Validate chunk-aligned packed multi-doc invariant on host outside CUDA Graph capture.

    Only invoked when callers opt in via ``validate_doc_alignment=True``. Skips silently
    during Sleek or PyTorch stream capture. Every contiguous non-negative document run must
    start at ``(t_start * nh) % C == 0``, no chunk ``[c*C, (c+1)*C)`` may contain two distinct
    non-negative ``doc_id``s, and no ``doc_id`` may appear in multiple non-contiguous runs
    (including across batch rows).
    """
    if _capture.depth:
        return
    _torch = sys.modules.get("torch")
    if _torch is not None:
        _tc = getattr(_torch, "cuda", None)
        _is_init = getattr(_tc, "is_initialized", None)
        _is_avail = getattr(_tc, "is_available", None)
        _is_cap = getattr(_tc, "is_current_stream_capturing", None)
        if (
            (not callable(_is_init) or _is_init())
            and (not callable(_is_avail) or _is_avail())
            and callable(_is_cap)
            and _is_cap()
        ):
            return
    if hasattr(doc_id, "detach") and hasattr(doc_id, "cpu"):
        if eff_stream is not None and callable(getattr(eff_stream, "synchronize", None)):
            eff_stream.synchronize()
        arr = doc_id.detach().cpu().numpy()
    elif hasattr(doc_id, "cpu"):
        if eff_stream is not None and callable(getattr(eff_stream, "synchronize", None)):
            eff_stream.synchronize()
        arr = doc_id.cpu().numpy()
    else:
        return

    import numpy as np

    doc_arr = np.asarray(arr, dtype=np.int64)
    if doc_arr.shape != (B, T):
        raise ValueError(f"{fn_name}: doc_id shape {doc_arr.shape} != expected {(B, T)}")
    s_len = T * nh
    nchunks = (s_len + C - 1) // C

    # 1. At most one distinct non-negative doc_id per chunk (handles nh not dividing C).
    hi_inf = np.iinfo(np.int64).max
    c_min = np.full((B, nchunks), hi_inf, dtype=np.int64)
    c_max = np.full((B, nchunks), -1, dtype=np.int64)
    t_idx = np.arange(T, dtype=np.int64)
    c_lo = (t_idx * nh) // C
    c_hi = (t_idx * nh + nh - 1) // C
    b_nn, t_nn = np.nonzero(doc_arr >= 0)
    if b_nn.size > 0:
        d_nn = doc_arr[b_nn, t_nn]
        np.minimum.at(c_min, (b_nn, c_lo[t_nn]), d_nn)
        np.maximum.at(c_max, (b_nn, c_lo[t_nn]), d_nn)
        strad = c_hi[t_nn] != c_lo[t_nn]
        if np.any(strad):
            bs, ts, ds = b_nn[strad], t_nn[strad], d_nn[strad]
            np.minimum.at(c_min, (bs, c_hi[ts]), ds)
            np.maximum.at(c_max, (bs, c_hi[ts]), ds)
    bad_bc = np.nonzero((c_max >= 0) & (c_min != c_max))
    if bad_bc[0].size > 0:
        b0, c0 = int(bad_bc[0][0]), int(bad_bc[1][0])
        raise ValueError(
            f"{fn_name}: doc_state=True forbids multiple distinct non-negative doc_ids "
            f"in one chunk, got batch {b0}, chunk {c0}, docs {int(c_min[b0, c0])} and {int(c_max[b0, c0])}"
        )

    # 2. Every contiguous non-negative doc run starts at (t_start * nh) % C == 0.
    prev = np.full((B, T), -2, dtype=np.int64)
    if T > 1:
        prev[:, 1:] = doc_arr[:, :-1]
    is_start = (doc_arr >= 0) & (doc_arr != prev)
    b_st, t_st = np.nonzero(is_start)
    if b_st.size > 0:
        bad_st = np.nonzero(((t_st * nh) % C) != 0)[0]
        if bad_st.size > 0:
            i0 = int(bad_st[0])
            b0, t0 = int(b_st[i0]), int(t_st[i0])
            d0 = int(doc_arr[b0, t0])
            raise ValueError(
                f"{fn_name}: doc_state=True requires chunk-aligned document starts "
                f"((t_start * n_h) % C == 0), got batch {b0}, doc {d0}, t_start={t0}, "
                f"n_h={nh}, C={C}"
            )
        # 3. No duplicate non-contiguous runs of the same doc_id (incl. across B > 1).
        run_docs = doc_arr[b_st, t_st]
        uniq_docs, uniq_counts = np.unique(run_docs, return_counts=True)
        dup_idx = np.nonzero(uniq_counts > 1)[0]
        if dup_idx.size > 0:
            dup_doc = int(uniq_docs[int(dup_idx[0])])
            raise ValueError(
                f"{fn_name}: doc_state=True forbids duplicate non-contiguous runs of doc_id {dup_doc}"
            )


def _resolve_gdp_fwd_intermediates_launchers(
    eff_target: str,
    C: int,
    DK: int,
    DV: int,
    nh: int,
    io_dt: str,
    g_dt: str,
    b_dt: str,
    has_doc: bool,
    use_pdl: bool,
    bv_tile: int = 32,
    *,
    has_slot_ids: bool = False,
    doc_state: bool = False,
    keep_start_gate: bool = False,
    state_dtype: str = "float32",
) -> tuple[Any, Any, Any, Any, Any, Any]:
    return (
        _get_chunk_cumsum_launcher(
            eff_target,
            C,
            nh,
            g_dt,
            b_dt,
            has_doc,
            False,
            use_pdl,
            keep_start_gate=keep_start_gate,
        ),
        _get_chunk_a_launcher(eff_target, C, DK, nh, io_dt, has_doc, False, use_pdl),
        _get_tri_inv_launcher(eff_target, C, use_pdl),
        _get_chunk_tx_launcher(eff_target, C, DK, "w", nh, io_dt, has_doc, False, use_pdl),
        _get_chunk_tx_launcher(eff_target, C, DV, "u", nh, io_dt, has_doc, False, use_pdl),
        _get_state_rec_launcher(
            eff_target,
            C,
            DK,
            DV,
            nh,
            io_dt,
            has_doc,
            False,
            use_pdl,
            bv_tile=bv_tile,
            has_slot_ids=has_slot_ids,
            doc_state=doc_state,
            state_dtype=state_dtype,
        ),
    )


def _launch_gdp_fwd_intermediates(
    *,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    final_state: Any,
    doc_id: Any,
    workspace: GDPWorkspace,
    B: int,
    T: int,
    Hk: int,
    Hv: int,
    DK: int,
    DV: int,
    nh: int,
    C: int,
    nchunks: int,
    io_dt: str,
    g_dt: str,
    b_dt: str,
    eff_target: str,
    stream_h: int,
    use_pdl: bool,
    bv_tile: int | None = None,
    has_slot_ids: bool = False,
    doc_state: bool = False,
    keep_start_gate: bool = False,
    state_dtype: str = "float32",
    state_slot_ids: Any = None,
    num_docs: int = 0,
    num_slots: int = 0,
    launchers: tuple[Any, Any, Any, Any, Any, Any] | None = None,
) -> None:
    has_doc = doc_id is not None
    eff_bv = (
        _select_state_rec_bv_tile(B, Hv, DV)
        if bv_tile is None
        else _validate_state_rec_bv_tile(bv_tile, "_launch_gdp_fwd_intermediates")
    )
    if launchers is None:
        launchers = _resolve_gdp_fwd_intermediates_launchers(
            eff_target,
            C,
            DK,
            DV,
            nh,
            io_dt,
            g_dt,
            b_dt,
            has_doc,
            use_pdl,
            bv_tile=eff_bv,
            has_slot_ids=has_slot_ids,
            doc_state=doc_state,
            keep_start_gate=keep_start_gate,
            state_dtype=state_dtype,
        )
    l_cumsum, l_chunk_a, l_tri_inv, l_tx_w, l_tx_u, l_state_rec = launchers
    doc_p = _ptr(doc_id)
    bch = B * nchunks * Hv
    gqa = Hv // Hk
    v_tiles = max(1, DV // 64)
    k_p = _ptr(k)
    v_p = _ptr(v)
    g_p = _ptr(g)
    b_p = _ptr(beta)
    gcs_p = _ptr(workspace.g_cumsum)
    beff_p = _ptr(workspace.beta_eff)
    tmat_p = _ptr(workspace.t_mat)
    wmat_p = _ptr(workspace.w_mat)
    uc_p = _ptr(workspace.u_corr)
    hst_p = _ptr(workspace.h_states)

    # Stage 1: segment-local g_cumsum + masked beta_eff
    l_cumsum.launch(
        stream_h,
        g_p,
        b_p,
        gcs_p,
        beff_p,
        doc_p,
        T,
        Hv,
        nchunks,
        bch,
        keep_tensors=(g, beta, workspace.g_cumsum, workspace.beta_eff, doc_id),
    )

    # Stage 2: strictly lower-triangular A -> workspace.t_mat
    l_chunk_a.launch(
        stream_h,
        k_p,
        gcs_p,
        beff_p,
        tmat_p,
        doc_p,
        T,
        Hk,
        Hv,
        gqa,
        nchunks,
        bch,
        keep_tensors=(k, workspace.g_cumsum, workspace.beta_eff, workspace.t_mat, doc_id),
    )

    # Stage 3: FP32 T = (I + A)^-1 in-place in workspace.t_mat
    l_tri_inv.launch(
        stream_h,
        tmat_p,
        bch,
        keep_tensors=(workspace.t_mat,),
    )

    # Stage 4a: W = T @ (m_0 * beta * exp(G) * K)
    l_tx_w.launch(
        stream_h,
        tmat_p,
        k_p,
        beff_p,
        gcs_p,
        wmat_p,
        0,
        0,
        0,
        doc_p,
        T,
        Hk,
        Hv,
        gqa,
        nchunks,
        bch * (DK // 64),
        keep_tensors=(workspace.t_mat, k, workspace.beta_eff, workspace.g_cumsum, workspace.w_mat, doc_id),
    )

    # Stage 4b: U = T @ (beta * V) -> workspace.u_corr
    l_tx_u.launch(
        stream_h,
        tmat_p,
        v_p,
        beff_p,
        0,
        uc_p,
        0,
        0,
        0,
        doc_p,
        T,
        Hk,
        Hv,
        gqa,
        nchunks,
        bch * v_tiles,
        keep_tensors=(workspace.t_mat, v, workspace.beta_eff, workspace.u_corr, doc_id),
    )

    # Stage 5: BV=16/32 FP32 register-resident state recurrence
    rec_args: tuple[Any, ...] = (
        k_p,
        gcs_p,
        wmat_p,
        uc_p,
        hst_p,
        _ptr(initial_state),
        _ptr(final_state),
        doc_p,
        T,
        Hk,
        Hv,
        gqa,
        nchunks,
        B * Hv * (DV // eff_bv),
    )
    rec_keep: tuple[Any, ...] = (
        k,
        workspace.g_cumsum,
        workspace.w_mat,
        workspace.u_corr,
        workspace.h_states,
        initial_state,
        final_state,
        doc_id,
    )
    if has_slot_ids or doc_state:
        rec_args = (*rec_args, _ptr(state_slot_ids), int(num_docs), int(num_slots))
        rec_keep = (*rec_keep, state_slot_ids)
    l_state_rec.launch(stream_h, *rec_args, keep_tensors=rec_keep)


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Points (Forward, Backward, O(1) Decode)
# ---------------------------------------------------------------------------


def gated_deltaproduct_chunk_scan(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    n_h: int = 3,
    initial_state: Any = None,
    doc_id: Any = None,
    state_slot_ids: Any = None,
    doc_state: bool = False,
    validate_doc_alignment: bool = False,
    keep_start_gate: bool = False,
    state_dtype: str = "float32",
    chunk_size: int = 64,
    scale: float | None = None,
    return_final_state: bool = False,
    save_intermediates: bool = False,
    workspace: GDPWorkspace | None = None,
    out: Any = None,
    final_state: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Run Blackwell Layer-2 CuTe-AOT chunkwise Gated DeltaProduct forward scan.

    Arguments:
      - ``q``: ``[B, T, H_k, d_k]`` (``bfloat16`` or ``float16``), ``d_k in {64, 128}``.
      - ``k``: ``[B, T, n_h, H_k, d_k]`` matching ``q.dtype``, ``n_h in {1, 2, 3, 4}``.
      - ``v``: ``[B, T, n_h, H_v, d_v]`` matching ``q.dtype``, ``H_v % H_k == 0``, ``d_v in {32, 64, 128}``.
      - ``g``: ``[B, T, H_v]`` (``float32``, ``bfloat16``, or ``float16``) log-decay gates.
      - ``beta``: ``[B, T, n_h, H_v]`` (``float32``, ``bfloat16``, or ``float16``) unclamped Householder rates.
      - ``initial_state``: optional ``[B|num_slots, H_v, d_k, d_v]`` entering state (``state_dtype``).
      - ``doc_id``: optional ``int32[B, T]`` document IDs (reset on change; leave state untouched & zero out on ``< 0``).
      - ``state_slot_ids``: optional contiguous ``int32[B]`` (when ``doc_state=False``) or
        ``int32[num_docs]`` (when ``doc_state=True``) mapping row/doc to pool slot in
        ``[num_slots, H_v, d_k, d_v]``. Negative/OOB slots skip state read/write. Active slot IDs
        per call must be unique.
      - ``doc_state``: if ``True``, enables chunk-aligned packed multi-doc per-doc state pool
        mode (requires ``doc_id``; caller guarantees ``(t_start * n_h) % C == 0``, at most one
        non-negative ``doc_id`` per chunk, and unique non-contiguous runs).
      - ``validate_doc_alignment``: opt-in host-side ``doc_id`` alignment/uniqueness check
        (default ``False`` so eager and captured launches incur zero D2H copies or syncs).
      - ``keep_start_gate``: opt-in flag passed to ``chunk_cumsum`` so chunk-aligned doc starts
        paired with per-doc ``initial_state`` retain ``exp(g[t_start])``.
      - ``state_dtype``: ``"float32"`` (default) or ``"bfloat16"`` for ``initial_state`` /
        ``final_state`` I/O (internal recurrence and ``h_states`` remain FP32).
      - ``chunk_size``: ``32`` or ``64`` (default ``64``).
      - ``scale``: query scale (default ``d_k ** -0.5``).
      - ``return_final_state``: if ``True`` (or ``final_state`` provided), includes ``final_state`` in return.
        Exact same-buffer ``initial_state is final_state`` is allowed for in-place pool updates
        (partial overlap is still rejected).
      - ``save_intermediates``: if ``True``, also returns the populated ``GDPWorkspace`` for ``recompute_fwd=False`` bwd.
      - ``workspace``, ``out``, ``final_state``: pre-allocated buffers for 0-alloc ``CUDAGraph`` capture.
    """
    fn = "gated_deltaproduct_chunk_scan"
    if len(q.shape) != 4:
        raise ValueError(f"{fn}: q must be 4-D [B, T, H_k, d_k], got {tuple(q.shape)}")
    B, T, Hk, DK = (int(v_) for v_ in q.shape)
    if len(k.shape) != 5:
        raise ValueError(f"{fn}: k must be 5-D [B, T, n_h, H_k, d_k], got {tuple(k.shape)}")
    nh = _resolve_nh_arg(n_h, int(k.shape[2]), fn)
    if tuple(int(v_) for v_ in k.shape) != (B, T, nh, Hk, DK):
        raise ValueError(f"{fn}: k shape {tuple(k.shape)} != expected {(B, T, nh, Hk, DK)}")
    if len(v.shape) != 5 or tuple(int(v_) for v_ in v.shape[:3]) != (B, T, nh):
        raise ValueError(f"{fn}: v must be 5-D [B, T, n_h, H_v, d_v], got {tuple(v.shape)}")
    Hv, DV = int(v.shape[3]), int(v.shape[4])
    if tuple(int(v_) for v_ in g.shape) != (B, T, Hv):
        raise ValueError(f"{fn}: g shape {tuple(g.shape)} != expected {(B, T, Hv)}")
    if tuple(int(v_) for v_ in beta.shape) != (B, T, nh, Hv):
        raise ValueError(f"{fn}: beta shape {tuple(beta.shape)} != expected {(B, T, nh, Hv)}")

    B, T, Hk, Hv, DK, DV, nh, C, nchunks = _validate_gdp_dims(
        B, T, Hk, Hv, DK, DV, nh, chunk_size, fn
    )
    s_val = _resolve_gdp_scale_f32(scale, DK, fn)
    st_dt = _validate_step_state_dtype(state_dtype, "state_dtype", fn)
    st_align = 4 if st_dt == "bfloat16" else 8
    ds_f = bool(doc_state)
    has_slots = state_slot_ids is not None
    has_doc = doc_id is not None
    if ds_f and not has_doc:
        raise ValueError(f"{fn}: doc_state=True requires doc_id")
    ksg_eff = bool(keep_start_gate) and has_doc
    use_pool = has_slots or ds_f

    io_dt = _check_cuda_tensor("q", q, _IO_DTYPES, fn)
    _check_cuda_tensor("k", k, (io_dt,), fn)
    _check_cuda_tensor("v", v, (io_dt,), fn)
    g_dt = _check_cuda_tensor("g", g, _FP32_OR_BF16, fn)
    b_dt = _check_cuda_tensor("beta", beta, _FP32_OR_BF16, fn)
    _check_ptr_align("q", q, 16, fn)
    _check_ptr_align("k", k, 16, fn)
    _check_ptr_align("v", v, 16, fn)
    _check_ptr_align("g", g, 4 if g_dt == "float32" else 2, fn)
    _check_ptr_align("beta", beta, 4 if b_dt == "float32" else 2, fn)

    read_inputs: list[tuple[str, Any]] = [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)]
    num_docs = 0
    if has_slots:
        _check_cuda_tensor("state_slot_ids", state_slot_ids, ("int32",), fn)
        _check_ptr_align("state_slot_ids", state_slot_ids, 4, fn)
        ss_shape = tuple(int(v_) for v_ in state_slot_ids.shape)
        if ds_f:
            if len(ss_shape) != 1 or ss_shape[0] <= 0 or ss_shape[0] > 0xFFFFFFFF:
                raise ValueError(
                    f"{fn}: with doc_state=True, state_slot_ids must be 1-D (num_docs,) "
                    f"with 1 <= num_docs <= 2**32-1, got {ss_shape}"
                )
            num_docs = ss_shape[0]
        elif ss_shape != (B,):
            raise ValueError(
                f"{fn}: state_slot_ids must be 1-D ({B},), got {ss_shape}"
            )
        read_inputs.append(("state_slot_ids", state_slot_ids))

    num_slots = 0
    if initial_state is not None:
        init_shape = tuple(int(v_) for v_ in initial_state.shape)
        if use_pool:
            if (
                len(init_shape) != 4
                or init_shape[1:] != (Hv, DK, DV)
                or init_shape[0] <= 0
                or init_shape[0] > 0xFFFFFFFF
            ):
                raise ValueError(
                    f"{fn}: initial_state shape {init_shape} must be (num_slots, {Hv}, {DK}, {DV}) "
                    "with 1 <= num_slots <= 2**32-1"
                )
            num_slots = init_shape[0]
        elif init_shape != (B, Hv, DK, DV):
            raise ValueError(
                f"{fn}: initial_state shape {init_shape} != expected {(B, Hv, DK, DV)}"
            )
        _check_cuda_tensor("initial_state", initial_state, (st_dt,), fn)
        _check_ptr_align("initial_state", initial_state, st_align, fn)
        read_inputs.append(("initial_state", initial_state))

    if has_doc:
        if tuple(int(v_) for v_ in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id shape {tuple(doc_id.shape)} != expected {(B, T)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        _check_ptr_align("doc_id", doc_id, 4, fn)
        read_inputs.append(("doc_id", doc_id))

    want_final = bool(return_final_state) or (final_state is not None)
    written: list[tuple[str, Any]] = []
    if out is not None:
        if tuple(int(v_) for v_ in out.shape) != (B, T, Hv, DV):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, T, Hv, DV)}")
        _check_cuda_tensor("out", out, (io_dt,), fn)
        _check_writable("out", out, fn)
        _check_ptr_align("out", out, 4, fn)
        written.append(("out", out))
    if final_state is not None:
        fin_shape = tuple(int(v_) for v_ in final_state.shape)
        if use_pool:
            if (
                len(fin_shape) != 4
                or fin_shape[1:] != (Hv, DK, DV)
                or fin_shape[0] <= 0
                or fin_shape[0] > 0xFFFFFFFF
            ):
                raise ValueError(
                    f"{fn}: final_state shape {fin_shape} must be (num_slots, {Hv}, {DK}, {DV}) "
                    "with 1 <= num_slots <= 2**32-1"
                )
            if initial_state is not None and fin_shape[0] != num_slots:
                raise ValueError(
                    f"{fn}: initial_state num_slots ({num_slots}) != final_state num_slots ({fin_shape[0]})"
                )
            num_slots = fin_shape[0]
        elif fin_shape != (B, Hv, DK, DV):
            raise ValueError(
                f"{fn}: final_state shape {fin_shape} != expected {(B, Hv, DK, DV)}"
            )
        _check_cuda_tensor("final_state", final_state, (st_dt,), fn)
        _check_writable("final_state", final_state, fn)
        _check_ptr_align("final_state", final_state, st_align, fn)
        written.append(("final_state", final_state))
    elif want_final and use_pool and initial_state is None:
        raise ValueError(
            f"{fn}: with doc_state=True or state_slot_ids, final_state must be provided when initial_state is None"
        )
    if workspace is not None:
        if not isinstance(workspace, GDPWorkspace):
            raise TypeError(f"{fn}: workspace must be a GDPWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, Hv, DK, DV, nh, C, io_dtype=io_dt)
        written.extend(workspace._named_buffers())

    dev_idx = _check_same_cuda_device([*read_inputs, *written], fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(written)):
        wn1, wb1 = written[i]
        for j in range(i + 1, len(written)):
            wn2, wb2 = written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                if wn1 == "final_state" and rn == "initial_state" and _is_exact_same_buffer(wb1, rb):
                    continue
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    stream_ref = _pick_stream_ref([*read_inputs, *written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if ds_f and validate_doc_alignment:
        _validate_doc_id_chunk_aligned(doc_id, B, T, nh, C, eff_stream, fn)

    if (out is None or (want_final and final_state is None) or workspace is None) and _capture.depth:
        raise CaptureError(
            f"{fn}: 'out', 'workspace' (and 'final_state' if requested) must be pre-allocated during CUDA Graph capture"
        )

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        auto_copy_pool = want_final and final_state is None and use_pool and initial_state is not None
        if out is None:
            out = alloc_like(stream_ref, (B, T, Hv, DV), dtype=io_dt)
        if want_final and final_state is None:
            alloc_st_shape = (num_slots, Hv, DK, DV) if use_pool else (B, Hv, DK, DV)
            final_state = alloc_like(stream_ref, alloc_st_shape, dtype=st_dt)
        if workspace is None:
            workspace = GDPWorkspace.allocate(
                B, T, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype=io_dt, ref=stream_ref
            )

        # Resolve ALL stage launchers upfront before issuing async pool copy or Stage 1 launch.
        rec_bv = _select_state_rec_bv_tile(B, Hv, DV)
        fwd_launchers = _resolve_gdp_fwd_intermediates_launchers(
            eff_target,
            C,
            DK,
            DV,
            nh,
            io_dt,
            g_dt,
            b_dt,
            has_doc,
            use_pdl,
            bv_tile=rec_bv,
            has_slot_ids=has_slots,
            doc_state=ds_f,
            keep_start_gate=ksg_eff,
            state_dtype=st_dt,
        )
        l_out = _get_chunk_out_launcher(eff_target, C, DK, DV, nh, io_dt, has_doc, False, use_pdl)

        if auto_copy_pool:
            _record_foreign_buffers((initial_state, final_state), foreign_ext)
            st_nbytes = int(initial_state.numel()) * int(initial_state.element_size())
            if st_nbytes > 0:
                _native.memcpy(
                    _ptr(final_state),
                    _ptr(initial_state),
                    st_nbytes,
                    False,
                    int(stream_h),
                )

        _launch_gdp_fwd_intermediates(
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            final_state=final_state if want_final else None,
            doc_id=doc_id,
            workspace=workspace,
            B=B,
            T=T,
            Hk=Hk,
            Hv=Hv,
            DK=DK,
            DV=DV,
            nh=nh,
            C=C,
            nchunks=nchunks,
            io_dt=io_dt,
            g_dt=g_dt,
            b_dt=b_dt,
            eff_target=eff_target,
            stream_h=stream_h,
            use_pdl=use_pdl,
            bv_tile=rec_bv,
            has_slot_ids=has_slots,
            doc_state=ds_f,
            keep_start_gate=ksg_eff,
            state_dtype=st_dt,
            state_slot_ids=state_slot_ids,
            num_docs=num_docs,
            num_slots=num_slots,
            launchers=fwd_launchers,
        )

        # Stage 6: Chunk output with on-the-fly M
        gqa = Hv // Hk
        v_tiles = max(1, DV // 64)
        l_out.launch(
            stream_h,
            _ptr(q),
            _ptr(k),
            _ptr(workspace.g_cumsum),
            _ptr(workspace.u_corr),
            _ptr(workspace.h_states),
            _ptr(out),
            _ptr(doc_id),
            s_val,
            T,
            Hk,
            Hv,
            gqa,
            nchunks,
            B * nchunks * Hv * v_tiles,
            keep_tensors=(q, k, workspace.g_cumsum, workspace.u_corr, workspace.h_states, out, doc_id),
        )

        for _, wb in workspace._named_buffers():
            _bump_version(wb)
        _bump_version(out)
        if want_final and final_state is not None:
            _bump_version(final_state)
        _record_foreign_buffers(
            (
                *(rb for _, rb in read_inputs),
                out,
                final_state if want_final else None,
                *(wb for _, wb in workspace._named_buffers()),
            ),
            foreign_ext,
        )

    if want_final and final_state is not None:
        if save_intermediates:
            return out, final_state, workspace
        return out, final_state
    if save_intermediates:
        return out, workspace
    return out


def gated_deltaproduct_chunk_scan_bwd(
    dout: Any,
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    n_h: int = 3,
    initial_state: Any = None,
    dfinal_state: Any = None,
    doc_id: Any = None,
    chunk_size: int = 64,
    scale: float | None = None,
    workspace: GDPWorkspace | None = None,
    bwd_workspace: GDPBwdWorkspace | None = None,
    recompute_fwd: bool = True,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> dict[str, Any]:
    """Run exact 0-bit deterministic Layer-2 CuTe-AOT analytic backward for ``gated_deltaproduct_chunk_scan``.

    Returns ``{"dq", "dk", "dv", "dg", "dbeta", "dinitial_state"}``.
    """
    fn = "gated_deltaproduct_chunk_scan_bwd"
    if len(q.shape) != 4:
        raise ValueError(f"{fn}: q must be 4-D [B, T, H_k, d_k], got {tuple(q.shape)}")
    B, T, Hk, DK = (int(v_) for v_ in q.shape)
    if len(k.shape) != 5:
        raise ValueError(f"{fn}: k must be 5-D [B, T, n_h, H_k, d_k], got {tuple(k.shape)}")
    nh = _resolve_nh_arg(n_h, int(k.shape[2]), fn)
    if tuple(int(v_) for v_ in k.shape) != (B, T, nh, Hk, DK):
        raise ValueError(f"{fn}: k shape {tuple(k.shape)} != expected {(B, T, nh, Hk, DK)}")
    if len(v.shape) != 5 or tuple(int(v_) for v_ in v.shape[:3]) != (B, T, nh):
        raise ValueError(f"{fn}: v must be 5-D [B, T, n_h, H_v, d_v], got {tuple(v.shape)}")
    Hv, DV = int(v.shape[3]), int(v.shape[4])
    if tuple(int(v_) for v_ in dout.shape) != (B, T, Hv, DV):
        raise ValueError(f"{fn}: dout shape {tuple(dout.shape)} != expected {(B, T, Hv, DV)}")
    if tuple(int(v_) for v_ in g.shape) != (B, T, Hv):
        raise ValueError(f"{fn}: g shape {tuple(g.shape)} != expected {(B, T, Hv)}")
    if tuple(int(v_) for v_ in beta.shape) != (B, T, nh, Hv):
        raise ValueError(f"{fn}: beta shape {tuple(beta.shape)} != expected {(B, T, nh, Hv)}")

    B, T, Hk, Hv, DK, DV, nh, C, nchunks = _validate_gdp_dims(
        B, T, Hk, Hv, DK, DV, nh, chunk_size, fn
    )
    gqa = Hv // Hk
    grid_gqa_q = 0
    grid_gqa_k = 0
    if gqa > 1:
        nq = B * T * Hk * (DK // 2)
        nk_tot = B * T * nh * Hk * (DK // 2)
        grid_gqa_q = (nq + 127) // 128
        grid_gqa_k = (nk_tot + 127) // 128
        _validate_grid_x(grid_gqa_q, "bwd_reduce_gqa", fn)
        _validate_grid_x(grid_gqa_k, "bwd_reduce_gqa", fn)
    s_val = _resolve_gdp_scale_f32(scale, DK, fn)

    io_dt = _check_cuda_tensor("q", q, _IO_DTYPES, fn)
    _check_cuda_tensor("k", k, (io_dt,), fn)
    _check_cuda_tensor("v", v, (io_dt,), fn)
    _check_cuda_tensor("dout", dout, (io_dt,), fn)
    g_dt = _check_cuda_tensor("g", g, _FP32_OR_BF16, fn)
    b_dt = _check_cuda_tensor("beta", beta, _FP32_OR_BF16, fn)
    _check_ptr_align("q", q, 16, fn)
    _check_ptr_align("k", k, 16, fn)
    _check_ptr_align("v", v, 16, fn)
    _check_ptr_align("g", g, 4 if g_dt == "float32" else 2, fn)
    _check_ptr_align("beta", beta, 4 if b_dt == "float32" else 2, fn)
    _check_ptr_align("dout", dout, 16, fn)

    if not recompute_fwd and workspace is None:
        raise ValueError(
            f"{fn}: recompute_fwd=False requires a pre-populated GDPWorkspace from gated_deltaproduct_chunk_scan"
        )

    read_inputs: list[tuple[str, Any]] = [
        ("dout", dout),
        ("q", q),
        ("k", k),
        ("v", v),
        ("g", g),
        ("beta", beta),
    ]
    has_init = initial_state is not None
    if has_init:
        if tuple(int(v_) for v_ in initial_state.shape) != (B, Hv, DK, DV):
            raise ValueError(
                f"{fn}: initial_state shape {tuple(initial_state.shape)} != expected {(B, Hv, DK, DV)}"
            )
        _check_cuda_tensor("initial_state", initial_state, ("float32",), fn)
        _check_ptr_align("initial_state", initial_state, 8, fn)
        read_inputs.append(("initial_state", initial_state))

    if dfinal_state is not None:
        if tuple(int(v_) for v_ in dfinal_state.shape) != (B, Hv, DK, DV):
            raise ValueError(
                f"{fn}: dfinal_state shape {tuple(dfinal_state.shape)} != expected {(B, Hv, DK, DV)}"
            )
        _check_cuda_tensor("dfinal_state", dfinal_state, ("float32",), fn)
        _check_ptr_align("dfinal_state", dfinal_state, 8, fn)
        read_inputs.append(("dfinal_state", dfinal_state))

    has_doc = doc_id is not None
    if has_doc:
        if tuple(int(v_) for v_ in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id shape {tuple(doc_id.shape)} != expected {(B, T)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        _check_ptr_align("doc_id", doc_id, 4, fn)
        read_inputs.append(("doc_id", doc_id))

    ws_bufs: list[tuple[str, Any]] = []
    if workspace is not None:
        if not isinstance(workspace, GDPWorkspace):
            raise TypeError(f"{fn}: workspace must be a GDPWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, Hv, DK, DV, nh, C, io_dtype=io_dt)
        ws_bufs.extend(workspace._named_buffers())

    bws_bufs: list[tuple[str, Any]] = []
    if bwd_workspace is not None:
        if not isinstance(bwd_workspace, GDPBwdWorkspace):
            raise TypeError(
                f"{fn}: bwd_workspace must be a GDPBwdWorkspace, got {type(bwd_workspace).__name__}"
            )
        bwd_workspace.validate(
            B, T, Hk, Hv, DK, DV, nh, C, io_dtype=io_dt, has_initial_state=has_init
        )
        bws_bufs.extend(bwd_workspace._active_written_buffers(has_initial_state=has_init))

    dev_idx = _check_same_cuda_device([*read_inputs, *ws_bufs, *bws_bufs], fn)
    _check_primary_cuda_device(dev_idx, fn)

    written_check = [*bws_bufs, *(ws_bufs if recompute_fwd else [])]
    read_check = [*read_inputs, *(ws_bufs if not recompute_fwd else [])]
    for i in range(len(written_check)):
        wn1, wb1 = written_check[i]
        for j in range(i + 1, len(written_check)):
            wn2, wb2 = written_check[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_check:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    stream_ref = _pick_stream_ref([*read_inputs, *ws_bufs, *bws_bufs])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if (workspace is None or bwd_workspace is None) and _capture.depth:
        raise CaptureError(
            f"{fn}: 'workspace' and 'bwd_workspace' must be pre-allocated during CUDA Graph capture"
        )

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if workspace is None:
            workspace = GDPWorkspace.allocate(
                B, T, Hv, DK, DV, n_h=nh, chunk_size=C, io_dtype=io_dt, ref=stream_ref
            )
        if bwd_workspace is None:
            bwd_workspace = GDPBwdWorkspace.allocate(
                B,
                T,
                Hk,
                Hv,
                DK,
                DV,
                n_h=nh,
                chunk_size=C,
                io_dtype=io_dt,
                g_dtype=g_dt,
                beta_dtype=b_dt,
                has_initial_state=has_init,
                ref=stream_ref,
            )

        dg_dt = dtype_name(bwd_workspace.dg)
        db_dt = dtype_name(bwd_workspace.dbeta)

        # Resolve ALL required launchers upfront before Stage 1 launches (atomic CaptureError on cold miss).
        rec_bv = _select_state_rec_bv_tile(B, Hv, DV)
        fwd_launchers = (
            _resolve_gdp_fwd_intermediates_launchers(
                eff_target, C, DK, DV, nh, io_dt, g_dt, b_dt, has_doc, use_pdl, bv_tile=rec_bv
            )
            if recompute_fwd
            else None
        )
        l_b1 = _get_bwd_du_intra_launcher(eff_target, C, DK, DV, nh, io_dt, has_doc, False, use_pdl)
        l_b2 = _get_bwd_state_rec_launcher(eff_target, C, DK, DV, nh, io_dt, has_doc, False, use_pdl)
        l_b2b = _get_chunk_tx_launcher(eff_target, C, DV, "bwd_r", nh, io_dt, has_doc, False, use_pdl)
        l_b3 = _get_bwd_dm_da_launcher(eff_target, C, DV, nh, io_dt, has_doc, False, use_pdl)
        l_b4 = _get_bwd_dq_launcher(eff_target, C, DK, DV, nh, io_dt, has_doc, False, use_pdl)
        l_b5 = _get_bwd_dk_launcher(eff_target, C, DK, DV, nh, io_dt, has_doc, False, use_pdl)
        l_b6 = _get_bwd_dg_dbeta_launcher(eff_target, C, DK, DV, nh, dg_dt, db_dt, has_doc, False, use_pdl)
        l_b7 = _get_bwd_reduce_gqa_launcher(eff_target, DK, io_dt, use_pdl) if gqa > 1 else None

        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        bch = B * nchunks * Hv
        v_tiles = max(1, DV // 64)
        doc_p = _ptr(doc_id)

        if recompute_fwd:
            _launch_gdp_fwd_intermediates(
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=initial_state,
                final_state=None,
                doc_id=doc_id,
                workspace=workspace,
                B=B,
                T=T,
                Hk=Hk,
                Hv=Hv,
                DK=DK,
                DV=DV,
                nh=nh,
                C=C,
                nchunks=nchunks,
                io_dt=io_dt,
                g_dt=g_dt,
                b_dt=b_dt,
                eff_target=eff_target,
                stream_h=stream_h,
                use_pdl=use_pdl,
                bv_tile=rec_bv,
                launchers=fwd_launchers,
            )

        q_p = _ptr(q)
        k_p = _ptr(k)
        v_p = _ptr(v)
        do_p = _ptr(dout)
        gcs_p = _ptr(workspace.g_cumsum)
        beff_p = _ptr(workspace.beta_eff)
        tmat_p = _ptr(workspace.t_mat)
        wmat_p = _ptr(workspace.w_mat)
        uc_p = _ptr(workspace.u_corr)
        hst_p = _ptr(workspace.h_states)
        dh_p = _ptr(bwd_workspace.dh_states)
        duc_p = _ptr(bwd_workspace.du_corr)
        rb_p = _ptr(bwd_workspace.r_bar)
        dm_p = _ptr(bwd_workspace.dm_mat)
        sa_p = _ptr(bwd_workspace.sa_mat)

        # B1: dU_corr_intra = M^T @ dO and dH_local = Q_tilde^T @ dO
        l_b1.launch(
            stream_h,
            q_p,
            k_p,
            do_p,
            gcs_p,
            duc_p,
            dh_p,
            doc_p,
            s_val,
            T,
            Hk,
            Hv,
            gqa,
            nchunks,
            bch * v_tiles,
            keep_tensors=(q, k, dout, workspace.g_cumsum, bwd_workspace.du_corr, bwd_workspace.dh_states, doc_id),
        )

        # B2: Reverse BV=32 FP32 reg-resident adjoint recurrence
        l_b2.launch(
            stream_h,
            k_p,
            gcs_p,
            wmat_p,
            hst_p,
            duc_p,
            dh_p,
            _ptr(dfinal_state),
            _ptr(bwd_workspace.dinitial_state) if has_init else 0,
            _ptr(bwd_workspace.dg_carry_part),
            doc_p,
            T,
            Hk,
            Hv,
            gqa,
            nchunks,
            B * Hv * (DV // 32),
            keep_tensors=(
                k,
                workspace.g_cumsum,
                workspace.w_mat,
                workspace.h_states,
                bwd_workspace.du_corr,
                bwd_workspace.dh_states,
                dfinal_state,
                bwd_workspace.dinitial_state if has_init else None,
                bwd_workspace.dg_carry_part,
                doc_id,
            ),
        )

        # B2b: R_bar = T^T @ dU_corr + fused dv + dbeta_u_part
        l_b2b.launch(
            stream_h,
            tmat_p,
            duc_p,
            beff_p,
            0,
            rb_p,
            v_p,
            _ptr(bwd_workspace.dv),
            _ptr(bwd_workspace.dbeta_u_part),
            doc_p,
            T,
            Hk,
            Hv,
            gqa,
            nchunks,
            bch * v_tiles,
            keep_tensors=(
                workspace.t_mat,
                bwd_workspace.du_corr,
                workspace.beta_eff,
                bwd_workspace.r_bar,
                v,
                bwd_workspace.dv,
                bwd_workspace.dbeta_u_part,
                doc_id,
            ),
        )

        # B3: Fused scaled D^(M) and unscaled S^(A)
        l_b3.launch(
            stream_h,
            do_p,
            rb_p,
            uc_p,
            gcs_p,
            dm_p,
            sa_p,
            doc_p,
            s_val,
            T,
            Hv,
            nchunks,
            bch,
            keep_tensors=(
                dout,
                bwd_workspace.r_bar,
                workspace.u_corr,
                workspace.g_cumsum,
                bwd_workspace.dm_mat,
                bwd_workspace.sa_mat,
                doc_id,
            ),
        )

        # B4: dq (or dq_hv for GQA) + dg_q_part
        dq_target = bwd_workspace.dq_hv if gqa > 1 else bwd_workspace.dq
        l_b4.launch(
            stream_h,
            q_p,
            k_p,
            do_p,
            gcs_p,
            hst_p,
            dm_p,
            _ptr(dq_target),
            _ptr(bwd_workspace.dg_q_part),
            doc_p,
            s_val,
            T,
            Hk,
            Hv,
            gqa,
            nchunks,
            bch * (DK // 64),
            keep_tensors=(
                q,
                k,
                dout,
                workspace.g_cumsum,
                workspace.h_states,
                bwd_workspace.dm_mat,
                dq_target,
                bwd_workspace.dg_q_part,
                doc_id,
            ),
        )

        # B5: dk (or dk_hv for GQA) + dbeta_k_part + dg_kstate_part + dg_kneg_part
        dk_target = bwd_workspace.dk_hv if gqa > 1 else bwd_workspace.dk
        l_b5.launch(
            stream_h,
            q_p,
            k_p,
            gcs_p,
            beff_p,
            uc_p,
            rb_p,
            hst_p,
            dh_p,
            dm_p,
            sa_p,
            _ptr(dk_target),
            _ptr(bwd_workspace.dbeta_k_part),
            _ptr(bwd_workspace.dg_kstate_part),
            _ptr(bwd_workspace.dg_kneg_part),
            doc_p,
            T,
            Hk,
            Hv,
            gqa,
            nchunks,
            bch * (DK // 64),
            keep_tensors=(
                q,
                k,
                workspace.g_cumsum,
                workspace.beta_eff,
                workspace.u_corr,
                bwd_workspace.r_bar,
                workspace.h_states,
                bwd_workspace.dh_states,
                bwd_workspace.dm_mat,
                bwd_workspace.sa_mat,
                dk_target,
                bwd_workspace.dbeta_k_part,
                bwd_workspace.dg_kstate_part,
                bwd_workspace.dg_kneg_part,
                doc_id,
            ),
        )

        # B6: Deterministic partial merge + segment-local inclusive suffix sum -> dg, dbeta
        l_b6.launch(
            stream_h,
            beff_p,
            _ptr(bwd_workspace.dg_q_part),
            _ptr(bwd_workspace.dbeta_u_part),
            _ptr(bwd_workspace.dbeta_k_part),
            _ptr(bwd_workspace.dg_kneg_part),
            _ptr(bwd_workspace.dg_kstate_part),
            _ptr(bwd_workspace.dg_carry_part),
            _ptr(bwd_workspace.dg),
            _ptr(bwd_workspace.dbeta),
            doc_p,
            T,
            Hv,
            nchunks,
            bch,
            keep_tensors=(
                workspace.beta_eff,
                bwd_workspace.dg_q_part,
                bwd_workspace.dbeta_u_part,
                bwd_workspace.dbeta_k_part,
                bwd_workspace.dg_kneg_part,
                bwd_workspace.dg_kstate_part,
                bwd_workspace.dg_carry_part,
                bwd_workspace.dg,
                bwd_workspace.dbeta,
                doc_id,
            ),
        )

        # B7 (only when H_v > H_k): deterministic GQA head reduction for dq and dk
        if l_b7 is not None:
            l_b7.launch(
                stream_h,
                _ptr(bwd_workspace.dq_hv),
                _ptr(bwd_workspace.dq),
                B * T,
                Hk,
                gqa,
                grid_gqa_q,
                keep_tensors=(bwd_workspace.dq_hv, bwd_workspace.dq),
            )
            l_b7.launch(
                stream_h,
                _ptr(bwd_workspace.dk_hv),
                _ptr(bwd_workspace.dk),
                B * T * nh,
                Hk,
                gqa,
                grid_gqa_k,
                keep_tensors=(bwd_workspace.dk_hv, bwd_workspace.dk),
            )

        if recompute_fwd:
            for _, wb in workspace._named_buffers():
                _bump_version(wb)
        for _, bwb in bwd_workspace._active_written_buffers(has_initial_state=has_init):
            _bump_version(bwb)
        _record_foreign_buffers(
            (
                *(rb for _, rb in read_inputs),
                *(wb for _, wb in workspace._named_buffers()),
                *(bwb for _, bwb in bwd_workspace._active_written_buffers(has_initial_state=has_init)),
            ),
            foreign_ext,
        )

    return {
        "dq": bwd_workspace.dq,
        "dk": bwd_workspace.dk,
        "dv": bwd_workspace.dv,
        "dg": bwd_workspace.dg,
        "dbeta": bwd_workspace.dbeta,
        "dinitial_state": bwd_workspace.dinitial_state if has_init else None,
    }


def gdp_gates(
    a: Any,
    b: Any,
    a_log: Any,
    dt_bias: Any,
    g_out: Any = None,
    beta_out: Any = None,
    *,
    n_h: int = 3,
    beta_scale: float = 1.0,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> tuple[Any, Any]:
    """Compute fused GDP decay gate ``g`` and Householder step size ``beta`` in ONE launch.

    - ``g[m, h] = -exp(min(a_log[h], 80.0)) * softplus(a[m, h] + dt_bias[h])``
    - ``beta[m, j, h] = beta_scale * sigmoid(b[m, j, h])`` for ``j = 0..n_h-1``.
    Zero dynamic allocations when ``g_out`` and ``beta_out`` are provided (``CUDAGraph``-safe).
    """
    fn = "gdp_gates"
    nh = _validate_gdp_nh_val(n_h, fn)
    bs_f = float(beta_scale)
    if not math.isfinite(bs_f):
        raise ValueError(f"{fn}: beta_scale must be finite, got {beta_scale!r}")

    in_dt = _check_cuda_tensor("a", a, _FP32_OR_BF16, fn)
    _check_cuda_tensor("b", b, (in_dt,), fn)
    p_dt = _check_cuda_tensor("a_log", a_log, _FP32_OR_BF16, fn)
    _check_cuda_tensor("dt_bias", dt_bias, (p_dt,), fn)

    a_shape = tuple(int(v) for v in a.shape)
    if len(a_shape) < 1:
        raise ValueError(f"{fn}: a must be at least 1-D [..., H_v], got {a_shape}")
    Hv = a_shape[-1]
    M = int(math.prod(a_shape[:-1])) if len(a_shape) > 1 else 1
    if Hv <= 0:
        raise ValueError(f"{fn}: invalid H_v={Hv}")
    if tuple(int(v) for v in a_log.shape) != (Hv,):
        raise ValueError(f"{fn}: a_log shape {tuple(a_log.shape)} != expected {(Hv,)}")
    if tuple(int(v) for v in dt_bias.shape) != (Hv,):
        raise ValueError(f"{fn}: dt_bias shape {tuple(dt_bias.shape)} != expected {(Hv,)}")
    if int(b.numel()) != M * nh * Hv:
        raise ValueError(f"{fn}: b numel {int(b.numel())} != M * n_h * H_v = {M * nh * Hv}")

    read_inputs: list[tuple[str, Any]] = [
        ("a", a),
        ("b", b),
        ("a_log", a_log),
        ("dt_bias", dt_bias),
    ]
    out_dt = "float32"
    written_bufs: list[tuple[str, Any]] = []
    if g_out is not None:
        out_dt = _check_cuda_tensor("g_out", g_out, _FP32_OR_BF16, fn)
        _check_writable("g_out", g_out, fn)
        if int(g_out.numel()) != M * Hv:
            raise ValueError(f"{fn}: g_out numel {int(g_out.numel())} != M * H_v = {M * Hv}")
        written_bufs.append(("g_out", g_out))
    if beta_out is not None:
        b_out_dt = _check_cuda_tensor("beta_out", beta_out, _FP32_OR_BF16, fn)
        if g_out is not None and b_out_dt != out_dt:
            raise TypeError(f"{fn}: g_out ({out_dt}) and beta_out ({b_out_dt}) must have matching dtypes")
        out_dt = b_out_dt
        _check_writable("beta_out", beta_out, fn)
        if int(beta_out.numel()) != M * nh * Hv:
            raise ValueError(
                f"{fn}: beta_out numel {int(beta_out.numel())} != M * n_h * H_v = {M * nh * Hv}"
            )
        written_bufs.append(("beta_out", beta_out))

    dev_items = [*read_inputs, *written_bufs]
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(written_bufs)):
        wn1, wb1 = written_bufs[i]
        for j in range(i + 1, len(written_bufs)):
            wn2, wb2 = written_bufs[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if M > 0:
        _validate_grid_x(M, "gdp_gates", fn)
        grid_y = (Hv + 127) // 128
        if grid_y > 65535:
            raise ValueError(f"{fn}: H_v ({Hv}) exceeds CUDA gridDim.y limit {65535 * 128}")
    else:
        grid_y = 0

    if (g_out is None or beta_out is None) and _capture.depth:
        raise CaptureError(f"{fn}: 'g_out' and 'beta_out' must be pre-allocated during CUDA Graph capture")

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if g_out is None:
            g_out = alloc_like(stream_ref, a_shape, dtype=out_dt)
        if beta_out is None:
            b_out_shape = (*a_shape[:-1], nh, Hv) if len(a_shape) > 1 else (nh, Hv)
            beta_out = alloc_like(stream_ref, b_out_shape, dtype=out_dt)

        if M == 0:
            _record_foreign_buffers((g_out, beta_out), foreign_ext)
            return g_out, beta_out

        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        _get_gdp_gates_launcher(eff_target, in_dt, p_dt, out_dt, use_pdl).launch(
            stream_h,
            _ptr(a),
            _ptr(b),
            _ptr(a_log),
            _ptr(dt_bias),
            _ptr(g_out),
            _ptr(beta_out),
            M,
            Hv,
            nh,
            bs_f,
            M,
            grid_y,
            keep_tensors=(a, b, a_log, dt_bias, g_out, beta_out),
        )
        _bump_version(g_out)
        _bump_version(beta_out)
        _record_foreign_buffers((a, b, a_log, dt_bias, g_out, beta_out), foreign_ext)

    return g_out, beta_out


def pack_vkq(
    v: Any,
    k: Any,
    q: Any,
    out: Any = None,
    *,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Pack ``[v, k, q]`` along the last dimension into ``out[..., d_v + d_k + d_q]`` (reusable for GDN & GDP prefill)."""
    fn = "pack_vkq"
    dt = _check_cuda_tensor("v", v, _FP32_OR_BF16, fn)
    _check_cuda_tensor("k", k, (dt,), fn)
    _check_cuda_tensor("q", q, (dt,), fn)

    vs = tuple(int(x) for x in v.shape)
    ks = tuple(int(x) for x in k.shape)
    qs = tuple(int(x) for x in q.shape)
    if len(vs) < 2 or len(ks) < 2 or len(qs) < 2:
        raise ValueError(f"{fn}: v, k, q must be at least 2-D [..., D_i], got {vs}, {ks}, {qs}")
    if vs[:-1] != ks[:-1] or vs[:-1] != qs[:-1]:
        raise ValueError(f"{fn}: leading shapes must match, got v={vs}, k={ks}, q={qs}")
    M = int(math.prod(vs[:-1]))
    vd, kd, qd = vs[-1], ks[-1], qs[-1]
    tot = vd + kd + qd

    read_inputs: list[tuple[str, Any]] = [("v", v), ("k", k), ("q", q)]
    dev_items: list[tuple[str, Any]] = [*read_inputs]
    if out is not None:
        _check_cuda_tensor("out", out, (dt,), fn)
        _check_writable("out", out, fn)
        if int(out.numel()) != M * tot:
            raise ValueError(f"{fn}: out numel {int(out.numel())} != M * (vd+kd+qd) = {M * tot}")
        dev_items.append(("out", out))

    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)
    if out is not None:
        for rn, rb in read_inputs:
            if _ranges_overlap(out, rb):
                raise ValueError(f"{fn}: out must not alias or overlap {rn} in memory")

    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if M > 0 and tot > 0:
        _validate_grid_x(M, "pack_vkq", fn)
        grid_y = (tot + 255) // 256
        if grid_y > 65535:
            raise ValueError(f"{fn}: total channels ({tot}) exceeds CUDA gridDim.y limit {65535 * 256}")
    else:
        grid_y = 0

    if out is None and _capture.depth:
        raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            out = alloc_like(stream_ref, (*vs[:-1], tot), dtype=dt)

        if M == 0 or tot == 0:
            _record_foreign_buffers((out,), foreign_ext)
            return out

        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        _get_pack_vkq_launcher(eff_target, dt, use_pdl).launch(
            stream_h,
            _ptr(v),
            _ptr(k),
            _ptr(q),
            _ptr(out),
            M,
            vd,
            kd,
            qd,
            M,
            grid_y,
            keep_tensors=(v, k, q, out),
        )
        _bump_version(out)
        _record_foreign_buffers((v, k, q, out), foreign_ext)

    return out


def gated_deltaproduct_step(
    q: Any,
    k: Any,
    v: Any,
    g: Any = None,
    beta: Any = None,
    state: Any = None,
    *,
    n_h: int = 3,
    scale: float | None = None,
    commit_state: bool = True,
    state_slot_ids: Any = None,
    state_dtype: str = "float32",
    fused_gates: bool = False,
    a: Any = None,
    b: Any = None,
    a_log: Any = None,
    dt_bias: Any = None,
    beta_scale: float = 1.0,
    gated_norm: bool = False,
    norm_before_gate: bool = False,
    z: Any = None,
    norm_w: Any = None,
    part_ss: Any = None,
    bar_slots: Any = None,
    eps: float = 1e-5,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Run unified fused in-register O(1) single-token Gated DeltaProduct decode.

    Loads ``state[num_slots, H_v, d_k, d_v]`` (FP32 by default, or opt-in BF16 via
    ``state_dtype="bfloat16"`` with full FP32 register accumulation) ONCE into registers,
    applies ``exp(g)`` + all ``n_h`` Householder updates in-register, computes
    ``out = (scale * q)^T @ S``, and writes ``state`` back ONCE only when ``commit_state=True``
    (when ``commit_state=False``, evaluates read-only without mutating ``state``).

    Supports:
      - ``d_k in {32, 64, 128}``, ``d_v in {16, 32, 64, 128}``, ``n_h in {1, 2, 3, 4}``,
        GQA ``H_v % H_k == 0``, arbitrary batch ``B >= 1``.
      - ``state_slot_ids`` (optional contiguous ``int32[B]``): indirect slot indexing into
        ``state[num_slots, H_v, d_k, d_v]``. Masked/OOB entries (``slot < 0`` or
        ``slot >= num_slots``) skip state reads/writes, zero ``out[b]``, and uniformly skip
        ``bar_slots`` across all ``H_v`` CTAs when ``gated_norm=True``. Active slot IDs in a
        single call must be distinct.
      - ``state_dtype`` (``"float32"`` or ``"bfloat16"``): opt-in BF16 state storage with FP32
        register accumulation.
      - ``fused_gates=True``: fuse per-head gate computation from ``(a, b, a_log, dt_bias, beta_scale)``
        directly at CTA entry (eliminating a separate ``gdp_gates`` launch).
      - ``gated_norm=True`` (with ``norm_before_gate=False`` or ``True``): fuse Gated Group RMSNorm
        with ``z``, ``norm_w``, ``part_ss[>= B * H_v]``, ``bar_slots[>= B * H_k]``, and ``eps``
        directly into the epilogue (generalized cleanly to ``B >= 1``, 100% ``CUDAGraph`` replay-safe).

        **Cross-CTA ticket barrier contract (``gated_norm=True`` and ``H_v > H_k``):**
          - ``bar_slots`` (``uint32``) **MUST be zero-initialized** before first use (do not reset
            between replays of the same ``gqa = H_v // H_k``).
          - ``bar_slots`` **MUST NEVER be shared** across calls with different ``gqa`` ratios (the
            monotonic ticket barrier requires a fixed ``gqa`` per slot; reusing a non-zero slot with
            a different ``gqa`` will mis-synchronize or deadlock).
          - ``gqa`` must not exceed the active device / Green Context SM co-residency limit so all
            ``gqa`` CTAs in a head group can reside concurrently without deadlocking.
    """
    fn = "gated_deltaproduct_step"
    if state is None:
        raise ValueError(f"{fn}: state tensor is required")
    st_dt = _validate_step_state_dtype(state_dtype, "state_dtype", fn)
    fused_f = bool(fused_gates)
    gnorm_f = bool(gated_norm)
    nbg_f = bool(norm_before_gate)
    if nbg_f and not gnorm_f:
        raise ValueError(f"{fn}: norm_before_gate=True requires gated_norm=True")

    if len(q.shape) != 3:
        raise ValueError(f"{fn}: q must be 3-D [B, H_k, d_k], got {tuple(q.shape)}")
    B, Hk, DK = (int(v_) for v_ in q.shape)
    if B <= 0 or Hk <= 0:
        raise ValueError(f"{fn}: invalid q shape {tuple(q.shape)}")
    DK = _validate_gdp_step_dk(DK, "d_k", fn)

    if len(k.shape) != 4:
        raise ValueError(f"{fn}: k must be 4-D [B, n_h, H_k, d_k], got {tuple(k.shape)}")
    nh = _resolve_nh_arg(n_h, int(k.shape[1]), fn)
    if tuple(int(v_) for v_ in k.shape) != (B, nh, Hk, DK):
        raise ValueError(f"{fn}: k shape {tuple(k.shape)} != expected {(B, nh, Hk, DK)}")

    if len(v.shape) != 4 or tuple(int(v_) for v_ in v.shape[:2]) != (B, nh):
        raise ValueError(f"{fn}: v must be 4-D [B, n_h, H_v, d_v], got {tuple(v.shape)}")
    Hv = int(v.shape[2])
    if Hv <= 0 or (Hv % Hk) != 0:
        raise ValueError(f"{fn}: H_v={Hv} must be a positive multiple of H_k={Hk}")
    DV = _validate_gdp_step_dv(int(v.shape[3]), "d_v", fn)
    gqa = Hv // Hk

    has_slots = state_slot_ids is not None
    if has_slots:
        st_shape = tuple(int(v_) for v_ in state.shape)
        if len(st_shape) != 4 or st_shape[1:] != (Hv, DK, DV) or st_shape[0] <= 0 or st_shape[0] > 0xFFFFFFFF:
            raise ValueError(
                f"{fn}: with state_slot_ids, state shape {st_shape} must be (num_slots, {Hv}, {DK}, {DV}) "
                "with 1 <= num_slots <= 2**32-1"
            )
        num_slots = st_shape[0]
    else:
        if tuple(int(v_) for v_ in state.shape) != (B, Hv, DK, DV):
            raise ValueError(f"{fn}: state shape {tuple(state.shape)} != expected {(B, Hv, DK, DV)}")
        num_slots = B

    _validate_grid_x(B * Hv, "step", fn)
    s_val = _resolve_gdp_scale_f32(scale, DK, fn)
    commit_f = bool(commit_state)

    io_dt = _check_cuda_tensor("q", q, _IO_DTYPES, fn)
    _check_cuda_tensor("k", k, (io_dt,), fn)
    _check_cuda_tensor("v", v, (io_dt,), fn)
    _check_cuda_tensor("state", state, (st_dt,), fn)
    _check_ptr_align("state", state, 2 if st_dt == "bfloat16" else 4, fn)
    if commit_f:
        _check_writable("state", state, fn)

    step_inputs: list[tuple[str, Any]] = [("q", q), ("k", k), ("v", v)]
    if has_slots:
        _check_cuda_tensor("state_slot_ids", state_slot_ids, ("int32",), fn)
        _check_ptr_align("state_slot_ids", state_slot_ids, 4, fn)
        if tuple(int(v_) for v_ in state_slot_ids.shape) != (B,):
            raise ValueError(
                f"{fn}: state_slot_ids must be 1-D ({B},), got {tuple(state_slot_ids.shape)}"
            )
        step_inputs.append(("state_slot_ids", state_slot_ids))
    written_extra: list[tuple[str, Any]] = []

    gp_dt = io_dt
    bs_val = float(beta_scale)
    if fused_f:
        if g is not None or beta is not None:
            raise ValueError(f"{fn}: pass (a, b, a_log, dt_bias) instead of (g, beta) when fused_gates=True")
        if a is None or b is None or a_log is None or dt_bias is None:
            raise ValueError(f"{fn}: a, b, a_log, and dt_bias are required when fused_gates=True")
        if not math.isfinite(bs_val):
            raise ValueError(f"{fn}: beta_scale must be finite, got {beta_scale!r}")
        a_shape = tuple(int(v_) for v_ in a.shape)
        valid_a = ((B, Hv), (Hv,)) if B == 1 else ((B, Hv),)
        if a_shape not in valid_a:
            raise ValueError(f"{fn}: a shape {a_shape} != expected {(B, Hv)}")
        b_shape = tuple(int(v_) for v_ in b.shape)
        valid_b = ((B, nh, Hv), (B, nh * Hv), (nh * Hv,)) if B == 1 else ((B, nh, Hv), (B, nh * Hv))
        if b_shape not in valid_b:
            raise ValueError(f"{fn}: b shape {b_shape} != expected {(B, nh, Hv)} or {(B, nh * Hv)}")
        if tuple(int(v_) for v_ in a_log.shape) != (Hv,):
            raise ValueError(f"{fn}: a_log shape {tuple(a_log.shape)} != expected {(Hv,)}")
        if tuple(int(v_) for v_ in dt_bias.shape) != (Hv,):
            raise ValueError(f"{fn}: dt_bias shape {tuple(dt_bias.shape)} != expected {(Hv,)}")
        g_dt = _check_cuda_tensor("a", a, _FP32_OR_BF16, fn)
        b_dt = _check_cuda_tensor("b", b, _FP32_OR_BF16, fn)
        gp_dt = _check_cuda_tensor("a_log", a_log, _FP32_OR_BF16, fn)
        _check_cuda_tensor("dt_bias", dt_bias, (gp_dt,), fn)
        step_inputs.extend([("a", a), ("b", b), ("a_log", a_log), ("dt_bias", dt_bias)])
    else:
        if any(x is not None for x in (a, b, a_log, dt_bias)):
            raise ValueError(f"{fn}: a/b/a_log/dt_bias require fused_gates=True")
        if g is None or beta is None:
            raise ValueError(f"{fn}: g and beta are required when fused_gates=False")
        if tuple(int(v_) for v_ in g.shape) != (B, Hv):
            raise ValueError(f"{fn}: g shape {tuple(g.shape)} != expected {(B, Hv)}")
        if tuple(int(v_) for v_ in beta.shape) != (B, nh, Hv):
            raise ValueError(f"{fn}: beta shape {tuple(beta.shape)} != expected {(B, nh, Hv)}")
        g_dt = _check_cuda_tensor("g", g, _FP32_OR_BF16, fn)
        b_dt = _check_cuda_tensor("beta", beta, _FP32_OR_BF16, fn)
        step_inputs.extend([("g", g), ("beta", beta)])

    nw_dt = io_dt
    eps_f = float(eps)
    if gnorm_f:
        if z is None or norm_w is None:
            raise ValueError(f"{fn}: z and norm_w are required when gated_norm=True")
        if gqa > 1 and (part_ss is None or bar_slots is None):
            raise ValueError(f"{fn}: part_ss and bar_slots are required when gated_norm=True and H_v > H_k")
        if not math.isfinite(eps_f) or eps_f < 0.0:
            raise ValueError(f"{fn}: eps must be finite and >= 0, got {eps!r}")
        _check_cuda_tensor("z", z, (io_dt,), fn)
        nw_dt = _check_cuda_tensor("norm_w", norm_w, _FP32_OR_BF16, fn)
        if int(z.numel()) != B * Hv * DV:
            raise ValueError(f"{fn}: z numel {int(z.numel())} != B * H_v * d_v = {B * Hv * DV}")
        if int(norm_w.numel()) != Hv * DV:
            raise ValueError(f"{fn}: norm_w numel {int(norm_w.numel())} != H_v * d_v = {Hv * DV}")
        step_inputs.extend([("z", z), ("norm_w", norm_w)])
        if part_ss is not None:
            _check_cuda_tensor("part_ss", part_ss, ("float32",), fn)
            _check_writable("part_ss", part_ss, fn)
            if int(part_ss.numel()) < B * Hv:
                raise ValueError(
                    f"{fn}: part_ss must have >= B * H_v = {B * Hv} float32 elements, got {int(part_ss.numel())}"
                )
            written_extra.append(("part_ss", part_ss))
        if bar_slots is not None:
            _check_cuda_tensor("bar_slots", bar_slots, ("uint32",), fn)
            _check_writable("bar_slots", bar_slots, fn)
            if int(bar_slots.numel()) < B * Hk:
                raise ValueError(
                    f"{fn}: bar_slots must have >= B * H_k = {B * Hk} uint32 elements, got {int(bar_slots.numel())}"
                )
            written_extra.append(("bar_slots", bar_slots))
    else:
        if any(x is not None for x in (z, norm_w, part_ss, bar_slots)):
            raise ValueError(f"{fn}: z/norm_w/part_ss/bar_slots require gated_norm=True")

    if out is not None:
        o_shape = tuple(int(v_) for v_ in out.shape)
        valid_out = ((B, Hv, DV), (B, Hv * DV), (Hv * DV,)) if B == 1 else ((B, Hv, DV), (B, Hv * DV))
        if o_shape not in valid_out:
            raise ValueError(f"{fn}: out shape {o_shape} != expected {(B, Hv, DV)} or {(B, Hv * DV)}")
        _check_cuda_tensor("out", out, (io_dt,), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*step_inputs, ("state", state), *written_extra]
    if out is not None:
        dev_items.append(("out", out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    all_written: list[tuple[str, Any]] = [*written_extra]
    if commit_f:
        all_written.append(("state", state))
    if out is not None:
        all_written.append(("out", out))
    all_reads: list[tuple[str, Any]] = [*step_inputs]
    if not commit_f:
        all_reads.append(("state", state))

    for i in range(len(all_written)):
        wn1, wb1 = all_written[i]
        for j in range(i + 1, len(all_written)):
            wn2, wb2 = all_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in all_reads:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if gnorm_f:
        max_gqa = _max_gated_norm_gqa(eff_stream, dev_idx=dev_idx)
        if gqa > 1 and gqa > max_gqa:
            raise ValueError(
                f"{fn}: gated_norm=True cross-CTA ticket barrier requires gqa=H_v//H_k ({gqa}) "
                f"<= safe co-residency limit ({max_gqa} SMs) to prevent GPU deadlock"
            )

    if out is None and _capture.depth:
        raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            out = alloc_like(stream_ref, (B, Hv, DV), dtype=io_dt)

        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        launcher = _get_delta_step_launcher(
            eff_target,
            DK,
            DV,
            nh,
            io_dt,
            g_dt,
            b_dt,
            commit_f,
            use_pdl,
            fused_gates=fused_f,
            gate_param_dt=gp_dt,
            gated_norm=gnorm_f,
            norm_before_gate=nbg_f,
            norm_w_dt=nw_dt,
            has_slot_ids=has_slots,
            state_dtype=st_dt,
        )
        launch_args: tuple[Any, ...] = (
            _ptr(q),
            _ptr(k),
            _ptr(v),
            _ptr(a) if fused_f else _ptr(g),
            _ptr(b) if fused_f else _ptr(beta),
            _ptr(a_log) if fused_f else 0,
            _ptr(dt_bias) if fused_f else 0,
            _ptr(state),
            _ptr(out),
            _ptr(z) if gnorm_f else 0,
            _ptr(norm_w) if gnorm_f else 0,
            _ptr(part_ss) if gnorm_f else 0,
            _ptr(bar_slots) if gnorm_f else 0,
            s_val,
            bs_val if fused_f else 1.0,
            eps_f if gnorm_f else 1e-5,
            Hk,
            Hv,
            gqa,
            B * Hv,
        )
        keep_t: tuple[Any, ...] = (
            q,
            k,
            v,
            a if fused_f else g,
            b if fused_f else beta,
            a_log if fused_f else None,
            dt_bias if fused_f else None,
            state,
            out,
            z if gnorm_f else None,
            norm_w if gnorm_f else None,
            part_ss if gnorm_f else None,
            bar_slots if gnorm_f else None,
        )
        if has_slots:
            launch_args = (*launch_args, _ptr(state_slot_ids), int(num_slots))
            keep_t = (*keep_t, state_slot_ids)
        launcher.launch(stream_h, *launch_args, keep_tensors=keep_t)
        if commit_f:
            _bump_version(state)
        for _, wb in written_extra:
            _bump_version(wb)
        _bump_version(out)
        _record_foreign_buffers(
            (
                *(rb for _, rb in step_inputs),
                state,
                out,
                *(wb for _, wb in written_extra),
            ),
            foreign_ext,
        )

    return out


def gated_deltaproduct_step_fused(
    q: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    a_log: Any,
    dt_bias: Any,
    state: Any,
    out: Any = None,
    *,
    n_h: int = 3,
    scale: float | None = None,
    beta_scale: float = 1.0,
    commit_state: bool = True,
    state_slot_ids: Any = None,
    state_dtype: str = "float32",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Typed wrapper for ``gated_deltaproduct_step(..., fused_gates=True)`` (eliminates separate ``gdp_gates``)."""
    return gated_deltaproduct_step(
        q,
        k,
        v,
        state=state,
        n_h=n_h,
        scale=scale,
        commit_state=commit_state,
        state_slot_ids=state_slot_ids,
        state_dtype=state_dtype,
        fused_gates=True,
        a=a,
        b=b,
        a_log=a_log,
        dt_bias=dt_bias,
        beta_scale=beta_scale,
        out=out,
        target=target,
        stream=stream,
        pdl=pdl,
    )


def gated_deltaproduct_step_gated_norm(
    q: Any,
    k: Any,
    v: Any,
    a: Any,
    b: Any,
    a_log: Any,
    dt_bias: Any,
    state: Any,
    z: Any,
    norm_w: Any,
    out_norm: Any,
    part_ss: Any,
    bar_slots: Any,
    *,
    n_h: int = 3,
    scale: float | None = None,
    beta_scale: float = 1.0,
    eps: float = 1e-5,
    norm_before_gate: bool = False,
    commit_state: bool = True,
    state_slot_ids: Any = None,
    state_dtype: str = "float32",
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> Any:
    """Typed wrapper for ``gated_deltaproduct_step(..., fused_gates=True, gated_norm=True)`` (``B >= 1``).

    ``bar_slots`` (``uint32[>= B * H_k]``) **MUST be zero-initialized** before first use and
    **MUST NEVER be shared** across calls with different ``gqa = H_v // H_k`` ratios. When
    ``gqa > 1``, ``gqa`` is validated against the active device / Green Context SM co-residency
    limit to guarantee cross-CTA ticket barrier deadlock freedom.
    """
    return gated_deltaproduct_step(
        q,
        k,
        v,
        state=state,
        n_h=n_h,
        scale=scale,
        commit_state=commit_state,
        state_slot_ids=state_slot_ids,
        state_dtype=state_dtype,
        fused_gates=True,
        a=a,
        b=b,
        a_log=a_log,
        dt_bias=dt_bias,
        beta_scale=beta_scale,
        gated_norm=True,
        norm_before_gate=norm_before_gate,
        z=z,
        norm_w=norm_w,
        part_ss=part_ss,
        bar_slots=bar_slots,
        eps=eps,
        out=out_norm,
        target=target,
        stream=stream,
        pdl=pdl,
    )
