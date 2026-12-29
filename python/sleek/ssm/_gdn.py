# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Unified CuTe-DSL (Layer-2 AOT) Chunkwise Gated DeltaNet & O(1) Decode.

Implements chunkwise Gated DeltaNet forward, exact reverse-mode analytic backward (with
``recompute_fwd=True/False``), and O(1) single-token recurrent decode via Unified CuTe DSL
(Layer-2 AOT) with ``0 B`` local-memory stack spills, ``sleek_ptx.fence_lint`` and ``pdl_lint``
compliance across ``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, 100% 0-bit determinism
(zero floating-point atomics anywhere), Hardware Programmatic Dependent Launch (PDL), full
``doc_id: int32[B, T]`` varlen document isolation, and zero-allocation ``CUDAGraph`` capture:

  - ``GDNWorkspace`` & ``gated_deltanet_chunk_scan(...)``: 6-stage Blackwell Tensor-Core
    chunkwise WY forward scan with BV=32 FP32 register-resident state recurrence and
    on-the-fly intra-chunk attention matrix ``M``.
  - ``GDNBwdWorkspace`` & ``gated_deltanet_chunk_scan_bwd(...)``: exact analytic backward
    via single adjoint triangular solve ``R_bar = T^T @ dU_corr``, exact zero-division
    ``dbeta``, deterministic partial reductions, and segment-local reverse suffix sum for ``dg``.
  - ``gated_deltanet_step(...)``: O(1) single-token decode updating FP32 ``state[B, H, d_k, d_v]``
    in-place with 100% coalesced 128-byte loads/stores along ``d_v``.
  - ``gated_deltanet_reference_f64``, ``gated_deltanet_bwd_reference_f64``, and
    ``gated_deltanet_step_reference_f64``: independent unchunked pure-NumPy ``float64`` oracles.
"""
from __future__ import annotations

import math
from typing import Any

from .. import _capture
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
from ._gdn_cute_common import (
    _VALID_GDN_DIMS as _VALID_GDN_DIMS,
    _check_ptr_align,
    _get_bwd_dg_dbeta_launcher,
    _get_bwd_dk_launcher,
    _get_bwd_dm_da_launcher,
    _get_bwd_dq_launcher,
    _get_bwd_du_intra_launcher,
    _get_bwd_state_rec_launcher,
    _get_chunk_a_launcher,
    _get_chunk_cumsum_launcher,
    _get_chunk_out_launcher,
    _get_chunk_tx_launcher,
    _get_delta_step_launcher,
    _get_state_rec_launcher,
    _get_tri_inv_launcher,
    _ptr,
    _select_state_rec_bv_tile,
    _validate_gdn_dim,
    _validate_state_rec_bv_tile,
)
from ._gdn_ref import (
    _resolve_scale_f64,
    gated_deltanet_bwd_reference_f64,
    gated_deltanet_reference_f64,
    gated_deltanet_step_reference_f64,
)

__all__ = [
    "GDNBwdWorkspace",
    "GDNWorkspace",
    "gated_deltanet_bwd_reference_f64",
    "gated_deltanet_chunk_scan",
    "gated_deltanet_chunk_scan_bwd",
    "gated_deltanet_reference_f64",
    "gated_deltanet_step",
    "gated_deltanet_step_reference_f64",
]


def _validate_gdn_dims(
    batch_size: int,
    seq_len: int,
    nheads: int,
    d_k: int,
    d_v: int,
    chunk_size: int,
    fn_name: str,
) -> tuple[int, int, int, int, int, int, int]:
    B = _require_int_dim(batch_size, "batch_size", fn_name)
    T = _require_int_dim(seq_len, "seq_len", fn_name)
    H = _require_int_dim(nheads, "nheads", fn_name)
    DK = _validate_gdn_dim(d_k, "d_k", fn_name)
    DV = _validate_gdn_dim(d_v, "d_v", fn_name)
    C = _validate_chunk_size(chunk_size, fn_name)
    if B <= 0:
        raise ValueError(f"{fn_name}: batch_size must be >= 1, got {B}")
    if T <= 0 or T > _MAX_SEQ_LEN:
        raise ValueError(f"{fn_name}: seq_len must be in [1, {_MAX_SEQ_LEN}], got {T}")
    if H <= 0:
        raise ValueError(f"{fn_name}: nheads must be >= 1, got {H}")
    nchunks = (T + C - 1) // C
    _validate_grid_x(B * nchunks * H * max(DK // 64, DV // 64), "chunk_grid", fn_name)
    bv_tile = _select_state_rec_bv_tile(B, H, DV)
    _validate_grid_x(B * H * (DV // bv_tile), "state_grid", fn_name)
    return B, T, H, DK, DV, C, nchunks


def _resolve_scale_f32(scale: float | None, d_k: int, fn_name: str) -> float:
    s = _resolve_scale_f64(scale, d_k, fn_name)
    if not math.isfinite(float(s)):
        raise ValueError(f"{fn_name}: scale must be finite, got {scale!r}")
    return float(s)


# ---------------------------------------------------------------------------
# 1. Pre-allocated CUDAGraph-Safe GDNWorkspace & GDNBwdWorkspace
# ---------------------------------------------------------------------------


def _make_allocator(ref: Any, fn_name: str):
    if ref is None:
        from .._dtype import by_name as _dt_by_name
        from .._tensor import empty as _empty

        def _alloc(shape: tuple[int, ...], dt: str) -> Any:
            return _empty(shape, dtype=_dt_by_name(dt), device="cuda")

        return _alloc

    if not getattr(ref, "is_cuda", False):
        raise TypeError(f"{fn_name}: ref tensor must live on CUDA")
    ref_dev = _check_same_cuda_device([("ref", ref)], fn_name)
    _check_primary_cuda_device(ref_dev, fn_name)

    def _alloc_ref(shape: tuple[int, ...], dt: str) -> Any:
        return alloc_like(ref, shape, dtype=dt)

    return _alloc_ref


class GDNWorkspace:
    """Pre-allocated 6-buffer workspace for 0-alloc ``gated_deltanet_chunk_scan`` and ``recompute_fwd=False`` backward.

    Buffers:
      - ``g_cumsum``: ``float32[B, nchunks, H, C]``
      - ``beta_eff``: ``float32[B, nchunks, H, C]``
      - ``t_mat``:    ``float32[B, nchunks, H, C, C]`` (holds ``A`` after stage 2, inverted in-place to ``T``)
      - ``w_mat``:    ``io_dtype[B, nchunks, H, C, d_k]``
      - ``u_corr``:   ``io_dtype[B, nchunks, H, C, d_v]`` (holds ``U`` after stage 4b, updated in-place to ``U_corr``)
      - ``h_states``: ``float32[B, nchunks, H, d_k, d_v]`` (chunk-entering FP32 states)
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads: int,
        d_k: int,
        d_v: int,
        chunk_size: int = 64,
        io_dtype: str = "bfloat16",
        g_cumsum: Any,
        beta_eff: Any,
        t_mat: Any,
        w_mat: Any,
        u_corr: Any,
        h_states: Any,
    ) -> None:
        fn = "GDNWorkspace"
        B, T, H, DK, DV, C, nc = _validate_gdn_dims(
            batch_size, seq_len, nheads, d_k, d_v, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        self.batch_size = B
        self.seq_len = T
        self.nheads = H
        self.d_k = DK
        self.d_v = DV
        self.chunk_size = C
        self.nchunks = nc
        self.io_dtype = io_norm
        self.g_cumsum = g_cumsum
        self.beta_eff = beta_eff
        self.t_mat = t_mat
        self.w_mat = w_mat
        self.u_corr = u_corr
        self.h_states = h_states
        self.validate(B, T, H, DK, DV, C, io_dtype=io_norm)

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        nheads: int,
        d_k: int,
        d_v: int,
        *,
        chunk_size: int = 64,
        io_dtype: str = "bfloat16",
        ref: Any = None,
    ) -> "GDNWorkspace":
        fn = "GDNWorkspace.allocate"
        if _capture.depth:
            raise CaptureError(
                f"{fn}: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate GDNWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, H, DK, DV, C, nc = _validate_gdn_dims(
            batch_size, seq_len, nheads, d_k, d_v, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        _alloc = _make_allocator(ref, fn)
        return cls(
            batch_size=B,
            seq_len=T,
            nheads=H,
            d_k=DK,
            d_v=DV,
            chunk_size=C,
            io_dtype=io_norm,
            g_cumsum=_alloc((B, nc, H, C), "float32"),
            beta_eff=_alloc((B, nc, H, C), "float32"),
            t_mat=_alloc((B, nc, H, C, C), "float32"),
            w_mat=_alloc((B, nc, H, C, DK), io_norm),
            u_corr=_alloc((B, nc, H, C, DV), io_norm),
            h_states=_alloc((B, nc, H, DK, DV), "float32"),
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
        nheads: int,
        d_k: int,
        d_v: int,
        chunk_size: int,
        *,
        io_dtype: str,
    ) -> None:
        fn = "GDNWorkspace.validate"
        B, T, H, DK, DV, C, nc = _validate_gdn_dims(
            batch_size, seq_len, nheads, d_k, d_v, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        specs = (
            ("g_cumsum", self.g_cumsum, (B, nc, H, C), ("float32",), 4),
            ("beta_eff", self.beta_eff, (B, nc, H, C), ("float32",), 4),
            ("t_mat", self.t_mat, (B, nc, H, C, C), ("float32",), 16),
            ("w_mat", self.w_mat, (B, nc, H, C, DK), (io_norm,), 16),
            ("u_corr", self.u_corr, (B, nc, H, C, DV), (io_norm,), 16),
            ("h_states", self.h_states, (B, nc, H, DK, DV), ("float32",), 8),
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

    @property
    def nbytes(self) -> int:
        return sum(int(b.numel()) * int(b.element_size()) for _, b in self._named_buffers())

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"GDNWorkspace(B={self.batch_size}, T={self.seq_len}, H={self.nheads}, "
            f"d_k={self.d_k}, d_v={self.d_v}, C={self.chunk_size}, io_dtype={self.io_dtype}, "
            f"vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


class GDNBwdWorkspace:
    """Pre-allocated intermediate & gradient output workspace for 0-alloc ``gated_deltanet_chunk_scan_bwd``."""

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads: int,
        d_k: int,
        d_v: int,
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
        dinitial_state: Any = None,
    ) -> None:
        fn = "GDNBwdWorkspace"
        B, T, H, DK, DV, C, nc = _validate_gdn_dims(
            batch_size, seq_len, nheads, d_k, d_v, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
        b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
        self.batch_size = B
        self.seq_len = T
        self.nheads = H
        self.d_k = DK
        self.d_v = DV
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
        self.dq = dq
        self.dk = dk
        self.dv = dv
        self.dg = dg
        self.dbeta = dbeta
        self.dinitial_state = dinitial_state
        self.validate(
            B,
            T,
            H,
            DK,
            DV,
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
        nheads: int,
        d_k: int,
        d_v: int,
        *,
        chunk_size: int = 64,
        io_dtype: str = "bfloat16",
        g_dtype: str = "float32",
        beta_dtype: str | None = None,
        has_initial_state: bool = False,
        ref: Any = None,
    ) -> "GDNBwdWorkspace":
        fn = "GDNBwdWorkspace.allocate"
        if _capture.depth:
            raise CaptureError(
                f"{fn}: cannot allocate backward workspace buffers during CUDA Graph capture; "
                "pre-allocate GDNBwdWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, H, DK, DV, C, nc = _validate_gdn_dims(
            batch_size, seq_len, nheads, d_k, d_v, chunk_size, fn
        )
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
        g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
        b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
        _alloc = _make_allocator(ref, fn)
        k_tiles = DK // 64
        v_tiles = DV // 64
        sv_tiles = DV // 32
        return cls(
            batch_size=B,
            seq_len=T,
            nheads=H,
            d_k=DK,
            d_v=DV,
            chunk_size=C,
            io_dtype=io_norm,
            g_dtype=g_norm,
            beta_dtype=b_norm,
            dh_states=_alloc((B, nc, H, DK, DV), "float32"),
            du_corr=_alloc((B, nc, H, C, DV), io_norm),
            r_bar=_alloc((B, nc, H, C, DV), io_norm),
            dm_mat=_alloc((B, nc, H, C, C), "float32"),
            sa_mat=_alloc((B, nc, H, C, C), "float32"),
            dg_carry_part=_alloc((B, nc, H, sv_tiles), "float32"),
            dg_q_part=_alloc((B, nc, H, k_tiles, C), "float32"),
            dbeta_u_part=_alloc((B, nc, H, v_tiles, C), "float32"),
            dbeta_k_part=_alloc((B, nc, H, k_tiles, C), "float32"),
            dg_kstate_part=_alloc((B, nc, H, k_tiles, C), "float32"),
            dg_kneg_part=_alloc((B, nc, H, k_tiles, C), "float32"),
            dq=_alloc((B, T, H, DK), io_norm),
            dk=_alloc((B, T, H, DK), io_norm),
            dv=_alloc((B, T, H, DV), io_norm),
            dg=_alloc((B, T, H), g_norm),
            dbeta=_alloc((B, T, H), b_norm),
            dinitial_state=_alloc((B, H, DK, DV), "float32") if has_initial_state else None,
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
        nheads: int,
        d_k: int,
        d_v: int,
        chunk_size: int,
        *,
        io_dtype: str,
        g_dtype: str | None = None,
        beta_dtype: str | None = None,
        has_initial_state: bool = False,
    ) -> None:
        fn = "GDNBwdWorkspace.validate"
        B, T, H, DK, DV, C, nc = _validate_gdn_dims(
            batch_size, seq_len, nheads, d_k, d_v, chunk_size, fn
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
        v_tiles = DV // 64
        sv_tiles = DV // 32

        specs: list[tuple[str, Any, tuple[int, ...], tuple[str, ...], int]] = [
            ("dh_states", self.dh_states, (B, nc, H, DK, DV), ("float32",), 8),
            ("du_corr", self.du_corr, (B, nc, H, C, DV), (io_norm,), 16),
            ("r_bar", self.r_bar, (B, nc, H, C, DV), (io_norm,), 16),
            ("dm_mat", self.dm_mat, (B, nc, H, C, C), ("float32",), 8),
            ("sa_mat", self.sa_mat, (B, nc, H, C, C), ("float32",), 8),
            ("dg_carry_part", self.dg_carry_part, (B, nc, H, sv_tiles), ("float32",), 4),
            ("dg_q_part", self.dg_q_part, (B, nc, H, k_tiles, C), ("float32",), 4),
            ("dbeta_u_part", self.dbeta_u_part, (B, nc, H, v_tiles, C), ("float32",), 4),
            ("dbeta_k_part", self.dbeta_k_part, (B, nc, H, k_tiles, C), ("float32",), 4),
            ("dg_kstate_part", self.dg_kstate_part, (B, nc, H, k_tiles, C), ("float32",), 4),
            ("dg_kneg_part", self.dg_kneg_part, (B, nc, H, k_tiles, C), ("float32",), 4),
            ("dq", self.dq, (B, T, H, DK), (io_norm,), 4),
            ("dk", self.dk, (B, T, H, DK), (io_norm,), 4),
            ("dv", self.dv, (B, T, H, DV), (io_norm,), 4),
            ("dg", self.dg, (B, T, H), want_g_dts, 2),
            ("dbeta", self.dbeta, (B, T, H), want_b_dts, 2),
        ]
        if has_initial_state:
            if self.dinitial_state is None:
                raise ValueError(
                    f"{fn}: bwd_workspace.dinitial_state is required when initial_state is provided"
                )
            specs.append(("dinitial_state", self.dinitial_state, (B, H, DK, DV), ("float32",), 8))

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
            f"GDNBwdWorkspace(B={self.batch_size}, T={self.seq_len}, H={self.nheads}, "
            f"d_k={self.d_k}, d_v={self.d_v}, C={self.chunk_size}, io_dtype={self.io_dtype}, "
            f"g_dtype={self.g_dtype}, beta_dtype={self.beta_dtype}, vram={mib:.2f} MiB)"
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


def _resolve_gdn_fwd_intermediates_launchers(
    eff_target: str,
    C: int,
    DK: int,
    DV: int,
    io_dt: str,
    g_dt: str,
    b_dt: str,
    has_doc: bool,
    use_pdl: bool,
    bv_tile: int = 32,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    return (
        _get_chunk_cumsum_launcher(eff_target, C, 1, g_dt, b_dt, has_doc, has_doc, use_pdl),
        _get_chunk_a_launcher(eff_target, C, DK, 1, io_dt, has_doc, has_doc, use_pdl),
        _get_tri_inv_launcher(eff_target, C, use_pdl),
        _get_chunk_tx_launcher(eff_target, C, DK, "w", 1, io_dt, has_doc, has_doc, use_pdl),
        _get_chunk_tx_launcher(eff_target, C, DV, "u", 1, io_dt, has_doc, has_doc, use_pdl),
        _get_state_rec_launcher(eff_target, C, DK, DV, 1, io_dt, has_doc, has_doc, use_pdl, bv_tile=bv_tile),
    )


def _launch_gdn_fwd_intermediates(
    *,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    initial_state: Any,
    final_state: Any,
    doc_id: Any,
    workspace: GDNWorkspace,
    B: int,
    T: int,
    H: int,
    DK: int,
    DV: int,
    C: int,
    nchunks: int,
    io_dt: str,
    g_dt: str,
    b_dt: str,
    eff_target: str,
    stream_h: int,
    use_pdl: bool,
    bv_tile: int | None = None,
    launchers: tuple[Any, Any, Any, Any, Any, Any] | None = None,
) -> None:
    has_doc = doc_id is not None
    eff_bv = (
        _select_state_rec_bv_tile(B, H, DV)
        if bv_tile is None
        else _validate_state_rec_bv_tile(bv_tile, "_launch_gdn_fwd_intermediates")
    )
    if launchers is None:
        launchers = _resolve_gdn_fwd_intermediates_launchers(
            eff_target, C, DK, DV, io_dt, g_dt, b_dt, has_doc, use_pdl, bv_tile=eff_bv
        )
    l_cumsum, l_chunk_a, l_tri_inv, l_tx_w, l_tx_u, l_state_rec = launchers
    doc_p = _ptr(doc_id)
    bch = B * nchunks * H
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
        H,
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
        H,
        H,
        1,
        nchunks,
        bch,
        keep_tensors=(k, workspace.g_cumsum, workspace.beta_eff, workspace.t_mat, doc_id),
    )

    # Stage 3: 16x16 block-triangular Schur FP32 T = (I + A)^-1 in-place in workspace.t_mat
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
        H,
        H,
        1,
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
        H,
        H,
        1,
        nchunks,
        bch * (DV // 64),
        keep_tensors=(workspace.t_mat, v, workspace.beta_eff, workspace.u_corr, doc_id),
    )

    # Stage 5: BV=16/32 FP32 register-resident state recurrence (updates u_corr in-place, writes h_states & final_state)
    l_state_rec.launch(
        stream_h,
        k_p,
        gcs_p,
        wmat_p,
        uc_p,
        hst_p,
        _ptr(initial_state),
        _ptr(final_state),
        doc_p,
        T,
        H,
        H,
        1,
        nchunks,
        B * H * (DV // eff_bv),
        keep_tensors=(
            k,
            workspace.g_cumsum,
            workspace.w_mat,
            workspace.u_corr,
            workspace.h_states,
            initial_state,
            final_state,
            doc_id,
        ),
    )


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Points (Forward, Backward, O(1) Decode)
# ---------------------------------------------------------------------------


def gated_deltanet_chunk_scan(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    initial_state: Any = None,
    doc_id: Any = None,
    chunk_size: int = 64,
    scale: float | None = None,
    return_final_state: bool = False,
    out: Any = None,
    final_state: Any = None,
    workspace: GDNWorkspace | None = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Run Blackwell Layer-2 CuTe-AOT chunkwise Gated DeltaNet forward scan.

    Arguments:
      - ``q``, ``k``: ``[B, T, H, d_k]`` (``bfloat16`` or ``float16``) contiguous CUDA tensors, ``d_k in {64, 128}``.
      - ``v``: ``[B, T, H, d_v]`` matching ``q.dtype``, ``d_v in {64, 128}``.
      - ``g``, ``beta``: ``[B, T, H]`` (``float32``, ``bfloat16``, or ``float16``) log-decay and learning rate.
      - ``initial_state``: optional ``float32[B, H, d_k, d_v]`` entering state.
      - ``doc_id``: optional ``int32[B, T]`` packed document IDs (``< 0`` padding, boundary resets).
      - ``chunk_size``: ``32`` or ``64`` (default ``64``).
      - ``scale``: query scale (default ``d_k ** -0.5``).
      - ``return_final_state``: if ``True`` (or ``final_state`` provided), returns ``(out, final_state)``.
      - ``out``, ``final_state``, ``workspace``: optional pre-allocated buffers for 0-alloc ``CUDAGraph`` capture.
    """
    fn = "gated_deltanet_chunk_scan"
    if len(q.shape) != 4:
        raise ValueError(f"{fn}: q must be 4-D [B, T, H, d_k], got {tuple(q.shape)}")
    B, T, H, DK = (int(v_) for v_ in q.shape)
    if tuple(int(v_) for v_ in k.shape) != (B, T, H, DK):
        raise ValueError(f"{fn}: k shape {tuple(k.shape)} != expected {(B, T, H, DK)}")
    if len(v.shape) != 4 or tuple(int(v_) for v_ in v.shape[:3]) != (B, T, H):
        raise ValueError(f"{fn}: v must be 4-D [B, T, H, d_v], got {tuple(v.shape)}")
    DV = int(v.shape[3])
    if tuple(int(v_) for v_ in g.shape) != (B, T, H):
        raise ValueError(f"{fn}: g shape {tuple(g.shape)} != expected {(B, T, H)}")
    if tuple(int(v_) for v_ in beta.shape) != (B, T, H):
        raise ValueError(f"{fn}: beta shape {tuple(beta.shape)} != expected {(B, T, H)}")

    B, T, H, DK, DV, C, nchunks = _validate_gdn_dims(B, T, H, DK, DV, chunk_size, fn)
    s_val = _resolve_scale_f32(scale, DK, fn)

    io_dt = _check_cuda_tensor("q", q, _IO_DTYPES, fn)
    _check_cuda_tensor("k", k, (io_dt,), fn)
    _check_cuda_tensor("v", v, (io_dt,), fn)
    g_dt = _check_cuda_tensor("g", g, _FP32_OR_BF16, fn)
    b_dt = _check_cuda_tensor("beta", beta, _FP32_OR_BF16, fn)
    _check_ptr_align("q", q, 16, fn)
    _check_ptr_align("k", k, 16, fn)
    _check_ptr_align("v", v, 16, fn)

    read_inputs: list[tuple[str, Any]] = [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)]

    if initial_state is not None:
        if tuple(int(v_) for v_ in initial_state.shape) != (B, H, DK, DV):
            raise ValueError(
                f"{fn}: initial_state shape {tuple(initial_state.shape)} != expected {(B, H, DK, DV)}"
            )
        _check_cuda_tensor("initial_state", initial_state, ("float32",), fn)
        _check_ptr_align("initial_state", initial_state, 8, fn)
        read_inputs.append(("initial_state", initial_state))

    has_doc = doc_id is not None
    if has_doc:
        if tuple(int(v_) for v_ in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id shape {tuple(doc_id.shape)} != expected {(B, T)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        _check_ptr_align("doc_id", doc_id, 4, fn)
        read_inputs.append(("doc_id", doc_id))

    want_final = bool(return_final_state) or (final_state is not None)
    written: list[tuple[str, Any]] = []
    if out is not None:
        if tuple(int(v_) for v_ in out.shape) != (B, T, H, DV):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, T, H, DV)}")
        _check_cuda_tensor("out", out, (io_dt,), fn)
        _check_writable("out", out, fn)
        _check_ptr_align("out", out, 4, fn)
        written.append(("out", out))
    if final_state is not None:
        if tuple(int(v_) for v_ in final_state.shape) != (B, H, DK, DV):
            raise ValueError(
                f"{fn}: final_state shape {tuple(final_state.shape)} != expected {(B, H, DK, DV)}"
            )
        _check_cuda_tensor("final_state", final_state, ("float32",), fn)
        _check_writable("final_state", final_state, fn)
        _check_ptr_align("final_state", final_state, 8, fn)
        written.append(("final_state", final_state))
    if workspace is not None:
        if not isinstance(workspace, GDNWorkspace):
            raise TypeError(f"{fn}: workspace must be a GDNWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, H, DK, DV, C, io_dtype=io_dt)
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
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    stream_ref = _pick_stream_ref([*read_inputs, *written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if (out is None or (want_final and final_state is None) or workspace is None) and _capture.depth:
        raise CaptureError(
            f"{fn}: 'out', 'workspace' (and 'final_state' if requested) must be pre-allocated during CUDA Graph capture"
        )

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            out = alloc_like(stream_ref, (B, T, H, DV), dtype=io_dt)
        if want_final and final_state is None:
            final_state = alloc_like(stream_ref, (B, H, DK, DV), dtype="float32")
        if workspace is None:
            workspace = GDNWorkspace.allocate(
                B, T, H, DK, DV, chunk_size=C, io_dtype=io_dt, ref=stream_ref
            )

        # Resolve ALL stage launchers upfront before Stage 1 launches (atomic CaptureError on cold miss).
        rec_bv = _select_state_rec_bv_tile(B, H, DV)
        fwd_launchers = _resolve_gdn_fwd_intermediates_launchers(
            eff_target, C, DK, DV, io_dt, g_dt, b_dt, has_doc, use_pdl, bv_tile=rec_bv
        )
        l_out = _get_chunk_out_launcher(eff_target, C, DK, DV, 1, io_dt, has_doc, has_doc, use_pdl)

        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        _launch_gdn_fwd_intermediates(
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
            H=H,
            DK=DK,
            DV=DV,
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

        # Stage 6: Chunk output with on-the-fly M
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
            H,
            H,
            1,
            nchunks,
            B * nchunks * H * (DV // 64),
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
        return out, final_state
    return out


def gated_deltanet_chunk_scan_bwd(
    dout: Any,
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    *,
    initial_state: Any = None,
    dfinal_state: Any = None,
    doc_id: Any = None,
    chunk_size: int = 64,
    scale: float | None = None,
    workspace: GDNWorkspace | None = None,
    bwd_workspace: GDNBwdWorkspace | None = None,
    recompute_fwd: bool = True,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
) -> dict[str, Any]:
    """Run exact 0-bit deterministic Layer-2 CuTe-AOT analytic backward for ``gated_deltanet_chunk_scan``.

    Returns a dictionary ``{"dq", "dk", "dv", "dg", "dbeta", "dinitial_state"}``.
    When ``recompute_fwd=False``, reuses ``workspace`` populated by ``gated_deltanet_chunk_scan``
    without re-running Stages 1..5.
    """
    fn = "gated_deltanet_chunk_scan_bwd"
    if len(q.shape) != 4:
        raise ValueError(f"{fn}: q must be 4-D [B, T, H, d_k], got {tuple(q.shape)}")
    B, T, H, DK = (int(v_) for v_ in q.shape)
    if tuple(int(v_) for v_ in k.shape) != (B, T, H, DK):
        raise ValueError(f"{fn}: k shape {tuple(k.shape)} != expected {(B, T, H, DK)}")
    if len(v.shape) != 4 or tuple(int(v_) for v_ in v.shape[:3]) != (B, T, H):
        raise ValueError(f"{fn}: v must be 4-D [B, T, H, d_v], got {tuple(v.shape)}")
    DV = int(v.shape[3])
    if tuple(int(v_) for v_ in dout.shape) != (B, T, H, DV):
        raise ValueError(f"{fn}: dout shape {tuple(dout.shape)} != expected {(B, T, H, DV)}")
    if tuple(int(v_) for v_ in g.shape) != (B, T, H):
        raise ValueError(f"{fn}: g shape {tuple(g.shape)} != expected {(B, T, H)}")
    if tuple(int(v_) for v_ in beta.shape) != (B, T, H):
        raise ValueError(f"{fn}: beta shape {tuple(beta.shape)} != expected {(B, T, H)}")

    B, T, H, DK, DV, C, nchunks = _validate_gdn_dims(B, T, H, DK, DV, chunk_size, fn)
    s_val = _resolve_scale_f32(scale, DK, fn)

    io_dt = _check_cuda_tensor("q", q, _IO_DTYPES, fn)
    _check_cuda_tensor("k", k, (io_dt,), fn)
    _check_cuda_tensor("v", v, (io_dt,), fn)
    _check_cuda_tensor("dout", dout, (io_dt,), fn)
    g_dt = _check_cuda_tensor("g", g, _FP32_OR_BF16, fn)
    b_dt = _check_cuda_tensor("beta", beta, _FP32_OR_BF16, fn)
    _check_ptr_align("q", q, 16, fn)
    _check_ptr_align("k", k, 16, fn)
    _check_ptr_align("v", v, 16, fn)
    _check_ptr_align("dout", dout, 16, fn)

    if not recompute_fwd and workspace is None:
        raise ValueError(
            f"{fn}: recompute_fwd=False requires a pre-populated GDNWorkspace from gated_deltanet_chunk_scan"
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
        if tuple(int(v_) for v_ in initial_state.shape) != (B, H, DK, DV):
            raise ValueError(
                f"{fn}: initial_state shape {tuple(initial_state.shape)} != expected {(B, H, DK, DV)}"
            )
        _check_cuda_tensor("initial_state", initial_state, ("float32",), fn)
        _check_ptr_align("initial_state", initial_state, 8, fn)
        read_inputs.append(("initial_state", initial_state))

    if dfinal_state is not None:
        if tuple(int(v_) for v_ in dfinal_state.shape) != (B, H, DK, DV):
            raise ValueError(
                f"{fn}: dfinal_state shape {tuple(dfinal_state.shape)} != expected {(B, H, DK, DV)}"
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
        if not isinstance(workspace, GDNWorkspace):
            raise TypeError(f"{fn}: workspace must be a GDNWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, H, DK, DV, C, io_dtype=io_dt)
        ws_bufs.extend(workspace._named_buffers())

    bws_bufs: list[tuple[str, Any]] = []
    if bwd_workspace is not None:
        if not isinstance(bwd_workspace, GDNBwdWorkspace):
            raise TypeError(
                f"{fn}: bwd_workspace must be a GDNBwdWorkspace, got {type(bwd_workspace).__name__}"
            )
        bwd_workspace.validate(
            B, T, H, DK, DV, C, io_dtype=io_dt, has_initial_state=has_init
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
            workspace = GDNWorkspace.allocate(
                B, T, H, DK, DV, chunk_size=C, io_dtype=io_dt, ref=stream_ref
            )
        if bwd_workspace is None:
            bwd_workspace = GDNBwdWorkspace.allocate(
                B,
                T,
                H,
                DK,
                DV,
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
        rec_bv = _select_state_rec_bv_tile(B, H, DV)
        fwd_launchers = (
            _resolve_gdn_fwd_intermediates_launchers(
                eff_target, C, DK, DV, io_dt, g_dt, b_dt, has_doc, use_pdl, bv_tile=rec_bv
            )
            if recompute_fwd
            else None
        )
        l_b1 = _get_bwd_du_intra_launcher(eff_target, C, DK, DV, 1, io_dt, has_doc, has_doc, use_pdl)
        l_b2 = _get_bwd_state_rec_launcher(eff_target, C, DK, DV, 1, io_dt, has_doc, has_doc, use_pdl)
        l_b2b = _get_chunk_tx_launcher(eff_target, C, DV, "bwd_r", 1, io_dt, has_doc, has_doc, use_pdl)
        l_b3 = _get_bwd_dm_da_launcher(eff_target, C, DV, 1, io_dt, has_doc, has_doc, use_pdl)
        l_b4 = _get_bwd_dq_launcher(eff_target, C, DK, DV, 1, io_dt, has_doc, has_doc, use_pdl)
        l_b5 = _get_bwd_dk_launcher(eff_target, C, DK, DV, 1, io_dt, has_doc, has_doc, use_pdl)
        l_b6 = _get_bwd_dg_dbeta_launcher(eff_target, C, DK, DV, 1, dg_dt, db_dt, has_doc, has_doc, use_pdl)

        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        bch = B * nchunks * H
        doc_p = _ptr(doc_id)

        if recompute_fwd:
            _launch_gdn_fwd_intermediates(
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
                H=H,
                DK=DK,
                DV=DV,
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

        # B1: dU_corr_intra = M^T @ dO and dH_out_local = Q_tilde^T @ dO -> dh_states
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
            H,
            H,
            1,
            nchunks,
            bch * (DV // 64),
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
            H,
            H,
            1,
            nchunks,
            B * H * (DV // 32),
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

        # B2b: Single adjoint triangular solve R_bar = T^T @ dU_corr + fused dv + dbeta_u_part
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
            H,
            H,
            1,
            nchunks,
            bch * (DV // 64),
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
            H,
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

        # B4: dq + dg_q_part
        l_b4.launch(
            stream_h,
            q_p,
            k_p,
            do_p,
            gcs_p,
            hst_p,
            dm_p,
            _ptr(bwd_workspace.dq),
            _ptr(bwd_workspace.dg_q_part),
            doc_p,
            s_val,
            T,
            H,
            H,
            1,
            nchunks,
            bch * (DK // 64),
            keep_tensors=(
                q,
                k,
                dout,
                workspace.g_cumsum,
                workspace.h_states,
                bwd_workspace.dm_mat,
                bwd_workspace.dq,
                bwd_workspace.dg_q_part,
                doc_id,
            ),
        )

        # B5: dk + dbeta_k_part + dg_kstate_part + dg_kneg_part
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
            _ptr(bwd_workspace.dk),
            _ptr(bwd_workspace.dbeta_k_part),
            _ptr(bwd_workspace.dg_kstate_part),
            _ptr(bwd_workspace.dg_kneg_part),
            doc_p,
            T,
            H,
            H,
            1,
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
                bwd_workspace.dk,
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
            H,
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


def gated_deltanet_step(
    q: Any,
    k: Any,
    v: Any,
    g: Any,
    beta: Any,
    state: Any,
    *,
    scale: float | None = None,
    out: Any = None,
    target: str | None = None,
    stream: Any = None,
    pdl: bool = True,
):
    """Run O(1) single-token Gated DeltaNet decode (mutates FP32 ``state[B, H, d_k, d_v]`` IN-PLACE).

    Arguments:
      - ``q``, ``k``: ``[B, H, d_k]`` (``bfloat16`` or ``float16``), ``d_k in {64, 128}``.
      - ``v``: ``[B, H, d_v]`` matching ``q.dtype``, ``d_v in {64, 128}``.
      - ``g``, ``beta``: ``[B, H]`` (``float32``, ``bfloat16``, or ``float16``).
      - ``state``: ``float32[B, H, d_k, d_v]`` updated in-place.
      - ``scale``: query scale (default ``d_k ** -0.5``).
      - ``out``: optional pre-allocated ``[B, H, d_v]`` matching ``q.dtype`` (0 allocs -> ``CUDAGraph``-safe).
    """
    fn = "gated_deltanet_step"
    if len(q.shape) != 3:
        raise ValueError(f"{fn}: q must be 3-D [B, H, d_k], got {tuple(q.shape)}")
    B, H, DK = (int(v_) for v_ in q.shape)
    if B <= 0 or H <= 0:
        raise ValueError(f"{fn}: invalid q shape {tuple(q.shape)}")
    DK = _validate_gdn_dim(DK, "d_k", fn)
    if tuple(int(v_) for v_ in k.shape) != (B, H, DK):
        raise ValueError(f"{fn}: k shape {tuple(k.shape)} != expected {(B, H, DK)}")
    if len(v.shape) != 3 or tuple(int(v_) for v_ in v.shape[:2]) != (B, H):
        raise ValueError(f"{fn}: v must be 3-D [B, H, d_v], got {tuple(v.shape)}")
    DV = _validate_gdn_dim(int(v.shape[2]), "d_v", fn)
    if tuple(int(v_) for v_ in g.shape) != (B, H):
        raise ValueError(f"{fn}: g shape {tuple(g.shape)} != expected {(B, H)}")
    if tuple(int(v_) for v_ in beta.shape) != (B, H):
        raise ValueError(f"{fn}: beta shape {tuple(beta.shape)} != expected {(B, H)}")
    if tuple(int(v_) for v_ in state.shape) != (B, H, DK, DV):
        raise ValueError(f"{fn}: state shape {tuple(state.shape)} != expected {(B, H, DK, DV)}")
    _validate_grid_x(B * H, "step", fn)
    s_val = _resolve_scale_f32(scale, DK, fn)

    io_dt = _check_cuda_tensor("q", q, _IO_DTYPES, fn)
    _check_cuda_tensor("k", k, (io_dt,), fn)
    _check_cuda_tensor("v", v, (io_dt,), fn)
    g_dt = _check_cuda_tensor("g", g, _FP32_OR_BF16, fn)
    b_dt = _check_cuda_tensor("beta", beta, _FP32_OR_BF16, fn)
    _check_cuda_tensor("state", state, ("float32",), fn)
    _check_writable("state", state, fn)

    step_inputs: list[tuple[str, Any]] = [("q", q), ("k", k), ("v", v), ("g", g), ("beta", beta)]
    if out is not None:
        if tuple(int(v_) for v_ in out.shape) != (B, H, DV):
            raise ValueError(f"{fn}: out shape {tuple(out.shape)} != expected {(B, H, DV)}")
        _check_cuda_tensor("out", out, (io_dt,), fn)
        _check_writable("out", out, fn)

    dev_items: list[tuple[str, Any]] = [*step_inputs, ("state", state)]
    if out is not None:
        dev_items.append(("out", out))
    dev_idx = _check_same_cuda_device(dev_items, fn)
    _check_primary_cuda_device(dev_idx, fn)

    for nm, buf in step_inputs:
        if _ranges_overlap(state, buf):
            raise ValueError(f"{fn}: state must not alias or overlap {nm} in memory")
    if out is not None:
        if _ranges_overlap(state, out):
            raise ValueError(f"{fn}: state and out must not alias or overlap in memory")
        for nm, buf in step_inputs:
            if _ranges_overlap(out, buf):
                raise ValueError(f"{fn}: out must not alias or overlap {nm} in memory")

    stream_ref = _pick_stream_ref(dev_items)
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)
    use_pdl = bool(pdl) and supports_pdl(eff_target)

    if out is None and _capture.depth:
        raise CaptureError(f"{fn}: 'out' must be pre-allocated during CUDA Graph capture")

    with _allocation_stream(stream_ref, eff_stream) as foreign_ext:
        if out is None:
            out = alloc_like(stream_ref, (B, H, DV), dtype=io_dt)

        stream_h = resolve_stream_handle(ref=None, stream=eff_stream)
        _get_delta_step_launcher(eff_target, DK, DV, 1, io_dt, g_dt, b_dt, True, use_pdl).launch(
            stream_h,
            _ptr(q),
            _ptr(k),
            _ptr(v),
            _ptr(g),
            _ptr(beta),
            0,
            0,
            _ptr(state),
            _ptr(out),
            0,
            0,
            0,
            0,
            s_val,
            1.0,
            1e-5,
            H,
            H,
            1,
            B * H,
            keep_tensors=(q, k, v, g, beta, state, out),
        )
        _bump_version(state)
        _bump_version(out)
        _record_foreign_buffers((q, k, v, g, beta, state, out), foreign_ext)

    return out
