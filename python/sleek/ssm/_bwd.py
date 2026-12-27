# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell Mamba-2 SSD Unified CuTe-DSL (Layer-2 AOT) Analytic Backward Engine.

Implements exact reverse-mode analytic differentiation for ``mamba2_ssd_chunk_scan`` via Unified
CuTe DSL (Layer-2 AOT) with ``0 B`` local-memory stack spills, ``sleek_ptx.fence_lint`` compliance
across ``sm_120a``, ``sm_100f``, ``sm_103f``, and ``sm_107f``, 100% 0-bit determinism (zero float
atomics anywhere), and zero-allocation ``sleek.cuda.CUDAGraph`` capture and replay:

  - ``SSDBwdWorkspace``: pre-allocated backward intermediates and gradient output buffers
    enabling 0-allocation, 0-host-sync ``CUDAGraph`` capture and mutated-input replay.
  - ``mamba2_ssd_chunk_scan_bwd(...)``: exact analytic backward producing all 9 gradients
    (``dx``, ``ddt``, ``dA``, ``dB``, ``dC``, and optional ``dD``, ``dz``, ``ddt_bias``,
    ``dinitial_states``) with full support for arbitrary ``B >= 1``, arbitrary non-multiple
    ``T >= 1``, ``chunk_size in {32, 64}``, ``P in {32, 64, 128}``, ``N in {16, 32, 64, 128}``,
    ``H % G == 0``, FP32/BF16 ``dt``/``D``/``dt_bias``, numerically stable ``dt_softplus``,
    ``dt_limit`` (PyTorch clamp subgradient + NaN propagation), optional ``D``, optional ``z``,
    optional ``initial_states``, and optional ``dfinal_states``.
  - ``mamba2_ssd_bwd_reference_f64(...)``: independent pure-NumPy ``float64`` unchunked
    sequential reverse-mode oracle verified against central finite differences.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .. import _capture
from .._errors import CaptureError
from ..ptx import (
    alloc_like,
    resolve_target,
    supports_pdl,
)
from ._fwd import (
    _FP32_OR_BF16,
    _IO_DTYPES,
    SSDWorkspace,
    _allocation_stream,
    _bump_version,
    _check_cuda_tensor,
    _check_primary_cuda_device,
    _check_same_cuda_device,
    _check_writable,
    _dt_tag,
    _get_chunk_scan_out_runner,
    _get_ssd_runner,
    _io_tag,
    _launch_fwd_intermediates,
    _pick_stream_ref,
    _ptr_u64,
    _ranges_overlap,
    _record_foreign_stream,
    _require_int_dim,
    _resolve_consistent_stream,
    _SsdAotLauncher,
    _stream_handle,
    _validate_chunk_size,
    _validate_doc_id_np,
    _validate_dstate,
    _validate_dt_limit,
    _validate_f32_or_bf16,
    _validate_grid_x,
    _validate_headdim,
    _validate_io_dtype,
    _validate_ssd_dims,
    _validate_target,
)

__all__ = [
    "SSDBwdWorkspace",
    "mamba2_ssd_bwd_reference_f64",
    "mamba2_ssd_chunk_scan_bwd",
]


# ---------------------------------------------------------------------------
# 1. Layer-2 CuTe DSL AOT Spec Helpers (0 B spills)
# ---------------------------------------------------------------------------

_SSD_CUTE_BWD_MOD = "sleek.ssm._ssd_cute_bwd"
_SSD_CUTE_BWD_FILE = Path(__file__).with_name("_ssd_cute_bwd.py")


def _bwd_z_gate_spec(
    target: str,
    *,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_bwd_z_gate{io_tag}{doc_tag}{pdl_tag}"
    fk = {"has_doc_id": doc, "io_dtype": io_norm, "pdl": use_pdl}
    ckey = ("bwd_z_gate", tgt, doc, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _bwd_dh_local_spec(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_bwd_dh_local_q{Q}_p{P}_n{N}{io_tag}{doc_tag}{pdl_tag}"
    fk = {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_doc_id": doc,
        "io_dtype": io_norm,
        "pdl": use_pdl,
    }
    ckey = ("bwd_dh_local", tgt, Q, P, N, doc, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _bwd_state_passing_spec(
    target: str,
    *,
    has_doc_id: bool = False,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_bwd_state_passing_f32{doc_tag}{pdl_tag}"
    fk = {"has_doc_id": doc, "pdl": use_pdl}
    ckey = ("bwd_state_passing", tgt, doc, use_pdl)
    return tgt, export_name, fk, ckey


def _bwd_dcb_spec(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    P = _validate_headdim(headdim, fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_bwd_dcb_q{Q}_p{P}{io_tag}{doc_tag}{pdl_tag}"
    fk = {
        "chunk_size": Q,
        "headdim": P,
        "has_doc_id": doc,
        "io_dtype": io_norm,
        "pdl": use_pdl,
    }
    ckey = ("bwd_dcb", tgt, Q, P, doc, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _bwd_dx_spec(
    target: str,
    *,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_D: bool = False,
    d_dtype: str = "float32",
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    d_norm = _validate_f32_or_bf16(d_dtype, "d_dtype", fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    hd = bool(has_D)
    eff_d = d_norm if hd else "float32"
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    d_tag = f"_d{_dt_tag(eff_d)}" if hd else ""
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_bwd_dx_q{Q}_p{P}_n{N}{d_tag}{io_tag}{doc_tag}{pdl_tag}"
    fk = {
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_D": hd,
        "d_dtype": eff_d,
        "has_doc_id": doc,
        "io_dtype": io_norm,
        "pdl": use_pdl,
    }
    ckey = ("bwd_dx", tgt, Q, P, N, hd, eff_d, doc, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _bwd_dc_or_db_spec(
    target: str,
    *,
    is_db: bool,
    chunk_size: int = 64,
    headdim: int = 64,
    dstate: int = 64,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    P = _validate_headdim(headdim, fn_name)
    N = _validate_dstate(dstate, fn_name)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn_name)
    db_flag = bool(is_db)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    io_tag = _io_tag(io_norm)
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    tag = "db" if db_flag else "dc"
    export_name = f"sleek_ssd_bwd_{tag}_q{Q}_p{P}_n{N}{io_tag}{doc_tag}{pdl_tag}"
    fk = {
        "is_db": db_flag,
        "chunk_size": Q,
        "headdim": P,
        "dstate": N,
        "has_doc_id": doc,
        "io_dtype": io_norm,
        "pdl": use_pdl,
    }
    ckey = (f"bwd_{tag}", tgt, Q, P, N, doc, io_norm, use_pdl)
    return tgt, export_name, fk, ckey


def _bwd_ddt_dA_spec(
    target: str,
    *,
    chunk_size: int = 64,
    dt_dtype: str = "float32",
    has_dt_bias: bool = False,
    dt_bias_dtype: str = "float32",
    dt_softplus: bool = False,
    has_dt_limit: bool = False,
    n_tiles: int = 1,
    has_doc_id: bool = False,
    pdl: bool = True,
    fn_name: str = "ssd_aot_spec",
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    Q = _validate_chunk_size(chunk_size, fn_name)
    dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", fn_name)
    bias_norm = _validate_f32_or_bf16(dt_bias_dtype, "dt_bias_dtype", fn_name)
    nt = _require_int_dim(n_tiles, "n_tiles", fn_name)
    if nt not in (1, 2):
        raise ValueError(f"{fn_name}: n_tiles must be 1 or 2, got {n_tiles!r}")
    hb = bool(has_dt_bias)
    eff_bias = bias_norm if hb else "float32"
    sp = bool(dt_softplus)
    lim = bool(has_dt_limit)
    doc = bool(has_doc_id)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = f"_b{_dt_tag(eff_bias)}" if hb else ""
    sp_tag = "_sp" if sp else ""
    lim_tag = "_lim" if lim else ""
    doc_tag = "_doc" if doc else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_bwd_ddt_dA_q{Q}_{dt_norm}{b_tag}{sp_tag}{lim_tag}_nt{nt}{doc_tag}{pdl_tag}"
    fk = {
        "chunk_size": Q,
        "dt_dtype": dt_norm,
        "has_dt_bias": hb,
        "dt_bias_dtype": eff_bias,
        "dt_softplus": sp,
        "has_dt_limit": lim,
        "n_tiles": nt,
        "has_doc_id": doc,
        "pdl": use_pdl,
    }
    ckey = ("bwd_ddt_dA", tgt, Q, dt_norm, hb, eff_bias, sp, lim, nt, doc, use_pdl)
    return tgt, export_name, fk, ckey


def _bwd_reduce_head_spec(
    target: str,
    *,
    has_dt_bias: bool = False,
    has_D: bool = False,
    pdl: bool = True,
) -> tuple[str, str, dict[str, Any], tuple[Any, ...]]:
    tgt = _validate_target(target)
    hb = bool(has_dt_bias)
    hd = bool(has_D)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    b_tag = "_bias" if hb else ""
    d_tag = "_D" if hd else ""
    pdl_tag = "" if use_pdl else "_nopdl"
    export_name = f"sleek_ssd_bwd_reduce_head{b_tag}{d_tag}{pdl_tag}"
    fk = {"has_dt_bias": hb, "has_D": hd, "pdl": use_pdl}
    ckey = ("bwd_reduce_head", tgt, hb, hd, use_pdl)
    return tgt, export_name, fk, ckey


# ---------------------------------------------------------------------------
# 2. Cached Layer-2 CuTe AOT Runner Lookups
# ---------------------------------------------------------------------------


def _get_bwd_z_gate_runner(
    target: str, has_doc_id: bool = False, io_dtype: str = "bfloat16"
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_z_gate_spec(
        target, has_doc_id=has_doc_id, io_dtype=io_dtype, fn_name="_get_bwd_z_gate_runner"
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_z_gate_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_dh_local_runner(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_dh_local_spec(
        target,
        chunk_size=chunk_size,
        headdim=headdim,
        dstate=dstate,
        has_doc_id=has_doc_id,
        io_dtype=io_dtype,
        fn_name="_get_bwd_dh_local_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_dh_local_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_state_passing_runner(target: str, has_doc_id: bool = False) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_state_passing_spec(target, has_doc_id=has_doc_id)
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_state_passing_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_dcb_runner(
    target: str, chunk_size: int, headdim: int, has_doc_id: bool = False, io_dtype: str = "bfloat16"
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_dcb_spec(
        target,
        chunk_size=chunk_size,
        headdim=headdim,
        has_doc_id=has_doc_id,
        io_dtype=io_dtype,
        fn_name="_get_bwd_dcb_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_dcb_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_dx_runner(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_D: bool,
    d_dtype: str,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_dx_spec(
        target,
        chunk_size=chunk_size,
        headdim=headdim,
        dstate=dstate,
        has_D=has_D,
        d_dtype=d_dtype,
        has_doc_id=has_doc_id,
        io_dtype=io_dtype,
        fn_name="_get_bwd_dx_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_dx_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_dc_runner(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_dc_or_db_spec(
        target,
        is_db=False,
        chunk_size=chunk_size,
        headdim=headdim,
        dstate=dstate,
        has_doc_id=has_doc_id,
        io_dtype=io_dtype,
        fn_name="_get_bwd_dc_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_dc_or_db_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_db_runner(
    target: str,
    chunk_size: int,
    headdim: int,
    dstate: int,
    has_doc_id: bool = False,
    io_dtype: str = "bfloat16",
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_dc_or_db_spec(
        target,
        is_db=True,
        chunk_size=chunk_size,
        headdim=headdim,
        dstate=dstate,
        has_doc_id=has_doc_id,
        io_dtype=io_dtype,
        fn_name="_get_bwd_db_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_dc_or_db_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_ddt_dA_runner(
    target: str,
    chunk_size: int,
    dt_dtype: str,
    has_dt_bias: bool,
    dt_bias_dtype: str,
    dt_softplus: bool,
    has_dt_limit: bool,
    n_tiles: int,
    has_doc_id: bool = False,
) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_ddt_dA_spec(
        target,
        chunk_size=chunk_size,
        dt_dtype=dt_dtype,
        has_dt_bias=has_dt_bias,
        dt_bias_dtype=dt_bias_dtype,
        dt_softplus=dt_softplus,
        has_dt_limit=has_dt_limit,
        n_tiles=n_tiles,
        has_doc_id=has_doc_id,
        fn_name="_get_bwd_ddt_dA_runner",
    )
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_ddt_dA_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


def _get_bwd_reduce_head_runner(target: str, has_dt_bias: bool, has_D: bool) -> _SsdAotLauncher:
    tgt, export_name, fk, ckey = _bwd_reduce_head_spec(target, has_dt_bias=has_dt_bias, has_D=has_D)
    return _get_ssd_runner(
        ckey,
        _SSD_CUTE_BWD_MOD,
        "make_ssd_bwd_reduce_head_kernel",
        fk,
        target=tgt,
        export_name=export_name,
        mod_file=_SSD_CUTE_BWD_FILE,
    )


# ---------------------------------------------------------------------------
# 3. Pre-allocated CUDAGraph-Safe SSDBwdWorkspace
# ---------------------------------------------------------------------------


class SSDBwdWorkspace:
    """Pre-allocated intermediate and output-gradient workspace for 0-alloc ``mamba2_ssd_chunk_scan_bwd``.

    Holds all backward scratch buffers (``dstates``, ``dcb``, deterministic per-tile/per-chunk
    partials, and optional ``y_pre`` / ``dy_pre`` when ``has_z=True``) AND the gradient output
    buffers (``dx``, ``ddt``, ``dA``, ``dB``, ``dC``, ``ddt_bias``, ``dinitial_states``, and
    optional ``dD`` / ``dz``) so ``mamba2_ssd_chunk_scan_bwd(..., workspace=ws, bwd_workspace=bws)``
    executes with 0 dynamic allocations and 0 host syncs during ``CUDAGraph`` capture and replay.

    Note: when reusing a caller-supplied ``SSDBwdWorkspace`` across consecutive calls, the returned
    gradient dict references this workspace's gradient buffers in-place (enabling mutated-input
    ``CUDAGraph`` replay without reallocating).
    """

    def __init__(
        self,
        *,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        chunk_size: int,
        dt_dtype: str = "float32",
        io_dtype: str | None = None,
        has_D: bool = False,
        has_z: bool = False,
        dstates: Any,
        dcb: Any,
        ddA_sp_partials: Any,
        ddA_intra_0: Any,
        ddA_intra_1: Any,
        ddt_intra_0: Any,
        ddt_intra_1: Any,
        ddA_inter_partials: Any,
        ddt_state_partials: Any,
        dA_chunk_partials: Any,
        ddt_bias_chunk_partials: Any,
        dx: Any,
        ddt: Any,
        dA: Any,
        dB: Any,
        dC: Any,
        ddt_bias: Any,
        dinitial_states: Any = None,
        dD_partials: Any = None,
        dD: Any = None,
        y_pre: Any = None,
        dy_pre: Any = None,
        dz: Any = None,
    ) -> None:
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDBwdWorkspace"
        )
        dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", "SSDBwdWorkspace")
        if io_dtype is None:
            io_norm = _validate_io_dtype(dx, "dx", "SSDBwdWorkspace") if dx is not None else "bfloat16"
        else:
            io_norm = _validate_io_dtype(io_dtype, "io_dtype", "SSDBwdWorkspace")
        self.batch_size = B
        self.seq_len = T
        self.nheads = H
        self.ngroups = G
        self.headdim = P
        self.dstate = N
        self.chunk_size = Q
        self.nchunks = nchunks
        self.dt_dtype = dt_norm
        self.io_dtype = io_norm
        self.has_D = bool(has_D)
        self.has_z = bool(has_z)

        self.dstates = dstates
        self.dcb = dcb
        self.ddA_sp_partials = ddA_sp_partials
        self.ddA_intra_0 = ddA_intra_0
        self.ddA_intra_1 = ddA_intra_1
        self.ddt_intra_0 = ddt_intra_0
        self.ddt_intra_1 = ddt_intra_1
        self.ddA_inter_partials = ddA_inter_partials
        self.ddt_state_partials = ddt_state_partials
        self.dA_chunk_partials = dA_chunk_partials
        self.ddt_bias_chunk_partials = ddt_bias_chunk_partials

        self.dx = dx
        self.ddt = ddt
        self.dA = dA
        self.dB = dB
        self.dC = dC
        self.ddt_bias = ddt_bias
        self.dinitial_states = dinitial_states
        self.dD_partials = dD_partials
        self.dD = dD
        self.y_pre = y_pre
        self.dy_pre = dy_pre
        self.dz = dz

        self.validate(
            B,
            T,
            H,
            G,
            P,
            N,
            chunk_size=Q,
            dt_dtype=dt_norm,
            io_dtype=io_norm,
            has_D=self.has_D,
            has_z=self.has_z,
            has_initial_states=(dinitial_states is not None),
        )

    @classmethod
    def allocate(
        cls,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        has_D: bool = False,
        has_z: bool = False,
        chunk_size: int = 64,
        dt_dtype: str = "float32",
        io_dtype: str = "bfloat16",
        has_initial_states: bool = True,
        ref: Any = None,
    ) -> "SSDBwdWorkspace":
        """Allocate a fresh ``SSDBwdWorkspace`` matching ``ref``'s framework (or ``sleek.Tensor`` if ``ref=None``)."""
        if _capture.depth:
            raise CaptureError(
                "SSDBwdWorkspace.allocate: cannot allocate workspace buffers during CUDA Graph capture; "
                "pre-allocate SSDBwdWorkspace outside sleek.cuda.graph(...)"
            )
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, "SSDBwdWorkspace.allocate"
        )
        dt_norm = _validate_f32_or_bf16(dt_dtype, "dt_dtype", "SSDBwdWorkspace.allocate")
        io_norm = _validate_io_dtype(io_dtype, "io_dtype", "SSDBwdWorkspace.allocate")
        pn_blocks = (P * N) // 512
        n_tiles = N // min(N, 64)
        m_tiles = Q // 32
        p_tiles = P // min(P, 64)
        d_tiles = m_tiles * p_tiles

        if ref is None:
            from .._dtype import by_name as _dt_by_name
            from .._tensor import empty as _empty

            def _alloc(shape: tuple[int, ...], dt: str = "float32") -> Any:
                return _empty(shape, dtype=_dt_by_name(dt), device="cuda")
        else:
            if not getattr(ref, "is_cuda", False):
                raise TypeError("SSDBwdWorkspace.allocate: ref tensor must live on CUDA")
            ref_dev = _check_same_cuda_device([("ref", ref)], "SSDBwdWorkspace.allocate")
            _check_primary_cuda_device(ref_dev, "SSDBwdWorkspace.allocate")

            def _alloc(shape: tuple[int, ...], dt: str = "float32") -> Any:
                return alloc_like(ref, shape, dtype=dt)

        return cls(
            batch_size=B,
            seq_len=T,
            nheads=H,
            ngroups=G,
            headdim=P,
            dstate=N,
            chunk_size=Q,
            dt_dtype=dt_norm,
            io_dtype=io_norm,
            has_D=bool(has_D),
            has_z=bool(has_z),
            dstates=_alloc((B, nchunks, H, P, N), "float32"),
            dcb=_alloc((B, nchunks, G, Q, Q), "float32"),
            ddA_sp_partials=_alloc((B, nchunks, H, pn_blocks), "float32"),
            ddA_intra_0=_alloc((B, nchunks, H, Q), "float32"),
            ddA_intra_1=_alloc((B, nchunks, H, Q), "float32") if Q == 64 else None,
            ddt_intra_0=_alloc((B, nchunks, H, Q), "float32"),
            ddt_intra_1=_alloc((B, nchunks, H, 32), "float32") if Q == 64 else None,
            ddA_inter_partials=_alloc((B, nchunks, H, n_tiles, Q), "float32"),
            ddt_state_partials=_alloc((B, nchunks, H, n_tiles, Q), "float32"),
            dA_chunk_partials=_alloc((B, nchunks, H), "float32"),
            ddt_bias_chunk_partials=_alloc((B, nchunks, H), "float32"),
            dx=_alloc((B, T, H, P), io_norm),
            ddt=_alloc((B, T, H), dt_norm),
            dA=_alloc((H,), "float32"),
            dB=_alloc((B, T, G, N), io_norm),
            dC=_alloc((B, T, G, N), io_norm),
            ddt_bias=_alloc((H,), "float32"),
            dinitial_states=_alloc((B, H, P, N), "float32") if has_initial_states else None,
            dD_partials=_alloc((B, nchunks, H, d_tiles), "float32") if has_D else None,
            dD=_alloc((H,), "float32") if has_D else None,
            y_pre=_alloc((B, T, H, P), io_norm) if has_z else None,
            dy_pre=_alloc((B, T, H, P), io_norm) if has_z else None,
            dz=_alloc((B, T, H, P), io_norm) if has_z else None,
        )

    def _named_buffers(self) -> list[tuple[str, Any]]:
        fields = (
            ("dstates", self.dstates),
            ("dcb", self.dcb),
            ("ddA_sp_partials", self.ddA_sp_partials),
            ("ddA_intra_0", self.ddA_intra_0),
            ("ddA_intra_1", self.ddA_intra_1),
            ("ddt_intra_0", self.ddt_intra_0),
            ("ddt_intra_1", self.ddt_intra_1),
            ("ddA_inter_partials", self.ddA_inter_partials),
            ("ddt_state_partials", self.ddt_state_partials),
            ("dA_chunk_partials", self.dA_chunk_partials),
            ("ddt_bias_chunk_partials", self.ddt_bias_chunk_partials),
            ("dx", self.dx),
            ("ddt", self.ddt),
            ("dA", self.dA),
            ("dB", self.dB),
            ("dC", self.dC),
            ("ddt_bias", self.ddt_bias),
            ("dinitial_states", self.dinitial_states),
            ("dD_partials", self.dD_partials),
            ("dD", self.dD),
            ("y_pre", self.y_pre),
            ("dy_pre", self.dy_pre),
            ("dz", self.dz),
        )
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def _active_written_buffers(
        self,
        *,
        chunk_size: int,
        has_D: bool,
        has_z: bool,
        has_dt_bias: bool,
        has_initial_states: bool,
    ) -> list[tuple[str, Any]]:
        """Return the exact subset of workspace buffers mutated for a backward call with these flags."""
        fields: list[tuple[str, Any]] = [
            ("dstates", self.dstates),
            ("dcb", self.dcb),
            ("ddA_sp_partials", self.ddA_sp_partials),
            ("ddA_intra_0", self.ddA_intra_0),
            ("ddt_intra_0", self.ddt_intra_0),
            ("ddA_inter_partials", self.ddA_inter_partials),
            ("ddt_state_partials", self.ddt_state_partials),
            ("dA_chunk_partials", self.dA_chunk_partials),
            ("dx", self.dx),
            ("ddt", self.ddt),
            ("dA", self.dA),
            ("dB", self.dB),
            ("dC", self.dC),
        ]
        if chunk_size == 64:
            fields.extend([("ddA_intra_1", self.ddA_intra_1), ("ddt_intra_1", self.ddt_intra_1)])
        if has_dt_bias:
            fields.extend(
                [("ddt_bias_chunk_partials", self.ddt_bias_chunk_partials), ("ddt_bias", self.ddt_bias)]
            )
        if has_D:
            fields.extend([("dD_partials", self.dD_partials), ("dD", self.dD)])
        if has_z:
            fields.extend([("y_pre", self.y_pre), ("dy_pre", self.dy_pre), ("dz", self.dz)])
        if has_initial_states:
            fields.append(("dinitial_states", self.dinitial_states))
        return [(f"bwd_workspace.{n}", b) for n, b in fields if b is not None]

    def validate(
        self,
        batch_size: int,
        seq_len: int,
        nheads: int,
        ngroups: int,
        headdim: int,
        dstate: int,
        *,
        chunk_size: int = 64,
        dt_dtype: str | None = None,
        io_dtype: str | None = None,
        has_D: bool = False,
        has_z: bool = False,
        has_initial_states: bool = False,
    ) -> None:
        """Validate all backward workspace shapes, dtypes, CUDA residency, device, writability, aliasing, alignment."""
        fn = "SSDBwdWorkspace.validate"
        B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(
            batch_size, seq_len, nheads, ngroups, headdim, dstate, chunk_size, fn
        )
        pn_blocks = (P * N) // 512
        n_tiles = N // min(N, 64)
        d_tiles = (Q // 32) * (P // min(P, 64))
        want_dt_dts = (
            (_validate_f32_or_bf16(dt_dtype, "dt_dtype", fn),) if dt_dtype is not None else _FP32_OR_BF16
        )
        want_io_dts = (
            (_validate_io_dtype(io_dtype, "io_dtype", fn),)
            if io_dtype is not None
            else (self.io_dtype,)
        )

        required: list[tuple[str, Any, tuple[int, ...], tuple[str, ...], int]] = [
            ("dstates", self.dstates, (B, nchunks, H, P, N), ("float32",), 16),
            ("dcb", self.dcb, (B, nchunks, G, Q, Q), ("float32",), 8),
            ("ddA_sp_partials", self.ddA_sp_partials, (B, nchunks, H, pn_blocks), ("float32",), 4),
            ("ddA_intra_0", self.ddA_intra_0, (B, nchunks, H, Q), ("float32",), 4),
            ("ddt_intra_0", self.ddt_intra_0, (B, nchunks, H, Q), ("float32",), 4),
            ("ddA_inter_partials", self.ddA_inter_partials, (B, nchunks, H, n_tiles, Q), ("float32",), 4),
            ("ddt_state_partials", self.ddt_state_partials, (B, nchunks, H, n_tiles, Q), ("float32",), 4),
            ("dA_chunk_partials", self.dA_chunk_partials, (B, nchunks, H), ("float32",), 4),
            ("ddt_bias_chunk_partials", self.ddt_bias_chunk_partials, (B, nchunks, H), ("float32",), 4),
            ("dx", self.dx, (B, T, H, P), want_io_dts, 4),
            ("ddt", self.ddt, (B, T, H), want_dt_dts, 2),
            ("dA", self.dA, (H,), ("float32",), 4),
            ("dB", self.dB, (B, T, G, N), want_io_dts, 4),
            ("dC", self.dC, (B, T, G, N), want_io_dts, 4),
            ("ddt_bias", self.ddt_bias, (H,), ("float32",), 4),
        ]
        if Q == 64 or self.ddA_intra_1 is not None or self.ddt_intra_1 is not None:
            if Q == 64 and (self.ddA_intra_1 is None or self.ddt_intra_1 is None):
                raise ValueError(
                    f"{fn}: chunk_size=64 requires bwd_workspace.ddA_intra_1 and bwd_workspace.ddt_intra_1"
                )
            if self.ddA_intra_1 is not None:
                required.append(("ddA_intra_1", self.ddA_intra_1, (B, nchunks, H, Q), ("float32",), 4))
            if self.ddt_intra_1 is not None:
                required.append(("ddt_intra_1", self.ddt_intra_1, (B, nchunks, H, 32), ("float32",), 4))

        if has_D or self.dD is not None or self.dD_partials is not None:
            if has_D and (self.dD is None or self.dD_partials is None):
                raise ValueError(
                    f"{fn}: D was provided but bwd_workspace was allocated with has_D=False "
                    "(allocate SSDBwdWorkspace with has_D=True)"
                )
            if self.dD_partials is not None:
                required.append(("dD_partials", self.dD_partials, (B, nchunks, H, d_tiles), ("float32",), 4))
            if self.dD is not None:
                required.append(("dD", self.dD, (H,), ("float32",), 4))

        if has_z or self.y_pre is not None or self.dy_pre is not None or self.dz is not None:
            if has_z and (self.y_pre is None or self.dy_pre is None or self.dz is None):
                raise ValueError(
                    f"{fn}: z was provided but bwd_workspace was allocated with has_z=False "
                    "(allocate SSDBwdWorkspace with has_z=True)"
                )
            if self.y_pre is not None:
                required.append(("y_pre", self.y_pre, (B, T, H, P), want_io_dts, 4))
            if self.dy_pre is not None:
                required.append(("dy_pre", self.dy_pre, (B, T, H, P), want_io_dts, 4))
            if self.dz is not None:
                required.append(("dz", self.dz, (B, T, H, P), want_io_dts, 4))

        if has_initial_states or self.dinitial_states is not None:
            if has_initial_states and self.dinitial_states is None:
                raise ValueError(
                    f"{fn}: initial_states was provided but bwd_workspace.dinitial_states is None "
                    "(allocate SSDBwdWorkspace with has_initial_states=True)"
                )
            if self.dinitial_states is not None:
                required.append(("dinitial_states", self.dinitial_states, (B, H, P, N), ("float32",), 4))

        checked_items: list[tuple[str, Any]] = []
        for name, buf, want_shape, want_dts, align in required:
            if buf is None:
                raise ValueError(f"{fn}: bwd_workspace.{name} is None (expected shape {want_shape})")
            got_dt = _check_cuda_tensor(f"bwd_workspace.{name}", buf, want_dts, fn)
            _check_writable(f"bwd_workspace.{name}", buf, fn)
            got_shape = tuple(int(v) for v in buf.shape)
            if got_shape != want_shape:
                raise ValueError(
                    f"{fn}: bwd_workspace.{name} shape {got_shape} != expected {want_shape}"
                )
            req_align = max(align, 4) if got_dt == "float32" else align
            if (int(buf.data_ptr()) % req_align) != 0:
                raise ValueError(
                    f"{fn}: bwd_workspace.{name} pointer must be {req_align}-byte aligned"
                )
            checked_items.append((f"bwd_workspace.{name}", buf))

        ws_dev = _check_same_cuda_device(checked_items, fn)
        _check_primary_cuda_device(ws_dev, fn)
        for i in range(len(checked_items)):
            n1, b1 = checked_items[i]
            for j in range(i + 1, len(checked_items)):
                n2, b2 = checked_items[j]
                if _ranges_overlap(b1, b2):
                    raise ValueError(f"{fn}: {n1} and {n2} must not alias or overlap in memory")

    @property
    def nbytes(self) -> int:
        total = 0
        for _, buf in self._named_buffers():
            total += int(buf.numel()) * int(buf.element_size())
        return total

    def explain(self) -> str:
        mib = self.nbytes / float(1 << 20)
        return (
            f"SSDBwdWorkspace(B={self.batch_size}, T={self.seq_len}, nchunks={self.nchunks}, "
            f"H={self.nheads}, G={self.ngroups}, P={self.headdim}, N={self.dstate}, "
            f"Q={self.chunk_size}, dt={self.dt_dtype}, has_D={self.has_D}, has_z={self.has_z}, "
            f"vram={mib:.2f} MiB)"
        )

    def __repr__(self) -> str:
        return self.explain()


# ---------------------------------------------------------------------------
# 4. Public Runtime Entry Point (Exact Analytic Backward)
# ---------------------------------------------------------------------------


def mamba2_ssd_chunk_scan_bwd(
    dout: Any,
    x: Any,
    dt: Any,
    A: Any,
    B_ssm: Any,
    C_ssm: Any,
    *,
    chunk_size: int = 64,
    D: Any = None,
    z: Any = None,
    dt_bias: Any = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: Any = None,
    dfinal_states: Any = None,
    doc_id: Any = None,
    workspace: SSDWorkspace | None = None,
    bwd_workspace: SSDBwdWorkspace | None = None,
    recompute_fwd: bool = True,
    target: str | None = None,
    stream: Any = None,
) -> dict[str, Any]:
    """Run exact Layer-2 CuTe-AOT Blackwell Tensor-Core analytic backward for ``mamba2_ssd_chunk_scan``.

    Returns a dictionary with exact gradients:
      - ``"dx"``: ``[B, T, H, P]`` (``bfloat16``)
      - ``"ddt"``: ``[B, T, H]`` (matching ``dt.dtype``: ``float32`` or ``bfloat16``)
      - ``"dA"``: ``[H]`` (``float32``)
      - ``"dB"``: ``[B, T, G, N]`` (``bfloat16``, deterministic sum across ``H // G`` heads)
      - ``"dC"``: ``[B, T, G, N]`` (``bfloat16``, deterministic sum across ``H // G`` heads)
      - ``"dD"``: ``[H]`` (``float32`` if ``D is not None`` else ``None``)
      - ``"dz"``: ``[B, T, H, P]`` (``bfloat16`` if ``z is not None`` else ``None``)
      - ``"ddt_bias"``: ``[H]`` (``float32`` if ``dt_bias is not None`` else ``None``)
      - ``"dinitial_states"``: ``[B, H, P, N]`` (``float32`` if ``initial_states is not None`` else ``None``)

    When ``doc_id`` (``int32 [B, T]``) is supplied, enforces exact ``0.0`` cross-document gradient
    isolation and masks ``doc_id < 0`` padding tokens to ``0.0`` in all gradients.
    When ``recompute_fwd=False``, skips forward intermediate recomputation (Stages 1, 2, 3, 4a) and
    reads ``workspace`` directly (which must have been populated by the matching forward call).
    Provides 100% 0-bit determinism (zero float atomics) and 0-allocation ``CUDAGraph`` capture and
    mutated-input replay when both ``workspace`` and ``bwd_workspace`` are pre-allocated.
    """
    fn = "mamba2_ssd_chunk_scan_bwd"
    if len(x.shape) != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {tuple(x.shape)}")
    B, T, H, P = (int(v) for v in x.shape)
    if len(dout.shape) != 4 or tuple(int(v) for v in dout.shape) != (B, T, H, P):
        raise ValueError(f"{fn}: dout must have shape {(B, T, H, P)}, got {tuple(dout.shape)}")
    if len(dt.shape) != 3 or tuple(int(v) for v in dt.shape) != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {tuple(dt.shape)}")
    if len(A.shape) != 1 or int(A.shape[0]) != H:
        raise ValueError(f"{fn}: A must have shape ({H},), got {tuple(A.shape)}")
    if len(B_ssm.shape) != 4 or len(C_ssm.shape) != 4:
        raise ValueError(
            f"{fn}: B_ssm and C_ssm must be 4-D [B, T, G, N], got B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )
    Bb, Tb, G, N = (int(v) for v in B_ssm.shape)
    if (Bb, Tb) != (B, T) or tuple(int(v) for v in C_ssm.shape) != (B, T, G, N):
        raise ValueError(
            f"{fn}: B_ssm/C_ssm shape mismatch with x={(B, T, H, P)}: "
            f"B={tuple(B_ssm.shape)}, C={tuple(C_ssm.shape)}"
        )

    B, T, H, G, P, N, Q, nchunks = _validate_ssd_dims(B, T, H, G, P, N, chunk_size, fn)
    group_size = H // G
    pn = P * N
    if (pn % 512) != 0:
        raise ValueError(f"{fn}: P * N ({pn}) must be divisible by 512")
    pn_blocks = pn // 512
    p_tiles_cs = P // min(P, 64)
    n_tiles_cs = N // min(N, 64)
    cb_tiles = 1 if Q == 32 else 3
    m_tiles = Q // 32
    p_tiles = P // min(P, 64)
    n_tiles = N // min(N, 64)
    d_tiles = m_tiles * p_tiles

    grid_cumsum = B * nchunks * H
    grid_cstate = B * nchunks * H * p_tiles_cs * n_tiles_cs
    grid_spass = B * H * pn_blocks
    grid_cb = B * nchunks * G * cb_tiles
    grid_dx = B * nchunks * H * m_tiles * p_tiles
    grid_dbc = B * nchunks * G * m_tiles * n_tiles
    _validate_grid_x(grid_cumsum, "cumsum/ddt_dA", fn)
    _validate_grid_x(grid_cstate, "chunk_state/dh_local", fn)
    _validate_grid_x(grid_spass, "state_passing", fn)
    _validate_grid_x(grid_cb, "chunk_cb/dcb", fn)
    _validate_grid_x(grid_dx, "dx/y_pre", fn)
    _validate_grid_x(grid_dbc, "dB/dC", fn)
    _validate_grid_x(H, "reduce_head", fn)

    io_dt = _check_cuda_tensor("x", x, _IO_DTYPES, fn)
    _check_cuda_tensor("dout", dout, (io_dt,), fn)
    dt_dt = _check_cuda_tensor("dt", dt, _FP32_OR_BF16, fn)
    _check_cuda_tensor("A", A, ("float32",), fn)
    _check_cuda_tensor("B_ssm", B_ssm, (io_dt,), fn)
    _check_cuda_tensor("C_ssm", C_ssm, (io_dt,), fn)
    for nm, buf in (("dout", dout), ("x", x), ("B_ssm", B_ssm), ("C_ssm", C_ssm)):
        if (int(buf.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: {nm} pointer must be 4-byte aligned")

    dt_lo, dt_hi, has_dt_limit = _validate_dt_limit(dt_limit, fn)

    read_inputs: list[tuple[str, Any]] = [
        ("dout", dout),
        ("x", x),
        ("dt", dt),
        ("A", A),
        ("B_ssm", B_ssm),
        ("C_ssm", C_ssm),
    ]

    has_dt_bias = dt_bias is not None
    dt_bias_dt = "float32"
    if has_dt_bias:
        if len(dt_bias.shape) != 1 or int(dt_bias.shape[0]) != H:
            raise ValueError(f"{fn}: dt_bias must have shape ({H},), got {tuple(dt_bias.shape)}")
        dt_bias_dt = _check_cuda_tensor("dt_bias", dt_bias, _FP32_OR_BF16, fn)
        read_inputs.append(("dt_bias", dt_bias))

    has_D = D is not None
    d_dt = "float32"
    if has_D:
        if len(D.shape) != 1 or int(D.shape[0]) != H:
            raise ValueError(f"{fn}: D must have shape ({H},), got {tuple(D.shape)}")
        d_dt = _check_cuda_tensor("D", D, _FP32_OR_BF16, fn)
        read_inputs.append(("D", D))

    has_z = z is not None
    if has_z:
        if tuple(int(v) for v in z.shape) != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {tuple(z.shape)}")
        _check_cuda_tensor("z", z, (io_dt,), fn)
        if (int(z.data_ptr()) % 4) != 0:
            raise ValueError(f"{fn}: z pointer must be 4-byte aligned")
        npairs_z = (B * T * H * P) // 2
        grid_z = (npairs_z + 255) // 256
        _validate_grid_x(grid_z, "z_gate", fn)
        read_inputs.append(("z", z))
    else:
        npairs_z = 0
        grid_z = 0

    has_init = initial_states is not None
    if has_init:
        if tuple(int(v) for v in initial_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: initial_states must have shape {(B, H, P, N)}, got {tuple(initial_states.shape)}"
            )
        _check_cuda_tensor("initial_states", initial_states, ("float32",), fn)
        read_inputs.append(("initial_states", initial_states))

    has_dfinal = dfinal_states is not None
    if has_dfinal:
        if tuple(int(v) for v in dfinal_states.shape) != (B, H, P, N):
            raise ValueError(
                f"{fn}: dfinal_states must have shape {(B, H, P, N)}, got {tuple(dfinal_states.shape)}"
            )
        _check_cuda_tensor("dfinal_states", dfinal_states, ("float32",), fn)
        read_inputs.append(("dfinal_states", dfinal_states))

    has_doc_id = doc_id is not None
    if has_doc_id:
        if len(doc_id.shape) != 2 or tuple(int(v) for v in doc_id.shape) != (B, T):
            raise ValueError(f"{fn}: doc_id must have shape {(B, T)}, got {tuple(doc_id.shape)}")
        _check_cuda_tensor("doc_id", doc_id, ("int32",), fn)
        read_inputs.append(("doc_id", doc_id))

    recompute_fwd = bool(recompute_fwd)
    if not recompute_fwd and workspace is None:
        raise ValueError(
            f"{fn}: recompute_fwd=False requires a caller-provided workspace populated by the matching forward call"
        )

    provided_written: list[tuple[str, Any]] = []
    if workspace is not None:
        if not isinstance(workspace, SSDWorkspace):
            raise TypeError(f"{fn}: workspace must be an SSDWorkspace, got {type(workspace).__name__}")
        workspace.validate(B, T, H, G, P, N, chunk_size=Q)
        ws_items = [
            ("workspace.dt_eff", workspace.dt_eff),
            ("workspace.dA_cumsum", workspace.dA_cumsum),
            ("workspace.chunk_states", workspace.chunk_states),
            ("workspace.cb", workspace.cb),
        ]
        if recompute_fwd:
            provided_written.extend(ws_items)
        else:
            read_inputs.extend(ws_items)

    if bwd_workspace is not None:
        if not isinstance(bwd_workspace, SSDBwdWorkspace):
            raise TypeError(f"{fn}: bwd_workspace must be an SSDBwdWorkspace, got {type(bwd_workspace).__name__}")
        bwd_workspace.validate(
            B,
            T,
            H,
            G,
            P,
            N,
            chunk_size=Q,
            dt_dtype=dt_dt,
            io_dtype=io_dt,
            has_D=has_D,
            has_z=has_z,
            has_initial_states=has_init,
        )
        provided_written.extend(
            bwd_workspace._active_written_buffers(
                chunk_size=Q,
                has_D=has_D,
                has_z=has_z,
                has_dt_bias=has_dt_bias,
                has_initial_states=has_init,
            )
        )

    dev_idx = _check_same_cuda_device([*read_inputs, *provided_written], fn)
    _check_primary_cuda_device(dev_idx, fn)

    for i in range(len(provided_written)):
        wn1, wb1 = provided_written[i]
        for j in range(i + 1, len(provided_written)):
            wn2, wb2 = provided_written[j]
            if _ranges_overlap(wb1, wb2):
                raise ValueError(f"{fn}: {wn1} and {wn2} must not alias or overlap in memory")
        for rn, rb in read_inputs:
            if _ranges_overlap(wb1, rb):
                raise ValueError(f"{fn}: {wn1} must not alias or overlap {rn} in memory")

    alloc_ref = _pick_stream_ref(read_inputs)
    stream_ref = _pick_stream_ref([*read_inputs, *provided_written])
    eff_target = str(resolve_target(target))
    eff_stream = _resolve_consistent_stream(stream_ref, stream)

    need_ws = workspace is None
    need_bws = bwd_workspace is None
    if need_ws or need_bws:
        if _capture.depth:
            if need_ws:
                raise CaptureError(f"{fn}: 'workspace' must be pre-allocated during CUDA Graph capture")
            raise CaptureError(f"{fn}: 'bwd_workspace' must be pre-allocated during CUDA Graph capture")
        with _allocation_stream(alloc_ref, eff_stream) as foreign_ext:
            if need_ws:
                workspace = SSDWorkspace.allocate(B, T, H, G, P, N, chunk_size=Q, ref=alloc_ref)
                for ws_b in (workspace.dt_eff, workspace.dA_cumsum, workspace.chunk_states, workspace.cb):
                    _record_foreign_stream(ws_b, foreign_ext)
            if need_bws:
                bwd_workspace = SSDBwdWorkspace.allocate(
                    B,
                    T,
                    H,
                    G,
                    P,
                    N,
                    has_D=has_D,
                    has_z=has_z,
                    chunk_size=Q,
                    dt_dtype=dt_dt,
                    io_dtype=io_dt,
                    has_initial_states=has_init,
                    ref=alloc_ref,
                )
                for _, bws_b in bwd_workspace._named_buffers():
                    _record_foreign_stream(bws_b, foreign_ext)

    stream_h = _stream_handle(eff_stream)
    doc_u64 = _ptr_u64(doc_id) if has_doc_id else 0

    # Recompute forward intermediates into workspace (Stages 1, 2, 3, 4a) unless caller supplies
    # a forward-populated workspace with recompute_fwd=False.
    if recompute_fwd:
        _launch_fwd_intermediates(
            x=x,
            dt=dt,
            A=A,
            B_ssm=B_ssm,
            C_ssm=C_ssm,
            workspace=workspace,
            B=B,
            T=T,
            H=H,
            G=G,
            P=P,
            N=N,
            Q=Q,
            nchunks=nchunks,
            dt_dt=dt_dt,
            dt_bias=dt_bias,
            dt_bias_dt=dt_bias_dt,
            dt_softplus=bool(dt_softplus),
            dt_lo=dt_lo,
            dt_hi=dt_hi,
            has_dt_limit=has_dt_limit,
            initial_states=initial_states,
            doc_id=doc_id,
            final_states_out=None,
            eff_target=eff_target,
            eff_stream=eff_stream,
            io_dtype=io_dt,
        )

    # Stage B0: Optional SiLU gate backward (recompute y_pre via Stage 4b has_z=False + fused z_gate bwd)
    if has_z:
        r_ypre = _get_chunk_scan_out_runner(
            eff_target, Q, P, N, has_D, d_dt, False, has_doc_id, io_dtype=io_dt
        )
        r_ypre.launch(
            stream_h,
            _ptr_u64(x),
            _ptr_u64(C_ssm),
            _ptr_u64(workspace.dt_eff),
            _ptr_u64(workspace.dA_cumsum),
            _ptr_u64(workspace.chunk_states),
            _ptr_u64(workspace.cb),
            _ptr_u64(D) if has_D else 0,
            0,
            _ptr_u64(bwd_workspace.y_pre),
            doc_u64,
            int(T),
            int(H),
            int(G),
            int(group_size),
            int(nchunks),
            int(grid_dx),
            keep_tensors=(
                x,
                C_ssm,
                workspace.dt_eff,
                workspace.dA_cumsum,
                workspace.chunk_states,
                workspace.cb,
                D if has_D else None,
                bwd_workspace.y_pre,
                doc_id if has_doc_id else None,
            ),
        )
        r_zgate = _get_bwd_z_gate_runner(eff_target, has_doc_id, io_dtype=io_dt)
        r_zgate.launch(
            stream_h,
            _ptr_u64(dout),
            _ptr_u64(bwd_workspace.y_pre),
            _ptr_u64(z),
            _ptr_u64(bwd_workspace.dy_pre),
            _ptr_u64(bwd_workspace.dz),
            doc_u64,
            int(npairs_z),
            int((H * P) // 2),
            int(grid_z),
            keep_tensors=(
                dout,
                bwd_workspace.y_pre,
                z,
                bwd_workspace.dy_pre,
                bwd_workspace.dz,
                doc_id if has_doc_id else None,
            ),
        )
        dy_pre = bwd_workspace.dy_pre
    else:
        dy_pre = dout

    # Stage B1: Local inter-chunk state gradient dH_from_out -> bwd_workspace.dstates
    r_dh_loc = _get_bwd_dh_local_runner(eff_target, Q, P, N, has_doc_id, io_dtype=io_dt)
    r_dh_loc.launch(
        stream_h,
        _ptr_u64(dy_pre),
        _ptr_u64(C_ssm),
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(bwd_workspace.dstates),
        doc_u64,
        int(T),
        int(H),
        int(G),
        int(group_size),
        int(nchunks),
        int(grid_cstate),
        keep_tensors=(
            dy_pre,
            C_ssm,
            workspace.dA_cumsum,
            bwd_workspace.dstates,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage B2: Reverse inter-chunk state passing (in-place dstates -> dH_out, + dinitial_states + ddA_sp_partials)
    r_bwd_sp = _get_bwd_state_passing_runner(eff_target, has_doc_id)
    r_bwd_sp.launch(
        stream_h,
        _ptr_u64(bwd_workspace.dstates),
        _ptr_u64(workspace.chunk_states),
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(dfinal_states) if has_dfinal else 0,
        _ptr_u64(bwd_workspace.dinitial_states) if has_init else 0,
        _ptr_u64(bwd_workspace.ddA_sp_partials),
        doc_u64,
        int(nchunks),
        int(H),
        int(pn),
        int(Q),
        int(pn_blocks),
        int(T),
        int(grid_spass),
        keep_tensors=(
            bwd_workspace.dstates,
            workspace.chunk_states,
            workspace.dA_cumsum,
            dfinal_states if has_dfinal else None,
            bwd_workspace.dinitial_states if has_init else None,
            bwd_workspace.ddA_sp_partials,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage B3: Group-summed dCB_G + disjoint per-tile intra-chunk ddA & ddt partials
    r_dcb = _get_bwd_dcb_runner(eff_target, Q, P, has_doc_id, io_dtype=io_dt)
    r_dcb.launch(
        stream_h,
        _ptr_u64(dy_pre),
        _ptr_u64(x),
        _ptr_u64(workspace.dt_eff),
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(workspace.cb),
        _ptr_u64(bwd_workspace.dcb),
        _ptr_u64(bwd_workspace.ddA_intra_0),
        _ptr_u64(bwd_workspace.ddA_intra_1) if Q == 64 else 0,
        _ptr_u64(bwd_workspace.ddt_intra_0),
        _ptr_u64(bwd_workspace.ddt_intra_1) if Q == 64 else 0,
        doc_u64,
        int(T),
        int(H),
        int(G),
        int(group_size),
        int(nchunks),
        int(grid_cb),
        keep_tensors=(
            dy_pre,
            x,
            workspace.dt_eff,
            workspace.dA_cumsum,
            workspace.cb,
            bwd_workspace.dcb,
            bwd_workspace.ddA_intra_0,
            bwd_workspace.ddA_intra_1 if Q == 64 else None,
            bwd_workspace.ddt_intra_0,
            bwd_workspace.ddt_intra_1 if Q == 64 else None,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage B4: Fused dx + optional deterministic dD_partials
    r_dx = _get_bwd_dx_runner(eff_target, Q, P, N, has_D, d_dt, has_doc_id, io_dtype=io_dt)
    r_dx.launch(
        stream_h,
        _ptr_u64(dy_pre),
        _ptr_u64(B_ssm),
        _ptr_u64(workspace.dt_eff),
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(bwd_workspace.dstates),
        _ptr_u64(workspace.cb),
        _ptr_u64(D) if has_D else 0,
        _ptr_u64(x) if has_D else 0,
        _ptr_u64(bwd_workspace.dx),
        _ptr_u64(bwd_workspace.dD_partials) if has_D else 0,
        doc_u64,
        int(T),
        int(H),
        int(G),
        int(group_size),
        int(nchunks),
        int(grid_dx),
        keep_tensors=(
            dy_pre,
            B_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            bwd_workspace.dstates,
            workspace.cb,
            D if has_D else None,
            x if has_D else None,
            bwd_workspace.dx,
            bwd_workspace.dD_partials if has_D else None,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage B5a: Group-reduced dC + per-head ddA_inter_partials
    r_dc = _get_bwd_dc_runner(eff_target, Q, P, N, has_doc_id, io_dtype=io_dt)
    r_dc.launch(
        stream_h,
        _ptr_u64(dy_pre),
        _ptr_u64(B_ssm),
        _ptr_u64(C_ssm),
        0,
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(workspace.chunk_states),
        _ptr_u64(bwd_workspace.dcb),
        _ptr_u64(bwd_workspace.dC),
        _ptr_u64(bwd_workspace.ddA_inter_partials),
        doc_u64,
        int(T),
        int(H),
        int(G),
        int(group_size),
        int(nchunks),
        int(grid_dbc),
        keep_tensors=(
            dy_pre,
            B_ssm,
            C_ssm,
            workspace.dA_cumsum,
            workspace.chunk_states,
            bwd_workspace.dcb,
            bwd_workspace.dC,
            bwd_workspace.ddA_inter_partials,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage B5b: Group-reduced dB + per-head unscaled ddt_state_partials
    r_db = _get_bwd_db_runner(eff_target, Q, P, N, has_doc_id, io_dtype=io_dt)
    r_db.launch(
        stream_h,
        _ptr_u64(x),
        _ptr_u64(B_ssm),
        _ptr_u64(C_ssm),
        _ptr_u64(workspace.dt_eff),
        _ptr_u64(workspace.dA_cumsum),
        _ptr_u64(bwd_workspace.dstates),
        _ptr_u64(bwd_workspace.dcb),
        _ptr_u64(bwd_workspace.dB),
        _ptr_u64(bwd_workspace.ddt_state_partials),
        doc_u64,
        int(T),
        int(H),
        int(G),
        int(group_size),
        int(nchunks),
        int(grid_dbc),
        keep_tensors=(
            x,
            B_ssm,
            C_ssm,
            workspace.dt_eff,
            workspace.dA_cumsum,
            bwd_workspace.dstates,
            bwd_workspace.dcb,
            bwd_workspace.dB,
            bwd_workspace.ddt_state_partials,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage B6a: Reverse suffix sum -> ddt + chunk-level dA & ddt_bias partials
    r_ddt_dA = _get_bwd_ddt_dA_runner(
        eff_target, Q, dt_dt, has_dt_bias, dt_bias_dt, bool(dt_softplus), has_dt_limit, n_tiles, has_doc_id
    )
    r_ddt_dA.launch(
        stream_h,
        _ptr_u64(dt),
        _ptr_u64(A),
        _ptr_u64(dt_bias) if has_dt_bias else 0,
        _ptr_u64(workspace.dt_eff),
        _ptr_u64(bwd_workspace.ddA_sp_partials),
        _ptr_u64(bwd_workspace.ddA_intra_0),
        _ptr_u64(bwd_workspace.ddA_intra_1) if Q == 64 else 0,
        _ptr_u64(bwd_workspace.ddt_intra_0),
        _ptr_u64(bwd_workspace.ddt_intra_1) if Q == 64 else 0,
        _ptr_u64(bwd_workspace.ddA_inter_partials),
        _ptr_u64(bwd_workspace.ddt_state_partials),
        _ptr_u64(bwd_workspace.ddt),
        _ptr_u64(bwd_workspace.dA_chunk_partials),
        _ptr_u64(bwd_workspace.ddt_bias_chunk_partials) if has_dt_bias else 0,
        doc_u64,
        int(T),
        int(H),
        int(nchunks),
        int(pn_blocks),
        float(dt_lo),
        float(dt_hi),
        int(grid_cumsum),
        keep_tensors=(
            dt,
            A,
            dt_bias if has_dt_bias else None,
            workspace.dt_eff,
            bwd_workspace.ddA_sp_partials,
            bwd_workspace.ddA_intra_0,
            bwd_workspace.ddA_intra_1 if Q == 64 else None,
            bwd_workspace.ddt_intra_0,
            bwd_workspace.ddt_intra_1 if Q == 64 else None,
            bwd_workspace.ddA_inter_partials,
            bwd_workspace.ddt_state_partials,
            bwd_workspace.ddt,
            bwd_workspace.dA_chunk_partials,
            bwd_workspace.ddt_bias_chunk_partials if has_dt_bias else None,
            doc_id if has_doc_id else None,
        ),
    )

    # Stage B6b: Deterministic per-head reduction -> dA[H], optional ddt_bias[H], optional dD[H]
    r_red_h = _get_bwd_reduce_head_runner(eff_target, has_dt_bias, has_D)
    r_red_h.launch(
        stream_h,
        _ptr_u64(bwd_workspace.dA_chunk_partials),
        _ptr_u64(bwd_workspace.ddt_bias_chunk_partials) if has_dt_bias else 0,
        _ptr_u64(bwd_workspace.dD_partials) if has_D else 0,
        _ptr_u64(bwd_workspace.dA),
        _ptr_u64(bwd_workspace.ddt_bias) if has_dt_bias else 0,
        _ptr_u64(bwd_workspace.dD) if has_D else 0,
        int(H),
        int(B * nchunks),
        int(d_tiles),
        int(H),
        keep_tensors=(
            bwd_workspace.dA_chunk_partials,
            bwd_workspace.ddt_bias_chunk_partials if has_dt_bias else None,
            bwd_workspace.dD_partials if has_D else None,
            bwd_workspace.dA,
            bwd_workspace.ddt_bias if has_dt_bias else None,
            bwd_workspace.dD if has_D else None,
        ),
    )

    for _, buf in bwd_workspace._active_written_buffers(
        chunk_size=Q,
        has_D=has_D,
        has_z=has_z,
        has_dt_bias=has_dt_bias,
        has_initial_states=has_init,
    ):
        _bump_version(buf)

    return {
        "dx": bwd_workspace.dx,
        "ddt": bwd_workspace.ddt,
        "dA": bwd_workspace.dA,
        "dB": bwd_workspace.dB,
        "dC": bwd_workspace.dC,
        "dD": bwd_workspace.dD if has_D else None,
        "dz": bwd_workspace.dz if has_z else None,
        "ddt_bias": bwd_workspace.ddt_bias if has_dt_bias else None,
        "dinitial_states": bwd_workspace.dinitial_states if has_init else None,
    }


# ---------------------------------------------------------------------------
# 5. Independent Pure-NumPy Float64 Unchunked Sequential Backward Oracle
# ---------------------------------------------------------------------------


def _sigmoid_f64(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overflow-free, cancellation-free, NaN-preserving ``(sigmoid(x), 1 - sigmoid(x))`` in float64."""
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.exp(-np.abs(x))
        inv = 1.0 / (1.0 + e)
        p1 = inv
        p0 = e * inv
        ge0 = x >= 0.0
        sig = np.where(np.isnan(x), x, np.where(ge0, p1, p0))
        oms = np.where(np.isnan(x), x, np.where(ge0, p0, p1))
    return sig, oms


def mamba2_ssd_bwd_reference_f64(
    dout: np.ndarray,
    x: np.ndarray,
    dt: np.ndarray,
    A: np.ndarray,
    B_ssm: np.ndarray,
    C_ssm: np.ndarray,
    *,
    D: np.ndarray | None = None,
    z: np.ndarray | None = None,
    dt_bias: np.ndarray | None = None,
    dt_softplus: bool = False,
    dt_limit: tuple[float, float] = (0.0, float("inf")),
    initial_states: np.ndarray | None = None,
    dfinal_states: np.ndarray | None = None,
    doc_id: np.ndarray | None = None,
) -> dict[str, np.ndarray | None]:
    """Exact unchunked ``float64`` reverse-mode sequential recurrence backward oracle for Mamba-2 SSD.

    Differentiates the exact unchunked sequential recurrence without chunking and is independently
    verified against central finite differences across all 9 inputs, ``dfinal_states``, and
    optional ``doc_id`` packed-sequence document isolation (including ``doc_id < 0`` padding).
    """
    fn = "mamba2_ssd_bwd_reference_f64"
    dout_arr = np.asarray(dout, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    dt_arr = np.asarray(dt, dtype=np.float64)
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B_ssm, dtype=np.float64)
    C_arr = np.asarray(C_ssm, dtype=np.float64)

    if x_arr.ndim != 4:
        raise ValueError(f"{fn}: x must be 4-D [B, T, H, P], got {x_arr.shape}")
    B, T, H, P = x_arr.shape
    if dout_arr.shape != (B, T, H, P):
        raise ValueError(f"{fn}: dout must have shape {(B, T, H, P)}, got {dout_arr.shape}")
    if dt_arr.shape != (B, T, H):
        raise ValueError(f"{fn}: dt must have shape {(B, T, H)}, got {dt_arr.shape}")
    if A_arr.shape != (H,):
        raise ValueError(f"{fn}: A must have shape {(H,)}, got {A_arr.shape}")
    if B_arr.ndim != 4 or B_arr.shape[:2] != (B, T) or C_arr.shape != B_arr.shape:
        raise ValueError(f"{fn}: B_ssm/C_ssm shape mismatch: B={B_arr.shape}, C={C_arr.shape}")
    G, N = B_arr.shape[2], B_arr.shape[3]
    if B <= 0 or T <= 0 or H <= 0 or G <= 0 or P <= 0 or N <= 0 or (H % G) != 0:
        raise ValueError(
            f"{fn}: invalid dimensions B={B}, T={T}, H={H}, G={G}, P={P}, N={N} (H % G must be 0)"
        )
    doc_arr = _validate_doc_id_np(doc_id, B, T, fn)
    valid = (doc_arr >= 0) if doc_arr is not None else None

    u = dt_arr.copy()
    if valid is not None:
        u = np.where(valid[:, :, None], u, 0.0)
    if dt_bias is not None:
        bias_arr = np.asarray(dt_bias, dtype=np.float64)
        if bias_arr.shape != (H,):
            raise ValueError(f"{fn}: dt_bias must have shape {(H,)}, got {bias_arr.shape}")
        u = u + bias_arr[None, None, :]

    if dt_softplus:
        with np.errstate(over="ignore", invalid="ignore"):
            v = np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u)))
            v = np.where(np.isnan(u), u, v)
    else:
        v = u.copy()

    lo, hi, has_limit = _validate_dt_limit(dt_limit, fn)
    if has_limit:
        dt_eff = np.where(np.isnan(v), v, np.clip(v, lo, hi))
    else:
        dt_eff = v
    if valid is not None:
        dt_eff = np.where(valid[:, :, None], dt_eff, 0.0)

    if initial_states is None:
        init_arr = np.zeros((B, H, P, N), dtype=np.float64)
    else:
        init_arr = np.asarray(initial_states, dtype=np.float64).copy()
        if init_arr.shape != (B, H, P, N):
            raise ValueError(f"{fn}: initial_states must have shape {(B, H, P, N)}, got {init_arr.shape}")
        if valid is not None:
            init_arr = np.where(valid[:, 0, None, None, None], init_arr, 0.0)

    if dfinal_states is None:
        dstate = np.zeros((B, H, P, N), dtype=np.float64)
    else:
        dstate = np.asarray(dfinal_states, dtype=np.float64).copy()
        if dstate.shape != (B, H, P, N):
            raise ValueError(f"{fn}: dfinal_states must have shape {(B, H, P, N)}, got {dstate.shape}")
        if valid is not None:
            dstate = np.where(valid[:, -1, None, None, None], dstate, 0.0)

    D_arr = None
    if D is not None:
        D_arr = np.asarray(D, dtype=np.float64)
        if D_arr.shape != (H,):
            raise ValueError(f"{fn}: D must have shape {(H,)}, got {D_arr.shape}")

    z_arr = None
    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.shape != (B, T, H, P):
            raise ValueError(f"{fn}: z must have shape {(B, T, H, P)}, got {z_arr.shape}")

    group_size = H // G
    B_exp = np.repeat(B_arr, group_size, axis=2)  # [B, T, H, N]
    C_exp = np.repeat(C_arr, group_size, axis=2)  # [B, T, H, N]

    # Forward tape: states_in[t] = post-reset state entering step t; states_out[t] = state after step t
    states_in = np.empty((T, B, H, P, N), dtype=np.float64)
    states_out = np.empty((T, B, H, P, N), dtype=np.float64)
    decays = np.empty((T, B, H), dtype=np.float64)
    carries = np.ones((T, B), dtype=np.bool_)
    y_pre = np.empty((B, T, H, P), dtype=np.float64)
    state = init_arr
    for t in range(T):
        dt_t = dt_eff[:, t, :]
        if doc_arr is not None and valid is not None:
            v_t = valid[:, t]
            carry_t = v_t if t == 0 else (v_t & (doc_arr[:, t] == doc_arr[:, t - 1]))
            carries[t] = carry_t
            st_in = np.where(carry_t[:, None, None, None], state, 0.0)
            dA_t = np.where(carry_t[:, None], dt_t * A_arr[None, :], 0.0)
            with np.errstate(over="ignore", invalid="ignore"):
                dec = np.exp(dA_t)
            x_t = np.where(v_t[:, None, None], x_arr[:, t, :, :], 0.0)
            B_t = np.where(v_t[:, None, None], B_exp[:, t, :, :], 0.0)
            C_t = np.where(v_t[:, None, None], C_exp[:, t, :, :], 0.0)
            dtx = dt_t[:, :, None] * x_t
            st_next = dec[:, :, None, None] * st_in + dtx[:, :, :, None] * B_t[:, :, None, :]
            st_next = np.where(v_t[:, None, None, None], st_next, 0.0)
            y_pre[:, t, :, :] = np.where(
                v_t[:, None, None],
                np.einsum("bhpn,bhn->bhp", st_next, C_t),
                0.0,
            )
        else:
            st_in = state
            with np.errstate(over="ignore", invalid="ignore"):
                dec = np.exp(dt_t * A_arr[None, :])
            dtx = dt_t[:, :, None] * x_arr[:, t, :, :]
            st_next = dec[:, :, None, None] * st_in + dtx[:, :, :, None] * B_exp[:, t, :, None, :]
            y_pre[:, t, :, :] = np.einsum("bhpn,bhn->bhp", st_next, C_exp[:, t, :, :])
        states_in[t] = st_in
        states_out[t] = st_next
        decays[t] = dec
        state = st_next

    x_clean = np.where(valid[:, :, None, None], x_arr, 0.0) if valid is not None else x_arr
    if D_arr is not None:
        if valid is not None:
            y_pre = np.where(valid[:, :, None, None], y_pre + x_clean * D_arr[None, None, :, None], 0.0)
        else:
            y_pre = y_pre + x_arr * D_arr[None, None, :, None]

    dout_clean = np.where(valid[:, :, None, None], dout_arr, 0.0) if valid is not None else dout_arr

    # Backward through optional SiLU gate
    if z_arr is not None:
        z_clean = np.where(valid[:, :, None, None], z_arr, 0.0) if valid is not None else z_arr
        sig_z, oms_z = _sigmoid_f64(z_clean)
        with np.errstate(invalid="ignore"):
            silu_z = np.where(np.isneginf(z_clean), 0.0, z_clean * sig_z)
            z_clamped = np.where(np.isnan(z_clean), z_clean, np.clip(z_clean, -1000.0, 1000.0))
            dsilu_z = sig_z * (1.0 + z_clamped * oms_z)
        dy_pre = dout_clean * silu_z
        dz: np.ndarray | None = dout_clean * y_pre * dsilu_z
        if valid is not None:
            dy_pre = np.where(valid[:, :, None, None], dy_pre, 0.0)
            dz = np.where(valid[:, :, None, None], dz, 0.0)
    else:
        dy_pre = dout_clean
        dz = None

    # Backward through optional skip D
    if D_arr is not None:
        dD: np.ndarray | None = np.sum(dy_pre * x_clean, axis=(0, 1, 3))
        dx = dy_pre * D_arr[None, None, :, None]
        if valid is not None:
            dx = np.where(valid[:, :, None, None], dx, 0.0)
    else:
        dD = None
        dx = np.zeros_like(x_arr)

    # Reverse sequential recurrence
    dB_exp = np.empty((B, T, H, N), dtype=np.float64)
    dC_exp = np.empty((B, T, H, N), dtype=np.float64)
    ddt_eff = np.empty((B, T, H), dtype=np.float64)
    dA = np.zeros((H,), dtype=np.float64)

    for t in range(T - 1, -1, -1):
        dy_t = dy_pre[:, t, :, :]  # [B, H, P]
        st_next = states_out[t]
        st_prev = states_in[t]
        dt_t = dt_eff[:, t, :]
        dec = decays[t]

        if doc_arr is not None and valid is not None:
            v_t = valid[:, t]
            carry_t = carries[t]
            dstate = np.where(v_t[:, None, None, None], dstate, 0.0)
            x_t = np.where(v_t[:, None, None], x_arr[:, t, :, :], 0.0)
            B_t = np.where(v_t[:, None, None], B_exp[:, t, :, :], 0.0)
            C_t = np.where(v_t[:, None, None], C_exp[:, t, :, :], 0.0)
            dC_exp[:, t, :, :] = np.where(v_t[:, None, None], np.einsum("bhp,bhpn->bhn", dy_t, st_next), 0.0)
            dstate = dstate + dy_t[:, :, :, None] * C_t[:, :, None, :]
            d_dec_prod = np.where(
                carry_t[:, None],
                np.sum(dstate * (dec[:, :, None, None] * st_prev), axis=(2, 3)),
                0.0,
            )
            dA += np.sum(d_dec_prod * dt_t, axis=0)
            xB_dot = np.where(v_t[:, None], np.einsum("bhpn,bhp,bhn->bh", dstate, x_t, B_t), 0.0)
            ddt_eff[:, t, :] = np.where(v_t[:, None], d_dec_prod * A_arr[None, :] + xB_dot, 0.0)
            dx[:, t, :, :] += np.where(
                v_t[:, None, None],
                dt_t[:, :, None] * np.einsum("bhpn,bhn->bhp", dstate, B_t),
                0.0,
            )
            dB_exp[:, t, :, :] = np.where(
                v_t[:, None, None],
                dt_t[:, :, None] * np.einsum("bhpn,bhp->bhn", dstate, x_t),
                0.0,
            )
            dstate = np.where(carry_t[:, None, None, None], dstate * dec[:, :, None, None], 0.0)
        else:
            # y_ssm[t] = einsum("bhpn,bhn->bhp", st_next, C_exp[t])
            dC_exp[:, t, :, :] = np.einsum("bhp,bhpn->bhn", dy_t, st_next)
            dstate = dstate + dy_t[:, :, :, None] * C_exp[:, t, :, None, :]

            # st_next = dec * st_prev + dt_t * x[t] * B_exp[t]
            d_dec_prod = np.sum(dstate * (dec[:, :, None, None] * st_prev), axis=(2, 3))
            dA += np.sum(d_dec_prod * dt_t, axis=0)
            xB_dot = np.einsum("bhpn,bhp,bhn->bh", dstate, x_arr[:, t, :, :], B_exp[:, t, :, :])
            ddt_eff[:, t, :] = d_dec_prod * A_arr[None, :] + xB_dot
            dx[:, t, :, :] += dt_t[:, :, None] * np.einsum("bhpn,bhn->bhp", dstate, B_exp[:, t, :, :])
            dB_exp[:, t, :, :] = dt_t[:, :, None] * np.einsum("bhpn,bhp->bhn", dstate, x_arr[:, t, :, :])
            dstate = dstate * dec[:, :, None, None]

    dinitial_states: np.ndarray | None = dstate if initial_states is not None else None
    dB = dB_exp.reshape(B, T, G, group_size, N).sum(axis=3)
    dC = dC_exp.reshape(B, T, G, group_size, N).sum(axis=3)

    # Backward through dt_limit, dt_softplus, dt_bias
    dv = ddt_eff
    if has_limit:
        in_range = (v >= lo) & (v <= hi)
        dv = np.where(np.isnan(v), v, np.where(in_range, dv, 0.0))
    if dt_softplus:
        sig_u, _ = _sigmoid_f64(u)
        du = dv * sig_u
    else:
        du = dv
    if valid is not None:
        du = np.where(valid[:, :, None], du, 0.0)

    ddt = du
    ddt_bias: np.ndarray | None = np.sum(du, axis=(0, 1)) if dt_bias is not None else None

    return {
        "dx": dx,
        "ddt": ddt,
        "dA": dA,
        "dB": dB,
        "dC": dC,
        "dD": dD,
        "dz": dz,
        "ddt_bias": ddt_bias,
        "dinitial_states": dinitial_states,
    }
