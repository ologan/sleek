# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Zero-PyTorch Blackwell State Space & Linear-Attention Primitives (Mamba-2 SSD, Gated DeltaNet, Gated DeltaProduct & Conv1d).

Exports Unified CuTe DSL (Layer-2 AOT) Blackwell SSM & sequence-convolution engines (``0 B``
spills, ``fence_lint`` / ``pdl_lint`` clean across ``sm_120a``, ``sm_100f``, ``sm_100a``,
``sm_103f``, and ``sm_107f``, 0-bit deterministic, 0-alloc ``CUDAGraph``):

  - Mamba-2 SSD Forward & Decode (``_fwd.py``): ``SSDWorkspace``, ``mamba2_ssd_chunk_scan``,
    ``mamba2_ssd_step``, and ``mamba2_ssd_reference_f64``.
  - Mamba-2 SSD Analytic Backward (``_bwd.py``): ``SSDBwdWorkspace``, ``mamba2_ssd_chunk_scan_bwd``,
    and ``mamba2_ssd_bwd_reference_f64``.
  - Gated DeltaNet Chunkwise Forward, Backward & O(1) Decode (``_gdn.py``): ``GDNWorkspace``,
    ``GDNBwdWorkspace``, ``gated_deltanet_chunk_scan``, ``gated_deltanet_chunk_scan_bwd``,
    ``gated_deltanet_step``, and ``gated_deltanet_*_reference_f64``.
  - Gated DeltaProduct (``n_h=1..4`` Householder) Chunkwise Forward, Backward & Fused O(1) Decode
    (``_gdp.py``): ``GDPWorkspace``, ``GDPBwdWorkspace``, ``gated_deltaproduct_chunk_scan``,
    ``gated_deltaproduct_chunk_scan_bwd``, ``gated_deltaproduct_step``,
    ``gated_deltaproduct_step_fused``, ``gated_deltaproduct_step_gated_norm``, ``gdp_gates``,
    ``pack_vkq``, and ``gated_deltaproduct_*_reference_f64``.
  - Causal Depthwise 1-D Conv & Strided Helpers (``_conv1d.py``): ``Conv1dBwdWorkspace``,
    ``causal_conv1d``, ``causal_conv1d_bwd``, ``causal_conv1d_step``,
    ``causal_conv1d_extract_state``, ``causal_conv1d_l2norm_step``, ``l2_normalize_strided``,
    ``copy_col_slice``, and ``causal_conv1d_*_reference_f64``.
  - Offline CuTe-AOT Precompilation & Spec Builders: ``list_ssm_aot_specs``,
    ``precompile_ssm_kernels``, ``conv1d_aot_spec``, ``ssd_aot_spec``, ``gdn_aot_spec``,
    ``gdp_aot_spec``, and ``state_compress_aot_spec``.
  - Symmetric INT8 Recurrent State Compression (``_state_compress.py``): ``pack_state_int8``
    and ``unpack_state_int8``.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .._aot import AotArtifact, precompile_cute_factories
from ..ptx import resolve_target, supports_pdl
from ._bwd import (
    _SSD_CUTE_BWD_FILE,
    _SSD_CUTE_BWD_MOD,
    SSDBwdWorkspace,
    _bwd_dc_or_db_spec,
    _bwd_dcb_spec,
    _bwd_ddt_dA_spec,
    _bwd_dh_local_spec,
    _bwd_dx_spec,
    _bwd_reduce_head_spec,
    _bwd_state_passing_spec,
    _bwd_z_gate_spec,
    mamba2_ssd_bwd_reference_f64,
    mamba2_ssd_chunk_scan_bwd,
)
from ._conv1d import (
    Conv1dBwdWorkspace,
    causal_conv1d,
    causal_conv1d_bwd,
    causal_conv1d_bwd_reference_f64,
    causal_conv1d_extract_state,
    causal_conv1d_l2norm_step,
    causal_conv1d_reference_f64,
    causal_conv1d_step,
    causal_conv1d_step_reference_f64,
    copy_col_slice,
    l2_normalize_strided,
)
from ._conv1d_aot import (
    _CUTE_MOD_FILE as _CONV1D_CUTE_FILE,
    _CUTE_MOD_NAME as _CONV1D_CUTE_MOD,
    _bwd_dw_aot_spec,
    _bwd_dx_aot_spec,
    _bwd_fused_aot_spec,
    _bwd_reduce_aot_spec,
    _copy_col_slice_aot_spec,
    _extract_state_aot_spec,
    _fwd_aot_spec,
    _l2_normalize_strided_aot_spec,
    _l2norm_step_aot_spec,
    _step_aot_spec,
)
from ._fwd import (
    _SSD_CUTE_FILE,
    _SSD_CUTE_MOD,
    SSDWorkspace,
    _chunk_cb_spec,
    _chunk_scan_out_spec,
    _chunk_state_spec,
    _cumsum_spec,
    _state_passing_spec,
    _step_spec,
    _validate_target,
    mamba2_ssd_chunk_scan,
    mamba2_ssd_reference_f64,
    mamba2_ssd_step,
)
from ._gdn import (
    GDNBwdWorkspace,
    GDNWorkspace,
    gated_deltanet_bwd_reference_f64,
    gated_deltanet_chunk_scan,
    gated_deltanet_chunk_scan_bwd,
    gated_deltanet_reference_f64,
    gated_deltanet_step,
    gated_deltanet_step_reference_f64,
)
from ._gdn_cute_common import (
    _bwd_dg_dbeta_aot_spec,
    _bwd_dk_aot_spec,
    _bwd_dm_da_aot_spec,
    _bwd_dq_aot_spec,
    _bwd_du_intra_aot_spec,
    _bwd_reduce_gqa_aot_spec,
    _bwd_state_rec_aot_spec,
    _chunk_a_aot_spec,
    _chunk_cumsum_aot_spec,
    _chunk_out_aot_spec,
    _chunk_tx_aot_spec,
    _delta_step_aot_spec,
    _gdp_gates_aot_spec,
    _pack_vkq_aot_spec,
    _state_rec_aot_spec,
    _tri_inv_aot_spec,
    _validate_chunk_size,
    _validate_f32_or_bf16,
    _validate_gdn_dim,
    _validate_gdp_dk,
    _validate_gdp_dv,
    _validate_gdp_nh_val,
    _validate_gdp_step_dk,
    _validate_gdp_step_dv,
    _validate_io_dtype,
    _validate_state_rec_bv_tile,
    _validate_step_state_dtype,
)
from ._gdp import (
    GDPBwdWorkspace,
    GDPWorkspace,
    gated_deltaproduct_bwd_reference_f64,
    gated_deltaproduct_chunk_scan,
    gated_deltaproduct_chunk_scan_bwd,
    gated_deltaproduct_reference_f64,
    gated_deltaproduct_step,
    gated_deltaproduct_step_fused,
    gated_deltaproduct_step_gated_norm,
    gated_deltaproduct_step_reference_f64,
    gdp_gates,
    pack_vkq,
)
from ._state_compress import (
    _pack_state_int8_aot_spec,
    _unpack_state_int8_aot_spec,
    pack_state_int8,
    unpack_state_int8,
)

# ---------------------------------------------------------------------------
# Public Layer-2 CuTe-AOT Spec Builders & Parallel Precompilation
# ---------------------------------------------------------------------------

_CONV1D_KINDS = (
    "fwd",
    "bwd_fused",
    "bwd_reduce",
    "bwd_dx",
    "bwd_dw",
    "step",
    "extract_state",
    "l2norm_step",
    "l2norm_strided",
    "copy_col_slice",
)

_SSD_KINDS = (
    "chunk_cumsum",
    "chunk_state",
    "state_passing",
    "chunk_cb",
    "chunk_scan_output",
    "step",
    "bwd_dh_local",
    "bwd_state_passing",
    "bwd_dx",
    "bwd_db",
    "bwd_dc",
    "bwd_dcb",
    "bwd_ddt_dA",
    "bwd_reduce_head",
    "bwd_z_gate",
)

_GDN_KINDS = (
    "chunk_cumsum",
    "chunk_a",
    "tri_inv",
    "chunk_tx",
    "state_recurrence",
    "chunk_output",
    "step",
    "bwd_du_intra",
    "bwd_state_recurrence",
    "bwd_dm_da",
    "bwd_dq",
    "bwd_dk",
    "bwd_dg_dbeta",
)

_GDP_KINDS = (
    "pack_vkq",
    "gates",
    "chunk_cumsum",
    "chunk_a",
    "tri_inv",
    "chunk_tx",
    "state_recurrence",
    "chunk_output",
    "step",
    "bwd_du_intra",
    "bwd_state_recurrence",
    "bwd_dm_da",
    "bwd_dq",
    "bwd_dk",
    "bwd_dg_dbeta",
    "bwd_reduce_gqa",
)

_VALID_SSM_FAMILIES = ("step", "ssd", "gdn", "gdp", "conv1d", "all")


def _build_factory_spec(
    mod_name: str,
    qualname: str,
    factory_kwargs: dict[str, Any],
    *,
    target: str,
    name: str,
    mod_file: str | Path,
    max_regs: int | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "mod_name": mod_name,
        "qualname": qualname,
        "factory_kwargs": factory_kwargs,
        "target": target,
        "name": name,
        "allow_spill": False,
        "mod_file": str(mod_file),
    }
    if max_regs is not None:
        spec["max_regs"] = int(max_regs)
    if cache_dir is not None:
        spec["cache_dir"] = str(cache_dir)
    return spec


def conv1d_aot_spec(
    kind: str,
    target: str,
    *,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a Layer-2 CuTe-AOT factory spec dict for a ``causal_conv1d`` / strided helper kernel.

    Supported ``kind`` values: ``"fwd"``, ``"bwd_fused"``, ``"bwd_reduce"``, ``"bwd_dx"``,
    ``"bwd_dw"``, ``"step"``, ``"extract_state"``, ``"l2norm_step"``, ``"l2norm_strided"``,
    ``"copy_col_slice"``.
    """
    dispatch = {
        "fwd": _fwd_aot_spec,
        "bwd_fused": _bwd_fused_aot_spec,
        "bwd_reduce": _bwd_reduce_aot_spec,
        "bwd_dx": _bwd_dx_aot_spec,
        "bwd_dw": _bwd_dw_aot_spec,
        "step": _step_aot_spec,
        "extract_state": _extract_state_aot_spec,
        "l2norm_step": _l2norm_step_aot_spec,
        "l2norm_strided": _l2_normalize_strided_aot_spec,
        "copy_col_slice": _copy_col_slice_aot_spec,
    }
    spec_fn = dispatch.get(kind)
    if spec_fn is None:
        raise ValueError(f"conv1d_aot_spec: unknown kind {kind!r}; expected one of {_CONV1D_KINDS}")
    for _internal_k in ("fn_name", "allow_f16"):
        if _internal_k in kwargs:
            raise TypeError(f"conv1d_aot_spec() got an unexpected keyword argument {_internal_k!r}")
    tgt, qual, kw, ename = spec_fn(target, **kwargs)
    return _build_factory_spec(
        _CONV1D_CUTE_MOD,
        qual,
        kw,
        target=tgt,
        name=ename,
        mod_file=_CONV1D_CUTE_FILE,
        cache_dir=cache_dir,
    )


def ssd_aot_spec(
    kind: str,
    target: str,
    *,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a Layer-2 CuTe-AOT factory spec dict for a Mamba-2 SSD fwd, step, or bwd kernel.

    Supported ``kind`` values: ``"chunk_cumsum"``, ``"chunk_state"``, ``"state_passing"``,
    ``"chunk_cb"``, ``"chunk_scan_output"``, ``"step"``, ``"bwd_dh_local"``,
    ``"bwd_state_passing"``, ``"bwd_dx"``, ``"bwd_db"``, ``"bwd_dc"``, ``"bwd_dcb"``,
    ``"bwd_ddt_dA"``, ``"bwd_reduce_head"``, ``"bwd_z_gate"``.
    """
    for _internal_k in ("fn_name", "is_db"):
        if _internal_k in kwargs:
            raise TypeError(f"ssd_aot_spec() got an unexpected keyword argument {_internal_k!r}")
    if kind == "chunk_cumsum":
        tgt, ename, fk, _ = _cumsum_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_MOD, _SSD_CUTE_FILE, "make_ssd_chunk_cumsum_kernel"
    elif kind == "chunk_state":
        tgt, ename, fk, _ = _chunk_state_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_MOD, _SSD_CUTE_FILE, "make_ssd_chunk_state_kernel"
    elif kind == "state_passing":
        tgt, ename, fk, _ = _state_passing_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_MOD, _SSD_CUTE_FILE, "make_ssd_state_passing_kernel"
    elif kind == "chunk_cb":
        tgt, ename, fk, _ = _chunk_cb_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_MOD, _SSD_CUTE_FILE, "make_ssd_chunk_cb_kernel"
    elif kind == "chunk_scan_output":
        tgt, ename, fk, _ = _chunk_scan_out_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_MOD, _SSD_CUTE_FILE, "make_ssd_chunk_scan_output_kernel"
    elif kind == "step":
        tgt, ename, fk, _ = _step_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_MOD, _SSD_CUTE_FILE, "make_ssd_step_kernel"
    elif kind == "bwd_z_gate":
        tgt, ename, fk, _ = _bwd_z_gate_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_z_gate_kernel"
    elif kind == "bwd_dh_local":
        tgt, ename, fk, _ = _bwd_dh_local_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_dh_local_kernel"
    elif kind == "bwd_state_passing":
        tgt, ename, fk, _ = _bwd_state_passing_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_state_passing_kernel"
    elif kind == "bwd_dcb":
        tgt, ename, fk, _ = _bwd_dcb_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_dcb_kernel"
    elif kind == "bwd_dx":
        tgt, ename, fk, _ = _bwd_dx_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_dx_kernel"
    elif kind == "bwd_dc":
        tgt, ename, fk, _ = _bwd_dc_or_db_spec(target, is_db=False, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_dc_or_db_kernel"
    elif kind == "bwd_db":
        tgt, ename, fk, _ = _bwd_dc_or_db_spec(target, is_db=True, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_dc_or_db_kernel"
    elif kind == "bwd_ddt_dA":
        tgt, ename, fk, _ = _bwd_ddt_dA_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_ddt_dA_kernel"
    elif kind == "bwd_reduce_head":
        tgt, ename, fk, _ = _bwd_reduce_head_spec(target, **kwargs)
        mod_name, mod_file, qual = _SSD_CUTE_BWD_MOD, _SSD_CUTE_BWD_FILE, "make_ssd_bwd_reduce_head_kernel"
    else:
        raise ValueError(f"ssd_aot_spec: unknown kind {kind!r}; expected one of {_SSD_KINDS}")
    return _build_factory_spec(
        mod_name,
        qual,
        fk,
        target=tgt,
        name=ename,
        mod_file=mod_file,
        cache_dir=cache_dir,
    )


def _gdn_spec_chunk_cumsum(
    target: str,
    *,
    chunk_size: int = 64,
    g_dtype: str = "float32",
    beta_dtype: str | None = None,
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('chunk_cumsum')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
    b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
    doc_f = bool(has_doc_id)
    return _chunk_cumsum_aot_spec(
        tgt, C=C, nh=1, g_dt=g_norm, b_dt=b_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_chunk_a(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('chunk_a')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _chunk_a_aot_spec(
        tgt, C=C, DK=DK, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_tri_inv(
    target: str,
    *,
    chunk_size: int = 64,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('tri_inv')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    return _tri_inv_aot_spec(tgt, C=C, pdl=bool(pdl), cache_dir=cache_dir)


def _gdn_spec_chunk_tx(
    target: str,
    *,
    chunk_size: int = 64,
    dim: int = 64,
    mode: str = "u",
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('chunk_tx')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    D = _validate_gdn_dim(dim, "dim", fn)
    if mode not in ("w", "u", "bwd_r"):
        raise ValueError(f"{fn}: mode must be 'w', 'u', or 'bwd_r', got {mode!r}")
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _chunk_tx_aot_spec(
        tgt, C=C, dim=D, mode=mode, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_state_rec(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    bv_tile: int = 32,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('state_recurrence')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    bv = _validate_state_rec_bv_tile(bv_tile, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _state_rec_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=1,
        io_dt=io_norm,
        has_doc_id=doc_f,
        pad_resets_state=doc_f,
        pdl=bool(pdl),
        bv_tile=bv,
        cache_dir=cache_dir,
    )


def _gdn_spec_chunk_output(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('chunk_output')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _chunk_out_aot_spec(
        tgt, C=C, DK=DK, DV=DV, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_step(
    target: str,
    *,
    d_k: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    g_dtype: str = "float32",
    beta_dtype: str | None = None,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('step')"
    tgt = _validate_target(target)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
    b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
    return _delta_step_aot_spec(
        tgt,
        DK=DK,
        DV=DV,
        nh=1,
        io_dt=io_norm,
        g_dt=g_norm,
        b_dt=b_norm,
        commit_state=True,
        fused_gates=False,
        gate_param_dt="float32",
        gated_norm=False,
        norm_before_gate=False,
        norm_w_dt="bfloat16",
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdn_spec_bwd_du_intra(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('bwd_du_intra')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _bwd_du_intra_aot_spec(
        tgt, C=C, DK=DK, DV=DV, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_bwd_state_rec(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('bwd_state_recurrence')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _bwd_state_rec_aot_spec(
        tgt, C=C, DK=DK, DV=DV, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_bwd_dm_da(
    target: str,
    *,
    chunk_size: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('bwd_dm_da')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _bwd_dm_da_aot_spec(
        tgt, C=C, DV=DV, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_bwd_dq(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('bwd_dq')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _bwd_dq_aot_spec(
        tgt, C=C, DK=DK, DV=DV, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_bwd_dk(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('bwd_dk')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    doc_f = bool(has_doc_id)
    return _bwd_dk_aot_spec(
        tgt, C=C, DK=DK, DV=DV, nh=1, io_dt=io_norm, has_doc_id=doc_f, pad_resets_state=doc_f, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdn_spec_bwd_dg_dbeta(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 64,
    g_dtype: str = "float32",
    beta_dtype: str | None = None,
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdn_aot_spec('bwd_dg_dbeta')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdn_dim(d_k, "d_k", fn)
    DV = _validate_gdn_dim(d_v, "d_v", fn)
    g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
    b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
    doc_f = bool(has_doc_id)
    return _bwd_dg_dbeta_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=1,
        g_dt=g_norm,
        b_dt=b_norm,
        has_doc_id=doc_f,
        pad_resets_state=doc_f,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def gdn_aot_spec(
    kind: str,
    target: str,
    *,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a Layer-2 CuTe-AOT factory spec dict for a Gated DeltaNet fwd, step, or bwd kernel.

    Preserves ``max_regs=(32 if C == 32 else 48)`` on ``"tri_inv"``, ``pad_resets_state=bool(has_doc_id)``,
    and ``supports_pdl(target)`` gating so offline AOT cache keys match runtime 1:1. For
    ``kind="state_recurrence"``, ``bv_tile`` defaults to ``32``; pass ``bv_tile=16`` when
    precompiling small-grid ``d_v >= 64`` shapes (``B * H * (d_v // 32) <= 128``).
    """
    dispatch = {
        "chunk_cumsum": _gdn_spec_chunk_cumsum,
        "chunk_a": _gdn_spec_chunk_a,
        "tri_inv": _gdn_spec_tri_inv,
        "chunk_tx": _gdn_spec_chunk_tx,
        "state_recurrence": _gdn_spec_state_rec,
        "chunk_output": _gdn_spec_chunk_output,
        "step": _gdn_spec_step,
        "bwd_du_intra": _gdn_spec_bwd_du_intra,
        "bwd_state_recurrence": _gdn_spec_bwd_state_rec,
        "bwd_dm_da": _gdn_spec_bwd_dm_da,
        "bwd_dq": _gdn_spec_bwd_dq,
        "bwd_dk": _gdn_spec_bwd_dk,
        "bwd_dg_dbeta": _gdn_spec_bwd_dg_dbeta,
    }
    fn = dispatch.get(kind)
    if fn is None:
        raise ValueError(f"gdn_aot_spec: unknown kind {kind!r}; expected one of {_GDN_KINDS}")
    return fn(target, cache_dir=cache_dir, **kwargs)


def _gdp_spec_pack_vkq(
    target: str,
    *,
    dtype: str = "bfloat16",
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('pack_vkq')"
    tgt = _validate_target(target)
    dt_norm = _validate_f32_or_bf16(dtype, "dtype", fn)
    return _pack_vkq_aot_spec(tgt, dt=dt_norm, pdl=bool(pdl), cache_dir=cache_dir)


def _gdp_spec_gates(
    target: str,
    *,
    io_dtype: str = "bfloat16",
    param_dtype: str | None = None,
    out_dtype: str = "float32",
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('gates')"
    tgt = _validate_target(target)
    in_norm = _validate_f32_or_bf16(io_dtype, "io_dtype", fn)
    p_norm = _validate_f32_or_bf16(in_norm if param_dtype is None else param_dtype, "param_dtype", fn)
    out_norm = _validate_f32_or_bf16(out_dtype, "out_dtype", fn)
    return _gdp_gates_aot_spec(tgt, in_dt=in_norm, param_dt=p_norm, out_dt=out_norm, pdl=bool(pdl), cache_dir=cache_dir)


def _gdp_spec_chunk_cumsum(
    target: str,
    *,
    chunk_size: int = 64,
    n_h: int = 3,
    g_dtype: str = "float32",
    beta_dtype: str | None = None,
    has_doc_id: bool = False,
    keep_start_gate: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('chunk_cumsum')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
    b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
    return _chunk_cumsum_aot_spec(
        tgt,
        C=C,
        nh=nh,
        g_dt=g_norm,
        b_dt=b_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        keep_start_gate=bool(keep_start_gate),
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_chunk_a(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('chunk_a')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _chunk_a_aot_spec(
        tgt, C=C, DK=DK, nh=nh, io_dt=io_norm, has_doc_id=bool(has_doc_id), pad_resets_state=False, pdl=bool(pdl), cache_dir=cache_dir
    )


def _gdp_spec_tri_inv(
    target: str,
    *,
    chunk_size: int = 64,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('tri_inv')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    return _tri_inv_aot_spec(tgt, C=C, pdl=bool(pdl), cache_dir=cache_dir)


def _gdp_spec_chunk_tx(
    target: str,
    *,
    chunk_size: int = 64,
    dim: int = 64,
    mode: str = "u",
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('chunk_tx')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    if mode not in ("w", "u", "bwd_r"):
        raise ValueError(f"{fn}: mode must be 'w', 'u', or 'bwd_r', got {mode!r}")
    D = _validate_gdp_dk(dim, "dim", fn) if mode == "w" else _validate_gdp_dv(dim, "dim", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _chunk_tx_aot_spec(
        tgt,
        C=C,
        dim=D,
        mode=mode,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_state_rec(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    has_slot_ids: bool = False,
    doc_state: bool = False,
    state_dtype: str = "float32",
    pdl: bool = True,
    bv_tile: int = 32,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('state_recurrence')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    bv = _validate_state_rec_bv_tile(bv_tile, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    st_norm = _validate_step_state_dtype(state_dtype, "state_dtype", fn)
    return _state_rec_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        bv_tile=bv,
        has_slot_ids=bool(has_slot_ids),
        doc_state=bool(doc_state),
        state_dtype=st_norm,
        cache_dir=cache_dir,
    )


def _gdp_spec_chunk_output(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('chunk_output')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _chunk_out_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_step(
    target: str,
    *,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    g_dtype: str | None = None,
    beta_dtype: str | None = None,
    commit_state: bool = True,
    fused_gates: bool = False,
    gate_param_dtype: str | None = None,
    gated_norm: bool = False,
    norm_before_gate: bool = False,
    norm_w_dtype: str | None = None,
    has_slot_ids: bool = False,
    state_dtype: str = "float32",
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('step')"
    tgt = _validate_target(target)
    DK = _validate_gdp_step_dk(d_k, "d_k", fn)
    DV = _validate_gdp_step_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    st_norm = _validate_step_state_dtype(state_dtype, "state_dtype", fn)
    commit_f = bool(commit_state)
    fused_f = bool(fused_gates)
    gnorm_f = bool(gated_norm)
    nbg_f = bool(norm_before_gate)
    slots_f = bool(has_slot_ids)
    if nbg_f and not gnorm_f:
        raise ValueError(f"{fn}: norm_before_gate=True requires gated_norm=True")
    default_g_dt = io_norm if fused_f else "float32"
    g_norm = _validate_f32_or_bf16(default_g_dt if g_dtype is None else g_dtype, "g_dtype", fn)
    b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
    gp_norm = _validate_f32_or_bf16(io_norm if gate_param_dtype is None else gate_param_dtype, "gate_param_dtype", fn)
    nw_norm = _validate_f32_or_bf16(io_norm if norm_w_dtype is None else norm_w_dtype, "norm_w_dtype", fn)
    return _delta_step_aot_spec(
        tgt,
        DK=DK,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        g_dt=g_norm,
        b_dt=b_norm,
        commit_state=commit_f,
        fused_gates=fused_f,
        gate_param_dt=gp_norm,
        gated_norm=gnorm_f,
        norm_before_gate=nbg_f,
        norm_w_dt=nw_norm,
        pdl=bool(pdl),
        has_slot_ids=slots_f,
        state_dtype=st_norm,
        cache_dir=cache_dir,
    )


def _gdp_spec_bwd_du_intra(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('bwd_du_intra')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _bwd_du_intra_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_bwd_state_rec(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('bwd_state_recurrence')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _bwd_state_rec_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_bwd_dm_da(
    target: str,
    *,
    chunk_size: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('bwd_dm_da')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _bwd_dm_da_aot_spec(
        tgt,
        C=C,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_bwd_dq(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('bwd_dq')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _bwd_dq_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_bwd_dk(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    io_dtype: str = "bfloat16",
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('bwd_dk')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _bwd_dk_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=nh,
        io_dt=io_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_bwd_dg_dbeta(
    target: str,
    *,
    chunk_size: int = 64,
    d_k: int = 64,
    d_v: int = 32,
    n_h: int = 3,
    g_dtype: str = "float32",
    beta_dtype: str | None = None,
    has_doc_id: bool = False,
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('bwd_dg_dbeta')"
    tgt = _validate_target(target)
    C = _validate_chunk_size(chunk_size, fn)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    DV = _validate_gdp_dv(d_v, "d_v", fn)
    nh = _validate_gdp_nh_val(n_h, fn)
    g_norm = _validate_f32_or_bf16(g_dtype, "g_dtype", fn)
    b_norm = _validate_f32_or_bf16(g_norm if beta_dtype is None else beta_dtype, "beta_dtype", fn)
    return _bwd_dg_dbeta_aot_spec(
        tgt,
        C=C,
        DK=DK,
        DV=DV,
        nh=nh,
        g_dt=g_norm,
        b_dt=b_norm,
        has_doc_id=bool(has_doc_id),
        pad_resets_state=False,
        pdl=bool(pdl),
        cache_dir=cache_dir,
    )


def _gdp_spec_bwd_reduce_gqa(
    target: str,
    *,
    d_k: int = 64,
    io_dtype: str = "bfloat16",
    pdl: bool = True,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    fn = "gdp_aot_spec('bwd_reduce_gqa')"
    tgt = _validate_target(target)
    DK = _validate_gdp_dk(d_k, "d_k", fn)
    io_norm = _validate_io_dtype(io_dtype, "io_dtype", fn)
    return _bwd_reduce_gqa_aot_spec(tgt, DK=DK, io_dt=io_norm, pdl=bool(pdl), cache_dir=cache_dir)


def gdp_aot_spec(
    kind: str,
    target: str,
    *,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a Layer-2 CuTe-AOT factory spec dict for a Gated DeltaProduct fwd, step, bwd, gates, or pack kernel.

    Preserves ``max_regs=(32 if C == 32 else 48)`` on ``"tri_inv"``, ``pad_resets_state=False``,
    and ``supports_pdl(target)`` gating so offline AOT cache keys match runtime 1:1. For
    ``kind="state_recurrence"``, ``bv_tile`` defaults to ``32``; pass ``bv_tile=16`` when
    precompiling small-grid ``d_v >= 64`` shapes (``B * H_v * (d_v // 32) <= 128``).
    """
    dispatch = {
        "pack_vkq": _gdp_spec_pack_vkq,
        "gates": _gdp_spec_gates,
        "chunk_cumsum": _gdp_spec_chunk_cumsum,
        "chunk_a": _gdp_spec_chunk_a,
        "tri_inv": _gdp_spec_tri_inv,
        "chunk_tx": _gdp_spec_chunk_tx,
        "state_recurrence": _gdp_spec_state_rec,
        "chunk_output": _gdp_spec_chunk_output,
        "step": _gdp_spec_step,
        "bwd_du_intra": _gdp_spec_bwd_du_intra,
        "bwd_state_recurrence": _gdp_spec_bwd_state_rec,
        "bwd_dm_da": _gdp_spec_bwd_dm_da,
        "bwd_dq": _gdp_spec_bwd_dq,
        "bwd_dk": _gdp_spec_bwd_dk,
        "bwd_dg_dbeta": _gdp_spec_bwd_dg_dbeta,
        "bwd_reduce_gqa": _gdp_spec_bwd_reduce_gqa,
    }
    fn = dispatch.get(kind)
    if fn is None:
        raise ValueError(f"gdp_aot_spec: unknown kind {kind!r}; expected one of {_GDP_KINDS}")
    return fn(target, cache_dir=cache_dir, **kwargs)


_STATE_COMPRESS_KINDS = ("pack_int8", "unpack_int8")


def state_compress_aot_spec(
    kind: str,
    target: str,
    *,
    cache_dir: str | Path | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a Layer-2 CuTe-AOT factory spec dict for ``pack_state_int8`` or ``unpack_state_int8``.

    Supported ``kind`` values: ``"pack_int8"``, ``"unpack_int8"``.
    """
    if kind == "pack_int8":
        return _pack_state_int8_aot_spec(target, cache_dir=cache_dir, **kwargs)
    if kind == "unpack_int8":
        return _unpack_state_int8_aot_spec(target, cache_dir=cache_dir, **kwargs)
    raise ValueError(
        f"state_compress_aot_spec: unknown kind {kind!r}; expected one of {_STATE_COMPRESS_KINDS}"
    )


def _step_family_specs(tgt: str, use_pdl: bool, cache_dir: str | Path | None) -> list[dict[str, Any]]:
    return [
        # Causal Conv1D decode step (commit & read-only)
        conv1d_aot_spec("step", tgt, kernel_size=4, dtype="bfloat16", silu=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("step", tgt, kernel_size=4, dtype="bfloat16", silu=True, commit_state=False, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("step", tgt, kernel_size=3, dtype="float32", has_bias=True, silu=True, has_reset=True, commit_state=False, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("step", tgt, kernel_size=2, dtype="float16", silu=False, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        # Post-prefill Conv1D tail-state extraction
        conv1d_aot_spec("extract_state", tgt, dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("extract_state", tgt, dtype="bfloat16", has_state_in=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("extract_state", tgt, dtype="float16", pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("extract_state", tgt, dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        # Fused batched Conv1D + warp-shuffle L2-norm step
        conv1d_aot_spec("l2norm_step", tgt, kernel_size=4, dk=64, silu=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_step", tgt, kernel_size=4, dk=32, silu=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_step", tgt, kernel_size=3, dk=64, silu=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_step", tgt, kernel_size=2, dk=32, silu=False, pdl=use_pdl, cache_dir=cache_dir),
        # Strided L2-norm (warp fast paths + general CTA fallback) & column-slice / VKQ pack
        conv1d_aot_spec("l2norm_strided", tgt, dtype="bfloat16", head_dim=None, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_strided", tgt, dtype="float32", head_dim=None, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_strided", tgt, dtype="bfloat16", head_dim=32, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_strided", tgt, dtype="bfloat16", head_dim=64, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_strided", tgt, dtype="bfloat16", head_dim=128, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_strided", tgt, dtype="float32", head_dim=256, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("copy_col_slice", tgt, dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("copy_col_slice", tgt, dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("pack_vkq", tgt, dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("pack_vkq", tgt, dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        # GDP gates
        gdp_aot_spec("gates", tgt, io_dtype="bfloat16", out_dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("gates", tgt, io_dtype="float16", out_dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("gates", tgt, io_dtype="float32", out_dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        # Unified GDP step: base, fused gates, and fused gates + gated norm across (d_k, d_v, n_h)
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=32, d_v=16, n_h=2, commit_state=False, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=128, d_v=128, n_h=4, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, fused_gates=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, fused_gates=True, commit_state=False, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=32, d_v=32, n_h=3, fused_gates=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=16, n_h=1, fused_gates=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=128, d_v=128, n_h=4, fused_gates=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=False, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, norm_before_gate=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=32, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=16, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=64, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=128, d_v=128, n_h=4, fused_gates=True, gated_norm=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=2, fused_gates=False, gated_norm=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        # Indirect slot_ids & BF16 state storage variants + symmetric INT8 state compression (scale_axis="v")
        conv1d_aot_spec("step", tgt, kernel_size=4, dtype="bfloat16", silu=True, commit_state=True, has_slot_ids=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_step", tgt, kernel_size=4, dk=64, silu=True, has_slot_ids=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, has_slot_ids=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, fused_gates=True, gated_norm=True, commit_state=True, has_slot_ids=True, state_dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
        _pack_state_int8_aot_spec(tgt, dtype="float32", scale_axis="v", pdl=use_pdl, cache_dir=cache_dir),
        _pack_state_int8_aot_spec(tgt, dtype="bfloat16", scale_axis="v", pdl=use_pdl, cache_dir=cache_dir),
        _unpack_state_int8_aot_spec(tgt, out_dtype="float32", scale_axis="v", pdl=use_pdl, cache_dir=cache_dir),
        _unpack_state_int8_aot_spec(tgt, out_dtype="bfloat16", scale_axis="v", pdl=use_pdl, cache_dir=cache_dir),
        _pack_state_int8_aot_spec(tgt, dtype="float32", scale_axis="v", has_slot_ids=True, pdl=use_pdl, cache_dir=cache_dir),
        _unpack_state_int8_aot_spec(tgt, out_dtype="float32", scale_axis="v", has_slot_ids=True, pdl=use_pdl, cache_dir=cache_dir),
    ]


def _conv1d_family_specs(tgt: str, use_pdl: bool, cache_dir: str | Path | None) -> list[dict[str, Any]]:
    return [
        conv1d_aot_spec("fwd", tgt, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, vec2=False, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("fwd", tgt, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, vec2=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("fwd", tgt, kernel_size=4, dtype="bfloat16", has_bias=False, silu=True, has_state_in=True, vec2=False, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("fwd", tgt, kernel_size=4, dtype="bfloat16", has_bias=False, silu=True, has_state_in=True, vec2=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("fwd", tgt, kernel_size=4, dtype="bfloat16", has_bias=False, silu=True, has_doc_id=True, has_state_in=True, vec2=False, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("fwd", tgt, kernel_size=4, dtype="bfloat16", has_bias=False, silu=True, has_doc_id=True, has_state_in=True, vec2=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("bwd_fused", tgt, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, vec2=False, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("bwd_fused", tgt, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, vec2=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("bwd_reduce", tgt, kernel_size=4, has_bias=True, dw_dtype="float32", dbias_dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("bwd_dx", tgt, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("bwd_dw", tgt, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("step", tgt, kernel_size=4, dtype="bfloat16", has_bias=True, silu=True, commit_state=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("extract_state", tgt, dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("extract_state", tgt, dtype="bfloat16", has_state_in=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("extract_state", tgt, dtype="bfloat16", has_doc_id=True, has_state_in=False, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("extract_state", tgt, dtype="bfloat16", has_doc_id=True, has_state_in=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_step", tgt, kernel_size=4, dk=64, silu=True, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_strided", tgt, dtype="bfloat16", head_dim=64, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("l2norm_strided", tgt, dtype="bfloat16", head_dim=None, pdl=use_pdl, cache_dir=cache_dir),
        conv1d_aot_spec("copy_col_slice", tgt, dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
    ]


def _ssd_family_specs(tgt: str, use_pdl: bool, cache_dir: str | Path | None) -> list[dict[str, Any]]:
    return [
        ssd_aot_spec("chunk_cumsum", tgt, chunk_size=64, dt_dtype="float32", has_dt_bias=True, dt_softplus=True, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("chunk_state", tgt, chunk_size=64, headdim=64, dstate=64, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("state_passing", tgt, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("chunk_cb", tgt, chunk_size=64, dstate=64, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("chunk_scan_output", tgt, chunk_size=64, headdim=64, dstate=64, has_D=True, has_z=True, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("step", tgt, headdim=64, dstate=64, has_dt_bias=True, dt_softplus=True, has_D=True, has_z=True, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_z_gate", tgt, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_dh_local", tgt, chunk_size=64, headdim=64, dstate=64, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_state_passing", tgt, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_dcb", tgt, chunk_size=64, headdim=64, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_dx", tgt, chunk_size=64, headdim=64, dstate=64, has_D=True, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_dc", tgt, chunk_size=64, headdim=64, dstate=64, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_db", tgt, chunk_size=64, headdim=64, dstate=64, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_ddt_dA", tgt, chunk_size=64, dt_dtype="float32", has_dt_bias=True, dt_softplus=True, n_tiles=1, pdl=use_pdl, cache_dir=cache_dir),
        ssd_aot_spec("bwd_reduce_head", tgt, has_dt_bias=True, has_D=True, pdl=use_pdl, cache_dir=cache_dir),
    ]


def _gdn_family_specs(tgt: str, use_pdl: bool, cache_dir: str | Path | None) -> list[dict[str, Any]]:
    return [
        gdn_aot_spec("chunk_cumsum", tgt, chunk_size=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("chunk_a", tgt, chunk_size=64, d_k=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("tri_inv", tgt, chunk_size=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("chunk_tx", tgt, chunk_size=64, dim=64, mode="w", pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("chunk_tx", tgt, chunk_size=64, dim=64, mode="u", pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("chunk_tx", tgt, chunk_size=64, dim=64, mode="bwd_r", pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=64, bv_tile=32, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=64, bv_tile=16, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("chunk_output", tgt, chunk_size=64, d_k=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("step", tgt, d_k=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("bwd_du_intra", tgt, chunk_size=64, d_k=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("bwd_state_recurrence", tgt, chunk_size=64, d_k=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("bwd_dm_da", tgt, chunk_size=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("bwd_dq", tgt, chunk_size=64, d_k=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("bwd_dk", tgt, chunk_size=64, d_k=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
        gdn_aot_spec("bwd_dg_dbeta", tgt, chunk_size=64, d_k=64, d_v=64, pdl=use_pdl, cache_dir=cache_dir),
    ]


def _gdp_family_specs(tgt: str, use_pdl: bool, cache_dir: str | Path | None) -> list[dict[str, Any]]:
    return [
        gdp_aot_spec("pack_vkq", tgt, dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("gates", tgt, io_dtype="bfloat16", out_dtype="float32", pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("chunk_cumsum", tgt, chunk_size=64, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("chunk_cumsum", tgt, chunk_size=64, n_h=3, has_doc_id=True, keep_start_gate=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("chunk_a", tgt, chunk_size=64, d_k=64, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("tri_inv", tgt, chunk_size=64, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("chunk_tx", tgt, chunk_size=64, dim=64, mode="w", n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("chunk_tx", tgt, chunk_size=64, dim=32, mode="u", n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("chunk_tx", tgt, chunk_size=64, dim=32, mode="bwd_r", n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=64, n_h=3, bv_tile=32, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=64, n_h=3, bv_tile=16, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, has_slot_ids=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, doc_state=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, doc_state=True, has_slot_ids=True, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("state_recurrence", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, bv_tile=32, has_doc_id=True, doc_state=True, state_dtype="bfloat16", pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("chunk_output", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("step", tgt, d_k=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("bwd_du_intra", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("bwd_state_recurrence", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("bwd_dm_da", tgt, chunk_size=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("bwd_dq", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("bwd_dk", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("bwd_dg_dbeta", tgt, chunk_size=64, d_k=64, d_v=32, n_h=3, pdl=use_pdl, cache_dir=cache_dir),
        gdp_aot_spec("bwd_reduce_gqa", tgt, d_k=64, pdl=use_pdl, cache_dir=cache_dir),
    ]


def list_ssm_aot_specs(
    target: str,
    *,
    pdl: bool = True,
    families: Sequence[str] = ("step",),
    cache_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return Layer-2 CuTe-AOT factory spec dicts for ``sleek.ssm`` offline precompilation.

    Supported ``families`` entries: ``"step"`` (default), ``"conv1d"``, ``"ssd"``, ``"gdn"``,
    ``"gdp"``, or ``"all"``.
    """
    tgt = _validate_target(target)
    use_pdl = bool(pdl) and supports_pdl(tgt)
    raw_fams = (families,) if isinstance(families, str) else tuple(families)
    if not raw_fams:
        raise ValueError(f"list_ssm_aot_specs: families must be non-empty, expected entries in {_VALID_SSM_FAMILIES}")
    expanded: list[str] = []
    for fam in raw_fams:
        if fam not in _VALID_SSM_FAMILIES:
            raise ValueError(
                f"list_ssm_aot_specs: unknown family {fam!r}; expected one of {_VALID_SSM_FAMILIES}"
            )
        if fam == "all":
            expanded.extend(("step", "conv1d", "ssd", "gdn", "gdp"))
        else:
            expanded.append(fam)

    builders = {
        "step": _step_family_specs,
        "conv1d": _conv1d_family_specs,
        "ssd": _ssd_family_specs,
        "gdn": _gdn_family_specs,
        "gdp": _gdp_family_specs,
    }
    specs: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for fam in dict.fromkeys(expanded):
        for sp in builders[fam](tgt, use_pdl, cache_dir):
            dedup_key = (
                sp["mod_name"],
                sp["qualname"],
                sp["target"],
                sp.get("max_regs"),
                tuple(sorted((sp.get("factory_kwargs") or {}).items())),
            )
            if dedup_key not in seen:
                seen.add(dedup_key)
                specs.append(sp)
    return specs


def precompile_ssm_kernels(
    target: str | None = None,
    *,
    pdl: bool = True,
    families: Sequence[str] = ("step",),
    specs: Sequence[dict[str, Any]] | None = None,
    cache_dir: str | Path | None = None,
    max_workers: int | None = None,
) -> list[AotArtifact]:
    """Precompile Unified CuTe-AOT ``sleek.ssm`` kernels on CPU for ``target`` or explicit ``specs``."""
    if specs is not None:
        eff_specs: list[dict[str, Any]] = []
        for sp in specs:
            d = dict(sp)
            if cache_dir is not None and d.get("cache_dir") is None:
                d["cache_dir"] = str(cache_dir)
            eff_specs.append(d)
        return precompile_cute_factories(eff_specs, max_workers=max_workers)
    eff_target = str(resolve_target(target))
    eff_specs = list_ssm_aot_specs(eff_target, pdl=pdl, families=families, cache_dir=cache_dir)
    return precompile_cute_factories(eff_specs, max_workers=max_workers)


__all__ = [
    "Conv1dBwdWorkspace",
    "GDNBwdWorkspace",
    "GDNWorkspace",
    "GDPBwdWorkspace",
    "GDPWorkspace",
    "SSDBwdWorkspace",
    "SSDWorkspace",
    "causal_conv1d",
    "causal_conv1d_bwd",
    "causal_conv1d_bwd_reference_f64",
    "causal_conv1d_extract_state",
    "causal_conv1d_l2norm_step",
    "causal_conv1d_reference_f64",
    "causal_conv1d_step",
    "causal_conv1d_step_reference_f64",
    "conv1d_aot_spec",
    "copy_col_slice",
    "gated_deltanet_bwd_reference_f64",
    "gated_deltanet_chunk_scan",
    "gated_deltanet_chunk_scan_bwd",
    "gated_deltanet_reference_f64",
    "gated_deltanet_step",
    "gated_deltanet_step_reference_f64",
    "gated_deltaproduct_bwd_reference_f64",
    "gated_deltaproduct_chunk_scan",
    "gated_deltaproduct_chunk_scan_bwd",
    "gated_deltaproduct_reference_f64",
    "gated_deltaproduct_step",
    "gated_deltaproduct_step_fused",
    "gated_deltaproduct_step_gated_norm",
    "gated_deltaproduct_step_reference_f64",
    "gdn_aot_spec",
    "gdp_aot_spec",
    "gdp_gates",
    "l2_normalize_strided",
    "list_ssm_aot_specs",
    "mamba2_ssd_bwd_reference_f64",
    "mamba2_ssd_chunk_scan",
    "mamba2_ssd_chunk_scan_bwd",
    "mamba2_ssd_reference_f64",
    "mamba2_ssd_step",
    "pack_state_int8",
    "pack_vkq",
    "precompile_ssm_kernels",
    "ssd_aot_spec",
    "state_compress_aot_spec",
    "unpack_state_int8",
]
