# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Native SM100/SM103 ``tcgen05`` low-precision D=64 FP16-MMA attention spec & emitter.

Supports all three low-precision attention modes on Blackwell datacenter targets
(``sm_100f`` / ``sm_100a`` / ``sm_103a``) with exact ABI parity against the SM120
warp-MMA emitter:
  - ``forward``  : online softmax forward (BF16 O + FP32 LSE + optional MX8 row image)
  - ``dq_saved`` : backward dQ + delta (optional QK-norm VJP, inverse RoPE, MX8 dQ/O-col)
  - ``dkdv``     : backward dK/dV (optional QK-norm VJP, inverse RoPE, dv_gain, MX8 dK/dV)

Architecture (9 warps = 288 threads, ``cta_group=1``, ``cluster=(1, 1, 1)``,
``BM=128, BN=64, BD=64, KV_STAGES=2``):
  - Warps 0..3 (128 thr): Epilogue / softmax / delta / QK-norm VJP / RoPE / MX8 quant
    (1 thread per TMEM row across all 128 datapaths -> zero cross-warp reductions).
  - Warp  4    ( 32 thr): TMEM allocator + ``tcgen05.mma.cta_group::1.kind::f16``
    (FP16 inputs -> FP32 accumulator; zero warp MMA).
  - Warps 5..8 (128 thr): ``PipelineAsyncUmma`` loader (128-bit ``cp.async`` G2S for
    unscaled FP16, or vectorized load/scale/cast for BF16 or scaled ``dO``, followed by
    ``NamedBarrier(3, 128)`` + ``fence_proxy('async.shared', space='cta')``).
  - Exploits the 64x64 Float16 ``Swizzle(3, 4, 3)`` K-major == MN-major identity so
    ``sK``, ``sV``, ``sQ``, and ``sDO`` require zero SMEM transpose.

Pure Python: zero ``cutlass``, ``numpy``, or ``torch`` imports.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ....base import dt
from ....ws.tcgen05_attn_lowp import (
    _as_graph,
    _prog_name,
    _resolve_lowp_spec,
    build_tcgen05_attn_lowp_spec,
)

from .epilogue import (
    _emit_epilogue_dkdv,
    _emit_epilogue_dq_saved,
    _emit_epilogue_forward,
)
from .helpers import (
    LN2_F32,
    LOG2_E_F32,
    _emit_device_helpers,
    _emit_load_call,
    _emit_static_views,
    _hi_expr,
    _lo_expr,
)


@dataclass(frozen=True)
class _LowpCfg:
    """Resolved mode, TMA, dtype, and stride configuration for ``emit_tcgen05_attn_lowp``."""

    spec: dict[str, Any]
    mode: str
    has_bounds: bool
    has_win: bool
    masked: bool
    q_bf16: bool
    k_bf16: bool
    v_bf16: bool
    q_tma: bool
    k_tma: bool
    v_tma: bool
    do_bf16: bool
    do_tma: bool
    do_tma_bf16: bool
    do_dq_tma: bool
    fwd_pure_tma: bool
    dq_pure_tma: bool
    dkdv_pure_tma: bool
    pure_tma: bool
    need_pro_mbar: bool
    kv_stages: int
    out_bf16: bool
    ft: int | None
    fh: int | None
    fqkv: int
    fo: int
    fscale: float | None
    fgf: float | None
    tma_dq_s2g: bool
    tma_dkdv_s2g: bool
    tma_qr_s2g: bool
    tma_qc_s2g: bool
    tma_oqc_s2g: bool
    need_fp8_tma: bool


def _build_lowp_cfg(lowp_spec: dict[str, Any], plan: Any) -> _LowpCfg:
    mode = str(lowp_spec["mode"])
    has_bounds = bool(lowp_spec.get("has_bounds", False))
    has_win = bool(lowp_spec.get("has_window_scalar", False))
    q_tma = lowp_spec["q_dt"] == dt.f16
    k_tma = lowp_spec["k_dt"] == dt.f16
    v_tma = lowp_spec["v_dt"] == dt.f16
    do_bf16 = lowp_spec.get("do_dt") == dt.bf16
    do_tma = (mode == "dkdv") and (lowp_spec.get("do_dt") in (dt.f16, dt.bf16))
    do_tma_bf16 = do_tma and do_bf16
    do_dq_tma = (
        (mode == "dq_saved")
        and (lowp_spec.get("do_dt") in (dt.f16, dt.bf16))
        and (lowp_spec.get("out_dt") in (dt.f16, dt.bf16))
    )
    fwd_pure_tma = (mode == "forward") and q_tma and k_tma and v_tma
    dq_pure_tma = (mode == "dq_saved") and q_tma and k_tma and v_tma and do_dq_tma
    dkdv_pure_tma = (mode == "dkdv") and q_tma and k_tma and v_tma and do_tma
    pure_tma = fwd_pure_tma or dq_pure_tma or dkdv_pure_tma
    need_pro_mbar = (
        (mode == "forward" and (not fwd_pure_tma) and q_tma)
        or (mode == "dq_saved" and (q_tma or do_dq_tma))
        or (mode == "dkdv" and (k_tma or v_tma))
    )
    tma_dq_s2g = (mode == "dq_saved") and bool(lowp_spec.get("has_dq", True))
    tma_dkdv_s2g = (mode == "dkdv") and bool(lowp_spec.get("has_dkdv", True))
    tma_qr_s2g = (mode != "forward") and bool(lowp_spec.get("has_mx", False))
    tma_qc_s2g = (mode != "forward") and bool(lowp_spec.get("has_mx", False))
    tma_oqc_s2g = (mode == "dq_saved") and bool(lowp_spec.get("has_o_col", False))
    return _LowpCfg(
        spec=lowp_spec,
        mode=mode,
        has_bounds=has_bounds,
        has_win=has_win,
        masked=has_bounds or has_win,
        q_bf16=lowp_spec["q_dt"] == dt.bf16,
        k_bf16=lowp_spec["k_dt"] == dt.bf16,
        v_bf16=lowp_spec["v_dt"] == dt.bf16,
        q_tma=q_tma,
        k_tma=k_tma,
        v_tma=v_tma,
        do_bf16=do_bf16,
        do_tma=do_tma,
        do_tma_bf16=do_tma_bf16,
        do_dq_tma=do_dq_tma,
        fwd_pure_tma=fwd_pure_tma,
        dq_pure_tma=dq_pure_tma,
        dkdv_pure_tma=dkdv_pure_tma,
        pure_tma=pure_tma,
        need_pro_mbar=need_pro_mbar,
        kv_stages=int(plan.get("tcgen05.kv_stages", 4)) if (plan is not None and hasattr(plan, "get")) else 4,
        out_bf16=lowp_spec["out_dt"] == dt.bf16,
        ft=lowp_spec.get("fixed_t"),
        fh=lowp_spec.get("fixed_h"),
        fqkv=int(lowp_spec.get("fixed_qkv_stride", 0) or 0),
        fo=int(lowp_spec.get("fixed_o_stride", 0) or 0),
        fscale=lowp_spec.get("fixed_scale"),
        fgf=lowp_spec.get("fixed_grad_factor"),
        tma_dq_s2g=tma_dq_s2g,
        tma_dkdv_s2g=tma_dkdv_s2g,
        tma_qr_s2g=tma_qr_s2g,
        tma_qc_s2g=tma_qc_s2g,
        tma_oqc_s2g=tma_oqc_s2g,
        need_fp8_tma=tma_qr_s2g or tma_qc_s2g or tma_oqc_s2g,
    )


def _emit_storage_and_pipelines(w, cfg: _LowpCfg) -> None:
    """Emit ``SharedStorage``, swizzled SMEM views, and CuTe UMMA/TMA pipelines."""
    mode = cfg.mode
    lowp_spec = cfg.spec

    w("@cute.struct")
    w("class SharedStorage:")
    with w.block():
        if mode == "forward":
            if cfg.fwd_pure_tma:
                w("q_bars: cute.struct.MemRange[Int64, 2]")
            elif cfg.need_pro_mbar:
                w("pro_mbar: cute.struct.MemRange[Int64, 1]")
            w("k_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
            w("v_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
            w("s_bars: cute.struct.MemRange[Int64, 2]")
            w("p_bars: cute.struct.MemRange[Int64, 2]")
            w("o_bars: cute.struct.MemRange[Int64, 2]")
            w("tmem_buf: Int32")
            w("sQ: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_a.outer)], 128]")
            w("sK: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_bk.outer)], 128]")
            w("sV: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_bmn.outer)], 128]")
        elif mode == "dq_saved":
            if cfg.need_pro_mbar:
                w("pro_mbar: cute.struct.MemRange[Int64, 1]")
            w("v_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
            w("k_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
            w("dp_bars: cute.struct.MemRange[Int64, 2]")
            w("s_bars: cute.struct.MemRange[Int64, 2]")
            w("ds_bars: cute.struct.MemRange[Int64, 4]")
            w("dq_bars: cute.struct.MemRange[Int64, 2]")
            w("tmem_buf: Int32")
            w("sQ: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_a.outer)], 128]")
            w("sDO: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_a.outer)], 128]")
            w("sK: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_bk.outer)], 128]")
            w("sV: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_bk.outer)], 128]")
        else:  # dkdv
            if cfg.need_pro_mbar:
                w("pro_mbar: cute.struct.MemRange[Int64, 1]")
            w("q_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
            w("do_bars: cute.struct.MemRange[Int64, KV_STAGES * 2]")
            w("st_bars: cute.struct.MemRange[Int64, 2]")
            w("dpt_bars: cute.struct.MemRange[Int64, 2]")
            w("pt_bars: cute.struct.MemRange[Int64, 2]")
            w("dst_bars: cute.struct.MemRange[Int64, 2]")
            w("dv_bars: cute.struct.MemRange[Int64, 2]")
            w("dk_bars: cute.struct.MemRange[Int64, 2]")
            w("tmem_buf: Int32")
            w("sColLse: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]")
            w("sColDelta: cute.struct.Align[cute.struct.MemRange[Float32, 128], 16]")
            if cfg.masked:
                w("sColLo: cute.struct.Align[cute.struct.MemRange[Int32, 128], 16]")
            w("sK: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_a.outer)], 128]")
            w("sV: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_a.outer)], 128]")
            w("sQ: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_bk.outer)], 128]")
            if cfg.do_tma_bf16:
                w("sDO: cute.struct.Align[cute.struct.MemRange[BFloat16, cute.cosize(lay_do_bk.outer)], 128]")
            else:
                w("sDO: cute.struct.Align[cute.struct.MemRange[Float16, cute.cosize(lay_bk.outer)], 128]")
    w("")
    w("smem = utils.SmemAllocator()")
    w("storage = smem.allocate(SharedStorage)")
    w("a_load_lay = cute.make_composed_layout(lay_a.inner, 0, cute.make_layout((128, 64), stride=(64, 1)))")
    w("b_load_lay = cute.make_composed_layout(lay_bk.inner, 0, cute.make_layout((64, 64, KV_STAGES), stride=(64, 1, 4096)))")
    if mode == "forward":
        w("sQ = storage.sQ.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
        w("sQ_load = storage.sQ.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
        w("sK = storage.sK.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
        w("sK_load = storage.sK.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
        w("sV = storage.sV.get_tensor(lay_bmn.outer, swizzle=lay_bmn.inner)")
        w("sV_load = storage.sV.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
    elif mode == "dq_saved":
        w("sQ = storage.sQ.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
        w("sQ_load = storage.sQ.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
        w("sDO = storage.sDO.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
        w("sDO_load = storage.sDO.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
        w("sK_k = storage.sK.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
        w("sK_mn = storage.sK.get_tensor(lay_bmn.outer, swizzle=lay_bmn.inner)")
        w("sK_load = storage.sK.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
        w("sV_k = storage.sV.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
        w("sV_load = storage.sV.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
        out_ct = "BFloat16" if cfg.out_bf16 else "Float16"
        if cfg.do_dq_tma:
            do_raw_ct = "BFloat16" if cfg.do_bf16 else "Float16"
            w(f"sDO_raw = cute.make_tensor(cute.recast_ptr(storage.sDO.data_ptr(), swizzle_=a_load_lay.inner, dtype={do_raw_ct}), a_load_lay.outer)")
            w("sO_tmp_tma = storage.sK.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
        w(f"sO_tmp = cute.make_tensor(cute.recast_ptr(storage.sK.data_ptr(), swizzle_=a_load_lay.inner, dtype={out_ct}), a_load_lay.outer)")
        if lowp_spec.get("has_o_col"):
            w("sOQC_epi = cute.make_tensor(cute.recast_ptr(storage.sV.data_ptr(), swizzle_=lay_epi_fp8.inner, dtype=Uint8), lay_epi_fp8.outer)")
        dq_stage_ct = "BFloat16" if (lowp_spec.get("has_mx") or lowp_spec.get("dq_dt") == dt.bf16) else "Float16"
        w(f"sStage = cute.make_tensor(cute.recast_ptr(storage.sDO.data_ptr(), swizzle_=a_load_lay.inner, dtype={dq_stage_ct}), a_load_lay.outer)")
        if lowp_spec.get("has_mx"):
            w("sQR_epi = cute.make_tensor(cute.recast_ptr(storage.sK.data_ptr(), swizzle_=lay_epi_fp8.inner, dtype=Uint8), lay_epi_fp8.outer)")
            w("sQC_epi_ptr = cute.make_ptr(Uint8, Uint32(storage.sK.data_ptr().toint()) + Uint32(8192), cute.AddressSpace.smem, assumed_align=128)")
            w("sQC_epi = cute.make_tensor(cute.recast_ptr(sQC_epi_ptr, swizzle_=lay_epi_fp8.inner, dtype=Uint8), lay_epi_fp8.outer)")
    else:  # dkdv
        w("sColLse = storage.sColLse.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))")
        w("sColDelta = storage.sColDelta.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))")
        if cfg.masked:
            w("sColLo = storage.sColLo.get_tensor(cute.make_layout((2, 64), stride=(64, 1)))")
        w("sK = storage.sK.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
        w("sK_load = storage.sK.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
        w("sV = storage.sV.get_tensor(lay_a.outer, swizzle=lay_a.inner)")
        w("sV_load = storage.sV.get_tensor(a_load_lay.outer, swizzle=a_load_lay.inner)")
        w("sQ_k = storage.sQ.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
        w("sQ_mn = storage.sQ.get_tensor(lay_bmn.outer, swizzle=lay_bmn.inner)")
        w("sQ_load = storage.sQ.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
        if cfg.do_tma_bf16:
            w("sV_bf16 = cute.make_tensor(cute.recast_ptr(storage.sV.data_ptr(), swizzle_=lay_do_a.inner, dtype=BFloat16), lay_do_a.outer)")
            w("sV_bf16_load = cute.make_tensor(cute.recast_ptr(storage.sV.data_ptr(), swizzle_=a_load_lay.inner, dtype=BFloat16), a_load_lay.outer)")
            w("sDO_k = storage.sDO.get_tensor(lay_do_bk.outer, swizzle=lay_do_bk.inner)")
            w("sDO_mn = storage.sDO.get_tensor(lay_do_bmn.outer, swizzle=lay_do_bmn.inner)")
        else:
            w("sDO_k = storage.sDO.get_tensor(lay_bk.outer, swizzle=lay_bk.inner)")
            w("sDO_mn = storage.sDO.get_tensor(lay_bmn.outer, swizzle=lay_bmn.inner)")
            w("sDO_load = storage.sDO.get_tensor(b_load_lay.outer, swizzle=b_load_lay.inner)")
        dk_stage_ct = "BFloat16" if (lowp_spec.get("has_mx") or lowp_spec.get("dk_dt") == dt.bf16) else "Float16"
        dv_stage_ct = "BFloat16" if (lowp_spec.get("has_mx") or lowp_spec.get("dv_dt") == dt.bf16) else "Float16"
        w(f"sStage_dk = cute.make_tensor(cute.recast_ptr(storage.sQ.data_ptr(), swizzle_=a_load_lay.inner, dtype={dk_stage_ct}), a_load_lay.outer)")
        w(f"sStage_dv = cute.make_tensor(cute.recast_ptr(storage.sV.data_ptr(), swizzle_=a_load_lay.inner, dtype={dv_stage_ct}), a_load_lay.outer)")
        if lowp_spec.get("has_mx") and lowp_spec.get("has_dkdv") and lowp_spec.get("has_dv_gain"):
            if cfg.kv_stages >= 4:
                w("sStage_dv_mx_ptr = cute.make_ptr(BFloat16, Uint32(storage.sQ.data_ptr().toint()) + Uint32(16384), cute.AddressSpace.smem, assumed_align=128)")
                w("sStage_dv_mx = cute.make_tensor(cute.recast_ptr(sStage_dv_mx_ptr, swizzle_=a_load_lay.inner, dtype=BFloat16), a_load_lay.outer)")
            else:
                w("sStage_dv_mx = sStage_dk")
        if lowp_spec.get("has_mx"):
            w("sQR_dk = cute.make_tensor(cute.recast_ptr(storage.sDO.data_ptr(), swizzle_=lay_epi_fp8.inner, dtype=Uint8), lay_epi_fp8.outer)")
            w("sQC_dk_ptr = cute.make_ptr(Uint8, Uint32(storage.sDO.data_ptr().toint()) + Uint32(8192), cute.AddressSpace.smem, assumed_align=128)")
            w("sQC_dk = cute.make_tensor(cute.recast_ptr(sQC_dk_ptr, swizzle_=lay_epi_fp8.inner, dtype=Uint8), lay_epi_fp8.outer)")
            w("sQR_dv = cute.make_tensor(cute.recast_ptr(storage.sK.data_ptr(), swizzle_=lay_epi_fp8.inner, dtype=Uint8), lay_epi_fp8.outer)")
            w("sQC_dv_ptr = cute.make_ptr(Uint8, Uint32(storage.sK.data_ptr().toint()) + Uint32(8192), cute.AddressSpace.smem, assumed_align=128)")
            w("sQC_dv = cute.make_tensor(cute.recast_ptr(sQC_dv_ptr, swizzle_=lay_epi_fp8.inner, dtype=Uint8), lay_epi_fp8.outer)")
    w("")

    # Pipeline creation
    w("cta_layout = cute.make_layout((1, 1, 1, 1))")
    w("thr_ss = mma_ss.get_slice(0)")
    w("thr_ts = mma_ts.get_slice(0)")
    if cfg.do_tma_bf16:
        w("thr_do_ss = mma_do_ss.get_slice(0)")
        w("thr_do_ts = mma_do_ts.get_slice(0)")
    if cfg.q_tma or cfg.k_tma or cfg.v_tma or cfg.do_tma or cfg.do_dq_tma:
        w("tx_a = cute.size_in_bytes(Float16, cute.slice_(lay_a, (None, None, None, 0)))")
        w("tx_bk = cute.size_in_bytes(Float16, cute.slice_(lay_bk, (None, None, None, 0)))")
        w("tx_bmn = cute.size_in_bytes(Float16, cute.slice_(lay_bmn, (None, None, None, 0)))")
        if cfg.do_tma_bf16:
            w("tx_do_bk = cute.size_in_bytes(BFloat16, cute.slice_(lay_do_bk, (None, None, None, 0)))")

    def _emit_pipe(pname: str, bar_field: str, kind: str, stages_expr: str, tx_expr: str = "") -> None:
        if kind == "tma_umma":
            w(f"{pname} = pipeline.PipelineTmaUmma.create(")
            w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
            w(f"    tx_count={tx_expr}, cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
        elif kind == "async_umma":
            w(f"{pname} = pipeline.PipelineAsyncUmma.create(")
            w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),")
            w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")
        else:
            w(f"{pname} = pipeline.PipelineUmmaAsync.create(")
            w(f"    barrier_storage=storage.{bar_field}.data_ptr(), num_stages={stages_expr},")
            w("    producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),")
            w("    consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 128),")
            w("    cta_layout_vmnk=cta_layout, defer_sync=True,")
            w(")")

    if mode == "forward":
        if cfg.fwd_pure_tma:
            _emit_pipe("q_pipe", "q_bars", "tma_umma", "1", "tx_a")
        _emit_pipe("k_pipe", "k_bars", "tma_umma" if cfg.k_tma else "async_umma", "KV_STAGES", "tx_bk")
        _emit_pipe("v_pipe", "v_bars", "tma_umma" if cfg.v_tma else "async_umma", "KV_STAGES", "tx_bmn")
        _emit_pipe("s_pipe", "s_bars", "umma_async", "1")
        _emit_pipe("p_pipe", "p_bars", "async_umma", "1")
        _emit_pipe("o_pipe", "o_bars", "umma_async", "1")
    elif mode == "dq_saved":
        _emit_pipe("v_pipe", "v_bars", "tma_umma" if cfg.v_tma else "async_umma", "KV_STAGES", "tx_bk")
        _emit_pipe("k_pipe", "k_bars", "tma_umma" if cfg.k_tma else "async_umma", "KV_STAGES", "tx_bk")
        _emit_pipe("dp_pipe", "dp_bars", "umma_async", "1")
        _emit_pipe("s_pipe", "s_bars", "umma_async", "1")
        _emit_pipe("ds_pipe", "ds_bars", "async_umma", "2")
        _emit_pipe("dq_pipe", "dq_bars", "umma_async", "1")
    else:
        _emit_pipe("q_pipe", "q_bars", "tma_umma" if cfg.q_tma else "async_umma", "KV_STAGES", "tx_bk")
        _emit_pipe("do_pipe", "do_bars", "tma_umma" if cfg.do_tma else "async_umma", "KV_STAGES", "tx_do_bk" if cfg.do_tma_bf16 else "tx_bk")
        _emit_pipe("st_pipe", "st_bars", "umma_async", "1")
        _emit_pipe("dpt_pipe", "dpt_bars", "umma_async", "1")
        _emit_pipe("pt_pipe", "pt_bars", "async_umma", "1")
        _emit_pipe("dst_pipe", "dst_bars", "async_umma", "1")
        _emit_pipe("dv_pipe", "dv_bars", "umma_async", "1")
        _emit_pipe("dk_pipe", "dk_bars", "umma_async", "1")

    if cfg.need_pro_mbar:
        w("if tidx == Int32(0):")
        with w.block():
            w("cute.arch.mbarrier_init(storage.pro_mbar.data_ptr(), 1)")
    w("cute.arch.mbarrier_init_fence()")
    if not cfg.pure_tma:
        w("atom_g2s = cute.make_copy_atom(cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL), Float16, num_bits_per_copy=128)")
    w("")


def _emit_dkdv_v_f16_to_bf16_convert(w) -> None:
    """In ``dkdv`` with BF16 TMA ``dO`` and FP16 ``V``, cast preloaded ``sV`` into ``sV_bf16``."""
    w("if warp_id < 4:")
    with w.block():
        w("r_vf16 = cute.make_rmem_tensor((8,), Float16)")
        w("r_vbf16 = cute.make_rmem_tensor((8,), BFloat16)")
        w("for v_c in cutlass.range_constexpr(8):")
        with w.block():
            w("sv_f = cute.local_tile(sV_load[tidx, None], (8,), (Int32(v_c),))")
            w("sv_b = cute.local_tile(sV_bf16_load[tidx, None], (8,), (Int32(v_c),))")
            w("cute.autovec_copy(sv_f, r_vf16)")
            w("r_vbf16.store(r_vf16.load().to(Float32).to(BFloat16))")
            w("cute.autovec_copy(r_vbf16, sv_b)")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
    w("cute.arch.sync_threads()")


def _emit_prologue(w, cfg: _LowpCfg) -> None:
    """Emit CTA-invariant SMEM tile preloads and ``dq_saved`` ``row_delta``/``o_col`` prologue."""
    mode = cfg.mode
    lowp_spec = cfg.spec

    if cfg.fwd_pure_tma:
        w("cute.arch.sync_threads()")
        if mode == "dkdv" and cfg.do_tma_bf16 and (not cfg.v_bf16):
            _emit_dkdv_v_f16_to_bf16_convert(w)
        w("")
    else:
        if cfg.need_pro_mbar:
            w("cute.arch.sync_threads()")
        w("if warp_id >= 5:")
        with w.block():
            w("ltid = tidx - Int32(160)")
            if mode == "forward":
                if cfg.q_tma:
                    w("if warp_id == 5:")
                    with w.block():
                        w("gQ_pro = cute.local_tile(mQ, (BM, BD), (None, None, None, None))")
                        w("tQs_pro, tQg_pro = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(thr_ss.partition_A(gQ_pro), 0, 3))")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("cute.arch.mbarrier_arrive_and_expect_tx(storage.pro_mbar.data_ptr(), tx_a)")
                        w("cute.copy(tma_q, tQg_pro[(None, owned, 0, head, batch)], tQs_pro[(None, 0)], tma_bar_ptr=storage.pro_mbar.data_ptr())")
                        w("cute.arch.mbarrier_wait(storage.pro_mbar.data_ptr(), Int32(0))")
                else:
                    used_cp = _emit_load_call(w, "q", "sQ_load", "owned", is_bf16=cfg.q_bf16, scale_expr=None, rows=128, fixed_stride=cfg.fqkv)
                    if used_cp:
                        w("cute.arch.cp_async_commit_group()")
                        w("cute.arch.cp_async_wait_group(0)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
            elif mode == "dq_saved":
                if cfg.dq_pure_tma:
                    w("if warp_id == 5:")
                    with w.block():
                        w("gQ_pro = cute.local_tile(mQ, (BM, BD), (None, None, None, None))")
                        w("gDO_pro = cute.local_tile(mDO, (BM, BD), (None, None, None, None))")
                        w("gO_pro = cute.local_tile(mO, (BM, BD), (None, None, None, None))")
                        w("tQs_pro, tQg_pro = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(thr_ss.partition_A(gQ_pro), 0, 3))")
                        w("tDOs_pro, tDOg_pro = cpasync.tma_partition(tma_do, Int32(0), cute.make_layout(1), cute.group_modes(sDO, 0, 3), cute.group_modes(thr_ss.partition_A(gDO_pro), 0, 3))")
                        w("tOs_pro, tOg_pro = cpasync.tma_partition(tma_out, Int32(0), cute.make_layout(1), cute.group_modes(sO_tmp_tma, 0, 3), cute.group_modes(thr_ss.partition_A(gO_pro), 0, 3))")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("cute.arch.mbarrier_arrive_and_expect_tx(storage.pro_mbar.data_ptr(), tx_a * Int32(3))")
                        w("cute.copy(tma_q, tQg_pro[(None, owned, 0, head, batch)], tQs_pro[(None, 0)], tma_bar_ptr=storage.pro_mbar.data_ptr())")
                        w("cute.copy(tma_do, tDOg_pro[(None, owned, 0, head, batch)], tDOs_pro[(None, 0)], tma_bar_ptr=storage.pro_mbar.data_ptr())")
                        w("cute.copy(tma_out, tOg_pro[(None, owned, 0, head, batch)], tOs_pro[(None, 0)], tma_bar_ptr=storage.pro_mbar.data_ptr())")
                        w("cute.arch.mbarrier_wait(storage.pro_mbar.data_ptr(), Int32(0))")
                elif cfg.q_tma:
                    w("if warp_id == 5:")
                    with w.block():
                        w("gQ_pro = cute.local_tile(mQ, (BM, BD), (None, None, None, None))")
                        w("tQs_pro, tQg_pro = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(thr_ss.partition_A(gQ_pro), 0, 3))")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("cute.arch.mbarrier_arrive_and_expect_tx(storage.pro_mbar.data_ptr(), tx_a)")
                        w("cute.copy(tma_q, tQg_pro[(None, owned, 0, head, batch)], tQs_pro[(None, 0)], tma_bar_ptr=storage.pro_mbar.data_ptr())")
                    _emit_load_call(w, "do", "sDO_load", "owned", is_bf16=cfg.do_bf16, scale_expr="inv_gf_val", rows=128, fixed_stride=cfg.fo)
                    w(f"_load_tile_raw_2d(out, sO_tmp, batch, seq, head, owned, ltid, 128, {cfg.fo})")
                    w("if warp_id == 5:")
                    with w.block():
                        w("cute.arch.mbarrier_wait(storage.pro_mbar.data_ptr(), Int32(0))")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
                else:
                    used_cp = _emit_load_call(w, "q", "sQ_load", "owned", is_bf16=cfg.q_bf16, scale_expr=None, rows=128, fixed_stride=cfg.fqkv)
                    _emit_load_call(w, "do", "sDO_load", "owned", is_bf16=cfg.do_bf16, scale_expr="inv_gf_val", rows=128, fixed_stride=cfg.fo)
                    w(f"_load_tile_raw_2d(out, sO_tmp, batch, seq, head, owned, ltid, 128, {cfg.fo})")
                    if used_cp:
                        w("cute.arch.cp_async_commit_group()")
                        w("cute.arch.cp_async_wait_group(0)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
            else:  # dkdv
                if cfg.k_tma and cfg.v_tma:
                    w("if warp_id == 5:")
                    with w.block():
                        w("gK_pro = cute.local_tile(mK, (BM, BD), (None, None, None, None))")
                        w("gV_pro = cute.local_tile(mV, (BM, BD), (None, None, None, None))")
                        w("tKs_pro, tKg_pro = cpasync.tma_partition(tma_k, Int32(0), cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(thr_ss.partition_A(gK_pro), 0, 3))")
                        w("tVs_pro, tVg_pro = cpasync.tma_partition(tma_v, Int32(0), cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(thr_ss.partition_A(gV_pro), 0, 3))")
                        w("with cute.arch.elect_one():")
                        with w.block():
                            w("cute.arch.mbarrier_arrive_and_expect_tx(storage.pro_mbar.data_ptr(), tx_a * Int32(2))")
                        w("cute.copy(tma_k, tKg_pro[(None, owned, 0, head, batch)], tKs_pro[(None, 0)], tma_bar_ptr=storage.pro_mbar.data_ptr())")
                        w("cute.copy(tma_v, tVg_pro[(None, owned, 0, head, batch)], tVs_pro[(None, 0)], tma_bar_ptr=storage.pro_mbar.data_ptr())")
                        w("cute.arch.mbarrier_wait(storage.pro_mbar.data_ptr(), Int32(0))")
                else:
                    cp1 = _emit_load_call(w, "k", "sK_load", "owned", is_bf16=cfg.k_bf16, scale_expr=None, rows=128, fixed_stride=cfg.fqkv)
                    cp2 = _emit_load_call(w, "v", "sV_load", "owned", is_bf16=cfg.v_bf16, scale_expr=None, rows=128, fixed_stride=cfg.fqkv)
                    if cp1 or cp2:
                        w("cute.arch.cp_async_commit_group()")
                        w("cute.arch.cp_async_wait_group(0)")
                    w("if cutlass.const_expr(not allow_racy):")
                    with w.block():
                        w("cute.arch.fence_proxy('async.shared', space='cta')")
        w("cute.arch.sync_threads()")
        if mode == "dkdv" and cfg.do_tma_bf16 and (not cfg.v_bf16):
            _emit_dkdv_v_f16_to_bf16_convert(w)
        w("")

    # In dq_saved, compute row_delta (and optional o_col MX8 via TMA S2G) from sO_tmp/sDO before sK/sV are reused!
    if mode == "dq_saved":
        w("row_delta = Float32(0.0)")
        w("if warp_id < 4:")
        with w.block():
            w("qi_pre = owned * Int32(128) + tidx")
            w("total_d = Float32(0.0)")
            if cfg.dq_pure_tma:
                do_raw_ct = "BFloat16" if cfg.do_bf16 else "Float16"
                out_raw_ct = "BFloat16" if cfg.out_bf16 else "Float16"
                w(f"r_do_raw = cute.make_rmem_tensor((8,), {do_raw_ct})")
                w("r_do_u32 = cute.make_rmem_tensor((4,), Uint32)")
                w("r_do_f16 = cute.recast_tensor(r_do_u32, Float16)")
                w(f"r_o_raw = cute.make_rmem_tensor((8,), {out_raw_ct})")
                w("inv_gf_pair_pro = (inv_gf_val, inv_gf_val)")
                w("tot_d0 = Float32(0.0)")
                w("tot_d1 = Float32(0.0)")
                w("for v_c in cutlass.range_constexpr(8):")
                with w.block():
                    w("s_do_in = cute.local_tile(sDO_raw[tidx, None], (8,), (Int32(v_c),))")
                    w("s_do_out = cute.local_tile(sDO_load[tidx, None], (8,), (Int32(v_c),))")
                    w("s_o_in = cute.local_tile(sO_tmp[tidx, None], (8,), (Int32(v_c),))")
                    w("cute.autovec_copy(s_do_in, r_do_raw)")
                    w("cute.autovec_copy(s_o_in, r_o_raw)")
                    w("for j2 in cutlass.range_constexpr(4):")
                    with w.block():
                        w("d0, d1 = cute.arch.mul_packed_f32x2((Float32(r_do_raw[j2 * 2]), Float32(r_do_raw[j2 * 2 + 1])), inv_gf_pair_pro)")
                        w("r_do_u32[j2] = _cvt_f16x2(d0, d1)")
                    w("for j2 in cutlass.range_constexpr(4):")
                    with w.block():
                        if cfg.out_bf16:
                            w("o0 = Float32(Float16(Float32(r_o_raw[j2 * 2])))")
                            w("o1 = Float32(Float16(Float32(r_o_raw[j2 * 2 + 1])))")
                        else:
                            w("o0 = Float32(r_o_raw[j2 * 2])")
                            w("o1 = Float32(r_o_raw[j2 * 2 + 1])")
                        w("tot_d0, tot_d1 = cute.arch.fma_packed_f32x2((o0, o1), (Float32(r_do_f16[j2 * 2]), Float32(r_do_f16[j2 * 2 + 1])), (tot_d0, tot_d1))")
                    w("cute.autovec_copy(r_do_f16, s_do_out)")
                w("total_d = tot_d0 + tot_d1")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_proxy('async.shared', space='cta')")
            else:
                w("for d in cutlass.range_constexpr(64):")
                with w.block():
                    if cfg.out_bf16:
                        w("o_val = Float32(Float16(Float32(sO_tmp[tidx, d])))")
                    else:
                        w("o_val = Float32(sO_tmp[tidx, d])")
                    w("total_d = total_d + o_val * Float32(sDO_load[tidx, d])")
            w("row_delta = total_d")
            w("if qi_pre < seq:")
            with w.block():
                w("delta_v[bh, qi_pre] = row_delta")
            if lowp_spec.get("has_o_col"):
                w("bar_pro_epi = pipeline.NamedBarrier(barrier_id=1, num_threads=128)")
                w("rk_oqc = (o_qc_v.shape[0] // 32 + 3) // 4")
                w("_quantize_col_stage_128_tma(sO_tmp, sOQC_epi, o_sc, rk_oqc, batch_base, owned, seq, head * Int32(64), tidx)")
                w("if cutlass.const_expr(not allow_racy):")
                with w.block():
                    w("cute.arch.fence_proxy('async.shared', space='cta')")
                w("bar_pro_epi.arrive_and_wait()")
                w("if warp_id == Int32(0):")
                with w.block():
                    w("with cute.arch.elect_one():")
                    with w.block():
                        w("s_oqc_p, g_oqc_p = cpasync.tma_partition(tma_oqc_st, Int32(0), cute.make_layout(1), cute.group_modes(sOQC_epi, 0, 2), cute.group_modes(cute.local_tile(mOQC_st, (BM, BD), (owned, 0, head, batch)), 0, 2))")
                        w("cute.copy(tma_oqc_st, s_oqc_p, g_oqc_p)")
                    w("cute.arch.cp_async_bulk_commit_group()")
                    w("cute.arch.cp_async_bulk_wait_group(0, read=True)")
        w("cute.arch.sync_threads()")
        w("")


def _emit_tma_or_async_stage(
    w,
    *,
    use_tma: bool,
    pipe: str,
    prod: str,
    tma_atom: str,
    tg_all: str,
    ts_all: str,
    tma_coord: str,
    tensor_name: str,
    smem_load: str,
    stage_var: str,
    block_var: str,
    is_bf16: bool,
    scale_expr: str | None,
    fixed_stride: int,
    check_cp: bool = True,
) -> None:
    """Emit one producer stage step (warp-5 TMA or 128-thread async copy + proxy fence)."""
    if use_tma:
        w("if warp_id == 5:")
        with w.block():
            w(f"{pipe}.producer_acquire({prod})")
            w(f"cute.copy({tma_atom}, {tg_all}[{tma_coord}], {ts_all}[(None, {prod}.index)], tma_bar_ptr={pipe}.producer_get_barrier({prod}))")
            w(f"{pipe}.producer_commit({prod})")
            w(f"{prod}.advance()")
    else:
        w(f"{pipe}.producer_acquire({prod})")
        w(f"{stage_var} = {prod}.index")
        used_cp = _emit_load_call(w, tensor_name, f"{smem_load}[None, None, {stage_var}]", block_var, is_bf16=is_bf16, scale_expr=scale_expr, rows=64, fixed_stride=fixed_stride)
        if check_cp and used_cp:
            w("cute.arch.cp_async_commit_group()")
            w("cute.arch.cp_async_wait_group(0)")
        w("load_bar.arrive_and_wait()")
        w("if cutlass.const_expr(not allow_racy):")
        with w.block():
            w("cute.arch.fence_proxy('async.shared', space='cta')")
        w(f"{pipe}.producer_commit({prod})")
        w(f"{prod}.advance()")


def _emit_producer_tail(w, pipe: str, prod: str, use_tma: bool) -> None:
    if use_tma:
        w("if warp_id == 5:")
        with w.block():
            w(f"{pipe}.producer_tail({prod})")
    else:
        w(f"{pipe}.producer_tail({prod})")


def _emit_loader_role(w, cfg: _LowpCfg) -> None:
    """Emit Role 2: Loader warps (warp 5 TMA / warps 5..8 async loader)."""
    mode = cfg.mode
    w("if warp_id >= 5:")
    with w.block():
        if mode == "forward":
            if cfg.fwd_pure_tma:
                w("gQ_all = cute.local_tile(mQ, (BM, BD), (None, None, None, None))")
                w("gK_all = cute.local_tile(mK, (BN, BD), (None, None, None, None))")
                w("gV_all = cute.local_tile(mV, (BD, BN), (None, None, None, None))")
                w("tQs, tQg_all = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ, 0, 3), cute.group_modes(thr_ss.partition_A(gQ_all), 0, 3))")
                w("tKs, tKg_all = cpasync.tma_partition(tma_k, Int32(0), cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(thr_ss.partition_B(gK_all), 0, 3))")
                w("tVs, tVg_all = cpasync.tma_partition(tma_v, Int32(0), cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(thr_ts.partition_B(gV_all), 0, 3))")
                w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
                w("k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("if n_it > Int32(0):")
                with w.block():
                    w("q_pipe.producer_acquire(q_prod)")
                    w("cute.copy(tma_q, tQg_all[(None, owned, 0, head, batch)], tQs[(None, q_prod.index)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))")
                    w("q_pipe.producer_commit(q_prod)")
                    w("q_prod.advance()")
                    w("for step in range(0, n_it, 1, unroll=1):")
                    with w.block():
                        w("kb = kb_start + step")
                        w("k_pipe.producer_acquire(k_prod)")
                        w("cute.copy(tma_k, tKg_all[(None, kb, 0, head, batch)], tKs[(None, k_prod.index)], tma_bar_ptr=k_pipe.producer_get_barrier(k_prod))")
                        w("k_pipe.producer_commit(k_prod)")
                        w("k_prod.advance()")
                        w("v_pipe.producer_acquire(v_prod)")
                        w("cute.copy(tma_v, tVg_all[(None, 0, kb, head, batch)], tVs[(None, v_prod.index)], tma_bar_ptr=v_pipe.producer_get_barrier(v_prod))")
                        w("v_pipe.producer_commit(v_prod)")
                        w("v_prod.advance()")
                w("q_pipe.producer_tail(q_prod)")
                w("k_pipe.producer_tail(k_prod)")
                w("v_pipe.producer_tail(v_prod)")
            else:
                w("ltid = tidx - Int32(160)")
                w("load_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)")
                if cfg.k_tma:
                    w("gK_all = cute.local_tile(mK, (BN, BD), (None, None, None, None))")
                    w("tKs, tKg_all = cpasync.tma_partition(tma_k, Int32(0), cute.make_layout(1), cute.group_modes(sK, 0, 3), cute.group_modes(thr_ss.partition_B(gK_all), 0, 3))")
                if cfg.v_tma:
                    w("gV_all = cute.local_tile(mV, (BD, BN), (None, None, None, None))")
                    w("tVs, tVg_all = cpasync.tma_partition(tma_v, Int32(0), cute.make_layout(1), cute.group_modes(sV, 0, 3), cute.group_modes(thr_ts.partition_B(gV_all), 0, 3))")
                w("k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("if n_it > Int32(0):")
                with w.block():
                    w("for step in range(0, n_it, 1, unroll=1):")
                    with w.block():
                        w("kb = kb_start + step")
                        _emit_tma_or_async_stage(
                            w, use_tma=cfg.k_tma, pipe="k_pipe", prod="k_prod",
                            tma_atom="tma_k", tg_all="tKg_all", ts_all="tKs",
                            tma_coord="(None, kb, 0, head, batch)",
                            tensor_name="k", smem_load="sK_load", stage_var="k_st",
                            block_var="kb", is_bf16=cfg.k_bf16, scale_expr=None, fixed_stride=cfg.fqkv,
                        )
                        _emit_tma_or_async_stage(
                            w, use_tma=cfg.v_tma, pipe="v_pipe", prod="v_prod",
                            tma_atom="tma_v", tg_all="tVg_all", ts_all="tVs",
                            tma_coord="(None, 0, kb, head, batch)",
                            tensor_name="v", smem_load="sV_load", stage_var="v_st",
                            block_var="kb", is_bf16=cfg.v_bf16, scale_expr=None, fixed_stride=cfg.fqkv,
                        )
                _emit_producer_tail(w, "k_pipe", "k_prod", cfg.k_tma)
                _emit_producer_tail(w, "v_pipe", "v_prod", cfg.v_tma)

        elif mode == "dq_saved":
            if cfg.v_tma and cfg.k_tma:
                w("if warp_id == 5:")
                with w.block():
                    w("gV_all = cute.local_tile(mV, (BN, BD), (None, None, None, None))")
                    w("gK_all = cute.local_tile(mK, (BN, BD), (None, None, None, None))")
                    w("tVs, tVg_all = cpasync.tma_partition(tma_v, Int32(0), cute.make_layout(1), cute.group_modes(sV_k, 0, 3), cute.group_modes(thr_ss.partition_B(gV_all), 0, 3))")
                    w("tKs, tKg_all = cpasync.tma_partition(tma_k, Int32(0), cute.make_layout(1), cute.group_modes(sK_k, 0, 3), cute.group_modes(thr_ss.partition_B(gK_all), 0, 3))")
                    w("v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                    w("k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                    w("if n_it > Int32(0):")
                    with w.block():
                        w("for step in range(0, n_it, 1, unroll=1):")
                        with w.block():
                            w("kb = kb_start + step")
                            w("v_pipe.producer_acquire(v_prod)")
                            w("cute.copy(tma_v, tVg_all[(None, kb, 0, head, batch)], tVs[(None, v_prod.index)], tma_bar_ptr=v_pipe.producer_get_barrier(v_prod))")
                            w("v_pipe.producer_commit(v_prod)")
                            w("v_prod.advance()")
                            w("k_pipe.producer_acquire(k_prod)")
                            w("cute.copy(tma_k, tKg_all[(None, kb, 0, head, batch)], tKs[(None, k_prod.index)], tma_bar_ptr=k_pipe.producer_get_barrier(k_prod))")
                            w("k_pipe.producer_commit(k_prod)")
                            w("k_prod.advance()")
                    w("v_pipe.producer_tail(v_prod)")
                    w("k_pipe.producer_tail(k_prod)")
            else:
                w("ltid = tidx - Int32(160)")
                w("load_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)")
                if cfg.v_tma:
                    w("gV_all = cute.local_tile(mV, (BN, BD), (None, None, None, None))")
                    w("tVs, tVg_all = cpasync.tma_partition(tma_v, Int32(0), cute.make_layout(1), cute.group_modes(sV_k, 0, 3), cute.group_modes(thr_ss.partition_B(gV_all), 0, 3))")
                if cfg.k_tma:
                    w("gK_all = cute.local_tile(mK, (BN, BD), (None, None, None, None))")
                    w("tKs, tKg_all = cpasync.tma_partition(tma_k, Int32(0), cute.make_layout(1), cute.group_modes(sK_k, 0, 3), cute.group_modes(thr_ss.partition_B(gK_all), 0, 3))")
                w("v_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("k_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("if n_it > Int32(0):")
                with w.block():
                    w("for step in range(0, n_it, 1, unroll=1):")
                    with w.block():
                        w("kb = kb_start + step")
                        _emit_tma_or_async_stage(
                            w, use_tma=cfg.v_tma, pipe="v_pipe", prod="v_prod",
                            tma_atom="tma_v", tg_all="tVg_all", ts_all="tVs",
                            tma_coord="(None, kb, 0, head, batch)",
                            tensor_name="v", smem_load="sV_load", stage_var="v_st",
                            block_var="kb", is_bf16=cfg.v_bf16, scale_expr=None, fixed_stride=cfg.fqkv,
                        )
                        _emit_tma_or_async_stage(
                            w, use_tma=cfg.k_tma, pipe="k_pipe", prod="k_prod",
                            tma_atom="tma_k", tg_all="tKg_all", ts_all="tKs",
                            tma_coord="(None, kb, 0, head, batch)",
                            tensor_name="k", smem_load="sK_load", stage_var="k_st",
                            block_var="kb", is_bf16=cfg.k_bf16, scale_expr=None, fixed_stride=cfg.fqkv,
                        )
                _emit_producer_tail(w, "v_pipe", "v_prod", cfg.v_tma)
                _emit_producer_tail(w, "k_pipe", "k_prod", cfg.k_tma)

        else:  # dkdv
            if cfg.dkdv_pure_tma:
                w("gQ_all = cute.local_tile(mQ, (BN, BD), (None, None, None, None))")
                w("gDO_all = cute.local_tile(mDO, (BN, BD), (None, None, None, None))")
                w("tQs, tQg_all = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ_k, 0, 3), cute.group_modes(thr_ss.partition_B(gQ_all), 0, 3))")
                do_thr = "thr_do_ss" if cfg.do_tma_bf16 else "thr_ss"
                w(f"tDOs, tDOg_all = cpasync.tma_partition(tma_do, Int32(0), cute.make_layout(1), cute.group_modes(sDO_k, 0, 3), cute.group_modes({do_thr}.partition_B(gDO_all), 0, 3))")
                w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("do_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("if n_it > Int32(0):")
                with w.block():
                    w("for step in range(0, n_it, 1, unroll=1):")
                    with w.block():
                        w("qb = qb_start + step")
                        w("q_pipe.producer_acquire(q_prod)")
                        w("cute.copy(tma_q, tQg_all[(None, qb, 0, head, batch)], tQs[(None, q_prod.index)], tma_bar_ptr=q_pipe.producer_get_barrier(q_prod))")
                        w("q_pipe.producer_commit(q_prod)")
                        w("q_prod.advance()")
                        w("do_pipe.producer_acquire(do_prod)")
                        w("cute.copy(tma_do, tDOg_all[(None, qb, 0, head, batch)], tDOs[(None, do_prod.index)], tma_bar_ptr=do_pipe.producer_get_barrier(do_prod))")
                        w("do_pipe.producer_commit(do_prod)")
                        w("do_prod.advance()")
                w("q_pipe.producer_tail(q_prod)")
                w("do_pipe.producer_tail(do_prod)")
            else:
                w("ltid = tidx - Int32(160)")
                w("load_bar = pipeline.NamedBarrier(barrier_id=3, num_threads=128)")
                if cfg.q_tma:
                    w("gQ_all = cute.local_tile(mQ, (BN, BD), (None, None, None, None))")
                    w("tQs, tQg_all = cpasync.tma_partition(tma_q, Int32(0), cute.make_layout(1), cute.group_modes(sQ_k, 0, 3), cute.group_modes(thr_ss.partition_B(gQ_all), 0, 3))")
                if cfg.do_tma:
                    do_thr = "thr_do_ss" if cfg.do_tma_bf16 else "thr_ss"
                    w("gDO_all = cute.local_tile(mDO, (BN, BD), (None, None, None, None))")
                    w(f"tDOs, tDOg_all = cpasync.tma_partition(tma_do, Int32(0), cute.make_layout(1), cute.group_modes(sDO_k, 0, 3), cute.group_modes({do_thr}.partition_B(gDO_all), 0, 3))")
                w("q_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("do_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, KV_STAGES)")
                w("if n_it > Int32(0):")
                with w.block():
                    w("for step in range(0, n_it, 1, unroll=1):")
                    with w.block():
                        w("qb = qb_start + step")
                        _emit_tma_or_async_stage(
                            w, use_tma=cfg.q_tma, pipe="q_pipe", prod="q_prod",
                            tma_atom="tma_q", tg_all="tQg_all", ts_all="tQs",
                            tma_coord="(None, qb, 0, head, batch)",
                            tensor_name="q", smem_load="sQ_load", stage_var="q_st",
                            block_var="qb", is_bf16=cfg.q_bf16, scale_expr=None, fixed_stride=cfg.fqkv,
                        )
                        _emit_tma_or_async_stage(
                            w, use_tma=cfg.do_tma, pipe="do_pipe", prod="do_prod",
                            tma_atom="tma_do", tg_all="tDOg_all", ts_all="tDOs",
                            tma_coord="(None, qb, 0, head, batch)",
                            tensor_name="do", smem_load="sDO_load", stage_var="do_st",
                            block_var="qb", is_bf16=cfg.do_bf16, scale_expr="inv_gf_val",
                            fixed_stride=cfg.fo, check_cp=False,
                        )
                _emit_producer_tail(w, "q_pipe", "q_prod", cfg.q_tma)
                _emit_producer_tail(w, "do_pipe", "do_prod", cfg.do_tma)
    w("")


def _emit_mma_role(w, cfg: _LowpCfg) -> None:
    """Emit Role 1: MMA warp (warp 4, 32 threads)."""
    mode = cfg.mode
    w("elif warp_id == 4:")
    with w.block():
        if mode == "forward":
            w("rQ = thr_ss.make_fragment_A(sQ)")
            w("rK = thr_ss.make_fragment_B(sK)")
            w("rV = thr_ts.make_fragment_B(sV)")
            if cfg.fwd_pure_tma:
                w("q_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
            w("k_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("v_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("p_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
            w("o_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("if n_it > Int32(0):")
            with w.block():
                if cfg.fwd_pure_tma:
                    w("q_pipe.consumer_wait(q_cons)")
                w("for step in range(0, n_it, 1, unroll=1):")
                with w.block():
                    w("k_pipe.consumer_wait(k_cons)")
                    w("k_st = k_cons.index")
                    w("s_pipe.producer_acquire(s_prod)")
                    w("mma_ss.set(tcgen05.Field.ACCUMULATE, False)")
                    w("for ki in cutlass.range_constexpr(cute.size(rQ, mode=[2])):")
                    with w.block():
                        w("cute.gemm(mma_ss, tStS, rQ[None, None, ki, 0], rK[None, None, ki, k_st], tStS)")
                        w("mma_ss.set(tcgen05.Field.ACCUMULATE, True)")
                    w("s_pipe.producer_commit(s_prod)")
                    w("s_prod.advance()")
                    w("k_pipe.consumer_release(k_cons)")
                    w("k_cons.advance()")

                    w("v_pipe.consumer_wait(v_cons)")
                    w("v_st = v_cons.index")
                    w("p_pipe.consumer_wait(p_cons)")
                    w("o_pipe.producer_acquire(o_prod)")
                    w("mma_ts.set(tcgen05.Field.ACCUMULATE, step > Int32(0))")
                    w("for ki in cutlass.range_constexpr(cute.size(tPtP, mode=[2])):")
                    with w.block():
                        w("cute.gemm(mma_ts, tOtO, tPtP[None, None, ki], rV[None, None, ki, v_st], tOtO)")
                        w("mma_ts.set(tcgen05.Field.ACCUMULATE, True)")
                    w("o_pipe.producer_commit(o_prod)")
                    w("o_prod.advance()")
                    w("p_pipe.consumer_release(p_cons)")
                    w("p_cons.advance()")
                    w("v_pipe.consumer_release(v_cons)")
                    w("v_cons.advance()")
                if cfg.fwd_pure_tma:
                    w("q_pipe.consumer_release(q_cons)")
                    w("q_cons.advance()")
            w("s_pipe.producer_tail(s_prod)")
            w("o_pipe.producer_tail(o_prod)")

        elif mode == "dq_saved":
            w("rQ = thr_ss.make_fragment_A(sQ)")
            w("rDO = thr_ss.make_fragment_A(sDO)")
            w("rVk = thr_ss.make_fragment_B(sV_k)")
            w("rKk = thr_ss.make_fragment_B(sK_k)")
            w("rKmn = thr_ts.make_fragment_B(sK_mn)")
            w("v_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("k_cons_s = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("k_cons_dq = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("dp_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("s_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("ds_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 2)")
            w("dq_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("if n_it > Int32(0):")
            with w.block():
                w("dq_pipe.producer_acquire(dq_prod)")
                # 1-step software-pipelined loop: issues tDP(step) + tS(step) ahead of tDQ(step-1)
                # using 2-stage tDS[192..256) so MMA and Epilogue run concurrently on every K-tile.
                w("for step in range(0, n_it + Int32(1), 1, unroll=1):")
                with w.block():
                    w("if step < n_it:")
                    with w.block():
                        w("v_pipe.consumer_wait(v_cons)")
                        w("v_st = v_cons.index")
                        w("dp_pipe.producer_acquire(dp_prod)")
                        w("mma_ss.set(tcgen05.Field.ACCUMULATE, False)")
                        w("for ki in cutlass.range_constexpr(cute.size(rDO, mode=[2])):")
                        with w.block():
                            w("cute.gemm(mma_ss, tDP, rDO[None, None, ki, 0], rVk[None, None, ki, v_st], tDP)")
                            w("mma_ss.set(tcgen05.Field.ACCUMULATE, True)")
                        w("dp_pipe.producer_commit(dp_prod)")
                        w("dp_prod.advance()")
                        w("v_pipe.consumer_release(v_cons)")
                        w("v_cons.advance()")

                        w("k_pipe.consumer_wait(k_cons_s)")
                        w("k_s_st = k_cons_s.index")
                        w("s_pipe.producer_acquire(s_prod)")
                        w("mma_ss.set(tcgen05.Field.ACCUMULATE, False)")
                        w("for ki in cutlass.range_constexpr(cute.size(rQ, mode=[2])):")
                        with w.block():
                            w("cute.gemm(mma_ss, tStS, rQ[None, None, ki, 0], rKk[None, None, ki, k_s_st], tStS)")
                            w("mma_ss.set(tcgen05.Field.ACCUMULATE, True)")
                        w("s_pipe.producer_commit(s_prod)")
                        w("s_prod.advance()")
                        w("k_cons_s.advance()")

                    w("if step > Int32(0):")
                    with w.block():
                        w("ds_pipe.consumer_wait(ds_cons)")
                        w("ds_st = ds_cons.index")
                        w("k_dq_st = k_cons_dq.index")
                        w("tDS_cur = cute.make_tensor(cute.recast_ptr(tmem_ptr + Int32(192) + ds_st * Int32(32), dtype=Float16), a_ts_fake.layout)")
                        w("mma_ts.set(tcgen05.Field.ACCUMULATE, step > Int32(1))")
                        w("for ki in cutlass.range_constexpr(cute.size(tDS_cur, mode=[2])):")
                        with w.block():
                            w("cute.gemm(mma_ts, tDQ, tDS_cur[None, None, ki], rKmn[None, None, ki, k_dq_st], tDQ)")
                            w("mma_ts.set(tcgen05.Field.ACCUMULATE, True)")
                        w("ds_pipe.consumer_release(ds_cons)")
                        w("ds_cons.advance()")
                        w("k_pipe.consumer_release(k_cons_dq)")
                        w("k_cons_dq.advance()")
                w("dq_pipe.producer_commit(dq_prod)")
                w("dq_prod.advance()")
            w("dp_pipe.producer_tail(dp_prod)")
            w("s_pipe.producer_tail(s_prod)")
            w("dq_pipe.producer_tail(dq_prod)")

        else:  # dkdv
            w("rK = thr_ss.make_fragment_A(sK)")
            if cfg.do_tma_bf16:
                w("rV = thr_do_ss.make_fragment_A(sV_bf16)")
            else:
                w("rV = thr_ss.make_fragment_A(sV)")
            w("rQk = thr_ss.make_fragment_B(sQ_k)")
            w("rQmn = thr_ts.make_fragment_B(sQ_mn)")
            if cfg.do_tma_bf16:
                w("rDOk = thr_do_ss.make_fragment_B(sDO_k)")
                w("rDOmn = thr_do_ts.make_fragment_B(sDO_mn)")
            else:
                w("rDOk = thr_ss.make_fragment_B(sDO_k)")
                w("rDOmn = thr_ts.make_fragment_B(sDO_mn)")
            do_ss_name = "mma_do_ss" if cfg.do_tma_bf16 else "mma_ss"
            do_ts_name = "mma_do_ts" if cfg.do_tma_bf16 else "mma_ts"
            w("q_cons_st = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("q_cons_dk = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("do_cons_dpt = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("do_cons_dv = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, KV_STAGES)")
            w("st_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("dpt_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("pt_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
            w("dst_cons = pipeline.make_pipeline_state(pipeline.PipelineUserType.Consumer, 1)")
            w("dv_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("dk_prod = pipeline.make_pipeline_state(pipeline.PipelineUserType.Producer, 1)")
            w("if n_it > Int32(0):")
            with w.block():
                w("dv_pipe.producer_acquire(dv_prod)")
                w("dk_pipe.producer_acquire(dk_prod)")
                # 1-step software-pipelined MMA loop (zero extra TMEM cols, zero duplicated gemms):
                # dV(step-1) frees tST -> S^T(step) overlaps with Epilogue's dS(step-1);
                # dK(step-1) frees tDPT -> dP^T(step) overlaps with Epilogue's P(step).
                w("for step in range(0, n_it + Int32(1), 1, unroll=1):")
                with w.block():
                    w("if step > Int32(0):")
                    with w.block():
                        w("pt_pipe.consumer_wait(pt_cons)")
                        w("do_dv_st = do_cons_dv.index")
                        w(f"{do_ts_name}.set(tcgen05.Field.ACCUMULATE, step > Int32(1))")
                        w("for ki in cutlass.range_constexpr(cute.size(tPT, mode=[2])):")
                        with w.block():
                            w(f"cute.gemm({do_ts_name}, tDV, tPT[None, None, ki], rDOmn[None, None, ki, do_dv_st], tDV)")
                            w(f"{do_ts_name}.set(tcgen05.Field.ACCUMULATE, True)")
                        w("pt_pipe.consumer_release(pt_cons)")
                        w("pt_cons.advance()")
                        w("do_pipe.consumer_release(do_cons_dv)")
                        w("do_cons_dv.advance()")

                    w("if step < n_it:")
                    with w.block():
                        w("q_pipe.consumer_wait(q_cons_st)")
                        w("q_st_idx = q_cons_st.index")
                        w("st_pipe.producer_acquire(st_prod)")
                        w("mma_ss.set(tcgen05.Field.ACCUMULATE, False)")
                        w("for ki in cutlass.range_constexpr(cute.size(rK, mode=[2])):")
                        with w.block():
                            w("cute.gemm(mma_ss, tST, rK[None, None, ki, 0], rQk[None, None, ki, q_st_idx], tST)")
                            w("mma_ss.set(tcgen05.Field.ACCUMULATE, True)")
                        w("st_pipe.producer_commit(st_prod)")
                        w("st_prod.advance()")
                        w("q_cons_st.advance()")

                    w("if step > Int32(0):")
                    with w.block():
                        w("dst_pipe.consumer_wait(dst_cons)")
                        w("q_dk_st = q_cons_dk.index")
                        w("mma_ts.set(tcgen05.Field.ACCUMULATE, step > Int32(1))")
                        w("for ki in cutlass.range_constexpr(cute.size(tDST, mode=[2])):")
                        with w.block():
                            w("cute.gemm(mma_ts, tDK, tDST[None, None, ki], rQmn[None, None, ki, q_dk_st], tDK)")
                            w("mma_ts.set(tcgen05.Field.ACCUMULATE, True)")
                        w("dst_pipe.consumer_release(dst_cons)")
                        w("dst_cons.advance()")
                        w("q_pipe.consumer_release(q_cons_dk)")
                        w("q_cons_dk.advance()")

                    w("if step < n_it:")
                    with w.block():
                        w("do_pipe.consumer_wait(do_cons_dpt)")
                        w("do_dpt_idx = do_cons_dpt.index")
                        w("dpt_pipe.producer_acquire(dpt_prod)")
                        w(f"{do_ss_name}.set(tcgen05.Field.ACCUMULATE, False)")
                        w("for ki in cutlass.range_constexpr(cute.size(rV, mode=[2])):")
                        with w.block():
                            w(f"cute.gemm({do_ss_name}, tDPT, rV[None, None, ki, 0], rDOk[None, None, ki, do_dpt_idx], tDPT)")
                            w(f"{do_ss_name}.set(tcgen05.Field.ACCUMULATE, True)")
                        w("dpt_pipe.producer_commit(dpt_prod)")
                        w("dpt_prod.advance()")
                        w("do_cons_dpt.advance()")
                w("dv_pipe.producer_commit(dv_prod)")
                w("dv_prod.advance()")
                w("dk_pipe.producer_commit(dk_prod)")
                w("dk_prod.advance()")
            w("st_pipe.producer_tail(st_prod)")
            w("dpt_pipe.producer_tail(dpt_prod)")
            w("dv_pipe.producer_tail(dv_prod)")
            w("dk_pipe.producer_tail(dk_prod)")
    w("")


def _emit_host_launcher(
    w,
    cfg: _LowpCfg,
    params_str: str,
    args_str: str,
    tma_args_suffix: str,
    do_mma_args: str,
) -> None:
    """Emit the ``@cute.jit def host(...)`` TMA/MMA descriptor builder and launcher."""
    mode = cfg.mode
    w("@cute.jit")
    w(f"def host({params_str}, stream: cuda.CUstream):")
    with w.block():
        w("mma_ss = bh.make_trivial_tiled_mma(")
        w("    Float16, Float16,")
        w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
        w("    Float32, tcgen05.CtaGroup.ONE, (BM, BN),")
        w(")")
        w("mma_ts = bh.make_trivial_tiled_mma(")
        w("    Float16, Float16,")
        w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
        w("    Float32, tcgen05.CtaGroup.ONE, (BM, BD),")
        w("    a_source=tcgen05.OperandSource.TMEM,")
        w(")")
        w("lay_a = bh.make_smem_layout_a(mma_ss, (BM, BN, BD), Float16, 1)")
        w("lay_bk = bh.make_smem_layout_b(mma_ss, (BM, BN, BD), Float16, KV_STAGES)")
        w("lay_bmn = bh.make_smem_layout_b(mma_ts, (BM, BD, BN), Float16, KV_STAGES)")
        if cfg.do_tma_bf16:
            w("mma_do_ss = bh.make_trivial_tiled_mma(")
            w("    BFloat16, BFloat16,")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.K,")
            w("    Float32, tcgen05.CtaGroup.ONE, (BM, BN),")
            w(")")
            w("mma_do_ts = bh.make_trivial_tiled_mma(")
            w("    BFloat16, BFloat16,")
            w("    cute.nvgpu.OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN,")
            w("    Float32, tcgen05.CtaGroup.ONE, (BM, BD),")
            w("    a_source=tcgen05.OperandSource.TMEM,")
            w(")")
            w("lay_do_a = bh.make_smem_layout_a(mma_do_ss, (BM, BN, BD), BFloat16, 1)")
            w("lay_do_bk = bh.make_smem_layout_b(mma_do_ss, (BM, BN, BD), BFloat16, KV_STAGES)")
            w("lay_do_bmn = bh.make_smem_layout_b(mma_do_ts, (BM, BD, BN), BFloat16, KV_STAGES)")
        w("n_tiles = cute.ceil_div(t_len, 128)")
        w("if n_tiles > Int32(0) and batch_size > Int32(0) and h_q > Int32(0):")
        with w.block():
            seq_h_expr = f"Int32({cfg.ft})" if cfg.ft is not None else "t_len"
            heads_h_expr = f"Int32({cfg.fh})" if cfg.fh is not None else "h_q"
            w(f"seq_h = {seq_h_expr}")
            w(f"heads_h = {heads_h_expr}")
            if cfg.q_tma or cfg.k_tma or cfg.v_tma or cfg.do_tma or cfg.do_dq_tma:
                w("cl_1 = cute.make_layout((1, 1, 1))")
                if cfg.q_tma:
                    s0_q = f"Int32({cfg.fqkv})" if cfg.fqkv > 0 else "cute.assume(q.stride[0], divby=8)"
                    w(f"q_s0 = {s0_q}")
                    w("mQ_4d = cute.make_tensor(q.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(q_s0, 1, 64, seq_h * q_s0)))")
                    if mode == "dkdv":
                        w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mQ_4d, cute.slice_(lay_bk, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                    else:
                        w("tma_q, gQ = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mQ_4d, cute.slice_(lay_a, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                if cfg.k_tma:
                    s0_k = f"Int32({cfg.fqkv})" if cfg.fqkv > 0 else "cute.assume(k.stride[0], divby=8)"
                    w(f"k_s0 = {s0_k}")
                    w("mK_4d = cute.make_tensor(k.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(k_s0, 1, 64, seq_h * k_s0)))")
                    if mode == "dkdv":
                        w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mK_4d, cute.slice_(lay_a, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                    else:
                        w("tma_k, gK = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mK_4d, cute.slice_(lay_bk, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                if cfg.v_tma:
                    s0_v = f"Int32({cfg.fqkv})" if cfg.fqkv > 0 else "cute.assume(v.stride[0], divby=8)"
                    w(f"v_s0 = {s0_v}")
                    if mode == "forward":
                        w("mV_4d = cute.make_tensor(v.iterator, cute.make_layout((64, seq_h, heads_h, batch_size), stride=(1, v_s0, 64, seq_h * v_s0)))")
                        w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_4d, cute.slice_(lay_bmn, (None, None, None, 0)), (BM, BD, BN), mma_ts, cl_1)")
                    elif mode == "dq_saved":
                        w("mV_4d = cute.make_tensor(v.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(v_s0, 1, 64, seq_h * v_s0)))")
                        w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_4d, cute.slice_(lay_bk, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                    else:  # dkdv
                        w("mV_4d = cute.make_tensor(v.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(v_s0, 1, 64, seq_h * v_s0)))")
                        w("tma_v, gV = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mV_4d, cute.slice_(lay_a, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                if cfg.do_tma:
                    s0_do = f"Int32({cfg.fo})" if cfg.fo > 0 else "cute.assume(do.stride[0], divby=8)"
                    w(f"do_s0 = {s0_do}")
                    w("mDO_4d = cute.make_tensor(do.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(do_s0, 1, 64, seq_h * do_s0)))")
                    if cfg.do_tma_bf16:
                        w("tma_do, gDO = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mDO_4d, cute.slice_(lay_do_bk, (None, None, None, 0)), (BM, BN, BD), mma_do_ss, cl_1)")
                    else:
                        w("tma_do, gDO = cute.nvgpu.make_tiled_tma_atom_B(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mDO_4d, cute.slice_(lay_bk, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                if cfg.do_dq_tma:
                    s0_do = f"Int32({cfg.fo})" if cfg.fo > 0 else "cute.assume(do.stride[0], divby=8)"
                    s0_o = f"Int32({cfg.fo})" if cfg.fo > 0 else "cute.assume(out.stride[0], divby=8)"
                    w(f"do_s0 = {s0_do}")
                    w(f"o_s0 = {s0_o}")
                    w("mDO_4d = cute.make_tensor(cute.recast_ptr(do.iterator, dtype=Float16), cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(do_s0, 1, 64, seq_h * do_s0)))")
                    w("tma_do, gDO = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mDO_4d, cute.slice_(lay_a, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
                    w("mO_4d = cute.make_tensor(cute.recast_ptr(out.iterator, dtype=Float16), cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(o_s0, 1, 64, seq_h * o_s0)))")
                    w("tma_out, gO = cute.nvgpu.make_tiled_tma_atom_A(cpasync.CopyBulkTensorTileG2SOp(tcgen05.CtaGroup.ONE), mO_4d, cute.slice_(lay_a, (None, None, None, 0)), (BM, BN, BD), mma_ss, cl_1)")
            # Epilogue 4D TMA S2G descriptors (SW128 for 16-bit tiles, SW64 for FP8 tiles; backward modes only)
            if cfg.tma_dq_s2g or cfg.tma_dkdv_s2g:
                w("lay_epi_16 = cute.make_composed_layout(lay_a.inner, 0, cute.make_layout((BM, BD), stride=(BD, 1)))")
            if cfg.need_fp8_tma:
                w("lay_epi_fp8 = cute.make_composed_layout(cute.make_swizzle(2, 4, 3), 0, cute.make_layout((BM, BD), stride=(BD, 1)))")
            if cfg.tma_dq_s2g:
                s0_dq = f"Int32({cfg.fo})" if cfg.fo > 0 else "cute.assume(dq.stride[0], divby=8)"
                w(f"dq_st_s0 = {s0_dq}")
                w("mDQ_st_4d = cute.make_tensor(dq.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(dq_st_s0, 1, 64, seq_h * dq_st_s0)))")
                w("tma_dq_st, gDQ_st = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mDQ_st_4d, lay_epi_16, (BM, BD))")
            if cfg.tma_dkdv_s2g:
                s0_dk = f"Int32({cfg.fo})" if cfg.fo > 0 else "cute.assume(dk.stride[0], divby=8)"
                s0_dv = f"Int32({cfg.fo})" if cfg.fo > 0 else "cute.assume(dv.stride[0], divby=8)"
                w(f"dk_st_s0 = {s0_dk}")
                w(f"dv_st_s0 = {s0_dv}")
                w("mDK_st_4d = cute.make_tensor(dk.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(dk_st_s0, 1, 64, seq_h * dk_st_s0)))")
                w("mDV_st_4d = cute.make_tensor(dv.iterator, cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(dv_st_s0, 1, 64, seq_h * dv_st_s0)))")
                w("tma_dk_st, gDK_st = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mDK_st_4d, lay_epi_16, (BM, BD))")
                w("tma_dv_st, gDV_st = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mDV_st_4d, lay_epi_16, (BM, BD))")
            if cfg.tma_qr_s2g:
                s0_qr = f"Int32({cfg.fqkv})" if cfg.fqkv > 0 else "cute.assume(mx_qr.stride[0], divby=16)"
                w(f"qr_st_s0 = {s0_qr}")
                w("mQR_st_4d = cute.make_tensor(cute.recast_ptr(mx_qr.iterator, dtype=Uint8), cute.make_layout((seq_h, 64, Int32(3) * heads_h, batch_size), stride=(qr_st_s0, 1, 64, seq_h * qr_st_s0)))")
                w("tma_qr_st, gQR_st = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mQR_st_4d, lay_epi_fp8, (BM, BD))")
            if cfg.tma_qc_s2g:
                s0_qc = f"Int32({cfg.fqkv})" if cfg.fqkv > 0 else "cute.assume(mx_qc.stride[0], divby=16)"
                w(f"qc_st_s0 = {s0_qc}")
                w("mQC_st_4d = cute.make_tensor(cute.recast_ptr(mx_qc.iterator, dtype=Uint8), cute.make_layout((seq_h, 64, Int32(3) * heads_h, batch_size), stride=(qc_st_s0, 1, 64, seq_h * qc_st_s0)))")
                w("tma_qc_st, gQC_st = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mQC_st_4d, lay_epi_fp8, (BM, BD))")
            if cfg.tma_oqc_s2g:
                s0_oqc = f"Int32({cfg.fo})" if cfg.fo > 0 else "cute.assume(o_qc.stride[0], divby=16)"
                w(f"oqc_st_s0 = {s0_oqc}")
                w("mOQC_st_4d = cute.make_tensor(cute.recast_ptr(o_qc.iterator, dtype=Uint8), cute.make_layout((seq_h, 64, heads_h, batch_size), stride=(oqc_st_s0, 1, 64, seq_h * oqc_st_s0)))")
                w("tma_oqc_st, gOQC_st = cpasync.make_tiled_tma_atom(cpasync.CopyBulkTensorTileS2GOp(), mOQC_st_4d, lay_epi_fp8, (BM, BD))")
            w(f"kernel({args_str}{tma_args_suffix}, mma_ss, mma_ts, lay_a, lay_bk, lay_bmn{do_mma_args}).launch(")
            w("    grid=[n_tiles, batch_size, h_q], block=[TC_THREADS, 1, 1], cluster=(1, 1, 1), stream=stream,")
            w(")")


def emit_tcgen05_attn_lowp(
    w,
    prog,
    plan,
    params_str: str,
    args_str: str,
    *,
    spec: dict[str, Any] | None = None,
    allow_racy: bool = False,
) -> None:
    """Emit the 9-warp (288-thread) ``cta_group=1`` ``tcgen05`` low-precision attention module body."""
    lowp_spec = _resolve_lowp_spec(prog, plan, spec)
    tc_spec = build_tcgen05_attn_lowp_spec(prog, plan, spec=lowp_spec)
    tc_spec.verify(allow_racy=allow_racy, stage_cap=None)

    cfg = _build_lowp_cfg(lowp_spec, plan)
    mode = cfg.mode
    rmap = tc_spec.res_map()

    _emit_device_helpers(w, mode=mode, spec=lowp_spec, kv_stages=cfg.kv_stages)
    w(f"TMEM_COLS = {tc_spec.tmem_cols}")
    w(f"TC_THREADS = {tc_spec.total_threads}")
    w("")

    tma_k_params: list[str] = []
    tma_k_args: list[str] = []
    for enabled, p_str, a_str in (
        (cfg.q_tma, "tma_q: cute.CopyAtom, mQ: cute.Tensor", "tma_q, gQ"),
        (cfg.k_tma, "tma_k: cute.CopyAtom, mK: cute.Tensor", "tma_k, gK"),
        (cfg.v_tma, "tma_v: cute.CopyAtom, mV: cute.Tensor", "tma_v, gV"),
        (cfg.do_tma or cfg.do_dq_tma, "tma_do: cute.CopyAtom, mDO: cute.Tensor", "tma_do, gDO"),
        (cfg.do_dq_tma, "tma_out: cute.CopyAtom, mO: cute.Tensor", "tma_out, gO"),
        (cfg.tma_dq_s2g, "tma_dq_st: cute.CopyAtom, mDQ_st: cute.Tensor", "tma_dq_st, gDQ_st"),
        (cfg.tma_dkdv_s2g, "tma_dk_st: cute.CopyAtom, mDK_st: cute.Tensor, tma_dv_st: cute.CopyAtom, mDV_st: cute.Tensor", "tma_dk_st, gDK_st, tma_dv_st, gDV_st"),
        (cfg.tma_qr_s2g, "tma_qr_st: cute.CopyAtom, mQR_st: cute.Tensor", "tma_qr_st, gQR_st"),
        (cfg.tma_qc_s2g, "tma_qc_st: cute.CopyAtom, mQC_st: cute.Tensor", "tma_qc_st, gQC_st"),
        (cfg.tma_oqc_s2g, "tma_oqc_st: cute.CopyAtom, mOQC_st: cute.Tensor", "tma_oqc_st, gOQC_st"),
        (cfg.need_fp8_tma, "lay_epi_fp8: cute.ComposedLayout", "lay_epi_fp8"),
    ):
        if enabled:
            tma_k_params.append(p_str)
            tma_k_args.append(a_str)
    tma_params_suffix = (", " + ", ".join(tma_k_params)) if tma_k_params else ""
    tma_args_suffix = (", " + ", ".join(tma_k_args)) if tma_k_args else ""
    do_mma_params = (
        ", mma_do_ss: cute.TiledMma, mma_do_ts: cute.TiledMma, "
        "lay_do_a: cute.ComposedLayout, lay_do_bk: cute.ComposedLayout, lay_do_bmn: cute.ComposedLayout"
        if cfg.do_tma_bf16 else ""
    )
    do_mma_args = ", mma_do_ss, mma_do_ts, lay_do_a, lay_do_bk, lay_do_bmn" if cfg.do_tma_bf16 else ""

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(
            f"def kernel({params_str}{tma_params_suffix}, "
            "mma_ss: cute.TiledMma, mma_ts: cute.TiledMma, "
            f"lay_a: cute.ComposedLayout, lay_bk: cute.ComposedLayout, lay_bmn: cute.ComposedLayout{do_mma_params}):"
        )
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("bidx, batch, head = cute.arch.block_idx()")
            w("warp_id = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
            if cfg.q_tma or cfg.k_tma or cfg.v_tma or cfg.do_tma or cfg.do_dq_tma:
                w("if warp_id == 5:")
                with w.block():
                    if cfg.q_tma:
                        w("cpasync.prefetch_descriptor(tma_q)")
                    if cfg.k_tma:
                        w("cpasync.prefetch_descriptor(tma_k)")
                    if cfg.v_tma:
                        w("cpasync.prefetch_descriptor(tma_v)")
                    if cfg.do_tma or cfg.do_dq_tma:
                        w("cpasync.prefetch_descriptor(tma_do)")
                    if cfg.do_dq_tma:
                        w("cpasync.prefetch_descriptor(tma_out)")
            w(f"seq = Int32({cfg.ft})" if cfg.ft is not None else "seq = t_len")
            w(f"heads = Int32({cfg.fh})" if cfg.fh is not None else "heads = h_q")
            w(f"sc_val = Float32({cfg.fscale!r})" if cfg.fscale is not None else "sc_val = scale")
            if mode != "forward":
                if cfg.fgf is not None:
                    w(f"gf_val = Float32({cfg.fgf!r})")
                    w(f"inv_gf_val = Float32({1.0 / cfg.fgf!r})")
                else:
                    w("gf_val = grad_factor")
                    w("inv_gf_val = Float32(1.0) / grad_factor")
            w("log2_scale = sc_val * Float32(LOG2_E)")
            w("batch_base = batch * seq")
            w("bh = batch * heads + head")
            if mode != "dkdv":
                if cfg.ft is not None:
                    w(f"owned = Int32({(cfg.ft + 127) // 128 - 1}) - bidx")
                else:
                    w("owned = cute.ceil_div(seq, 128) - Int32(1) - bidx")
            else:
                w("owned = bidx")
            _emit_static_views(w, mode=mode, spec=lowp_spec)
            w("")

            _emit_storage_and_pipelines(w, cfg)
            _emit_prologue(w, cfg)

            # ---- TMEM allocation & views
            w("tmem_bar = pipeline.NamedBarrier(barrier_id=2, num_threads=TC_THREADS)")
            w("tmem = utils.TmemAllocator(storage.tmem_buf, barrier_for_retrieve=tmem_bar, allocator_warp_id=4, is_two_cta=False)")
            w("tmem.allocate(TMEM_COLS)")
            w("tmem.relinquish_alloc_permit()")
            w("tmem.wait_for_alloc()")
            w("tmem_ptr = tmem.retrieve_ptr(Float32)")
            w("")

            # Loop range calculation (uniform across all warps!)
            if mode in ("forward", "dq_saved"):
                w("q_start = owned * Int32(128)")
                w("kb_end = cute.ceil_div(cutlass.min(q_start + Int32(128), seq), 64)")
                if cfg.masked:
                    w(f"lo_first = {_lo_expr('q_start', cfg.has_bounds, cfg.has_win)}")
                    w("if lo_first < Int32(0):")
                    with w.block():
                        w("lo_first = Int32(0)")
                    w("kb_start = lo_first // Int32(64)")
                    w(f"lo_last = {_lo_expr('cutlass.min(q_start + Int32(127), seq - Int32(1))', cfg.has_bounds, cfg.has_win)}")
                else:
                    w("kb_start = Int32(0)")
                w("n_it = cutlass.max(Int32(0), kb_end - kb_start)")
            else:  # dkdv
                w("k_start = owned * Int32(128)")
                w("qb_start = owned * Int32(2)")
                if cfg.masked:
                    w(f"hi_pos = {_hi_expr('cutlass.min(k_start + Int32(127), seq - Int32(1))', cfg.has_bounds, cfg.has_win)}")
                    w("qb_end = hi_pos // Int32(64) + Int32(1)")
                else:
                    w("qb_end = cute.ceil_div(seq, 64)")
                w("n_it = cutlass.max(Int32(0), qb_end - qb_start)")
            w("")

            # TMEM tensor descriptors
            w("c_shape = mma_ss.partition_shape_C((BM, BN))")
            w("c_fake = mma_ss.make_fragment_C(c_shape)")
            w("a_ts_shape = mma_ts.partition_shape_A((BM, BN))")
            w("a_ts_fake = mma_ts.make_fragment_A(a_ts_shape)")
            if mode == "forward":
                w(f"tStS = cute.make_tensor(tmem_ptr + {rmap['tS'].col_start}, c_fake.layout)")
                w(f"tOtO = cute.make_tensor(tmem_ptr + {rmap['tO'].col_start}, c_fake.layout)")
                w(f"tPtP = cute.make_tensor(cute.recast_ptr(tmem_ptr + {rmap['tP'].col_start}, dtype=Float16), a_ts_fake.layout)")
            elif mode == "dq_saved":
                w(f"tDP = cute.make_tensor(tmem_ptr + {rmap['tDP'].col_start}, c_fake.layout)")
                w(f"tStS = cute.make_tensor(tmem_ptr + {rmap['tS'].col_start}, c_fake.layout)")
                w(f"tDQ = cute.make_tensor(tmem_ptr + {rmap['tDQ'].col_start}, c_fake.layout)")
            else:  # dkdv
                w(f"tST = cute.make_tensor(tmem_ptr + {rmap['tST'].col_start}, c_fake.layout)")
                w(f"tDPT = cute.make_tensor(tmem_ptr + {rmap['tDPT'].col_start}, c_fake.layout)")
                w(f"tDV = cute.make_tensor(tmem_ptr + {rmap['tDV'].col_start}, c_fake.layout)")
                w(f"tDK = cute.make_tensor(tmem_ptr + {rmap['tDK'].col_start}, c_fake.layout)")
                if cfg.do_tma_bf16:
                    w("a_ts_do_shape = mma_do_ts.partition_shape_A((BM, BN))")
                    w("a_ts_do_fake = mma_do_ts.make_fragment_A(a_ts_do_shape)")
                    w(f"tPT = cute.make_tensor(cute.recast_ptr(tmem_ptr + {rmap['tPT'].col_start}, dtype=BFloat16), a_ts_do_fake.layout)")
                else:
                    w(f"tPT = cute.make_tensor(cute.recast_ptr(tmem_ptr + {rmap['tPT'].col_start}, dtype=Float16), a_ts_fake.layout)")
                w(f"tDST = cute.make_tensor(cute.recast_ptr(tmem_ptr + {rmap['tDST'].col_start}, dtype=Float16), a_ts_fake.layout)")
            w("")

            _emit_loader_role(w, cfg)
            _emit_mma_role(w, cfg)

            # Role 0: Epilogue warps (warps 0..3, 128 threads = 1 thread per row!)
            w("else:")
            with w.block():
                if mode == "forward":
                    _emit_epilogue_forward(w, lowp_spec, has_bounds=cfg.has_bounds, has_win=cfg.has_win, masked=cfg.masked, fo=cfg.fo)
                elif mode == "dq_saved":
                    _emit_epilogue_dq_saved(w, lowp_spec, has_bounds=cfg.has_bounds, has_win=cfg.has_win, masked=cfg.masked, fo=cfg.fo)
                else:
                    _emit_epilogue_dkdv(
                        w, lowp_spec,
                        has_bounds=cfg.has_bounds, has_win=cfg.has_win, masked=cfg.masked, fo=cfg.fo,
                        do_tma=cfg.do_tma, do_tma_bf16=cfg.do_tma_bf16, kv_stages=cfg.kv_stages,
                    )
            w("")
            w("cute.arch.sync_threads()")
            w("tmem.free(tmem_ptr)")
        w("")

        _emit_host_launcher(w, cfg, params_str, args_str, tma_args_suffix, do_mma_args)
        w("")
        w("return host")
    w("")
