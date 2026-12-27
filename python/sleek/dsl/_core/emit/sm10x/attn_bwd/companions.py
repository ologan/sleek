# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Companion preprocess and postprocess kernels for SM100/SM103 ``tcgen05``
causal GQA attention backward (Layer 5).

Provides both pure data-flow ``@kernel`` companion programs (v1 compatibility)
and fused PDL / fragment-order v2 companion CuTe DSL module emitters:
  - ``attn_bwd_preprocess_program``
  - ``attn_bwd_dq_postprocess_program``
  - ``emit_attn_bwd_preprocess_module``
  - ``emit_attn_bwd_dq_postprocess_module``
  - ``emit_attn_bwd_dkv_postprocess_module``

Pure Python standard library only (Layer 5; zero third-party imports).
"""
from ....base import EmitError
from ...sm12x.gemm import HEADER, _W
from ....lang import BF16, F32, ex, f32
from ....mathform import dims, kernel
from ....ws.tcgen05_attn_bwd import ATTN_BWD_VALID_HEAD_DIMS

GEN = "sleek.dsl.tcgen05_attn_bwd v2"
LOG2_E_F32 = 1.4426950408889634


# --------------------------------------------------------------------------- Pure data-flow companion kernels (v1 compat)
def attn_bwd_preprocess_program(
    head_dim: int,
    *,
    target: str = "sm_100f",
    name: str | None = None,
):
    """Build a pure data-flow ``@kernel`` computing ``delta = rowsum(f32(do) * f32(o))``."""
    d_val = int(head_dim)
    if d_val not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError(
            "E-SHAPE",
            f"attn_bwd_preprocess_program supports head_dim in {sorted(ATTN_BWD_VALID_HEAD_DIMS)}, got {head_dim}",
            None,
            "use head_dim=64, head_dim=128, or head_dim=256",
        )
    N, D = dims(N=None, D=d_val)
    kname = name or f"attn_bwd_preprocess_d{d_val}"

    @kernel(name=kname, target=target)
    def _pre(do: BF16[N, D], o: BF16[N, D]):
        return {"delta": F32(ex.sum(f32(do) * f32(o), axis=-1))}

    return _pre


def attn_bwd_dq_postprocess_program(
    head_dim: int,
    *,
    scale_in_post: bool = False,
    target: str = "sm_100f",
    name: str | None = None,
):
    """Build a pure data-flow ``@kernel`` converting FP32 ``dq_accum`` to BF16 ``dq``."""
    d_val = int(head_dim)
    if d_val not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError(
            "E-SHAPE",
            f"attn_bwd_dq_postprocess_program supports head_dim in {sorted(ATTN_BWD_VALID_HEAD_DIMS)}, got {head_dim}",
            None,
            "use head_dim=64, head_dim=128, or head_dim=256",
        )
    N, D = dims(N=None, D=d_val)
    kname = name or f"attn_bwd_dq_postprocess_d{d_val}"

    if scale_in_post:
        @kernel(name=kname, target=target)
        def _post_sc(dq_accum: F32[N, D], sm_scale: F32.scalar):
            return {"dq": BF16(dq_accum * sm_scale)}

        return _post_sc

    @kernel(name=kname, target=target)
    def _post(dq_accum: F32[N, D]):
        return {"dq": BF16(dq_accum)}

    return _post



# --------------------------------------------------------------------------- v2 Companion Kernels (Fused Preprocess + Fragment-Order Postprocess)
def emit_attn_bwd_preprocess_module(
    *,
    head_dim: int,
    cta_group: int = 1,
    zero_sem: bool = True,
    zero_dkv: bool = False,
    use_pdl: bool = True,
    pack_gqa_5d: bool = False,
    dq_fp16: bool = False,
    fixed_shift_bwd: bool = False,
    from_thd: bool = False,
    qkv_dtype: str = "bfloat16",
    target: str = "sm_100f",
    name: str | None = None,
) -> str:
    """Emit fused PDL-enabled v2.4 backward preprocess kernel computing:
      - ``delta[b, h_q, t] = rowsum(f32(do) * f32(o))`` (or pre-packed 5D GQA interleaved order
        ``[b, h_q//2, qb64*128 + rr]`` when ``pack_gqa_5d=True``)
      - ``lse_log2`` (same layout)
      - zeroing ``dq_accum`` (``Float16`` when ``dq_fp16=True``, else ``Float32``)
      - optionally zeroing ``dq_sem`` (``zero_sem=True``) and ``dk_accum``/``dv_accum`` (``zero_dkv=True``)
      - when ``fixed_shift_bwd=True``: also writes normalized ``do_out = bf16(do * exp2(-lse_log2))``
        and ``delta = rowsum(f32(do_out) * f32(o))`` so the backward mainloop skips ``sLSE`` loads!
    """
    d_val = int(head_dim)
    cg = int(cta_group)
    if d_val not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError("E-SHAPE", f"head_dim must be in {{64, 128, 256}}, got {head_dim}", None, "use 64, 128, or 256")
    if d_val == 256 and (cg != 1 or pack_gqa_5d or dq_fp16 or fixed_shift_bwd):
        raise EmitError(
            "E-SHAPE",
            "D=256 preprocess supports cta_group=1 with standard 4D FP32 dq_accum",
            None,
            "use cta_group=1, pack_gqa_5d=False, dq_fp16=False, fixed_shift_bwd=False for head_dim=256",
        )
    is_f16 = str(qkv_dtype) in ("float16", "f16")
    qkv_ct = "Float16" if is_f16 else "BFloat16"
    cvt_ptx = "cvt.rn.f16x2.f32" if is_f16 else "cvt.rn.bf16x2.f32"
    kname = name or (
        f"attn_bwd_preprocess_v2_d{d_val}_{cg}cta"
        + ("_f16" if is_f16 else "")
        + ("_pgqa5d" if pack_gqa_5d else "")
        + ("_dqf16" if dq_fp16 else "")
        + ("_fs" if fixed_shift_bwd else "")
        + ("_thd" if from_thd else "")
    )
    w = _W()
    w(HEADER.format(gen=GEN, name=kname, phash="preprocess_v2", nhash="preprocess_v2").rstrip())
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("import cuda.bindings.driver as cuda")
    w("from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32")
    w("")
    w(f"BD = {d_val}")
    w(f"CTA_GROUP = {cg}")
    w(f"LOG2_E = {LOG2_E_F32!r}")
    w(f"ZERO_SEM = {bool(zero_sem)!r}")
    w(f"ZERO_DKV = {bool(zero_dkv)!r}")
    w(f"USE_PDL = {bool(use_pdl)!r}")
    w(f"PACK_GQA_5D = {bool(pack_gqa_5d)!r}")
    w(f"DQ_FP16 = {bool(dq_fp16)!r}")
    w(f"FIXED_SHIFT_BWD = {bool(fixed_shift_bwd)!r}")
    w("")
    if fixed_shift_bwd:
        w("@cute.jit")
        w("def _ex2_hw(a: Float32) -> Float32:")
        with w.block():
            w("return cute.arch.inline_ptx('ex2.approx.ftz.f32 {$w0}, {$r0};', write_only_types=[Float32], read_only_args=[a], has_side_effects=False)")
        w("")
        w("@cute.jit")
        w("def _cvt_bf16x2(lo: Float32, hi: Float32) -> Uint32:")
        with w.block():
            w(f"return cute.arch.inline_ptx('{cvt_ptx} {{$w0}}, {{$r1}}, {{$r0}};', write_only_types=[Uint32], read_only_args=[lo, hi], has_side_effects=False)")
        w("")
    params = [
        "do: cute.Tensor", "o: cute.Tensor", "lse: cute.Tensor",
        "delta: cute.Tensor", "lse_log2: cute.Tensor", "dq_accum: cute.Tensor",
    ]
    args = ["do", "o", "lse", "delta", "lse_log2", "dq_accum"]
    if fixed_shift_bwd:
        params.append("do_out: cute.Tensor")
        args.append("do_out")
    if zero_sem:
        params.append("dq_sem: cute.Tensor")
        args.append("dq_sem")
    if zero_dkv:
        params.extend(["dk_accum: cute.Tensor", "dv_accum: cute.Tensor"])
        args.extend(["dk_accum", "dv_accum"])
    params.extend(["batch_size: Int32", "t_len: Int32", "h_q: Int32", "h_kv: Int32"])
    args.extend(["batch_size", "t_len", "h_q", "h_kv"])
    pdl_arg = ", use_pdl=True" if use_pdl else ""

    is_d256 = (d_val == 256)
    bn_q = 64 if is_d256 else 128
    vecs_per_row = d_val // 8
    rows_per_pass = 256 // vecs_per_row
    n_passes = bn_q // rows_per_pass
    vec_shift = vecs_per_row.bit_length() - 1
    v4_per_row = d_val // 4
    z_rows_per_pass = 256 // v4_per_row
    z_passes = bn_q // z_rows_per_pass
    v4_shift = v4_per_row.bit_length() - 1

    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w(f"def kernel({', '.join(params)}):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("qb, h_q_idx, batch = cute.arch.block_idx()")
            if pack_gqa_5d:
                w("qb_end = (t_len + Int32(63)) // Int32(64)")
                w("h_grid = h_q // Int32(2)")
            elif is_d256:
                w("qb_end = (t_len + Int32(63)) // Int32(64)")
                w("h_grid = h_q")
            else:
                w("qb_end = (t_len + Int32(127)) // Int32(128)")
                w("h_grid = h_q")
            w(f"lane_v = tidx & Int32({vecs_per_row - 1})")
            w(f"row_in_p = tidx >> Int32({vec_shift})")
            w("do_base = do.iterator.toint()")
            w("o_base = o.iterator.toint()")
            if fixed_shift_bwd:
                w("do_out_base = do_out.iterator.toint()")
                w("do_out_s0 = Int64(do_out.stride[0])")
                w("do_out_s1 = Int64(do_out.stride[1])")
                w("do_out_s2 = Int64(do_out.stride[2])")
            w("do_s0 = Int64(do.stride[0])")
            w("do_s1 = Int64(do.stride[1])")
            w("do_s2 = Int64(do.stride[2])")
            if from_thd:
                w("o_s0 = Int64(o.stride[0])")
            else:
                w("o_s0 = Int64(o.stride[0])")
                w("o_s1 = Int64(o.stride[1])")
                w("o_s2 = Int64(o.stride[2])")
            w(f"r_do = cute.make_rmem_tensor((8,), {qkv_ct})")
            w(f"r_o = cute.make_rmem_tensor((8,), {qkv_ct})")
            if fixed_shift_bwd:
                w("r_do_u32 = cute.make_rmem_tensor((4,), Uint32)")
                w(f"r_do_bf = cute.make_tensor(cute.recast_ptr(r_do_u32.iterator, dtype={qkv_ct}), cute.make_layout((8,)))")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w(f"for rp in cutlass.range_constexpr({n_passes}):")
            with w.block():
                w(f"rr = Int32(rp * {rows_per_pass}) + row_in_p")
                if pack_gqa_5d:
                    w("q_idx = qb * Int32(64) + (rr >> Int32(1))")
                    w("h_eff = h_q_idx * Int32(2) + (rr & Int32(1))")
                    w("stat_idx = qb * Int32(128) + rr")
                else:
                    w(f"q_idx = qb * Int32({bn_q}) + rr")
                    w("h_eff = h_q_idx")
                    w("stat_idx = q_idx")
                w("acc = Float32(0.0)")
                w("if q_idx < t_len:")
                with w.block():
                    w("do_off = Int64(batch) * do_s0 + Int64(h_eff) * do_s1 + Int64(q_idx) * do_s2 + Int64(lane_v * Int32(8))")
                    if from_thd:
                        w("o_off = Int64(q_idx) * o_s0 + Int64(h_eff * BD + lane_v * Int32(8))")
                    else:
                        w("o_off = Int64(batch) * o_s0 + Int64(h_eff) * o_s1 + Int64(q_idx) * o_s2 + Int64(lane_v * Int32(8))")
                    w(f"p_do = cute.make_ptr({qkv_ct}, do_base + do_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w(f"p_o = cute.make_ptr({qkv_ct}, o_base + o_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(cute.make_tensor(p_do, cute.make_layout((8,))), r_do)")
                    w("cute.autovec_copy(cute.make_tensor(p_o, cute.make_layout((8,))), r_o)")
                    if fixed_shift_bwd:
                        w("l_sc = _ex2_hw(-lse[batch, h_eff, q_idx] * Float32(LOG2_E))")
                        w("for j2 in cutlass.range_constexpr(4):")
                        with w.block():
                            w("d0 = Float32(r_do[j2 * 2]) * l_sc")
                            w("d1 = Float32(r_do[j2 * 2 + 1]) * l_sc")
                            w("r_do_u32[j2] = _cvt_bf16x2(d0, d1)")
                        w("do_o_off = Int64(batch) * do_out_s0 + Int64(h_eff) * do_out_s1 + Int64(q_idx) * do_out_s2 + Int64(lane_v * Int32(8))")
                        w(f"p_do_o = cute.make_ptr({qkv_ct}, do_out_base + do_o_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        w("cute.autovec_copy(r_do_bf, cute.make_tensor(p_do_o, cute.make_layout((8,))))")
                        w("for j in cutlass.range_constexpr(8):")
                        with w.block():
                            w("acc = acc + Float32(r_do_bf[j]) * Float32(r_o[j])")
                    else:
                        w("for j in cutlass.range_constexpr(8):")
                        with w.block():
                            w("acc = acc + Float32(r_do[j]) * Float32(r_o[j])")
                shfl_off = vecs_per_row // 2
                while shfl_off >= 1:
                    w(f"acc = acc + cute.arch.shuffle_sync_bfly(acc, offset={shfl_off})")
                    shfl_off //= 2
                w("if lane_v == Int32(0):")
                with w.block():
                    if pack_gqa_5d:
                        w("del_flat = ((Int64(batch) * Int64(h_grid) + Int64(h_q_idx)) * Int64(qb_end) + Int64(qb)) * Int64(128) + Int64(rr)")
                        w("cute.make_tensor(delta.iterator + del_flat, cute.make_layout((1,)))[0] = acc if q_idx < t_len else Float32(0.0)")
                    elif is_d256:
                        w("if q_idx < t_len:")
                        with w.block():
                            w("delta[batch, h_q_idx, stat_idx] = acc")
                    else:
                        w("delta[batch, h_q_idx, stat_idx] = acc if q_idx < t_len else Float32(0.0)")
            # Coalesced lse -> lse_log2 (bn_q contiguous floats, pre-packed when pack_gqa_5d=True)
            w(f"if tidx < Int32({bn_q}):")
            with w.block():
                if pack_gqa_5d:
                    w("q_lse = qb * Int32(64) + (tidx >> Int32(1))")
                    w("h_lse = h_q_idx * Int32(2) + (tidx & Int32(1))")
                    w("lse_flat = ((Int64(batch) * Int64(h_grid) + Int64(h_q_idx)) * Int64(qb_end) + Int64(qb)) * Int64(128) + Int64(tidx)")
                    w("lse_raw = lse[batch, h_lse, q_lse] if q_lse < t_len else Float32(0.0)")
                    w("lse_val = (lse_raw * Float32(LOG2_E)) if (q_lse < t_len and (lse_raw > -Float32.inf)) else Float32(0.0)")
                    w("cute.make_tensor(lse_log2.iterator + lse_flat, cute.make_layout((1,)))[0] = lse_val")
                else:
                    w(f"q_lse = qb * Int32({bn_q}) + tidx")
                    w("if q_lse < t_len:")
                    with w.block():
                        if from_thd:
                            w("lse_raw = lse[q_lse, h_q_idx]")
                        else:
                            w("lse_raw = lse[batch, h_q_idx, q_lse]")
                        w("lse_log2[batch, h_q_idx, q_lse] = (lse_raw * Float32(LOG2_E)) if (lse_raw > -Float32.inf) else Float32(0.0)")
                    if not is_d256:
                        w("else:")
                        with w.block():
                            w("lse_log2[batch, h_q_idx, q_lse] = Float32(0.0)")
            # Vectorized 128-bit coalesced zeroing of this Q-tile's dq_accum block (half size when dq_fp16=True!)
            w("z4 = cute.make_rmem_tensor((4,), Float32)")
            w("z4.fill(Float32(0.0))")
            w("dq_base = dq_accum.iterator.toint()")
            if is_d256:
                # D=256 uses row-major [B, Hq, T, 256] FP32 dq_accum (4D hardware TMA bulk reduce -> arbitrary T!)
                w(f"zdq_col4 = tidx & Int32({v4_per_row - 1})")
                w(f"zdq_row_in_p = tidx >> Int32({v4_shift})")
                w("zdq_bh = Int64(batch) * Int64(dq_accum.stride[0]) + Int64(h_q_idx) * Int64(dq_accum.stride[1]) + Int64(zdq_col4 * Int32(4))")
                w("zdq_s2 = Int64(dq_accum.stride[2])")
                w(f"for z_i in cutlass.range_constexpr({z_passes}):")
                with w.block():
                    w(f"q_zdq = qb * Int32({bn_q}) + Int32(z_i * {z_rows_per_pass}) + zdq_row_in_p")
                    w("if q_zdq < t_len:")
                    with w.block():
                        w("elem_off = zdq_bh + Int64(q_zdq) * zdq_s2")
                        w("p_z = cute.make_ptr(Float32, dq_base + elem_off * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                        w("cute.autovec_copy(z4, cute.make_tensor(p_z, cute.make_layout((4,))))")
            elif dq_fp16:
                w(f"tile_off_f32 = (Int64(batch) * Int64(h_grid) + Int64(h_q_idx)) * Int64(qb_end) * Int64({64 * d_val}) + Int64(qb) * Int64({64 * d_val})")
                w(f"for z_i in cutlass.range_constexpr({d_val // 16}):")
                with w.block():
                    w("elem_off = tile_off_f32 + Int64(z_i * 1024) + Int64(tidx * 4)")
                    w("p_z = cute.make_ptr(Float32, dq_base + elem_off * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(z4, cute.make_tensor(p_z, cute.make_layout((4,))))")
            else:
                w(f"tile_off = (Int64(batch) * Int64(h_grid) + Int64(h_q_idx)) * Int64(qb_end) * Int64({128 * d_val}) + Int64(qb) * Int64({128 * d_val})")
                w(f"for z_i in cutlass.range_constexpr({d_val // 8}):")
                with w.block():
                    w("elem_off = tile_off + Int64(z_i * 1024) + Int64(tidx * 4)")
                    w("p_z = cute.make_ptr(Float32, dq_base + elem_off * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                    w("cute.autovec_copy(z4, cute.make_tensor(p_z, cute.make_layout((4,))))")
            if zero_sem:
                w("if tidx == Int32(0):")
                with w.block():
                    if pack_gqa_5d:
                        if cg == 2:
                            w("sem_flat = ((Int64(batch) * Int64(h_grid) + Int64(h_q_idx)) * Int64(qb_end) + Int64(qb)) * Int64(2)")
                            w("cute.make_tensor(dq_sem.iterator + sem_flat, cute.make_layout((2,)))[0] = Int32(0)")
                            w("cute.make_tensor(dq_sem.iterator + sem_flat, cute.make_layout((2,)))[1] = Int32(0)")
                        else:
                            w("sem_flat = (Int64(batch) * Int64(h_grid) + Int64(h_q_idx)) * Int64(qb_end) + Int64(qb)")
                            w("cute.make_tensor(dq_sem.iterator + sem_flat, cute.make_layout((1,)))[0] = Int32(0)")
                    elif cg == 2:
                        w("dq_sem[batch, h_q_idx, qb, Int32(0)] = Int32(0)")
                        w("dq_sem[batch, h_q_idx, qb, Int32(1)] = Int32(0)")
                    else:
                        w("dq_sem[batch, h_q_idx, qb] = Int32(0)")
            if zero_dkv:
                w("if h_q_idx < h_kv:")
                with w.block():
                    w(f"z_col4 = tidx & Int32({v4_per_row - 1})")
                    w(f"z_row_in_p = tidx >> Int32({v4_shift})")
                    w("dk_base = dk_accum.iterator.toint()")
                    w("dv_base = dv_accum.iterator.toint()")
                    w("dk_bh = Int64(batch) * Int64(dk_accum.stride[0]) + Int64(h_q_idx) * Int64(dk_accum.stride[1]) + Int64(z_col4 * Int32(4))")
                    w("dv_bh = Int64(batch) * Int64(dv_accum.stride[0]) + Int64(h_q_idx) * Int64(dv_accum.stride[1]) + Int64(z_col4 * Int32(4))")
                    w("dk_s2 = Int64(dk_accum.stride[2])")
                    w("dv_s2 = Int64(dv_accum.stride[2])")
                    z_stride = 64 if (pack_gqa_5d or is_d256) else 128
                    z_p_eff = z_stride // z_rows_per_pass
                    w(f"for zp in cutlass.range_constexpr({z_p_eff}):")
                    with w.block():
                        w(f"k_z = qb * Int32({z_stride}) + Int32(zp * {z_rows_per_pass}) + z_row_in_p")
                        w("if k_z < t_len:")
                        with w.block():
                            w("ek = dk_bh + Int64(k_z) * dk_s2")
                            w("ev = dv_bh + Int64(k_z) * dv_s2")
                            w("cute.autovec_copy(z4, cute.make_tensor(cute.make_ptr(Float32, dk_base + ek * Int64(4), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,))))")
                            w("cute.autovec_copy(z4, cute.make_tensor(cute.make_ptr(Float32, dv_base + ev * Int64(4), cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,))))")
            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w(f"def host({', '.join(params)}, stream: cuda.CUstream):")
        with w.block():
            if pack_gqa_5d:
                w("qb_end = (t_len + Int32(63)) // Int32(64)")
                w("h_grid = h_q // Int32(2)")
            elif is_d256:
                w("qb_end = (t_len + Int32(63)) // Int32(64)")
                w("h_grid = h_q")
            else:
                w("qb_end = (t_len + Int32(127)) // Int32(128)")
                w("h_grid = h_q")
            w("if qb_end > Int32(0) and batch_size > Int32(0) and h_grid > Int32(0):")
            with w.block():
                w(f"kernel({', '.join(args)}).launch(grid=[qb_end, h_grid, batch_size], block=[256, 1, 1], stream=stream{pdl_arg})")
        w("")
        w("return host")
    w("")
    return w.text()


def emit_attn_bwd_dq_postprocess_module(
    *,
    head_dim: int,
    cta_group: int = 1,
    pack_gqa_5d: bool = False,
    dq_fp16: bool = False,
    dq_fp16_prescale: float = 32.0,
    dq_chunk_cols: int = 16,
    use_pdl: bool = False,
    qkv_dtype: str = "bfloat16",
    target: str = "sm_100f",
    name: str | None = None,
) -> str:
    """Emit fragment-order v2 ``dQ`` postprocess kernel reading ``dq_accum`` in
    ``TMEM_FRAG_1CTA`` (``cta_group=1``) or ``TMEM_FRAG_2CTA`` (``cta_group=2``) order,
    multiplying by ``sm_scale`` (divided by ``dq_fp16_prescale`` when ``dq_fp16=True``),
    converting to BF16 via SMEM, and emitting coalesced 128-bit GMEM stores into ``dq[B, Hq, T, D]``.
    """
    d_val = int(head_dim)
    cg = int(cta_group)
    if d_val not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError("E-SHAPE", f"head_dim must be in {{64, 128, 256}}, got {head_dim}", None, "use 64, 128, or 256")
    if cg == 2 and d_val != 128:
        raise EmitError("E-SHAPE", "TMEM_FRAG_2CTA postprocess requires head_dim=128", None, "use head_dim=128")
    if d_val == 256 and (pack_gqa_5d or dq_fp16):
        raise EmitError("E-SHAPE", "D=256 dq_postprocess uses standard 4D FP32 row-major dq_accum", None, "set pack_gqa_5d=False, dq_fp16=False")
    is_f16 = str(qkv_dtype) in ("float16", "f16")
    qkv_ct = "Float16" if is_f16 else "BFloat16"
    cvt_ptx = "cvt.rn.f16x2.f32" if is_f16 else "cvt.rn.bf16x2.f32"
    kname = name or (
        f"attn_bwd_dq_postprocess_v2_d{d_val}_{cg}cta"
        + ("_f16" if is_f16 else "")
        + ("_pgqa5d" if pack_gqa_5d else "")
        + ("_dqf16" if dq_fp16 else ("_c8" if (cg == 2 and int(dq_chunk_cols) == 8) else ""))
    )
    w = _W()
    w(HEADER.format(gen=GEN, name=kname, phash="dq_post_v2", nhash="dq_post_v2").rstrip())
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("import cutlass.utils as utils")
    w("import cuda.bindings.driver as cuda")
    w("from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32")
    w("")
    w(f"BD = {d_val}")
    w(f"CTA_GROUP = {cg}")
    w(f"PACK_GQA_5D = {bool(pack_gqa_5d)!r}")
    w(f"DQ_FP16 = {bool(dq_fp16)!r}")
    if use_pdl:
        w("USE_PDL = True")
    pdl_arg = ", use_pdl=True" if use_pdl else ""
    w("")
    w("@cute.jit")
    w("def _cvt_bf16x2(lo: Float32, hi: Float32) -> Uint32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('{cvt_ptx} {{$w0}}, {{$r1}}, {{$r0}};', write_only_types=[Uint32], read_only_args=[lo, hi], has_side_effects=False)")
    w("")
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        if d_val == 256:
            # D=256: zero-SMEM, 100% coalesced LDG.128 -> mul_packed_f32x2 -> cvt.rn.bf16x2 -> STG.64 (bn_q=64, arbitrary T)
            v4_per_row = d_val // 4            # 64
            rows_per_pass = 256 // v4_per_row  # 4
            n_passes = 64 // rows_per_pass     # 16
            v4_shift = v4_per_row.bit_length() - 1
            w("@cute.kernel")
            w("def kernel(dq_accum: cute.Tensor, dq: cute.Tensor, batch_size: Int32, t_len: Int32, h_q: Int32, sm_scale: Float32):")
            with w.block():
                w("tidx, _, _ = cute.arch.thread_idx()")
                w("qb, h_q_idx, batch = cute.arch.block_idx()")
                w(f"col4 = tidx & Int32({v4_per_row - 1})")
                w(f"row_in_p = tidx >> Int32({v4_shift})")
                w("acc_base = dq_accum.iterator.toint()")
                w("out_base = dq.iterator.toint()")
                w("acc_bh = Int64(batch) * Int64(dq_accum.stride[0]) + Int64(h_q_idx) * Int64(dq_accum.stride[1]) + Int64(col4 * Int32(4))")
                w("acc_s2 = Int64(dq_accum.stride[2])")
                w("out_bh = Int64(batch) * Int64(dq.stride[0]) + Int64(h_q_idx) * Int64(dq.stride[1]) + Int64(col4 * Int32(4))")
                w("out_s2 = Int64(dq.stride[2])")
                w("sc_pair = (sm_scale, sm_scale)")
                w("r4 = cute.make_rmem_tensor((4,), Float32)")
                w("r_u2 = cute.make_rmem_tensor((2,), Uint32)")
                if use_pdl:
                    w("cute.arch.griddepcontrol_wait()")
                w(f"for rp in cutlass.range_constexpr({n_passes}):")
                with w.block():
                    w(f"q_idx = qb * Int32(64) + Int32(rp * {rows_per_pass}) + row_in_p")
                    w("if q_idx < t_len:")
                    with w.block():
                        w("p_in = cute.make_ptr(Float32, acc_base + (acc_bh + Int64(q_idx) * acc_s2) * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                        w("cute.autovec_copy(cute.make_tensor(p_in, cute.make_layout((4,))), r4)")
                        w("a0, a1 = cute.arch.mul_packed_f32x2((r4[0], r4[1]), sc_pair)")
                        w("a2, a3 = cute.arch.mul_packed_f32x2((r4[2], r4[3]), sc_pair)")
                        w("r_u2[0] = _cvt_bf16x2(a0, a1)")
                        w("r_u2[1] = _cvt_bf16x2(a2, a3)")
                        w("p_out = cute.make_ptr(Uint32, out_base + (out_bh + Int64(q_idx) * out_s2) * Int64(2), cute.AddressSpace.gmem, assumed_align=8)")
                        w("cute.autovec_copy(r_u2, cute.make_tensor(p_out, cute.make_layout((2,))))")
                if use_pdl:
                    w("cute.arch.griddepcontrol_launch_dependents()")
            w("")
            w("@cute.jit")
            w("def host(dq_accum: cute.Tensor, dq: cute.Tensor, batch_size: Int32, t_len: Int32, h_q: Int32, sm_scale: Float32, stream: cuda.CUstream):")
            with w.block():
                w("qb_end = (t_len + Int32(63)) // Int32(64)")
                w("if qb_end > Int32(0) and batch_size > Int32(0) and h_q > Int32(0):")
                with w.block():
                    w(f"kernel(dq_accum, dq, batch_size, t_len, h_q, sm_scale).launch(grid=[qb_end, h_q, batch_size], block=[256, 1, 1], stream=stream{pdl_arg})")
            w("")
            w("return host")
            w("")
            return w.text()
        w("@cute.kernel")
        w("def kernel(dq_accum: cute.Tensor, dq: cute.Tensor, batch_size: Int32, t_len: Int32, h_q: Int32, sm_scale: Float32):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("qb, h_q_idx, batch = cute.arch.block_idx()")
            if pack_gqa_5d:
                w("qb_end = (t_len + Int32(63)) // Int32(64)")
                w("h_q_grid = h_q // Int32(2)")
            else:
                w("qb_end = (t_len + Int32(127)) // Int32(128)")
                w("h_q_grid = h_q")
            w("smem = utils.SmemAllocator()")
            if cg == 2:
                w(f"sOut = smem.allocate_tensor({qkv_ct}, cute.make_layout((128, 128), stride=(144, 1)), 128)")
                w("sOut_u32 = cute.make_tensor(cute.recast_ptr(sOut.iterator, dtype=Uint32), cute.make_layout((128, 64), stride=(72, 1)))")
            else:
                w(f"sOut = smem.allocate_tensor({qkv_ct}, cute.make_layout((128, {d_val}), stride=({d_val + 16}, 1)), 128)")
                w(f"sOut_u32 = cute.make_tensor(cute.recast_ptr(sOut.iterator, dtype=Uint32), cute.make_layout((128, {d_val // 2}), stride=({d_val // 2 + 8}, 1)))")
            w("dq_acc_base = dq_accum.iterator.toint()")
            w("dq_out_base = dq.iterator.toint()")
            if pack_gqa_5d:
                w("dq_b_base = Int64(batch) * Int64(dq.stride[0])")
                w("dq_h_stride = Int64(dq.stride[1])")
            else:
                w("dq_bh_base = Int64(batch) * Int64(dq.stride[0]) + Int64(h_q_idx) * Int64(dq.stride[1])")
            w("dq_row_stride = Int64(dq.stride[2])")
            w(f"tile_off = (Int64(batch) * Int64(h_q_grid) + Int64(h_q_idx)) * Int64(qb_end) * Int64({128 * d_val}) + Int64(qb) * Int64({128 * d_val})")
            if dq_fp16:
                inv_pre = 1.0 / float(dq_fp16_prescale)
                w(f"eff_sc = sm_scale * Float32({inv_pre!r})")
                w("sc_pair = (eff_sc, eff_sc)")
                w("r_h8 = cute.make_rmem_tensor((8,), Float16)")
                w("r_u4 = cute.make_rmem_tensor((4,), Uint32)")
            else:
                w("sc_pair = (sm_scale, sm_scale)")
                w("r4 = cute.make_rmem_tensor((4,), Float32)")
                w("r_u2 = cute.make_rmem_tensor((2,), Uint32)")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            if cg == 2:
                if dq_fp16:
                    # 2-CTA dq_fp16: 2 chunks of 32 FP16 cols (= 4096 FP16) per r_half (8192 FP16/half)!
                    # Each of 256 threads reads 8 FP16 (128-bit LDG.128) -> 4 threads/row x 64 rows = 256 threads!
                    w("v8 = tidx & Int32(3)")
                    w("q_sub = tidx >> Int32(2)")
                    w("for r_half in cutlass.range_constexpr(2):")
                    with w.block():
                        w("q_row = Int32(r_half * 64) + q_sub")
                        w("for ch2 in cutlass.range_constexpr(2):")
                        with w.block():
                            w("for d_half in cutlass.range_constexpr(2):")
                            with w.block():
                                w("in_off = tile_off + Int64(r_half * 8192 + ch2 * 4096 + d_half * 2048) + Int64(tidx * 8)")
                                w("p_in = cute.make_ptr(Float16, dq_acc_base + in_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                                w("cute.autovec_copy(cute.make_tensor(p_in, cute.make_layout((8,))), r_h8)")
                                w("for k2 in cutlass.range_constexpr(4):")
                                with w.block():
                                    w("a0, a1 = cute.arch.mul_packed_f32x2((Float32(r_h8[k2 * 2]), Float32(r_h8[k2 * 2 + 1])), sc_pair)")
                                    w("r_u4[k2] = _cvt_bf16x2(a0, a1)")
                                w("col_u128 = Int32(d_half * 8 + ch2 * 4) + v8")
                                w("cute.autovec_copy(r_u4, cute.local_tile(sOut_u32[q_row, None], (4,), (col_u128,)))")
                elif int(dq_chunk_cols) == 8:
                    # 2-CTA FP32 8-col chunks (8 x 1024 floats per r_half): 100% coalesced 256-thr LDG.128!
                    w("v4 = tidx & Int32(1)")
                    w("q_sub = (tidx >> Int32(1)) & Int32(63)")
                    w("d_half = tidx >> Int32(7)")
                    w("for r_half in cutlass.range_constexpr(2):")
                    with w.block():
                        w("q_row = Int32(r_half * 64) + q_sub")
                        w("for ch in cutlass.range_constexpr(8):")
                        with w.block():
                            w("in_off = tile_off + Int64(r_half * 8192 + ch * 1024) + Int64(tidx * 4)")
                            w("p_in = cute.make_ptr(Float32, dq_acc_base + in_off * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                            w("cute.autovec_copy(cute.make_tensor(p_in, cute.make_layout((4,))), r4)")
                            w("a0, a1 = cute.arch.mul_packed_f32x2((r4[0], r4[1]), sc_pair)")
                            w("a2, a3 = cute.arch.mul_packed_f32x2((r4[2], r4[3]), sc_pair)")
                            w("r_u2[0] = _cvt_bf16x2(a0, a1)")
                            w("r_u2[1] = _cvt_bf16x2(a2, a3)")
                            w("col_u64 = d_half * Int32(16) + Int32(ch * 2) + v4")
                            w("cute.autovec_copy(r_u2, cute.local_tile(sOut_u32[q_row, None], (2,), (col_u64,)))")
                else:
                    w("v4 = tidx & Int32(3)")
                    w("q_sub = tidx >> Int32(2)")
                    w("for r_half in cutlass.range_constexpr(2):")
                    with w.block():
                        w("q_row = Int32(r_half * 64) + q_sub")
                        w("for ch in cutlass.range_constexpr(4):")
                        with w.block():
                            w("for d_half in cutlass.range_constexpr(2):")
                            with w.block():
                                w("in_off = tile_off + Int64(r_half * 8192 + ch * 2048 + d_half * 1024) + Int64(tidx * 4)")
                                w("p_in = cute.make_ptr(Float32, dq_acc_base + in_off * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                                w("cute.autovec_copy(cute.make_tensor(p_in, cute.make_layout((4,))), r4)")
                                w("a0, a1 = cute.arch.mul_packed_f32x2((r4[0], r4[1]), sc_pair)")
                                w("a2, a3 = cute.arch.mul_packed_f32x2((r4[2], r4[3]), sc_pair)")
                                w("r_u2[0] = _cvt_bf16x2(a0, a1)")
                                w("r_u2[1] = _cvt_bf16x2(a2, a3)")
                                w("col_u64 = Int32(d_half * 16 + ch * 4) + v4")
                                w("cute.autovec_copy(r_u2, cute.local_tile(sOut_u32[q_row, None], (2,), (col_u64,)))")
                w("cute.arch.sync_threads()")
                w("lane_vec = tidx & Int32(15)")
                w("row_base = tidx >> Int32(4)")
                w("r_bf8 = cute.make_rmem_tensor((8,), BFloat16)")
                w("for rp in cutlass.range_constexpr(8):")
                with w.block():
                    w("rr = Int32(rp * 16) + row_base")
                    if pack_gqa_5d:
                        w("q_idx = qb * Int32(64) + (rr >> Int32(1))")
                        w("h_out = h_q_idx * Int32(2) + (rr & Int32(1))")
                    else:
                        w("q_idx = qb * Int32(128) + rr")
                    w("if q_idx < t_len:")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(sOut[rr, None], (8,), (lane_vec,)), r_bf8)")
                        if pack_gqa_5d:
                            w("out_off = dq_b_base + Int64(h_out) * dq_h_stride + Int64(q_idx) * dq_row_stride + Int64(lane_vec * Int32(8))")
                        else:
                            w("out_off = dq_bh_base + Int64(q_idx) * dq_row_stride + Int64(lane_vec * Int32(8))")
                        w("p_out = cute.make_ptr(BFloat16, dq_out_base + out_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        w("cute.autovec_copy(r_bf8, cute.make_tensor(p_out, cute.make_layout((8,))))")
            else:
                if dq_fp16:
                    # 1-CTA dq_fp16: 16 FP16 cols/chunk (2048 FP16/chunk) -> 2 threads/row x 128 rows = 256 threads, LDG.128!
                    w("v8_in_ch = tidx & Int32(1)")
                    w("rr = tidx >> Int32(1)")
                    w(f"for ch in cutlass.range_constexpr({d_val // 16}):")
                    with w.block():
                        w("in_off = tile_off + Int64(ch * 2048) + Int64(rr * Int32(16)) + Int64(v8_in_ch * Int32(8))")
                        w("p_in = cute.make_ptr(Float16, dq_acc_base + in_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        w("cute.autovec_copy(cute.make_tensor(p_in, cute.make_layout((8,))), r_h8)")
                        w("for k2 in cutlass.range_constexpr(4):")
                        with w.block():
                            w("a0, a1 = cute.arch.mul_packed_f32x2((Float32(r_h8[k2 * 2]), Float32(r_h8[k2 * 2 + 1])), sc_pair)")
                            w("r_u4[k2] = _cvt_bf16x2(a0, a1)")
                        w("col_u128 = Int32(ch * 2) + v8_in_ch")
                        w("cute.autovec_copy(r_u4, cute.local_tile(sOut_u32[rr, None], (4,), (col_u128,)))")
                else:
                    w("v4_in_ch = tidx & Int32(3)")
                    w("row_b = tidx >> Int32(2)")
                    w(f"for ch in cutlass.range_constexpr({d_val // 16}):")
                    with w.block():
                        w("for rp in cutlass.range_constexpr(2):")
                        with w.block():
                            w("rr = Int32(rp * 64) + row_b")
                            w("in_off = tile_off + Int64(ch * 2048) + Int64(rr * Int32(16)) + Int64(v4_in_ch * Int32(4))")
                            w("p_in = cute.make_ptr(Float32, dq_acc_base + in_off * Int64(4), cute.AddressSpace.gmem, assumed_align=16)")
                            w("cute.autovec_copy(cute.make_tensor(p_in, cute.make_layout((4,))), r4)")
                            w("a0, a1 = cute.arch.mul_packed_f32x2((r4[0], r4[1]), sc_pair)")
                            w("a2, a3 = cute.arch.mul_packed_f32x2((r4[2], r4[3]), sc_pair)")
                            w("r_u2[0] = _cvt_bf16x2(a0, a1)")
                            w("r_u2[1] = _cvt_bf16x2(a2, a3)")
                            w("col_u64 = Int32(ch * 4) + v4_in_ch")
                            w("cute.autovec_copy(r_u2, cute.local_tile(sOut_u32[rr, None], (2,), (col_u64,)))")
                w("cute.arch.sync_threads()")
                vecs_per_row = d_val // 8
                rows_per_pass = 256 // vecs_per_row
                n_passes = 128 // rows_per_pass
                w(f"lane_vec = tidx & Int32({vecs_per_row - 1})")
                w(f"row_base = tidx >> Int32({vecs_per_row.bit_length() - 1})")
                w(f"r_bf8 = cute.make_rmem_tensor((8,), {qkv_ct})")
                w(f"for rp in cutlass.range_constexpr({n_passes}):")
                with w.block():
                    w(f"rr = Int32(rp * {rows_per_pass}) + row_base")
                    if pack_gqa_5d:
                        w("q_idx = qb * Int32(64) + (rr >> Int32(1))")
                        w("h_out = h_q_idx * Int32(2) + (rr & Int32(1))")
                    else:
                        w("q_idx = qb * Int32(128) + rr")
                    w("if q_idx < t_len:")
                    with w.block():
                        w("cute.autovec_copy(cute.local_tile(sOut[rr, None], (8,), (lane_vec,)), r_bf8)")
                        if pack_gqa_5d:
                            w("out_off = dq_b_base + Int64(h_out) * dq_h_stride + Int64(q_idx) * dq_row_stride + Int64(lane_vec * Int32(8))")
                        else:
                            w("out_off = dq_bh_base + Int64(q_idx) * dq_row_stride + Int64(lane_vec * Int32(8))")
                        w(f"p_out = cute.make_ptr({qkv_ct}, dq_out_base + out_off * Int64(2), cute.AddressSpace.gmem, assumed_align=16)")
                        w("cute.autovec_copy(r_bf8, cute.make_tensor(p_out, cute.make_layout((8,))))")
            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w("def host(dq_accum: cute.Tensor, dq: cute.Tensor, batch_size: Int32, t_len: Int32, h_q: Int32, sm_scale: Float32, stream: cuda.CUstream):")
        with w.block():
            if pack_gqa_5d:
                w("qb_end = (t_len + Int32(63)) // Int32(64)")
                w("h_q_grid = h_q // Int32(2)")
            else:
                w("qb_end = (t_len + Int32(127)) // Int32(128)")
                w("h_q_grid = h_q")
            w("if qb_end > Int32(0) and batch_size > Int32(0) and h_q_grid > Int32(0):")
            with w.block():
                w(f"kernel(dq_accum, dq, batch_size, t_len, h_q, sm_scale).launch(grid=[qb_end, h_q_grid, batch_size], block=[256, 1, 1], stream=stream{pdl_arg})")
        w("")
        w("return host")
    w("")
    return w.text()


def emit_attn_bwd_dkv_postprocess_module(
    *,
    head_dim: int,
    nondet_dkv: bool = False,
    use_pdl: bool = False,
    qkv_dtype: str = "bfloat16",
    target: str = "sm_100f",
    name: str | None = None,
) -> str:
    """Emit ``dK``/``dV`` postprocess kernel for ``pack_factor < gqa`` (converts FP32
    ``dk_accum``/``dv_accum`` to BF16/FP16 ``dk``/``dv`` with ``sm_scale`` on ``dk``;
    deterministically sums ``n_packs`` slices when ``nondet_dkv=False``)."""
    d_val = int(head_dim)
    if d_val not in ATTN_BWD_VALID_HEAD_DIMS:
        raise EmitError("E-SHAPE", f"head_dim must be in {{64, 128, 256}}, got {head_dim}", None, "use 64, 128, or 256")
    is_f16 = str(qkv_dtype) in ("float16", "f16")
    cvt_ptx = "cvt.rn.f16x2.f32" if is_f16 else "cvt.rn.bf16x2.f32"
    kname = name or (f"attn_bwd_dkv_postprocess_v2_d{d_val}" + ("_f16" if is_f16 else ""))
    w = _W()
    w(HEADER.format(gen=GEN, name=kname, phash="dkv_post_v2", nhash="dkv_post_v2").rstrip())
    w("import cutlass")
    w("import cutlass.cute as cute")
    w("import cuda.bindings.driver as cuda")
    w("from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint32")
    w("")
    w(f"BD = {d_val}")
    w(f"NONDET_DKV = {bool(nondet_dkv)!r}")
    if use_pdl:
        w("USE_PDL = True")
    pdl_arg = ", use_pdl=True" if use_pdl else ""
    w("")
    w("@cute.jit")
    w("def _cvt_bf16x2(lo: Float32, hi: Float32) -> Uint32:")
    with w.block():
        w(f"return cute.arch.inline_ptx('{cvt_ptx} {{$w0}}, {{$r1}}, {{$r0}};', write_only_types=[Uint32], read_only_args=[lo, hi], has_side_effects=False)")
    w("")
    # 100% coalesced LDG.128 (512B/warp) + packed cvt.rn.bf16x2.f32 + 100% coalesced STG.64 (256B/warp),
    # 16 rows/CTA (high B200 SM occupancy), fused dK + dV in one pass with 0 SMEM and 0 barriers.
    v4_per_row = d_val // 4
    rows_per_pass = 128 // v4_per_row
    n_passes = 16 // rows_per_pass
    v4_shift = v4_per_row.bit_length() - 1
    w("def make_kernel(*, info=None, allow_racy=False):")
    with w.block():
        w("@cute.kernel")
        w("def kernel(dk_accum: cute.Tensor, dv_accum: cute.Tensor, dk: cute.Tensor, dv: cute.Tensor, batch_size: Int32, t_len: Int32, h_kv: Int32, n_packs: Int32, sm_scale: Float32):")
        with w.block():
            w("tidx, _, _ = cute.arch.thread_idx()")
            w("kv_blk, h_kv_idx, batch = cute.arch.block_idx()")
            w(f"col_v4 = tidx & Int32({v4_per_row - 1})")
            w(f"row_in_p = tidx >> Int32({v4_shift})")
            w("col = col_v4 * Int32(4)")
            w("dk_acc_base = dk_accum.iterator.toint()")
            w("dv_acc_base = dv_accum.iterator.toint()")
            w("dk_out_base = dk.iterator.toint()")
            w("dv_out_base = dv.iterator.toint()")
            if nondet_dkv:
                w("h_in = h_kv_idx")
            else:
                w("h_in = h_kv_idx * n_packs")
                w("dk_acc_s1_b = Int64(dk_accum.stride[1]) * Int64(4)")
                w("dv_acc_s1_b = Int64(dv_accum.stride[1]) * Int64(4)")
            w("dk_acc_bh = Int64(batch) * Int64(dk_accum.stride[0]) + Int64(h_in) * Int64(dk_accum.stride[1]) + Int64(col)")
            w("dv_acc_bh = Int64(batch) * Int64(dv_accum.stride[0]) + Int64(h_in) * Int64(dv_accum.stride[1]) + Int64(col)")
            w("dk_acc_s2 = Int64(dk_accum.stride[2])")
            w("dv_acc_s2 = Int64(dv_accum.stride[2])")
            w("dk_out_bh = Int64(batch) * Int64(dk.stride[0]) + Int64(h_kv_idx) * Int64(dk.stride[1]) + Int64(col)")
            w("dv_out_bh = Int64(batch) * Int64(dv.stride[0]) + Int64(h_kv_idx) * Int64(dv.stride[1]) + Int64(col)")
            w("dk_out_s2 = Int64(dk.stride[2])")
            w("dv_out_s2 = Int64(dv.stride[2])")
            w("sc_pair = (sm_scale, sm_scale)")
            w("rk = cute.make_rmem_tensor((4,), Float32)")
            w("rv = cute.make_rmem_tensor((4,), Float32)")
            w("r_u2 = cute.make_rmem_tensor((2,), Uint32)")
            if use_pdl:
                w("cute.arch.griddepcontrol_wait()")
            w(f"for rp in cutlass.range_constexpr({n_passes}):")
            with w.block():
                w(f"k_idx = kv_blk * Int32(16) + Int32(rp * {rows_per_pass}) + row_in_p")
                w("if k_idx < t_len:")
                with w.block():
                    w("addr_k = dk_acc_base + (dk_acc_bh + Int64(k_idx) * dk_acc_s2) * Int64(4)")
                    w("addr_v = dv_acc_base + (dv_acc_bh + Int64(k_idx) * dv_acc_s2) * Int64(4)")
                    if nondet_dkv:
                        w("cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, addr_k, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,))), rk)")
                        w("cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, addr_v, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,))), rv)")
                        w("sk0, sk1, sk2, sk3 = rk[0], rk[1], rk[2], rk[3]")
                        w("sv0, sv1, sv2, sv3 = rv[0], rv[1], rv[2], rv[3]")
                    else:
                        w("sk0 = Float32(0.0); sk1 = Float32(0.0); sk2 = Float32(0.0); sk3 = Float32(0.0)")
                        w("sv0 = Float32(0.0); sv1 = Float32(0.0); sv2 = Float32(0.0); sv3 = Float32(0.0)")
                        w("for pi in range(0, n_packs, 1, unroll=1):")
                        with w.block():
                            w("cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, addr_k + Int64(pi) * dk_acc_s1_b, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,))), rk)")
                            w("cute.autovec_copy(cute.make_tensor(cute.make_ptr(Float32, addr_v + Int64(pi) * dv_acc_s1_b, cute.AddressSpace.gmem, assumed_align=16), cute.make_layout((4,))), rv)")
                            w("sk0, sk1 = cute.arch.add_packed_f32x2((sk0, sk1), (rk[0], rk[1]))")
                            w("sk2, sk3 = cute.arch.add_packed_f32x2((sk2, sk3), (rk[2], rk[3]))")
                            w("sv0, sv1 = cute.arch.add_packed_f32x2((sv0, sv1), (rv[0], rv[1]))")
                            w("sv2, sv3 = cute.arch.add_packed_f32x2((sv2, sv3), (rv[2], rv[3]))")
                    w("ak0, ak1 = cute.arch.mul_packed_f32x2((sk0, sk1), sc_pair)")
                    w("ak2, ak3 = cute.arch.mul_packed_f32x2((sk2, sk3), sc_pair)")
                    w("r_u2[0] = _cvt_bf16x2(ak0, ak1)")
                    w("r_u2[1] = _cvt_bf16x2(ak2, ak3)")
                    w("ok_addr = dk_out_base + (dk_out_bh + Int64(k_idx) * dk_out_s2) * Int64(2)")
                    w("cute.autovec_copy(r_u2, cute.make_tensor(cute.make_ptr(Uint32, ok_addr, cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((2,))))")
                    w("r_u2[0] = _cvt_bf16x2(sv0, sv1)")
                    w("r_u2[1] = _cvt_bf16x2(sv2, sv3)")
                    w("ov_addr = dv_out_base + (dv_out_bh + Int64(k_idx) * dv_out_s2) * Int64(2)")
                    w("cute.autovec_copy(r_u2, cute.make_tensor(cute.make_ptr(Uint32, ov_addr, cute.AddressSpace.gmem, assumed_align=8), cute.make_layout((2,))))")
            if use_pdl:
                w("cute.arch.griddepcontrol_launch_dependents()")
        w("")
        w("@cute.jit")
        w("def host(dk_accum: cute.Tensor, dv_accum: cute.Tensor, dk: cute.Tensor, dv: cute.Tensor, batch_size: Int32, t_len: Int32, h_kv: Int32, n_packs: Int32, sm_scale: Float32, stream: cuda.CUstream):")
        with w.block():
            w("n_kv = (t_len + Int32(15)) // Int32(16)")
            w("if n_kv > Int32(0) and batch_size > Int32(0) and h_kv > Int32(0):")
            with w.block():
                w(f"kernel(dk_accum, dv_accum, dk, dv, batch_size, t_len, h_kv, n_packs, sm_scale).launch(grid=[n_kv, h_kv, batch_size], block=[128, 1, 1], stream=stream{pdl_arg})")
        w("")
        w("return host")
    w("")
    return w.text()
