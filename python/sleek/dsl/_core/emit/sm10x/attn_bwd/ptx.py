# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Inline-PTX ``tcgen05`` MMA/async helpers and persistent tile preamble for SM10x attention backward (Layer 5)."""
from __future__ import annotations

from ...sm12x.gemm import _W
from ...softmax_helpers import emit_ex2_emu_f32x2_fast_helper


def emit_persistent_tile_preamble(w: _W, *, is_2cta: bool, extra_lines: tuple[str, ...] = ()) -> None:
    """Emit the shared persistent KV-tile outer-loop O(1) coordinate decode & ``while`` header."""
    w("n_kv_tiles = cute.ceil_div(t_len, BM_KV_CL)")
    w("cl_id = bidx >> Int32(1)" if is_2cta else "cl_id = bidx")
    w("work_n_ord = cutlass.select_(bh_mul_in == Uint32(0), cl_id, Int32(_mulhi_u32(Uint32(cl_id), bh_mul_in) >> Uint32(bh_rshift_in)))")
    w("rem_bh = cl_id - work_n_ord * bh_grid_in")
    for line in extra_lines:
        w(line)
    w("while work_n_ord < n_kv_tiles:")


# --------------------------------------------------------------------------- Shared inline-PTX device helpers
_SMEM_DESC_HI_SW128 = 0x40004040  # SM100 128B swizzle (swz=2, ver=1, SBO=1024B -> 64*16B)


def _tcgen05_idesc(
    m: int,
    n: int,
    *,
    a_mn: bool = False,
    b_mn: bool = False,
    qkv_dtype: str = "bfloat16",
) -> int:
    """Encode SM100 ``tcgen05.mma.kind::f16`` instruction descriptor (D=f32, A/B=bf16 or f16)."""
    if qkv_dtype == "float16":
        dt_bits = 0x00000010
    elif qkv_dtype == "bfloat16":
        dt_bits = 0x00000490
    else:
        raise ValueError(f"_tcgen05_idesc: unsupported qkv_dtype={qkv_dtype!r}")
    return (
        ((m >> 4) << 24)
        | ((n >> 3) << 17)
        | (0x00008000 if a_mn else 0)
        | (0x00010000 if b_mn else 0)
        | dt_bits
    )


def _tcgen05_idesc_bf16(m: int, n: int, *, a_mn: bool = False, b_mn: bool = False) -> int:
    """Encode SM100 ``tcgen05.mma.kind::f16`` instruction descriptor (D=f32, A=bf16, B=bf16)."""
    return _tcgen05_idesc(m, n, a_mn=a_mn, b_mn=b_mn, qkv_dtype="bfloat16")


def emit_bwd_mma_ptx_helpers(
    w: _W,
    *,
    bm_cl: int,
    bn_q: int,
    bd: int,
    is_2cta: bool,
    qkv_dtype: str = "bfloat16",
) -> None:
    """Emit unrolled inline-PTX ``tcgen05.mma`` helpers using 1 ``u32`` ``desc_lo`` +
    compile-time ``desc_hi`` (0x40004040) + compile-time ``idesc`` per operand (single ``elect_one``
    per GEMM, zero dynamic K-loops, anti-LICM loop-step tie + incremental address updates for 0 B stack)."""
    cg = 2 if is_2cta else 1
    idesc_ss = _tcgen05_idesc(bm_cl, bn_q, a_mn=False, b_mn=False, qkv_dtype=qkv_dtype)
    idesc_ts = _tcgen05_idesc(bm_cl, bd, a_mn=False, b_mn=True, qkv_dtype=qkv_dtype)
    idesc_dq = _tcgen05_idesc(bn_q, bd, a_mn=True, b_mn=True, qkv_dtype=qkv_dtype)
    nk_ss = bd // 16
    nk_ts = bn_q // 16
    nk_dq = bm_cl // 16
    b_ss_hi_stride = 512 if is_2cta else 1024

    # 1. SS MMA (S = K @ Q^T, dP = V @ dO^T): A=K-major SMEM, B=K-major SMEM, acc_init=False
    # Tie initial la/lb to loop-variant guard (>= 0 -> pz always False) so ptxas cannot LICM-hoist
    # all 8x64-bit descriptors out of the main loop into the 88/104-reg MMA warp!
    ss_lines = [
        f"{{ .reg .b32 la, lb, hi, id; .reg .b64 da, db; .reg .pred p0, p1, pz; "
        f"mov.b32 hi, {_SMEM_DESC_HI_SW128}; mov.b32 id, {idesc_ss}; "
        f"setp.ne.s32 p0, 0, 0; setp.eq.s32 p1, 0, 0; "
        f"setp.lt.s32 pz, {{$r3}}, 0; selp.b32 la, {{$r3}}, {{$r1}}, pz; selp.b32 lb, {{$r3}}, {{$r2}}, pz;"
    ]
    prev_a, prev_b = 0, 0
    for ki in range(nk_ss):
        a_off = (ki % 4) * 2 + (ki // 4) * 1024
        b_off = (ki % 4) * 2 + (ki // 4) * b_ss_hi_stride
        p_reg = "p0" if ki == 0 else "p1"
        da_step = a_off - prev_a
        db_step = b_off - prev_b
        prev_a, prev_b = a_off, b_off
        a_inc = "" if da_step == 0 else f"add.u32 la, la, {da_step}; "
        b_inc = "" if db_step == 0 else f"add.u32 lb, lb, {db_step}; "
        ss_lines.append(
            f"{a_inc}mov.b64 da, {{la, hi}}; {b_inc}mov.b64 db, {{lb, hi}}; "
            f"tcgen05.mma.cta_group::{cg}.kind::f16 [{{$r0}}], da, db, id, {p_reg};"
        )
    ss_lines.append("}")
    ss_ptx = " ".join(ss_lines)

    # 2. TS MMA (dV = P^T @ dO, dK = dS^T @ Q): A=K-major TMEM, B=MN-major SMEM, acc0 runtime/const
    ts_lines = [
        f"{{ .reg .b32 ta, lb, hi, id; .reg .b64 db; .reg .pred p0, p1, pz; "
        f"mov.b32 hi, {_SMEM_DESC_HI_SW128}; mov.b32 id, {idesc_ts}; "
        f"setp.ne.s32 p0, {{$r3}}, 0; setp.eq.s32 p1, 0, 0; "
        f"setp.lt.s32 pz, {{$r4}}, 0; selp.b32 ta, {{$r4}}, {{$r1}}, pz; selp.b32 lb, {{$r4}}, {{$r2}}, pz;"
    ]
    for ki in range(nk_ts):
        p_reg = "p0" if ki == 0 else "p1"
        a_inc = "" if ki == 0 else "add.u32 ta, ta, 8; "
        b_inc = "" if ki == 0 else "add.u32 lb, lb, 128; "
        ts_lines.append(
            f"{a_inc}{b_inc}mov.b64 db, {{lb, hi}}; "
            f"tcgen05.mma.cta_group::{cg}.kind::f16 [{{$r0}}], [ta], db, id, {p_reg};"
        )
    ts_lines.append("}")
    ts_ptx = " ".join(ts_lines)

    # 3. dQ MMA (dQ = dS @ K): A=MN-major SMEM, B=MN-major SMEM, acc_init=False
    dq_lines = [
        f"{{ .reg .b32 la, lb, hi, id; .reg .b64 da, db; .reg .pred p0, p1, pz; "
        f"mov.b32 hi, {_SMEM_DESC_HI_SW128}; mov.b32 id, {idesc_dq}; "
        f"setp.ne.s32 p0, 0, 0; setp.eq.s32 p1, 0, 0; "
        f"setp.lt.s32 pz, {{$r3}}, 0; selp.b32 la, {{$r3}}, {{$r1}}, pz; selp.b32 lb, {{$r3}}, {{$r2}}, pz;"
    ]
    for ki in range(nk_dq):
        p_reg = "p0" if ki == 0 else "p1"
        a_inc = "" if ki == 0 else "add.u32 la, la, 128; "
        b_inc = "" if ki == 0 else "add.u32 lb, lb, 128; "
        dq_lines.append(
            f"{a_inc}mov.b64 da, {{la, hi}}; {b_inc}mov.b64 db, {{lb, hi}}; "
            f"tcgen05.mma.cta_group::{cg}.kind::f16 [{{$r0}}], da, db, id, {p_reg};"
        )
    dq_lines.append("}")
    dq_ptx = " ".join(dq_lines)

    w("@cute.jit")
    w("def _mma_ss_unrolled(tmem_d: Int32, a_lo: Uint32, b_lo: Uint32, guard: Int32):")
    with w.block():
        w(f"cute.arch.inline_ptx({ss_ptx!r}, write_only_types=[], read_only_args=[tmem_d, a_lo, b_lo, guard])")
    w("")
    w("@cute.jit")
    w("def _mma_ts_unrolled(tmem_d: Int32, tmem_a: Int32, b_lo: Uint32, acc0: Int32, guard: Int32):")
    with w.block():
        w(f"cute.arch.inline_ptx({ts_ptx!r}, write_only_types=[], read_only_args=[tmem_d, tmem_a, b_lo, acc0, guard])")
    w("")
    w("@cute.jit")
    w("def _mma_dq_unrolled(tmem_d: Int32, a_lo: Uint32, b_lo: Uint32, guard: Int32):")
    with w.block():
        w(f"cute.arch.inline_ptx({dq_ptx!r}, write_only_types=[], read_only_args=[tmem_d, a_lo, b_lo, guard])")
    w("")


def emit_bwd_ptx_helpers(
    w: _W,
    *,
    is_2cta: bool,
    nondet_dq: bool,
    fast_exp2_mode: str = "none",
    dq_fp16: bool = False,
    emit_tanh: bool = False,
    emit_lg2: bool = False,
    emit_score_bias: bool = False,
    emit_score_bias_grad: bool = False,
    emit_fast_div: bool = False,
    qkv_dtype: str = "bfloat16",
) -> None:
    """Emit minimal SM100 inline-PTX wrappers for v2.4 backward."""
    is_f16 = qkv_dtype == "float16"
    if emit_fast_div:
        w("@cute.jit")
        w("def _mulhi_u32(a: Uint32, b: Uint32) -> Uint32:")
        with w.block():
            w("return cute.arch.inline_ptx('mul.hi.u32 {$w0}, {$r0}, {$r1};', write_only_types=[Uint32], read_only_args=[a, b], has_side_effects=False)")
        w("")
        w("@cute.jit")
        w("def _fast_div_params(d: Int32):")
        with w.block():
            w("d_safe = cutlass.max(d, Int32(2))")
            w("dm1 = d_safe - Int32(1)")
            w("sh = Int32(0)")
            w("b16 = dm1 >= Int32(65536)")
            w("dm1 = cutlass.select_(b16, dm1 >> Int32(16), dm1)")
            w("sh = sh + cutlass.select_(b16, Int32(16), Int32(0))")
            w("b8 = dm1 >= Int32(256)")
            w("dm1 = cutlass.select_(b8, dm1 >> Int32(8), dm1)")
            w("sh = sh + cutlass.select_(b8, Int32(8), Int32(0))")
            w("b4 = dm1 >= Int32(16)")
            w("dm1 = cutlass.select_(b4, dm1 >> Int32(4), dm1)")
            w("sh = sh + cutlass.select_(b4, Int32(4), Int32(0))")
            w("b2 = dm1 >= Int32(4)")
            w("dm1 = cutlass.select_(b2, dm1 >> Int32(2), dm1)")
            w("sh = sh + cutlass.select_(b2, Int32(2), Int32(0))")
            w("sh = sh + cutlass.select_(dm1 >= Int32(2), Int32(1), Int32(0))")
            w("d64 = Int64(d_safe)")
            w("num = (Int64(1) << Int64(Int32(32) + sh)) + d64 - Int64(1)")
            w("mul = Uint32(num // d64)")
            w("is_one = d <= Int32(1)")
            w("return cutlass.select_(is_one, Uint32(0), mul), cutlass.select_(is_one, Int32(0), sh)")
        w("")
    w("@cute.jit")
    w("def _ex2_hw(a: Float32) -> Float32:")
    with w.block():
        w("return cute.arch.inline_ptx('ex2.approx.ftz.f32 {$w0}, {$r0};', write_only_types=[Float32], read_only_args=[a], has_side_effects=False)")
    w("")
    if emit_tanh:
        w("@cute.jit")
        w("def _tanh_approx(a: Float32) -> Float32:")
        with w.block():
            w("return cute.arch.inline_ptx('tanh.approx.f32 {$w0}, {$r0};', write_only_types=[Float32], read_only_args=[a])")
        w("")
    if emit_lg2:
        w("@cute.jit")
        w("def _lg2_hw(a: Float32) -> Float32:")
        with w.block():
            w("return cute.arch.inline_ptx('lg2.approx.ftz.f32 {$w0}, {$r0};', write_only_types=[Float32], read_only_args=[a])")
        w("")
    if emit_score_bias:
        w("@cute.jit")
        w("def _ex2_hw_ord(a: Float32) -> Float32:")
        with w.block():
            w("return cute.arch.inline_ptx('ex2.approx.ftz.f32 {$w0}, {$r0};', write_only_types=[Float32], read_only_args=[a])")
        w("")
        w("@cute.jit")
        w("def _step_u64(ptr: Uint64, stride: Uint64) -> Uint64:")
        with w.block():
            w("return cute.arch.inline_ptx('add.u64 {$w0}, {$r0}, {$r1};', write_only_types=[Uint64], read_only_args=[ptr, stride])")
        w("")
        w("@cute.jit")
        w("def _ldg_f32_pred(gmem_u64: Uint64, pred: Int32) -> Float32:")
        with w.block():
            w("return cute.arch.inline_ptx('{ .reg .pred p; setp.ne.s32 p, {$r1}, 0; mov.f32 {$w0}, 0f00000000; @p ld.global.nc.f32 {$w0}, [{$r0}]; }', write_only_types=[Float32], read_only_args=[gmem_u64, pred])")
        w("")
    if emit_score_bias_grad:
        w("@cute.jit")
        w("def _red_add_f32_pred_step(gmem_u64: Uint64, stride_u64: Uint64, val: Float32, pred: Int32) -> Uint64:")
        with w.block():
            w("return cute.arch.inline_ptx('{ .reg .pred p, q; setp.ne.s32 p, {$r3}, 0; setp.neu.f32 q, {$r2}, 0f00000000; and.pred p, p, q; @p red.global.add.f32 [{$r0}], {$r2}; add.u64 {$w0}, {$r0}, {$r1}; }', write_only_types=[Uint64], read_only_args=[gmem_u64, stride_u64, val, pred])")
        w("")
    if fast_exp2_mode != "none":
        emit_ex2_emu_f32x2_fast_helper(w, float_type="Float32")
    if not is_f16:
        w("@cute.jit")
        w("def _cvt_bf16x2(lo: Float32, hi: Float32) -> Uint32:")
        with w.block():
            # PTX ISA: cvt.rn.bf16x2.f32 d, a, b -> d[31:16] = bf16(a), d[15:0] = bf16(b)
            w("return cute.arch.inline_ptx('cvt.rn.bf16x2.f32 {$w0}, {$r1}, {$r0};', write_only_types=[Uint32], read_only_args=[lo, hi], has_side_effects=False)")
        w("")
    if dq_fp16 or is_f16:
        w("@cute.jit")
        w("def _cvt_f16x2(lo: Float32, hi: Float32) -> Uint32:")
        with w.block():
            w("return cute.arch.inline_ptx('cvt.rn.f16x2.f32 {$w0}, {$r1}, {$r0};', write_only_types=[Uint32], read_only_args=[lo, hi], has_side_effects=False)")
        w("")
    w("@cute.jit")
    w("def _cp_async_bulk_g2s(smem_u32: Uint32, gmem_u64: Uint64, nbytes: Int32, mbar_u32: Uint32):")
    with w.block():
        w("cute.arch.inline_ptx('cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];', write_only_types=[], read_only_args=[smem_u32, gmem_u64, nbytes, mbar_u32])")
    w("")
    if dq_fp16:
        w("@cute.jit")
        w("def _cp_reduce_bulk_add_f16(gmem_u64: Uint64, smem_u32: Uint32, nbytes: Int32):")
        with w.block():
            w("cute.arch.inline_ptx('cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.f16 [{$r0}], [{$r1}], {$r2};', write_only_types=[], read_only_args=[gmem_u64, smem_u32, nbytes])")
        w("")
    else:
        w("@cute.jit")
        w("def _cp_reduce_bulk_add_f32(gmem_u64: Uint64, smem_u32: Uint32, nbytes: Int32):")
        with w.block():
            w("cute.arch.inline_ptx('cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [{$r0}], [{$r1}], {$r2};', write_only_types=[], read_only_args=[gmem_u64, smem_u32, nbytes])")
        w("")
    if not is_2cta:
        w("@cute.jit")
        w("def _warp_exit():")
        with w.block():
            w("cute.arch.inline_ptx('exit;', write_only_types=[], read_only_args=[])")
        w("")
    if not nondet_dq:
        w("@cute.jit")
        w("def _red_async_release_s32(gmem_u64: Uint64, val: Int32):")
        with w.block():
            w("cute.arch.inline_ptx('red.async.release.gpu.global.add.s32 [{$r0}], {$r1};', write_only_types=[], read_only_args=[gmem_u64, val])")
        w("")
    if is_2cta:
        w("@cute.jit")
        w("def _mapa_cluster_u32(smem_u32: Uint32, peer_rank: Int32) -> Uint32:")
        with w.block():
            w("return cute.arch.inline_ptx('mapa.shared::cluster.u32 {$w0}, {$r0}, {$r1};', write_only_types=[Uint32], read_only_args=[smem_u32, peer_rank])")
        w("")
        w("@cute.jit")
        w("def _mbar_expect_tx_cluster(peer_mbar_u32: Uint32, nbytes: Int32):")
        with w.block():
            w("cute.arch.inline_ptx('mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [{$r0}], {$r1};', write_only_types=[], read_only_args=[peer_mbar_u32, nbytes])")
        w("")
        w("@cute.jit")
        w("def _mbar_arrive_cluster(peer_mbar_u32: Uint32):")
        with w.block():
            w("cute.arch.inline_ptx('mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [{$r0}];', write_only_types=[], read_only_args=[peer_mbar_u32])")
        w("")
        w("@cute.jit")
        w("def _cp_async_bulk_s2s_cluster(peer_smem_u32: Uint32, local_smem_u32: Uint32, nbytes: Int32, peer_mbar_u32: Uint32):")
        with w.block():
            w("cute.arch.inline_ptx('cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [{$r0}], [{$r1}], {$r2}, [{$r3}];', write_only_types=[], read_only_args=[peer_smem_u32, local_smem_u32, nbytes, peer_mbar_u32])")
        w("")


# --------------------------------------------------------------------------- v2 Main Emitter (Stage A 1-CTA & Stage B 2-CTA)
