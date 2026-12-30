# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Unified CuTe DSL Layer-2 AOT Blackwell Kernels for Symmetric INT8 Recurrent State Compression.

Implements 0-SMEM (for ``scale_axis in {"v", "k"}``) and 40-B-SMEM (for ``scale_axis="head"``)
symmetric INT8 (``[-127, 127]``) state pack & unpack kernels across ``sm_120a``, ``sm_100a``,
``sm_100f``, ``sm_103f``, and ``sm_107f`` with:
  - ``0 B`` local-memory stack spills
  - ``0`` floating-point atomics (100% 0-bit deterministic reductions)
  - NaN-propagating ``max.NaN.f32`` reduction and exact power-of-2 (``2^24``) prescaling for
    tiny normal/subnormal states (``max_abs < 1e-35``) so ``127.0 / max_abs`` never overflows
  - Native Blackwell Programmatic Dependent Launch (PDL) with ``pdl=False`` opt-out
  - Default ``scale_axis="v"``: per-``(slot, head, dv)`` FP32 scale reducing ``max_abs`` across
    ``dk``, isolating fixed outlier channels along ``dv`` so non-outlier channels retain full
    INT8 resolution
  - Optional indirect ``slot_ids: int32[B]`` indexing ``state[slot_ids[b]]`` with CTA-uniform
    masked/OOB no-op (``slot < 0`` or ``slot >= num_slots``) flowing through
    ``griddepcontrol_launch_dependents()``.

NOTE: Intentionally omits ``from __future__ import annotations`` so CuTe 4.9.0 ``FrontendNext``
resolves lazy ``cutlass`` annotations cleanly on Python 3.14. ZERO top-level ``cutlass``,
``cuda``, or ``torch`` imports.
"""

_OPS_CACHE = None

_VALID_STATE_DTYPES = ("float32", "bfloat16")
_VALID_SCALE_AXES = ("v", "k", "head")


def _norm_state_dtype(dt: str, name: str, fn: str) -> str:
    s = str(dt).strip().lower()
    if s in ("f32", "fp32", "float32"):
        return "float32"
    if s in ("bf16", "bfloat16"):
        return "bfloat16"
    raise ValueError(f"{fn}: {name} must be 'float32' or 'bfloat16', got {dt!r}")


def _norm_scale_axis(axis: str, fn: str) -> str:
    s = str(axis).strip().lower()
    if s not in _VALID_SCALE_AXES:
        raise ValueError(f"{fn}: scale_axis must be one of {_VALID_SCALE_AXES}, got {axis!r}")
    return s


def _ops():
    """Return cached namespace of lazy CuTe DSL ``@dsl_user_op`` Blackwell primitives."""
    global _OPS_CACHE
    if _OPS_CACHE is not None:
        return _OPS_CACHE

    import cutlass
    import cutlass.cute.arch as arch
    from cutlass import dsl_user_op

    from sleek.dsl._device import arch_ops as ao

    class _NS:
        pass

    ns = _NS()
    ns.ao = ao

    @dsl_user_op
    def smem_ptr_u32(smem_ptr, *, loc=None, ip=None):
        from cutlass._mlir.dialects import llvm as _llvm

        sp = smem_ptr.to_llvm_ptr(loc=loc, ip=ip) if hasattr(smem_ptr, "to_llvm_ptr") else smem_ptr.llvm_ptr
        return cutlass.Uint32(_llvm.ptrtoint(cutlass.Uint32.mlir_type, sp, loc=loc, ip=ip))

    @dsl_user_op
    def ld_g_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_bf16_f32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .b16 h; ld.global.u16 h, [{$r0}]; cvt.f32.bf16 {$w0}, h; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_s32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.s32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_g_s8_i32(addr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.global.s8 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Uint64(addr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_bf16_f32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "{ .reg .b16 h; cvt.rn.bf16.f32 h, {$r1}; st.global.u16 [{$r0}], h; }",
            read_only_args=[cutlass.Uint64(addr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_g_s8_i32(addr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.global.s8 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint64(addr), cutlass.Int32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ld_s_f32(saddr, *, loc=None, ip=None):
        return arch.inline_ptx(
            "ld.shared.f32 {$w0}, [{$r0}];",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Uint32(saddr)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def st_s_f32(saddr, val, *, loc=None, ip=None):
        arch.inline_ptx(
            "st.shared.f32 [{$r0}], {$r1};",
            read_only_args=[cutlass.Uint32(saddr), cutlass.Float32(val)],
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def abs_f32(x, *, loc=None, ip=None):
        return arch.inline_ptx(
            "abs.f32 {$w0}, {$r0};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(x)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def max_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "max.NaN.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def div_rn_f32(a, b, *, loc=None, ip=None):
        return arch.inline_ptx(
            "div.rn.f32 {$w0}, {$r0}, {$r1};",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Float32(a), cutlass.Float32(b)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def quant_sym_i8(val, inv_scale, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .f32 s; .reg .s32 q; mul.rn.f32 s, {$r0}, {$r1}; cvt.rni.s32.f32 q, s; max.s32 q, q, -127; min.s32 {$w0}, q, 127; }",
            write_only_types=[cutlass.Int32],
            read_only_args=[cutlass.Float32(val), cutlass.Float32(inv_scale)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def dequant_i8_f32(q_val, scale, *, loc=None, ip=None):
        return arch.inline_ptx(
            "{ .reg .f32 qf; cvt.rn.f32.s32 qf, {$r0}; mul.rn.f32 {$w0}, qf, {$r1}; }",
            write_only_types=[cutlass.Float32],
            read_only_args=[cutlass.Int32(q_val), cutlass.Float32(scale)],
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )

    def ld_state(addr, dt: str):
        return ld_g_bf16_f32(addr) if dt == "bfloat16" else ld_g_f32(addr)

    def st_state(addr, val, dt: str):
        if dt == "bfloat16":
            st_g_bf16_f32(addr, val)
        else:
            st_g_f32(addr, val)

    def warp_reduce_max(val):
        v = val
        for off in (16, 8, 4, 2, 1):
            other = ao.shfl_bfly_mask(v, off)
            v = max_f32(v, other)
        return v

    def compute_scale_params(max_abs):
        scale = div_rn_f32(max_abs, cutlass.Float32(127.0))
        active = scale > cutlass.Float32(0.0)
        tiny = active & (max_abs < cutlass.Float32(1e-35))
        prescale = cutlass.select_(tiny, cutlass.Float32(16777216.0), cutlass.Float32(1.0))
        denom = cutlass.select_(active, max_abs * prescale, cutlass.Float32(1.0))
        inv_scale = cutlass.select_(
            active, div_rn_f32(cutlass.Float32(127.0), denom), cutlass.Float32(0.0)
        )
        return scale, prescale, inv_scale

    ns.smem_ptr_u32 = smem_ptr_u32
    ns.ld_g_f32 = ld_g_f32
    ns.ld_g_bf16_f32 = ld_g_bf16_f32
    ns.ld_g_s32 = ld_g_s32
    ns.ld_g_s8_i32 = ld_g_s8_i32
    ns.st_g_f32 = st_g_f32
    ns.st_g_bf16_f32 = st_g_bf16_f32
    ns.st_g_s8_i32 = st_g_s8_i32
    ns.ld_s_f32 = ld_s_f32
    ns.st_s_f32 = st_s_f32
    ns.abs_f32 = abs_f32
    ns.max_f32 = max_f32
    ns.div_rn_f32 = div_rn_f32
    ns.quant_sym_i8 = quant_sym_i8
    ns.dequant_i8_f32 = dequant_i8_f32
    ns.ld_state = ld_state
    ns.st_state = st_state
    ns.warp_reduce_max = warp_reduce_max
    ns.compute_scale_params = compute_scale_params

    _OPS_CACHE = ns
    return ns


def make_pack_state_int8_kernel(
    *,
    dtype: str = "float32",
    scale_axis: str = "v",
    has_slot_ids: bool = False,
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for symmetric INT8 (``[-127, 127]``) state packing.

    Layout: ``state[num_slots, H, DK, DV]`` -> ``packed[B, H, DK, DV]`` (``int8``) and ``scale``:
      - ``scale_axis="v"``: ``scale[B, H, DV]`` (reduces ``max_abs`` across ``DK``; coalesced along ``DV``).
      - ``scale_axis="k"``: ``scale[B, H, DK]`` (reduces ``max_abs`` across ``DV``; warp-per-row).
      - ``scale_axis="head"``: ``scale[B, H]`` (reduces ``max_abs`` across ``DK * DV``; CTA-per-head).
    When ``has_slot_ids=True``, reads ``slot = slot_ids[b]`` and indexes ``state[slot, h]``,
    performing a CTA-uniform no-op when ``slot < 0`` or ``slot >= num_slots``.
    """
    fn = "make_pack_state_int8_kernel"
    st_dt = _norm_state_dtype(dtype, "dtype", fn)
    axis = _norm_scale_axis(scale_axis, fn)
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl)
    st_eb = 2 if st_dt == "bfloat16" else 4

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    if axis == "v":
        threads = 64

        @cute.jit
        def _pack_v_body(state_ptr, packed_ptr, scale_ptr, st_nh, pk_nh, dv, DK, DV):
            DK64 = cutlass.Uint64(DK)
            DV64 = cutlass.Uint64(DV)
            dv64 = cutlass.Uint64(dv)
            st_base = st_nh * DK64 * DV64 + dv64
            pk_base = pk_nh * DK64 * DV64 + dv64
            src_p = state_ptr + st_base * cutlass.Uint64(st_eb)
            st_stride = DV64 * cutlass.Uint64(st_eb)

            max_abs = cutlass.Float32(0.0)
            k = cutlass.Uint32(0)
            while k < DK:
                v = op.ld_state(src_p + cutlass.Uint64(k) * st_stride, st_dt)
                max_abs = op.max_f32(max_abs, op.abs_f32(v))
                k = k + cutlass.Uint32(1)

            scale, prescale, inv_scale = op.compute_scale_params(max_abs)
            op.st_g_f32(scale_ptr + ((pk_nh * DV64 + dv64) << cutlass.Uint64(2)), scale)

            dst_p = packed_ptr + pk_base
            k = cutlass.Uint32(0)
            while k < DK:
                k64 = cutlass.Uint64(k)
                v = op.ld_state(src_p + k64 * st_stride, st_dt)
                q = op.quant_sym_i8(v * prescale, inv_scale)
                op.st_g_s8_i32(dst_p + k64 * DV64, q)
                k = k + cutlass.Uint32(1)

        if not slots_f:
            @cute.kernel
            def _pack_v_kernel(
                state_ptr: cutlass.Uint64,
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
            ):
                nh_i, dv_blk_i, _ = arch.block_idx()
                tid_i, _, _ = arch.thread_idx()
                nh = cutlass.Uint32(nh_i)
                dv = cutlass.Uint32(dv_blk_i) * cutlass.Uint32(threads) + cutlass.Uint32(tid_i)
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_wait()
                if (nh < NH) & (dv < DV):
                    nh64 = cutlass.Uint64(nh)
                    _pack_v_body(state_ptr, packed_ptr, scale_ptr, nh64, nh64, dv, DK, DV)
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_launch_dependents()

            @cute.jit
            def _launch_v(
                state_ptr: cutlass.Uint64,
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
                grid_x: cutlass.Int32,
                grid_y: cutlass.Int32,
                stream: cuda_driver.CUstream,
            ):
                _pack_v_kernel(state_ptr, packed_ptr, scale_ptr, NH, DK, DV).launch(
                    grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
                )

            fake_args = (
                cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
                cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
                cutlass.Int32(1), cutlass.Int32(1), cuda_driver.CUstream(0),
            )
            return _launch_v, fake_args

        @cute.kernel
        def _pack_v_slots_kernel(
            state_ptr: cutlass.Uint64,
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
        ):
            nh_i, dv_blk_i, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            nh = cutlass.Uint32(nh_i)
            dv = cutlass.Uint32(dv_blk_i) * cutlass.Uint32(threads) + cutlass.Uint32(tid_i)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()
            if (nh < NH) & (dv < DV):
                b = nh // H
                h = nh % H
                slot_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
                if (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots):
                    st_nh = cutlass.Uint64(cutlass.Uint32(slot_raw)) * cutlass.Uint64(H) + cutlass.Uint64(h)
                    _pack_v_body(state_ptr, packed_ptr, scale_ptr, st_nh, cutlass.Uint64(nh), dv, DK, DV)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_v_slots(
            state_ptr: cutlass.Uint64,
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _pack_v_slots_kernel(state_ptr, packed_ptr, scale_ptr, NH, DK, DV, H, slot_ids_ptr, num_slots).launch(
                grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args_sl = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
            cutlass.Int32(1), cutlass.Int32(1),
            cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_v_slots, fake_args_sl

    if axis == "k":
        threads = 128

        @cute.jit
        def _pack_k_body(state_ptr, packed_ptr, scale_ptr, st_nh, pk_nh, k, lane, DK, DV):
            DK64 = cutlass.Uint64(DK)
            DV64 = cutlass.Uint64(DV)
            st_row_idx = st_nh * DK64 + cutlass.Uint64(k)
            pk_row_idx = pk_nh * DK64 + cutlass.Uint64(k)
            src_row = state_ptr + (st_row_idx * DV64) * cutlass.Uint64(st_eb)
            dst_row = packed_ptr + pk_row_idx * DV64

            max_abs = cutlass.Float32(0.0)
            dv = lane
            while dv < DV:
                v = op.ld_state(src_row + cutlass.Uint64(dv) * cutlass.Uint64(st_eb), st_dt)
                max_abs = op.max_f32(max_abs, op.abs_f32(v))
                dv = dv + cutlass.Uint32(32)
            max_abs = op.warp_reduce_max(max_abs)

            scale, prescale, inv_scale = op.compute_scale_params(max_abs)
            if lane == cutlass.Uint32(0):
                op.st_g_f32(scale_ptr + (pk_row_idx << cutlass.Uint64(2)), scale)

            dv = lane
            while dv < DV:
                dv64 = cutlass.Uint64(dv)
                v = op.ld_state(src_row + dv64 * cutlass.Uint64(st_eb), st_dt)
                q = op.quant_sym_i8(v * prescale, inv_scale)
                op.st_g_s8_i32(dst_row + dv64, q)
                dv = dv + cutlass.Uint32(32)

        if not slots_f:
            @cute.kernel
            def _pack_k_kernel(
                state_ptr: cutlass.Uint64,
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
            ):
                nh_i, k_blk_i, _ = arch.block_idx()
                tid_i, _, _ = arch.thread_idx()
                nh = cutlass.Uint32(nh_i)
                tid = cutlass.Uint32(tid_i)
                warp = tid >> cutlass.Uint32(5)
                lane = tid & cutlass.Uint32(31)
                k = cutlass.Uint32(k_blk_i) * cutlass.Uint32(4) + warp
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_wait()
                if (nh < NH) & (k < DK):
                    nh64 = cutlass.Uint64(nh)
                    _pack_k_body(state_ptr, packed_ptr, scale_ptr, nh64, nh64, k, lane, DK, DV)
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_launch_dependents()

            @cute.jit
            def _launch_k(
                state_ptr: cutlass.Uint64,
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
                grid_x: cutlass.Int32,
                grid_y: cutlass.Int32,
                stream: cuda_driver.CUstream,
            ):
                _pack_k_kernel(state_ptr, packed_ptr, scale_ptr, NH, DK, DV).launch(
                    grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
                )

            fake_args = (
                cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
                cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
                cutlass.Int32(1), cutlass.Int32(16), cuda_driver.CUstream(0),
            )
            return _launch_k, fake_args

        @cute.kernel
        def _pack_k_slots_kernel(
            state_ptr: cutlass.Uint64,
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
        ):
            nh_i, k_blk_i, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            nh = cutlass.Uint32(nh_i)
            tid = cutlass.Uint32(tid_i)
            warp = tid >> cutlass.Uint32(5)
            lane = tid & cutlass.Uint32(31)
            k = cutlass.Uint32(k_blk_i) * cutlass.Uint32(4) + warp
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()
            if (nh < NH) & (k < DK):
                b = nh // H
                h = nh % H
                slot_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
                if (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots):
                    st_nh = cutlass.Uint64(cutlass.Uint32(slot_raw)) * cutlass.Uint64(H) + cutlass.Uint64(h)
                    _pack_k_body(state_ptr, packed_ptr, scale_ptr, st_nh, cutlass.Uint64(nh), k, lane, DK, DV)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_k_slots(
            state_ptr: cutlass.Uint64,
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _pack_k_slots_kernel(state_ptr, packed_ptr, scale_ptr, NH, DK, DV, H, slot_ids_ptr, num_slots).launch(
                grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args_sl = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
            cutlass.Int32(1), cutlass.Int32(16),
            cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_k_slots, fake_args_sl

    # scale_axis == "head": 256 threads per (slot, head), sInv holds (inv_scale, prescale)
    threads = 256

    @cute.jit
    def _pack_head_body(state_ptr, packed_ptr, scale_ptr, st_nh, pk_nh, tid, warp, lane, DK, DV, smax_base, sinv_base):
        total = cutlass.Uint64(DK) * cutlass.Uint64(DV)
        src_base = state_ptr + (st_nh * total) * cutlass.Uint64(st_eb)
        dst_base = packed_ptr + pk_nh * total

        local_max = cutlass.Float32(0.0)
        idx = cutlass.Uint64(tid)
        while idx < total:
            v = op.ld_state(src_base + idx * cutlass.Uint64(st_eb), st_dt)
            local_max = op.max_f32(local_max, op.abs_f32(v))
            idx = idx + cutlass.Uint64(threads)
        wmax = op.warp_reduce_max(local_max)
        if lane == cutlass.Uint32(0):
            op.st_s_f32(smax_base + (warp << cutlass.Uint32(2)), wmax)
        arch.sync_threads()

        if tid == cutlass.Uint32(0):
            bmax = op.ld_s_f32(smax_base)
            for wi in cutlass.range_constexpr(1, 8):
                bmax = op.max_f32(bmax, op.ld_s_f32(smax_base + cutlass.Uint32(wi * 4)))
            scale, prescale, inv_scale = op.compute_scale_params(bmax)
            op.st_g_f32(scale_ptr + (pk_nh << cutlass.Uint64(2)), scale)
            op.st_s_f32(sinv_base, inv_scale)
            op.st_s_f32(sinv_base + cutlass.Uint32(4), prescale)
        arch.sync_threads()

        inv_s = op.ld_s_f32(sinv_base)
        pre_s = op.ld_s_f32(sinv_base + cutlass.Uint32(4))
        idx = cutlass.Uint64(tid)
        while idx < total:
            v = op.ld_state(src_base + idx * cutlass.Uint64(st_eb), st_dt)
            q = op.quant_sym_i8(v * pre_s, inv_s)
            op.st_g_s8_i32(dst_base + idx, q)
            idx = idx + cutlass.Uint64(threads)

    if not slots_f:
        @cute.kernel
        def _pack_head_kernel(
            state_ptr: cutlass.Uint64,
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
        ):
            sMax_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=16)
            sInv_ptr = arch.alloc_smem(cutlass.Float32, 2, alignment=16)
            smax_base = op.smem_ptr_u32(sMax_ptr)
            sinv_base = op.smem_ptr_u32(sInv_ptr)

            nh_i, _, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            nh = cutlass.Uint32(nh_i)
            tid = cutlass.Uint32(tid_i)
            warp = tid >> cutlass.Uint32(5)
            lane = tid & cutlass.Uint32(31)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()

            if nh < NH:
                nh64 = cutlass.Uint64(nh)
                _pack_head_body(state_ptr, packed_ptr, scale_ptr, nh64, nh64, tid, warp, lane, DK, DV, smax_base, sinv_base)

            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_head(
            state_ptr: cutlass.Uint64,
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _pack_head_kernel(state_ptr, packed_ptr, scale_ptr, NH, DK, DV).launch(
                grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
            cutlass.Int32(1), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
        return _launch_head, fake_args

    @cute.kernel
    def _pack_head_slots_kernel(
        state_ptr: cutlass.Uint64,
        packed_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        NH: cutlass.Uint32,
        DK: cutlass.Uint32,
        DV: cutlass.Uint32,
        H: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
    ):
        sMax_ptr = arch.alloc_smem(cutlass.Float32, 8, alignment=16)
        sInv_ptr = arch.alloc_smem(cutlass.Float32, 2, alignment=16)
        smax_base = op.smem_ptr_u32(sMax_ptr)
        sinv_base = op.smem_ptr_u32(sInv_ptr)

        nh_i, _, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        nh = cutlass.Uint32(nh_i)
        tid = cutlass.Uint32(tid_i)
        warp = tid >> cutlass.Uint32(5)
        lane = tid & cutlass.Uint32(31)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()

        if nh < NH:
            b = nh // H
            h = nh % H
            slot_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            # CTA-uniform slot check: all 256 threads skip barriers together on masked rows.
            if (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots):
                st_nh = cutlass.Uint64(cutlass.Uint32(slot_raw)) * cutlass.Uint64(H) + cutlass.Uint64(h)
                _pack_head_body(state_ptr, packed_ptr, scale_ptr, st_nh, cutlass.Uint64(nh), tid, warp, lane, DK, DV, smax_base, sinv_base)

        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_head_slots(
        state_ptr: cutlass.Uint64,
        packed_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        NH: cutlass.Uint32,
        DK: cutlass.Uint32,
        DV: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        H: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _pack_head_slots_kernel(state_ptr, packed_ptr, scale_ptr, NH, DK, DV, H, slot_ids_ptr, num_slots).launch(
            grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args_sl = (
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
        cutlass.Int32(1), cutlass.Int32(1),
        cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_head_slots, fake_args_sl


def make_unpack_state_int8_kernel(
    *,
    out_dtype: str = "float32",
    scale_axis: str = "v",
    has_slot_ids: bool = False,
    pdl: bool = True,
):
    """Build ``@cute.jit`` factory for symmetric INT8 state unpacking back to FP32 or BF16."""
    fn = "make_unpack_state_int8_kernel"
    out_dt = _norm_state_dtype(out_dtype, "out_dtype", fn)
    axis = _norm_scale_axis(scale_axis, fn)
    slots_f = bool(has_slot_ids)
    use_pdl = bool(pdl)
    out_eb = 2 if out_dt == "bfloat16" else 4

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.arch as arch

    op = _ops()
    ao = op.ao

    if axis == "v":
        threads = 64

        @cute.jit
        def _unpack_v_body(packed_ptr, scale_ptr, state_out_ptr, pk_nh, st_nh, dv, DK, DV):
            DK64 = cutlass.Uint64(DK)
            DV64 = cutlass.Uint64(DV)
            dv64 = cutlass.Uint64(dv)
            scale = op.ld_g_f32(scale_ptr + ((pk_nh * DV64 + dv64) << cutlass.Uint64(2)))
            src_p = packed_ptr + (pk_nh * DK64 * DV64 + dv64)
            dst_p = state_out_ptr + (st_nh * DK64 * DV64 + dv64) * cutlass.Uint64(out_eb)
            out_stride = DV64 * cutlass.Uint64(out_eb)
            k = cutlass.Uint32(0)
            while k < DK:
                k64 = cutlass.Uint64(k)
                q = op.ld_g_s8_i32(src_p + k64 * DV64)
                op.st_state(dst_p + k64 * out_stride, op.dequant_i8_f32(q, scale), out_dt)
                k = k + cutlass.Uint32(1)

        if not slots_f:
            @cute.kernel
            def _unpack_v_kernel(
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                state_out_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
            ):
                nh_i, dv_blk_i, _ = arch.block_idx()
                tid_i, _, _ = arch.thread_idx()
                nh = cutlass.Uint32(nh_i)
                dv = cutlass.Uint32(dv_blk_i) * cutlass.Uint32(threads) + cutlass.Uint32(tid_i)
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_wait()
                if (nh < NH) & (dv < DV):
                    nh64 = cutlass.Uint64(nh)
                    _unpack_v_body(packed_ptr, scale_ptr, state_out_ptr, nh64, nh64, dv, DK, DV)
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_launch_dependents()

            @cute.jit
            def _launch_v(
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                state_out_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
                grid_x: cutlass.Int32,
                grid_y: cutlass.Int32,
                stream: cuda_driver.CUstream,
            ):
                _unpack_v_kernel(packed_ptr, scale_ptr, state_out_ptr, NH, DK, DV).launch(
                    grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
                )

            fake_args = (
                cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
                cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
                cutlass.Int32(1), cutlass.Int32(1), cuda_driver.CUstream(0),
            )
            return _launch_v, fake_args

        @cute.kernel
        def _unpack_v_slots_kernel(
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            state_out_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
        ):
            nh_i, dv_blk_i, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            nh = cutlass.Uint32(nh_i)
            dv = cutlass.Uint32(dv_blk_i) * cutlass.Uint32(threads) + cutlass.Uint32(tid_i)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()
            if (nh < NH) & (dv < DV):
                b = nh // H
                h = nh % H
                slot_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
                if (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots):
                    st_nh = cutlass.Uint64(cutlass.Uint32(slot_raw)) * cutlass.Uint64(H) + cutlass.Uint64(h)
                    _unpack_v_body(packed_ptr, scale_ptr, state_out_ptr, cutlass.Uint64(nh), st_nh, dv, DK, DV)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_v_slots(
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            state_out_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _unpack_v_slots_kernel(packed_ptr, scale_ptr, state_out_ptr, NH, DK, DV, H, slot_ids_ptr, num_slots).launch(
                grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args_sl = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
            cutlass.Int32(1), cutlass.Int32(1),
            cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_v_slots, fake_args_sl

    if axis == "k":
        threads = 128

        @cute.jit
        def _unpack_k_body(packed_ptr, scale_ptr, state_out_ptr, pk_nh, st_nh, k, lane, DK, DV):
            DK64 = cutlass.Uint64(DK)
            DV64 = cutlass.Uint64(DV)
            pk_row_idx = pk_nh * DK64 + cutlass.Uint64(k)
            st_row_idx = st_nh * DK64 + cutlass.Uint64(k)
            scale = op.ld_g_f32(scale_ptr + (pk_row_idx << cutlass.Uint64(2)))
            src_row = packed_ptr + pk_row_idx * DV64
            dst_row = state_out_ptr + (st_row_idx * DV64) * cutlass.Uint64(out_eb)
            dv = lane
            while dv < DV:
                dv64 = cutlass.Uint64(dv)
                q = op.ld_g_s8_i32(src_row + dv64)
                op.st_state(dst_row + dv64 * cutlass.Uint64(out_eb), op.dequant_i8_f32(q, scale), out_dt)
                dv = dv + cutlass.Uint32(32)

        if not slots_f:
            @cute.kernel
            def _unpack_k_kernel(
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                state_out_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
            ):
                nh_i, k_blk_i, _ = arch.block_idx()
                tid_i, _, _ = arch.thread_idx()
                nh = cutlass.Uint32(nh_i)
                tid = cutlass.Uint32(tid_i)
                warp = tid >> cutlass.Uint32(5)
                lane = tid & cutlass.Uint32(31)
                k = cutlass.Uint32(k_blk_i) * cutlass.Uint32(4) + warp
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_wait()
                if (nh < NH) & (k < DK):
                    nh64 = cutlass.Uint64(nh)
                    _unpack_k_body(packed_ptr, scale_ptr, state_out_ptr, nh64, nh64, k, lane, DK, DV)
                if cutlass.const_expr(use_pdl):
                    ao.griddepcontrol_launch_dependents()

            @cute.jit
            def _launch_k(
                packed_ptr: cutlass.Uint64,
                scale_ptr: cutlass.Uint64,
                state_out_ptr: cutlass.Uint64,
                NH: cutlass.Uint32,
                DK: cutlass.Uint32,
                DV: cutlass.Uint32,
                grid_x: cutlass.Int32,
                grid_y: cutlass.Int32,
                stream: cuda_driver.CUstream,
            ):
                _unpack_k_kernel(packed_ptr, scale_ptr, state_out_ptr, NH, DK, DV).launch(
                    grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
                )

            fake_args = (
                cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
                cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
                cutlass.Int32(1), cutlass.Int32(16), cuda_driver.CUstream(0),
            )
            return _launch_k, fake_args

        @cute.kernel
        def _unpack_k_slots_kernel(
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            state_out_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
        ):
            nh_i, k_blk_i, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            nh = cutlass.Uint32(nh_i)
            tid = cutlass.Uint32(tid_i)
            warp = tid >> cutlass.Uint32(5)
            lane = tid & cutlass.Uint32(31)
            k = cutlass.Uint32(k_blk_i) * cutlass.Uint32(4) + warp
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()
            if (nh < NH) & (k < DK):
                b = nh // H
                h = nh % H
                slot_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
                if (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots):
                    st_nh = cutlass.Uint64(cutlass.Uint32(slot_raw)) * cutlass.Uint64(H) + cutlass.Uint64(h)
                    _unpack_k_body(packed_ptr, scale_ptr, state_out_ptr, cutlass.Uint64(nh), st_nh, k, lane, DK, DV)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_k_slots(
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            state_out_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            H: cutlass.Uint32,
            slot_ids_ptr: cutlass.Uint64,
            num_slots: cutlass.Uint32,
            stream: cuda_driver.CUstream,
        ):
            _unpack_k_slots_kernel(packed_ptr, scale_ptr, state_out_ptr, NH, DK, DV, H, slot_ids_ptr, num_slots).launch(
                grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args_sl = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
            cutlass.Int32(1), cutlass.Int32(16),
            cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
            cuda_driver.CUstream(0),
        )
        return _launch_k_slots, fake_args_sl

    # scale_axis == "head": 256 threads per (slot, head), 0 SMEM, 0 barriers
    threads = 256

    @cute.jit
    def _unpack_head_body(packed_ptr, scale_ptr, state_out_ptr, pk_nh, st_nh, tid, DK, DV):
        scale = op.ld_g_f32(scale_ptr + (pk_nh << cutlass.Uint64(2)))
        total = cutlass.Uint64(DK) * cutlass.Uint64(DV)
        src_base = packed_ptr + pk_nh * total
        dst_base = state_out_ptr + (st_nh * total) * cutlass.Uint64(out_eb)
        idx = cutlass.Uint64(tid)
        while idx < total:
            q = op.ld_g_s8_i32(src_base + idx)
            op.st_state(dst_base + idx * cutlass.Uint64(out_eb), op.dequant_i8_f32(q, scale), out_dt)
            idx = idx + cutlass.Uint64(threads)

    if not slots_f:
        @cute.kernel
        def _unpack_head_kernel(
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            state_out_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
        ):
            nh_i, _, _ = arch.block_idx()
            tid_i, _, _ = arch.thread_idx()
            nh = cutlass.Uint32(nh_i)
            tid = cutlass.Uint32(tid_i)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_wait()
            if nh < NH:
                nh64 = cutlass.Uint64(nh)
                _unpack_head_body(packed_ptr, scale_ptr, state_out_ptr, nh64, nh64, tid, DK, DV)
            if cutlass.const_expr(use_pdl):
                ao.griddepcontrol_launch_dependents()

        @cute.jit
        def _launch_head(
            packed_ptr: cutlass.Uint64,
            scale_ptr: cutlass.Uint64,
            state_out_ptr: cutlass.Uint64,
            NH: cutlass.Uint32,
            DK: cutlass.Uint32,
            DV: cutlass.Uint32,
            grid_x: cutlass.Int32,
            grid_y: cutlass.Int32,
            stream: cuda_driver.CUstream,
        ):
            _unpack_head_kernel(packed_ptr, scale_ptr, state_out_ptr, NH, DK, DV).launch(
                grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
            )

        fake_args = (
            cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
            cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
            cutlass.Int32(1), cutlass.Int32(1), cuda_driver.CUstream(0),
        )
        return _launch_head, fake_args

    @cute.kernel
    def _unpack_head_slots_kernel(
        packed_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        state_out_ptr: cutlass.Uint64,
        NH: cutlass.Uint32,
        DK: cutlass.Uint32,
        DV: cutlass.Uint32,
        H: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
    ):
        nh_i, _, _ = arch.block_idx()
        tid_i, _, _ = arch.thread_idx()
        nh = cutlass.Uint32(nh_i)
        tid = cutlass.Uint32(tid_i)
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_wait()
        if nh < NH:
            b = nh // H
            h = nh % H
            slot_raw = op.ld_g_s32(slot_ids_ptr + (cutlass.Uint64(b) << cutlass.Uint64(2)))
            if (slot_raw >= cutlass.Int32(0)) & (cutlass.Uint32(slot_raw) < num_slots):
                st_nh = cutlass.Uint64(cutlass.Uint32(slot_raw)) * cutlass.Uint64(H) + cutlass.Uint64(h)
                _unpack_head_body(packed_ptr, scale_ptr, state_out_ptr, cutlass.Uint64(nh), st_nh, tid, DK, DV)
        if cutlass.const_expr(use_pdl):
            ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch_head_slots(
        packed_ptr: cutlass.Uint64,
        scale_ptr: cutlass.Uint64,
        state_out_ptr: cutlass.Uint64,
        NH: cutlass.Uint32,
        DK: cutlass.Uint32,
        DV: cutlass.Uint32,
        grid_x: cutlass.Int32,
        grid_y: cutlass.Int32,
        H: cutlass.Uint32,
        slot_ids_ptr: cutlass.Uint64,
        num_slots: cutlass.Uint32,
        stream: cuda_driver.CUstream,
    ):
        _unpack_head_slots_kernel(packed_ptr, scale_ptr, state_out_ptr, NH, DK, DV, H, slot_ids_ptr, num_slots).launch(
            grid=(grid_x, grid_y, 1), block=(threads, 1, 1), stream=stream, use_pdl=use_pdl
        )

    fake_args_sl = (
        cutlass.Uint64(0), cutlass.Uint64(0), cutlass.Uint64(0),
        cutlass.Uint32(1), cutlass.Uint32(64), cutlass.Uint32(64),
        cutlass.Int32(1), cutlass.Int32(1),
        cutlass.Uint32(1), cutlass.Uint64(0), cutlass.Uint32(1),
        cuda_driver.CUstream(0),
    )
    return _launch_head_slots, fake_args_sl
