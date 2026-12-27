# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL ``@cute.kernel`` factories for bounded row gather and scatter.

Intentionally omits ``from __future__ import annotations`` so CuTe ``FrontendNext``
resolves lazily imported annotations cleanly on Python 3.14. Zero top-level ``cutlass``,
``cuda``, or ``torch`` imports and zero module-level mutable state.
"""
from types import MappingProxyType

_ROW_COPY_VEC_BYTES = MappingProxyType({"v4": 16, "b32": 4, "u16": 2, "u8": 1})
_ROW_IDX_DTYPES = ("int32", "int64")
_ROW_ACC_DTYPES = ("bfloat16", "float32")


def _validate_idx_dtype(dt_idx: str) -> str:
    if dt_idx not in _ROW_IDX_DTYPES:
        raise ValueError(f"unsupported index dtype {dt_idx!r}; expected one of {_ROW_IDX_DTYPES}")
    return dt_idx


def _validate_copy_vec_mode(vec_mode: str) -> str:
    if vec_mode not in _ROW_COPY_VEC_BYTES:
        raise ValueError(f"unsupported vec_mode {vec_mode!r}; expected one of {tuple(_ROW_COPY_VEC_BYTES)}")
    return vec_mode


def make_gather_rows_bounded_kernel(vec_mode: str = "v4", dt_idx: str = "int32"):
    """CuTe DSL factory for CUDAGraph-safe bounded row gather (zero host sync, 0 B spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    v_mode = _validate_copy_vec_mode(vec_mode)
    idx_dt = _validate_idx_dtype(dt_idx)
    elem_b = int(_ROW_COPY_VEC_BYTES[v_mode])
    stride_b = 256 * elem_b

    @cute.kernel
    def _gather_rows_bounded_kernel(
        src_ptr: cutlass.Int64,
        indices_ptr: cutlass.Int64,
        count_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        row_bytes: cutlass.Int64,
        n_src: cutlass.Int32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        cnt_p = cute.make_ptr(cutlass.Int32, count_ptr, cutlass.AddressSpace.gmem, assumed_align=4)
        cnt = cute.make_tensor(cnt_p, (1,))[0]
        if row < cnt:
            srow = cutlass.Int64(-1)
            if cutlass.const_expr(idx_dt == "int32"):
                idx_p = cute.make_ptr(cutlass.Int32, indices_ptr, cutlass.AddressSpace.gmem, assumed_align=4)
                idx_s = cute.make_tensor(idx_p, (row + cutlass.Int32(1),))[row]
                srow = cutlass.Int64(idx_s)
            else:
                idx_p = cute.make_ptr(cutlass.Int64, indices_ptr, cutlass.AddressSpace.gmem, assumed_align=8)
                srow = cute.make_tensor(idx_p, (row + cutlass.Int32(1),))[row]

            if srow >= cutlass.Int64(0) and srow < cutlass.Int64(n_src):
                src_row = src_ptr + srow * row_bytes
                dst_row = out_ptr + cutlass.Int64(row) * row_bytes
                col = cutlass.Int64(tid) * cutlass.Int64(elem_b)
                while col < row_bytes:
                    s_addr = src_row + col
                    d_addr = dst_row + col
                    if cutlass.const_expr(v_mode == "v4"):
                        r0, r1, r2, r3 = cute.arch.inline_ptx(
                            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
                            write_only_types=[
                                cutlass.Uint32,
                                cutlass.Uint32,
                                cutlass.Uint32,
                                cutlass.Uint32,
                            ],
                            read_only_args=[cutlass.Uint64(s_addr)],
                            has_side_effects=True,
                        )
                        cute.arch.inline_ptx(
                            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
                            read_only_args=[cutlass.Uint64(d_addr), r0, r1, r2, r3],
                            has_side_effects=True,
                        )
                    elif cutlass.const_expr(v_mode == "b32"):
                        sp = cute.make_ptr(cutlass.Uint32, s_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                        dp = cute.make_ptr(cutlass.Uint32, d_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                        cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                    elif cutlass.const_expr(v_mode == "u16"):
                        sp = cute.make_ptr(cutlass.Uint16, s_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        dp = cute.make_ptr(cutlass.Uint16, d_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                    else:
                        sp = cute.make_ptr(cutlass.Uint8, s_addr, cutlass.AddressSpace.gmem, assumed_align=1)
                        dp = cute.make_ptr(cutlass.Uint8, d_addr, cutlass.AddressSpace.gmem, assumed_align=1)
                        cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                    col = col + cutlass.Int64(stride_b)

    @cute.jit
    def _launch(
        src_ptr: cutlass.Int64,
        indices_ptr: cutlass.Int64,
        count_ptr: cutlass.Int64,
        out_ptr: cutlass.Int64,
        row_bytes: cutlass.Int64,
        n_src: cutlass.Int32,
        max_rows: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _gather_rows_bounded_kernel(
            src_ptr, indices_ptr, count_ptr, out_ptr, row_bytes, n_src
        ).launch(
            grid=(max_rows, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(64),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"vec_mode": v_mode, "dt_idx": idx_dt}


def make_scatter_rows_bounded_kernel(
    vec_mode: str = "v4",
    dt_idx: str = "int32",
    accumulate: bool = False,
    dtype: str = "bfloat16",
):
    """CuTe DSL factory for CUDAGraph-safe deterministic bounded row scatter (zero atomics, 0 B spills)."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute

    idx_dt = _validate_idx_dtype(dt_idx)
    acc = bool(accumulate)
    dt = str(dtype)
    if acc:
        if dt not in _ROW_ACC_DTYPES:
            raise ValueError(
                f"scatter_rows_bounded(accumulate=True) supports dtype in {_ROW_ACC_DTYPES}, got {dt!r}"
            )
        if vec_mode not in ("v4", "scalar"):
            raise ValueError(
                f"scatter_rows_bounded(accumulate=True) vec_mode must be 'v4' or 'scalar', got {vec_mode!r}"
            )
        v_mode = vec_mode
        elem_b = 16 if v_mode == "v4" else (4 if dt == "float32" else 2)
    else:
        v_mode = _validate_copy_vec_mode(vec_mode)
        elem_b = int(_ROW_COPY_VEC_BYTES[v_mode])
    stride_b = 256 * elem_b

    @cute.kernel
    def _scatter_rows_bounded_kernel(
        dst_ptr: cutlass.Int64,
        src_ptr: cutlass.Int64,
        indices_ptr: cutlass.Int64,
        count_ptr: cutlass.Int64,
        row_bytes: cutlass.Int64,
        n_dst: cutlass.Int32,
    ):
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()

        cnt_p = cute.make_ptr(cutlass.Int32, count_ptr, cutlass.AddressSpace.gmem, assumed_align=4)
        cnt = cute.make_tensor(cnt_p, (1,))[0]
        if row < cnt:
            drow = cutlass.Int64(-1)
            if cutlass.const_expr(idx_dt == "int32"):
                idx_p = cute.make_ptr(cutlass.Int32, indices_ptr, cutlass.AddressSpace.gmem, assumed_align=4)
                idx_s = cute.make_tensor(idx_p, (row + cutlass.Int32(1),))[row]
                drow = cutlass.Int64(idx_s)
            else:
                idx_p = cute.make_ptr(cutlass.Int64, indices_ptr, cutlass.AddressSpace.gmem, assumed_align=8)
                drow = cute.make_tensor(idx_p, (row + cutlass.Int32(1),))[row]

            if drow >= cutlass.Int64(0) and drow < cutlass.Int64(n_dst):
                dst_row = dst_ptr + drow * row_bytes
                src_row = src_ptr + cutlass.Int64(row) * row_bytes
                col = cutlass.Int64(tid) * cutlass.Int64(elem_b)
                while col < row_bytes:
                    s_addr = src_row + col
                    d_addr = dst_row + col
                    if cutlass.const_expr(not acc):
                        if cutlass.const_expr(v_mode == "v4"):
                            r0, r1, r2, r3 = cute.arch.inline_ptx(
                                "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
                                write_only_types=[
                                    cutlass.Uint32,
                                    cutlass.Uint32,
                                    cutlass.Uint32,
                                    cutlass.Uint32,
                                ],
                                read_only_args=[cutlass.Uint64(s_addr)],
                                has_side_effects=True,
                            )
                            cute.arch.inline_ptx(
                                "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
                                read_only_args=[cutlass.Uint64(d_addr), r0, r1, r2, r3],
                                has_side_effects=True,
                            )
                        elif cutlass.const_expr(v_mode == "b32"):
                            sp = cute.make_ptr(cutlass.Uint32, s_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                            dp = cute.make_ptr(cutlass.Uint32, d_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                            cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                        elif cutlass.const_expr(v_mode == "u16"):
                            sp = cute.make_ptr(cutlass.Uint16, s_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                            dp = cute.make_ptr(cutlass.Uint16, d_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                            cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                        else:
                            sp = cute.make_ptr(cutlass.Uint8, s_addr, cutlass.AddressSpace.gmem, assumed_align=1)
                            dp = cute.make_ptr(cutlass.Uint8, d_addr, cutlass.AddressSpace.gmem, assumed_align=1)
                            cute.make_tensor(dp, (1,))[0] = cute.make_tensor(sp, (1,))[0]
                    elif cutlass.const_expr(dt == "float32" and v_mode == "v4"):
                        fs0, fs1, fs2, fs3 = cute.arch.inline_ptx(
                            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
                            write_only_types=[
                                cutlass.Float32,
                                cutlass.Float32,
                                cutlass.Float32,
                                cutlass.Float32,
                            ],
                            read_only_args=[cutlass.Uint64(s_addr)],
                            has_side_effects=True,
                        )
                        fd0, fd1, fd2, fd3 = cute.arch.inline_ptx(
                            "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
                            write_only_types=[
                                cutlass.Float32,
                                cutlass.Float32,
                                cutlass.Float32,
                                cutlass.Float32,
                            ],
                            read_only_args=[cutlass.Uint64(d_addr)],
                            has_side_effects=True,
                        )
                        cute.arch.inline_ptx(
                            "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
                            read_only_args=[
                                cutlass.Uint64(d_addr),
                                fd0 + fs0,
                                fd1 + fs1,
                                fd2 + fs2,
                                fd3 + fs3,
                            ],
                            has_side_effects=True,
                        )
                    elif cutlass.const_expr(dt == "float32"):
                        sp = cute.make_ptr(cutlass.Float32, s_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                        dp = cute.make_ptr(cutlass.Float32, d_addr, cutlass.AddressSpace.gmem, assumed_align=4)
                        dt_v = cute.make_tensor(dp, (1,))[0]
                        st_v = cute.make_tensor(sp, (1,))[0]
                        cute.make_tensor(dp, (1,))[0] = dt_v + st_v
                    elif cutlass.const_expr(dt == "bfloat16" and v_mode == "v4"):
                        s0, s1, s2, s3 = cute.arch.inline_ptx(
                            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
                            write_only_types=[
                                cutlass.Uint32,
                                cutlass.Uint32,
                                cutlass.Uint32,
                                cutlass.Uint32,
                            ],
                            read_only_args=[cutlass.Uint64(s_addr)],
                            has_side_effects=True,
                        )
                        d0, d1, d2, d3 = cute.arch.inline_ptx(
                            "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
                            write_only_types=[
                                cutlass.Uint32,
                                cutlass.Uint32,
                                cutlass.Uint32,
                                cutlass.Uint32,
                            ],
                            read_only_args=[cutlass.Uint64(d_addr)],
                            has_side_effects=True,
                        )
                        out_words = []
                        for sw, dw in ((s0, d0), (s1, d1), (s2, d2), (s3, d3)):
                            o_w = cute.arch.inline_ptx(
                                "{\n"
                                "  .reg .b32 r_slo, r_shi, r_dlo, r_dhi;\n"
                                "  .reg .f32 f_slo, f_shi, f_dlo, f_dhi;\n"
                                "  shl.b32 r_slo, $1, 16;\n"
                                "  and.b32 r_shi, $1, 0xFFFF0000;\n"
                                "  mov.b32 f_slo, r_slo;\n"
                                "  mov.b32 f_shi, r_shi;\n"
                                "  shl.b32 r_dlo, $2, 16;\n"
                                "  and.b32 r_dhi, $2, 0xFFFF0000;\n"
                                "  mov.b32 f_dlo, r_dlo;\n"
                                "  mov.b32 f_dhi, r_dhi;\n"
                                "  add.f32 f_dlo, f_dlo, f_slo;\n"
                                "  add.f32 f_dhi, f_dhi, f_shi;\n"
                                "  cvt.rn.bf16x2.f32 $0, f_dhi, f_dlo;\n"
                                "}",
                                write_only_types=[cutlass.Uint32],
                                read_only_args=[sw, dw],
                                has_side_effects=False,
                            )
                            out_words.append(o_w)
                        cute.arch.inline_ptx(
                            "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
                            read_only_args=[
                                cutlass.Uint64(d_addr),
                                out_words[0],
                                out_words[1],
                                out_words[2],
                                out_words[3],
                            ],
                            has_side_effects=True,
                        )
                    else:
                        sp = cute.make_ptr(cutlass.BFloat16, s_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        dp = cute.make_ptr(cutlass.BFloat16, d_addr, cutlass.AddressSpace.gmem, assumed_align=2)
                        sv = cutlass.Float32(cute.make_tensor(sp, (1,))[0])
                        dv = cutlass.Float32(cute.make_tensor(dp, (1,))[0])
                        cute.make_tensor(dp, (1,))[0] = cutlass.BFloat16(dv + sv)
                    col = col + cutlass.Int64(stride_b)

    @cute.jit
    def _launch(
        dst_ptr: cutlass.Int64,
        src_ptr: cutlass.Int64,
        indices_ptr: cutlass.Int64,
        count_ptr: cutlass.Int64,
        row_bytes: cutlass.Int64,
        n_dst: cutlass.Int32,
        max_rows: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _scatter_rows_bounded_kernel(
            dst_ptr, src_ptr, indices_ptr, count_ptr, row_bytes, n_dst
        ).launch(
            grid=(max_rows, 1, 1),
            block=(256, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(64),
        cutlass.Int32(1),
        cutlass.Int32(1),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {
        "vec_mode": v_mode,
        "dt_idx": idx_dt,
        "accumulate": acc,
        "dtype": dt if acc else "",
    }


__all__ = ["make_gather_rows_bounded_kernel", "make_scatter_rows_bounded_kernel"]
