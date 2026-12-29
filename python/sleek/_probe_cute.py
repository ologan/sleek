# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CuTe DSL Layer-2 AOT kernel for zero-sync in-graph ``sleek.probe`` (zero raw PTX)."""
# NOTE: No `from __future__ import annotations` — breaks @cute.kernel/@cute.jit under CuTe 4.9.0 FrontendNext.

_BLOCK = 256
_EXP_BINS = 16
_FLT_MAX = 3.402823466e38

_FORMAT_LIMITS = {
    "float8_e4m3fn": (448.0, 2.0 ** -6),
    "e4m3": (448.0, 2.0 ** -6),
    "fp8_e4m3fn": (448.0, 2.0 ** -6),
    "float8_e5m2": (57344.0, 2.0 ** -14),
    "e5m2": (57344.0, 2.0 ** -14),
    "fp8_e5m2": (57344.0, 2.0 ** -14),
    "float4_e2m1fn_x2": (6.0, 1.0),
    "nvfp4": (6.0, 1.0),
    "fp4": (6.0, 1.0),
    "bfloat16": (3.38953139e38, 2.0 ** -126),
    "bf16": (3.38953139e38, 2.0 ** -126),
    "float16": (65504.0, 2.0 ** -14),
    "fp16": (65504.0, 2.0 ** -14),
    "float32": (3.402823466e38, 2.0 ** -126),
    "fp32": (3.402823466e38, 2.0 ** -126),
}


def make_probe_kernel(dtype_name: str, target_format: str):
    """Build a 256-thread single-CTA CuTe AOT probe kernel reducing counts, amax, and 16-bin exp_hist.

    Uses ``Int64`` loop indices and ``Int64`` cursor/ring indexing (safe past ``2^31`` elements and
    ``2^31`` steps) plus bank-conflict-free ``(16, 257)`` SMEM histogram layout. Zero raw PTX.
    """
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.utils import SmemAllocator

    _DT_MAP = {
        "float32": (cutlass.Float32, 4),
        "bfloat16": (cutlass.BFloat16, 2),
        "float16": (cutlass.Float16, 2),
    }
    if dtype_name not in _DT_MAP:
        raise ValueError(
            f"make_probe_kernel supports {sorted(_DT_MAP)}, got {dtype_name!r}"
        )
    fmt_key = str(target_format).strip().lower()
    if fmt_key not in _FORMAT_LIMITS:
        raise ValueError(
            f"make_probe_kernel: unknown target_format {target_format!r}; "
            f"expected one of {sorted(_FORMAT_LIMITS)}"
        )
    elem_ct, elem_align = _DT_MAP[dtype_name]
    max_fin, min_norm = _FORMAT_LIMITS[fmt_key]
    sub_min = _FORMAT_LIMITS[dtype_name][1]

    @cute.kernel
    def _probe_reduce_kernel(
        x_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        amax_ptr: cutlass.Int64,
        hist_ptr: cutlass.Int64,
        steps_ptr: cutlass.Int64,
        numels_ptr: cutlass.Int64,
        cursor_ptr: cutlass.Int64,
        slot_id: cutlass.Int32,
        max_tensors: cutlass.Int32,
        capacity: cutlass.Int32,
        n_elem: cutlass.Int64,
        advance_cursor: cutlass.Int32,
    ):
        tx, _, _ = cute.arch.thread_idx()
        I32 = cutlass.Int32
        I64 = cutlass.Int64
        F32 = cutlass.Float32
        smem = SmemAllocator()
        sh_c = smem.allocate_tensor(I32, cute.make_layout((8, 6)), byte_alignment=16)
        sh_a = smem.allocate_tensor(F32, cute.make_layout((8,)), byte_alignment=16)
        # Pad inner stride from 256 -> 257 to avoid 16-way SMEM bank conflicts during reduction.
        sh_h = smem.allocate_tensor(I32, cute.make_layout((_EXP_BINS, _BLOCK + 1)), byte_alignment=16)

        for b in cutlass.range_constexpr(_EXP_BINS):
            sh_h[b, tx] = I32(0)

        px = cute.make_ptr(elem_ct, x_ptr, cutlass.AddressSpace.gmem, assumed_align=elem_align)
        p_counts = cute.make_ptr(I32, counts_ptr, cutlass.AddressSpace.gmem, assumed_align=4)
        p_amax = cute.make_ptr(F32, amax_ptr, cutlass.AddressSpace.gmem, assumed_align=4)
        p_hist = cute.make_ptr(I32, hist_ptr, cutlass.AddressSpace.gmem, assumed_align=4)
        p_steps = cute.make_ptr(I64, steps_ptr, cutlass.AddressSpace.gmem, assumed_align=8)
        p_numels = cute.make_ptr(I64, numels_ptr, cutlass.AddressSpace.gmem, assumed_align=8)
        p_cursor = cute.make_ptr(I64, cursor_ptr, cutlass.AddressSpace.gmem, assumed_align=8)

        cap64 = I64(capacity)
        mt64 = I64(max_tensors)
        sl64 = I64(slot_id)
        ring_slots = cap64 * mt64

        t_x = cute.make_tensor(px, (n_elem,))
        t_counts = cute.make_tensor(p_counts, (ring_slots * I64(6),))
        t_amax = cute.make_tensor(p_amax, (ring_slots,))
        t_hist = cute.make_tensor(p_hist, (ring_slots * I64(_EXP_BINS),))
        t_steps = cute.make_tensor(p_steps, (cap64,))
        t_numels = cute.make_tensor(p_numels, (ring_slots,))
        t_cursor = cute.make_tensor(p_cursor, (I64(1),))

        nan_c = I32(0)
        inf_c = I32(0)
        zero_c = I32(0)
        sub_c = I32(0)
        sat_c = I32(0)
        udf_c = I32(0)
        local_amax = F32(0.0)

        i = I64(tx)
        step64 = I64(_BLOCK)
        while i < n_elem:
            val = t_x[i].to(F32)
            if val != val:
                nan_c += I32(1)
            else:
                av = val
                if val < F32(0.0):
                    av = -val
                if av > F32(_FLT_MAX):
                    inf_c += I32(1)
                else:
                    if av > local_amax:
                        local_amax = av
                    if av == F32(0.0):
                        zero_c += I32(1)
                    else:
                        if av < F32(sub_min):
                            sub_c += I32(1)
                        if av < F32(min_norm):
                            udf_c += I32(1)
                        if av >= F32(max_fin):
                            sat_c += I32(1)
                        hb = I32(0)
                        if av >= F32(2.0 ** -24):
                            hb += I32(1)
                        if av >= F32(2.0 ** -16):
                            hb += I32(1)
                        if av >= F32(2.0 ** -12):
                            hb += I32(1)
                        if av >= F32(2.0 ** -8):
                            hb += I32(1)
                        if av >= F32(2.0 ** -4):
                            hb += I32(1)
                        if av >= F32(2.0 ** -2):
                            hb += I32(1)
                        if av >= F32(1.0):
                            hb += I32(1)
                        if av >= F32(2.0):
                            hb += I32(1)
                        if av >= F32(4.0):
                            hb += I32(1)
                        if av >= F32(16.0):
                            hb += I32(1)
                        if av >= F32(64.0):
                            hb += I32(1)
                        if av >= F32(256.0):
                            hb += I32(1)
                        if av >= F32(448.0):
                            hb += I32(1)
                        if av >= F32(4096.0):
                            hb += I32(1)
                        if av >= F32(65536.0):
                            hb += I32(1)
                        sh_h[hb, tx] = sh_h[hb, tx] + I32(1)
            i += step64

        # Warp-reduce all 6 integer counts and warp butterfly-reduce FP32 amax across all 32 lanes.
        nan_c = cute.arch.warp_redux_sync(nan_c, kind="add")
        inf_c = cute.arch.warp_redux_sync(inf_c, kind="add")
        zero_c = cute.arch.warp_redux_sync(zero_c, kind="add")
        sub_c = cute.arch.warp_redux_sync(sub_c, kind="add")
        sat_c = cute.arch.warp_redux_sync(sat_c, kind="add")
        udf_c = cute.arch.warp_redux_sync(udf_c, kind="add")
        for sh_i in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_bfly(local_amax, I32(16 >> sh_i))
            if other > local_amax:
                local_amax = other

        if (tx & 31) == 0:
            wid = tx >> 5
            sh_c[wid, 0] = nan_c
            sh_c[wid, 1] = inf_c
            sh_c[wid, 2] = zero_c
            sh_c[wid, 3] = sub_c
            sh_c[wid, 4] = sat_c
            sh_c[wid, 5] = udf_c
            sh_a[wid] = local_amax
        cute.arch.sync_threads()

        cur = t_cursor[I64(0)]
        row = cur - (cur // cap64) * cap64
        if row < I64(0):
            row = row + cap64
        entry_idx = row * mt64 + sl64

        # First 16 threads deterministically sum the 16 histogram bins across all 256 threads.
        if tx < _EXP_BINS:
            hsum = I32(0)
            for t in range(_BLOCK):
                hsum += sh_h[tx, t]
            t_hist[entry_idx * I64(_EXP_BINS) + I64(tx)] = hsum

        if tx == 0:
            # Clear stale sibling slots whenever the ring row advances to a new step.
            if t_steps[row] != cur:
                row_base = row * mt64
                s = I64(0)
                while s < mt64:
                    if s != sl64:
                        t_numels[row_base + s] = I64(-1)
                    s += I64(1)
                t_steps[row] = cur

            c0 = I32(0)
            c1 = I32(0)
            c2 = I32(0)
            c3 = I32(0)
            c4 = I32(0)
            c5 = I32(0)
            mx = F32(0.0)
            for w in cutlass.range_constexpr(8):
                c0 += sh_c[w, 0]
                c1 += sh_c[w, 1]
                c2 += sh_c[w, 2]
                c3 += sh_c[w, 3]
                c4 += sh_c[w, 4]
                c5 += sh_c[w, 5]
                if sh_a[w] > mx:
                    mx = sh_a[w]
            cbase = entry_idx * I64(6)
            t_counts[cbase + I64(0)] = c0
            t_counts[cbase + I64(1)] = c1
            t_counts[cbase + I64(2)] = c2
            t_counts[cbase + I64(3)] = c3
            t_counts[cbase + I64(4)] = c4
            t_counts[cbase + I64(5)] = c5
            t_amax[entry_idx] = mx
            t_numels[entry_idx] = n_elem

        cute.arch.sync_threads()
        if tx == 0 and advance_cursor != I32(0):
            t_cursor[I64(0)] = cur + I64(1)

    @cute.jit
    def _launch(
        x_ptr: cutlass.Int64,
        counts_ptr: cutlass.Int64,
        amax_ptr: cutlass.Int64,
        hist_ptr: cutlass.Int64,
        steps_ptr: cutlass.Int64,
        numels_ptr: cutlass.Int64,
        cursor_ptr: cutlass.Int64,
        slot_id: cutlass.Int32,
        max_tensors: cutlass.Int32,
        capacity: cutlass.Int32,
        n_elem: cutlass.Int64,
        advance_cursor: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        _probe_reduce_kernel(
            x_ptr,
            counts_ptr,
            amax_ptr,
            hist_ptr,
            steps_ptr,
            numels_ptr,
            cursor_ptr,
            slot_id,
            max_tensors,
            capacity,
            n_elem,
            advance_cursor,
        ).launch(
            grid=(1, 1, 1),
            block=(_BLOCK, 1, 1),
            stream=stream,
        )

    fake_args = (
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cutlass.Int32(16),
        cutlass.Int32(64),
        cutlass.Int64(0),
        cutlass.Int32(0),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
    )
    return _launch, fake_args
