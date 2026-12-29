# SPDX-FileCopyrightText: Copyright (c) 2026 OLOGAN Inc. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""End-to-end CPU-only verification suite for Layer-2 Unified AOT (`sleek._aot`),
`compile.max_regs`, `expr_emit` fast-approx ops, Dual-Layer CuTe Intrinsics, and Vera Rubin `sm_107f`.

100% CPU-only (zero GPU execution) and `SLEEK_DSL_BLOCK=torch` clean.
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

ALL_FIVE_TARGETS = ("sm_120a", "sm_100a", "sm_100f", "sm_103f", "sm_107f")
_PTX_ENTRY_RE = re.compile(r"^\s*(?:\.visible\s+)?\.entry\s+([A-Za-z0-9_.$]+)", re.MULTILINE)


def _assert_zero_stack(art, label: str = "") -> None:
    sb = art.stack_bytes
    assert isinstance(sb, int) and not isinstance(sb, bool) and sb == 0, (
        f"{label}: unexpected stack spill {sb!r} B" if label else f"unexpected stack spill {sb!r} B"
    )


# ---------------------------------------------------------------------------
# Hand-Written @cute.jit Factories (imported lazily inside warm --worker)
# ---------------------------------------------------------------------------


def make_intrinsics_probe_kernel(scale: float = 1.0):
    """Tiny @cute.jit factory exercising new arch_ops intrinsics + PDL across all 5 targets."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    scale_f32 = float(scale)

    @cute.kernel
    def _probe_kernel(
        inp_u32: cute.Tensor,
        inp_f32: cute.Tensor,
        out_u32: cute.Tensor,
        out_f32: cute.Tensor,
        n_vec: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx

        ao.griddepcontrol_wait()
        if idx < n_vec:
            base = idx * cutlass.Int32(4)
            v0, v1, v2, v3 = ao.ld_global_nc_v4(inp_u32.iterator + base, cutlass.Uint32)
            p0 = ao.mul_bf16x2(v0, v1)
            p1 = ao.mul_bf16x2(v2, v3)
            out_u32[idx] = p0 ^ p1

            xf = inp_f32[idx]
            yf = ao.tanh_approx_f32(xf * cutlass.Float32(scale_f32))
            yf = ao.max_nan_f32(yf, ao.min_nan_f32(xf, cutlass.Float32(1.0)))
            out_f32[idx] = yf
        ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        inp_u32: cute.Tensor,
        inp_f32: cute.Tensor,
        out_u32: cute.Tensor,
        out_f32: cute.Tensor,
        n_vec: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        blocks = (n_vec + cutlass.Int32(127)) // cutlass.Int32(128)
        _probe_kernel(inp_u32, inp_f32, out_u32, out_f32, n_vec).launch(
            grid=(blocks, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    n_sym = cute.sym_int32(divisibility=4)
    n4_sym = cute.sym_int32(divisibility=16)
    fake_args = (
        make_fake_compact_tensor(cutlass.Uint32, (n4_sym,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (n_sym,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint32, (n_sym,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (n_sym,), stride_order=(0,), assumed_align=16),
        cutlass.Int32(128),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args, {"scale": scale_f32}


def make_sr_quant_warp_probe_kernel():
    """Exercise SR (hw on sm_100a, sw fallback on sm_120a/sm_100f/sm_103f/sm_107f), quant, PRNG & warp ops."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    @cute.kernel
    def _sr_kernel(
        x_f32: cute.Tensor,
        out_u32: cute.Tensor,
        n: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx
        ao.griddepcontrol_wait()
        if idx < n:
            x0 = x_f32[idx]
            x1 = ao.sqrt_rn_f32(ao.ex2_noftz_f32(x0))
            rng = ao.lowbias32(cutlass.Uint32(42), cutlass.Uint32(1), cutlass.Uint32(7), cutlass.Uint32(idx))
            bf_sr = ao.cvt_rs_bf16x2(x0, x1, rng)
            fp4_sr = ao.cvt_rs_e2m1x4(x0, x1, x0, x1, rng)
            fp4_rn = ao.cvt_rn_e2m1x2(x0, x1)
            fp8_u16 = ao.cvt_f32x2_e4m3x2_sat(x0, x1)
            f16_u32 = ao.cvt_e4m3x2_f16x2(fp8_u16)
            shf = ao.shfl_bfly_mask(bf_sr, cutlass.Int32(1))
            lm = ao.lanemask_lt()
            out_u32[idx] = shf ^ cutlass.Uint32(fp4_sr) ^ fp4_rn ^ f16_u32 ^ lm
        ao.bar_sync_id(cutlass.Int32(1), cutlass.Int32(128))
        ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(x_f32: cute.Tensor, out_u32: cute.Tensor, n: cutlass.Int32, stream: cuda_driver.CUstream):
        blocks = (n + cutlass.Int32(127)) // cutlass.Int32(128)
        _sr_kernel(x_f32, out_u32, n).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)

    n_sym = cute.sym_int32(divisibility=4)
    fake_args = (
        make_fake_compact_tensor(cutlass.Float32, (n_sym,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint32, (n_sym,), stride_order=(0,), assumed_align=16),
        cutlass.Int32(128),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_sm107_tmem_probe_kernel():
    """Minimal Vera Rubin `sm_107f` TmemAllocator probe kernel using `arch='sm_107'`."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    import cutlass.memory.tmem as cutlass_tmem
    import cutlass.pipeline as pipeline
    from cutlass.cute.runtime import make_fake_compact_tensor

    @cute.struct
    class _Shared:
        tmem_holding_buf: cutlass.Int32

    @cute.kernel
    def _tmem_probe(out: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        warp_id = cute.arch.warp_idx()
        warp_id = cute.arch.make_warp_uniform(warp_id)
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(_Shared)
        tmem_bar = pipeline.NamedBarrier(barrier_id=1, num_threads=128)
        tmem = cutlass_tmem.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=tmem_bar,
            allocator_warp_id=0,
            is_two_cta=False,
            arch="sm_107",
        )
        tmem.allocate(cutlass.Int32(512))
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(cutlass.Float32)
        tmem.relinquish_alloc_permit()
        if tidx == 0:
            out[0] = cutlass.Int32(1)
        tmem_bar.arrive_and_wait()
        tmem.free(tmem_ptr)

    @cute.jit
    def _launch(out: cute.Tensor, stream: cuda_driver.CUstream):
        _tmem_probe(out).launch(grid=(1, 1, 1), block=(128, 1, 1), stream=stream)

    fake_args = (
        make_fake_compact_tensor(cutlass.Int32, (1,), stride_order=(0,), assumed_align=4),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def make_full_mem_async_atomic_probe_kernel():
    """Exercise all remaining memory, async zfill, TMA reduce, warp, and atomic intrinsics."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    from sleek.dsl._device import arch_ops as ao

    @cute.struct
    class _Shared:
        buf: cute.struct.Align[cute.struct.MemRange[cutlass.Uint64, 32], 128]

    @cute.kernel
    def _full_probe(
        g_u32: cute.Tensor,
        g_f32: cute.Tensor,
        g_u16: cute.Tensor,
        g_u8: cute.Tensor,
        out_u32: cute.Tensor,
        out_f32: cute.Tensor,
        out_u16: cute.Tensor,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(_Shared)
        sptr = storage.buf.data_ptr()

        ao.griddepcontrol_wait()
        if tidx == 0:
            a0, a1 = ao.ld_global_nc_v2(g_u32.iterator)
            l0, l1, l2, l3 = ao.ld_global_nc_l1na_v4(g_u32.iterator)
            v0, v1, v2, v3, v4, v5, v6, v7 = ao.ld_global_nc_v8(g_u32.iterator)
            ao.st_global_v8_b32(out_u32.iterator, v0 ^ a0, v1 ^ a1, v2 ^ l0, v3 ^ l1, v4 ^ l2, v5 ^ l3, v6, v7)

            f0, f1, f2, f3, f4, f5, f6, f7 = ao.ld_global_v8_f32(g_f32.iterator)
            ao.st_global_v8_f32(out_f32.iterator, f0, f1, f2, f3, f4, f5, f6, f7)

            b8 = ao.ld_global_ca_u8(g_u8.iterator)
            b16 = ao.ld_global_ca_u16(g_u16.iterator)
            b32 = ao.ld_global_ca_u32(g_u32.iterator)
            acq = ao.ld_acquire_gpu_u32(g_u32.iterator)
            old_g = ao.atomic_add_acq_rel_gpu_u32(out_u32.iterator, b8 ^ cutlass.Uint32(b16) ^ b32 ^ acq)
            old_s = ao.atom_shared_add_u64(sptr, cutlass.Uint64(old_g))
            out_u32[0] = cutlass.Uint32(old_s)

            cgf = ao.ld_global_cg_f32(g_f32.iterator)
            ao.st_global_cg_f32(out_f32.iterator, cgf)
            cgu = ao.ld_global_cg_u16(g_u16.iterator)
            ao.st_global_cg_u16(out_u16.iterator, cgu)

            ao.cp_async_cg_zfill(sptr, g_u32.iterator, cutlass.Int32(16))
            ao.cp_async_ca_zfill(sptr, g_u32.iterator, cutlass.Int32(4), cp_size=4)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)

            cute.arch.fence_proxy("async.shared", space="cta")
            ao.tma_reduce_1d_f32(out_f32.iterator, sptr, cutlass.Int32(16))
            ao.tma_reduce_1d_bf16(out_u16.iterator, sptr, cutlass.Int32(16))
            cute.arch.cp_async_bulk_commit_group()
            cute.arch.cp_async_bulk_wait_group(0, read=True)

        m = ao.match_any_sync(cutlass.Uint32(0xFFFFFFFF), cutlass.Uint32(tidx))
        u = ao.shfl_up_mask(m, cutlass.Int32(1))
        if tidx == 1:
            out_u32[1] = u
        ao.griddepcontrol_launch_dependents()

    @cute.jit
    def _launch(
        g_u32: cute.Tensor,
        g_f32: cute.Tensor,
        g_u16: cute.Tensor,
        g_u8: cute.Tensor,
        out_u32: cute.Tensor,
        out_f32: cute.Tensor,
        out_u16: cute.Tensor,
        stream: cuda_driver.CUstream,
    ):
        _full_probe(g_u32, g_f32, g_u16, g_u8, out_u32, out_f32, out_u16).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream
        )

    fake_args = (
        make_fake_compact_tensor(cutlass.Uint32, (64,), stride_order=(0,), assumed_align=32),
        make_fake_compact_tensor(cutlass.Float32, (64,), stride_order=(0,), assumed_align=32),
        make_fake_compact_tensor(cutlass.Uint16, (64,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint8, (64,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Uint32, (64,), stride_order=(0,), assumed_align=32),
        make_fake_compact_tensor(cutlass.Float32, (64,), stride_order=(0,), assumed_align=32),
        make_fake_compact_tensor(cutlass.Uint16, (64,), stride_order=(0,), assumed_align=16),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


# ---------------------------------------------------------------------------
# 1. Multi-Target compile_cute_factory_aot Across All 5 Targets + max_regs=48
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("target", ALL_FIVE_TARGETS)
def test_cute_factory_aot_all_five_targets_and_max_regs(target, tmp_path):
    """Verify compile_cute_factory_aot across sm_120a, sm_100a, sm_100f, sm_103f, sm_107f."""
    from sleek._aot import compile_cute_factory_aot, dsl_ptx_for

    art = compile_cute_factory_aot(
        __name__,
        "make_intrinsics_probe_kernel",
        factory_kwargs={"scale": 0.5},
        target=target,
        max_regs=48,
        name="l2_intrinsics_probe",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    assert art.cached is False
    assert art.target == target
    assert art.so_path.is_file()
    assert art.header_path.is_file()
    assert art.manifest_path.is_file()
    assert art.ptx_path is not None and art.ptx_path.is_file()

    # 0 B stack spills & max_regs=48 honored in SASS
    _assert_zero_stack(art, target)
    assert art.regs is not None and art.regs <= 48, f"{target}: max_regs=48 not honored (got {art.regs})"

    # fence_lint + pdl_lint PASS
    assert art.lint is not None
    assert art.lint["lint"] in ("pass", "vacuous"), art.lint
    assert art.lint["pdl_lint"] == "pass", art.lint
    assert art.lint["pdl_wait_count"] >= 1 and art.lint["pdl_launch_count"] >= 1, art.lint

    # #3389 clean entry names + expected .target + intrinsics present in cached PTX
    t0 = time.perf_counter()
    ptx_text = dsl_ptx_for(art)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_ms < 50.0, f"dsl_ptx_for took {dt_ms:.2f} ms"
    assert f".target {target}" in ptx_text
    entries = _PTX_ENTRY_RE.findall(ptx_text)
    assert entries, "expected at least one .entry in PTX"
    assert all("cutlass" not in e.lower() for e in entries), f"#3389 violation: {entries}"
    assert "mul.rn.bf16x2" in ptx_text
    assert "tanh.approx.f32" in ptx_text
    assert "ld.global.nc.v4.b32" in ptx_text


@pytest.mark.compile
@pytest.mark.parametrize("target", ("sm_120a", "sm_100a", "sm_100f"))
def test_sr_quant_warp_intrinsics_hw_and_sw_fallback(target, tmp_path):
    """Verify cvt.rs HW path on sm_100a and exact SW fallback on sm_120a/sm_100f with 0 B spills."""
    from sleek._aot import compile_cute_factory_aot, dsl_ptx_for

    art = compile_cute_factory_aot(
        __name__,
        "make_sr_quant_warp_probe_kernel",
        target=target,
        name="l2_sr_quant_probe",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    _assert_zero_stack(art, target)
    assert art.lint is not None and art.lint["pdl_lint"] == "pass"
    ptx_text = dsl_ptx_for(art)
    if target == "sm_100a":
        assert "cvt.rs.bf16x2.f32" in ptx_text
        assert "cvt.rs.satfinite.e2m1x4.f32" in ptx_text
    else:
        assert "cvt.rs.bf16x2.f32" not in ptx_text
        assert "cvt.rs.satfinite.e2m1x4.f32" not in ptx_text
    assert "cvt.rn.satfinite.e2m1x2.f32" in ptx_text
    assert "cvt.rn.satfinite.e4m3x2.f32" in ptx_text
    assert "cvt.rn.f16x2.e4m3x2" in ptx_text
    assert "sqrt.rn.f32" in ptx_text
    assert "bar.sync" in ptx_text


# ---------------------------------------------------------------------------
# 2. Cache Hit Stability & Immunity to Unrelated source_hash() Changes
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_aot_cache_hit_fast_and_immune_to_source_hash_changes(tmp_path, monkeypatch):
    """Repeat calls hit cache in <50 ms and survive unrelated source_hash() mutations."""
    from sleek._aot import compile_cute_factory_aot, compile_program_aot
    from sleek.dsl import F32, dims, f32, kernel
    from sleek.dsl._core import paths as dsl_paths

    # Factory cache stability
    art1 = compile_cute_factory_aot(
        __name__,
        "make_intrinsics_probe_kernel",
        factory_kwargs={"scale": 0.25},
        target="sm_120a",
        max_regs=48,
        name="l2_cache_stab",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    assert art1.cached is False

    # Mutate repo-wide source_hash() and verify exact cache hit <50 ms
    monkeypatch.setattr(dsl_paths, "source_hash", lambda: "unrelated_edit_hash_9999")
    t0 = time.perf_counter()
    art2 = compile_cute_factory_aot(
        __name__,
        "make_intrinsics_probe_kernel",
        factory_kwargs={"scale": 0.25},
        target="sm_120a",
        max_regs=48,
        name="l2_cache_stab",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert art2.cached is True
    assert art2.cache_key == art1.cache_key
    assert art2.so_path == art1.so_path
    assert dt_ms < 50.0, f"factory cache hit took {dt_ms:.2f} ms (limit 50 ms)"

    # Program cache stability (also immune to source_hash())
    M, N = dims(M=16, N=16)

    @kernel(name="l2_prog_stab")
    def prog(x: F32[M, N]):
        return {"y": F32(f32(x) + 3.0)}

    p1 = compile_program_aot(prog, target="sm_120a", cache_dir=tmp_path)
    assert p1.cached is False
    assert p1.ptx_path is not None and p1.ptx_path.is_file()

    monkeypatch.setattr(dsl_paths, "source_hash", lambda: "another_unrelated_edit_8888")
    t1 = time.perf_counter()
    p2 = compile_program_aot(prog, target="sm_120a", cache_dir=tmp_path)
    dt_prog_ms = (time.perf_counter() - t1) * 1000.0
    assert p2.cached is True
    assert p2.cache_key == p1.cache_key
    assert p2.so_path == p1.so_path
    assert dt_prog_ms < 50.0, f"program cache hit took {dt_prog_ms:.2f} ms (limit 50 ms)"


# ---------------------------------------------------------------------------
# 3. Air-Gapped / Offline UX (Zero cutlass Import + Actionable Miss Error)
# ---------------------------------------------------------------------------


@pytest.mark.compile
@pytest.mark.parametrize("offline_env", ("SLEEK_AOT_OFFLINE", "SLEEK_PRECOMPILED_ONLY"))
def test_aot_offline_hit_zero_cutlass_import_and_miss_error(tmp_path, offline_env):
    """Offline cache hit succeeds with zero `cutlass` import in subprocess; miss names (name, target, cache_dir)."""
    from sleek._aot import compile_cute_factory_aot

    art = compile_cute_factory_aot(
        __name__,
        "make_intrinsics_probe_kernel",
        factory_kwargs={"scale": 1.5},
        target="sm_120a",
        max_regs=48,
        name="l2_offline_probe",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    assert art.so_path.is_file()

    # Subprocess check: hit succeeds with ZERO cutlass import AND miss raises actionable error
    code = f"""
import sys
from sleek._aot import compile_cute_factory_aot, dsl_ptx_for

art = compile_cute_factory_aot(
    {__name__!r},
    "make_intrinsics_probe_kernel",
    factory_kwargs={{"scale": 1.5}},
    target="sm_120a",
    max_regs=48,
    name="l2_offline_probe",
    cache_dir={str(tmp_path)!r},
    mod_file={str(Path(__file__).resolve())!r},
)
assert art.cached is True
assert "cutlass" not in sys.modules, f"cutlass was imported on offline cache hit!"
ptx = dsl_ptx_for(art)
assert ".visible .entry" in ptx
assert "cutlass" not in sys.modules, f"cutlass was imported by dsl_ptx_for!"

try:
    compile_cute_factory_aot(
        {__name__!r},
        "make_intrinsics_probe_kernel",
        factory_kwargs={{"scale": 99.0}},
        target="sm_100f",
        name="l2_missing_kernel",
        cache_dir={str(tmp_path)!r},
        mod_file={str(Path(__file__).resolve())!r},
    )
    raise AssertionError("expected offline miss error")
except RuntimeError as exc:
    msg = str(exc)
    assert "l2_missing_kernel" in msg, msg
    assert "sm_100f" in msg, msg
    assert {str(tmp_path)!r} in msg, msg
    assert {offline_env + "=1"!r} in msg, msg
assert "cutlass" not in sys.modules
print("OFFLINE_OK")
"""
    env = dict(os.environ)
    env[offline_env] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["SLEEK_DSL_BLOCK"] = "torch"
    tests_dir = str(Path(__file__).resolve().parent)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join([p for p in (existing_pp, tests_dir) if p])
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"subprocess failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "OFFLINE_OK" in proc.stdout


# ---------------------------------------------------------------------------
# 4. Parallel Precompile, compile.max_regs Plan Field, expr_emit & Printers
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_precompile_cute_factories_and_program_max_regs(tmp_path):
    """Verify precompile_cute_factories parallel warmup and declarative compile.max_regs plan field."""
    from sleek._aot import compile_program_aot, precompile_cute_factories
    from sleek.dsl import F32, dims, ex, kernel
    from sleek.dsl._core.artefacts import artefacts
    from sleek.dsl._core.plan.core import make_plan

    specs = [
        {
            "mod_name": __name__,
            "qualname": "make_intrinsics_probe_kernel",
            "factory_kwargs": {"scale": s},
            "target": "sm_120a",
            "max_regs": 48,
            "name": f"l2_par_{i}",
            "cache_dir": tmp_path,
            "mod_file": __file__,
        }
        for i, s in enumerate((0.1, 0.2))
    ]
    arts = precompile_cute_factories(specs, max_workers=2)
    assert len(arts) == 2
    for a in arts:
        assert a.so_path.is_file() and (a.regs or 0) <= 48
        _assert_zero_stack(a)

    # Declarative Program with compile.max_regs + new expr_emit fast-approx unary ops
    M, N = dims(M=16, N=16)

    @kernel(name="l2_expr_approx_unpinned")
    def p_unpinned(x: F32[M, N]):
        return {"y": F32(ex.tanh_approx(x) + ex.ex2_approx_ftz(x) + ex.lg2_approx(abs(x) + 1.0))}

    plan_unpinned = make_plan(p_unpinned)
    assert "compile.max_regs" not in plan_unpinned.fields

    art_src = artefacts(p_unpinned, check_lock=False).module
    assert "tanh.approx.f32" in art_src
    assert "ex2.approx.ftz.f32" in art_src
    assert "lg2.approx.f32" in art_src
    assert "has_side_effects=False" in art_src

    aot_maxreg = compile_program_aot(
        p_unpinned,
        target="sm_120a",
        pins={"compile.max_regs": 48},
        cache_dir=tmp_path,
    )
    assert aot_maxreg.so_path.is_file()
    _assert_zero_stack(aot_maxreg)
    assert aot_maxreg.regs is not None and aot_maxreg.regs <= 48


def test_ptx_intrinsics_pure_python_printers_emit_valid_syntax():
    """Verify _ptx_intrinsics.py emits parseable Python with has_side_effects=False on pure ops."""
    import ast

    from sleek.dsl._core.emit._ptx_intrinsics import emit_all_ptx_intrinsics

    class _Writer:
        def __init__(self):
            self.lines = []
            self.depth = 0

        def __call__(self, line: str) -> None:
            self.lines.append(("    " * self.depth) + line if line else "")

        def block(self):
            w = self

            class _Ctx:
                def __enter__(self):
                    w.depth += 1

                def __exit__(self, *a):
                    w.depth -= 1

            return _Ctx()

    for tgt, expect_hw in (("sm_100a", True), ("sm_120a", False)):
        w = _Writer()
        emit_all_ptx_intrinsics(w, target=tgt)
        src = "\n".join(w.lines)
        ast.parse(src)
        assert ("cvt.rs.bf16x2.f32" in src) == expect_hw
        assert ("cvt.rs.satfinite.e2m1x4.f32" in src) == expect_hw
        assert "has_side_effects=False" in src
        assert "def _lowbias32(" in src


# ---------------------------------------------------------------------------
# 5. sm_107f Vera Rubin TmemAllocator / is_tmem_allocation_exclusive Probe
# ---------------------------------------------------------------------------


@pytest.mark.compile
def test_sm107f_vera_rubin_tmem_allocator_probe(tmp_path):
    """Probe CuTe 4.9.0 sm_107f Vera Rubin TmemAllocator & is_tmem_allocation_exclusive behavior."""
    import cutlass.cute.arch as cute_arch

    from sleek._aot import compile_cute_factory_aot, dsl_ptx_for

    # 1. API-level probe: CuTe 4.9.0 keys TMEM maps on base arch "sm_107" (NOT "sm_107f")
    assert cute_arch.TMEM_MAX_ALLOC_COLUMNS_MAP.get("sm_107") == 576
    assert "sm_107f" not in cute_arch.TMEM_MAX_ALLOC_COLUMNS_MAP
    assert cute_arch.get_tmem_allocation_exclusive_threshold("sm_107") == 512
    assert cute_arch.is_tmem_allocation_exclusive(576, "sm_107") is True
    assert cute_arch.is_tmem_allocation_exclusive(512, "sm_107") is False
    # Documented CuTe 4.9.0 quirk: passing "sm_107f" returns None/False instead of 512/True
    assert cute_arch.get_tmem_allocation_exclusive_threshold("sm_107f") is None
    assert cute_arch.is_tmem_allocation_exclusive(576, "sm_107f") is False

    # 2. End-to-end compile probe: TmemAllocator(..., arch="sm_107") compiles cleanly for target="sm_107f"
    art = compile_cute_factory_aot(
        __name__,
        "make_sm107_tmem_probe_kernel",
        target="sm_107f",
        name="l2_sm107f_tmem_probe",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    assert art.so_path.is_file()
    assert art.target == "sm_107f"
    _assert_zero_stack(art, "sm_107f")
    ptx = dsl_ptx_for(art)
    assert ".target sm_107f" in ptx
    assert "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32" in ptx
    assert "tcgen05.dealloc.cta_group::1.sync.aligned.b32" in ptx


@pytest.mark.compile
@pytest.mark.parametrize("target", ("sm_120a", "sm_100f"))
def test_full_mem_async_atomic_intrinsics_compile_cleanly(target, tmp_path):
    """Compile all remaining memory, async zfill, TMA reduce, warp, and atomic intrinsics cleanly."""
    from sleek._aot import compile_cute_factory_aot, dsl_ptx_for

    art = compile_cute_factory_aot(
        __name__,
        "make_full_mem_async_atomic_probe_kernel",
        target=target,
        name="l2_full_intrinsics_probe",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    _assert_zero_stack(art, target)
    assert art.lint is not None
    assert art.lint["lint"] in ("pass", "vacuous"), art.lint
    assert art.lint["pdl_lint"] == "pass", art.lint
    ptx = dsl_ptx_for(art)
    for token in (
        "ld.global.nc.v2.b32",
        "ld.global.nc.L1::no_allocate.v4.b32",
        "ld.global.nc.L2::256B.v8.b32",
        "st.global.v8.b32",
        "ld.global.v8.f32",
        "st.global.v8.f32",
        "ld.global.ca.u8",
        "ld.global.ca.u16",
        "ld.global.ca.u32",
        "ld.acquire.gpu.global.u32",
        "atom.acq_rel.gpu.global.add.u32",
        "atom.shared.add.u64",
        "ld.global.cg.f32",
        "st.global.cg.f32",
        "ld.global.cg.u16",
        "st.global.cg.u16",
        "cp.async.cg.shared.global",
        "cp.async.ca.shared.global",
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32",
        "cp.reduce.async.bulk.global.shared::cta.bulk_group.add.noftz.bf16",
    ):
        assert token in ptx, f"{target}: missing expected PTX instruction {token!r}"


def test_hosted_content_key_avoids_objects_duplication_on_source_hash_edit(tmp_path):
    """hosted._content_ident_json + _try_module_cache hardlinks avoid duplicating objects/ across source_hash edits."""
    from sleek import hosted
    from sleek._kernel_store import Store

    id_a = {"program": "rms_norm", "plan_hash": "abcd", "target": "sm_120a", "source_hash": "src_v1"}
    id_b = {"program": "rms_norm", "plan_hash": "abcd", "target": "sm_120a", "source_hash": "src_v2"}
    assert hosted._content_ident_json(id_a) == hosted._content_ident_json(id_b)

    st = Store(tmp_path / "dsl")
    mod_key = "11223344556677889900aabbccddeeff"
    mdir = hosted._module_cache_dir(st) / mod_key
    mdir.mkdir(parents=True)
    for fn, payload in (("k.o", b"OBJ"), ("k.h", b"HDR"), ("k.so", b"SO"), ("k.ptx", b".version 8.8\n")):
        (mdir / fn).write_bytes(payload)
    (mdir / "manifest.json").write_text('{"program": "rms_norm", "plan_hash": "abcd", "source_hash": "src_v1"}')
    ent = hosted._try_module_cache(st, "rms_norm", "key_v2", {"name": "rms_norm"}, id_b, mod_key)
    assert ent is not None
    # Hardlinked inode shares disk blocks with by_module/ (zero duplication)
    assert st.object("key_v2").stat().st_ino == (mdir / "k.o").stat().st_ino
    assert st.shared("key_v2").stat().st_ino == (mdir / "k.so").stat().st_ino


# ---------------------------------------------------------------------------
# 6. Wave 5B Bridge-B: Pruned AST-Transitive Dep Hashing & CuteAotLauncher
# ---------------------------------------------------------------------------


def test_ast_transitive_deps_all_cute_files_bounded_and_fast():
    """All *cute*.py files under python/sleek/ resolve <= 10 pruned deps, skip __init__.py, and hit warm < 50 ms."""
    from sleek import _aot

    pkg_root = Path(_aot.__file__).resolve().parent
    cute_files = [
        cf
        for cf in sorted(pkg_root.rglob("*cute*.py"))
        # Pure 3-backend dispatcher facade (renamed from fp8_ptx.py); never passed as mod_file.
        # Its 3 real CuTe factories (_blockwise_fp8_sm10x_cute, _fp8_attn_sm10x_cute,
        # _fp8_attn_sm12x_cute) are all still checked directly below.
        if cf.relative_to(pkg_root).as_posix() != "dsl/_device/fp8_cute.py"
    ]
    assert len(cute_files) >= 34, f"expected >= 34 *cute*.py files, found {len(cute_files)}"

    # Cold pass: verify dep count cap, no __init__.py, no pruned host/compiler modules
    dep_counts: dict[str, int] = {}
    for cf in cute_files:
        deps, dsha = _aot._resolve_ast_deps(cf)
        rel = cf.relative_to(pkg_root).as_posix()
        dep_counts[rel] = len(deps)
        assert len(deps) <= 10, f"{rel}: resolved {len(deps)} > 10 deps: {[d.relative_to(pkg_root).as_posix() for d in deps]}"
        assert all(d.name != "__init__.py" for d in deps), f"{rel}: __init__.py leaked into deps: {deps}"
        if deps:
            assert len(dsha) == 64
        else:
            assert dsha == ""
        for d in deps:
            mod_rel = d.relative_to(pkg_root).with_suffix("").as_posix().replace("/", ".")
            assert not _aot._is_pruned_sleek_mod(f"sleek.{mod_rel}"), f"{rel}: pruned module {mod_rel} in deps"

    # Function-local lazy `from sleek.dsl._device import arch_ops` must pull _ptx_intrinsics.py transitively
    splitk_deps, _ = _aot._resolve_ast_deps(pkg_root / "splitk" / "_cute.py")
    splitk_rels = {d.relative_to(pkg_root).as_posix() for d in splitk_deps}
    assert "dsl/_device/arch_ops.py" in splitk_rels
    assert "dsl/_core/emit/_ptx_intrinsics.py" in splitk_rels

    # Warm stat-memoized repeat across ALL *cute*.py files must stay well below 50 ms on native CPU
    # (allow a wider wall-clock budget only under QEMU user-mode emulation, e.g. emulated aarch64 wheel tests).
    under_qemu = os.environ.get("OPENBLAS_CORETYPE") == "ARMV8" or (
        Path("/proc/1/cmdline").is_file()
        and "qemu" in Path("/proc/1/cmdline").read_bytes().decode("utf-8", errors="ignore").lower()
    )
    under_ci = bool(os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"))
    warm_all_limit_ms = 1500.0 if under_qemu else (250.0 if under_ci else 50.0)
    warm_one_limit_ms = 100.0 if under_qemu else (25.0 if under_ci else 5.0)

    t0 = time.perf_counter()
    for cf in cute_files:
        deps2, dsha2 = _aot._resolve_ast_deps(cf)
        assert len(deps2) == dep_counts[cf.relative_to(pkg_root).as_posix()]
        if deps2:
            assert len(dsha2) == 64
    warm_all_ms = (time.perf_counter() - t0) * 1000.0
    assert warm_all_ms < warm_all_limit_ms, (
        f"warm AST dep hashing across all {len(cute_files)} files took {warm_all_ms:.2f} ms (limit {warm_all_limit_ms} ms)"
    )

    # Single-file repeat hit must be sub-5ms on native CPU (typically < 0.5 ms)
    t1 = time.perf_counter()
    _aot._resolve_ast_deps(pkg_root / "quant" / "_cute_gemv.py")
    warm_one_ms = (time.perf_counter() - t1) * 1000.0
    assert warm_one_ms < warm_one_limit_ms, (
        f"single-file warm AST dep hit took {warm_one_ms:.2f} ms (limit {warm_one_limit_ms} ms)"
    )


def test_ast_deps_external_file_cycles_and_zero_dep_cache_key_compat(tmp_path: Path):
    """External files skip relative imports cleanly, cycles terminate, missing dep_files fail loud, and 0-dep keys use v2 normalized AST without deps_sha256."""
    import hashlib

    from sleek import _aot

    # 1. Zero-dep standalone factory uses aot-factory-v2 normalized AST key (no deps_sha256 key in payload)
    standalone = tmp_path / "standalone_fac.py"
    standalone.write_text("def make_k():\n    return None\n", encoding="utf-8")
    deps0, sha0 = _aot._resolve_ast_deps(standalone)
    assert deps0 == () and sha0 == ""

    raw = standalone.read_bytes()
    expected_payload = {
        "schema": "aot-factory-v2",
        "mod_sha256": _aot._normalized_source_sha256(raw, filename="make_k.py"),
        "qualname": "make_k",
        "factory_kwargs_json": "{}",
        "arg_specs_json": "null",
        "target": "sm_120a",
        "max_regs": None,
        "nofma": False,
        "frontend_next": True,
        "cutlass_ver": "4.9.0",
        "ptxas_ver": "13.5",
    }
    want_v2 = hashlib.sha256(_aot._canonical_json(expected_payload).encode("utf-8")).hexdigest()[:24]
    got_v2 = _aot._cute_factory_aot_cache_key(
        mod_source_bytes=raw,
        qualname="make_k",
        factory_kwargs_json="{}",
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        nofma=False,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
        frontend_next=True,
    )
    assert got_v2 == want_v2
    # Comment/docstring-only edits MUST preserve the exact v2 cache key.
    raw_doc = b'"""Docstring edit."""\ndef make_k():\n    # comment\n    return None\n'
    got_v2_doc = _aot._cute_factory_aot_cache_key(
        mod_source_bytes=raw_doc,
        qualname="make_k",
        factory_kwargs_json="{}",
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        nofma=False,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
        frontend_next=True,
    )
    assert got_v2_doc == want_v2
    got_with_deps = _aot._cute_factory_aot_cache_key(
        mod_source_bytes=raw,
        qualname="make_k",
        factory_kwargs_json="{}",
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        nofma=False,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
        frontend_next=True,
        deps_sha256="ab" * 32,
    )
    assert got_with_deps != want_v2

    # 2. External file outside python/sleek/ skips relative imports while resolving absolute sleek.* imports
    ext_file = tmp_path / "external_fac.py"
    ext_file.write_text(
        "from . import non_sleek_sibling\n"
        "from ..parent_pkg import stuff\n"
        "def make_ext():\n"
        "    from sleek.dsl._device import arch_ops as ao\n"
        "    return ao\n",
        encoding="utf-8",
    )
    ext_deps, ext_sha = _aot._resolve_ast_deps(ext_file)
    ext_names = {p.name for p in ext_deps}
    assert "arch_ops.py" in ext_names
    assert "_ptx_intrinsics.py" in ext_names
    assert ext_sha != ""

    # 3. Synthetic sleek tree: transitive relative/absolute resolution, cycles, __init__.py skip, and invalidation
    fake_pkg = tmp_path / "fake_sleek"
    (fake_pkg / "sub").mkdir(parents=True)
    (fake_pkg / "__init__.py").write_text("BARREL = 1\n", encoding="utf-8")
    (fake_pkg / "sub" / "__init__.py").write_text("SUB_BARREL = 1\n", encoding="utf-8")
    (fake_pkg / "sub" / "leaf.py").write_text("from .mid import X\nVAL = 1\n", encoding="utf-8")
    (fake_pkg / "sub" / "mid.py").write_text("from . import leaf\nX = 2\n", encoding="utf-8")
    (fake_pkg / "sub" / "root.py").write_text(
        "from sleek import __init__\n"
        "from sleek.quant import something\n"
        "from . import mid\n",
        encoding="utf-8",
    )
    d1, h1 = _aot._resolve_ast_deps(fake_pkg / "sub" / "root.py", pkg_root=fake_pkg)
    assert [p.name for p in d1] == ["leaf.py", "mid.py"]
    assert len(h1) == 64

    # Mutate transitive leaf.py -> hash changes immediately
    leaf = fake_pkg / "sub" / "leaf.py"
    leaf.write_text("from .mid import X\nVAL = 99999\n", encoding="utf-8")
    d2, h2 = _aot._resolve_ast_deps(fake_pkg / "sub" / "root.py", pkg_root=fake_pkg)
    assert [p.name for p in d2] == ["leaf.py", "mid.py"]
    assert h2 != h1

    # 4. Missing dep_files fails loud with FileNotFoundError; non-sequence str/Path raises TypeError
    with pytest.raises(FileNotFoundError, match="dep_file not found"):
        _aot._resolve_ast_deps(standalone, dep_files=[tmp_path / "does_not_exist.py"])
    with pytest.raises(TypeError, match="sequence of file paths"):
        _aot._resolve_ast_deps(standalone, dep_files=standalone)  # type: ignore[arg-type]


@pytest.mark.compile
def test_compile_cute_factory_aot_dep_invalidation_and_recompile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Mutating a transitive helper on disk + shutdown_aot_worker_pool() changes cache key and recompiles updated PTX."""
    from sleek._aot import compile_cute_factory_aot, dsl_ptx_for, shutdown_aot_worker_pool

    helper_mod = "_r122_tmp_dep_helper_v5b"
    factory_mod = "_r122_tmp_dep_factory_v5b"
    helper_file = tmp_path / f"{helper_mod}.py"
    factory_file = tmp_path / f"{factory_mod}.py"
    cache_dir = tmp_path / "aot_cache"

    helper_file.write_text("MAGIC_IMM = 111111\n", encoding="utf-8")
    factory_file.write_text(
        f"import {helper_mod} as _h\n"
        "def make_dep_probe_kernel():\n"
        "    import cuda.bindings.driver as cuda_driver\n"
        "    import cutlass\n"
        "    import cutlass.cute as cute\n"
        "    from cutlass.cute.runtime import make_fake_compact_tensor\n"
        "    imm = int(_h.MAGIC_IMM)\n"
        "    @cute.kernel\n"
        "    def _k(out: cute.Tensor):\n"
        "        tidx, _, _ = cute.arch.thread_idx()\n"
        "        if tidx == 0:\n"
        "            out[0] = cutlass.Int32(imm)\n"
        "    @cute.jit\n"
        "    def _launch(out: cute.Tensor, stream: cuda_driver.CUstream):\n"
        "        _k(out).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)\n"
        "    fake_args = (make_fake_compact_tensor(cutlass.Int32, (1,), stride_order=(0,), assumed_align=4), cuda_driver.CUstream(0))\n"
        "    return _launch, fake_args\n",
        encoding="utf-8",
    )

    monkeypatch.syspath_prepend(str(tmp_path))
    shutdown_aot_worker_pool()
    try:
        art1 = compile_cute_factory_aot(
            factory_mod,
            "make_dep_probe_kernel",
            target="sm_120a",
            name="l2_dep_inval_probe",
            cache_dir=cache_dir,
            mod_file=factory_file,
            dep_files=[helper_file],
        )
        assert art1.cached is False
        _assert_zero_stack(art1, "dep_inval_v1")
        ptx1 = dsl_ptx_for(art1)
        assert "111111" in ptx1

        # Unchanged helper -> fast cache hit with identical cache_key
        art2 = compile_cute_factory_aot(
            factory_mod,
            "make_dep_probe_kernel",
            target="sm_120a",
            name="l2_dep_inval_probe",
            cache_dir=cache_dir,
            mod_file=factory_file,
            dep_files=[helper_file],
        )
        assert art2.cached is True
        assert art2.cache_key == art1.cache_key

        # Mutate helper file on disk + shutdown worker pool -> cache key changes & recompiles with new constant
        helper_file.write_text("MAGIC_IMM = 2222222\n", encoding="utf-8")
        shutdown_aot_worker_pool()
        art3 = compile_cute_factory_aot(
            factory_mod,
            "make_dep_probe_kernel",
            target="sm_120a",
            name="l2_dep_inval_probe",
            cache_dir=cache_dir,
            mod_file=factory_file,
            dep_files=[helper_file],
        )
        assert art3.cached is False
        assert art3.cache_key != art1.cache_key
        _assert_zero_stack(art3, "dep_inval_v2")
        ptx3 = dsl_ptx_for(art3)
        assert "2222222" in ptx3
        assert "111111" not in ptx3

        # Missing dep_files entry fails loud before touching cache/workers
        with pytest.raises(FileNotFoundError, match="dep_file not found"):
            compile_cute_factory_aot(
                factory_mod,
                "make_dep_probe_kernel",
                target="sm_120a",
                name="l2_dep_inval_probe",
                cache_dir=cache_dir,
                mod_file=factory_file,
                dep_files=[tmp_path / "missing_helper.py"],
            )
    finally:
        shutdown_aot_worker_pool()


def test_cute_aot_launcher_arbitrary_rank_scalars_tuples_and_validation():
    """Verify CuteAotLauncher across (2,1), (1,0), (0,0), N-D structs, splitk tuples, void *ptr folding, and fake cobjs."""
    import ctypes
    import threading
    import types

    from sleek._aot import CuteAotLauncher
    from sleek._hosted_launch import _struct_type

    class _FakeTensor:
        def __init__(self, ptr: int, shape: tuple[int, ...], stride: tuple[int, ...], *, contig: bool | None = None):
            self._ptr = ptr
            self.shape = shape
            self._stride = stride
            self._contig = contig

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self) -> tuple[int, ...]:
            return self._stride

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

        def is_contiguous(self) -> bool:
            if self._contig is not None:
                return self._contig
            exp = 1
            for d, s in zip(reversed(self.shape), reversed(self._stride), strict=True):
                if d > 1 and s != exp:
                    return False
                exp *= d
            return True

    # 1. Mixed struct + scalar + void *ptr + all C scalar types
    s_2_1 = [("void *", "data", 0), ("int32_t", "dynamic_shapes", 2), ("int64_t", "dynamic_strides", 1)]
    s_1_0 = [("void *", "data", 0), ("int32_t", "dynamic_shapes", 1)]
    s_0_0 = [("void *", "data", 0)]
    s_3_2 = [("void *", "data", 0), ("int32_t", "dynamic_shapes", 3), ("int64_t", "dynamic_strides", 2)]
    s_2_2 = [("void *", "data", 0), ("int32_t", "dynamic_shapes", 2), ("int64_t", "dynamic_strides", 2)]
    s_2_0 = [("void *", "data", 0), ("int32_t", "dynamic_shapes", 2)]

    captured: list[dict[str, object]] = []
    rc_box = [0]

    class _RichCobj:
        structs = {
            "k_Tensor_x_t": s_2_1,
            "k_Tensor_sf_t": s_1_0,
            "k_Tensor_ds_t": s_0_0,
            "k_Tensor_t3_t": s_3_2,
            "k_Tensor_dyn_t": s_2_2,
            "k_Tensor_cmp_t": s_2_0,
        }
        params = [
            "k_Tensor_x_t *x",
            "k_Tensor_sf_t *sf",
            "k_Tensor_ds_t *ds",
            "k_Tensor_t3_t *t3",
            "k_Tensor_dyn_t *dyn",
            "k_Tensor_cmp_t *cmp",
            "bool b_flag",
            "int8_t i8",
            "uint8_t u8",
            "int16_t i16",
            "uint16_t u16",
            "int32_t i32",
            "uint32_t u32",
            "int64_t i64",
            "uint64_t u64",
            "float f32",
            "double f64",
            "void *ptr",
            "cudaStream_t stream",
        ]

        def entry(self, addr: int, n_total: int) -> None:
            assert n_total == len(self.params) + 1
            ptrs = (ctypes.c_void_p * n_total).from_address(addr)
            c21 = _struct_type(s_2_1).from_address(ptrs[0])
            c10 = _struct_type(s_1_0).from_address(ptrs[1])
            c00 = _struct_type(s_0_0).from_address(ptrs[2])
            c32 = _struct_type(s_3_2).from_address(ptrs[3])
            c22 = _struct_type(s_2_2).from_address(ptrs[4])
            c20 = _struct_type(s_2_0).from_address(ptrs[5])
            captured.append(
                {
                    "x": (c21.data, list(c21.dynamic_shapes), list(c21.dynamic_strides)),
                    "sf": (c10.data, list(c10.dynamic_shapes)),
                    "ds": c00.data,
                    "t3": (c32.data, list(c32.dynamic_shapes), list(c32.dynamic_strides)),
                    "dyn": (c22.data, list(c22.dynamic_shapes), list(c22.dynamic_strides)),
                    "cmp": (c20.data, list(c20.dynamic_shapes)),
                    "b": ctypes.c_bool.from_address(ptrs[6]).value,
                    "i8": ctypes.c_int8.from_address(ptrs[7]).value,
                    "u8": ctypes.c_uint8.from_address(ptrs[8]).value,
                    "i16": ctypes.c_int16.from_address(ptrs[9]).value,
                    "u16": ctypes.c_uint16.from_address(ptrs[10]).value,
                    "i32": ctypes.c_int32.from_address(ptrs[11]).value,
                    "u32": ctypes.c_uint32.from_address(ptrs[12]).value,
                    "i64": ctypes.c_int64.from_address(ptrs[13]).value,
                    "u64": ctypes.c_uint64.from_address(ptrs[14]).value,
                    "f32": ctypes.c_float.from_address(ptrs[15]).value,
                    "f64": ctypes.c_double.from_address(ptrs[16]).value,
                    "ptr": ctypes.c_void_p.from_address(ptrs[17]).value,
                    "stream": ctypes.c_void_p.from_address(ptrs[18]).value,
                }
            )
            ctypes.c_int32.from_address(ptrs[19]).value = rc_box[0]

    art = types.SimpleNamespace(name="rich_k", target="sm_120a")
    runner = CuteAotLauncher(art, _RichCobj(), pdl=True)
    assert runner.artifact is art
    assert runner.name == "rich_k"
    assert runner.target == "sm_120a"
    assert runner.pdl is True

    # Launch with 2-D padded row-major (2,1), 2-D MXFP8_FLAT contiguous (1,0) -> numel(), (0,0) dscalar,
    # 3-D row-major (3,2), transposed 2-D (2,2), compact 2-D (2,0), all scalars, and void *ptr
    t_x = _FakeTensor(0x1000, (8, 32), (64, 1))
    t_sf_2d = _FakeTensor(0x2000, (8, 4), (4, 1))
    t_ds = _FakeTensor(0x3000, (1,), (1,))
    t_3d = _FakeTensor(0x4000, (2, 4, 8), (40, 8, 1))
    t_dyn_T = _FakeTensor(0x5000, (4, 8), (1, 4))
    t_cmp = _FakeTensor(0x6000, (4, 8), (8, 1))
    t_u64 = _FakeTensor(0x7000, (4,), (1,))

    runner.launch(
        0xCAFE,
        t_x,
        t_sf_2d,
        t_ds,
        t_3d,
        t_dyn_T,
        t_cmp,
        True,
        -7,
        250,
        -1024,
        60000,
        -99999,
        0xDEADBEEF,
        -(1 << 40),
        t_u64,
        1.25,
        3.5,
        0x8000,
    )
    assert len(captured) == 1
    c = captured[-1]
    assert c["x"] == (0x1000, [8, 32], [64])
    assert c["sf"] == (0x2000, [32])  # 2-D MXFP8_FLAT numel() = 8 * 4 = 32
    assert c["ds"] == 0x3000
    assert c["t3"] == (0x4000, [2, 4, 8], [40, 8])
    assert c["dyn"] == (0x5000, [4, 8], [1, 4])
    assert c["cmp"] == (0x6000, [4, 8])
    assert c["b"] is True and c["i8"] == -7 and c["u8"] == 250
    assert c["i16"] == -1024 and c["u16"] == 60000
    assert c["i32"] == -99999 and c["u32"] == 0xDEADBEEF
    assert c["i64"] == -(1 << 40) and c["u64"] == 0x7000
    assert c["f32"] == pytest.approx(1.25) and c["f64"] == pytest.approx(3.5)
    assert c["ptr"] == 0x8000 and c["stream"] == 0xCAFE

    # Launch with splitk (ptr, rows, cols) tuple, 1-D (1,0) scale, MXFP8_FLAT (8, 1) K=32 shape, (ptr,) dscalar, and None void*
    t_sf_k32 = _FakeTensor(0x2100, (8, 1), (1, 1))
    runner.call(
        (0x1100, 16, 64),
        t_sf_k32,
        (0x3100,),
        (0x4100, (2, 3, 4), (16, 4)),
        (0x5100, (4, 8), (1, 4)),
        (0x6100, (4, 8)),
        False,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0x7100,
        0.0,
        0.0,
        None,
        stream=0xBEEF,
    )
    c2 = captured[-1]
    assert c2["x"] == (0x1100, [16, 64], [64])
    assert c2["sf"] == (0x2100, [8])
    assert c2["ds"] == 0x3100
    assert c2["t3"] == (0x4100, [2, 3, 4], [16, 4])
    assert c2["ptr"] is None and c2["stream"] == 0xBEEF

    # Reject transposed (2, 1) tensor
    t_x_transposed = _FakeTensor(0x1000, (8, 32), (1, 8))
    with pytest.raises(ValueError, match="row-major contiguous"):
        runner.launch(
            0, t_x_transposed, t_sf_2d, t_ds, t_3d, t_dyn_T, t_cmp, False, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0
        )

    # Reject non-contiguous 2-D scale passed to (1, 0) (padded stride or strided col-1)
    t_sf_padded = _FakeTensor(0x2000, (8, 4), (8, 1))
    with pytest.raises(ValueError, match="contiguous"):
        runner.launch(
            0, t_x, t_sf_padded, t_ds, t_3d, t_dyn_T, t_cmp, False, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0
        )
    t_sf_strided_col1 = _FakeTensor(0x2000, (8, 1), (2, 1))
    with pytest.raises(ValueError, match="contiguous"):
        runner.launch(
            0, t_x, t_sf_strided_col1, t_ds, t_3d, t_dyn_T, t_cmp, False, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0
        )

    # Reject transposed 3-D tensor for (3, 2) and padded 2-D tensor for (2, 0)
    t_3d_bad = _FakeTensor(0x4000, (2, 4, 8), (32, 1, 4))
    with pytest.raises(ValueError, match="row-major contiguous"):
        runner.launch(0, t_x, t_sf_2d, t_ds, t_3d_bad, t_dyn_T, t_cmp, False, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0)
    t_cmp_bad = _FakeTensor(0x6000, (4, 8), (16, 1))
    with pytest.raises(ValueError, match="contiguous"):
        runner.launch(0, t_x, t_sf_2d, t_ds, t_3d, t_dyn_T, t_cmp_bad, False, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0)

    # Non-zero cudaError return code fails loud
    rc_box[0] = 700
    with pytest.raises(RuntimeError, match="cudaError 700"):
        runner.launch(0, t_x, t_sf_2d, t_ds, t_3d, t_dyn_T, t_cmp, False, 0, 0, 0, 0, 0, 0, 0, 0, 0.0, 0.0, 0)
    rc_box[0] = 0

    # 2. Exact struct-name token matching (prefix-only struct name must NOT match)
    class _PrefixCollisionCobj:
        structs = {"foo_Tensor_a_t": s_2_1}
        params = ["foo_Tensor_a_t_extra *a", "cudaStream_t stream"]

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    with pytest.raises(RuntimeError, match="Unsupported Layer-2 CuTe AOT C parameter"):
        CuteAotLauncher(art, _PrefixCollisionCobj())

    # 3. Minimal fake _CObject without `.structs` attribute + TLS isolation across threads
    tls_addrs: list[int] = []

    class _MinimalNoStructsCobj:
        params = ["uint64_t a", "void *ptr", "int32_t n", "cudaStream_t stream"]

        def entry(self, addr: int, n_total: int) -> None:
            assert n_total == 5
            tls_addrs.append(addr)

    min_runner = CuteAotLauncher(art, _MinimalNoStructsCobj())
    assert min_runner.pdl is False
    min_runner.launch(0, 0x100, 0x200, 42)
    min_runner.launch(0, 0x100, 0x200, 43)
    assert tls_addrs[0] == tls_addrs[1]  # zero-alloc TLS reuse on same thread

    other_addrs: list[int] = []

    def _worker():
        before = len(tls_addrs)
        min_runner.launch(0, 0x100, 0x200, 44)
        other_addrs.append(tls_addrs[before])

    th = threading.Thread(target=_worker)
    th.start()
    th.join()
    assert other_addrs[0] != tls_addrs[0]  # separate TLS slot on worker thread


def test_cute_aot_launcher_capture_keep_and_get_cached_aot_launcher(monkeypatch: pytest.MonkeyPatch):
    """Verify _capture.keep pinning in CuteAotLauncher and CaptureError + hook forwarding in get_cached_aot_launcher."""
    import threading
    import types

    from sleek import _capture
    from sleek._aot import CuteAotLauncher, get_cached_aot_launcher
    from sleek._errors import CaptureError

    class _DummyTensor:
        def __init__(self, ptr: int, shape: tuple[int, ...] = (4,)):
            self._ptr = ptr
            self.shape = shape

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self) -> tuple[int, ...]:
            return (1,)

    class _FakeCobj:
        params = ["uint64_t a", "int32_t n", "cudaStream_t stream"]

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    kept: list[object] = []
    monkeypatch.setattr(_capture, "keep", lambda *objs: kept.extend(objs))

    cobj = _FakeCobj()
    art = types.SimpleNamespace(name="cap_test_k", target="sm_120a")
    launcher = CuteAotLauncher(art, cobj)
    t_pos = _DummyTensor(0x1000)
    t_extra = _DummyTensor(0x2000)
    t_ref = _DummyTensor(0x3000)

    # Not capturing -> _capture.keep not invoked
    monkeypatch.setattr(_capture, "depth", 0)
    kept.clear()
    launcher.launch(0, t_pos, 4, keep_tensors=(t_extra,))
    assert kept == []

    # Capturing .launch -> pins _cobj, positional tensor arg, and non-None keep_tensors
    monkeypatch.setattr(_capture, "depth", 1)
    kept.clear()
    launcher.launch(0, t_pos, 4, keep_tensors=(t_extra, None))
    assert cobj in kept and t_pos in kept and t_extra in kept
    assert None not in kept

    # Capturing .call with empty keep_tensors -> pins _cobj + ref fallback
    kept.clear()
    runner_ref = launcher
    runner_ref.call(0x1000, 4, stream=0, ref=t_ref)
    assert cobj in kept and t_ref in kept

    # Capturing .call with explicit keep_tensors -> pins _cobj + keep_tensors (not ref fallback)
    kept.clear()
    launcher.call(0x1000, 4, stream=0, ref=t_ref, keep_tensors=(t_extra, None))
    assert cobj in kept and t_extra in kept and t_ref not in kept

    # get_cached_aot_launcher: cold miss during capture raises CaptureError matching all caller regexes
    caller_cache: dict[tuple[object, ...], object] = {}
    caller_lock = threading.Lock()
    compile_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    load_calls: list[object] = []

    def _fake_compile(*args, **kwargs):
        compile_calls.append((args, kwargs))
        return types.SimpleNamespace(name=kwargs["name"], target=kwargs["target"])

    def _fake_load(a):
        load_calls.append(a)
        return _FakeCobj()

    with pytest.raises(
        CaptureError,
        match=r"cannot compile/load kernel 'my_cap_k' \(sm_120a\): not cached during CUDA Graph capture; warm up outside sleek\.cuda\.graph\(\.\.\.\) first",
    ):
        get_cached_aot_launcher(
            ("k", 1),
            "mod.x",
            "make_x",
            {"a": 1},
            target="sm_120a",
            export_name="my_cap_k",
            cache=caller_cache,
            lock=caller_lock,
            compile_fn=_fake_compile,
            load_fn=_fake_load,
        )
    assert compile_calls == [] and load_calls == []

    # Double-checked CaptureError under lock (depth becomes 1 when lock is acquired)
    class _LockTurningOnCapture:
        def __enter__(self):
            monkeypatch.setattr(_capture, "depth", 1)

        def __exit__(self, *a):
            pass

    monkeypatch.setattr(_capture, "depth", 0)
    with pytest.raises(CaptureError, match="cannot compile/load kernel"):
        get_cached_aot_launcher(
            ("k", 2),
            "mod.x",
            "make_x",
            {"a": 2},
            target="sm_120a",
            export_name="my_cap_k2",
            cache=caller_cache,
            lock=_LockTurningOnCapture(),
            compile_fn=_fake_compile,
            load_fn=_fake_load,
        )
    assert compile_calls == [] and load_calls == []

    # Warmup outside capture populates caller_cache via compile_fn/load_fn; subsequent hit works even during capture
    monkeypatch.setattr(_capture, "depth", 0)
    r1 = get_cached_aot_launcher(
        ("k", 1),
        "mod.x",
        "make_x",
        {"a": 1},
        target="sm_120a",
        export_name="my_cap_k",
        max_regs=64,
        pdl=True,
        cache=caller_cache,
        lock=caller_lock,
        compile_fn=_fake_compile,
        load_fn=_fake_load,
    )
    assert isinstance(r1, CuteAotLauncher)
    assert r1.pdl is True and r1.name == "my_cap_k" and r1.target == "sm_120a"
    assert ("k", 1) in caller_cache
    assert len(compile_calls) == 1 and compile_calls[0][1]["max_regs"] == 64
    assert len(load_calls) == 1

    monkeypatch.setattr(_capture, "depth", 1)
    r2 = get_cached_aot_launcher(
        ("k", 1),
        "mod.x",
        "make_x",
        {"a": 1},
        target="sm_120a",
        export_name="my_cap_k",
        cache=caller_cache,
        lock=caller_lock,
        compile_fn=_fake_compile,
        load_fn=_fake_load,
    )
    assert r2 is r1
    assert len(compile_calls) == 1 and len(load_calls) == 1


def test_cute_aot_launcher_stream_matrix_and_torch_record_stream(monkeypatch: pytest.MonkeyPatch):
    """Verify S1a/b/c, S2a/b, S3, S4, S5 in BOTH launch() and call(), .handle parity, zero wrapper allocs, and _record_torch_tensors_stream."""
    import ctypes
    import types

    from sleek import _capture, _hosted_launch, _native, cuda, ptx
    from sleek._aot import CuteAotLauncher

    seen_streams: list[int] = []

    class _StreamSpyCobj:
        params = ["uint64_t a", "int32_t n", "CUstream stream"]

        def entry(self, addr: int, n_total: int) -> None:
            ptrs = (ctypes.c_void_p * n_total).from_address(addr)
            val = ctypes.c_void_p.from_address(ptrs[2]).value
            seen_streams.append(0 if val is None else int(val))
            ctypes.c_int32.from_address(ptrs[3]).value = 0

    art = types.SimpleNamespace(name="stream_k", target="sm_120a")
    runner = CuteAotLauncher(art, _StreamSpyCobj())

    # Guard against throwaway cuda.Stream / ptx.resolve_stream wrapper allocations in launch() and call()
    def _forbid_wrapper(*_a, **_kw):
        raise AssertionError("CuteAotLauncher stream dispatch must not allocate cuda.Stream wrappers")

    monkeypatch.setattr(cuda.Stream, "__init__", _forbid_wrapper)
    monkeypatch.setattr(ptx, "resolve_stream", _forbid_wrapper)

    ambient_stream = [0]
    monkeypatch.setattr(_native, "current_stream_handle", lambda: ambient_stream[0])
    monkeypatch.setattr(_capture, "depth", 0)

    # S1a: explicit int 0 stays 0 even when ambient Sleek stream is non-zero
    ambient_stream[0] = 0xAAAA
    seen_streams.clear()
    runner.launch(0, 0x1000, 4)
    runner.call(0x1000, 4, stream=0)
    assert seen_streams == [0, 0]

    # S1b: explicit default-stream object with cuda_stream == 0 or handle == 0 stays 0
    default_s = types.SimpleNamespace(cuda_stream=0)
    default_h = types.SimpleNamespace(handle=0)
    seen_streams.clear()
    runner.launch(default_s, 0x1000, 4)
    runner.call(0x1000, 4, stream=default_s)
    runner.launch(default_h, 0x1000, 4)
    runner.call(0x1000, 4, stream=default_h)
    assert seen_streams == [0, 0, 0, 0]

    # S1c: explicit non-zero int, .cuda_stream wrapper, and .handle-only wrapper in BOTH launch() & call()
    side_s = types.SimpleNamespace(cuda_stream=0x1234)
    handle_s = types.SimpleNamespace(handle=0x4321)
    seen_streams.clear()
    runner.launch(0x5678, 0x1000, 4)
    runner.launch(side_s, 0x1000, 4)
    runner.launch(handle_s, 0x1000, 4)
    runner.call(0x1000, 4, stream=0x5678)
    runner.call(0x1000, 4, stream=side_s)
    runner.call(0x1000, 4, stream=handle_s)
    assert seen_streams == [0x5678, 0x1234, 0x4321, 0x5678, 0x1234, 0x4321]

    # Invalid streams (bool, bool attributes, str, float, unrecognized object) raise TypeError in BOTH launch() & call()
    for bad_s in (
        True,
        False,
        "bad",
        1.5,
        object(),
        types.SimpleNamespace(cuda_stream=True),
        types.SimpleNamespace(handle=False),
        types.SimpleNamespace(cuda_stream=None, handle=None),
    ):
        with pytest.raises(TypeError):
            runner.launch(bad_s, 0x1000, 4)
        with pytest.raises(TypeError):
            runner.call(0x1000, 4, stream=bad_s)
    for neg_s in (-1, types.SimpleNamespace(handle=-1), types.SimpleNamespace(cuda_stream=-1)):
        with pytest.raises(ValueError, match="out of range"):
            runner.launch(neg_s, 0x1000, 4)
        with pytest.raises(ValueError, match="out of range"):
            runner.call(0x1000, 4, stream=neg_s)

    # S2a / S2b: launch(None) and call(stream=None) follow ambient _native.current_stream_handle()
    ambient_stream[0] = 0
    seen_streams.clear()
    runner.launch(None, 0x1000, 4)
    runner.call(0x1000, 4, stream=None)
    assert seen_streams == [0, 0]

    ambient_stream[0] = 0xAAAA
    seen_streams.clear()
    runner.launch(None, 0x1000, 4)
    runner.call(0x1000, 4, stream=None)
    assert seen_streams == [0xAAAA, 0xAAAA]

    # S3: during CUDA Graph capture (_capture.depth > 0), launch(None) and call(stream=None) use capture stream
    kept: list[object] = []
    monkeypatch.setattr(_capture, "keep", lambda *objs: kept.extend(objs))
    monkeypatch.setattr(_capture, "depth", 1)
    ambient_stream[0] = 0xCCCC
    seen_streams.clear()
    runner.launch(None, 0x1000, 4)
    runner.call(0x1000, 4, stream=None)
    assert seen_streams == [0xCCCC, 0xCCCC]
    monkeypatch.setattr(_capture, "depth", 0)

    # S4: stream wrapper whose _stream_handle_or_none returns None falls back to ambient stream (scoped patch)
    null_handle_s = types.SimpleNamespace(cuda_stream=None, handle=None)
    with monkeypatch.context() as mp:
        orig_sh = _hosted_launch._stream_handle_or_none
        mp.setattr(_hosted_launch, "_stream_handle_or_none", lambda s: None if s is null_handle_s else orig_sh(s))
        ambient_stream[0] = 0xDDDD
        seen_streams.clear()
        runner.launch(null_handle_s, 0x1000, 4)
        runner.call(0x1000, 4, stream=null_handle_s)
        assert seen_streams == [0xDDDD, 0xDDDD]

    # S5 + _record_torch_tensors_stream: inject mock torch into sys.modules (works under SLEEK_DSL_BLOCK=torch!)
    recorded_streams: list[tuple[tuple[object, ...], int, object]] = []
    torch_cur_stream = [0xBBBB]
    torch_stream_queries = [0]

    class _MockTorchTensor:
        __module__ = "torch"
        is_cuda = True
        device = "cuda:0"

        def __init__(self, ptr: int):
            self._ptr = ptr
            self.recorded: list[object] = []

        def data_ptr(self) -> int:
            return self._ptr

        def record_stream(self, ext: object) -> None:
            self.recorded.append(ext)

    class _MockSleekTensor:
        __module__ = "sleek._tensor"
        is_cuda = True
        device = "cuda:0"

        def __init__(self, ptr: int):
            self._ptr = ptr

        def data_ptr(self) -> int:
            return self._ptr

    def _mock_torch_cur_stream(dev=None):
        del dev
        torch_stream_queries[0] += 1
        return types.SimpleNamespace(cuda_stream=torch_cur_stream[0])

    fake_torch = types.ModuleType("torch")
    fake_torch.Tensor = _MockTorchTensor  # type: ignore[attr-defined]
    fake_torch_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_stream=_mock_torch_cur_stream,
        ExternalStream=lambda h, device=None: ("ext", h, device),
        default_stream=lambda dev=None: ("def", 0, dev),
    )
    fake_torch.cuda = fake_torch_cuda  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(
        _hosted_launch,
        "_record_torch_tensors_stream",
        lambda ts, h, dev=None: recorded_streams.append((tuple(ts), int(h), dev)),
    )

    t_torch = _MockTorchTensor(0x9000)
    t_sleek = _MockSleekTensor(0x8000)

    # S5a: torch tensor in positional args inherits PyTorch stream in BOTH launch(None) & call(stream=None)
    ambient_stream[0] = 0
    seen_streams.clear()
    recorded_streams.clear()
    runner.launch(None, t_torch, 4)
    runner.call(t_torch, 4)
    assert seen_streams == [0xBBBB, 0xBBBB]
    assert recorded_streams == [((t_torch,), 0xBBBB, "cuda:0"), ((t_torch,), 0xBBBB, "cuda:0")]

    # S5b: torch tensor in keep_tensors inherits PyTorch stream in BOTH launch(None) & call(stream=None)
    seen_streams.clear()
    recorded_streams.clear()
    runner.launch(None, 0x9000, 4, keep_tensors=(t_torch,))
    runner.call(0x9000, 4, keep_tensors=(t_torch,))
    assert seen_streams == [0xBBBB, 0xBBBB]
    assert recorded_streams == [((t_torch,), 0xBBBB, "cuda:0"), ((t_torch,), 0xBBBB, "cuda:0")]

    # S5c: mixed Sleek + torch prefers torch tensor in BOTH launch(None) & call(stream=None)
    seen_streams.clear()
    recorded_streams.clear()
    runner.launch(None, 0x9000, 4, keep_tensors=(t_sleek, t_torch))
    runner.call(0x9000, 4, ref=t_sleek, keep_tensors=(t_sleek, t_torch))
    assert seen_streams == [0xBBBB, 0xBBBB]
    assert recorded_streams == [((t_torch,), 0xBBBB, "cuda:0"), ((t_torch,), 0xBBBB, "cuda:0")]

    # S1a/b with torch tensor: explicit 0 / default_stream stays 0 (never hijacked by PyTorch stream) + records 0
    seen_streams.clear()
    recorded_streams.clear()
    runner.launch(0, t_torch, 4)
    runner.launch(default_s, t_torch, 4)
    runner.call(t_torch, 4, stream=0)
    assert seen_streams == [0, 0, 0]
    assert recorded_streams == [
        ((t_torch,), 0, "cuda:0"),
        ((t_torch,), 0, "cuda:0"),
        ((t_torch,), 0, "cuda:0"),
    ]

    # S2b with torch tensor: Sleek side stream overrides PyTorch stream AND records Sleek stream on torch tensor
    ambient_stream[0] = 0xAAAA
    seen_streams.clear()
    recorded_streams.clear()
    runner.launch(None, t_torch, 4)
    runner.call(t_torch, 4)
    assert seen_streams == [0xAAAA, 0xAAAA]
    assert recorded_streams == [((t_torch,), 0xAAAA, "cuda:0"), ((t_torch,), 0xAAAA, "cuda:0")]

    # S3 capture with torch tensor: capture stream overrides PyTorch stream
    monkeypatch.setattr(_capture, "depth", 1)
    ambient_stream[0] = 0xCCCC
    seen_streams.clear()
    recorded_streams.clear()
    runner.launch(None, t_torch, 4)
    runner.call(t_torch, 4)
    assert seen_streams == [0xCCCC, 0xCCCC]
    assert recorded_streams == [((t_torch,), 0xCCCC, "cuda:0"), ((t_torch,), 0xCCCC, "cuda:0")]
    monkeypatch.setattr(_capture, "depth", 0)

    # Pure Sleek call/launch with torch loaded does not query torch stream or call _record_torch_tensors_stream
    ambient_stream[0] = 0
    seen_streams.clear()
    recorded_streams.clear()
    before_q = torch_stream_queries[0]
    runner.launch(None, t_sleek, 4)
    runner.call(t_sleek, 4, ref=t_sleek)
    assert seen_streams == [0, 0]
    assert recorded_streams == []
    assert torch_stream_queries[0] == before_q


def test_cute_aot_launcher_hardening_cpu_bounds_bool_doubleptr_and_default_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify Red-Team hardening: default-cache non-collision, CPU tensors, int/bool bounds, ** double ptrs, (0,0) & 1-D contiguity."""
    import types

    from sleek import _aot
    from sleek._aot import CuteAotLauncher, get_cached_aot_launcher

    class _Tensor:
        def __init__(self, ptr: int, shape: tuple[int, ...], stride: tuple[int, ...], *, is_cuda: bool = True):
            self._ptr = ptr
            self.shape = shape
            self._stride = stride
            self.is_cuda = is_cuda

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self) -> tuple[int, ...]:
            return self._stride

        def numel(self) -> int:
            n = 1
            for d in self.shape:
                n *= d
            return n

    s_2_1 = [("void *", "data", 0), ("int32_t", "dynamic_shapes", 2), ("int64_t", "dynamic_strides", 1)]
    s_1_0 = [("void *", "data", 0), ("int32_t", "dynamic_shapes", 1)]
    s_0_0 = [("void *", "data", 0)]

    class _StrictCobj:
        structs = {"k_Tensor_x_t": s_2_1, "k_Tensor_s_t": s_1_0, "k_Tensor_d_t": s_0_0}
        params = [
            "k_Tensor_x_t *x",
            "k_Tensor_s_t *s",
            "k_Tensor_d_t *d",
            "int32_t i32",
            "uint32_t u32",
            "uint64_t u64",
            "float f32",
            "void *ptr",
            "CUstream stream",
        ]

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    art = types.SimpleNamespace(name="strict_k", target="sm_120a")
    runner = CuteAotLauncher(art, _StrictCobj())

    t_2d = _Tensor(0x1000, (4, 8), (8, 1))
    t_1d = _Tensor(0x2000, (8,), (1,))
    t_0d = _Tensor(0x3000, (4, 8), (8, 1))  # static multi-element contiguous tensor accepted for (0, 0)
    runner.launch(0, t_2d, t_1d, t_0d, 1, 2, 0x4000, 1.5, 0x5000)

    # 1. CPU tensors (is_cuda=False) rejected on both tensor structs and scalar pointer args
    t_cpu_2d = _Tensor(0x1000, (4, 8), (8, 1), is_cuda=False)
    t_cpu_1d = _Tensor(0x2000, (8,), (1,), is_cuda=False)
    with pytest.raises(ValueError, match="must be a CUDA tensor"):
        runner.launch(0, t_cpu_2d, t_1d, t_0d, 1, 2, 0x4000, 1.5, 0x5000)
    with pytest.raises(ValueError, match="must be a CUDA tensor"):
        runner.launch(0, t_2d, t_1d, t_0d, 1, 2, t_cpu_1d, 1.5, 0x5000)
    with pytest.raises(ValueError, match="must be a CUDA tensor"):
        runner.launch(0, t_2d, t_1d, t_0d, 1, 2, 0x4000, 1.5, t_cpu_1d)

    # 2. (0, 0) non-contiguous tensor rejected; 1-D non-contiguous strided tensor rejected
    t_0d_noncontig = _Tensor(0x3000, (4, 8), (1, 4))
    with pytest.raises(ValueError, match="contiguous"):
        runner.launch(0, t_2d, t_1d, t_0d_noncontig, 1, 2, 0x4000, 1.5, 0x5000)
    t_1d_strided = _Tensor(0x2000, (8,), (2,))
    with pytest.raises(ValueError, match="contiguous"):
        runner.launch(0, t_2d, t_1d_strided, t_0d, 1, 2, 0x4000, 1.5, 0x5000)

    # 3. bool-as-int / float / pointer rejected; float/str in tuple dims rejected
    with pytest.raises(TypeError, match="got bool"):
        runner.launch(0, t_2d, t_1d, t_0d, True, 2, 0x4000, 1.5, 0x5000)
    with pytest.raises(TypeError, match="got bool"):
        runner.launch(0, t_2d, t_1d, t_0d, 1, 2, 0x4000, True, 0x5000)
    with pytest.raises(TypeError, match="got bool"):
        runner.launch(0, t_2d, t_1d, t_0d, 1, 2, 0x4000, 1.5, True)
    with pytest.raises(TypeError, match="must be an integer"):
        runner.launch(0, (0x1000, 4.5, 8), t_1d, t_0d, 1, 2, 0x4000, 1.5, 0x5000)
    with pytest.raises(TypeError, match="tuple strides must be a tuple or list"):
        runner.launch(0, (0x1000, (4, 8), "x"), t_1d, t_0d, 1, 2, 0x4000, 1.5, 0x5000)

    # 4. Signed/unsigned integer overflow & negative-to-unsigned wraparound rejected (scalars + tensor structs)
    with pytest.raises(ValueError, match="out of range"):
        runner.launch(0, t_2d, t_1d, t_0d, 1 << 31, 2, 0x4000, 1.5, 0x5000)
    with pytest.raises(ValueError, match="out of range"):
        runner.launch(0, t_2d, t_1d, t_0d, 1, -1, 0x4000, 1.5, 0x5000)
    with pytest.raises(ValueError, match="out of range"):
        runner.launch(0, t_2d, t_1d, t_0d, 1, 1 << 32, 0x4000, 1.5, 0x5000)
    with pytest.raises(ValueError, match="out of range"):
        runner.launch(0, t_2d, t_1d, t_0d, 1, 2, -1, 1.5, 0x5000)
    with pytest.raises(ValueError, match="out of range"):
        runner.launch(0, (0x1000, 1 << 31, 8), t_1d, t_0d, 1, 2, 0x4000, 1.5, 0x5000)
    t_huge_1d = _Tensor(0x2000, (1 << 31,), (1,))
    with pytest.raises(ValueError, match="out of range"):
        runner.launch(0, t_2d, t_huge_1d, t_0d, 1, 2, 0x4000, 1.5, 0x5000)

    # 5. Struct double-pointer `**` rejected (both `T **x`, `T** x`, `T * *x`) and non-trailing CUstream rejected
    for bad_param in ("k_Tensor_x_t **x", "k_Tensor_x_t** x", "k_Tensor_x_t * *x", "CUstream mid"):
        class _BadParamCobj:
            structs = {"k_Tensor_x_t": s_2_1}
            params = [bad_param, "cudaStream_t stream"]

            def entry(self, addr: int, n_total: int) -> None:
                del addr, n_total

        with pytest.raises(RuntimeError, match="Unsupported Layer-2 CuTe AOT C parameter"):
            CuteAotLauncher(art, _BadParamCobj())

    # 6. get_cached_aot_launcher(..., cache=None) default-cache non-collision + bare str dep_files rejection
    with pytest.raises(TypeError, match="sequence of file paths"):
        get_cached_aot_launcher(
            "k", "m", "q", target="sm_120a", export_name="e", dep_files="not_a_seq.py"  # type: ignore[arg-type]
        )

    fake_shared_cache: dict[object, object] = {}
    monkeypatch.setattr(_aot, "_LAUNCHER_CACHE", fake_shared_cache)

    class _MinCobj:
        params = ["int32_t n", "cudaStream_t stream"]

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    def _mk_compile(*args, **kwargs):
        return types.SimpleNamespace(name=kwargs["name"], target=kwargs["target"])

    def _mk_load(_a):
        return _MinCobj()

    # Same cache_key="same" with different mod/target/export_name/pdl/kwargs MUST NOT collide in default cache
    ra = get_cached_aot_launcher(
        "same", "mod.a", "fn_a", {"x": 1}, target="sm_120a", export_name="ka", compile_fn=_mk_compile, load_fn=_mk_load
    )
    rb = get_cached_aot_launcher(
        "same", "mod.b", "fn_b", {"x": 1}, target="sm_120a", export_name="kb", compile_fn=_mk_compile, load_fn=_mk_load
    )
    rc = get_cached_aot_launcher(
        "same", "mod.a", "fn_a", {"x": 1}, target="sm_100f", export_name="ka", compile_fn=_mk_compile, load_fn=_mk_load
    )
    rd = get_cached_aot_launcher(
        "same",
        "mod.a",
        "fn_a",
        {"x": 1},
        target="sm_120a",
        export_name="ka",
        pdl=True,
        compile_fn=_mk_compile,
        load_fn=_mk_load,
    )
    ra2 = get_cached_aot_launcher(
        "same", "mod.a", "fn_a", {"x": 1}, target="sm_120a", export_name="ka", compile_fn=_mk_compile, load_fn=_mk_load
    )
    assert ra is ra2
    assert len({id(ra), id(rb), id(rc), id(rd)}) == 4
    assert rb.name == "kb" and rc.target == "sm_100f" and rd.pdl is True


def test_ast_deps_same_length_same_mtime_mutation_and_deleted_inferred_dep_recovery(tmp_path: Path):
    """Content-hash cache catches same-byte-length same-mtime edits, shutdown clears cache, and deleted inferred deps recover."""
    from sleek import _aot

    fake_pkg = tmp_path / "fake_sleek_minor1"
    (fake_pkg / "sub").mkdir(parents=True)
    leaf = fake_pkg / "sub" / "leaf.py"
    mid = fake_pkg / "sub" / "mid.py"
    root = fake_pkg / "sub" / "root.py"

    leaf.write_text("VAL = 1\n", encoding="utf-8")
    mid.write_text("from . import leaf\nX = 1\n", encoding="utf-8")
    root.write_text("from . import mid\n", encoding="utf-8")

    st0 = leaf.stat()
    deps1, h1 = _aot._resolve_ast_deps(root, pkg_root=fake_pkg)
    assert [p.name for p in deps1] == ["leaf.py", "mid.py"]

    # Overwrite leaf with EXACT same byte length AND restore exact identical mtime_ns -> hash MUST still change!
    leaf.write_text("VAL = 2\n", encoding="utf-8")
    os.utime(leaf, ns=(st0.st_atime_ns, st0.st_mtime_ns))
    assert leaf.stat().st_size == st0.st_size
    assert leaf.stat().st_mtime_ns == st0.st_mtime_ns
    deps2, h2 = _aot._resolve_ast_deps(root, pkg_root=fake_pkg)
    assert [p.name for p in deps2] == ["leaf.py", "mid.py"]
    assert h2 != h1

    # Delete inferred transitive dep leaf.py while mid.py cached -> recovers cleanly without FileNotFoundError
    leaf.unlink()
    deps3, h3 = _aot._resolve_ast_deps(root, pkg_root=fake_pkg)
    assert [p.name for p in deps3] == ["mid.py"]
    assert h3 != h2 and len(h3) == 64

    # Explicit missing dep_files still fails loud with FileNotFoundError
    with pytest.raises(FileNotFoundError, match="dep_file not found"):
        _aot._resolve_ast_deps(root, dep_files=[leaf], pkg_root=fake_pkg)

    # shutdown_aot_worker_pool() clears _AST_DEP_STAT_CACHE
    assert len(_aot._AST_DEP_STAT_CACHE) > 0
    _aot.shutdown_aot_worker_pool()
    assert len(_aot._AST_DEP_STAT_CACHE) == 0


# ---------------------------------------------------------------------------
# 7. Wave 5C Tier-1 Primitives #1 & #3: compile.min_blocks_per_mp & Target-Aware Spill-Free Budget
# ---------------------------------------------------------------------------


def make_reg_pressure_probe_kernel():
    """Small @cute.jit factory holding enough live F32 state to spill at max_regs=48/64 and pass 0 B at 80."""
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_fake_compact_tensor

    @cute.kernel
    def _pressure_kernel(inp: cute.Tensor, out: cute.Tensor, n: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx
        if idx < n:
            base = idx * cutlass.Int32(64)
            vals = cute.make_rmem_tensor((64,), cutlass.Float32)
            for i in cutlass.range_constexpr(64):
                vals[i] = inp[base + cutlass.Int32(i)]
            for _step in cutlass.range_constexpr(3):
                acc = cutlass.Float32(0.0)
                for i in cutlass.range_constexpr(64):
                    acc = acc + vals[i] * vals[(i + 7) % 64]
                for i in cutlass.range_constexpr(64):
                    vals[i] = vals[i] * cutlass.Float32(0.5) + acc * cutlass.Float32(0.01) + vals[(i + 19) % 64]
            for i in cutlass.range_constexpr(64):
                out[base + cutlass.Int32(i)] = vals[i]

    @cute.jit
    def _launch(
        inp: cute.Tensor,
        out: cute.Tensor,
        n: cutlass.Int32,
        bx: cutlass.Int32,
        stream: cuda_driver.CUstream,
    ):
        blocks = (n + bx - cutlass.Int32(1)) // bx
        _pressure_kernel(inp, out, n).launch(grid=(blocks, 1, 1), block=(bx, 1, 1), stream=stream)

    n_sym = cute.sym_int32(divisibility=64)
    fake_args = (
        make_fake_compact_tensor(cutlass.Float32, (n_sym,), stride_order=(0,), assumed_align=16),
        make_fake_compact_tensor(cutlass.Float32, (n_sym,), stride_order=(0,), assumed_align=16),
        cutlass.Int32(128),
        cutlass.Int32(128),
        cuda_driver.CUstream(0),
    )
    return _launch, fake_args


def test_resolve_target_max_regs_precedence_and_validation():
    """Verify resolve_target_max_regs exact -> base SM -> gen family -> default precedence and strict bool/bounds checks."""
    from sleek._aot import resolve_target_max_regs

    # Scalar inputs
    assert resolve_target_max_regs(None, "sm_120a") is None
    assert resolve_target_max_regs(48, "sm_100f") == 48
    assert resolve_target_max_regs(16, "sm_107f") == 16
    assert resolve_target_max_regs(255, "sm_120a") == 255

    # Exact > base prefix > family wildcard > default > None
    policy = {
        "SM_107F": 96,
        "sm_107": 80,
        "sm_100": 64,
        "sm_10x": 72,
        "sm_120": 48,
        "default": 56,
    }
    assert resolve_target_max_regs(policy, "sm_107f") == 96
    assert resolve_target_max_regs(policy, "SM_107f") == 96
    assert resolve_target_max_regs(policy, "sm_107a") == 80
    assert resolve_target_max_regs(policy, "sm_100f") == 64
    assert resolve_target_max_regs(policy, "sm_100a") == 64
    assert resolve_target_max_regs(policy, "sm_103f") == 72
    assert resolve_target_max_regs(policy, "sm_120a") == 48
    assert resolve_target_max_regs(policy, "sm_121a") == 56
    assert resolve_target_max_regs(policy, None) == 56

    # Explicit None entry stops fallback rather than falling through to looser prefix/default
    none_override = {"sm_107f": None, "sm_107": 64, "default": 48}
    assert resolve_target_max_regs(none_override, "sm_107f") is None
    assert resolve_target_max_regs(none_override, "sm_107a") == 64
    assert resolve_target_max_regs(none_override, "sm_120a") == 48

    # Unmatched target with no default returns None
    assert resolve_target_max_regs({"sm_107": 64}, "sm_120a") is None

    # Reject bool / non-int with TypeError and out-of-range with ValueError (scalar & mapping)
    for bad_ty in (True, False, 48.0, "48"):
        with pytest.raises(TypeError):
            resolve_target_max_regs(bad_ty, "sm_120a")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            resolve_target_max_regs({"sm_120a": 48, "sm_107f": bad_ty}, "sm_120a")  # type: ignore[dict-item]
    for bad_val in (0, -1, 15, 256, 512):
        with pytest.raises(ValueError):
            resolve_target_max_regs(bad_val, "sm_120a")
        with pytest.raises(ValueError):
            resolve_target_max_regs({"sm_120a": 48, "sm_107f": bad_val}, "sm_120a")
    with pytest.raises(TypeError):
        resolve_target_max_regs({120: 48}, "sm_120a")  # type: ignore[dict-item]
    with pytest.raises(ValueError):
        resolve_target_max_regs({"": 48}, "sm_120a")
    with pytest.raises(ValueError):
        resolve_target_max_regs({"SM_120a": 48, "sm_120a": 64}, "sm_120a")
    for bad_key in ("sm100f", "sm_100x", "defualt", "b200", "sm_80", "sm_90a", "sm_000"):
        with pytest.raises(ValueError, match="invalid Blackwell\\+ target key"):
            resolve_target_max_regs({bad_key: 64}, "sm_120a")


@pytest.mark.compile
def test_compile_min_blocks_per_mp_plan_cache_keys_and_ptx_emission(tmp_path: Path):
    """Verify compile.min_blocks_per_mp plan schema, zero unpinned churn, cache keys, and PTX .minnctapersm emission."""
    from sleek._aot import (
        _cute_factory_aot_cache_key,
        _program_aot_cache_key,
        compile_cute_factory_aot,
        compile_program_aot,
        dsl_ptx_for,
    )
    from sleek.dsl import F32, dims, f32, kernel
    from sleek.dsl._core.base import EmitError
    from sleek.dsl._core.plan.core import make_plan
    from sleek.dsl._core.plan.schema import field_affects
    from sleek.dsl._device import compile as dsl_compile

    assert field_affects("compile.min_blocks_per_mp") == "code"

    M, N = dims(M=16, N=16)

    @kernel(name="l2_mb_prog")
    def prog_base(x: F32[M, N]):
        return {"y": F32(f32(x) + 1.0)}

    # Unpinned omits compile.min_blocks_per_mp cleanly (0/376 lock churn)
    plan_unpinned = make_plan(prog_base)
    assert "compile.min_blocks_per_mp" not in dict(plan_unpinned.fields)

    # Pinned invalid values fail loud with E-PIN
    for bad_mb in (True, False, 0, -1, 33, 1.5, "4"):
        @kernel(name="l2_mb_bad")
        def prog_bad(x: F32[M, N]):
            return {"y": F32(f32(x) + 1.0)}

        prog_bad.pin({"compile.min_blocks_per_mp": bad_mb}, "invalid launch bound")
        with pytest.raises(EmitError) as ei:
            make_plan(prog_bad)
        assert ei.value.code == "E-PIN", f"expected E-PIN for {bad_mb!r}, got {ei.value.code}"

    # cubin_cache_key / AOT cache keys preserve exact backward compat when None and vary when pinned
    base_ck = dict(
        module_py_text="def make_kernel(allow_racy=False): pass\n",
        module_name="m",
        target_arch="sm_120a",
        allow_racy=False,
        cutlass_version="4.9.0",
        ptxas_version="13.5",
    )
    k_none = dsl_compile.cubin_cache_key(**base_ck)
    assert dsl_compile.cubin_cache_key(**base_ck, min_blocks_per_mp=None) == k_none
    k_mb2 = dsl_compile.cubin_cache_key(**base_ck, min_blocks_per_mp=2)
    k_mb4 = dsl_compile.cubin_cache_key(**base_ck, min_blocks_per_mp=4)
    assert k_mb2 != k_none and k_mb4 != k_none and k_mb2 != k_mb4
    with pytest.raises(TypeError):
        dsl_compile.cubin_cache_key(**base_ck, min_blocks_per_mp=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        dsl_compile.cubin_cache_key(**base_ck, min_blocks_per_mp=0)

    pk0 = _program_aot_cache_key(
        name="p",
        module_py_text="x",
        target="sm_120a",
        fake_args_sig=[],
        nofma=False,
        max_regs=None,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
    )
    assert _program_aot_cache_key(
        name="p",
        module_py_text="x",
        target="sm_120a",
        fake_args_sig=[],
        nofma=False,
        max_regs=None,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
        min_blocks_per_mp=None,
    ) == pk0
    assert _program_aot_cache_key(
        name="p",
        module_py_text="x",
        target="sm_120a",
        fake_args_sig=[],
        nofma=False,
        max_regs=None,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
        min_blocks_per_mp=4,
    ) != pk0

    fk0 = _cute_factory_aot_cache_key(
        mod_source_bytes=b"src",
        qualname="make_k",
        factory_kwargs_json="{}",
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        nofma=False,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
    )
    assert _cute_factory_aot_cache_key(
        mod_source_bytes=b"src",
        qualname="make_k",
        factory_kwargs_json="{}",
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        nofma=False,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
        min_blocks_per_mp=None,
    ) == fk0
    assert _cute_factory_aot_cache_key(
        mod_source_bytes=b"src",
        qualname="make_k",
        factory_kwargs_json="{}",
        arg_specs_json="null",
        target="sm_120a",
        max_regs=None,
        nofma=False,
        cutlass_ver="4.9.0",
        ptxas_ver="13.5",
        min_blocks_per_mp=4,
    ) != fk0

    # Invalid min_blocks_per_mp on compile_cute_factory_aot fails loud before touching cache/workers
    for bad_ty in (True, False, 2.5, "4"):
        with pytest.raises(TypeError):
            compile_cute_factory_aot(
                __name__,
                "make_intrinsics_probe_kernel",
                target="sm_120a",
                min_blocks_per_mp=bad_ty,  # type: ignore[arg-type]
                cache_dir=tmp_path,
                mod_file=__file__,
            )
    for bad_val in (0, -2, 33):
        with pytest.raises(ValueError):
            compile_cute_factory_aot(
                __name__,
                "make_intrinsics_probe_kernel",
                target="sm_120a",
                min_blocks_per_mp=bad_val,
                cache_dir=tmp_path,
                mod_file=__file__,
            )

    # Empirical CPU compiles on BOTH sm_120a and sm_100f emit `.minnctapersm 4` in PTX
    for target in ("sm_120a", "sm_100f"):
        art_prog = compile_program_aot(
            prog_base,
            target=target,
            pins={"compile.min_blocks_per_mp": 4},
            cache_dir=tmp_path,
        )
        assert art_prog.so_path.is_file()
        assert art_prog.min_blocks_per_mp == 4
        _assert_zero_stack(art_prog, f"prog_mb4_{target}")
        ptx_prog = dsl_ptx_for(art_prog)
        assert f".target {target}" in ptx_prog
        assert ".minnctapersm 4" in ptx_prog, f"{target}: missing .minnctapersm 4 in declarative PTX"

        art_unpinned = compile_program_aot(prog_base, target=target, cache_dir=tmp_path)
        assert art_unpinned.min_blocks_per_mp is None
        assert ".minnctapersm" not in dsl_ptx_for(art_unpinned)

        art_fac = compile_cute_factory_aot(
            __name__,
            "make_intrinsics_probe_kernel",
            factory_kwargs={"scale": 1.0},
            target=target,
            max_regs={"sm_100": 64, "sm_120": 48},
            min_blocks_per_mp=4,
            name="l2_mb_factory",
            cache_dir=tmp_path,
            mod_file=__file__,
        )
        assert art_fac.so_path.is_file()
        assert art_fac.min_blocks_per_mp == 4
        assert art_fac.effective_max_regs == (64 if target == "sm_100f" else 48)
        _assert_zero_stack(art_fac, f"fac_mb4_{target}")
        ptx_fac = dsl_ptx_for(art_fac)
        assert f".target {target}" in ptx_fac
        assert ".minnctapersm 4" in ptx_fac, f"{target}: missing .minnctapersm 4 in factory PTX"


def test_spill_free_fallback_ladder_cache_isolation_offline_and_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Verify spill_free_fallback ladder, effective_max_regs manifest/cache isolation, offline & CaptureError guards."""
    import json
    import subprocess as _sp
    import types

    from sleek import _aot, _capture
    from sleek._aot import compile_cute_factory_aot, get_cached_aot_launcher
    from sleek._errors import CaptureError

    fac_file = tmp_path / "mock_fb_fac.py"
    fac_file.write_text("def make_k():\n    return None\n", encoding="utf-8")
    cache_dir = tmp_path / "aot_cache"

    # Simulated per-budget (regs, stack_bytes) table
    budget_table: dict[int | None, tuple[int | None, int | None]] = {
        48: (48, 32),
        64: (64, 16),
        72: (70, 0),
        80: (76, 0),
        96: (88, 0),
        128: (88, 0),
        None: (88, 0),
    }
    compiled_budgets: list[int | None] = []

    def _fake_worker(
        mod_name,
        qualname,
        *,
        factory_kwargs,
        target,
        out_dir,
        export_name,
        max_regs=None,
        min_blocks_per_mp=None,
        nofma=False,
        control=False,
        mod_file=None,
        frontend_next=True,
    ):
        del mod_name, qualname, factory_kwargs, nofma, control, mod_file, frontend_next
        compiled_budgets.append(max_regs)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{export_name}.o").write_bytes(f"OBJ:{max_regs}:{min_blocks_per_mp}".encode("ascii"))
        (out_dir / f"{export_name}.h").write_text("/* hdr */\n", encoding="utf-8")
        ptx_dir = out_dir / f"{export_name}.ptx"
        ptx_dir.mkdir(parents=True, exist_ok=True)
        mb_line = f".minnctapersm {min_blocks_per_mp}\n" if min_blocks_per_mp is not None else ""
        (ptx_dir / "k.ptx").write_text(f".version 8.8\n.target {target}\n.visible .entry k() {{\n{mb_line}}}\n", encoding="utf-8")
        man = {
            "manifest_schema": 8,
            "kind": "cute_factory",
            "program": export_name,
            "target": target,
            "card": "b200" if target.startswith("sm_10") else "rtx5070ti",
            "object": {"file": f"{export_name}.o", "header": f"{export_name}.h", "symbol_prefix": export_name},
            "ptx": {"norm": f"norm_{max_regs}", "bag": f"bag_{max_regs}", "entries": 1},
            "lint": {"kernel": "pass", "unfenced_control": "not built", "pdl_lint": "inactive"},
            "toolchain": {"cutlass_dsl": "4.9.0", "ptxas": "13.5", "signature": "cutlass=4.9.0|ptxas=13.5"},
        }
        (out_dir / f"{export_name}.manifest.json").write_text(json.dumps(man), encoding="utf-8")
        return man

    orig_run = _aot.subprocess.run

    def _fake_run(cmd, *a, **kw):
        # Intercept only the AOT shared-object link step [cc, "-shared", "-o", so_stage, obj_src]
        if isinstance(cmd, (list, tuple)) and len(cmd) >= 5 and cmd[1] == "-shared" and cmd[2] == "-o":
            so_dst = Path(cmd[3])
            obj_src = Path(cmd[4])
            so_dst.write_bytes(obj_src.read_bytes())
            return _sp.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")
        return orig_run(cmd, *a, **kw)

    def _fake_inspect(so_path: Path):
        raw = so_path.read_bytes().decode("ascii")
        # format: OBJ:<max_regs>:<min_blocks>
        r_str = raw.split(":")[1]
        mr = None if r_str == "None" else int(r_str)
        regs, sb = budget_table[mr]
        return regs, sb, None, 10, 1, True

    monkeypatch.setattr(_aot, "_compile_cute_factory_via_worker", _fake_worker)
    monkeypatch.setattr(_aot.subprocess, "run", _fake_run)
    monkeypatch.setattr(_aot, "check_glibc_max", lambda p, max_ver=(2, 39): "GLIBC_2.39")
    monkeypatch.setattr(_aot, "_inspect_so_resources", _fake_inspect)
    monkeypatch.setattr(_capture, "depth", 0)

    # 1. Default ladder from 48: tries 48 (32B), 64 (16B), 80 (0B -> WINS!)
    art1 = compile_cute_factory_aot(
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        max_regs={"sm_100": 48, "default": 64},
        spill_free_fallback=True,
        name="fb_probe",
        cache_dir=cache_dir,
        mod_file=fac_file,
    )
    assert compiled_budgets == [48, 64, 80]
    assert art1.cached is False
    assert art1.effective_max_regs == 80
    assert art1.regs == 76
    _assert_zero_stack(art1, "fb_win_80")
    man1 = art1.load_manifest()
    assert man1["effective_max_regs"] == 80
    assert man1["requested_max_regs"] == 48

    # 2. Repeat call hits isolated fallback cache with ZERO worker invocations
    compiled_budgets.clear()
    art2 = compile_cute_factory_aot(
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        max_regs={"sm_100": 48, "default": 64},
        spill_free_fallback=True,
        name="fb_probe",
        cache_dir=cache_dir,
        mod_file=fac_file,
    )
    assert compiled_budgets == []
    assert art2.cached is True
    assert art2.effective_max_regs == 80
    assert art2.cache_key == art1.cache_key

    # 3. Direct call for max_regs=80 ALSO hits concrete 80-reg cache with ZERO worker invocations
    art80 = compile_cute_factory_aot(
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        max_regs=80,
        spill_free_fallback=False,
        name="fb_probe",
        cache_dir=cache_dir,
        mod_file=fac_file,
    )
    assert compiled_budgets == []
    assert art80.cached is True
    assert art80.effective_max_regs == 80

    # 4. Strict call for max_regs=48 (spill_free_fallback=False) MUST fail loud (never silently gets 80!)
    with pytest.raises(RuntimeError, match="local-memory stack spill detected"):
        compile_cute_factory_aot(
            "mock_fb_fac",
            "make_k",
            target="sm_100f",
            max_regs=48,
            spill_free_fallback=False,
            name="fb_probe",
            cache_dir=cache_dir,
            mod_file=fac_file,
        )
    assert compiled_budgets == [48]

    # 5. Custom sequence filters <= initial cap and finds tighter 72-reg winner
    compiled_budgets.clear()
    art_custom = compile_cute_factory_aot(
        "mock_fb_fac",
        "make_k",
        target="sm_107f",
        max_regs={"sm_107": 64, "default": 48},
        spill_free_fallback=[48, 64, 72, 96, None],
        name="fb_probe",
        cache_dir=cache_dir,
        mod_file=fac_file,
    )
    assert compiled_budgets == [64, 72]
    assert art_custom.effective_max_regs == 72
    assert art_custom.load_manifest()["effective_max_regs"] == 72
    assert art_custom.load_manifest()["requested_max_regs"] == 64

    # 6. Exhausted ladder (including non-int/bool stack_bytes) fails loud listing every attempt
    compiled_budgets.clear()
    budget_table[48] = (48, 16)
    budget_table[64] = (64, None)
    budget_table[80] = (80, True)  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="spill_free_fallback found no verified 0 B-spill build"):
        compile_cute_factory_aot(
            "mock_fb_fac",
            "make_k",
            target="sm_120a",
            max_regs=48,
            spill_free_fallback=(64, 80),
            name="fb_exhaust",
            cache_dir=cache_dir,
            mod_file=fac_file,
        )
    assert compiled_budgets == [48, 64, 80]

    # 7. Invalid spill_free_fallback types/values fail loud
    for bad_fb in ("64", 64, (True,), (8,), (300,)):
        with pytest.raises((TypeError, ValueError)):
            compile_cute_factory_aot(
                "mock_fb_fac",
                "make_k",
                target="sm_100f",
                max_regs=48,
                spill_free_fallback=bad_fb,  # type: ignore[arg-type]
                name="fb_bad",
                cache_dir=cache_dir,
                mod_file=fac_file,
            )

    # 8. SLEEK_AOT_OFFLINE=1 hits cached fallback without worker, and fails closed on miss without retrying
    compiled_budgets.clear()
    monkeypatch.setenv("SLEEK_AOT_OFFLINE", "1")
    art_off_hit = compile_cute_factory_aot(
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        max_regs=48,
        spill_free_fallback=True,
        name="fb_probe",
        cache_dir=cache_dir,
        mod_file=fac_file,
    )
    assert art_off_hit.cached is True and art_off_hit.effective_max_regs == 80
    assert compiled_budgets == []
    with pytest.raises(RuntimeError, match="SLEEK_AOT_OFFLINE=1"):
        compile_cute_factory_aot(
            "mock_fb_fac",
            "make_k",
            target="sm_103f",
            max_regs=48,
            spill_free_fallback=True,
            name="fb_missing_offline",
            cache_dir=cache_dir,
            mod_file=fac_file,
        )
    assert compiled_budgets == []
    monkeypatch.delenv("SLEEK_AOT_OFFLINE", raising=False)

    # 9. CaptureError during _capture.depth > 0 on direct compile_cute_factory_aot AND get_cached_aot_launcher
    monkeypatch.setattr(_capture, "depth", 1)
    with pytest.raises(CaptureError, match="not cached during CUDA Graph capture"):
        compile_cute_factory_aot(
            "mock_fb_fac",
            "make_k",
            target="sm_103f",
            max_regs=48,
            spill_free_fallback=True,
            name="fb_capture_miss",
            cache_dir=cache_dir,
            mod_file=fac_file,
        )
    assert compiled_budgets == []

    fake_shared: dict[object, object] = {}
    monkeypatch.setattr(_aot, "_LAUNCHER_CACHE", fake_shared)
    seen_compile_kw: list[dict[str, object]] = []

    class _MinCobj:
        params = ["int32_t n", "cudaStream_t stream"]

        def entry(self, addr: int, n_total: int) -> None:
            del addr, n_total

    def _spy_compile(*_a, **kw):
        seen_compile_kw.append(kw)
        return types.SimpleNamespace(name=kw["name"], target=kw["target"])

    with pytest.raises(CaptureError, match="not cached during CUDA Graph capture"):
        get_cached_aot_launcher(
            "k_cap",
            "mock_fb_fac",
            "make_k",
            target="sm_100f",
            export_name="fb_launcher_cap",
            max_regs={"sm_100": 48, "default": 64},
            min_blocks_per_mp=4,
            spill_free_fallback=[64, 96, None],
            compile_fn=_spy_compile,
            load_fn=lambda _a: _MinCobj(),
        )
    assert seen_compile_kw == []

    # Outside capture: mapping max_regs + list spill_free_fallback + min_blocks_per_mp hash cleanly and forward
    monkeypatch.setattr(_capture, "depth", 0)
    l1 = get_cached_aot_launcher(
        "k_cap",
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        export_name="fb_launcher_cap",
        max_regs={"sm_100": 48, "default": 64},
        min_blocks_per_mp=4,
        spill_free_fallback=[64, 96, None],
        compile_fn=_spy_compile,
        load_fn=lambda _a: _MinCobj(),
    )
    l2 = get_cached_aot_launcher(
        "k_cap",
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        export_name="fb_launcher_cap",
        max_regs=48,
        min_blocks_per_mp=4,
        spill_free_fallback=(64, 96, None),
        compile_fn=_spy_compile,
        load_fn=lambda _a: _MinCobj(),
    )
    assert l2 is l1
    assert len(seen_compile_kw) == 1
    assert seen_compile_kw[0]["max_regs"] == 48
    assert seen_compile_kw[0]["min_blocks_per_mp"] == 4
    assert seen_compile_kw[0]["spill_free_fallback"] == (64, 96, None)

    # 10. Corrupt / truncated or non-dict aot_meta.json gracefully rebuilds instead of crashing
    compiled_budgets.clear()
    meta_p = art1.so_path.parent / "aot_meta.json"
    meta_p.write_text("{truncated json", encoding="utf-8")
    art_rebuilt = compile_cute_factory_aot(
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        max_regs={"sm_100": 48, "default": 64},
        spill_free_fallback=True,
        name="fb_probe",
        cache_dir=cache_dir,
        mod_file=fac_file,
    )
    assert art_rebuilt.cached is False
    assert art_rebuilt.effective_max_regs == 80
    # Concrete 80-reg entry was still valid so only 48 and 64 needed compile before reusing 80
    assert compiled_budgets == [48, 64]

    # Non-dict JSON in concrete entry aot_meta.json also falls back cleanly to rebuild
    compiled_budgets.clear()
    budget_table[80] = (76, 0)  # restore after step 6 poisoned bool test
    concrete_meta_p = art80.so_path.parent / "aot_meta.json"
    concrete_meta_p.write_text("[]", encoding="utf-8")
    art80_rebuilt = compile_cute_factory_aot(
        "mock_fb_fac",
        "make_k",
        target="sm_100f",
        max_regs=80,
        spill_free_fallback=False,
        name="fb_probe",
        cache_dir=cache_dir,
        mod_file=fac_file,
    )
    assert art80_rebuilt.cached is False
    assert art80_rebuilt.effective_max_regs == 80
    assert compiled_budgets == [80]


def test_override_min_blocks_per_mp_thread_safety_nesting_and_positional_args(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify _override_min_blocks_per_mp TLS stack isolation across threads, nesting, positional+kwarg dedup, and restoration."""
    import threading
    import types

    from sleek.dsl._device import compile as dsl_compile

    class _IndexInt:
        def __init__(self, v: int) -> None:
            self._v = v

        def __index__(self) -> int:
            return self._v

    assert dsl_compile.validate_min_blocks_per_mp(_IndexInt(4)) == 4
    with pytest.raises(TypeError):
        dsl_compile.validate_min_blocks_per_mp(True)
    with pytest.raises(ValueError):
        dsl_compile.validate_min_blocks_per_mp(_IndexInt(0))

    class _FakeKernelLauncher:
        def launch(self, *args, **kwargs):
            return args, dict(kwargs)

    orig_launch = _FakeKernelLauncher.launch
    fake_dsl = types.ModuleType("cutlass.cutlass_dsl")
    fake_dsl.KernelLauncher = _FakeKernelLauncher  # type: ignore[attr-defined]
    fake_cutlass = types.ModuleType("cutlass")
    fake_cutlass.cutlass_dsl = fake_dsl  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cutlass_dsl", fake_dsl)

    inst = _FakeKernelLauncher()

    # 1. Single-thread nesting: (4) -> (2) -> (None) masking outer overrides + positional len >= 10 with duplicate kwarg
    with dsl_compile._override_min_blocks_per_mp(4):
        assert _FakeKernelLauncher.launch is not orig_launch
        _, kw4 = inst.launch(grid=(1, 1, 1), block=(128, 1, 1))
        assert kw4["min_blocks_per_mp"] == 4

        pos10 = (None, None, (1, 1, 1), (128, 1, 1), (0, 0, 0), None, (), False, False, 1)
        got_args, got_kw = inst.launch(*pos10, min_blocks_per_mp=1, use_pdl=True)
        assert got_args[9] == 4
        assert "min_blocks_per_mp" not in got_kw
        assert got_kw["use_pdl"] is True

        with dsl_compile._override_min_blocks_per_mp(2):
            _, kw2 = inst.launch(grid=(1, 1, 1), block=(128, 1, 1))
            assert kw2["min_blocks_per_mp"] == 2

            with dsl_compile._override_min_blocks_per_mp(None):
                _, kw_none = inst.launch(grid=(1, 1, 1), block=(128, 1, 1))
                assert "min_blocks_per_mp" not in kw_none
                _, kw_keep = inst.launch(grid=(1, 1, 1), block=(128, 1, 1), min_blocks_per_mp=7)
                assert kw_keep["min_blocks_per_mp"] == 7

            _, kw2_after = inst.launch(grid=(1, 1, 1), block=(128, 1, 1))
            assert kw2_after["min_blocks_per_mp"] == 2

        with pytest.raises(RuntimeError, match="boom"):
            with dsl_compile._override_min_blocks_per_mp(8):
                _, kw8 = inst.launch(grid=(1, 1, 1))
                assert kw8["min_blocks_per_mp"] == 8
                raise RuntimeError("boom")

        _, kw4_after = inst.launch(grid=(1, 1, 1))
        assert kw4_after["min_blocks_per_mp"] == 4

    assert _FakeKernelLauncher.launch is orig_launch
    assert _FakeKernelLauncher not in dsl_compile._MIN_BLOCKS_PATCHED

    # 2. Multi-thread concurrent (4) vs (2) vs (None): zero cross-thread leakage and exact orig_launch restore
    barrier = threading.Barrier(3)
    observed: dict[str, list[object]] = {"t4": [], "t2": [], "tn": []}
    errors: list[BaseException] = []

    def _worker(label: str, mb: int | None) -> None:
        try:
            with dsl_compile._override_min_blocks_per_mp(mb):
                barrier.wait(timeout=5.0)
                for _ in range(25):
                    _, kw = inst.launch(grid=(1, 1, 1))
                    observed[label].append(kw.get("min_blocks_per_mp"))
                barrier.wait(timeout=5.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [
        threading.Thread(target=_worker, args=("t4", 4)),
        threading.Thread(target=_worker, args=("t2", 2)),
        threading.Thread(target=_worker, args=("tn", None)),
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
        assert not th.is_alive()

    assert not errors, f"concurrent override errors: {errors!r}"
    assert observed["t4"] == [4] * 25
    assert observed["t2"] == [2] * 25
    assert observed["tn"] == [None] * 25
    assert _FakeKernelLauncher.launch is orig_launch
    assert _FakeKernelLauncher not in dsl_compile._MIN_BLOCKS_PATCHED


@pytest.mark.compile
def test_spill_free_fallback_real_cpu_compile_recovers_from_tight_cap(tmp_path: Path):
    """Real CPU ptxas compile: max_regs=48 spills strictly, while spill_free_fallback climbs to tightest 0 B-spill cubin."""
    from sleek._aot import compile_cute_factory_aot

    # Strict mode at max_regs=48 MUST fail loud on real ptxas local-memory spill
    with pytest.raises(RuntimeError, match="local-memory stack spill detected"):
        compile_cute_factory_aot(
            __name__,
            "make_reg_pressure_probe_kernel",
            target="sm_120a",
            max_regs=48,
            spill_free_fallback=False,
            name="l2_real_spill_probe",
            cache_dir=tmp_path,
            mod_file=__file__,
        )

    # With default spill_free_fallback=True, climbs (48 -> 64 -> 80) to tightest 0 B-spill budget
    art = compile_cute_factory_aot(
        __name__,
        "make_reg_pressure_probe_kernel",
        target="sm_120a",
        max_regs={"sm_120": 48, "default": 64},
        spill_free_fallback=True,
        name="l2_real_spill_probe",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    assert art.cached is False
    _assert_zero_stack(art, "real_spill_recovered")
    assert art.effective_max_regs in (64, 80, 96, 128, None)
    if art.effective_max_regs is not None:
        assert art.effective_max_regs > 48
        assert art.regs is not None and art.regs <= art.effective_max_regs
    man = art.load_manifest()
    assert man["effective_max_regs"] == art.effective_max_regs
    assert man["requested_max_regs"] == 48

    # Repeat call hits disk cache in <50 ms with identical effective_max_regs
    t0 = time.perf_counter()
    art_hit = compile_cute_factory_aot(
        __name__,
        "make_reg_pressure_probe_kernel",
        target="sm_120a",
        max_regs={"sm_120": 48, "default": 64},
        spill_free_fallback=True,
        name="l2_real_spill_probe",
        cache_dir=tmp_path,
        mod_file=__file__,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert art_hit.cached is True
    assert art_hit.effective_max_regs == art.effective_max_regs
    assert dt_ms < 50.0, f"spill-free fallback cache hit took {dt_ms:.2f} ms"
